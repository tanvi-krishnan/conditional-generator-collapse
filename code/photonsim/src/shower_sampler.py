"""Neural sampler of hadronic shower inputs given the energy: candela's source of shower variation.

The sampler is a conditional mixture density network: a small MLP maps log10(E) to a mixture of
K three-dimensional normal distributions (full covariance) over the shower inputs of
shower_features.py, taken in log form,

  y = (ln brightness, ln depth, ln length).

With double cascades in the training showers the sampler has three parts, all conditional on
log10(E): the single-shower mixture above, a logistic model of p(double | E), and an
eight-dimensional mixture for the doubles over

  (first shower y, logit E2/E, ln d, second shower y).

It is fit by maximum likelihood to the showers of one or more caches (showers.json), with
early stopping on a held-out 10% of those showers (without it the mixture overfits after
~100-200 steps). The held-out showers come from the same training set, so the fit uses no
data beyond what the round is given. In the
self-training loop the sampler of round k+1 is fit to the showers that round k generated.

  python shower_sampler.py fit OUT.pt CACHE [CACHE ...] [--steps N] [--seed S]
  python shower_sampler.py check SAMPLER.pt CACHE      compare samples with a cache's showers
  python shower_sampler.py loop OUT.json TEST FRESH CACHE [CACHE ...] [--rounds R] [--alpha A]
        the sampler alone retrained on its own draws (plus fraction A fresh) for R rounds, scored
        each round by its variance and tail against the TEST showers
  python shower_sampler.py cv OUT.json CACHE [CACHE ...] [--steps N] [--grid net|mixture|lr]
        5-fold cross-validation, no early stopping, over MLP width x weight decay (net) or
        mixture components x minimum component scale (mixture), or learning rate x components (lr); records the mean held-out loss
        curve of each setting (choose HIDDEN, WD, K, FLOOR, LR from it)
  python shower_sampler.py curve OUT.json TEST CACHE [CACHE ...]
        fit to nested random subsets (256 ... all) of the CACHE showers and record training
        and held-out (TEST cache) loss every 10 steps and the held-out tail fraction

The check compares, per energy decade, the mean and standard deviation of the three physical
inputs and the two-sample KS distance between sampled and real showers.
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shower_features as SF                                                   # noqa: E402
import separation as SEP                                                       # noqa: E402

LOG10E_MIN, LOG10E_MAX = 2.0, 6.0                    # 100 GeV to 1 PeV
LOG10E_MAX_300TEV = math.log10(3e5)                  # samplers saved before the range was extended
HIDDEN, WD, K, FLOOR, LR = 128, 0.0, 4, 1e-3, 3e-4   # width, weight decay, components, min scale, learning rate; from `cv`
# Double-cascade sampler (checks/double_sampler_cv.py, Nov 15 2026): fit at round-0 sizes (123 and 410 doubles)
# and scored on 4096 others, the separation d in metres came out far too short above 100 TeV (median
# 0.8-3 m against 7.4 m). Fitting d in units of the tau decay length at the cascade energy, with 2
# components and width 32, gives 6.0-6.1 m at both sizes (KS of ln d 0.08-0.10).
K_DOUBLE, HIDDEN_DOUBLE = 2, 32
L_TAU_M_PER_GEV = 87.03e-6 / 1.77686   # tau decay length per GeV of energy, c tau / m_tau [m/GeV]


class MDN(nn.Module):
    def __init__(self, k=K, hidden=HIDDEN, floor=FLOOR, dim=3, log10e=(LOG10E_MIN, LOG10E_MAX)):
        super().__init__()
        self.k, self.hidden, self.floor, self.dim, self.log10e = k, hidden, floor, dim, tuple(log10e)
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, k * (1 + dim + dim * (dim + 1) // 2)))
        self.register_buffer("y_mean", torch.zeros(dim))
        self.register_buffer("y_std", torch.ones(dim))
        self.register_buffer("tril", torch.tril_indices(dim, dim, -1))

    def _u(self, log10E):
        lo, hi = self.log10e
        return (2 * (log10E - lo) / (hi - lo) - 1)[:, None]

    def dist(self, log10E):
        """Mixture over standardized y for each energy. Covariance factor: softplus diagonal plus
        the free lower triangle, in torch.tril_indices order (the order of the 3-d version)."""
        o = self.net(self._u(log10E))
        k, D = self.k, self.dim
        logits, mu, raw = o[:, :k], o[:, k:k + k * D].reshape(-1, k, D), o[:, k + k * D:].reshape(-1, k, D * (D + 1) // 2)
        L = torch.diag_embed(nn.functional.softplus(raw[..., :D]) + self.floor)
        L[..., self.tril[0], self.tril[1]] = raw[..., D:]
        comp = torch.distributions.MultivariateNormal(mu, scale_tril=L)
        return torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=logits), comp)

    def log_prob(self, log10E, y):
        return self.dist(log10E).log_prob((y - self.y_mean) / self.y_std)

    @torch.no_grad()
    def sample_y(self, E, seed):
        log10E = torch.log10(torch.as_tensor(np.asarray(E), dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            z = self.dist(log10E).sample()
        return (z * self.y_std + self.y_mean).numpy()

    def sample(self, E, seed):
        """Shower inputs [n, 8] for energies E [n], as numpy (single showers)."""
        return from_y(self.sample_y(E, seed))


def scale_d(E, s):
    """Double-cascade inputs [n, 8] with the separation d in units of the tau decay length at E."""
    s = np.array(s, dtype=float, copy=True)
    s[:, 4] = s[:, 4] / (L_TAU_M_PER_GEV * np.asarray(E, float))
    return s


def unscale_d(E, s):
    """Inverse of scale_d."""
    s = np.array(s, dtype=float, copy=True)
    s[:, 4] = s[:, 4] * (L_TAU_M_PER_GEV * np.asarray(E, float))
    return s


def to_y(s):
    """Physical shower inputs [n, 3] (one shower) or [n, 8] (double cascade) -> log form y."""
    one = lambda t: np.stack([t[:, 0], np.log(t[:, 1]), np.log(t[:, 2])], -1)
    if s.shape[1] == 1:                                   # overlay model: the separation alone
        return np.log(s)
    if s.shape[1] == 3:
        return one(s)
    f = s[:, 3]
    return np.concatenate([one(s[:, :3]), np.log(f / (1 - f))[:, None], np.log(s[:, 4])[:, None],
                           one(s[:, 5:8])], -1)


def from_y(y):
    """Inverse of to_y, always returning the eight inputs (zeros past the first shower for singles)."""
    one = lambda t: np.stack([t[:, 0], np.exp(t[:, 1]), np.exp(t[:, 2])], -1)
    if y.shape[1] == 3:
        return np.concatenate([one(y), np.zeros((len(y), 5))], -1)
    return np.concatenate([one(y[:, :3]), (1 / (1 + np.exp(-y[:, 3])))[:, None], np.exp(y[:, 4])[:, None],
                           one(y[:, 5:8])], -1)


class Sep:
    """The sampler of the overlay model (SHOWER_INPUTS=sep): a one-dimensional mixture over ln L given
    log10(E). Samples come in the eight-input layout with second_fraction 0.5 and second_offset L."""

    def __init__(self, mdn):
        self.mdn = mdn

    def sample(self, E, seed):
        out = np.zeros((len(E), 8))
        out[:, 3] = 0.5
        out[:, 4] = np.exp(self.mdn.sample_y(E, seed)[:, 0])
        return out


class ExactDecay:
    """The decay-length law of separation.py (decay:M:LMAX) with M fit by maximum likelihood: an exact
    one-parameter refit, with no network. LMAX is fixed."""

    def __init__(self, M, lmax):
        self.M, self.lmax = float(M), float(lmax)

    @classmethod
    def fit(cls, E, L, lmax):
        from scipy.optimize import minimize_scalar
        E, L = np.asarray(E, float), np.asarray(L, float)

        def nll(lnM):
            m = math.exp(lnM) * E / 1e6
            return float(np.sum(np.log(m) + L / m + np.log(-np.expm1(-lmax / m))))
        return cls(math.exp(minimize_scalar(nll, bounds=(math.log(1.0), math.log(1000.0)), method="bounded").x), lmax)

    def sample(self, E, seed):
        out = np.zeros((len(E), 8))
        out[:, 3] = 0.5
        out[:, 4] = SEP.draw(f"decay:{self.M}:{self.lmax}", len(E), np.random.default_rng([seed, 99]), np.asarray(E, float))
        return out


class Mixed:
    """Single showers, double cascades and p(double | E): the sampler when the training showers
    contain double cascades. p(double | E) is logistic in a quadratic of the scaled log10(E)."""

    def __init__(self, single, double, w):
        self.single, self.double, self.w = single, double, np.asarray(w, float)

    def p_double(self, E):
        u = self.single._u(torch.log10(torch.as_tensor(np.asarray(E), dtype=torch.float32)))[:, 0].numpy()
        return 1 / (1 + np.exp(-(self.w[0] + self.w[1] * u + self.w[2] * u * u)))

    def sample(self, E, seed):
        E = np.asarray(E, float)
        dbl = np.random.default_rng([seed, 99]).uniform(size=len(E)) < self.p_double(E)
        out = np.zeros((len(E), 8))
        if (~dbl).any():
            out[~dbl] = self.single.sample(E[~dbl], seed)
        if dbl.any():
            g = from_y(self.double.sample_y(E[dbl], seed + 1))
            out[dbl] = unscale_d(E[dbl], g) if getattr(self.double, "d_scaled", False) else g
        return out


def fit_p_double(E, dbl, log10e, steps=2000):
    """Maximum-likelihood logistic fit of p(double | E), quadratic in the scaled log10(E)."""
    lo, hi = log10e
    u = torch.as_tensor(2 * (np.log10(E) - lo) / (hi - lo) - 1, dtype=torch.float64)
    t = torch.as_tensor(dbl, dtype=torch.float64)
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = w[0] + w[1] * u + w[2] * u * u
        loss = nn.functional.binary_cross_entropy_with_logits(z, t)
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()


def load_singles(caches):
    """Energies and first-shower inputs [n, 3] of a single-shower cache (loop, cv, curve)."""
    E, s = load_showers(caches)
    if SF.is_double(s).any():
        raise SystemExit("loop, cv and curve study single showers only")
    return E, s[:, :3]


def load_showers(caches):
    """Energies and shower inputs of every source a cache holds. A table cache (meta.json) can list
    showers of sources it does not contain (a mixed self-training round), so only the showers of
    its train and validation sources are kept."""
    E, s = [], []
    for c in caches:
        sh = json.loads((Path(c) / "showers.json").read_text())["showers"]
        e, x = np.array([r["E"] for r in sh]), SF.load(c)
        if (Path(c) / "meta.json").exists():
            m = json.loads((Path(c) / "meta.json").read_text())
            ids = np.sort(np.array(m["train_config_ids"] + m["val_config_ids"], dtype=int))
            e, x = e[ids], x[ids]
        E.append(e); s.append(x)
    return np.concatenate(E), np.concatenate(s)


def fit(E, s, steps=4000, seed=0, k=K, hidden=HIDDEN, wd=WD, floor=FLOOR, lr=LR, test=None, log=None, val_frac=0.1, patience=300):
    """Maximum-likelihood fit, full batch, Adam with a cosine learning rate, with early stopping:
    a random fraction val_frac of the showers is held out, the held-out loss is checked every
    10 steps, and the weights with the lowest held-out loss are kept (stop after `patience`
    steps without improvement). val_frac=0 turns early stopping off and keeps the last step.
    hidden is the MLP width, wd the AdamW weight decay. With test=(E, s) and a list `log`,
    append (step, training loss, held-out loss on test) every 10 steps."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    y = torch.as_tensor(to_y(s), dtype=torch.float32, device=dev)
    x = torch.log10(torch.as_tensor(E, dtype=torch.float32, device=dev))
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(len(E)), device=dev)
    n_val = int(round(val_frac * len(E)))
    (xv, yv), (x, y) = (x[perm[:n_val]], y[perm[:n_val]]), (x[perm[n_val:]], y[perm[n_val:]])
    m = MDN(k, hidden, floor, dim=y.shape[1]).to(dev)
    m.y_mean.copy_(y.mean(0)); m.y_std.copy_(y.std(0))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    if test is not None:
        yt = torch.as_tensor(to_y(test[1]), dtype=torch.float32, device=dev)
        xt = torch.log10(torch.as_tensor(test[0], dtype=torch.float32, device=dev))
    best, best_step, best_state = math.inf, 0, None
    for i in range(steps):
        loss = -m.log_prob(x, y).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if i % 10 == 0 or i == steps - 1:
            with torch.no_grad():
                lv = -m.log_prob(xv, yv).mean().item() if n_val else -i     # no held-out set: keep the latest
                if log is not None:
                    log.append((i, loss.item(), -m.log_prob(xt, yt).mean().item()))
            if lv < best:
                best, best_step = lv, i
                best_state = {k_: v.detach().clone() for k_, v in m.state_dict().items()}
            elif n_val and i - best_step >= patience:
                break
        if i % 1000 == 0 and log is None:
            print(f"  step {i:5d}  -log p {loss.item():.4f}  held-out {lv:.4f}", flush=True)
    m.load_state_dict(best_state)
    if n_val and log is None:
        print(f"  stopped at step {i}, kept step {best_step} (held-out -log p {best:.4f}, {n_val} showers)", flush=True)
    m.best_step = best_step
    return m.cpu().eval()


def _pack(m):
    return {"state": m.state_dict(), "k": m.k, "hidden": m.hidden, "floor": m.floor, "dim": m.dim,
            "log10e": list(m.log10e), "d_scaled": bool(getattr(m, "d_scaled", False))}


def _unpack(ck):
    m = MDN(ck["k"], ck.get("hidden", 128), ck.get("floor", 1e-3), ck.get("dim", 3),
            ck.get("log10e", (LOG10E_MIN, LOG10E_MAX_300TEV)))
    state = dict(ck["state"]); state.setdefault("tril", m.tril)
    m.load_state_dict(state); m.eval()
    m.d_scaled = ck.get("d_scaled", False)                # samplers before Nov 15 2026 fit d in metres
    return m


def save(m, path, info):
    if isinstance(m, ExactDecay):
        torch.save({"exact_decay": True, "M": m.M, "lmax": m.lmax, "info": info}, path)
    elif isinstance(m, Sep):
        torch.save({**_pack(m.mdn), "sep": True, "info": info}, path)
    elif isinstance(m, Mixed):
        torch.save({"mixed": True, "single": _pack(m.single), "double": _pack(m.double),
                    "w": m.w.tolist(), "info": info}, path)
    else:
        torch.save({**_pack(m), "info": info}, path)


def load(path):
    ck = torch.load(path, weights_only=False)
    if ck.get("exact_decay"):
        return ExactDecay(ck["M"], ck["lmax"])
    if ck.get("sep"):
        return Sep(_unpack(ck))
    if ck.get("mixed"):
        return Mixed(_unpack(ck["single"]), _unpack(ck["double"]), ck["w"])
    return _unpack(ck)


def fit_all(E, s, steps=4000, seed=0):
    """The round's sampler: single showers only, or Mixed when s contains double cascades."""
    if SF.SEP_ONLY:
        return Sep(fit(E, s[:, 4:5], steps, seed))
    dbl = SF.is_double(s)
    single = fit(E[~dbl], s[~dbl, :3], steps, seed)
    if not dbl.any():
        return single
    print(f"  double cascades: {dbl.sum()} of {len(E)} showers", flush=True)
    double = fit(E[dbl], scale_d(E[dbl], s[dbl]), steps, seed + 1, k=K_DOUBLE, hidden=HIDDEN_DOUBLE)
    double.d_scaled = True
    return Mixed(single, double, fit_p_double(E, dbl, single.log10e))


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    v = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b)).max())


BINS = [(1e2, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1.01e6)]


def check(m, E, s, seed=1):
    """Single showers: first-shower inputs of sampled vs real, per energy decade. With doubles,
    also the double fraction and the second-shower share and offset."""
    q = m.sample(E, seed)
    dr, dg = SF.is_double(s), SF.is_double(q)
    print(f"{'E [GeV]':<14}{'n':>6}  " + "  ".join(f"{n:>34}" for n in SF.ONE))
    print(f"{'':<20}" + "  ".join(f"{'mean real/gen':>17}{'std real/gen':>13}{'KS':>4}" for _ in SF.ONE))
    out = {}
    for lo, hi in BINS:
        sel = (E >= lo) & (E < hi)
        if dr.any():
            b = sel & dr; c = sel & dg
            print(f"  doubles {dr[sel].mean():.3f} real / {dg[sel].mean():.3f} gen; median E2/E "
                  f"{np.median(s[b, 3]) if b.any() else np.nan:.2f}/{np.median(q[c, 3]) if c.any() else np.nan:.2f}, "
                  f"median d {np.median(s[b, 4]) if b.any() else np.nan:.2f}/{np.median(q[c, 4]) if c.any() else np.nan:.2f} m")
        sel_r, sel_g = sel & ~dr, sel & ~dg
        cols = []
        for i, n in enumerate(SF.ONE):
            r, g_ = s[sel_r, i], q[sel_g, i]
            cols.append((r.mean(), g_.mean(), r.std(), g_.std(), ks(r, g_)))
        out[f"{lo:g}-{hi:g}"] = {n: dict(zip(["mean_real", "mean_gen", "std_real", "std_gen", "ks"], map(float, c)))
                                 for n, c in zip(SF.ONE, cols)}
        print(f"{f'{lo:g}-{hi:g}':<14}{sel.sum():>6}  " + "  ".join(
            f"{c[0]:>8.3f}/{c[1]:<8.3f}{c[2]:>6.3f}/{c[3]:<6.3f}{c[4]:>5.3f}" for c in cols))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=["fit", "check", "curve", "cv", "loop"])
    p.add_argument("model")
    p.add_argument("caches", nargs="+")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exact", metavar="decay:LMAX", default=None,
                   help="fit (overlay model): no network; fit the one parameter of the decay-length law by maximum likelihood")
    p.add_argument("--truth", metavar="SPEC", default=None,
                   help="fit (overlay model): fit to separations drawn from SPEC (separation.py) at the caches' "
                        "energies in place of the caches' own separations (the round-0 sampler of a chain)")
    p.add_argument("--rounds", type=int, default=100, help="loop: number of self-training rounds")
    p.add_argument("--alpha", type=float, default=0.0, help="loop: fraction of fresh FLUKA showers per round")
    p.add_argument("--k", type=int, default=K); p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--grid", choices=["net", "mixture", "lr"], default="net",
                   help="cv: scan width x weight decay (net), components x min component scale (mixture), "
                        "or learning rate x components (lr)")
    a = p.parse_args()
    if a.cmd == "loop":
        # caches: TEST FRESH TRAIN [TRAIN ...]. Round 0 is fit to the TRAIN showers. Round r+1 is fit to as
        # many showers: round r's draws at the same energies, with a fraction alpha replaced by showers
        # drawn (with replacement) from the FRESH pool. Draws are scored against the TEST showers.
        Et, st = load_singles([a.caches[0]])
        Ef, sf = load_singles([a.caches[1]])
        E, s = load_singles(a.caches[2:])
        rng = np.random.default_rng(a.seed)
        bins = [(1e2, 1e3), (1e3, 1e4), (1e4, 3.01e5)]
        Eq = np.repeat(Et, 10)
        p99 = np.percentile(st, 99, axis=0)
        out = {"caches": [str(Path(c).resolve()) for c in a.caches], "alpha": a.alpha, "k": a.k, "lr": a.lr,
               "bins": bins, "rounds": []}
        for r in range(a.rounds + 1):
            m = fit(E, s, 4000, a.seed + r, k=a.k, lr=a.lr)
            q = m.sample(Eq, seed=10_000 + r)[:, :3]
            rec = {"round": r, "best_step": m.best_step,
                   "var_ratio": [[float(q[(Eq >= lo) & (Eq < hi), i].var() / st[(Et >= lo) & (Et < hi), i].var())
                                  for i in range(3)] for lo, hi in bins],
                   "tail_above_p99": [float(np.mean(q[:, i] > p99[i]) / 0.01) for i in range(3)]}
            out["rounds"].append(rec)
            print(f"round {r:3d}  step {m.best_step:4d}  var ratio (bins x [light, depth, length]) "
                  + " | ".join(" ".join(f"{v:.3f}" for v in b) for b in rec["var_ratio"])
                  + "  tail/1% " + " ".join(f"{v:.2f}" for v in rec["tail_above_p99"]), flush=True)
            n_f = rng.binomial(len(E), a.alpha)
            s = m.sample(E, seed=20_000 + r)[:, :3]
            idx, j = rng.choice(len(E), n_f, replace=False), rng.choice(len(Ef), n_f)
            E = E.copy(); E[idx], s[idx] = Ef[j], sf[j]          # fresh showers keep their own energies
            Path(a.model).write_text(json.dumps(out))
        print(f"wrote {a.model}")
        raise SystemExit
    if a.cmd == "cv":
        E, s = load_singles(a.caches)
        fold = np.random.default_rng(0).permutation(len(E)) % 5
        out = {"caches": [str(Path(c).resolve()) for c in a.caches], "steps": a.steps, "runs": {}}
        grid = {"net": [dict(hidden=h, wd=w) for h in [32, 64, 128] for w in [0.0, 1e-4, 1e-3, 1e-2]],
                "mixture": [dict(k=k, floor=fl) for k in [1, 2, 4, 8] for fl in [1e-3, 0.03, 0.1]],
                "lr": [dict(lr=lr, k=k) for lr in [3e-4, 1e-3, 3e-3] for k in [4, 8]]}[a.grid]
        out["grid"] = a.grid
        for g in grid:
            curves = []
            for f in range(5):
                log = []
                tr, va = fold != f, fold == f
                fit(E[tr], s[tr], a.steps, a.seed, test=(E[va], s[va]), log=log, val_frac=0, **g)
                curves.append(log)
            st = np.array(curves[0])[:, 0]
            te = np.array([[r[2] for r in c] for c in curves]).mean(0)
            out["runs"]["_".join(f"{v:g}" for v in g.values())] = {**g, "curves": curves}
            print("  ".join(f"{k_} {v:<6g}" for k_, v in g.items()) + f"  CV loss: min {te.min():.4f} at step "
                  f"{int(st[te.argmin()])}, final {te[-1]:.4f} (rise {te[-1] - te.min():+.4f})", flush=True)
        Path(a.model).write_text(json.dumps(out))
        print(f"wrote {a.model}")
        raise SystemExit
    if a.cmd == "curve":
        Et, st = load_singles([a.caches[0]])
        E, s = load_singles(a.caches[1:])
        perm = np.random.default_rng(0).permutation(len(E))
        out = {"test": str(Path(a.caches[0]).resolve()), "runs": {}}
        for n in [256, 512, 1024, 2048, 4096, len(E)]:
            idx = perm[:n]
            log = []
            print(f"fitting to {n} showers", flush=True)
            m = fit(E[idx], s[idx], a.steps, a.seed, test=(Et, st), log=log)
            g = m.sample(np.repeat(Et, 10), seed=1)[:, :3]
            tail = {}
            for i, name in enumerate(SF.ONE):
                t = np.percentile(st[:, i], 99)
                tail[name] = float(np.mean(g[:, i] > t))
            out["runs"][str(n)] = {"log": log, "best_step": m.best_step, "tail_above_test_p99": tail}
        Path(a.model).write_text(json.dumps(out))
        print(f"wrote {a.model}")
        raise SystemExit
    E, s = load_showers(a.caches)
    if a.truth:
        s = s.copy()
        s[:, 4] = SEP.draw(a.truth, len(E), np.random.default_rng([a.seed, 77]), E)
    if a.cmd == "fit":
        print(f"fitting to {len(E)} showers from {a.caches}" + (f", separations from {a.truth}" if a.truth else ""))
        m = ExactDecay.fit(E, s[:, 4], float(a.exact.split(":")[1])) if a.exact else fit_all(E, s, a.steps, a.seed)
        if a.exact:
            print(f"exact refit: decay length {m.M:.3f} m at 1 PeV")
        save(m, a.model, {"caches": [str(Path(c).resolve()) for c in a.caches], "n": int(len(E)), "seed": a.seed,
                          "truth": a.truth, "best_step": getattr(getattr(m, "mdn", m), "best_step", None)})
        print(f"saved {a.model}")
    else:
        m = load(a.model)
    if isinstance(m, (Sep, ExactDecay)):
        g = m.sample(np.repeat(E, 20), seed=1)[:, 4]
        print(f"separation: median {np.median(s[:, 4]):.2f} m fitted to, {np.median(g):.2f} m sampled; "
              f"share above {SEP.CUT_M:g} m {np.mean(s[:, 4] > SEP.CUT_M):.4f} fitted to, {np.mean(g > SEP.CUT_M):.4f} sampled")
    else:
        check(m, E, s)
