"""Mode model of self-training (paper Sec. 4 and App. A, Figs. 2 and 4): a sampler and a renderer linear in their weights,
each refit from a flat start by T plain gradient steps in every generation.

  python modemodel.py sampler OUT.json [--T 200 500 30000] [--seeds 16] [--eta 0.02]
  python modemodel.py renderer OUT.json [--T 3000] [--seeds 16] [--eta 0.05] [--samp sampler.json --samp_T 500]

Sampler.  u = ln L on a grid over [ln 0.2, ln 100].  log pi(u) = sum_j theta_j b_j(u) - log Z, with two global modes
          (position (u - ln 2)/s and width ((u - ln 2)/s)^2, s = 1.5) and 40 Gaussian bumps in u (centres evenly spaced,
          width equal to the spacing).  One step: theta += eta * (mean of b over the N draws - E_pi b).
          Truth: 98% N(ln 2, 0.6) and 2% N(ln 40, 0.2) in u.  Generation k draws N = 4096 from generation k - 1.
          The exact refit (T -> infinity) is the Wright-Fisher chain for the long share; computed separately.
Renderer. Light along the axis x in [-10, 70] m (1 m cells).  Truth mu(x; L) = 0.5 g(x; 0) + 0.4 g(x; L) + e^-5, g a
          Gaussian of width 2.5 m and unit peak.  Model log mu(x; L) = sum_j (v_j + d_{j, m(L)}) f_j(x): 17 Gaussian
          bumps (5 m apart, width 2.5 m) and a constant; m(L) one of 20 equal intervals in ln L.  One step: gradient of
          the mean Poisson loss over the N events, so v_j is informed by all events and d_{j,m} only by events in m.
          Generation 0 is trained on the truth at L log-uniform from 0.2 to 100 m (as the neural renderer is trained on
          PPC); generation k on mu_{k-1} at the arm's separations.  No photon noise.
          Arms: flat (log-uniform), held (truth law, redrawn), fixedL (truth law, drawn once), thinning (separations
          drawn from the mode-model sampler chain at --samp_T, same seed).
          Score: total variation between the normalised profiles of mu_k(x; 40 m) and the truth.
"""
import argparse, json
import numpy as np

LN2, LN40 = np.log(2.0), np.log(40.0)
U = np.linspace(np.log(0.2), np.log(100.0), 600); DU = U[1] - U[0]
CUT = np.log(20.0)


def sampler_basis():
    s = 1.5
    g = [(U - LN2) / s, ((U - LN2) / s) ** 2]
    c = np.linspace(U[0], U[-1], 40); w = c[1] - c[0]
    g += [np.exp(-0.5 * ((U - ci) / w) ** 2) for ci in c]
    return np.array(g)                                         # [42, G]


TAIL = 0.02                                                    # true share of the long group


def truth_pdf():
    p = (1 - TAIL) * np.exp(-0.5 * ((U - LN2) / 0.6) ** 2) / 0.6 + TAIL * np.exp(-0.5 * ((U - LN40) / 0.2) ** 2) / 0.2
    return p / (p.sum() * DU)


def draw(pdf, n, rng):
    c = np.cumsum(pdf); c /= c[-1]
    i = np.searchsorted(c, rng.random(n))
    return np.clip(U[i] + (rng.random(n) - 0.5) * DU, U[0], U[-1])


def fit_sampler(u, B, T, eta):
    j = np.clip(np.round((u - U[0]) / DU).astype(int), 0, len(U) - 1)
    target = B[:, j].mean(1)
    th = np.zeros(len(B))
    for _ in range(T):
        lp = th @ B; lp -= lp.max(); p = np.exp(lp); p /= p.sum()
        th += eta * (target - B @ p)
    lp = th @ B; lp -= lp.max(); p = np.exp(lp)
    return p / (p.sum() * DU)


def share(pdf):
    return float(pdf[U > CUT].sum() / pdf.sum())


def sampler_chain(T, seed, eta, n=4096, rounds=20, keep_draws=False):
    rng = np.random.default_rng(seed); B = sampler_basis()
    pdf = truth_pdf(); sh, draws, hists = [], [], {}
    for k in range(rounds + 1):
        u = draw(pdf, n, rng)
        pdf = fit_sampler(u, B, T, eta)
        sh.append(share(pdf))
        if keep_draws: draws.append(draw(pdf, n, np.random.default_rng([seed, k, 7])))
        if k in (0, 5, 10, 20): hists[k] = pdf.tolist()
    return sh, draws, hists


# ---------------------------------------------------------------- renderer
# Built so that it can represent the truth exactly (as in the earlier draft): 18 modes in x and one correction per
# interval of ln L, the truth itself being one weight vector per interval.
X = np.arange(-10.0, 70.5, 1.0)
CENT = np.arange(-10.0, 70.5, 5.0)                             # 17 bump centres
NBIN = 48
LEDGE = np.linspace(np.log(0.2), np.log(100.0), NBIN + 1)
LMID = np.exp(0.5 * (LEDGE[1:] + LEDGE[:-1]))
WID = 2.5                                                      # width of the modes f_j [m]


def g(x, c, w=None):
    return np.exp(-0.5 * ((x - c) / (WID if w is None else w)) ** 2)


def make_F():
    return np.array([g(X, c) for c in CENT] + [np.ones_like(X)])   # [18, X]


F = make_F()


def interp_weights(pos):
    """Weights on the 17 bumps that put one bump at position pos (linear between the two nearest centres)."""
    w = np.zeros(len(CENT)); j = np.clip(np.searchsorted(CENT, pos) - 1, 0, len(CENT) - 2)
    f = np.clip((pos - CENT[j]) / (CENT[j + 1] - CENT[j]), 0, 1)
    w[j] += 1 - f; w[j + 1] += f
    return w


def truth_W():
    """[NBIN, 18] true weights: a floor of e^-5, a first shower at 0 and a second at the interval's L. Close
    showers merge into one brighter bump."""
    W = np.zeros((NBIN, len(F)))
    for m, L in enumerate(LMID):
        s = np.exp(-L / 8.0)                                   # 1 for close showers, 0 for far ones
        W[m, :17] = (4.3 + 0.7 * s) * interp_weights(0.0) + 3.9 * (1 - s) * interp_weights(L)
        W[m, 17] = -5.0
    return W


WTRUE = truth_W()


def bin_of(L):
    return np.clip(np.searchsorted(LEDGE, np.log(L)) - 1, 0, NBIN - 1)


def mu_of(W, L):
    return np.exp(W[bin_of(np.atleast_1d(L))] @ F)


def fit_renderer(Ysum, counts, N, T, eta):
    """Ysum[m, x] = sum of the targets of the events in interval m, counts[m] their number. Plain gradient descent
    on the mean Poisson loss from a flat curve at the mean light. Returns W[m, j] = v_j + d_{j,m}."""
    v = np.zeros(len(F)); d = np.zeros((NBIN, len(F)))
    v[-1] = np.log(Ysum.sum() / (counts.sum() * len(X)))
    for _ in range(T):
        mu = np.exp((v[None] + d) @ F)                         # [NBIN, X]
        R = (counts[:, None] * mu - Ysum) @ F.T / N            # [NBIN, J]: summed over each interval's events
        v -= eta * R.sum(0)
        d -= eta * R
    return v[None] + d


def scores(W):
    """Distance from the true pattern at 40 m (total variation of normalised profiles), and the response at 40 m:
    least-squares slope of the model's change between 0.2 and 40 m on the true change (1 = all of it, 0 = none)."""
    a, b = mu_of(W, 40.0)[0], mu_of(WTRUE, 40.0)[0]
    tv = 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()
    dm, dt = a - mu_of(W, 0.2)[0], b - mu_of(WTRUE, 0.2)[0]
    return float(tv), float(dm @ dt / (dt @ dt))


def design(arm, n, rng, k, fixed, samp_draws):
    if arm == "flat":
        return np.exp(rng.uniform(np.log(0.2), np.log(100.0), n))
    if arm == "fixedL":
        return fixed
    if arm == "thinning":
        return np.exp(samp_draws[k])
    return np.exp(draw(truth_pdf(), n, rng))


def renderer_chain(arm, T, seed, eta, samp_draws=None, n=4096, rounds=20):
    """Generation 0 is fit to the truth at the arm's own design (Algorithm 1), later ones to the previous generation."""
    rng = np.random.default_rng([seed, 11])
    fixed = np.exp(draw(truth_pdf(), n, np.random.default_rng([seed, 13])))
    W, tv, resp, prof = WTRUE, [], [], {}
    for k in range(rounds + 1):
        L = design(arm, n, rng, k, fixed, samp_draws)
        m = bin_of(L); counts = np.bincount(m, minlength=NBIN).astype(float)
        Ysum = counts[:, None] * np.exp(W @ F)                 # targets: the truth (k = 0) or generation k - 1
        W = fit_renderer(Ysum, counts, n, T, eta)
        a, r = scores(W); tv.append(a); resp.append(r)
        if k in (0, 10, 20): prof[k] = mu_of(W, 40.0)[0].tolist()
        if not np.isfinite(W).all():
            raise FloatingPointError(f"renderer diverged at generation {k}")
    return tv, resp, prof


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["sampler", "renderer"]); p.add_argument("out")
    p.add_argument("--T", type=int, nargs="+", default=[200, 500, 30000])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--eta", type=float, default=0.02)
    p.add_argument("--samp_T", type=int, default=500)
    p.add_argument("--samp_eta", type=float, default=0.02)
    p.add_argument("--arms", nargs="+", default=["flat", "held", "fixedL", "thinning"])
    p.add_argument("--n", type=int, default=4096, help="events per generation (renderer)")
    p.add_argument("--tail", type=float, default=0.02, help="true share of the long group")
    a = p.parse_args()
    global TAIL
    TAIL = a.tail
    res = {"args": vars(a)}
    if a.part == "sampler":
        res["U"] = U.tolist(); res["truth"] = truth_pdf().tolist()
        for T in a.T:
            runs = [sampler_chain(T, s, a.eta) for s in range(a.seeds)]
            res[str(T)] = {"share": [r[0] for r in runs], "hist": runs[0][2],          # hist: seed 0 only
                           "hist_mean": {str(k): np.mean([r[2][k] for r in runs], 0).tolist() for k in runs[0][2]}}   # mean over seeds
            sh = np.array(res[str(T)]["share"])
            print(f"T = {T:>6}: long share gen 0 {np.median(sh[:, 0]):.4f}, gen 20 median {np.median(sh[:, -1]):.4f} "
                  f"(16-84%: {np.percentile(sh[:, -1], 16):.4f} to {np.percentile(sh[:, -1], 84):.4f})", flush=True)
    else:
        res["X"] = X.tolist(); res["truth40"] = mu_of(WTRUE, 40.0)[0].tolist(); res["truth2"] = mu_of(WTRUE, 2.0)[0].tolist()
        res["F"] = F.tolist(); res["Wtrue40"] = WTRUE[bin_of(np.array([40.0]))[0]].tolist(); res["Wtrue2"] = WTRUE[bin_of(np.array([2.0]))[0]].tolist()
        for T in a.T:
            res[str(T)] = {}
            for arm in a.arms:
                runs = []
                for s in range(a.seeds):
                    sd = sampler_chain(a.samp_T, s, a.samp_eta, keep_draws=True)[1] if arm == "thinning" else None
                    if sd is not None:
                        sd = [u[:a.n] for u in sd]
                    runs.append(renderer_chain(arm, T, s, a.eta, sd, n=a.n))
                res[str(T)][arm] = {"tv": [r[0] for r in runs], "resp": [r[1] for r in runs], "prof": runs[0][2]}
                tv = np.array([r[0] for r in runs]); rs = np.array([r[1] for r in runs])
                print(f"   response at 40 m, generations 0 2 5 10 20: " + " ".join(f"{np.median(rs[:, k]):.2f}" for k in (0, 2, 5, 10, 20)), flush=True)
                print(f"T = {T}, {arm:>8}: TV at 40 m gen 0 {np.median(tv[:, 0]):.3f}, gen 10 {np.median(tv[:, 10]):.3f}, "
                      f"gen 20 {np.median(tv[:, -1]):.3f} (16-84%: {np.percentile(tv[:, -1], 16):.3f} to {np.percentile(tv[:, -1], 84):.3f})", flush=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
