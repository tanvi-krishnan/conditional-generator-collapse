"""Sampler-only chains with draws from the true law mixed in (tail_scan_stop.py with --alpha added).

Each round k >= 1, round(alpha N) of the N training draws (a random subset, new every round) are replaced by
new draws from the true law, as in the full-generator chains (gen_from_kernel.py --fresh). Everything else is unchanged.

  SRC=<photonsim/src> python sampler_alpha.py OUT.json --f 0.02 --alpha 0 0.05 0.1 0.25 --seeds 32 --rounds 20

Original description:
How rare can the long-separation tail be and still be learned once, yet lost under self-training?

The separation sampler alone (no renderer, no PPC): the mixture density network of
shower_sampler.py, one-dimensional, over y = ln(L / 1 m) given log10(E). The true separation is the
same at every energy, a two-part mixture

  bulk   lognormal, median BULK_M, sigma BULK_S in ln L      weight 1 - f
  tail   lognormal, median TAIL_M, sigma TAIL_S in ln L      weight f

Round 0 is fit to N true draws at N log-uniform energies (100 GeV to 1 PeV). Round k+1 is fit to N
draws of round k at the same energies (no fresh data), with the fit settings of the chain
(shower_sampler.fit: 4 components, width 128, early stopping on a held-out 10%). Every round is
scored by its tail share P(L > CUT), from 400,000 draws.

For comparison, "resample" chains do the same with a sampler that repeats its training data
exactly (the tail count of round k+1 is Binomial(N, count_k / N)): the loss from counting
statistics alone, with no error of the fit.

  python tail_scan.py OUT.json [--f 0.001 0.002 ...] [--seeds 16] [--rounds 30] [--n 4096] [--workers 56]
"""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

for cand in (Path(os.environ.get("SRC", ".")),):
    sys.path.insert(0, str(cand))
import shower_sampler as SS                                                    # noqa: E402

import os
FIXED_STOP = int(os.environ['FIXED_STOP']) if os.environ.get('FIXED_STOP') else None   # keep the weights at this step, no early stopping
BULK_M, BULK_S, TAIL_M, TAIL_S, CUT = 2.0, 0.6, 40.0, 0.2, 20.0      # metres, sigma in ln L
N_SCORE = 400_000


def truth(n, f, rng):
    tail = rng.uniform(size=n) < f
    y = np.where(tail, math.log(TAIL_M) + TAIL_S * rng.normal(size=n), math.log(BULK_M) + BULK_S * rng.normal(size=n))
    return y.astype(np.float32)


def fit(E, y, seed, steps=4000, val_frac=0.1, patience=300):
    """shower_sampler.fit for a one-dimensional y given directly (same optimizer and early stopping)."""
    torch.manual_seed(seed)
    yt = torch.as_tensor(y)[:, None]
    x = torch.log10(torch.as_tensor(E, dtype=torch.float32))
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(len(E)))
    n_val = int(round(val_frac * len(E)))
    (xv, yv), (x, yt) = (x[perm[:n_val]], yt[perm[:n_val]]), (x[perm[n_val:]], yt[perm[n_val:]])
    m = SS.MDN(SS.K, SS.HIDDEN, SS.FLOOR, dim=1)
    m.y_mean.copy_(yt.mean(0)); m.y_std.copy_(yt.std(0))
    opt = torch.optim.AdamW(m.parameters(), lr=SS.LR, weight_decay=SS.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_step, best_state = math.inf, 0, None
    for i in range(steps):
        loss = -m.log_prob(x, yt).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if i % 10 == 0 or i == steps - 1:
            with torch.no_grad():
                lv = -m.log_prob(xv, yv).mean().item()
            if lv < best:
                best, best_step = lv, i
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            elif FIXED_STOP is None and i - best_step >= patience:
                break
        if FIXED_STOP is not None and i == FIXED_STOP:
            return m.eval(), i
    m.load_state_dict(best_state)
    return m.eval(), best_step


def chain(args):
    f, seed, rounds, n, alpha = args
    torch.set_num_threads(1)
    rng = np.random.default_rng([seed, int(round(f * 1e6))])
    E = 10 ** rng.uniform(SS.LOG10E_MIN, SS.LOG10E_MAX, n)
    E_score = 10 ** rng.uniform(SS.LOG10E_MIN, SS.LOG10E_MAX, N_SCORE)
    y = truth(n, f, rng)
    frng = np.random.default_rng([seed, int(round(f * 1e6)), int(round(alpha * 1e4)), 77])
    n_fresh = int(round(alpha * n))
    out = {"f": f, "alpha": alpha, "seed": seed, "train_tail": [], "tail": [], "tail_lowE": [], "tail_highE": [], "kept_step": []}
    for k in range(rounds + 1):
        out["train_tail"].append(float((y > math.log(CUT)).mean()))
        m, step = fit(E, y, 1000 * seed + k)
        t = m.sample_y(E_score, 7_000_000 + 1000 * seed + k)[:, 0] > math.log(CUT)
        out["tail"].append(float(t.mean()))
        out["tail_lowE"].append(float(t[E_score < 1e4].mean()))
        out["tail_highE"].append(float(t[E_score >= 1e4].mean()))
        out["kept_step"].append(step)
        y = m.sample_y(E, 1000 * seed + k + 500_000)[:, 0].astype(np.float32)
        if n_fresh:                                      # fresh true draws replace a new random subset
            y[frng.choice(n, n_fresh, replace=False)] = truth(n_fresh, f, frng)
    return out


def resample(f, rounds, n, n_chains, rng):
    """Tail share per round of n_chains samplers that repeat their training data exactly."""
    c = rng.binomial(n, f, n_chains)
    rows = [c / n]
    for _ in range(rounds):
        c = rng.binomial(n, c / n)
        rows.append(c / n)
    return np.array(rows)                                # [rounds + 1, n_chains]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("--f", type=float, nargs="+", default=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--workers", type=int, default=56)
    p.add_argument("--alpha", type=float, nargs="+", default=[0.0])
    a = p.parse_args()
    jobs = [(f, s, a.rounds, a.n, al) for f in a.f for al in a.alpha for s in range(a.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(chain, jobs))
    summary = {}
    for f in a.f:
        for al in a.alpha:
            t = np.array([r["tail"] for r in res if r["f"] == f and r["alpha"] == al]).T      # [rounds + 1, seeds]
            summary[f"{f:g}|{al:g}"] = {"mean": t.mean(1).tolist(), "median": np.median(t, 1).tolist(),
                "lo": np.percentile(t, 16, 1).tolist(), "hi": np.percentile(t, 84, 1).tolist(),
                "sem": (t.std(1, ddof=1) / np.sqrt(t.shape[1])).tolist()}
    Path(a.out).write_text(json.dumps({
        "design": {"bulk_median_m": BULK_M, "bulk_sigma": BULK_S, "tail_median_m": TAIL_M, "tail_sigma": TAIL_S,
                   "cut_m": CUT, "n": a.n, "rounds": a.rounds, "seeds": a.seeds,
                   "sampler": {"k": SS.K, "hidden": SS.HIDDEN, "lr": SS.LR, "floor": SS.FLOOR}},
        "alpha": a.alpha, "summary": summary, "chains": res}))
    print(f"{len(jobs)} chains in {time.time() - t0:.0f} s -> {a.out}")
    for key, v in summary.items():
        print(key, " ".join(f"{x / float(key.split('|')[0]):.2f}" for x in v["mean"]))
