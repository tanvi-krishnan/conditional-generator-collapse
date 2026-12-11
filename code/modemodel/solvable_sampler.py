"""Regularisation-aware solvable sampler: a density of the separation built from modes, fitted by T gradient steps.

  python solvable_sampler.py OUT.json

u = ln L on a grid from 0.2 to 120 m.   log pi(u) = sum_j theta_j b_j(u) - log Z.
Modes b_j: two global ones (u and u^2, standardised: the position and the width of one bell curve in ln L), which every event
informs, and K local bumps along u, each informed only by the events near it. Same idea as the renderer's shared list plus rows.
One generation: draw N separations from the current density; start from theta = 0 (flat in ln L); take T steps
    theta_j <- theta_j + eta * ( mean of b_j over the N events  -  mean of b_j under the model );
the result is the next sampler. T -> infinity is the exact maximum-likelihood refit (finite statistics only).
Also the one-line version: p' = n_long / (N + a).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "photonsim" / "src"))
import separation as SEP

G = 400; u = np.linspace(np.log(0.2), np.log(120), G); du = u[1] - u[0]; Lg = np.exp(u)
def truth_density(p=0.02):
    g = lambda m, s: np.exp(-0.5 * ((u - np.log(m)) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    d = (1 - p) * g(SEP.BULK_M, SEP.BULK_S) + p * g(SEP.TAIL_M, SEP.TAIL_S)
    return d / d.sum()
P0 = truth_density()
m0 = (P0 * u).sum(); s0 = np.sqrt((P0 * (u - m0) ** 2).sum()); z = (u - m0) / s0
K = 40; cu = np.linspace(u[0], u[-1], K); wu = cu[1] - cu[0]
B = np.concatenate([z[:, None], (z[:, None] ** 2 - 1) / np.sqrt(2), np.exp(-0.5 * ((u[:, None] - cu) / wu) ** 2)], 1)      # [G, 2 + K]
C0 = (B * P0[:, None]).T @ B - np.outer(B.T @ P0, B.T @ P0)
ETA = 1.0 / np.linalg.eigvalsh(C0)[-1]
LONG = Lg > SEP.CUT_M
N, R, SEEDS = 4096, 20, 16

def fit(target_mean, T):
    th = np.zeros(B.shape[1])
    for _ in range(T):
        lp = B @ th; p = np.exp(lp - lp.max()); p /= p.sum()
        th += ETA * (target_mean - B.T @ p)
    lp = B @ th; p = np.exp(lp - lp.max()); return p / p.sum()

def chain(T, seed):
    rng = np.random.default_rng(seed); p = P0.copy(); out = {"tail": [], "dens": {}}
    for k in range(R + 1):
        idx = rng.choice(G, size=N, p=p)                     # the N separations of this generation's training set
        p = fit(B[idx].mean(0), T)
        out["tail"].append(float(p[LONG].sum()))
        if k in (0, 5, 10, 20):
            out["dens"][str(k)] = (p / du).tolist()
    return out

if __name__ == "__main__":
    res = {"u": u.tolist(), "truth": (P0 / du).tolist(), "N": N, "K": K, "eta": ETA, "T": {}, "truth_tail": float(P0[LONG].sum())}
    ev = np.linalg.eigvalsh(C0); print(f"modes {B.shape[1]}; step {ETA:.2f}; Fisher eigenvalues: largest {ev[-1]:.3f}, median {np.median(ev):.2e}, smallest {ev[0]:.2e}; true long share {res['truth_tail']:.4f}")
    for T in (100, 300, 1000, 3000, 10000, 30000):
        cs = [chain(T, 500 + s) for s in range(SEEDS)]
        t = np.array([c["tail"] for c in cs])
        res["T"][str(T)] = {"median": np.median(t, 0).tolist(), "lo": np.percentile(t, 16, 0).tolist(), "hi": np.percentile(t, 84, 0).tolist(),
                            "dens": {k: np.mean([c["dens"][k] for c in cs], 0).tolist() for k in ("0", "5", "10", "20")}}
        print(f"T {T:6d} long share [%], median of {SEEDS}: " + " ".join(f"g{k} {100 * np.median(t[:, k]):.2f}" for k in (0, 1, 2, 5, 10, 15, 20)), flush=True)
    open(sys.argv[1], "w").write(json.dumps(res))
