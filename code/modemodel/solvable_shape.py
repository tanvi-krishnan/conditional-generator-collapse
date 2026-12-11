"""Solvable renderer (linear_toy.py) with the pattern measures of the talk, and fed with the neural sampler's separations.

  python solvable_shape.py SAMPLER_HIST.json OUT.json

Arms, 20 generations each, the renderer told L = 40 m after every training:
  common     separations log-uniform 0.2 to 100 m
  rare       separations drawn from the true law (2% long), every generation
  measured   separations drawn from what the neural sampler of the thinning chain produced at that generation
Stored per generation: share of the light in the second blob (beyond 25 m), light in the gap (14 to 26 m) over the true
total, the least-squares response, the share of light in the wrong place (total variation from the truth), and the profile at generations 0, 10, 20.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import linear_toy as LT

H = json.loads(open(sys.argv[1]).read())
E = np.array(H["edges"]); KS = [0, 5, 10, 15, 20]
N, T, R, SEEDS = 1024, 40000, 20, 4
GAP, SECOND = (LT.X > 14) & (LT.X < 26), LT.X > 25


def draw_hist(p, n, rng):
    p = np.asarray(p, dtype=float); p = p / p.sum()
    b = rng.choice(len(p), size=n, p=p)
    return np.clip(np.exp(rng.uniform(np.log(E[b]), np.log(E[b + 1]))), 0.2, 100.0)


def hist_at(k):
    lo = max(x for x in KS if x <= k); hi = min(x for x in KS if x >= k)
    a, b = np.array(H["hist"][f"thin|{lo}"]), np.array(H["hist"][f"thin|{hi}"])
    return a if hi == lo else a + (b - a) * (k - lo) / (hi - lo)


def design(arm, k, rng):
    if arm == "common":
        return LT.design("flat", N, rng)
    return draw_hist(H["hist"]["truth"] if arm == "rare" else hist_at(k), N, rng)


def chain(a):
    arm, seed, eta = a
    rng = np.random.default_rng(1000 + seed)
    out, v, d = [], LT.V_TRUE, LT.D_TRUE
    for k in range(R + 1):
        L = design(arm, k, rng); G = LT.gu(L); Y = LT.prof(v, d, G)
        v, d = LT.train(G, Y, T, eta)
        b = LT.prof(v, d, LT.G40)[0]
        r = {"tail": float(np.mean(L > 20)), "second": float(b[SECOND].sum() / b.sum()), "gap": float(b[GAP].sum() / LT.T40.sum()), "s": LT.score(v, d)[0],
             "tv": 0.5 * float(np.abs(b / b.sum() - LT.T40 / LT.T40.sum()).sum())}
        if k in (0, 10, 20):
            r["prof"] = b.tolist()
        out.append(r)
    return out


if __name__ == "__main__":
    Lt = LT.design("tail:0.02", 2048, np.random.default_rng(99)); Phi = LT.flat_phi(LT.gu(Lt)); Yt = LT.prof(LT.V_TRUE, LT.D_TRUE, LT.gu(Lt)).ravel()
    eta = 1.0 / np.linalg.eigvalsh((Phi * Yt[:, None]).T @ Phi / Yt.size)[-1]
    jobs = [(arm, s, eta) for arm in ("common", "rare", "measured") for s in range(SEEDS)]
    with ProcessPoolExecutor(9) as ex:
        outs = list(ex.map(chain, jobs))
    res = {"x": LT.X.tolist(), "truth40": LT.T40.tolist(), "truth_second": float(LT.T40[SECOND].sum() / LT.T40.sum()),
           "truth_gap": float(LT.T40[GAP].sum() / LT.T40.sum()), "N": N, "T": T, "arms": {}}
    for (arm, s, _), o in zip(jobs, outs):
        res["arms"].setdefault(arm, []).append(o)
    for arm, cs in res["arms"].items():
        m = lambda q, k: np.mean([c[k][q] for c in cs])
        print(f"{arm:9s} second blob / truth: " + " ".join(f"g{k} {m('second', k) / res['truth_second']:.2f}" for k in (0, 1, 2, 5, 10, 15, 20)) +
              "  | long share " + " ".join(f"{100 * m('tail', k):.1f}" for k in (0, 5, 10, 15, 20)) + f" | gap g0 {m('gap', 0):.3f} g20 {m('gap', 20):.3f} (truth {res['truth_gap']:.3f})" + " | light in the wrong place " + " ".join(f"g{k} {m('tv', k):.3f}" for k in (0, 1, 2, 5, 10, 15, 20)), flush=True)
    open(sys.argv[2], "w").write(json.dumps(res))
