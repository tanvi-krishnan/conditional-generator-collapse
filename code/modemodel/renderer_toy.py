"""Small, fast version of the mode-model renderer chain (andy/solvable_shape.py) for the Colab notebook.

Same renderer, truth, step size and arms as solvable_shape.py; two changes make it run in about a minute on a CPU:
  * the N separations of a generation are binned on a grid of NB points in u = ln(1 + L) and trained as weighted
    rows (the loss is a sum over events, and events in one bin have the same bump features up to the bin width);
  * all chains are trained at once as one batch of arrays.
Defaults are smaller than in the paper (T = 10 000 steps instead of 40 000, one seed instead of four).

Arms, the renderer told L = 40 m after every generation:
  common     separations log-uniform from 0.2 to 100 m
  rare       separations from the true law (2% long), every generation: the sampler held
  measured   separations from what the retrained network sampler produced at that generation: the coupling
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "andy"))
import linear_toy as LT

ARMS = ("common", "rare", "measured")
FX, FXT = LT.FX, LT.FX.T.copy()


def step_size():
    """eta = 1 / largest curvature of the loss at the truth, as in solvable_shape.py."""
    Lt = LT.design("tail:0.02", 2048, np.random.default_rng(99))
    Phi = LT.flat_phi(LT.gu(Lt)); Yt = LT.prof(LT.V_TRUE, LT.D_TRUE, LT.gu(Lt)).ravel()
    return 1.0 / np.linalg.eigvalsh((Phi * Yt[:, None]).T @ Phi / Yt.size)[-1]


def train_batch(Gs, Ys, ws, T, eta):
    """Train C renderers at once from scratch by T gradient steps, as LT.train does for one.
    Gs [C, M, KU] bump features of the binned separations, Ys [C, M, cells] targets, ws [C, M] counts (0 = padding)."""
    C = Gs.shape[0]; n = ws.sum(1) * Ys.shape[2]
    v = np.zeros((C, FX.shape[1])); v[:, -1] = np.log((ws[..., None] * Ys).sum((1, 2)) / n)
    d = np.zeros((C, LT.KU, FX.shape[1]))
    GT = np.transpose(Gs, (0, 2, 1)).copy(); W = ws[..., None] / n[:, None, None]
    for _ in range(T):
        R = (W * (np.exp((Gs @ d + v[:, None, :]) @ FXT) - Ys)) @ FX
        v -= eta * R.sum(1); d -= eta * (GT @ R)
    return v, d


class Designs:
    """Draws the separations of each arm. hist_path: the retrained network sampler's histograms of L (sampler_hist.json)."""
    KS = (0, 5, 10, 15, 20)

    def __init__(self, hist_path):
        self.H = json.load(open(hist_path)); self.E = np.array(self.H["edges"])

    def _draw(self, p, n, rng):
        p = np.asarray(p, float); p = p / p.sum(); b = rng.choice(len(p), size=n, p=p)
        return np.clip(np.exp(rng.uniform(np.log(self.E[b]), np.log(self.E[b + 1]))), 0.2, 100.0)

    def _hist_at(self, k):          # histograms are saved every 5 generations: interpolate between them
        lo = max(x for x in self.KS if x <= k); hi = min(x for x in self.KS if x >= k)
        a, b = np.array(self.H["hist"][f"thin|{lo}"]), np.array(self.H["hist"][f"thin|{hi}"])
        return a if hi == lo else a + (b - a) * (k - lo) / (hi - lo)

    def __call__(self, arm, k, n, rng):
        if arm == "common":
            return LT.design("flat", n, rng)
        return self._draw(self.H["hist"]["truth"] if arm == "rare" else self._hist_at(k), n, rng)


def run(hist_path, T=10000, N=1024, seeds=1, rounds=20, nb=100, arms=ARMS):
    """Response to L at 40 m per generation: {arm: array [seeds, rounds + 1]}."""
    ug = np.linspace(LT.U(0.2), LT.U(100), nb); eta = step_size(); design = Designs(hist_path)
    jobs = [(a, s) for a in arms for s in range(seeds)]; rngs = [np.random.default_rng(1000 + s) for _, s in jobs]
    C = len(jobs); v = np.tile(LT.V_TRUE, (C, 1)); d = np.tile(LT.D_TRUE, (C, 1, 1)); resp = np.zeros((C, rounds + 1))
    for k in range(rounds + 1):
        bins = []
        for (a, _), rng in zip(jobs, rngs):
            b = np.clip(np.rint((LT.U(design(a, k, N, rng)) - ug[0]) / (ug[1] - ug[0])).astype(int), 0, nb - 1)
            idx, w = np.unique(b, return_counts=True); bins.append((np.expm1(ug[idx]), w.astype(float)))
        M = max(len(w) for _, w in bins)
        Gs = np.zeros((C, M, LT.KU)); ws = np.zeros((C, M)); Ys = np.ones((C, M, len(LT.X)))
        for c, (Lb, w) in enumerate(bins):        # targets: the previous generation's renderer (generation 0: the truth)
            m = len(w); Gs[c, :m] = LT.gu(Lb); ws[c, :m] = w; Ys[c, :m] = LT.prof(v[c], d[c], Gs[c, :m])
        v, d = train_batch(Gs, Ys, ws, T, eta)
        resp[:, k] = [LT.score(v[c], d[c])[0] for c in range(C)]
    return {a: resp[[i for i, (b, _) in enumerate(jobs) if b == a]] for a in arms}
