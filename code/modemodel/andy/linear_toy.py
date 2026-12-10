"""Textbook renderer: a Poisson model that is linear in its weights, retrained on its own output.

  python linear_toy.py OUT.json

Light is a profile over cells x on the axis. The model is
    ln mu(x; L) = sum_j f_j(x) [ v_j + sum_m g_m(L) d_jm ],
with f_j fixed bumps in x (and a constant), g_m a partition of unity over bins of u = ln(1 + L): a profile v shared by
all L plus a correction d per L bin. It is linear in the weights (v, d). The truth is inside the model: a bump of light
at 0 and one at L (half the light each when they are distinct). Each round the model is trained from the same start
(v = constant at the data's mean, d = 0) by T steps of gradient descent on the Poisson likelihood of the expected
counts of the previous round at N sources (no photon noise). The shared profile is exercised by every source and is
learned first; the correction for an L bin is learned at a speed set by the share of sources in that bin.
Measured: the response at 40 m (least-squares slope of profile(40 m) - profile(0.2 m) on the truth's) and the light at
40 m over the truth. For some chains the linear theory is evaluated: w_T = w* - (I - eta H)^T (w* - w0), with w* the
previous round's weights and H the Fisher matrix at w* on this round's sources.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
np.seterr(all="ignore")

X = np.linspace(-10, 70, 41)                                   # cells, 2 m
CX = np.arange(-10, 71, 5.0); J0 = int(np.argmin(abs(CX)))     # bumps in x every 5 m
FX = np.concatenate([np.exp(-0.5 * ((X[:, None] - CX) / 3.0) ** 2), np.ones((len(X), 1))], 1)      # [cells, KX + 1]
U = lambda L: np.log1p(L)
KU = 48; CU = np.linspace(U(0.2), U(100), KU); DU = CU[1] - CU[0]
B = 5.0


def gu(L):
    g = np.exp(-0.5 * ((U(np.atleast_1d(L))[:, None] - CU) / (0.7 * DU)) ** 2)
    return g / g.sum(1, keepdims=True)                                                             # [n, KU]


D_TRUE = np.zeros((KU, FX.shape[1]))
for m in range(KU):
    j = min(J0 + int(round(np.expm1(CU[m]) / 5.0)), len(CX) - 1)
    if j == J0:
        D_TRUE[m, J0] = B
    else:
        D_TRUE[m, J0] = D_TRUE[m, j] = B + np.log(0.5)
V_TRUE = np.zeros(FX.shape[1]); V_TRUE[-1] = -B


def prof(v, d, G):
    return np.exp((G @ d + v) @ FX.T)                                                              # [n, cells]


def design(kind, n, rng):
    if kind == "flat":
        return np.exp(rng.uniform(np.log(0.2), np.log(100), n))
    f = float(kind.split(":")[1])
    tail = rng.uniform(size=n) < f
    z = rng.normal(size=n)
    return np.exp(np.where(tail, np.log(40) + 0.2 * z, np.log(2) + 0.6 * z))


G02, G40 = gu(0.2), gu(40.0)
T02, T40 = prof(V_TRUE, D_TRUE, G02)[0], prof(V_TRUE, D_TRUE, G40)[0]


def score(v, d):
    a, b = prof(v, d, G02)[0], prof(v, d, G40)[0]
    dd, dt = b - a, T40 - T02
    return float(dd @ dt / (dt @ dt)), float(b.sum() / T40.sum())


def train(G, Y, T, eta):
    v = np.zeros(FX.shape[1]); v[-1] = np.log(Y.mean()); d = np.zeros((KU, FX.shape[1]))
    n = Y.size
    for _ in range(T):
        R = (prof(v, d, G) - Y) @ FX / n                       # [n, KX+1]
        v -= eta * R.sum(0); d -= eta * (G.T @ R)
    return v, d


def flat_phi(G):
    """Explicit feature matrix [n*cells, (1 + KU)(KX + 1)] for the theory."""
    A = np.concatenate([np.ones((len(G), 1)), G], 1)           # [n, 1 + KU]
    return (A[:, None, :, None] * FX[None, :, None, :]).reshape(len(G) * len(X), -1)


def chain(kind, n, T, eta, rounds, seed, fixed=False, theory=False):
    rng = np.random.default_rng(seed)
    L = design(kind, n, rng); G = gu(L); Y = prof(V_TRUE, D_TRUE, G)
    out, v, d = [], V_TRUE, D_TRUE
    for k in range(rounds + 1):
        if k > 0:
            if not fixed:
                L = design(kind, n, rng); G = gu(L)
            Y = prof(v, d, G)
        r = {"tail_n": int((L > 20).sum())}
        if theory:
            Phi = flat_phi(G); ws = np.concatenate([v[None], d]).ravel()
            w0 = np.zeros_like(ws); w0[FX.shape[1] - 1] = np.log(Y.mean())
            lam, V = np.linalg.eigh((Phi * Y.ravel()[:, None]).T @ Phi / Y.size)
            wt = (ws - V @ ((1 - eta * lam) ** T * (V.T @ (ws - w0)))).reshape(1 + KU, -1)
            r["s_theory"] = score(wt[0], wt[1:])[0]
        v, d = train(G, Y, T, eta)
        r["s"], r["light"] = score(v, d)
        out.append(r)
    return out


def _job(a):
    kw, seed, R = a
    return chain(seed=seed, rounds=R, **kw)


if __name__ == "__main__":
    res, R, N, SEEDS = {}, 20, 256, 8
    Lt = design("tail:0.02", 2048, np.random.default_rng(99)); Phi = flat_phi(gu(Lt)); Yt = prof(V_TRUE, D_TRUE, gu(Lt)).ravel()
    lam = np.linalg.eigvalsh((Phi * Yt[:, None]).T @ Phi / Yt.size); ETA = 1.0 / lam[-1]
    pos = lam[lam > 1e-9 * lam[-1]]
    print(f"weights {Phi.shape[1]}; step size {ETA:.3f}; Fisher eigenvalues under the 2% design: largest {lam[-1]:.3f}, median of the non-zero ones {np.median(pos):.2e}, smallest non-zero {pos[0]:.2e}")
    res["eta"] = ETA
    arms = {}
    for T in (300, 1000, 3000, 10000):
        arms[f"tail 2%, T={T}"] = dict(kind="tail:0.02", n=N, T=T, eta=ETA, theory=T <= 3000)
    for T in (300, 1000, 3000):
        arms[f"flat, T={T}"] = dict(kind="flat", n=N, T=T, eta=ETA)
    for f in (0.005, 0.01, 0.05, 0.1, 0.26):
        arms[f"tail {100 * f:g}%, T=1000"] = dict(kind=f"tail:{f}", n=N, T=1000, eta=ETA)
    for T in (300, 1000, 3000):
        arms[f"tail 2%, T={T}, fixed"] = dict(kind="tail:0.02", n=N, T=T, eta=ETA, fixed=True, theory=T <= 1000)
    jobs = [(tag, s) for tag in arms for s in range(SEEDS)]
    with ProcessPoolExecutor(9) as ex:
        outs = list(ex.map(_job, [({**arms[tag], "theory": arms[tag].get("theory", False) and s < 2}, s, R) for tag, s in jobs]))
    for (tag, s), o in zip(jobs, outs):
        res.setdefault(tag, []).append(o)
    for tag in arms:
        rs = res[tag]
        s = np.array([[r["s"] for r in c] for c in rs]); l = np.array([[r["light"] for r in c] for c in rs])
        line = (f"{tag:24s} s: r0 {s[:,0].mean():.3f} r1 {s[:,1].mean():.3f} r2 {s[:,2].mean():.3f} r5 {s[:,5].mean():.3f} r10 {s[:,10].mean():.3f} "
                f"r20 {s[:,20].mean():.3f} (sd {s[:,20].std():.3f}) | light r0 {l[:,0].mean():.3f} r1 {l[:,1].mean():.3f} r5 {l[:,5].mean():.3f} r20 {l[:,20].mean():.3f} (sd {l[:,20].std():.3f})")
        th = [c for c in rs if "s_theory" in c[0]]
        if th:
            a = np.array([[r["s_theory"] for r in c] for c in th]); b = np.array([[r["s"] for r in c] for c in th])
            line += f" | theory r0 {a[:,0].mean():.3f} r1 {a[:,1].mean():.3f} r5 {a[:,5].mean():.3f} r20 {a[:,20].mean():.3f}; max |theory - run| {np.abs(a - b).max():.3f}"
        print(line, flush=True)
    # a renderer not told L: the shared profile only, fit to convergence under the 2% design
    L = design("tail:0.02", 4096, np.random.default_rng(0)); Y = prof(V_TRUE, D_TRUE, gu(L)); avg = Y.mean(0)
    v = np.zeros(FX.shape[1]); v[-1] = np.log(avg.mean())
    for _ in range(200):
        mu = np.exp(FX @ v); v -= np.linalg.solve((FX * mu[:, None]).T @ FX + 1e-9 * np.eye(len(v)), FX.T @ (mu - avg))
    blind = np.exp(FX @ v)
    res["blind"] = {"share_beyond_30_model": float(blind[X > 30].sum() / blind.sum()), "share_beyond_30_average": float(avg[X > 30].sum() / avg.sum()),
                    "light_ratio": float(blind.sum() / avg.sum())}
    print("renderer not told L:", res["blind"])
    open(sys.argv[1], "w").write(json.dumps(res))
