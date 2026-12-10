"""Figure: sampler-only chains with fresh real data (sampler_alpha.py output).

  python plot_sampler_alpha.py IN.json OUT.png

(a) long share / truth against generation: median over seeds, each alpha (no spread bands).
    Dashed: floor c alpha / (1 - c (1 - alpha)) of Prop. 5, with c FITTED by least squares to the plateau
    (median over seeds, averaged over generations K-9..K) for alpha in {0.1, 0.25, 0.5}.
(b) plateau against alpha: median over seeds averaged over generations K-9..K, error bar the 16th to 84th
    percentile of that quantity over 2000 bootstrap resamples of the seeds (c refit in each resample), with the
    floor as a curve. Numbers are printed, incl. the generation-0 one-step c for comparison.
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1])); OUT = sys.argv[2]
f = 0.02
A = sorted({c["alpha"] for c in d["chains"]})
COL = {0: "0.35", 0.05: "C1", 0.1: "C2", 0.25: "C0", 0.5: "C4"}
T = {a: 100 * np.array([c["tail"] for c in d["chains"] if c["alpha"] == a]) / f for a in A}   # [seeds, gens]
K = T[A[0]].shape[1] - 1
c0 = float(np.mean(np.concatenate([T[a][:, 0] for a in A]))) / 100      # one-step c from generation 0 (old choice)
floor = lambda a, c: c * a / (1 - c * (1 - a))
P = slice(K - 9, K + 1)                                                    # plateau window, gens 31-40 for K = 40
plat = lambda t: float(np.mean(np.median(t, 0)[P]))                        # median over seeds, averaged over window
CG = np.linspace(0.5, 0.999, 4991)
def fitc(pl, fa):                                                          # least squares in percent of truth
    a = np.array(fa); y = np.array([pl[x] for x in fa])
    r = ((100 * floor(a[None, :], CG[:, None]) - y[None, :]) ** 2).sum(1)
    return float(CG[np.argmin(r)])
FIT = [0.1, 0.25, 0.5]; FIT5 = [0.05, 0.1, 0.25, 0.5]
PL = {a: plat(T[a]) for a in A}
c = fitc(PL, FIT); c5 = fitc(PL, FIT5)
boot = np.random.default_rng(0); NB = 2000
BP = {a: np.empty(NB) for a in A}; BC = np.empty(NB); BC5 = np.empty(NB)
for b in range(NB):
    pb = {}
    for a in A:
        t = T[a]; pb[a] = BP[a][b] = plat(t[boot.integers(0, len(t), len(t))])
    BC[b] = fitc(pb, FIT); BC5[b] = fitc(pb, FIT5)
print(f"one-step c (gen 0, mean over all seeds/alphas) = {c0:.3f}")
print(f"fitted c (alpha 0.1,0.25,0.5) = {c:.3f}  bootstrap 16-84% [{np.percentile(BC, 16):.3f}, {np.percentile(BC, 84):.3f}]  sd {BC.std():.3f}")
print(f"fitted c incl. alpha 0.05      = {c5:.3f}  bootstrap 16-84% [{np.percentile(BC5, 16):.3f}, {np.percentile(BC5, 84):.3f}]  sd {BC5.std():.3f}")
for a in A:
    if a > 0:
        ci = float(CG[np.argmin(np.abs(100 * floor(a, CG) - PL[a]))])
        print(f"  alpha {a}: c solving floor = plateau exactly: {ci:.3f}")

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 8,
                     "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.linewidth": 0.7,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.36), gridspec_kw={"width_ratios": [1.5, 1]})
k = np.arange(K + 1)
for a in A:
    t = T[a]; lab = rf"$\alpha={a:g}$"
    ax[0].plot(k, np.median(t, 0), color=COL[a], lw=1.6, label=lab)
    if a > 0:
        ax[0].axhline(100 * floor(a, c), color=COL[a], ls="--", lw=0.9)
    md = PL[a]; lo, hi = np.percentile(BP[a], [16, 84])
    ps = np.mean(t[:, P], 1)                                               # per-seed plateau (mean of window)
    slo, shi = np.percentile(ps, [16, 84])                                 # seed-to-seed spread of one chain's plateau
    ax[1].errorbar([a], [md], yerr=[[max(md - slo, 0)], [max(shi - md, 0)]], fmt="o", color=COL[a], ms=5, capsize=2, lw=1)
    print(f"alpha {a:<5} gen0 {np.median(t[:, 0]):5.1f}  gen{K} {np.median(t[:, K]):5.1f}  plateau(mean gens {K-9}-{K} of median) {md:5.1f}"
          f" +- [{lo:5.1f}, {hi:5.1f}] (bootstrap 16-84)  seed spread 16-84: per-seed window mean [{np.percentile(ps, 16):5.1f}, {np.percentile(ps, 84):5.1f}]"
          f"  gen{K} [{np.percentile(t[:, K], 16):5.1f}, {np.percentile(t[:, K], 84):5.1f}]  floor(c fit) {100 * floor(a, c):5.1f}  floor(c0) {100 * floor(a, c0):5.1f}")
ag = np.linspace(0, 0.55, 200)
ax[1].plot(ag, 100 * floor(ag, c), color="0.4", ls="--", lw=1.0, label=f"floor, $c={c:.2f}$ (fitted)")
for i in (0, 1):
    ax[i].axhline(100, color="0.75", lw=0.8); ax[i].set_ylim(0, 130)
    ax[i].text(0.0, 1.02, f"({'ab'[i]})", transform=ax[i].transAxes, va="bottom", fontsize=9, fontweight="bold")
ax[0].set_xlabel("generation"); ax[0].set_ylabel("long share / truth [%]"); ax[0].set_xlim(0, K); ax[0].set_xticks(range(0, K + 1, 5 if K <= 20 else 10))
ax[1].set_xlabel(r"fraction from the true law $\alpha$"); ax[1].set_xlim(-0.03, 0.55)
ax[1].set_ylabel(f"plateau, gen. {K-9}-{K} [%]")
h, l = ax[0].get_legend_handles_labels(); h2, l2 = ax[1].get_legend_handles_labels()
fig.legend(h + h2, l + l2, frameon=False, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=0.8, fontsize=6.5)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT, dpi=300)
print(f"c fit = {c:.3f}, c0 = {c0:.3f}, {T[A[0]].shape[0]} seeds, {K} generations")
