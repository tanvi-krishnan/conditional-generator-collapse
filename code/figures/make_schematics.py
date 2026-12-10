"""Schematic figures for the paper: the self-training pipeline and the modes of the mode model.

  python make_schematics.py OUT_DIR      (run from 9520_collapse/talk, next to modemodel.py)
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modemodel"))
import modemodel as M                                                           # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "legend.frameon": False, "savefig.dpi": 300})
BLUE, ORANGE, GREEN, GREY, INK = "#3861a6", "#e07b00", "#2a9d5c", "#6e6e6e", "#1a1a1a"

# printed aspect (height / width after tight cropping) of each figure as it was in the paper before the redraw:
# the figure is shrunk in height until it matches, so the text grows but the printed figure does not
TARGET = {"fig_controls": 0.327, "fig_coupling": 0.347, "fig_fixedL": 0.307, "fig_modeA": 0.298, "fig_modeB": 0.422,
          "fig_setup": 0.331, "fig_modes": 0.426, "fig_pipeline": 0.354}


def fit_aspect(fig, name):
    if name not in TARGET:
        return
    for _ in range(6):
        bb = fig.get_tightbbox(fig.canvas.get_renderer()); w, h = bb.width, bb.height
        if abs(h / w - TARGET[name]) < 0.002:
            break
        W, H = fig.get_size_inches(); H = H + TARGET[name] * w - h
        fig.set_size_inches(W, H)
        if getattr(fig, "_tl_in", None):
            fig.subplots_adjust(top=1 - fig._tl_in / H)
    print(name, "aspect", round(h / w, 3), "target", TARGET[name], "height", round(fig.get_size_inches()[1], 2))



# ------------------------------------------------------------------ pipeline
fig, ax = plt.subplots(figsize=(4.675, 1.655)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")


def box(x, y, w, h, text, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, linespacing=1.15)


def arrow(x0, y0, x1, y1, c=INK):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0))


W, H = 2.6, 0.85
box(0.2, 2.45, W, H, "physics law\n" r"$\pi_0(\theta)$", "#eeeeee", GREY)
box(3.7, 2.45, W, H, "full simulation\n(PPC)", "#eeeeee", GREY)
box(7.1, 2.45, 2.8, H, "true events\n" r"$(\theta, n)$", "#eeeeee", GREY)
box(0.2, 1.0, W, H, "sampler\n" r"$\pi_k(\theta)$", "#dbe5f5", BLUE)
box(3.7, 1.0, W, H, "renderer\n" r"$\mu_k(\theta)$", "#fbe6cc", ORANGE)
box(7.1, 1.0, 2.8, H, "generated events\n" r"$(\theta, n)$", "#eeeeee", GREY)
arrow(2.8, 2.875, 3.7, 2.875); arrow(6.3, 2.875, 7.1, 2.875)
arrow(2.8, 1.425, 3.7, 1.425); ax.text(3.25, 1.5, r"$\theta$", ha="center", fontsize=7.5)
arrow(6.3, 1.425, 7.1, 1.425); ax.text(6.7, 1.5, r"$n$", ha="center", fontsize=7.5)
# generation 0: true events train both parts
ax.plot([8.5, 8.5], [2.45, 2.15], color=GREY, lw=1.4); ax.plot([1.5, 8.5], [2.15, 2.15], color=GREY, lw=1.4)
arrow(1.5, 2.15, 1.5, 1.85, GREY); arrow(5.0, 2.15, 5.0, 1.85, GREY)
ax.text(6.75, 2.15, "generation 0", ha="center", va="center", color=GREY, fontsize=7, bbox=dict(fc="white", ec="none", pad=1.0))
# generation k + 1: generated events train both parts
ax.plot([8.5, 8.5], [1.0, 0.5], color=GREEN, lw=1.4); ax.plot([1.5, 8.5], [0.5, 0.5], color=GREEN, lw=1.4)
arrow(1.5, 0.5, 1.5, 1.0, GREEN); arrow(5.0, 0.5, 5.0, 1.0, GREEN)
ax.text(5.0, 0.38, r"generation $k+1$: trained only on the events of generation $k$", ha="center", va="top", color=GREEN, fontsize=7)
fit_aspect(fig, "fig_pipeline"); fig.savefig(OUT / "fig_pipeline.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote fig_pipeline")
if len(sys.argv) > 2 and sys.argv[2] == "pipeline_only":
    sys.exit(0)

# ------------------------------------------------------------------ modes of the mode model
B = M.sampler_basis(); truth = M.truth_pdf()
target = B @ truth * M.DU                                    # mean of each mode under the truth (infinite sample)
# fixed cache, independent of OUT: the 30000-step fit is done once and reused by every run
CACHE = Path(__file__).resolve().parents[2] / "results" / "modemodel" / "modes_theta_T30000.npy"
CACHE.parent.mkdir(parents=True, exist_ok=True)
if CACHE.exists():
    th = np.load(CACHE)
else:
    th = np.zeros(len(B))
    for _ in range(30000):
        lp = th @ B; lp -= lp.max(); p = np.exp(lp); p /= p.sum()
        th += 0.3 * (target - B @ p)
    np.save(CACHE, th)
lz = np.log(np.exp(th @ B).sum() * M.DU)
L = np.exp(M.U)
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.34), gridspec_kw={"wspace": 0.28})
ax = axs[0]
for j in range(len(B)):
    ax.plot(L, th[j] * B[j], color=GREY, lw=0.6, alpha=0.8, label=r"weighted modes $\theta_j b_j(L)$" if j == 0 else None)
ax.axhline(-lz, color=GREY, lw=1.0, ls="--", label=r"normalisation $-\log Z$")
ax.plot(L, th @ B - lz, color=BLUE, lw=2, label=r"their sum: $\log\pi(L)$")
ax.plot(L, np.log(truth), color=INK, lw=1.2, ls=":", label="truth")
ax.set_xscale("log"); ax.set_xlim(0.2, 100); ax.set_ylim(-9, 7.5); ax.set_yticks(range(-8, 1, 2))
ax.set_xlabel("separation $L$ [m]"); ax.set_ylabel(r"$\log\pi(L)$ (per unit $\ln L$)"); ax.legend(loc="upper left", fontsize=6, handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)
ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
ax = axs[1]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "modemodel" / "andy"))
import linear_toy as LT                                                         # Andy's renderer (WARD photonsim/checks)
xf = np.linspace(-10, 70, 801)
FF = np.concatenate([np.exp(-0.5 * ((xf[:, None] - LT.CX) / 3.0) ** 2), np.ones((len(xf), 1))], 1)    # [x, 18], his modes
w40 = LT.V_TRUE + (LT.gu(40.0) @ LT.D_TRUE)[0]; w2 = LT.V_TRUE + (LT.gu(2.0) @ LT.D_TRUE)[0]
for j in range(len(LT.CX)):
    ax.plot(xf, w40[j] * FF[:, j], color=GREY, lw=0.7, label=r"weighted modes $w_j f_j(x)$, $L$ = 40 m" if j == 0 else None)
ax.axhline(w40[-1], color=GREY, lw=1.0, ls="--", label="constant mode")
ax.plot(xf, FF @ w40, color=ORANGE, lw=2, label=r"their sum: $\log\mu(x; L)$, $L$ = 40 m")
ax.plot(xf, FF @ w2, color=BLUE, lw=2, label=r"$\log\mu(x; L)$, $L$ = 2 m")
ax.set_xlim(-10, 70); ax.set_ylim(-6, 12); ax.set_yticks(range(-4, 5, 2))
ax.set_xlabel("position $x$ along the axis [m]"); ax.set_ylabel(r"$\log\mu(x; L)$"); ax.legend(loc="upper right", fontsize=6, handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)
ax.text(0.0, 1.02, "(b)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
fit_aspect(fig, "fig_modes"); fig.savefig(OUT / "fig_modes.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote fig_modes")
