"""Print-size version of make_paper_figs_seeds.py (5.5 in wide, 7-8.5 pt). Mode A = old block with the scatter."""
"""Figures and quoted numbers for the paper (9520_collapse/paper).

  python make_paper_figs.py OUT_DIR

Inputs (all under 9520_collapse):
  andy_ward/chains_dec4/<chain>/round<k>/sep.json   per-round light at fixed L (copied from WARD, Dec 4)
  andy_ward/scratch_dec4/*.json                     Andy's summaries: profiles, sampler_hist, control_test, scans
  andy_ward/ref_overlay/L{2,40}/E1e5/fluka/          PPC reference maps (setup figure)
  modemodel/sampler_final.json, renderer_final.json the mode model (modemodel.py)
Writes fig_setup, fig_modeA, fig_modeB, fig_controls, fig_coupling, fig_fixedL (.png) and numbers.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

B = Path(__file__).resolve().parents[2] / "results"           # repo results/ folder
A, SC, MM = B / "chains_dec4", B / "scratch_dec4", B / "modemodel"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CH = {"thin": "f0.02_s0_steps8000", "held": "hold_tail_0.02_s0_steps8000", "flat": "hold_loguniform_0.2_100_s0_steps8000",
      "fixedL": "hold_tail_0.02_s0_steps8000_fixedL"}
COL = {"ppc": "#1a1a1a", "held": "#e07b00", "thin": "#2a9d5c", "flat": "#3861a6", "fixedL": "#8e44ad", "grey": "#6e6e6e",
       "es": "#d62728", "s600": "#3861a6"}
LAB = {"held": "long $L$ rare, sampler held", "thin": "long $L$ rare, sampler retrained", "flat": "long $L$ common",
       "fixedL": "long $L$ rare, each source keeps its $L$"}
DASH = (0, (5, 2.2))
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "legend.frameon": False, "savefig.dpi": 300})
NUM = {}


def tag(ax, t, x=None, y=None):
    """Panel letter above the top-left corner, outside the axes, so it never meets a legend."""
    ax.text(0.0, 1.02, t, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")


def toplegend(fig, handles, labels, ncol, top=0.80, y=1.0):
    """One legend for all panels, above them. The axes shrink to make room, so the figure keeps its printed size."""
    fig.subplots_adjust(top=top); fig._tl_in = (1 - top) * fig.get_size_inches()[1]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=7, columnspacing=1.2, handlelength=2.0)


def gen_axis(ax, last=20):
    ax.set_xlim(0, last); ax.set_xticks(range(0, last + 1, 5)); ax.set_xticks(range(0, last + 1), minor=True)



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


def save(fig, name):
    fit_aspect(fig, name)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def rounds(chain):
    d = A / CH[chain]
    ks = sorted(int(p.name[5:]) for p in d.glob("round*") if (p / "sep.json").exists())
    return ks, [json.loads((d / f"round{k}" / "sep.json").read_text()) for k in ks]


def tv40(s):
    """Total variation between candela's and PPC's normalised near-axis profiles at L = 40 m, mean over the 3 energies."""
    v = []
    for key, c in s["cells"].items():
        if c["L"] != 40.0:
            continue
        a, b = np.asarray(c["candela"]["profile"]), np.asarray(c["ppc"]["profile"])
        v.append(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())
    return float(np.mean(v))


def light40(s):
    return float(np.mean([c["candela"]["light"] / c["ppc"]["light"] for c in s["cells"].values() if c["L"] == 40.0]))


def resp40(s):
    """Response at 40 m near the axis (as in Andy's ft_fixed.py): least-squares slope of candela's change of the near-axis light per bin between
    L = 0.2 m and L = 40 m on PPC's change, mean over the three energies (1 = all of the true dependence, 0 = none)."""
    v = []; w = np.diff(np.asarray(s["l_edges"]))                 # profiles are per metre: weight by bin width
    for E in sorted({c["E"] for c in s["cells"].values()}):
        c = {c["L"]: c for c in s["cells"].values() if c["E"] == E}
        dc = (np.asarray(c[40.0]["candela"]["profile"]) - np.asarray(c[0.2]["candela"]["profile"])) * w
        dp = (np.asarray(c[40.0]["ppc"]["profile"]) - np.asarray(c[0.2]["ppc"]["profile"])) * w
        v.append(float(dc @ dp / (dp @ dp)))
    return float(np.mean(v))


def meanl40(s, who):
    return float(np.mean([c[who]["mean_l"] for c in s["cells"].values() if c["L"] == 40.0]))


SEP = {ch: rounds(ch) for ch in CH}
for ch, (ks, ss) in SEP.items():
    NUM[f"tv40_{ch}"] = {k: tv40(s) for k, s in zip(ks, ss)}
    NUM[f"light40_{ch}"] = {k: light40(s) for k, s in zip(ks, ss)}
    NUM[f"sampler_share_{ch}"] = {k: s["sampler"]["tail_share"] for k, s in zip(ks, ss)}
    NUM[f"meanl40_{ch}"] = {k: meanl40(s, "candela") for k, s in zip(ks, ss)}
    NUM[f"resp40_{ch}"] = {k: resp40(s) for k, s in zip(ks, ss)}
NUM["meanl40_ppc"] = meanl40(SEP["held"][1][0], "ppc")
NUM["meanl_ppc_by_L"] = {str(L): float(np.mean([c["ppc"]["mean_l"] for c in SEP["held"][1][0]["cells"].values() if c["L"] == L]))
                         for L in (0.2, 2.0, 10.0, 40.0)}

# Seeds 0-9 of the held and retrained chains: seed 0 is Andy's (WARD), seed 1 ran on WARD (copied to overlay_runs/ward_s1),
# seeds 2-9 ran on Cannon (overlay_runs/9520_collapse/photonsim/data/overlay_chains). Median and 16-84% over seeds, drawn where at least MIN_SEEDS seeds exist.
SEED_DIR = {1: B / "seeds" / "ward_s1", **{s: B / "seeds" / "cannon" for s in range(2, 10)}}
MIN_SEEDS = 6


def seed_resp(ch):
    """Response at 40 m per generation for every seed of chain ch ('held' or 'thin'): {gen: [values over seeds]}."""
    out = {k: [v] for k, v in NUM[f"resp40_{ch}"].items()}
    for s, d in SEED_DIR.items():
        c = d / CH[ch].replace("_s0_", f"_s{s}_")
        for p in c.glob("round*"):
            if (p / "sep.json").exists():
                out.setdefault(int(p.name[5:]), []).append(resp40(json.loads((p / "sep.json").read_text())))
    return out


def net_seeds(ax, ch, lab):
    """Network curve: median over seeds with a 16-84% band."""
    r = seed_resp(ch); ks = [k for k in sorted(r) if len(r[k]) >= MIN_SEEDS]
    med = [float(np.median(r[k])) for k in ks]
    lo, hi = ([float(np.percentile(r[k], q)) for k in ks] for q in (16, 84))
    ax.plot(ks, med, "-", lw=1.5, color=COL[ch], label=lab)
    ax.fill_between(ks, lo, hi, color=COL[ch], alpha=0.18, lw=0)
    NUM[f"resp40_seeds_{ch}"] = {str(k): {"median": m, "lo": a, "hi": b, "n": len(r[k])} for k, m, a, b in zip(ks, med, lo, hi)}

# ------------------------------------------------------------------ Fig. 1: setup
ref = B / "ref_overlay"
fig = plt.figure(figsize=(5.5, 1.82))
gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.82, 1.0], wspace=0.08)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
maps = []
for L in ("2", "40"):
    c = ref / f"L{L}" / "E1e5" / "fluka"
    meta = json.loads((c / "meta.json").read_text())
    cells = np.load(c / "sep_ppc.npz")["cells"]
    nr, nphi, nl = meta["n_rho"], meta["n_phi"], meta["n_l"]
    re_, pe, le = (np.asarray(meta[k]) for k in ("rho_edges", "phi_edges", "l_edges"))
    V = (0.5 * (re_[1:] ** 2 - re_[:-1] ** 2))[None, None, :] * np.diff(pe)[None, :, None] * np.diff(le)[:, None, None]
    m = cells.reshape(nl, nphi, nr)
    maps.append((float(L), (m.sum(1) / V.sum(1)).T, le, re_))
top = max(m[1].max() for m in maps)
for ax, (L, plane, le, re_), t in zip(axs, maps, ("(a)", "(b)")):
    im = ax.pcolormesh(le, re_, plane, norm=LogNorm(top * 1e-3, top), cmap="Blues", rasterized=True)
    ax.set_xlim(-20, 80); ax.set_ylim(0, 15); ax.set_xticks([0, 20, 40, 60])
    for s in (0.0, L):
        ax.plot([s], [0.6], marker="^", ms=8, color=COL["held"], mec="white", mew=1, clip_on=False, zorder=5)
    tag(ax, t); ax.text(0.97, 0.95, f"$L$ = {L:g} m", transform=ax.transAxes, ha="right", va="top")
axs[1].set_yticklabels([]); axs[0].set_ylabel("distance from the axis [m]")
axs[0].set_xlabel("position along the axis [m]"); axs[0].xaxis.set_label_coords(1.04, -0.2)
cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 2])); cb.set_label("light per volume (PPC)")
ax = fig.add_subplot(gs[0, 4])
u = np.linspace(np.log(0.2), np.log(100), 800); Lg = np.exp(u)
pdf = lambda w, m, s: w * np.exp(-0.5 * ((u - np.log(m)) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * np.log(10)   # per decade
ax.fill_between(Lg, pdf(0.98, 2, 0.6), color=COL["flat"], alpha=0.35, lw=0, label="short: 98%")
ax.fill_between(Lg, pdf(0.02, 40, 0.2), color=COL["held"], alpha=0.5, lw=0, label="long: 2%")
ax.axvline(20, color=COL["grey"], lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-3, 60); ax.set_xlim(0.2, 100)
ax.set_xlabel("separation $L$ [m]"); ax.set_ylabel("density per decade")
ax.legend(loc="upper right", fontsize=6.5); tag(ax, "(c)")
for a_ in fig.axes:
    a_.tick_params(labelsize=6.5, which="both"); a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5)
    for t_ in a_.texts:
        if t_.get_text().startswith("$L$"):
            t_.set_fontsize(7)
save(fig, "fig_setup")

# ------------------------------------------------------------------ Fig. 2: mode A
sc1 = json.loads((SC / "scan1.json").read_text()); s600 = json.loads((SC / "scan_stop600.json").read_text())
mm = json.loads((MM / "sampler_final_v2b.json").read_text())   # v2 adds hist_mean (density averaged over the 16 seeds)
# Andy's mode-model renderer (WARD, photonsim/checks): solvable_shape.py (N = 1024, T = 40000, 4 seeds; arms common, rare,
# measured = fed the thinning chain's sampler draws) and linear_toy.py (N = 256, 8 seeds, T scanned, fixed design).
SV = json.loads((MM / "andy" / "solvable_shape.json").read_text())
LTOY = json.loads((MM / "andy" / "linear_toy.json").read_text())
SVARM = {"flat": "common", "held": "rare", "thin": "measured"}


def toy(ax, ch, c, lab=None):
    """Mean over seeds of the mode model's response at 40 m (Andy's solvable_shape.py). The range of the 4 seeds goes to
    numbers.json only: drawn, it overlapped the network's seed band."""
    r = np.array([[g["s"] for g in run] for run in SV["arms"][SVARM[ch]]]); gg = np.arange(r.shape[1])
    ax.plot(gg, r.mean(0), ls=DASH, color=c, lw=1.4, label=lab)
    NUM[f"toy_resp40_{ch}"] = {str(k): [float(r[:, k].mean()), float(r[:, k].min()), float(r[:, k].max())] for k in (0, 1, 2, 5, 10, 15, 20)}


def ltoy(tag):
    return np.array([[g["s"] for g in run] for run in LTOY[tag]])


rng = np.random.default_rng(1); N, K = 4096, 20
x = rng.binomial(N, 0.02, 4000)
wf = [x / N]
for _ in range(K):
    x = rng.binomial(N, x / N); wf.append(x / N)
wf = np.array(wf) * 100
g = np.arange(K + 1)
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.64), gridspec_kw={"wspace": 0.24})
ax = axs[0]
# exact refit: Wright-Fisher mean and +-1 sd in closed form (E p_k = p0, Var = p0(1-p0)[1-(1-1/N)^(k+1)], gen 0 is
# already one draw of N). The median of the simulated chains moves in steps of 1/N and looked jagged.
sd_wf = 100 * np.sqrt(0.02 * 0.98 * (1 - (1 - 1 / N) ** (g + 1)))
ax.fill_between(g, 2 - sd_wf, 2 + sd_wf, color=COL["grey"], alpha=0.2, lw=0, label="exact refit")
wf_line, = ax.plot(g, np.full_like(sd_wf, 2.0), color=COL["grey"], lw=1.2)
for d, key, c, lab in ((s600, "0.02", COL["s600"], "600 steps"), (sc1, "0.02", COL["es"], "early stopping")):
    s = d["summary"][key]
    ax.plot(g, 100 * np.array(s["median"][:K + 1]), "-", lw=1.5, color=c, label=lab)
for T, c, lab in (("800", COL["s600"], "$T$ = 800"), ("130", COL["es"], "$T$ = 130"),
                  ("30000", COL["grey"], "$T$ = 30000")):
    sh = 100 * np.array(mm[T]["share"])
    ax.plot(g, np.median(sh, 0), ls=DASH, color=c, lw=1.4, label=lab)
    NUM[f"mm_sampler_T{T}_gen20"] = [float(np.median(sh[:, -1])), float(np.percentile(sh[:, -1], 16)), float(np.percentile(sh[:, -1], 84))]
ax.set_xlabel("generation"); ax.set_ylabel("long share [%]"); ax.set_ylim(0, 3.1); ax.set_yticks([0, 1, 2, 3]); gen_axis(ax); tag(ax, "(a)")
HA, LA = ax.get_legend_handles_labels()
NUM["wf_gen20"] = [float(np.median(wf[-1])), float(np.percentile(wf[-1], 16)), float(np.percentile(wf[-1], 84)), float(wf[-1].mean())]
for name, d in (("es", sc1), ("s600", s600)):
    s = d["summary"]["0.02"]; NUM[f"net_{name}_gen20"] = [100 * s["median"][20], 100 * s["lo"][20], 100 * s["hi"][20]]
    NUM[f"net_{name}_gen0"] = 100 * s["median"][0]
# (b) distribution of L at generation 20: network (full chain, early stopping) and the mode model (seed 0)
ax = axs[1]
hs0 = json.loads((SC / "sampler_hist.json").read_text()); e0 = np.array(hs0["edges"])
Um = np.array(mm["U"]); perdec = np.log(10)
ax.plot(np.exp(Um), np.array(mm["truth"]) * perdec, color=COL["ppc"], lw=1.6, label="truth")
ax.stairs(np.array(hs0["hist"]["thin|20"]) / np.diff(np.log10(e0)), e0, color=COL["es"], lw=1.3)
for T, c in (("130", COL["es"]), ("800", COL["s600"]), ("30000", COL["grey"])):
    ax.plot(np.exp(Um), np.array(mm[T]["hist_mean"]["20"]) * perdec, ls=DASH, color=c, lw=1.3)   # mean of 16 seeds
ax.axvline(20, color=COL["grey"], lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.2, 100); ax.set_ylim(3e-3, 20)
ax.set_xlabel("separation $L$ [m]"); ax.set_ylabel("density per decade")
tag(ax, "(b)")
hb, lb = axs[1].get_legend_handles_labels()
# legend as a table: row 1 network, row 2 mode model, columns in order of T (early stopping / 130, 600 steps / 800, exact refit / 30000)
from matplotlib.lines import Line2D
blank = Line2D([], [], ls="none")
HL = [blank, blank, HA[2], HA[4], HA[1], HA[3], (HA[0], wf_line), HA[5], hb[0], blank]
LL = ["network:", "mode model:", LA[2], LA[4], LA[1], LA[3], LA[0], LA[5], lb[0], ""]
for a_ in axs:
    a_.tick_params(labelsize=7, which="both", pad=2); a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5)
    a_.xaxis.labelpad = 1.5; a_.yaxis.labelpad = 2
    for t_ in a_.texts:
        t_.set_fontsize(8)
fig._tl_in = 0.31                                              # inches kept free at the top for the legend and panel tags
fig.subplots_adjust(top=1 - fig._tl_in / fig.get_size_inches()[1])
fig.legend(HL, LL, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=6, columnspacing=0.9, handlelength=1.8,
           handletextpad=0.4, labelspacing=0.15, borderpad=0.1, borderaxespad=0.0)
save(fig, "fig_modeA")

# ------------------------------------------------------------------ Fig. 3: mode B (sampler held)
prof = json.loads((SC / "profiles.json").read_text()); le = np.array(prof["l_edges"]); lc = 0.5 * (le[1:] + le[:-1]); w = np.diff(le)
dens = lambda p: np.asarray(p)                                  # stored profiles are already light per metre
ppc = dens(prof["ppc40"]); norm_ = ppc[(lc > -10) & (lc < 80)].max()
fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.32), gridspec_kw={"wspace": 0.25})
ax = axs[0]
ax.plot(lc, ppc / norm_, color=COL["ppc"], lw=2, label="PPC")
for k, a in (("0", 0.35), ("10", 0.65), ("20", 1.0)):
    ax.plot(lc, dens(prof["chains"]["held"][k]["prof40"]) / norm_, color=COL["held"], alpha=a, lw=1.5, label=f"gen. {k}")
ax.axvspan(40 / 3, 80 / 3, color=COL["grey"], alpha=0.12, lw=0)
ax.set_xlim(-10, 105); ax.set_ylim(0, 1.3); ax.set_xlabel("position along the axis [m]"); ax.set_ylabel("light near the axis (relative)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), borderaxespad=0.2, handlelength=1.4, labelspacing=0.3); tag(ax, "(a)")
ax = axs[1]
for ch in ("flat", "held"):
    if ch == "held":
        net_seeds(ax, ch, f"network, {LAB[ch]}")
    else:
        ks, _ = SEP[ch]; ax.plot(ks, [NUM[f"resp40_{ch}"][k] for k in ks], "-", lw=1.5, color=COL[ch], label=f"network, {LAB[ch]}")
    toy(ax, ch, COL[ch], lab=f"mode model, {LAB[ch]}")
ax.axhline(1, color=COL["grey"], lw=0.8, ls=":")
ax.set_xlabel("generation"); ax.set_ylabel("response to $L$ at 40 m"); gen_axis(ax); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(loc="lower left", bbox_to_anchor=(0.03, 0.0), fontsize=5.5, labelspacing=0.25, handlelength=2.6, borderaxespad=0.3); tag(ax, "(b)")
for ch in CH:
    NUM[f"gap_{ch}"] = {k: v["gap"] for k, v in prof["chains"][ch].items()}
NUM["gap_ppc"] = prof["chains"]["held"]["0"]["gap_ppc"]
save(fig, "fig_modeB")

# ------------------------------------------------------------------ Fig. 4: controls
ct = json.loads((SC / "control_test.json").read_text())["groups"]
panels = [("separation $L$ [m]", ["L < 5 m", "L 5-20 m", "L 20-50 m", "L > 50 m"], ["<5", "5–20", "20–50", ">50"]),
          ("energy [TeV]", ["E < 3 TeV", "E 3-30 TeV", "E 30-300 TeV", "E > 300 TeV"], ["<3", "3–30", "30–300", ">300"]),
          ("depth [m]", ["depth z < -400 m", "z -400 to 0", "z 0 to 400", "z > 400 m"], ["<−400", "−400–0", "0–400", ">400"]),
          ("direction", ["|cos zen| < 0.33", "0.33-0.67", "> 0.67"], ["flat", "tilted", "steep"])]
fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.80), sharey=True, gridspec_kw={"wspace": 0.10, "width_ratios": [4, 4, 4, 3]})
for ax, (xl, keys, ticks), t in zip(axs, panels, "abcd"):
    for j, (ch, key) in enumerate((("flat", "flat 20"), ("held", "held 20"), ("thin", "thin 20"))):
        xs = np.arange(len(keys)) + (j - 1) * 0.18
        r = [ct[key][k] for k in keys]
        ax.errorbar(xs, [q["tv"] for q in r], yerr=[[q["tv"] - q["tv_lo"] for q in r], [q["tv_hi"] - q["tv"] for q in r]],
                    fmt="o-", ms=4, color=COL[ch], mec="white", mew=0.6, lw=1, capsize=0, label=LAB[ch])
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(ticks, fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor"); ax.set_xlabel(xl)
    ax.set_xlim(-0.5, len(keys) - 0.5); tag(ax, f"({t})")
axs[0].set_ylabel("change of the\nlight map"); axs[0].set_ylim(0, 0.6)
toplegend(fig, *axs[0].get_legend_handles_labels(), ncol=3, top=0.80)
NUM["controls"] = {key: {k: [v["tv"], v["tv_lo"], v["tv_hi"], v["n"]] for k, v in ct[key].items()} for key in ct}
save(fig, "fig_controls")

# ------------------------------------------------------------------ Fig. 5: coupling
hs = json.loads((SC / "sampler_hist.json").read_text()); e = np.array(hs["edges"]); dl = np.diff(np.log10(e))
fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.91), gridspec_kw={"wspace": 0.5})
ax = axs[0]
for key, c, lab in (("truth", COL["ppc"], f"truth: {100 * hs['tail']['truth']:.1f}% long"),
                    ("held|20", COL["held"], f"sampler held: {100 * hs['tail']['held|20']:.1f}%"),
                    ("thin|20", COL["thin"], f"sampler retrained: {100 * hs['tail']['thin|20']:.1f}%")):
    ax.stairs(np.array(hs["hist"][key]) / dl, e, color=c, lw=1.4, label=lab)
ax.axvline(20, color=COL["grey"], lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(2e-3, 200); ax.set_xlim(0.2, 100)
ax.set_xlabel("separation $L$ [m]"); ax.set_ylabel("density per decade"); tag(ax, "(a)")
ax = axs[1]
ax.plot(lc, ppc / norm_, color=COL["ppc"], lw=2, label="full simulation (PPC)")
for ch in ("held", "thin"):
    ax.plot(lc, dens(prof["chains"][ch]["20"]["prof40"]) / norm_, color=COL[ch], lw=1.5, label=f"generation 20, {LAB[ch].split(', ')[1]}")
ax.axvspan(40 / 3, 80 / 3, color=COL["grey"], alpha=0.12, lw=0)
ax.set_xlim(-10, 80); ax.set_ylim(0, 1.25); ax.set_xlabel("position along the axis [m]"); ax.set_ylabel("light near the axis")
tag(ax, "(b)")
ax = axs[2]
for ch in ("held", "thin"):
    net_seeds(ax, ch, "network, " + LAB[ch].split(', ')[1])
for ch in ("held", "thin"):
    toy(ax, ch, COL[ch], lab="mode model, " + LAB[ch].split(', ')[1])
ax.axhline(1, color=COL["grey"], lw=0.8, ls=":")
ax.set_xlabel("generation"); ax.set_ylabel("response to $L$ at 40 m"); gen_axis(ax); ax.set_ylim(-0.05, 1.1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); tag(ax, "(c)")
for a_ in axs:
    a_.tick_params(labelsize=6.5, which="both")
from matplotlib.lines import Line2D
HH = [Line2D([], [], color=COL["ppc"], lw=1.6), Line2D([], [], color=COL["held"], lw=1.6), Line2D([], [], color=COL["thin"], lw=1.6),
      Line2D([], [], color=COL["grey"], lw=1.5), Line2D([], [], color=COL["grey"], ls=DASH, lw=1.4)]
axs[0].legend(HH[:3], ["truth (PPC)", "sampler held", "sampler retrained"], loc="upper right", fontsize=6, handlelength=1.4, borderaxespad=0.3, labelspacing=0.3)
axs[2].legend(HH[3:], ["network", "mode model"], loc="lower left", fontsize=6, handlelength=1.8, borderaxespad=0.3)
NUM["sampler_tail_hist"] = hs["tail"]
save(fig, "fig_coupling")

# ------------------------------------------------------------------ Fig. 6 (appendix): fixed design
fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.69), gridspec_kw={"wspace": 0.62})
lab2 = {"held": "$L$ redrawn each generation", "fixedL": "each source keeps its $L$"}
ax = axs[0]
for ch in ("held", "fixedL"):
    ks = [k for k in SEP[ch][0] if k <= 12]; ax.plot(ks, [NUM[f"light40_{ch}"][k] for k in ks], "-", lw=1.5, color=COL[ch], label=f"network, {lab2[ch]}")
ax.set_xlabel("generation"); ax.set_ylabel("light at 40 m / PPC"); ax.set_xlim(0, 12); ax.set_xticks([0, 4, 8, 12]); ax.set_xticks(range(13), minor=True); tag(ax, "(a)")   # L-kept chain ran 12 generations
ax = axs[1]
for ch in ("held", "fixedL"):
    ks = [k for k in SEP[ch][0] if k <= 12]; ax.plot(ks, [NUM[f"resp40_{ch}"][k] for k in ks], "-", lw=1.5, color=COL[ch], label=f"network, {lab2[ch]}")
ax.axhline(1, color=COL["grey"], lw=0.8, ls=":")
ax.set_xlabel("generation"); ax.set_ylabel("response to $L$ at 40 m"); ax.set_xlim(0, 12); ax.set_xticks([0, 4, 8, 12]); ax.set_xticks(range(13), minor=True); ax.set_ylim(-0.05, 1.25)
tag(ax, "(b)")
ax = axs[2]
# (c) colours differ from (a, b) on purpose: (c) is the linear toy, not the network. Teal shades by T, grey kept, blue common.
for tag_, c, lab in (("tail 2%, T=1000", "#8fd3c8", "redrawn, $T$ = 1000"), ("tail 2%, T=3000", "#2a9d8f", "redrawn, $T$ = 3000"),
                     ("tail 2%, T=10000", "#14524b", "redrawn, $T$ = $10^4$"), ("tail 2%, T=3000, fixed", COL["grey"], "kept, $T$ = 3000"),
                     ("flat, T=3000", COL["flat"], "common, $T$ = 3000")):
    r = ltoy(tag_); gg = np.arange(r.shape[1])
    ax.plot(gg, r.mean(0), ls=DASH, lw=1.4, color=c, label=lab)
    NUM[f"ltoy_resp40_{tag_}"] = [float(x) for x in r.mean(0)]
for tag_ in ("tail 0.5%, T=1000", "tail 1%, T=1000", "tail 5%, T=1000", "tail 10%, T=1000", "tail 26%, T=1000", "flat, T=1000", "tail 2%, T=1000, fixed", "tail 2%, T=300"):
    NUM[f"ltoy_resp40_{tag_}"] = [float(x) for x in ltoy(tag_).mean(0)]
ax.set_xlabel("generation"); ax.set_ylabel("mode model: response"); gen_axis(ax); ax.set_ylim(-0.05, 1.3)
ax.legend(loc="upper right", fontsize=5, handlelength=1.3, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.2); tag(ax, "(c)")
axs[1].legend(["network, $L$ redrawn", "network, $L$ kept"], loc="lower left", fontsize=5, handlelength=1.3, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.2)
save(fig, "fig_fixedL")

json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1)
print("wrote numbers.json")
