"""Gap share (light 20 to 40 m along the axis, as a share of PPC's near-axis light) and mean position over the ten seeds at a generation."""
import json, sys, numpy as np
from pathlib import Path
G = int(sys.argv[1]) if len(sys.argv) > 1 else 20
NAME = {"ret": "f0.02_s{}_steps8000", "held": "hold_tail_0.02_s{}_steps8000"}
def path(kind, s):
    n = NAME[kind].format(s)
    return Path("results") / ("chains_dec4" if s == 0 else "seeds/ward_s1" if s == 1 else "seeds/cannon") / n / f"round{G}" / "sep.json"
Es = ("10000", "100000", "1e+06")
def metr(sj):
    le = np.array(sj["l_edges"]); x = 0.5 * (le[1:] + le[:-1]); w = np.diff(le); g = (x > 20) & (x < 40)
    gap = np.mean([(np.array(sj["cells"][f"{E}|40"]["candela"]["profile"]) * w)[g].sum() / (np.array(sj["cells"][f"{E}|40"]["ppc"]["profile"]) * w).sum() for E in Es])
    gap_ppc = np.mean([(np.array(sj["cells"][f"{E}|40"]["ppc"]["profile"]) * w)[g].sum() / (np.array(sj["cells"][f"{E}|40"]["ppc"]["profile"]) * w).sum() for E in Es])
    mean = np.mean([sj["cells"][f"{E}|40"]["candela"]["mean_l"] for E in Es]); mean_ppc = np.mean([sj["cells"][f"{E}|40"]["ppc"]["mean_l"] for E in Es])
    m10 = np.mean([sj["cells"][f"{E}|10"]["ppc"]["mean_l"] for E in Es])
    return dict(gap=gap, gap_ppc=gap_ppc, mean=mean, mean_ppc=mean_ppc, ppc10=m10)
rows = {(k, s): metr(json.loads(path(k, s).read_text())) for k in NAME for s in range(10) if path(k, s).exists()}
for k in NAME:
    ss = sorted(s for kk, s in rows if kk == k)
    gp = np.array([rows[(k, s)]["gap"] for s in ss]); mp = np.array([rows[(k, s)]["mean"] for s in ss])
    print(f"{k} n={len(ss)} gap  per seed", np.round(100 * gp, 1), " median %.1f%%  16-84 %.1f-%.1f" % (100 * np.median(gp), 100 * np.percentile(gp, 16), 100 * np.percentile(gp, 84)))
    print(f"{k}      mean per seed", np.round(mp, 1), " median %.1f m  16-84 %.1f-%.1f" % (np.median(mp), np.percentile(mp, 16), np.percentile(mp, 84)))
r0 = rows[("held", 0)]; print("PPC gap %.2f%%  PPC mean %.2f m  PPC 10 m event mean %.2f m (same for all seeds)" % (100 * r0["gap_ppc"], r0["mean_ppc"], r0["ppc10"]))
both = [s for s in range(10) if ("ret", s) in rows and ("held", s) in rows]
d = [rows[("ret", s)]["gap"] - rows[("held", s)]["gap"] for s in both]
print("paired gap ret-held:", np.round(100 * np.array(d), 1), "ret larger in", sum(x > 0 for x in d), "of", len(d))
