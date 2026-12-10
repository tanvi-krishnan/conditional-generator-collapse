"""Per-seed metrics at a given generation, held vs retrained, from sep.json.

Metrics (paper Sec. metrics): response to L at 40 m (slope, mean over 3 E), sampler long share,
and at L=40 m: gap share (13.3-26.7 m), light-weighted mean position, TV distance to PPC, total light / PPC.
Gap/mean/TV/light are printed at 100 TeV and as the mean over the three energies.
The gap share and mean position quoted in the paper use a different definition: see gap_seeds.py.
usage: python3 seed_stats.py <repo results dir> <gen> [seeds...]
"""
import json, sys
from pathlib import Path
import numpy as np
B = Path(sys.argv[1]); G = int(sys.argv[2]); SEEDS = [int(s) for s in sys.argv[3:]] or list(range(10))
NAME = {"ret": "f0.02_s{}_steps8000", "held": "hold_tail_0.02_s{}_steps8000"}
def path(kind, s):
    n = NAME[kind].format(s)
    if s == 0: return B / "chains_dec4" / n
    if s == 1: return B / "seeds" / "ward_s1" / n
    return B / "seeds" / "cannon" / n
def metrics(sj):
    w = np.diff(np.array(sj["l_edges"])); x = 0.5 * (np.array(sj["l_edges"])[1:] + np.array(sj["l_edges"])[:-1])
    c = sj["cells"]; Es = sorted({k.split("|")[0] for k in c}, key=float); out = {}
    r, per = [], []
    for E in Es:
        a, b = c[f"{E}|0.2"], c[f"{E}|40"]
        dp = (np.array(b["ppc"]["profile"]) - np.array(a["ppc"]["profile"])) * w
        dc = (np.array(b["candela"]["profile"]) - np.array(a["candela"]["profile"])) * w
        r.append(dc @ dp / (dp @ dp))
        pp = np.array(b["ppc"]["profile"]) * w; pc = np.array(b["candela"]["profile"]) * w
        gap = (x > 13.3) & (x < 26.7)
        per.append(dict(gap=pc[gap].sum() / pc.sum(), gap_ppc=pp[gap].sum() / pp.sum(),
                        mean=(pc * x).sum() / pc.sum(), tv=0.5 * np.abs(pc / pc.sum() - pp / pp.sum()).sum(),
                        light=b["candela"]["light"] / b["ppc"]["light"], E=E))
    out["resp"] = np.mean(r); out["long"] = sj["sampler"]["tail_share"]
    e100 = [p for p in per if float(p["E"]) == 1e5][0]
    for k in ("gap", "mean", "tv", "light"):
        out[k + "100"] = e100[k]; out[k + "avg"] = np.mean([p[k] for p in per])
    out["gap_ppc100"] = e100["gap_ppc"]
    return out
rows = {}
for kind in ("ret", "held"):
    for s in SEEDS:
        f = path(kind, s) / f"round{G}" / "sep.json"
        if f.exists(): rows[(kind, s)] = metrics(json.loads(f.read_text()))
keys = ["resp", "long", "gap100", "gapavg", "mean100", "meanavg", "tv100", "tvavg", "light100", "lightavg"]
print("kind seed " + " ".join(keys))
for (kind, s), m in sorted(rows.items()):
    print(kind, s, " ".join(f"{m[k]:.4f}" for k in keys))
for kind in ("ret", "held"):
    ss = [s for (k, s) in rows if k == kind]
    print(f"{kind} n={len(ss)} seeds={ss}")
    for k in keys:
        v = np.array([rows[(kind, s)][k] for s in ss])
        print(f"  {k}: median {np.median(v):.4f}  16-84 {np.percentile(v,16):.4f}-{np.percentile(v,84):.4f}  min {v.min():.4f} max {v.max():.4f}")
both = [s for s in SEEDS if ("ret", s) in rows and ("held", s) in rows]
d = np.array([rows[("ret", s)]["resp"] - rows[("held", s)]["resp"] for s in both])
print("paired resp ret-held seeds", both, np.round(d, 3), "median", round(float(np.median(d)), 3), "n<0", int((d < 0).sum()))
print("gap_ppc100 (any)", round(list(rows.values())[0]["gap_ppc100"], 4))
