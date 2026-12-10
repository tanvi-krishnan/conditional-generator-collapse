"""Fit the fixed per-energy scale of the shower inputs (shower_features.encode, "log1p_d+perE"):
for each of the three inputs of a single shower, the mean mu and the standard deviation sigma of the
FLUKA showers as smooth functions of u = log10(E / GeV), from the PPC training tables. Written once
to shower_norm.json next to this file; never refit to self-training data.

  python fit_shower_norm.py TABLE [TABLE ...]
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shower_features as SF

DEG, NBIN, RANGE = 3, 40, (2.0, 6.0)
E, S = [], []
for c in sys.argv[1:]:
    rec = json.loads((Path(c) / "showers.json").read_text())["showers"]
    assert not any(r.get("double") for r in rec), f"{c}: single showers only"
    E.append([r["E"] for r in rec]); S.append(np.stack([SF.from_record(r)[:3] for r in rec]))
E, S = np.concatenate(E), np.concatenate(S)
u = np.log10(E)
edges = np.linspace(*RANGE, NBIN + 1)
uc, mus, sds, ns = [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (u >= lo) & (u < hi)
    uc.append(u[m].mean()); mus.append(S[m].mean(0)); sds.append(S[m].std(0)); ns.append(m.sum())
uc, mus, sds, ns = map(np.array, (uc, mus, sds, ns))
out = {"log10e": list(RANGE), "deg": DEG, "inputs": SF.ONE, "n_showers": int(len(E)),
       "tables": [str(Path(c).resolve()) for c in sys.argv[1:]], "mu": [], "log_sigma": []}
print(f"{len(E)} showers, {NBIN} bins of log10 E, about {ns.mean():.0f} per bin")
for i, n in enumerate(SF.ONE):
    pm = np.polyfit(uc, mus[:, i], DEG, w=np.sqrt(ns) / sds[:, i])
    ps = np.polyfit(uc, np.log(sds[:, i]), DEG, w=np.sqrt(2 * ns))
    out["mu"].append(pm.tolist()); out["log_sigma"].append(ps.tolist())
    zr = (mus[:, i] - np.polyval(pm, uc)) / (sds[:, i] / np.sqrt(ns))
    sr = sds[:, i] / np.exp(np.polyval(ps, uc))
    z = (S[:, i] - np.polyval(pm, u)) / np.exp(np.polyval(ps, u))
    print(f"  {n:<15} mu at 1e2/1e4/1e6 GeV {np.polyval(pm, [2, 4, 6]).round(3)}, sigma {np.exp(np.polyval(ps, [2, 4, 6])).round(4)}; "
          f"bin means off by {np.abs(zr).max():.1f} errors at most, bin sigma / fit {sr.min():.3f}-{sr.max():.3f}; "
          f"scaled input: mean {z.mean():+.3f} std {z.std():.3f}, 0.1/99.9% {np.percentile(z, [0.1, 99.9]).round(2)}")
f = Path(__file__).resolve().parent / "shower_norm.json"
f.write_text(json.dumps(out, indent=1))
print(f"wrote {f}")
