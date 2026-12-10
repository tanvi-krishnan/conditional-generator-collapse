"""Score one round of the overlay model against PPC at fixed separations, and its sampler's tail.

  python sep_test.py REF OUT.json KERNEL [SAMPLER]

REF is data/ref_overlay: folders L<L>/E<E>/fluka, each a PPC reference of two E/2 showers a distance
L apart at one fixed source (overlay_reference.sbatch). The renderer has no input that varies from
shower to shower, so its light at (E, L) is one expectation, compared with the mean PPC light map:

  light       total light per exposure
  mean_l      light-weighted mean position along the axis [m], all cells
  near_std    light-weighted spread along the axis [m] of the cells within RHO_NEAR of the axis
  shown_L     the separation the near-axis light shows: 2 sqrt(near_std^2 - near_std0^2), with
              near_std0 the same model's value at the smallest L of the same energy (two bumps L
              apart add L^2 / 4 to the variance; the renderer's near_std is about 1 m below PPC's at
              every L, so each is measured from its own). PPC gives about L, a renderer that has
              lost the separation less.
  profile     near-axis light per metre along the axis (for figures), PPC and renderer

With SAMPLER, also its share of separations above separation.CUT_M and its median, from 400,000
draws at log-uniform energies. The PPC part of each folder is cached in fluka/sep_ppc.npz.
"""
import json, re, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shower_features as SF                                                   # noqa: E402
import shower_sampler                                                          # noqa: E402
import separation as SEP                                                       # noqa: E402
import spread_test as ST                                                       # noqa: E402
from candela.kernel.data import SparseHistDataset                              # noqa: E402
from candela.kernel.model import load_photon_kernel                            # noqa: E402
from candela.compose import _features as build_features                        # noqa: E402

RHO_NEAR = 5.0                     # m
CHUNK = 65536


def ppc_map(cache):
    """Mean PPC light per exposure in every cell [n_cells] and the per-event total light, cached."""
    f = cache / "sep_ppc.npz"
    if f.exists():
        z = np.load(f)
        return z["cells"], z["light"], z["cfg"]
    cells, light, cfg = None, [], None
    for split in ("train", "val"):
        ds = SparseHistDataset(cache, split)
        if cells is None:
            cells = np.zeros(ds.n_spatial)
        for j in range(ds.n_cfg):
            occ, nnz, tid, cnt = ds.decode_config(j)
            w = np.add.reduceat(np.asarray(cnt, dtype=np.float64), np.r_[0, np.cumsum(np.asarray(nnz, dtype=np.int64))[:-1]])
            expo = float(ds.config_meta[j, 7])
            np.add.at(cells, np.asarray(occ).astype(np.int64), w / expo)
            light.append(w.sum() / expo)
            cfg = np.asarray(ds.config_meta[j, :8], dtype=np.float64)
    cells /= len(light)
    np.savez(f, cells=cells, light=np.array(light), cfg=cfg)
    return cells, np.array(light), cfg


@torch.no_grad()
def candela_map(model, grid, cfg, L, dev):
    """The renderer's expected light per exposure in every cell at source cfg and separation L."""
    x, y, z, dx, dy, dz, E, _ = (float(v) for v in cfg)
    n = grid["R"].numel()
    f = build_features(grid["R"], grid["PHI"], grid["L"], torch.full((n,), x, device=dev), torch.full((n,), y, device=dev),
                       torch.full((n,), z, device=dev), torch.tensor([dx, dy, dz], dtype=torch.float32, device=dev).expand(n, 3),
                       torch.full((n,), E, device=dev))
    f = SF.append(f, torch.full((n, 1), (0.0 if SF.SEP_BLIND else float(np.log1p(L))), device=dev))
    mu = [torch.exp(model.log_rate_from_hidden(model.backbone(f[s:s + CHUNK])).float() + grid["log_V"][s:s + CHUNK])
          for s in range(0, n, CHUNK)]
    return torch.cat(mu).double().cpu().numpy()


def quantities(cells, grid_np, meta):
    R, Lc, i_l = grid_np
    near = R <= RHO_NEAR
    le = np.asarray(meta["l_edges"])
    prof = np.bincount(i_l[near], weights=cells[near], minlength=len(le) - 1)
    m = (prof * (0.5 * (le[:-1] + le[1:]))).sum() / prof.sum()
    lc = 0.5 * (le[:-1] + le[1:])
    return {"light": float(cells.sum()), "mean_l": float((cells * Lc).sum() / cells.sum()),
            "near_std": float(np.sqrt((prof * (lc - m) ** 2).sum() / prof.sum())),
            "profile": (prof / np.diff(le)).tolist()}


def main():
    ref, out, kernel, *samp = sys.argv[1:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_photon_kernel(kernel, device=dev)
    if list(ck.get("shower_features", [])) != SF.SEP_NAMES:
        raise SystemExit("sep_test.py scores separation-only renderers (SHOWER_INPUTS=sep)")
    res = {"rho_near_m": RHO_NEAR, "cells": {}}
    folders = sorted(Path(ref).glob("L*/E*/fluka"), key=lambda p: (float(p.parts[-2][1:]), float(p.parts[-3][1:])))
    grid = meta = None
    for c in folders:
        L, E = float(c.parts[-3][1:]), float(c.parts[-2][1:])
        m = json.loads((c / "meta.json").read_text())
        if grid is None:
            meta, grid = m, ST.grid_of(m, dev)
            nr, nphi = m["n_rho"], m["n_phi"]
            cell = np.arange(nr * nphi * m["n_l"])
            grid_np = (grid["R"].cpu().numpy(), grid["L"].cpu().numpy(), cell // (nr * nphi))
            res["l_edges"] = m["l_edges"]
        cells, light, cfg = ppc_map(c)
        p, q = quantities(cells, grid_np, meta), quantities(candela_map(model, grid, cfg, L, dev), grid_np, meta)
        p["light_event_std"] = float(light.std())
        res["cells"][f"{E:g}|{L:g}"] = {"E": E, "L": L, "n_ppc": int(len(light)), "ppc": p, "candela": q}
    print(f"{'E [GeV]':>9}{'L [m]':>7}{'light cand/PPC':>16}{'mean l PPC':>12}{'cand':>8}{'shown L PPC':>13}{'cand':>8}")
    for key, r in res["cells"].items():
        L0 = min(v["L"] for v in res["cells"].values() if v["E"] == r["E"])
        for who in ("ppc", "candela"):
            base = res["cells"][f"{r['E']:g}|{L0:g}"][who]["near_std"]
            r[who]["shown_L"] = float(2 * np.sqrt(max(r[who]["near_std"] ** 2 - base ** 2, 0.0)))
        print(f"{r['E']:>9g}{r['L']:>7g}{r['candela']['light'] / r['ppc']['light']:>16.4f}{r['ppc']['mean_l']:>12.2f}"
              f"{r['candela']['mean_l']:>8.2f}{r['ppc']['shown_L']:>13.2f}{r['candela']['shown_L']:>8.2f}")
    if samp:
        E = 10 ** np.random.default_rng(5).uniform(shower_sampler.LOG10E_MIN, shower_sampler.LOG10E_MAX, 400_000)
        d = shower_sampler.load(samp[0]).sample(E, 12345)[:, 4]
        res["sampler"] = {"tail_share": float(np.mean(d > SEP.CUT_M)), "median_m": float(np.median(d)),
                          "tail_share_lowE": float(np.mean(d[E < 1e4] > SEP.CUT_M)),
                          "tail_share_highE": float(np.mean(d[E >= 1e4] > SEP.CUT_M)),
                          "quantiles_m": np.percentile(d, [1, 10, 50, 90, 99, 99.9]).tolist()}
        print(f"sampler: share above {SEP.CUT_M:g} m {res['sampler']['tail_share']:.4f}, median {res['sampler']['median_m']:.2f} m")
    Path(out).write_text(json.dumps(res))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
