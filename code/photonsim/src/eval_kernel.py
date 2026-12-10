"""How well trained candela kernels reproduce PPC on held-out sources.

  python eval_kernel.py CACHE KERNEL [KERNEL ...]

CACHE is a table cache whose validation split holds the held-out PPC sources (for us batch 0).
For every held-out source and every kernel this compares the kernel's expected counts with the
PPC histogram over the full (rho, phi, l) grid and, for the brightest cells, over arrival time:

  light ratio     total predicted / total PPC counts
  cell error      |predicted / PPC - 1| per occupied cell, light-weighted median and 90th percentile
  dt mean         |predicted - PPC| mean arrival time per cell [ns], light-weighted median
  time KS         max |CDF difference| of the arrival-time distribution per cell, light-weighted median

The timing numbers use the cells that together hold 90% of the source's light (at most 4096).
A kernel trained with shower inputs (train_shower.py) is given each source's own shower from
CACHE/showers.json.
Results are printed per energy range and written to <KERNEL>.eval.json.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

C = Path(__file__).resolve().parents[2] / "repos" / "candela"
sys.path.insert(0, str(C))
from candela.kernel.data import SparseHistDataset                              # noqa: E402
from candela.kernel.model import load_photon_kernel, ig_log_Zj, ig_mixture_log_mass_edges  # noqa: E402
from candela.compose import _features as build_features                        # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shower_features as SF                                                   # noqa: E402

E_BINS = [(1e2, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1.01e6)]   # 100 GeV to 1 PeV
MAX_T_CELLS = 4096


def wquant(x, w, q):
    """Weighted quantile."""
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return float(x[i][np.searchsorted(c, q)])


@torch.no_grad()
def evaluate(model, ds, dev, showers=None):
    m = ds.meta
    nr, nphi, nl = m["n_rho"], m["n_phi"], m["n_l"]
    rho_e, phi_e, l_e = (torch.tensor(m[k], dtype=torch.float32, device=dev)
                         for k in ("rho_edges", "phi_edges", "l_edges"))
    cell = torch.arange(nr * nphi * nl, device=dev)
    i_rho, i_phi, i_l = cell % nr, (cell // nr) % nphi, cell // (nr * nphi)
    R = (0.5 * (rho_e[:-1] + rho_e[1:]))[i_rho]
    PHI = (0.5 * (phi_e[:-1] + phi_e[1:]))[i_phi]
    L = (0.5 * (l_e[:-1] + l_e[1:]))[i_l]
    log_V = (torch.log(0.5 * (rho_e[1:] ** 2 - rho_e[:-1] ** 2))[i_rho]
             + torch.log(phi_e[1:] - phi_e[:-1])[i_phi] + torch.log(l_e[1:] - l_e[:-1])[i_l])
    te = model.t_edges.clamp(0, model.t_max)
    tc = (0.5 * (te[:-1] + te[1:])).cpu().numpy()
    rows = []
    for j in range(ds.n_cfg):
        x, y, z, dx, dy, dz, E, expo = ds.config_meta[j]
        n = cell.numel()
        f = build_features(R, PHI, L, torch.full((n,), float(x), device=dev), torch.full((n,), float(y), device=dev),
                           torch.full((n,), float(z), device=dev),
                           torch.tensor([dx, dy, dz], dtype=torch.float32, device=dev).expand(n, 3),
                           torch.full((n,), float(E), device=dev))
        if showers is not None:
            f = SF.append(f, torch.as_tensor(showers[int(ds._config_ids[j])], device=dev).expand(n, -1))
        h = model.backbone(f)
        mu = torch.exp(model.log_rate_from_hidden(h).float() + log_V + float(np.log(expo))).cpu().numpy()

        occ, nnz, tid, cnt = ds.decode_config(j)
        occ = occ.astype(np.int64)
        cnt = cnt.astype(np.float64)
        owner = np.repeat(np.arange(len(occ)), nnz)
        N = np.bincount(owner, weights=cnt, minlength=len(occ))
        pred = mu[occ]
        err = np.abs(pred / N - 1)

        order = np.argsort(-N)
        k = min(MAX_T_CELLS, int(np.searchsorted(np.cumsum(N[order]) / N.sum(), 0.9)) + 1)
        top = order[:k]
        lp, lmu, llam = model.mixture_params(h[torch.as_tensor(occ[top], device=dev)])
        lz = ig_log_Zj(lmu, llam, model.t_max)
        p = torch.exp(ig_mixture_log_mass_edges(lp, lmu, llam, te.expand(k, -1), model.t_max, log_Zj=lz)).cpu().numpy()
        obs = np.zeros((len(occ), len(tc)))
        np.add.at(obs, (owner, tid.astype(np.int64)), cnt)
        obs = obs[top] / N[top, None]
        p = p / p.sum(1, keepdims=True)
        dt = np.abs((p * tc).sum(1) - (obs * tc).sum(1))
        ks = np.abs(np.cumsum(p, 1) - np.cumsum(obs, 1)).max(1)
        rows.append(dict(E=float(E), light_ratio=float(mu.sum() / N.sum()),
                         cell_err_med=wquant(err, N, 0.5), cell_err_p90=wquant(err, N, 0.9),
                         dt_med=wquant(dt, N[top], 0.5), ks_med=wquant(ks, N[top], 0.5)))
    return rows


def summary(rows):
    out = {}
    for lo, hi in E_BINS + [(0, np.inf)]:
        r = [x for x in rows if lo <= x["E"] < hi]
        if not r:
            continue
        lr = np.array([x["light_ratio"] for x in r])
        out[f"{lo:g}-{hi:g}"] = dict(
            n=len(r), light_ratio_median=float(np.median(lr)),
            light_ratio_spread=float(np.percentile(np.abs(lr - 1), 90)),
            **{k: float(np.median([x[k] for x in r])) for k in ("cell_err_med", "cell_err_p90", "dt_med", "ks_med")})
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SparseHistDataset(sys.argv[1], "val")
    print(f"{ds.n_cfg} held-out sources from {sys.argv[1]}\n")
    print(f"{'kernel':<22}{'E [GeV]':<14}{'n':>4}{'light ratio':>13}{'90% |ratio-1|':>15}"
          f"{'cell err med':>14}{'cell err p90':>14}{'dt med [ns]':>13}{'time KS':>9}")
    for kp in sys.argv[2:]:
        model, ck = load_photon_kernel(kp, device=dev)
        E_all = json.loads((Path(sys.argv[1]) / "meta.json").read_text())["config_E_dep"]
        rows = evaluate(model, ds, dev, SF.for_kernel(SF.load(sys.argv[1]), ck, E_all) if ck.get("shower_features") else None)
        s = summary(rows)
        Path(kp + ".eval.json").write_text(json.dumps(dict(summary=s, sources=rows), indent=1))
        for eb, v in s.items():
            print(f"{Path(kp).stem:<22}{eb:<14}{v['n']:>4}{v['light_ratio_median']:>13.4f}{v['light_ratio_spread']:>15.4f}"
                  f"{v['cell_err_med']:>14.4f}{v['cell_err_p90']:>14.4f}{v['dt_med']:>13.2f}{v['ks_med']:>9.4f}")
        print()
