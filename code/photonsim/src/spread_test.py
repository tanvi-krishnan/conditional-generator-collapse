"""Shower-to-shower spread of candela events against PPC at one fixed source.

  python spread_test.py REF OUT.json [--model LABEL:KERNEL[:SAMPLER]] ...

REF is the reference folder from ppc_reference.sbatch: REF/fluka (a different FLUKA shower per
event) and REF/mean (the same mean shower every event), N events per energy at one source.
REF can also hold one such pair per energy group in subfolders (ppc_reference_1000.sbatch).
Each event is a light map (cells x arrival-time bins). Per event we compute

  light   total counts / exposure, relative to the PPC FLUKA mean     (energy estimate)
  depth   light-weighted mean position along the shower axis [m]       (vertex depth estimate)
  tspread light-weighted standard deviation of the arrival time [ns]

Candela events are made at the same source with the same exposure: expected counts from the
kernel, Poisson counts drawn from them. A kernel with shower inputs is run two ways:
  sampled  showers drawn from SAMPLER: candela as a full generator with its own variation
  mean     the reference mean shower every event: candela's photon-noise floor
A kernel without shower inputs gives one population (no shower variation at all).

For every population X, energy and quantity, against the PPC FLUKA population:
  var ratio   var(X) / var(PPC FLUKA)
  kept        (var(X) - var(own mean-shower population)) / (var(PPC FLUKA) - var(PPC mean)),
              the fraction of the real shower-to-shower variance kept beyond photon noise.
              The own floor is candela's mean population (shower kernels) or the population
              itself (energy-only kernels, so kept = 0 by construction there).
  KS          two-sample KS distance after subtracting each sample's median (spread and shape)
  mean ratio  mean(X) / mean(PPC FLUKA)
with 68% bootstrap intervals for var ratio and kept. The KS 95% critical value is printed.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

C = Path(__file__).resolve().parents[2] / "repos" / "candela"
sys.path.insert(0, str(C))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from candela.kernel.data import SparseHistDataset                              # noqa: E402
from candela.kernel.model import load_photon_kernel, ig_log_Zj, ig_mixture_log_mass_edges  # noqa: E402
from candela.compose import _features as build_features                        # noqa: E402
import shower_features as SF                                                   # noqa: E402
import shower_sampler                                                          # noqa: E402

QUANT = ["light", "depth", "tspread"]
CHUNK = 32768                      # cells per kernel evaluation (8192 left the H200 mostly idle)
N_BOOT = 1000


def grid_of(meta, dev):
    nr, nphi, nl = meta["n_rho"], meta["n_phi"], meta["n_l"]
    rho_e, phi_e, l_e = (torch.tensor(meta[k], dtype=torch.float32, device=dev)
                         for k in ("rho_edges", "phi_edges", "l_edges"))
    cell = torch.arange(nr * nphi * nl, device=dev)
    i_rho, i_phi, i_l = cell % nr, (cell // nr) % nphi, cell // (nr * nphi)
    lc = 0.5 * (l_e[:-1] + l_e[1:])
    return dict(R=(0.5 * (rho_e[:-1] + rho_e[1:]))[i_rho], PHI=(0.5 * (phi_e[:-1] + phi_e[1:]))[i_phi], L=lc[i_l],
                log_V=torch.log(0.5 * (rho_e[1:] ** 2 - rho_e[:-1] ** 2))[i_rho]
                + torch.log(phi_e[1:] - phi_e[:-1])[i_phi] + torch.log(l_e[1:] - l_e[:-1])[i_l])


def moments(total, sl, st, st2, expo):
    """Per-event quantities from count sums."""
    mt = st / total
    return np.array([total / expo, sl / total, np.sqrt(max(st2 / total - mt * mt, 0.0))])


def ppc_population(cache, grid, tc):
    """Per-event quantities and energies for every source of a reference cache."""
    lc = grid["L"].cpu().numpy()
    rows = {}
    for split in ("train", "val"):
        ds = SparseHistDataset(cache, split)
        for j in range(ds.n_cfg):
            occ, nnz, tid, cnt = ds.decode_config(j)
            cnt = cnt.astype(np.float64)
            l = np.repeat(lc[occ.astype(np.int64)], nnz)
            t = tc[tid.astype(np.int64)]
            E, expo = float(ds.config_meta[j, 6]), float(ds.config_meta[j, 7])
            rows[int(ds._config_ids[j])] = (E, moments(cnt.sum(), (cnt * l).sum(), (cnt * t).sum(),
                                                       (cnt * t * t).sum(), expo))
    ids = sorted(rows)
    return np.array([rows[i][0] for i in ids]), np.stack([rows[i][1] for i in ids])


def ref_parts(ref):
    """The folders holding fluka/ and mean/ caches: ref itself, or its subfolders (one per energy
    group, as written by ppc_reference_1000.sbatch), in name order."""
    ref = Path(ref)
    if (ref / "fluka").is_dir():
        return [ref]
    parts = sorted(d for d in ref.iterdir() if (d / "fluka").is_dir())
    assert parts, f"no fluka cache in {ref} or its subfolders"
    return parts


def cached_population(cache, grid, tc):
    """ppc_population, saved once next to the cache (ppc_population.npz) and read back after that:
    decoding a reference takes minutes on one core and its result never changes. The file records
    the time binning it was computed with and is recomputed if that differs."""
    f = Path(cache).with_name(Path(cache).name + ".ppc_population.npz")
    if f.exists():
        z = np.load(f)
        if np.array_equal(z["tc"], tc):
            return z["E"], z["P"]
    E, P = ppc_population(cache, grid, tc)
    tmp = f.with_name(f.name + f".tmp{np.random.randint(1 << 30)}.npz")
    np.savez(tmp, E=E, P=P, tc=tc)
    tmp.replace(f)                                      # atomic: concurrent rounds may write it at once
    return E, P


def ref_population(parts, shape, grid, tc):
    """ppc_population over the shape caches of all parts, concatenated in part order."""
    E, P = zip(*(cached_population(d / shape, grid, tc) for d in parts))
    return np.concatenate(E), np.concatenate(P)


@torch.no_grad()
def candela_population(model, grid, cfg, showers, n, seed, dev):
    """n candela events at source cfg; showers is None or [n, d] shower inputs (d the kernel's)."""
    x, y, z, dx, dy, dz, E, expo = (float(v) for v in cfg)
    ncell = grid["R"].numel()
    base = build_features(grid["R"], grid["PHI"], grid["L"], torch.full((ncell,), x, device=dev),
                          torch.full((ncell,), y, device=dev), torch.full((ncell,), z, device=dev),
                          torch.tensor([dx, dy, dz], dtype=torch.float32, device=dev).expand(ncell, 3),
                          torch.full((ncell,), E, device=dev))
    te = model.t_edges.clamp(0, model.t_max)
    tcen = 0.5 * (te[:-1] + te[1:]).double()
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = []
    expected_cache = None
    same = showers is None or bool(np.all(np.asarray(showers) == np.asarray(showers)[:1]))
    for i in range(n):
        if same and expected_cache is not None:
            parts = expected_cache                        # same expectation every event (no or one shower)
        else:
            f = base if showers is None else SF.append(
                base, torch.as_tensor(showers[i], dtype=torch.float32, device=dev).expand(ncell, -1))
            parts = []
            for s in range(0, ncell, CHUNK):
                h = model.backbone(f[s:s + CHUNK])
                mu = torch.exp(model.log_rate_from_hidden(h).float() + grid["log_V"][s:s + CHUNK] + np.log(expo))
                lp, lmu, llam = model.mixture_params(h)
                p = torch.exp(ig_mixture_log_mass_edges(lp, lmu, llam, te.expand(len(h), -1), model.t_max,
                                                        log_Zj=ig_log_Zj(lmu, llam, model.t_max)))
                parts.append((mu[:, None] * p / p.sum(1, keepdim=True)).double())
            if same:
                expected_cache = parts
        tot = sl = st = st2 = 0.0
        for s, lam in zip(range(0, ncell, CHUNK), parts):
            k = torch.poisson(lam, generator=gen)
            kc = k.sum(1)
            tot += float(kc.sum())
            sl += float((kc * grid["L"][s:s + CHUNK].double()).sum())
            st += float((k * tcen).sum())
            st2 += float((k * tcen * tcen).sum())
        out.append(moments(tot, sl, st, st2, expo))
    return np.stack(out)


def ks_centred(a, b):
    a, b = np.sort(a - np.median(a)), np.sort(b - np.median(b))
    v = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, v, "right") / len(a) - np.searchsorted(b, v, "right") / len(b)).max())


def compare(X, P_f, P_m, X_floor, rng):
    """Statistics of population X against PPC FLUKA (P_f) and PPC mean (P_m), per quantity."""
    res = {}
    for q in range(len(QUANT)):
        def stats(idx):
            x, f, m, fl = (A[i][:, q] for A, i in zip((X, P_f, P_m, X_floor), idx))
            vr = x.var() / f.var()
            kept = (x.var() - fl.var()) / (f.var() - m.var())
            return vr, kept
        full = [np.arange(len(A)) for A in (X, P_f, P_m, X_floor)]
        vr, kept = stats(full)
        boot = np.array([stats([rng.integers(0, len(A), len(A)) for A in (X, P_f, P_m, X_floor)])
                         for _ in range(N_BOOT)])
        lo, hi = np.percentile(boot, [16, 84], 0)
        w = lambda a: np.subtract(*np.percentile(a, [84, 16]))     # central 68% width: robust to a few far events
        robust = (w(X[:, q]) / w(P_f[:, q])) ** 2
        res[QUANT[q]] = dict(var_ratio=float(vr), var_ratio_68=[float(lo[0]), float(hi[0])], robust_ratio=float(robust),
                             kept=float(kept), kept_68=[float(lo[1]), float(hi[1])],
                             ks=ks_centred(X[:, q], P_f[:, q]),
                             mean_ratio=float(X[:, q].mean() / P_f[:, q].mean()))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ref"); p.add_argument("out")
    p.add_argument("--model", action="append", default=[], help="LABEL:KERNEL[:SAMPLER]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=None, help="use only the first N events per energy (testing)")
    p.add_argument("--save_events", default=None, help="also write every per-event population to this .npz")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    parts = ref_parts(a.ref)
    meta = json.loads((parts[0] / "fluka" / "meta.json").read_text())
    for d in parts[1:]:
        m = json.loads((d / "fluka" / "meta.json").read_text())
        assert m["t_edges"] == meta["t_edges"] and m["t_max"] == meta["t_max"], f"{d}: different time binning"
    grid = grid_of(meta, dev)
    tc = 0.5 * (np.clip(meta["t_edges"][:-1], 0, meta["t_max"]) + np.clip(meta["t_edges"][1:], 0, meta["t_max"]))
    E_f, P_f = ref_population(parts, "fluka", grid, tc)
    E_m, P_m = ref_population(parts, "mean", grid, tc)
    assert np.array_equal(E_f, E_m)
    if a.n is not None:
        keep = np.concatenate([np.flatnonzero(E_f == e)[:a.n] for e in sorted(set(E_f.tolist()))])
        E_f, P_f, E_m, P_m = E_f[keep], P_f[keep], E_m[keep], P_m[keep]
    mean_sh = {}                                        # the reference mean shower at each energy
    for d in parts:
        sh_d = SF.load(d / "mean")
        for e_, row in zip(json.loads((d / "mean" / "meta.json").read_text())["config_E_dep"], sh_d):
            mean_sh.setdefault(float(e_), row)
    cfg_by_E = {}
    for d in parts:
        ds_ref = SparseHistDataset(d / "fluka", "train")
        cfg_by_E.update({float(ds_ref.config_meta[j, 6]): ds_ref.config_meta[j] for j in range(ds_ref.n_cfg)})
    rng = np.random.default_rng(a.seed)

    energies = sorted(set(E_f.tolist()))
    n = int((E_f == energies[0]).sum())
    print(f"{n} events per energy at {energies} GeV; KS 95% critical value {1.36 * np.sqrt(2 / n):.3f}")
    results = {"n_per_energy": n, "ks_crit95": 1.36 * np.sqrt(2 / n), "energies": energies, "models": {}}

    pops = {}
    for E in energies:
        sel = E_f == E
        pops[("PPC mean", E)] = P_m[sel]
    for spec in a.model:
        label, kernel, *samp = spec.split(":")
        model, ck = load_photon_kernel(kernel, device=dev)
        for E in energies:
            sel = np.flatnonzero(E_f == E)
            cfg = cfg_by_E[E]
            if ck.get("shower_features"):
                floor = candela_population(model, grid, cfg, SF.for_kernel(np.repeat(mean_sh[float(E)][None], n, 0), ck, E),
                                           n, a.seed + 1, dev)
                pops[(f"{label} mean", E)] = (floor, floor)
                if samp:
                    sm = shower_sampler.load(samp[0])
                    if isinstance(sm, shower_sampler.Mixed):   # the reference holds single showers only
                        sm = sm.single
                    sh = SF.for_kernel(sm.sample(np.full(n, E), a.seed + 3), ck, E)
                    pops[(f"{label} sampled", E)] = (candela_population(model, grid, cfg, sh, n, a.seed + 4, dev), floor)
            else:
                X = candela_population(model, grid, cfg, None, n, a.seed + 5, dev)
                pops[(label, E)] = (X, X)
            print(f"  {label} at {E:g} GeV done", flush=True)

    for E in energies:
        sel = E_f == E
        print(f"\n=== E = {E:g} GeV.  PPC FLUKA: light {P_f[sel, 0].mean():.4g} +- {P_f[sel, 0].std():.3g}, "
              f"depth {P_f[sel, 1].mean():.2f} +- {P_f[sel, 1].std():.2f} m, tspread {P_f[sel, 2].mean():.2f} +- "
              f"{P_f[sel, 2].std():.2f} ns")
        print(f"{'population':<22}" + "".join(f"{q + ': var ratio / kept / KS / mean':>46}" for q in QUANT))
        for (name, e), val in pops.items():
            if e != E:
                continue
            X, floor = (val, P_m[sel]) if name == "PPC mean" else val
            r = compare(X, P_f[sel], P_m[sel], floor, rng)
            results["models"].setdefault(name, {})[f"{E:g}"] = r
            print(f"{name:<22}" + "".join(
                f"{r[q]['var_ratio']:>12.3f}{r[q]['kept']:>10.3f}{r[q]['ks']:>8.3f}{r[q]['mean_ratio']:>9.4f}      "
                for q in QUANT))
    if a.save_events:
        ev = {f"PPC FLUKA|{E:g}": P_f[E_f == E] for E in energies}
        ev.update({f"PPC mean|{E:g}": P_m[E_f == E] for E in energies})
        ev.update({f"{name}|{E:g}": (val if name == "PPC mean" else val[0]) for (name, E), val in pops.items()
                   if name != "PPC mean"})
        np.savez(a.save_events, quantities=np.array(QUANT), **ev)
    Path(a.out).write_text(json.dumps(results, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
