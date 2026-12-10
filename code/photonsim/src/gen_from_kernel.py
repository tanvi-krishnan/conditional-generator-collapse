"""Make a candela training cache from a trained kernel instead of from PPC (one self-training round).

  python gen_from_kernel.py KERNEL SOURCE_CACHE OUT [--sampler S.pt | --real_showers] [--limit N] [--seed S]
                            [--alpha A --round K --fresh CACHE [CACHE ...] [--fresh_double CACHE ... --f F]]
                            [--alpha A --keep CACHE [--keep_seed S]]

For every source (position, direction, energy, exposure) of SOURCE_CACHE, in both splits, the
kernel's expected counts in every (rho, phi, l) cell and arrival-time bin are

  expected = exp(log rate) * cell volume * source exposure * (time-bin mass of the IG mixture)

exactly the quantity the training loss compares with the PPC counts. Counts are drawn from a
Poisson distribution with that mean and written in the same cache format, with the same source
list and the same train/validation split, so train.py and merge_caches.py read it unchanged.
PPC's own counts are more variable than Poisson (each photon is counted at every 1 m step and
showers are repeated), so this is the simplest generative reading of the kernel.

A kernel trained with shower inputs (train_shower.py) also needs a shower per source:
  --sampler S.pt    draw one from the shower sampler at the source energy (self-training)
  --real_showers    use the source cache's own showers (checking a kernel against PPC)
The showers used are written to OUT/showers.json, so the next round trains on them.

Fresh data (--alpha A --round K --fresh ...): a random fraction A of the training sources is not
generated. In their place the cache gets as many fresh PPC sources, light maps and FLUKA showers
copied from the FRESH caches (their training sources, in order). Round K takes the K-th slice of
that pool, so no fresh source is used twice in a chain. Fresh sources get new ids after the
SOURCE_CACHE ids, and showers.json gets their real showers. With --fresh_double and --f F, a share F
of the fresh sources (rounded, the same number every round) are tau double cascades taken the same
way from the FRESH_DOUBLE caches, each round its own slice, and the rest single showers from FRESH.
The validation sources are always generated. After writing, every fresh source is decoded from OUT and compared with its origin.

Kept real data (--alpha A --keep CACHE): CACHE is a PPC cache of the SAME sources as SOURCE_CACHE (same ids,
positions, directions, energies; hadronic_tables.py --configs_from), with its own showers. A fraction A of the
training sources is not generated: they keep their PPC light and their real shower from CACHE, under their own
ids. The kept sources are the first round(A n) of one random order of the training sources, set by --keep_seed
alone: the same sources in every round of a chain, and nested between values of A. Checked like fresh sources.
"""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np
import torch

C = Path(__file__).resolve().parents[2] / "repos" / "candela"
sys.path.insert(0, str(C))
sys.path.insert(0, str(C / "scripts"))
import generate_tables as gt                                                   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shower_features as SF                                                   # noqa: E402
from merge_caches import MAY_DIFFER, PER_CONFIG                                # noqa: E402
import shower_sampler                                                          # noqa: E402
from candela.kernel.data import SparseHistDataset                              # noqa: E402
from candela.kernel.model import load_photon_kernel, ig_log_Zj, ig_mixture_log_mass_edges  # noqa: E402
from candela.compose import _features as build_features                        # noqa: E402

CHUNK = 8192                       # cells per mixture evaluation


@torch.no_grad()
def expected_and_sample(model, grid, cfg, gen, dev, shower=None):
    """Poisson-sampled counts for one source as CSR arrays (occ, nnz, time_ids, counts).
    `shower` is the source's 3 shower inputs for a kernel trained with them, else None."""
    R, PHI, L, log_V = grid
    x, y, z, dx, dy, dz, E, expo = (float(v) for v in cfg)
    n = R.numel()
    f = build_features(R, PHI, L, torch.full((n,), x, device=dev), torch.full((n,), y, device=dev),
                       torch.full((n,), z, device=dev),
                       torch.tensor([dx, dy, dz], dtype=torch.float32, device=dev).expand(n, 3),
                       torch.full((n,), E, device=dev))
    if shower is not None:
        f = SF.append(f, torch.as_tensor(np.asarray(shower), dtype=torch.float32, device=dev).expand(n, -1))
    te = model.t_edges.clamp(0, model.t_max)
    occ, nnz, tid, cnt = [], [], [], []
    for s in range(0, n, CHUNK):
        h = model.backbone(f[s:s + CHUNK])
        mu = torch.exp(model.log_rate_from_hidden(h).float() + log_V[s:s + CHUNK] + np.log(expo))
        lp, lmu, llam = model.mixture_params(h)
        lz = ig_log_Zj(lmu, llam, model.t_max)
        p = torch.exp(ig_mixture_log_mass_edges(lp, lmu, llam, te.expand(len(h), -1), model.t_max, log_Zj=lz))
        p = p / p.sum(1, keepdim=True)
        k = torch.poisson((mu[:, None] * p).double(), generator=gen)       # [chunk, K]
        k = k.clamp(max=3.8e9).to(torch.int64)
        c, t = torch.nonzero(k, as_tuple=True)                              # row-major: sorted by cell, then time
        if c.numel():
            uc, per = torch.unique_consecutive(c, return_counts=True)
            occ.append((uc + s).cpu()); nnz.append(per.cpu())
            tid.append(t.cpu()); cnt.append(k[c, t].cpu())
    cat = lambda xs, dt: (torch.cat(xs).numpy().astype(dt) if xs else np.zeros(0, dt))
    return cat(occ, np.uint32), cat(nnz, np.uint32), cat(tid, np.uint16), cat(cnt, np.uint32)


def take_slice(caches, meta, source, n, rnd, what):
    """Round rnd's slice of n sources from the training sources of `caches`, in order:
    [(cache, its meta, its dataset, local index, its gid)]. Round K takes sources (K-1) n to K n - 1,
    so no source is used twice in a chain."""
    if n == 0:
        return []
    pool = []
    for c in caches:
        mc = json.loads((Path(c) / "meta.json").read_text())
        bad = [k for k in set(meta) | set(mc) if k not in MAY_DIFFER and k in mc and k in meta
               and k not in ("generated_from_kernel", "generated_from_cache", "mixed_from") and meta[k] != mc[k]]
        if bad:
            raise SystemExit(f"{c} does not match {source} in {sorted(bad)}")
        dsc = SparseHistDataset(c, "train")
        pool += [(c, mc, dsc, j, int(dsc._config_ids[j])) for j in range(dsc.n_cfg)]
    lo, hi = (rnd - 1) * n, rnd * n
    if hi > len(pool):
        raise SystemExit(f"{what} pool has {len(pool)} sources, round {rnd} needs {lo}-{hi}")
    print(f"  {what}: pool sources {lo}-{hi - 1} of {len(pool)}", flush=True)
    return pool[lo:hi]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("kernel"); p.add_argument("source"); p.add_argument("out")
    p.add_argument("--limit", type=int, default=None, help="only the first N sources of each split (testing)")
    p.add_argument("--seed", type=int, default=0, help="Poisson and shower sampling seed")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sampler", default=None, help="shower sampler (.pt) for a kernel with shower inputs")
    g.add_argument("--real_showers", action="store_true", help="use the source cache's showers")
    p.add_argument("--alpha", type=float, default=0.0, help="fraction of training sources taken fresh from PPC")
    p.add_argument("--round", type=int, default=None, help="self-training round (picks the fresh slice)")
    p.add_argument("--fresh", nargs="+", default=[], help="caches of fresh PPC sources, never used before")
    p.add_argument("--fresh_double", nargs="+", default=[], help="caches of fresh PPC double cascades, never used before")
    p.add_argument("--f", type=float, default=0.0, help="share of double cascades among the fresh sources")
    p.add_argument("--keep", default=None, help="PPC cache of the same sources: a fraction --alpha keeps its real light")
    p.add_argument("--keep_seed", type=int, default=0, help="which training sources are kept real")
    a = p.parse_args()
    if a.keep and (a.fresh or a.fresh_double or not a.alpha > 0):
        raise SystemExit("--keep needs --alpha > 0 and excludes --fresh")
    if a.alpha > 0 and not a.keep and (a.round is None or a.round < 1 or not a.fresh):
        raise SystemExit("--alpha > 0 needs --round K (K >= 1) and --fresh CACHE ..., or --keep CACHE")
    if (a.f > 0) != bool(a.fresh_double):
        raise SystemExit("--f > 0 and --fresh_double go together")
    dev = "cuda"
    model, ck = load_photon_kernel(a.kernel, device=dev)
    meta = json.loads((Path(a.source) / "meta.json").read_text())
    E_all = np.asarray(meta["config_E_dep"], dtype=float)
    showers = None
    if ck.get("shower_features"):
        if a.sampler:
            showers = shower_sampler.load(a.sampler).sample(E_all, a.seed)
        elif a.real_showers:
            showers = SF.load(a.source)
        else:
            raise SystemExit("kernel has shower inputs: give --sampler or --real_showers")
    elif a.sampler or a.real_showers:
        raise SystemExit("kernel has no shower inputs: --sampler / --real_showers do not apply")
    render = None if showers is None else SF.for_kernel(showers, ck, E_all)     # the inputs the kernel takes
    nr, nphi, nl = meta["n_rho"], meta["n_phi"], meta["n_l"]
    rho_e, phi_e, l_e = (torch.tensor(meta[k], dtype=torch.float32, device=dev)
                         for k in ("rho_edges", "phi_edges", "l_edges"))
    cell = torch.arange(nr * nphi * nl, device=dev)
    i_rho, i_phi, i_l = cell % nr, (cell // nr) % nphi, cell // (nr * nphi)
    grid = ((0.5 * (rho_e[:-1] + rho_e[1:]))[i_rho], (0.5 * (phi_e[:-1] + phi_e[1:]))[i_phi],
            (0.5 * (l_e[:-1] + l_e[1:]))[i_l],
            torch.log(0.5 * (rho_e[1:] ** 2 - rho_e[:-1] ** 2))[i_rho]
            + torch.log(phi_e[1:] - phi_e[:-1])[i_phi] + torch.log(l_e[1:] - l_e[:-1])[i_l])
    assert np.allclose(model.t_edges.cpu().numpy(), np.clip(meta["t_edges"], 0, meta["t_max"]), atol=1e-3)

    # fresh data: which training sources are replaced, and by which fresh PPC sources
    ds_tr = SparseHistDataset(a.source, "train")
    n_tr = ds_tr.n_cfg if a.limit is None else min(a.limit, ds_tr.n_cfg)
    n_f = 0 if a.keep else int(round(a.alpha * n_tr))
    kept, dsk = {}, None                                  # kept real sources: gid -> index in the --keep cache
    if a.keep:
        mk = json.loads((Path(a.keep) / "meta.json").read_text())
        bad = [k for k in ("rho_edges", "phi_edges", "l_edges", "t_edges", "t_max", "n_configs", "train_config_ids")
               if mk[k] != meta[k]]
        if bad:
            raise SystemExit(f"{a.keep} does not match {a.source} in {bad}")
        dsk = SparseHistDataset(a.keep, "train")
        wk = {int(g): j for j, g in enumerate(dsk._config_ids)}
        order = np.random.default_rng([a.keep_seed, 11]).permutation(ds_tr.n_cfg)      # one order per chain
        gids = [int(ds_tr._config_ids[i]) for i in order if i < n_tr][:int(round(a.alpha * n_tr))]
        kept = {g: wk[g] for g in gids}
        real_k = SF.load(a.keep)
        for g in gids:                                    # same source: position, direction, energy, exposure
            assert all(np.allclose(mk[k][g], meta[k][g]) for k in PER_CONFIG if k != "config_direction"), g
            if showers is not None:
                showers[g] = real_k[g]
        print(f"kept real data: {len(kept)} of {n_tr} training sources keep their PPC light from {a.keep}", flush=True)
    replaced = set()
    fresh = []                                            # (cache, its meta, its dataset, local index, its gid)
    if n_f:
        rng = np.random.default_rng([a.round, 7])
        replaced = set(int(g) for g in rng.choice(ds_tr._config_ids[:n_tr], n_f, replace=False))
        n_fd = int(round(a.f * n_f))                     # fresh double cascades this round
        fresh = (take_slice(a.fresh, meta, a.source, n_f - n_fd, a.round, "fresh")
                 + take_slice(a.fresh_double, meta, a.source, n_fd, a.round, "fresh_double"))
        print(f"fresh data: {n_f} of {n_tr} training sources replaced, {n_f - n_fd} singles and {n_fd} double cascades",
              flush=True)

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    writer = gt.CacheWriter(a.out, set(meta["val_config_ids"]), zstd_level=3)
    for split in ("val", "train"):
        ds = SparseHistDataset(a.source, split)
        n = ds.n_cfg if a.limit is None else min(a.limit, ds.n_cfg)
        for j in range(n):
            gid = int(ds._config_ids[j])
            if gid in replaced:
                continue
            if split == "train" and gid in kept:
                occ, nnz, tid, cnt = dsk.decode_config(kept[gid])
                writer.write(gid, (occ.astype(np.uint32), nnz.astype(np.uint32), tid.astype(np.uint16),
                                   cnt.astype(np.uint32)))
                continue
            writer.write(gid, expected_and_sample(model, grid, ds.config_meta[j], gen, dev,
                                                  None if render is None else render[gid]))
            if j % 500 == 0:
                print(f"{split}: {j}/{n}", flush=True)
    n0 = int(meta["n_configs"])
    for i, (c, mc, dsc, j, g) in enumerate(fresh):
        occ, nnz, tid, cnt = dsc.decode_config(j)
        writer.write(n0 + i, (occ.astype(np.uint32), nnz.astype(np.uint32), tid.astype(np.uint16),
                              cnt.astype(np.uint32)))
    writer.close()

    out = Path(a.out)
    m = dict(meta)
    m.update({
        "n_train_photons_total": int(writer.total_counts["train"]),
        "n_val_photons_total": int(writer.total_counts["val"]),
        "train_config_ids": writer.config_ids["train"], "val_config_ids": writer.config_ids["val"],
        "train_n_occ": writer.n_occ_per_cfg["train"], "val_n_occ": writer.n_occ_per_cfg["val"],
        "train_total_count": writer.total_per_cfg["train"], "val_total_count": writer.total_per_cfg["val"],
        "max_n_occ_per_config": writer.max_n_occ, "zstd_level": 3,
        "generated_from_kernel": str(Path(a.kernel).resolve()), "generated_from_cache": str(Path(a.source).resolve()),
        "poisson_seed": a.seed, "shower_sampler": a.sampler, "real_showers": a.real_showers,
    })
    if fresh:
        for k in PER_CONFIG:
            m[k] = list(meta[k]) + [mc[k][g] for _, mc, _, _, g in fresh]
        m["n_configs"] = n0 + len(fresh)
        m["fresh"] = {"alpha": a.alpha, "round": a.round, "f": a.f, "replaced": sorted(replaced),
                      "sources": [{"cache": str(Path(c).resolve()), "gid": g, "new_gid": n0 + i}
                                  for i, (c, _, _, _, g) in enumerate(fresh)]}
    if kept:
        m["kept"] = {"cache": str(Path(a.keep).resolve()), "alpha": a.alpha, "seed": a.keep_seed, "gids": sorted(kept)}
    (out / "meta.json").write_text(json.dumps(m))
    if showers is not None:
        E_out, sh_out = E_all, showers
        if fresh:
            real = {c: SF.load(c) for c in a.fresh + a.fresh_double}
            E_out = np.concatenate([E_all, [mc["config_E_dep"][g] for _, mc, _, _, g in fresh]])
            sh_out = np.concatenate([showers, np.stack([real[c][g] for c, _, _, _, g in fresh])])
        SF.write(out / "showers.json", E_out, sh_out, "sampled" if a.sampler else "real",
                 {"sampler": a.sampler, "seed": a.seed, "kernel": str(Path(a.kernel).resolve()),
                  "fresh_from": n0 if fresh else None})
    elif (Path(a.source) / "showers.json").exists():
        shutil.copy(Path(a.source) / "showers.json", out / "showers.json")
    if fresh:                                             # every fresh source must come back unchanged
        dso = SparseHistDataset(out, "train")
        where = {int(g): j for j, g in enumerate(dso._config_ids)}
        for i, (c, mc, dsc, j, g) in enumerate(fresh):
            x, y = dsc.decode_config(j), dso.decode_config(where[n0 + i])
            assert all(np.array_equal(u, v) for u, v in zip(x, y)), (c, g)
            assert np.allclose(dsc.config_meta[j][:8], dso.config_meta[where[n0 + i]][:8]), (c, g)
        print(f"fresh check passed: {len(fresh)} sources identical to their PPC origin", flush=True)
    if kept:                                              # every kept source must come back unchanged
        dso = SparseHistDataset(out, "train")
        where = {int(g): j for j, g in enumerate(dso._config_ids)}
        for g, j in kept.items():
            x, y = dsk.decode_config(j), dso.decode_config(where[g])
            assert all(np.array_equal(u, v) for u, v in zip(x, y)), g
            assert np.allclose(dsk.config_meta[j][:8], dso.config_meta[where[g]][:8]), g
        print(f"kept check passed: {len(kept)} sources identical to their PPC origin", flush=True)
    print(f"wrote {out}: train {len(writer.config_ids['train'])}, val {len(writer.config_ids['val'])} sources")


if __name__ == "__main__":
    main()
