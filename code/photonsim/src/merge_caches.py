"""Merge candela table caches made in separate batches into one cache.

Each batch is a folder written by hadronic_tables.py (generate_tables.py format 4). The merged
cache lists the configurations of the first batch, then the second, and so on, so the
configuration ids of batch k are shifted by the number of configurations before it. The
compressed per-configuration blocks are copied unchanged.

Batches must share every binning and physics setting. Only the sampling seeds, the validation
fraction and the PPC binary (A100 and H200 builds differ) may differ. Batch k is made with
--seed 2k --shower_seed k (generate_tables also uses --seed + 1), and every batch after the
first with --val_frac 0, so the validation set stays the one from the first batch and no source
or shower repeats. The merge refuses batches whose seeds overlap.

  python merge_caches.py OUT BATCH1 BATCH2 [...]   merge
  python merge_caches.py --check OUT BATCH1 [...]  compare every merged configuration with its batch
"""
import argparse, json, shutil, sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val")
PER_CONFIG = ["config_x_s", "config_y_s", "config_z_s", "config_cos_theta_s", "config_phi_s",
              "config_direction", "config_E_dep", "config_exposure"]
PER_BLOCK = ["n_occ", "total_count"]                       # stored as <split>_<name>, in block order
MAY_DIFFER = {"n_configs", "sobol_seed", "val_frac", "val_seed", "physics_manifest",
              "n_train_photons_total", "n_val_photons_total", "max_n_occ_per_config",
              "train_config_ids", "val_config_ids", "merged_from"}
MAY_DIFFER |= set(PER_CONFIG) | {f"{s}_{n}" for s in SPLITS for n in PER_BLOCK}


def load(d):
    return json.loads((Path(d) / "meta.json").read_text())


def merge(out, batches):
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} already exists")
    metas = [load(b) for b in batches]
    m0 = metas[0]
    for b, m in zip(batches[1:], metas[1:]):
        bad = [k for k in set(m0) | set(m) if k not in MAY_DIFFER and m0.get(k) != m.get(k)]
        if bad:
            sys.exit(f"{b} does not match {batches[0]} in: {sorted(bad)}")
        if m["physics_manifest"]["ice_files_sha256"] != m0["physics_manifest"]["ice_files_sha256"]:
            sys.exit(f"{b} used different ice files")
    # generate_tables draws the bulk sources with --seed, the anchor shell with --seed + 1 and the
    # validation sources with --val_seed and --val_seed + 1 (positions and energies alike), so a
    # batch uses all of these. Shared seeds between batches mean repeated or correlated sources.
    used = []
    for m in metas:
        s = {m["sobol_seed"], m["sobol_seed"] + 1}
        if m["val_config_ids"]:
            s |= {m["val_seed"], m["val_seed"] + 1}
        used.append(s)
    for i in range(len(batches)):
        for j in range(i):
            if used[i] & used[j]:
                sys.exit(f"{batches[i]} and {batches[j]} share source seeds {sorted(used[i] & used[j])}. "
                         "Use --seed 2k for batch k (0, 2, 4, ...), avoiding the validation seeds.")
    sh = [json.loads((Path(b) / "showers.json").read_text())["shower_seed"] for b in batches]
    if len(set(sh)) < len(sh):
        sys.exit(f"batches share a shower seed (--shower_seed): {sh}. Same seed means repeated showers.")

    out.mkdir(parents=True)
    meta = {k: v for k, v in m0.items()}
    meta.update({k: [] for k in PER_CONFIG})
    for s in SPLITS:
        meta[f"{s}_config_ids"] = []
        for n in PER_BLOCK:
            meta[f"{s}_{n}"] = []
    shift = 0
    for b, m in zip(batches, metas):
        for k in PER_CONFIG:
            meta[k] += m[k]
        for s in SPLITS:
            meta[f"{s}_config_ids"] += [i + shift for i in m[f"{s}_config_ids"]]
            for n in PER_BLOCK:
                meta[f"{s}_{n}"] += m[f"{s}_{n}"]
        shift += m["n_configs"]
    meta["n_configs"] = shift
    for s in SPLITS:
        meta[f"n_{s}_photons_total"] = sum(m[f"n_{s}_photons_total"] for m in metas)
    meta["max_n_occ_per_config"] = max(m["max_n_occ_per_config"] for m in metas)
    meta["val_frac"] = len(meta["val_config_ids"]) / shift
    meta["merged_from"] = [{"path": str(Path(b).resolve()), "n_configs": m["n_configs"],
                            "sobol_seed": m["sobol_seed"], "val_frac": m["val_frac"],
                            "ppc_sha256": m["physics_manifest"]["ppc_sha256"]}
                           for b, m in zip(batches, metas)]

    shift = 0
    for s in SPLITS:
        offsets, ids, base = [np.zeros(1, np.int64)], [], 0
        with open(out / f"{s}_blocks.bin", "wb") as f:
            shift = 0
            for b, m in zip(batches, metas):
                o = np.fromfile(Path(b) / f"{s}_offsets.bin", dtype=np.int64)
                with open(Path(b) / f"{s}_blocks.bin", "rb") as g:
                    shutil.copyfileobj(g, f, 64 << 20)
                offsets.append(o[1:] + base)
                ids.append(np.fromfile(Path(b) / f"{s}_config_ids.bin", dtype=np.int32) + shift)
                base += int(o[-1])
                shift += m["n_configs"]
        np.concatenate(offsets).tofile(out / f"{s}_offsets.bin")
        ids = np.concatenate(ids).astype(np.int32)
        assert ids.tolist() == meta[f"{s}_config_ids"]
        ids.tofile(out / f"{s}_config_ids.bin")
    (out / "meta.json").write_text(json.dumps(meta))

    showers = [json.loads((Path(b) / "showers.json").read_text()) for b in batches]
    if all(sh["shape"] == showers[0]["shape"] for sh in showers):
        (out / "showers.json").write_text(json.dumps({
            **{k: v for k, v in showers[0].items() if k not in ("showers", "shower_seed")},
            "shower_seed": [sh["shower_seed"] for sh in showers],
            "showers": [r for sh in showers for r in sh["showers"]]}, indent=1))
    else:
        sys.exit("batches have different shower shapes")
    print(f"merged {len(batches)} batches into {out}: {shift} configurations, "
          + ", ".join(f"{s} {len(meta[f'{s}_config_ids'])}" for s in SPLITS))


def check(out, batches):
    """Decode every configuration from the merged cache and from its own batch; they must match."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "repos" / "candela"))
    from candela.kernel.data import SparseHistDataset
    n_checked, shift = 0, 0
    for b in batches:
        mb = load(b)
        for s in SPLITS:
            if not mb[f"{s}_config_ids"]:
                continue
            src, dst = SparseHistDataset(b, s), SparseHistDataset(out, s)
            where = {int(g): j for j, g in enumerate(dst._config_ids)}
            for j, g in enumerate(src._config_ids):
                a, c = src.decode_config(j), dst.decode_config(where[int(g) + shift])
                assert all(np.array_equal(x, y) for x, y in zip(a, c)), (b, s, g)
                assert np.array_equal(src.config_meta[j], dst.config_meta[where[int(g) + shift]]), (b, s, g)
                n_checked += 1
        shift += mb["n_configs"]
    print(f"check PASSED: {n_checked} configurations identical (histograms and source metadata)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("out")
    p.add_argument("batches", nargs="+")
    a = p.parse_args()
    (check if a.check else merge)(a.out, a.batches)
