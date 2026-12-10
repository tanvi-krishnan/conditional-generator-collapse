"""Make a training cache with a set share f of double cascades, from a single-shower cache and a
double-cascade cache.

  python mix_caches.py OUT SINGLES DOUBLES --f F [--n_train 3840] [--n_val 256] [--seed 0]
  python mix_caches.py --check OUT SINGLES DOUBLES     compare every source with its origin

The new cache has n_train training and n_val validation sources, round(f n) of each split
double cascades. Singles come from the SINGLES cache's own splits. Doubles come from the DOUBLES
training split (double batches have no validation split): the first round(f n_val) of a random
permutation go to validation, the next round(f n_train) to training. Within each origin and split,
sources are picked by a random permutation with --seed. Sources get new ids, singles first, and
the compressed light maps are copied unchanged. showers.json follows the new ids.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_caches import PER_CONFIG, PER_BLOCK, MAY_DIFFER, SPLITS               # noqa: E402

KEEP_DIFFER = MAY_DIFFER | {"merged_from"}


def meta_of(d):
    return json.loads((Path(d) / "meta.json").read_text())


def split_files(d, s):
    d = Path(d)
    return (np.fromfile(d / f"{s}_offsets.bin", dtype=np.int64),
            np.fromfile(d / f"{s}_config_ids.bin", dtype=np.int32))


def plan(singles, doubles, f, n_train, n_val, seed):
    """[(split, origin cache, origin split, origin local index)] in new-id order."""
    rng = np.random.default_rng(seed)
    n_dt, n_dv = round(f * n_train), round(f * n_val)
    rows = []
    for s, n in (("train", n_train - n_dt), ("val", n_val - n_dv)):
        _, ids = split_files(singles, s)
        if n > len(ids):
            sys.exit(f"{singles} has {len(ids)} {s} sources, need {n}")
        rows += [(s, singles, s, int(j)) for j in np.sort(rng.permutation(len(ids))[:n])]
    _, ids = split_files(doubles, "train")
    if n_dt + n_dv > len(ids):
        sys.exit(f"{doubles} has {len(ids)} sources, need {n_dt + n_dv}")
    perm = rng.permutation(len(ids))
    rows += [("train", doubles, "train", int(j)) for j in np.sort(perm[n_dv:n_dv + n_dt])]
    rows += [("val", doubles, "train", int(j)) for j in np.sort(perm[:n_dv])]
    return rows


def mix(out, singles, doubles, f, n_train, n_val, seed):
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} already exists")
    ms, md = meta_of(singles), meta_of(doubles)
    bad = [k for k in set(ms) | set(md) if k not in KEEP_DIFFER and ms.get(k) != md.get(k)]
    if bad:
        sys.exit(f"{doubles} does not match {singles} in: {sorted(bad)}")
    if md["physics_manifest"]["ice_files_sha256"] != ms["physics_manifest"]["ice_files_sha256"]:
        sys.exit("different ice files")
    rows = plan(singles, doubles, f, n_train, n_val, seed)
    metas = {singles: ms, doubles: md}
    showers = {c: json.loads((Path(c) / "showers.json").read_text()) for c in (singles, doubles)}
    files = {(c, s): split_files(c, s) for c in (singles, doubles) for s in SPLITS}
    pos = {(c, s): {g: j for j, g in enumerate(files[(c, s)][1])} for c in (singles, doubles) for s in SPLITS}

    out.mkdir(parents=True)
    meta = dict(ms)
    meta.update({k: [] for k in PER_CONFIG})
    for s in SPLITS:
        meta[f"{s}_config_ids"] = []
        for n in PER_BLOCK:
            meta[f"{s}_{n}"] = []
    sh_out, origin = [], []
    for s in SPLITS:
        offsets, base = [0], 0
        with open(out / f"{s}_blocks.bin", "wb") as fo:
            for new_split, c, cs, j in rows:
                if new_split != s:
                    continue
                o, ids = files[(c, cs)]
                g = int(ids[j])
                with open(Path(c) / f"{cs}_blocks.bin", "rb") as fi:
                    fi.seek(int(o[j])); blob = fi.read(int(o[j + 1] - o[j]))
                fo.write(blob)
                base += len(blob); offsets.append(base)
                new = len(origin)
                origin.append({"cache": str(Path(c).resolve()), "split": cs, "gid": g})
                meta[f"{s}_config_ids"].append(new)
                for k in PER_CONFIG:
                    meta[k].append(metas[c][k][g])
                for n in PER_BLOCK:
                    meta[f"{s}_{n}"].append(metas[c][f"{cs}_{n}"][j])
                sh_out.append(showers[c]["showers"][g])
        np.asarray(offsets, np.int64).tofile(out / f"{s}_offsets.bin")
        np.asarray(meta[f"{s}_config_ids"], np.int32).tofile(out / f"{s}_config_ids.bin")
    N = len(origin)
    meta["n_configs"] = N
    for s in SPLITS:
        meta[f"n_{s}_photons_total"] = int(sum(meta[f"{s}_total_count"]))
    meta["max_n_occ_per_config"] = max(max(meta[f"{s}_n_occ"]) for s in SPLITS)
    meta["val_frac"] = len(meta["val_config_ids"]) / N
    meta["mixed_from"] = {"singles": str(Path(singles).resolve()), "doubles": str(Path(doubles).resolve()),
                          "f": f, "seed": seed, "origin": origin}
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "showers.json").write_text(json.dumps({
        "shape": "mixed", "f": f, "shower_seed": [showers[singles]["shower_seed"], showers[doubles]["shower_seed"]],
        "showers": sh_out}, indent=1))
    nd = {s: sum(1 for r, c, *_ in rows if r == s and c == doubles) for s in SPLITS}
    print(f"mixed {out}: train {len(meta['train_config_ids'])} ({nd['train']} doubles), "
          f"val {len(meta['val_config_ids'])} ({nd['val']} doubles)")


def check(out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "repos" / "candela"))
    from candela.kernel.data import SparseHistDataset
    m = meta_of(out)
    org = m["mixed_from"]["origin"]
    sh = json.loads((Path(out) / "showers.json").read_text())["showers"]
    cache = {}
    n = 0
    for s in SPLITS:
        ds = SparseHistDataset(out, s)
        for j in range(ds.n_cfg):
            g = int(ds._config_ids[j]); o = org[g]
            key = (o["cache"], o["split"])
            if key not in cache:
                dso = SparseHistDataset(o["cache"], o["split"])
                cache[key] = (dso, {int(x): i for i, x in enumerate(dso._config_ids)},
                              json.loads((Path(o["cache"]) / "showers.json").read_text())["showers"])
            dso, where, sho = cache[key]
            jo = where[o["gid"]]
            assert all(np.array_equal(u, v) for u, v in zip(ds.decode_config(j), dso.decode_config(jo))), (s, g)
            assert np.allclose(ds.config_meta[j], dso.config_meta[jo]), (s, g)
            assert sh[g] == sho[o["gid"]], (s, g)
            n += 1
    print(f"check passed: {n} sources identical to their origin (light maps, source settings, showers)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("out"); p.add_argument("singles"); p.add_argument("doubles")
    p.add_argument("--f", type=float, default=0.1)
    p.add_argument("--n_train", type=int, default=3840); p.add_argument("--n_val", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not a.check:
        mix(a.out, a.singles, a.doubles, a.f, a.n_train, a.n_val, a.seed)
    check(a.out)
