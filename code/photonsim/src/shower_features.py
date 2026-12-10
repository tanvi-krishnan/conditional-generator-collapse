"""Per-source shower inputs for candela: one shower, or the two showers of a double cascade.

A shower record (showers.json, one per source in global-id order) holds the source energy E,
the gamma profile dl/dx ~ Gamma(x; a, scale) along the axis and the EM-equivalent energy E_em.
Each shower is described by three inputs,

  log brightness   ln(E_em / E)        light relative to an EM shower of the same energy
  depth  [m]       a * scale           mean emission position along the axis
  length [m]       sqrt(a) * scale     spread of the emission along the axis

A double cascade (hadronic_tables.py --double) has a record with "double": true and the two
showers in "sub", each with its own energy. A source gets eight inputs:

  0-2  the first shower (the only one for a single shower), relative to its own energy
  3    second_fraction     E2 / E, the share of the energy in the second shower (0 for a single)
  4    second_offset [m]   d, where the second shower starts along the axis (0 for a single)
  5-7  the second shower, relative to E2 (0 for a single)

Candela's own 14 features are unchanged and the eight are appended (22 in total). The fixed
feature standardization in train_shower.py puts all of them on a unit scale. Kernels trained
before the double cascades have the first three only: for_kernel() cuts the inputs to fit.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

ONE = ["log_brightness", "depth_m", "length_m"]
SHOWER_NAMES = ONE + ["second_fraction", "second_offset_m"] + ["second_" + n for n in ONE]
SHOWER_DIM = len(SHOWER_NAMES)
# How the renderer is fed the inputs (Nov 16 2026). Kernels record it in their checkpoint
# ("shower_encoding"); kernels without the entry took the raw inputs.
#   "log1p_d"       the separation d (0 to ~500 m) as ln(1 + d / 1 m): a renderer trained on raw d
#                   generalized far worse (held-out light error 3-8% against 1%)
#   "log1p_d+perE"  also each shower's three inputs relative to the FLUKA showers of its own energy,
#                   (x - mu(E)) / sigma(E), so that a shower one sigma from typical looks the same at
#                   1 TeV and 1 PeV. With one scale over all energies the brightness spread at 1 PeV
#                   (0.03) was a small part of the input range and the renderer passed on only 60-80%
#                   of it. mu and sigma are fixed fits to the PPC training tables (shower_norm.json,
#                   fit_shower_norm.py), never refit to self-training data, so a sampler that loses
#                   spread still gives smaller inputs. The second shower is scaled at its own energy.
ENCODING = "log1p_d+perE"
# Overlay model (SHOWER_INPUTS=sep in the environment, separation.py): every source is two E/2 showers
# a distance L apart and the renderer takes one input, ln(1 + L / 1 m). Shower records keep the
# eight-input layout (second_fraction 0.5, second_offset L), so the rest of the code reads them unchanged.
SEP_ONLY = os.environ.get("SHOWER_INPUTS") == "sep"
SEP_NAMES = ["second_offset_m"]
# SEP_BLIND=1 (with SHOWER_INPUTS=sep): the same renderer with its separation input held at 0, so it is
# trained on the same sources without being told L (it can only learn the light averaged over L).
SEP_BLIND = os.environ.get("SEP_BLIND") == "1"
if SEP_ONLY:
    SHOWER_NAMES, SHOWER_DIM, ENCODING = SEP_NAMES, 1, "log1p_d"
NORM_FILE = Path(__file__).resolve().parent / "shower_norm.json"
_NORM = None


def _norm():
    global _NORM
    if _NORM is None:
        _NORM = json.loads(NORM_FILE.read_text())
    return _NORM


def per_energy(x, E, i):
    """Input i (0-2) of showers of energy E [GeV], relative to the FLUKA showers of that energy."""
    n = _norm()
    u = np.clip(np.log10(np.maximum(np.asarray(E, float), 1e-30)), n["log10e"][0], n["log10e"][1])
    mu = np.polyval(n["mu"][i], u)
    sd = np.exp(np.polyval(n["log_sigma"][i], u))
    return (x - mu) / sd


def encode(s, E=None, encoding=ENCODING):
    """Shower inputs [..., n] (n = 3 or 8) of sources with energies E -> what the renderer takes."""
    s = np.array(s, dtype=np.float32, copy=True)
    if encoding is None:
        return s
    if encoding not in ("log1p_d", "log1p_d+perE"):
        raise ValueError(f"unknown shower encoding {encoding}")
    if encoding == "log1p_d+perE":
        if E is None:
            raise ValueError("per-energy encoding needs the source energies")
        E = np.broadcast_to(np.asarray(E, float), s.shape[:-1])
        for i in range(3):
            s[..., i] = per_energy(s[..., i], E, i)
        if s.shape[-1] > 4:
            dbl = s[..., 3] > 0
            E2 = s[..., 3] * E
            for i in range(3):
                s[..., 5 + i] = np.where(dbl, per_energy(s[..., 5 + i], E2, i), 0.0)
    if s.shape[-1] > 4:
        s[..., 4] = np.log1p(s[..., 4])
    return s


def sep_inputs(s):
    """Shower inputs [..., 8] -> what a separation-only renderer takes, [..., 1]."""
    x = np.log1p(np.asarray(s, dtype=np.float32)[..., 4:5])
    return np.zeros_like(x) if SEP_BLIND else x


def from_params(E, a, scale_m, E_em):
    """(E, a, scale, E_em) -> (log brightness, depth, length); works on scalars or arrays."""
    return np.stack([np.log(np.asarray(E_em) / np.asarray(E)),
                     np.asarray(a) * np.asarray(scale_m),
                     np.sqrt(np.asarray(a)) * np.asarray(scale_m)], -1)


def to_params(E, s):
    """Inverse of from_params: shower inputs [..., 3] -> dict of E, a, scale_m, E_em arrays."""
    E = np.asarray(E, dtype=float)
    depth, length = s[..., 1], s[..., 2]
    return {"E": E, "a": (depth / length) ** 2, "scale_m": length ** 2 / depth,
            "E_em": E * np.exp(s[..., 0])}


def _one(r):
    return from_params(r["E"], r["a"], r["scale_m"], r["E_em"])


def from_record(r):
    """One showers.json record -> its eight inputs."""
    if r.get("double") and not r["sub"]:                  # overlay source drawn by the separation sampler
        return np.array([0, 0, 0, 0.5, r["d_m"], 0, 0, 0], dtype=float)
    if r.get("double"):
        s1, s2 = r["sub"]
        return np.concatenate([_one(s1), [s2["E"] / r["E"], r["d_m"]], _one(s2)])
    return np.concatenate([_one(r), np.zeros(5)])


def load(cache_dir):
    """Shower inputs for every source of a cache, indexed by global source id: [n_configs, 8]."""
    sh = json.loads((Path(cache_dir) / "showers.json").read_text())["showers"]
    if not all("a" in r or r.get("double") for r in sh):
        raise ValueError(f"{cache_dir}/showers.json has sources without a shower shape "
                         f"(shape {json.loads((Path(cache_dir) / 'showers.json').read_text())['shape']})")
    return np.stack([from_record(r) for r in sh]).astype(np.float32)


def is_double(s):
    """Which rows of shower inputs [..., 8] are double cascades."""
    return np.asarray(s)[..., 3] > 0


def for_kernel(s, ck, E):
    """Shower inputs of sources with energies E as a kernel takes them: cut to the ones it was trained
    with (3 for kernels before doubles) and encoded as it was trained (raw for kernels before Nov 16 2026)."""
    if list(ck["shower_features"]) == SEP_NAMES:
        return sep_inputs(s)
    n = len(ck["shower_features"])
    if n < SHOWER_DIM and np.any(is_double(s)):
        raise ValueError("a kernel without double-cascade inputs cannot render double cascades")
    return encode(np.asarray(s)[..., :n], E, ck.get("shower_encoding"))


def add_columns(ds, cache_dir):
    """Append the shower inputs, encoded for the renderer (encode), to a SparseHistDataset's per-source
    metadata (columns 8-15)."""
    s = load(cache_dir)
    E_sh = [r["E"] for r in json.loads((Path(cache_dir) / "showers.json").read_text())["showers"]]
    if not np.allclose(E_sh, ds.meta["config_E_dep"], rtol=1e-5):
        raise ValueError(f"{cache_dir}: showers.json energies do not match the cache's sources")
    E = np.asarray(E_sh, float)[ds._config_ids]
    cols = sep_inputs(s[ds._config_ids]) if SEP_ONLY else encode(s[ds._config_ids], E)
    ds.config_meta = np.concatenate([ds.config_meta[:, :8], cols], 1).astype(np.float32)


def append(features, shower):
    """Candela features [..., 14] and per-cell shower inputs [..., n] -> [..., 14 + n] (torch or numpy)."""
    if torch.is_tensor(features):
        return torch.cat([features, shower.to(features.dtype)], -1)
    return np.concatenate([features, np.asarray(shower, dtype=features.dtype)], -1)


def write(path, E, s, shape, extra=None):
    """Write showers.json for sources with energies E and shower inputs s [n, 8] (global-id order)."""
    E = np.asarray(E, dtype=float)
    keys = ("E", "a", "scale_m", "E_em")
    rows = []
    for i in range(len(E)):
        if SEP_ONLY:
            rows.append({"E": float(E[i]), "double": True, "d_m": float(s[i, 4]), "sub": []})
        elif is_double(s[i]):
            E2 = E[i] * float(s[i, 3])
            p1, p2 = to_params(E[i] - E2, s[i, :3]), to_params(E2, s[i, 5:8])
            rows.append({"E": float(E[i]), "double": True, "d_m": float(s[i, 4]),
                         "sub": [{k: float(p1[k]) for k in keys}, {k: float(p2[k]) for k in keys}]})
        else:
            p = to_params(E[i], s[i, :3])
            rows.append({k: float(p[k]) for k in keys})
    Path(path).write_text(json.dumps({"shape": shape, **(extra or {}), "showers": rows}, indent=1))
