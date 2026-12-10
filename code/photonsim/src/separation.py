"""Separation L [m] of the two showers of an overlay source (hadronic_tables.py --overlay).

An overlay source is two independent FLUKA pi+ showers of energy E / 2 each on one axis, the second
a distance L further along it and L / c later. It is a model of a rare long-separation tail, not of
tau physics: except for decay:, L does not depend on the energy. A SPEC names how L is drawn:

  loguniform:LO:HI   log-uniform between LO and HI metres (round-0 renderer training: every L covered)
  fixed:L            every source at L metres (references)
  tail:F             the truth of the self-training chains: lognormal bulk (median BULK_M, sigma
                     BULK_S in ln L) with weight 1 - F, lognormal tail (TAIL_M, TAIL_S) with weight F
  decay:M:LMAX       a decay length: exponential with mean M metres x (E / 1 PeV), cut off at LMAX metres
                     (needs the energies E; a physical law for the chains, long L rare and tied to energy)
"""
import math

import numpy as np

BULK_M, BULK_S, TAIL_M, TAIL_S = 2.0, 0.6, 40.0, 0.2
CUT_M = 20.0                         # L above this counts as the tail


def draw(spec, n, rng, E=None):
    """n separations [m] from SPEC (E [GeV], length n, for decay:)."""
    kind, *par = spec.split(":")
    par = [float(v) for v in par]
    if kind == "loguniform":
        return np.exp(rng.uniform(math.log(par[0]), math.log(par[1]), n))
    if kind == "fixed":
        return np.full(n, par[0])
    if kind == "tail":
        tail = rng.uniform(size=n) < par[0]
        z = rng.normal(size=n)
        return np.exp(np.where(tail, math.log(TAIL_M) + TAIL_S * z, math.log(BULK_M) + BULK_S * z))
    if kind == "decay":
        m = par[0] * np.asarray(E, dtype=float) / 1e6
        return -m * np.log1p(-rng.uniform(size=n) * -np.expm1(-par[1] / m))      # exponential, truncated at LMAX
    raise ValueError(f"unknown separation spec {spec}")
