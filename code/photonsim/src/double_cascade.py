"""Realistic tau-neutrino charged-current double cascades at a given deposited energy.

A nu_tau CC interaction at neutrino energy E_nu makes a hadronic shower of energy y E_nu at the
vertex and a tau of energy (1 - y) E_nu. The tau travels a distance d ~ Exp(E_tau / m_tau * c tau)
and decays. Its visible energy z E_tau makes the second shower: a hadronic shower for the
hadronic channels, an EM shower for tau -> e nu nu. The channel tau -> mu nu nu gives a muon
track and no second shower, so it is not a double cascade and is drawn again.

Inputs and where they come from:
  y            CSMS charged-current d sigma / dy, average of proton and neutron targets, from
               TauRunner's tables (resources/cross_section_tables/CSMS_nu_{p,n}_dsde_CC.pkl).
               The tables start at 1 TeV, below that the 1 TeV shape is used.
  channel, z   TauRunner's tau decay model (taurunner/particle/utils.py): branching ratios and
               the nu_tau energy-fraction spectra of each channel, for a left-handed tau (P = -1).
               The visible fraction is 1 - z_nu for the hadronic channels. For tau -> e nu nu the
               electron has the same lab spectrum as the nu_tau (V-A, as e and nu_mu in muon decay).
  d            m_tau = 1.77686 GeV, c tau = 87.03 um (PDG). Tau energy losses before the decay
               are negligible below about 10 PeV.

Energy convention. The source energy E (the table's E_dep) is the deposited energy,
E = (y + z (1 - y)) E_nu = v E_nu, the same meaning as for a single shower. For a neutrino flux
E_nu^-gamma, the events at a fixed E have p(v) weighted by v^(gamma - 1), applied here by
rejection (gamma = 2.5 by default, close to the measured astrophysical index). y is drawn from
the cross section at E_nu = E rather than at E / v. <y> changes by about 0.05 per decade, so the
error is small.

  python double_cascade.py          tests against the input spectra (CPU, seconds)
"""
import math
import pickle
from pathlib import Path

import numpy as np

TR = Path(__file__).resolve().parents[3] / "TauRunner-glashow" / "taurunner" / "resources" / "cross_section_tables"
M_TAU = 1.77686                       # GeV
C_TAU_M = 87.03e-6                    # m
E_XS_MIN = 1e3                        # GeV, lowest energy of the CSMS tables
DECAY_LEN_M_PER_GEV = C_TAU_M / M_TAU  # about 49 m per PeV

# TauRunner taurunner/particle/utils.py (copied: importing taurunner needs PROPOSAL)
R_PI, R_RHO, R_A1 = 0.07856 ** 2, 0.43335 ** 2, 0.70913 ** 2
CHANNELS = ["e", "mu", "pi", "rho", "a1", "had"]
BR = np.array([0.18, 0.18, 0.12, 0.26, 0.13, 0.13])
P_TAU = -1.0


def _lepton(z, P):
    return (5 / 3 - 3 * z ** 2 + 4 / 3 * z ** 3) + P * (1 / 3 - 3 * z ** 2 + 8 / 3 * z ** 3)


def _two_body(z, P, R, pol):
    ok = (1 - R - z) > 0
    return np.where(ok, 1 / (1 - R) - P * (2 * z - 1 + R) / (1 - R) * pol, 0.0)


def nu_spectrum(channel, z, P=P_TAU):
    """dN/dz of the nu_tau energy fraction z for one decay channel (unnormalized)."""
    z = np.asarray(z, float)
    if channel in ("e", "mu"):
        return _lepton(z, P)
    if channel == "pi":
        return _two_body(z, P, R_PI, 1 / (1 - R_PI))
    if channel == "rho":
        return _two_body(z, P, R_RHO, (1 - 2 * R_RHO) / (1 + 2 * R_RHO))
    if channel == "a1":
        return _two_body(z, P, R_A1, (1 - 2 * R_A1) / (1 + 2 * R_A1))
    return np.where(0.3 - z > 0, 1 / 0.3, 0.0)


Z_GRID = np.linspace(0, 1, 20001)[1:-1]


def _cdf(w):
    c = np.cumsum(w)
    return c / c[-1]


NU_CDF = {ch: _cdf(np.clip(nu_spectrum(ch, Z_GRID), 0, None)) for ch in CHANNELS}


class Inelasticity:
    """Sampler of y from the CSMS CC d sigma / dy (TauRunner tables, average of p and n)."""

    def __init__(self):
        self.spl = [pickle.load(open(TR / f"CSMS_nu_{t}_dsde_CC.pkl", "rb")) for t in ("p", "n")]
        self.logy = np.linspace(np.log(1e-6), np.log(1 - 1e-6), 4000)
        self._cache = {}

    def dsdy(self, E, y):
        """d sigma / dy up to a constant at E [GeV] (TauRunner's jeff_diff_xs, energies in eV).

        The CSMS tables start at 1 TeV, so below that the 1 TeV shape is used. There the tau
        travels under 5 cm and the two showers are not separable.
        """
        E = max(E, E_XS_MIN) * 1e9
        zz = ((1 - np.asarray(y, float)) * E - 1.0) / (E - 1.0)
        return sum(np.exp(s(np.full_like(zz, np.log(E)), zz, grid=False)) for s in self.spl)

    def cdf(self, E):
        key = round(math.log10(E), 2)
        if key not in self._cache:
            Eg = 10 ** key
            y = np.exp(self.logy)
            self._cache[key] = _cdf(self.dsdy(Eg, y) * y)          # density in ln y
        return self._cache[key]

    def sample(self, E, rng):
        return float(np.exp(np.interp(rng.uniform(), self.cdf(E), self.logy)))


def draw(E, rng, xs, gamma=2.5):
    """One double cascade at deposited energy E [GeV]. Returns a dict of the event."""
    while True:
        ch = CHANNELS[rng.choice(len(CHANNELS), p=BR)]
        if ch == "mu":
            continue
        z_nu = float(np.interp(rng.uniform(), NU_CDF[ch], Z_GRID))
        z_vis = z_nu if ch == "e" else 1.0 - z_nu
        y = xs.sample(E, rng)
        v = y + z_vis * (1 - y)
        if rng.uniform() < v ** (gamma - 1):
            break
    E_nu = E / v
    E_tau = (1 - y) * E_nu
    return {"channel": ch, "y": y, "z_vis": z_vis, "E_nu": E_nu, "E_tau": E_tau,
            "E1": y * E_nu, "E2": z_vis * E_tau, "pdg2": 11 if ch == "e" else 211,
            "d_m": float(rng.exponential(E_tau * DECAY_LEN_M_PER_GEV))}


def _test():
    rng = np.random.default_rng(0)
    xs = Inelasticity()
    print("<y> of CSMS nu CC by E_nu:")
    for E in (1e2, 1e3, 1e4, 1e5, 1e6):
        y = np.exp(xs.logy)
        w = xs.dsdy(E, y) * y
        print(f"  {E:8.0e} GeV  <y> = {(w * y).sum() / w.sum():.3f}")
    print("nu_tau fraction per channel (P = -1), normalization and mean:")
    dz = Z_GRID[1] - Z_GRID[0]
    for ch in CHANNELS:
        f = nu_spectrum(ch, Z_GRID)
        print(f"  {ch:4s} integral {f.sum() * dz:.4f}  <z_nu> {(f * Z_GRID).sum() / f.sum():.3f}  min {f.min():.3f}")
    print("drawn events (gamma = 2.5 and 1), 20000 each:")
    for gamma in (2.5, 1.0):
        for E in (1e4, 1e5, 1e6):
            ev = [draw(E, rng, xs, gamma) for _ in range(20000)]
            ch = np.array([e["channel"] for e in ev])
            d = np.array([e["d_m"] for e in ev])
            Et = np.array([e["E_tau"] for e in ev])
            s = np.array([e["E2"] for e in ev]) / E
            ok = np.allclose([e["E1"] + e["E2"] for e in ev], E)
            print(f"  gamma {gamma} E {E:.0e}: energy sum ok {ok}; e share {np.mean(ch == 'e'):.3f} "
                  f"(expect {0.18 / 0.82:.3f} at gamma 1); median d {np.median(d):6.2f} m, "
                  f"mean d / (E_tau * 49 m/PeV) {d.mean() / (Et.mean() * DECAY_LEN_M_PER_GEV):.3f}; "
                  f"d > 10 m {np.mean(d > 10):.3f}; median E2/E {np.median(s):.2f}")


if __name__ == "__main__":
    _test()
