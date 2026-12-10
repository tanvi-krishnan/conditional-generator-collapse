"""Build a candela training cache where every source is a hadronic (pi+) shower.

Candela's own generator (repos/candela/scripts/generate_tables.py) simulates a unit
EM point cascade per configuration. Here we keep that generator unchanged and only
replace the source record. Each configuration becomes one hadronic shower with
longitudinal profile dl/dx = ltot * Gamma(x; a, scale=Lrad/b):

  --shape fluka   (a, b, ltot) drawn per shower from ACEM's FLUKA distributions
                  (Crawshaw et al., JHEP 04 (2026) 046)
  --shape mean    (a, b) fixed at ACEM's mean shape and ltot at its mean

and, for validation only,

  --shape icetray PPC's own pi+ shape and mean light yield, built from pieces as below
  --shape hadr    PPC's native single hadronic record (its own shape and yield fluctuation)
  --shape point   a plain EM point cascade at the hadron energy (candela's default record)

PPC only knows EM and IceTray-style hadronic profiles, so the shower is written as
N_PIECES small EM cascades ("TR ... e ...") along the axis. Piece positions are the
quantile midpoints of the target gamma profile, shifted and shrunk so that after
PPC adds each piece's own EM extent the total profile has the target mean and
variance. Each piece is emitted at t = x / c and carries 1/N_PIECES of the
EM-equivalent energy E_em = E * ltot / <ltot of an e- at the same E>.

The configuration energy (E_dep, the model's energy feature and exposure) stays the
hadron energy E, so a kernel trained on this cache predicts light per hadronic GeV.
The per-shower parameters are written to showers.json next to the cache.

  --double        (with --shape fluka) every source is a tau-neutrino CC double cascade of
                  deposited energy E, drawn by double_cascade.py: a FLUKA pi+ shower of energy
                  E1 at the source and, a distance d further along the axis and d / c later, the
                  tau decay shower of energy E2 = E - E1 (FLUKA pi+, or FLUKA e- for tau -> e).
                  Each shower is its own chain of N_PIECES EM cascades. Showers below the range
                  of the FLUKA fits (pi+ 10 GeV, e- 1 GeV) use PPC's own mean shape instead.

  --overlay SPEC  (with --shape fluka) every source is two independent FLUKA pi+ showers of energy
                  E / 2 each, the second a distance L further along the axis and L / c later, with L
                  drawn as SPEC says (separation.py). Written to showers.json like a double cascade.

Usage: python hadronic_tables.py --shape fluka [generate_tables.py options]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import double_cascade as DC                         # noqa: E402
import separation as SEP                            # noqa: E402

C = Path(__file__).resolve().parents[2] / "repos" / "candela"
sys.path.insert(0, str(C / "scripts"))
import generate_tables as gt                       # noqa: E402
from candela.geometry import f2k_angles             # noqa: E402
from acem import media, model                       # noqa: E402
from acem.maths import a as a_of, b as b_of         # noqa: E402

PDG_HADRON, PDG_EM = 211, 11
FL = model.Parametrization1D(media.IC3)              # IceCube-center ice, density 0.9216 as in PPC
LRAD_M = FL.medium.lrad / 100.0
PPC_LRAD_M = 0.39652 * 0.910 / 0.9216                # f2k.cxx, CWLR build
C_VAC = 0.299792458                                  # m/ns


def ppc_em_extent(e_piece):
    """Mean and variance [m, m^2] of the longitudinal profile PPC gives an 'e' record."""
    a = 2.01849 + 0.63176 * math.log(max(0.105658389, e_piece))
    s = PPC_LRAD_M / 0.63207
    return a * s, a * s * s


def ppc_hadron(energy):
    """PPC's pi+ shape (a, scale [m]) and mean light-yield factor F (f2k.cxx, CWLR)."""
    a = 1.58357292 + 0.41886807 * math.log(energy)
    F = 1 - (max(2.71828183, energy) / 0.18791678) ** -0.16267529 * (1 - 0.30974123)
    return a, PPC_LRAD_M / 0.33833116, F


FIT_E_MIN = {PDG_HADRON: 10.0, PDG_EM: 1.0}            # GeV, lowest energy of the FLUKA fits


def draw_shower(shape, energy, seed, idx, pdg=PDG_HADRON, stream=()):
    """Return (a, scale [m], E_em [GeV]) for one shower of particle pdg."""
    if shape == "icetray":
        a, s, F = ppc_hadron(energy)
        return a, s, F * energy
    if shape == "mean":
        m = FL.mean(pdg, energy)
        a, s, ltot = m.shape.args[0], m.shape.kwds["scale"] / 100.0, m.ltot
    else:
        rng = np.random.default_rng([seed, idx, *stream])
        ltot = float(FL.ltot_dist(pdg, energy).rvs(random_state=rng))
        ap, bp = FL.THETAS[pdg].sample(math.log10(energy), 1, random_state=rng)[0]
        a, s = float(a_of(ap)), LRAD_M / float(b_of(bp))
    return a, s, energy * ltot / FL.ltot_dist(PDG_EM, energy).mean()


def draw_sub_shower(energy, pdg, seed, idx, stream):
    """One shower of a double cascade: FLUKA inside the fits' range, else PPC's mean shape. Below
    the range a hadron gets the icetray shape, unless that shape is invalid (its parameter turns
    negative at a few MeV, where the shower makes next to no light): then the 1 GeV mean EM shape."""
    if energy >= FIT_E_MIN[pdg]:
        return draw_shower("fluka", energy, seed, idx, pdg, stream) + ("fluka",)
    if pdg == PDG_HADRON:
        a, s, e_em = draw_shower("icetray", energy, seed, idx)
        if a > 0:
            return a, s, e_em, "icetray"
    m = FL.mean(PDG_EM, FIT_E_MIN[PDG_EM])
    return m.shape.args[0], m.shape.kwds["scale"] / 100.0, energy, "em_mean_1GeV"


def pieces(a, s, e_em, n_pieces):
    """Positions along the axis [m] of n_pieces EM cascades of energy e_em / n_pieces."""
    mu_h, var_h = a * s, a * s * s
    mu_e, var_e = ppc_em_extent(e_em / n_pieces)
    q = stats.gamma(a, scale=s).ppf((np.arange(n_pieces) + 0.5) / n_pieces)
    q = q - q.mean()
    return mu_h - mu_e + math.sqrt(max(0.0, var_h - var_e) / q.var()) * q


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shape", choices=["fluka", "mean", "icetray", "hadr", "point"], required=True)
    p.add_argument("--n_pieces", type=int, default=16)
    p.add_argument("--shower_seed", type=int, default=0)
    p.add_argument("--double", action="store_true", help="tau-neutrino CC double cascades")
    p.add_argument("--gamma", type=float, default=2.5, help="neutrino spectral index (--double)")
    p.add_argument("--overlay", metavar="SPEC", help="two E/2 showers a distance L apart (separation.py)")
    ours, rest = p.parse_known_args()
    if (ours.double or ours.overlay) and ours.shape != "fluka":
        p.error("--double and --overlay need --shape fluka")
    if ours.double and ours.overlay:
        p.error("--double or --overlay, not both")
    xs = DC.Inelasticity() if ours.double else None

    showers = {}

    def record(cfg, name, x, energy):
        th, ph = f2k_angles(cfg["theta"], cfg["phi_s"])
        d = cfg["direction"]
        px, py, pz = (cfg["x_s"] + x * d[0], cfg["y_s"] + x * d[1], cfg["z_s"] + x * d[2])
        return (f"TR 0 1 {name} {px:.4f} {py:.4f} {pz:.4f} {th:.8f} {ph:.8f} "
                f"0 {energy:.6f} {x / C_VAC:.4f}\n")

    def double_tr(cfg):
        i, energy = cfg["config_idx"], cfg["E_dep"]
        ev = DC.draw(energy, np.random.default_rng([ours.shower_seed, i, 1]), xs, ours.gamma)
        recs, subs = [], []
        for k, (E_k, pdg, x0) in enumerate([(ev["E1"], PDG_HADRON, 0.0),
                                            (ev["E2"], ev["pdg2"], ev["d_m"])]):
            a, s, e_em, model_k = draw_sub_shower(E_k, pdg, ours.shower_seed, i, (2 + k,))
            x = x0 + pieces(a, s, e_em, ours.n_pieces)
            recs += [record(cfg, "e", xk, e_em / ours.n_pieces) for xk in x]
            subs.append({"E": E_k, "pdg": pdg, "a": a, "scale_m": s, "E_em": e_em, "model": model_k,
                         "pieces_mean_m": float(x.mean()), "pieces_var_m2": float(x.var())})
        showers[i] = {"E": energy, "double": True, **{k: ev[k] for k in
                      ("channel", "y", "z_vis", "E_nu", "E_tau", "d_m")}, "sub": subs}
        return "".join(recs).encode()

    def overlay_tr(cfg):
        i, energy = cfg["config_idx"], cfg["E_dep"]
        d = float(SEP.draw(ours.overlay, 1, np.random.default_rng([ours.shower_seed, i, 1]))[0])
        recs, subs = [], []
        for k, x0 in enumerate([0.0, d]):
            a, s, e_em = draw_shower("fluka", energy / 2, ours.shower_seed, i, PDG_HADRON, (2 + k,))
            x = x0 + pieces(a, s, e_em, ours.n_pieces)
            recs += [record(cfg, "e", xk, e_em / ours.n_pieces) for xk in x]
            subs.append({"E": energy / 2, "pdg": PDG_HADRON, "a": a, "scale_m": s, "E_em": e_em, "model": "fluka",
                         "pieces_mean_m": float(x.mean()), "pieces_var_m2": float(x.var())})
        showers[i] = {"E": energy, "double": True, "d_m": d, "sub": subs}
        return "".join(recs).encode()

    def hadronic_tr(cfg):
        i, energy = cfg["config_idx"], cfg["E_dep"]
        if ours.double:
            return double_tr(cfg)
        if ours.overlay:
            return overlay_tr(cfg)
        if ours.shape in ("hadr", "point"):
            showers[i] = {"E": energy}
            return record(cfg, "hadr" if ours.shape == "hadr" else "e", 0.0, energy).encode()
        a, s, e_em = draw_shower(ours.shape, energy, ours.shower_seed, i)
        x = pieces(a, s, e_em, ours.n_pieces)
        e_piece = e_em / ours.n_pieces
        showers[i] = {"E": energy, "a": a, "scale_m": s, "E_em": e_em,
                      "pieces_mean_m": float(x.mean()), "pieces_var_m2": float(x.var()),
                      "e_piece": e_piece}
        return "".join(record(cfg, "e", xk, e_piece) for xk in x).encode()

    gt.format_cascade_tr = hadronic_tr
    sys.argv = [sys.argv[0]] + rest
    gt.main()

    out = Path(rest[rest.index("--output") + 1])
    (out / "showers.json").write_text(json.dumps({
        "shape": ours.shape, "n_pieces": ours.n_pieces, "shower_seed": ours.shower_seed,
        "double": ours.double, "overlay": ours.overlay, "gamma": ours.gamma if ours.double else None,
        "pdg": PDG_HADRON, "medium": "acem.media.IC3",
        "showers": [showers[i] for i in sorted(showers)]}, indent=1))


if __name__ == "__main__":
    main()
