"""Configuration list for the fixed-source PPC reference populations.

  python ref_configs.py OUT N_PER_ENERGY E1 [E2 ...] [--z Z]

All sources sit at one point, f2k (0, 0, Z), with a horizontal axis along +x. The default
Z = -300 is about 2250 m deep, in clean ice. There are N_PER_ENERGY sources at each energy, in energy order.
Run through hadronic_tables.py --configs_from with --shape fluka (a different FLUKA shower per
source) and --shape mean (the same mean shower every time), the two caches give the real
shower-to-shower spread of the light and the spread from photon noise alone.
"""
import argparse, json

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("n", type=int); p.add_argument("energies", type=float, nargs="+")
p.add_argument("--z", type=float, default=-300.0)
a = p.parse_args()
out, n, energies = a.out, a.n, a.energies
N = n * len(energies)
json.dump({
    "n_configs": N, "val_config_ids": list(range(round(N / 16))),
    "config_x_s": [0.0] * N, "config_y_s": [0.0] * N, "config_z_s": [a.z] * N,
    "config_cos_theta_s": [0.0] * N, "config_phi_s": [0.0] * N,
    "config_direction": [[1.0, 0.0, 0.0]] * N, "config_E_dep": [e for e in energies for _ in range(n)],
}, open(out, "w"))
print(f"{N} configurations at z = {a.z:g} m: {n} each at {energies} GeV -> {out}")
