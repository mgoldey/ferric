"""Default-XC-grid ladder: PBE0/def2-SVP energy error against a fine flat grid, and wall time.

Six systems (H2O, (H2O)2 and benzene from benchmarks/crosscode's parity set, a chain of
eight waters 2.85 A apart, caffeine and aspirin from RDKit ETKDG + MMFF, seed
7) x a set of main XC grids. Each grid's energy is compared with the same molecule on a flat,
uncut 150 x 974 grid; J/K and every other setting are ferric's defaults, so the
difference is the XC grid alone. Wall time is ferric.run_dft, median of
--repeat runs after one warm-up run of the molecule (the reference runs once).

    python benchmarks/xc-grid/grid_ladder.py                     # every system, every grid
    python benchmarks/xc-grid/grid_ladder.py --systems H2O,Benzene --grids default,v0
    python benchmarks/xc-grid/grid_ladder.py --json out.json

Run with RAYON_NUM_THREADS set to the cores you want; ferric pins OpenBLAS to one
thread. Results and the machine they came from: README.md here.
"""

# SPDX-License-Identifier: MIT OR Apache-2.0

from __future__ import annotations

import argparse
import json
import statistics
import time

import ferric

HARTREE_TO_UHA = 1e6
CHAIN_SPACING = 2.85  # Angstrom between successive waters

WATER = [("O", 0.0, 0.0, 0.0), ("H", 0.9572, 0.0, 0.0), ("H", -0.239987, 0.926627, 0.0)]
SYSTEMS: dict[str, list[tuple[str, float, float, float]]] = {
    "H2O": [
        ("O", 0.0, 0.0, 0.117790),
        ("H", 0.0, 0.755453, -0.471161),
        ("H", 0.0, -0.755453, -0.471161),
    ],
    "(H2O)2": [
        ("O", -1.551007, -0.114520, 0.0),
        ("H", -1.934259, 0.762503, 0.0),
        ("H", -0.599677, 0.040712, 0.0),
        ("O", 1.350625, 0.111469, 0.0),
        ("H", 1.680398, -0.373741, -0.758561),
        ("H", 1.680398, -0.373741, 0.758561),
    ],
    "Benzene": [
        ("C", 0.000000, 1.396792, 0.0),
        ("C", 1.209657, 0.698396, 0.0),
        ("C", 1.209657, -0.698396, 0.0),
        ("C", 0.000000, -1.396792, 0.0),
        ("C", -1.209657, -0.698396, 0.0),
        ("C", -1.209657, 0.698396, 0.0),
        ("H", 0.000000, 2.484212, 0.0),
        ("H", 2.151390, 1.242106, 0.0),
        ("H", 2.151390, -1.242106, 0.0),
        ("H", 0.000000, -2.484212, 0.0),
        ("H", -2.151390, -1.242106, 0.0),
        ("H", -2.151390, 1.242106, 0.0),
    ],
    "(H2O)8": [
        (s, x + i * CHAIN_SPACING, y, z) for i in range(8) for s, x, y, z in WATER
    ],
    "Caffeine": [
        ("C", 3.184772, -0.980966, 0.043604),
        ("N", 2.158586, 0.030271, 0.062595),
        ("C", 2.357687, 1.383837, 0.132567),
        ("N", 1.216370, 2.043818, 0.131607),
        ("C", 0.263616, 1.073025, 0.058472),
        ("C", 0.809439, -0.173825, 0.014669),
        ("C", 0.033207, -1.361633, -0.063777),
        ("O", 0.535218, -2.481005, -0.102697),
        ("N", -1.341455, -1.108796, -0.090772),
        ("C", -2.243105, -2.241306, -0.170178),
        ("C", -1.944524, 0.165946, -0.047201),
        ("O", -3.172919, 0.287579, -0.076174),
        ("N", -1.095577, 1.270582, 0.029369),
        ("C", -1.635930, 2.616811, 0.078099),
        ("H", 3.097815, -1.547743, -0.886697),
        ("H", 3.047032, -1.632999, 0.909704),
        ("H", 4.167186, -0.504436, 0.093994),
        ("H", 3.342211, 1.832113, 0.181759),
        ("H", -2.856370, -2.145102, -1.072200),
        ("H", -1.715639, -3.197818, -0.201041),
        ("H", -2.906155, -2.229765, 0.701160),
        ("H", -1.311730, 3.098626, 1.005978),
        ("H", -2.728604, 2.619197, 0.047257),
        ("H", -1.261131, 3.183590, -0.780098),
    ],
    "Aspirin": [
        ("C", 3.403773, 0.554328, 0.055171),
        ("C", 2.043928, 0.139118, 0.531220),
        ("O", 1.689379, 0.144080, 1.703130),
        ("O", 1.288360, -0.265870, -0.563568),
        ("C", -0.028437, -0.584662, -0.218989),
        ("C", -0.328237, -1.942419, -0.067410),
        ("C", -1.628959, -2.330425, 0.247766),
        ("C", -2.625932, -1.367087, 0.398262),
        ("C", -2.326724, -0.011368, 0.227262),
        ("C", -1.022044, 0.396766, -0.091408),
        ("C", -0.703218, 1.833352, -0.303091),
        ("O", 0.360873, 2.305193, -0.658958),
        ("O", -1.756333, 2.637294, -0.059211),
        ("H", 3.923900, -0.305428, -0.374101),
        ("H", 3.984378, 0.930016, 0.902534),
        ("H", 3.310878, 1.356169, -0.681670),
        ("H", 0.448981, -2.692201, -0.185748),
        ("H", -1.865912, -3.383598, 0.378171),
        ("H", -3.640546, -1.670069, 0.646979),
        ("H", -3.124400, 0.719025, 0.342852),
        ("H", -1.403708, 3.537784, -0.218829),
    ],
}

# Grid kwargs for ferric.run_dft. "default" is whatever the installed ferric
# builds with no grid set; "v0" is the default before Dec 2026 (75 x 110,
# Becke partition); "default-becke" is the default grid on the Becke partition.
GRIDS: dict[str, dict] = {
    "v0": {
        "grid_radial": 75,
        "grid_angular": 110,
        "grid_prune": "nwchem-radial",
        "grid_partition": "becke",
    },
    "default-becke": {"grid_partition": "becke"},
    "default": {},
    "75x194": {"grid_radial": 75, "grid_angular": 194, "grid_prune": "nwchem-radial"},
    "75x302": {"grid_radial": 75, "grid_angular": 302, "grid_prune": "nwchem-radial"},
    "75x434": {"grid_radial": 75, "grid_angular": 434, "grid_prune": "nwchem-radial"},
    "150x434": {"grid_radial": 150, "grid_angular": 434, "grid_prune": "nwchem-radial"},
    "defgrid2": {"grid_prune": "defgrid2"},
    "defgrid3": {"grid_prune": "defgrid3"},
    "flat-75x302": {"grid_radial": 75, "grid_angular": 302, "grid_prune": "none"},
}
REFERENCE = {
    "grid_partition": "becke",
    "grid_radial": 150,
    "grid_angular": 974,
    "grid_prune": "none",
    "grid_weight_cut": 0.0,
}


def molecule(name: str) -> ferric.Molecule:
    atoms = SYSTEMS[name]
    body = "\n".join(f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, x, y, z in atoms)
    return ferric.Molecule.from_xyz_string(f"{len(atoms)}\n{name}\n{body}")


def run(mol: ferric.Molecule, xc: str, grid: dict, repeat: int) -> tuple[float, float]:
    basis = ferric.BasisSet.bundled("def2-svp")
    times, energy = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = ferric.run_dft(
            mol, basis, functional=xc, energy_conv=1e-10, density_conv=1e-8, **grid
        )
        times.append(time.perf_counter() - t0)
        energy = res.energy
    return energy, statistics.median(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--grids", default=",".join(GRIDS))
    ap.add_argument("--functional", default="pbe0")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--reference-radial", type=int, default=REFERENCE["grid_radial"])
    ap.add_argument("--json", help="write the rows here too")
    args = ap.parse_args()
    # A meta-GGA needs more radial shells in the reference than a GGA.
    reference = REFERENCE | {"grid_radial": args.reference_radial}
    rows = []
    for name in args.systems.split(","):
        mol = molecule(name)
        run(mol, args.functional, {}, 1)  # warm-up
        e_ref, t_ref = run(mol, args.functional, reference, 1)
        for g in args.grids.split(","):
            e, t = run(mol, args.functional, GRIDS[g], args.repeat)
            npts = ferric.dft_grid_point_count(
                mol, functional=args.functional, **GRIDS[g]
            )
            row = {
                "system": name,
                "grid": g,
                "energy": e,
                "error_uha": (e - e_ref) * HARTREE_TO_UHA,
                "seconds": t,
                "points": npts,
                "reference_energy": e_ref,
                "reference_seconds": t_ref,
            }
            rows.append(row)
            print(
                f"{name:9s} {g:12s} {row['error_uha']:+9.2f} uHa  {t:7.3f} s  {npts:8d} pts",
                flush=True,
            )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"ferric": ferric.__build__, "rows": rows}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
