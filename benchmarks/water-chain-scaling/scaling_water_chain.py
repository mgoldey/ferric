"""Wall time vs system size for ferric's exchange builders on (H2O)_n chains.

PBE0/def2-SVP on a linear hydrogen-bonded water chain (O...O 2.85 A along x).
One run per exchange route; J and K settings are named in each label:

* ``RI-J + RI-K``   ferric's PBE0 default: J and K density-fitted with
                    def2-universal-jkfit.
* ``RI-J + COSX``   ``k_builder="cosx"``: RI-J, seminumerical exchange on the
                    default COSX grids (sgx (35,194) SCF grid + one (50,302)
                    final pass).
* ``LinK``          ``df_j_aux="", df_k_aux="", k_builder="link"``: exact
                    four-centre J and K in one LinK-screened pass.
* ``direct``        ``df_j_aux="", df_k_aux="", k_builder="direct"``: exact
                    four-centre J and K, Schwarz screening only.

The three non-default routes pass ``df_guess=False``. By default they first
converge a density-fitted (RI-J + RI-K) SCF and start from its density
(Psi4's DF_SCF_GUESS); at these sizes that pre-stage costs more than the
exact-exchange SCF it seeds (57 of 79 s for ``direct`` at n = 32), so with
it on every route would time RI-K. Off, each column times its own builder
from the same MINAO guess.

Columns: wall time (median of ``--repeat`` runs after one warm-up), time per
water, and the energy of each route minus the exact four-centre ``direct``
energy in micro-Hartree (what fitting or COSX costs in accuracy). The local
scaling exponent is the log-log slope between consecutive chain lengths.

    python benchmarks/water-chain-scaling/scaling_water_chain.py
    python benchmarks/water-chain-scaling/scaling_water_chain.py --sizes 1,2,4,8,12,16 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time

import numpy as np

import ferric

ROUTES: dict[str, dict] = {
    "RI-J + RI-K": {},
    "RI-J + COSX": {"k_builder": "cosx", "df_guess": False},
    "LinK": {"df_j_aux": "", "df_k_aux": "", "k_builder": "link", "df_guess": False},
    "direct": {
        "df_j_aux": "",
        "df_k_aux": "",
        "k_builder": "direct",
        "df_guess": False,
    },
}
CONV = {"energy_conv": 1e-8, "density_conv": 1e-6}

# One water: O at the origin, one O-H along +x (the H-bond donor to the next
# water), 104.5 degrees HOH.
_WATER = np.array(
    [
        [0.000000, 0.000000, 0.000000],
        [0.957200, 0.000000, 0.000000],
        [-0.239987, 0.926627, 0.000000],
    ]
)


def water_chain(n: int, spacing: float = 2.85) -> "ferric.Molecule":
    symbols = ["O", "H", "H"] * n
    coords = np.vstack([_WATER + np.array([i * spacing, 0.0, 0.0]) for i in range(n)])
    return ferric.Molecule.from_arrays(symbols, coords)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--sizes", default="1,2,4,6,8,10,12")
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    routes = [r for r in args.routes.split(",") if r]

    bs = ferric.BasisSet.bundled("def2-svp")
    ferric.run_dft(water_chain(1), bs, "pbe0", **CONV)  # warm-up

    results: dict[str, list[dict]] = {r: [] for r in routes}
    for n in sizes:
        mol = water_chain(n)
        nbf = bs.n_functions(mol) if hasattr(bs, "n_functions") else None
        for route in routes:
            times, energy = [], None
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                res = ferric.run_dft(mol, bs, "pbe0", **CONV, **ROUTES[route])
                times.append(time.perf_counter() - t0)
                assert res.converged, f"SCF did not converge: (H2O)_{n} {route}"
                energy = float(res.energy)
            results[route].append(
                {
                    "n": n,
                    "nbf": nbf,
                    "energy": energy,
                    "seconds": statistics.median(times),
                    "all_seconds": times,
                }
            )
            print(
                f"  (H2O)_{n:<3} {route:<12} {statistics.median(times):8.2f} s",
                flush=True,
            )

    ref = {row["n"]: row["energy"] for row in results.get("direct", [])}
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(
                line.split(":", 1)[1].strip()
                for line in f
                if line.startswith("model name")
            )
    except (OSError, StopIteration):
        pass
    print()
    print(
        f"PBE0/def2-SVP, {cpu}, {os.cpu_count()} logical CPUs, "
        f"RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', 'unset (all cores)')}, "
        f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset (ferric pins 1 in rayon regions)')}; "
        f"median of {args.repeat}."
    )
    print()
    header = "| n | atoms | nbf | " + " | ".join(f"{r} (s)" for r in routes) + " |"
    print(header)
    print("|" + "---:|" * (3 + len(routes)))
    for i, n in enumerate(sizes):
        cells = [f"{results[r][i]['seconds']:.2f}" for r in routes]
        nbf = results[routes[0]][i]["nbf"]
        print(
            f"| {n} | {3 * n} | {nbf if nbf is not None else '-'} | "
            + " | ".join(cells)
            + " |"
        )
    print()
    print("Local scaling exponent d ln(t) / d ln(n):")
    print("| n | " + " | ".join(routes) + " |")
    print("|" + "---:|" * (1 + len(routes)))
    for i in range(1, len(sizes)):
        n0, n1 = sizes[i - 1], sizes[i]
        cells = []
        for r in routes:
            t0, t1 = results[r][i - 1]["seconds"], results[r][i]["seconds"]
            cells.append(f"{math.log(t1 / t0) / math.log(n1 / n0):.2f}")
        print(f"| {n0}->{n1} | " + " | ".join(cells) + " |")
    if ref:
        print()
        print("Energy minus exact four-centre (direct), uHa:")
        others = [r for r in routes if r != "direct"]
        print("| n | " + " | ".join(others) + " |")
        print("|" + "---:|" * (1 + len(others)))
        for i, n in enumerate(sizes):
            cells = [f"{(results[r][i]['energy'] - ref[n]) * 1e6:+.1f}" for r in others]
            print(f"| {n} | " + " | ".join(cells) + " |")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"cpu": cpu, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
