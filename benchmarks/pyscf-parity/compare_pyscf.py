"""ferric vs PySCF: energy parity (micro-Hartree) and wall time, like for like.

Three molecules (H2O, (H2O)2, benzene) x three methods (RHF, PBE0, RI-MP2),
def2-SVP. Every setting that moves an energy is pinned to the same value in
both codes, so |dE| measures the implementations, not their defaults:

* RHF: exact four-centre J and K in both (ferric's ``run_rhf`` default;
  ``df_guess=False`` so ferric starts from its plain guess, as PySCF does).
* PBE0 (libxc HYB_GGA_XC_PBEH in both): exact four-centre J and K
  (``df_j_aux=""``, ``df_k_aux=""``; PySCF RKS without ``density_fit``), and
  one shared XC grid: flat (unpruned) 75 radial x 302 Lebedev on every atom,
  Treutler-Ahlrichs radii with Becke-1988 atomic-size adjustment
  (``mf.grids.radii_adjust = becke_atomic_radii_adjust``), the recipe of
  scripts/gen_pyscf_hybrid_mgga_refs.py.
* RI-MP2: a four-centre RHF reference in both (ferric's ``run_rimp2``
  default; PySCF plain ``scf.RHF``, not ``density_fit()``), the def2-SVP RI
  auxiliary basis (``def2-svp-rifit`` in ferric, ``def2-svp-ri`` in PySCF,
  the same Weigend set) and every electron correlated (no frozen core).

SCF convergence: 1e-10 Ha energy in both; ferric density_conv 1e-8, PySCF
conv_tol_grad 1e-6 (the orbital gradient). Spherical d functions in both.

A second table (``--defaults``) times each code as it ships for the same
PBE0 job: ferric's default density-fitted J and K (def2-universal-jkfit) on
its default 75x110 pruned grid, against PySCF's default RKS (exact J/K, grid
level 3). Its |dE| is informational only: the two runs differ in fitting and
grid by design.

Timing. Each code runs in its own child process with its own threading
(ferric: rayon over ``--threads`` cores, OpenBLAS pinned to 1 by ferric;
PySCF: OMP and OpenBLAS each over ``--threads`` cores). Each job runs
``--repeat`` times after one untimed warm-up job; the median wall time is
reported. Wall time includes integral setup, SCF and (for MP2) the
correlation step, and excludes Python import and molecule/basis construction.

    python benchmarks/pyscf-parity/compare_pyscf.py               # matched table
    python benchmarks/pyscf-parity/compare_pyscf.py --defaults    # + defaults table
    python benchmarks/pyscf-parity/compare_pyscf.py --check       # exit 1 over threshold
    python benchmarks/pyscf-parity/compare_pyscf.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

BASIS = "def2-svp"
FERRIC_RI_AUX = "def2-svp-rifit"
PYSCF_RI_AUX = "def2-svp-ri"
GRID = (75, 302)
HARTREE_TO_UHA = 1e6

# Parity thresholds (micro-Hartree) asserted by --check. The measured
# numbers (README, benchmarks/pyscf-parity/README.md) sit well below them.
THRESHOLDS_UHA = {"RHF": 1.0, "PBE0": 15.0, "RI-MP2": 5.0}

SYSTEMS: dict[str, tuple[list[str], list[tuple[float, float, float]]]] = {
    "H2O": (
        ["O", "H", "H"],
        [(0.0, 0.0, 0.117790), (0.0, 0.755453, -0.471161), (0.0, -0.755453, -0.471161)],
    ),
    "(H2O)2": (
        ["O", "H", "H", "O", "H", "H"],
        [
            (-1.551007, -0.114520, 0.000000),
            (-1.934259, 0.762503, 0.000000),
            (-0.599677, 0.040712, 0.000000),
            (1.350625, 0.111469, 0.000000),
            (1.680398, -0.373741, -0.758561),
            (1.680398, -0.373741, 0.758561),
        ],
    ),
    "Benzene": (
        ["C"] * 6 + ["H"] * 6,
        [
            (0.000000, 1.396792, 0.0),
            (1.209657, 0.698396, 0.0),
            (1.209657, -0.698396, 0.0),
            (0.000000, -1.396792, 0.0),
            (-1.209657, -0.698396, 0.0),
            (-1.209657, 0.698396, 0.0),
            (0.000000, 2.484212, 0.0),
            (2.151390, 1.242106, 0.0),
            (2.151390, -1.242106, 0.0),
            (0.000000, -2.484212, 0.0),
            (-2.151390, -1.242106, 0.0),
            (-2.151390, 1.242106, 0.0),
        ],
    ),
}
METHODS = ("RHF", "PBE0", "RI-MP2")


# ── workers (each runs in a child process) ──


def _ferric_job(system: str, method: str, mode: str):
    import ferric

    symbols, coords = SYSTEMS[system]
    mol = ferric.Molecule.from_arrays(symbols, coords)
    bs = ferric.BasisSet.bundled(BASIS)
    conv = {"energy_conv": 1e-10, "density_conv": 1e-8}
    if method == "RHF":
        return lambda: ferric.run_rhf(mol, bs, df_guess=False, **conv).energy
    if method == "PBE0" and mode == "matched":
        return lambda: (
            ferric.run_dft(
                mol,
                bs,
                "pbe0",
                df_j_aux="",
                df_k_aux="",
                grid_radial=GRID[0],
                grid_angular=GRID[1],
                grid_prune="none",
                **conv,
            ).energy
        )
    if method == "PBE0":  # each code's defaults
        return lambda: ferric.run_dft(mol, bs, "pbe0", **conv).energy
    if method == "RI-MP2":
        aux = ferric.BasisSet.bundled(FERRIC_RI_AUX)
        return lambda: (
            ferric.run_rimp2(
                mol, bs, aux, scf_energy_conv=1e-10, scf_density_conv=1e-8
            ).total_energy
        )
    raise ValueError(method)


def _pyscf_job(system: str, method: str, mode: str):
    from pyscf import dft, gto, scf
    from pyscf.mp.dfmp2 import DFMP2

    symbols, coords = SYSTEMS[system]
    mol = gto.M(
        atom=[(s, c) for s, c in zip(symbols, coords)],
        basis=BASIS,
        unit="Angstrom",
        verbose=0,
    )

    def tight(mf):
        mf.conv_tol = 1e-10
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        return mf

    if method == "RHF":
        return lambda: tight(scf.RHF(mol)).kernel()
    if method == "PBE0" and mode == "matched":

        def pbe0():
            mf = tight(dft.RKS(mol, xc="pbe0"))
            mf.grids.atom_grid = GRID
            mf.grids.prune = None
            mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
            return mf.kernel()

        return pbe0
    if method == "PBE0":  # each code's defaults

        def pbe0_default():
            mf = dft.RKS(mol, xc="pbe0")
            mf.conv_tol = 1e-10
            return mf.kernel()

        return pbe0_default
    if method == "RI-MP2":

        def rimp2():
            mf = tight(scf.RHF(mol))
            mf.kernel()
            pt = DFMP2(mf)
            pt.with_df.auxbasis = PYSCF_RI_AUX
            pt.kernel()
            return mf.e_tot + pt.e_corr

        return rimp2
    raise ValueError(method)


def worker(engine: str, jobs: list[tuple[str, str, str]], repeat: int) -> list[dict]:
    make = _ferric_job if engine == "ferric" else _pyscf_job
    make("H2O", "RHF", "matched")()  # warm-up: library load, thread pools, caches
    out = []
    for system, method, mode in jobs:
        fn = make(system, method, mode)
        times, energy = [], None
        for _ in range(repeat):
            t0 = time.perf_counter()
            energy = float(fn())
            times.append(time.perf_counter() - t0)
        out.append(
            {
                "system": system,
                "method": method,
                "mode": mode,
                "energy": energy,
                "seconds": statistics.median(times),
                "all_seconds": times,
            }
        )
    return out


# ── driver ──


def _engine_env(engine: str, threads: int) -> dict[str, str]:
    env = dict(os.environ)
    if engine == "ferric":
        env["RAYON_NUM_THREADS"] = str(threads)
        # ferric pins OpenBLAS to one thread inside its rayon regions when
        # the variable is unset; leave that policy to it.
        env.pop("OPENBLAS_NUM_THREADS", None)
    else:
        env["OMP_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
    return env


def run_engine(engine: str, jobs, threads: int, repeat: int) -> list[dict]:
    payload = json.dumps({"engine": engine, "jobs": jobs, "repeat": repeat})
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--worker", payload],
        env=_engine_env(engine, threads),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"{engine} worker failed (exit {proc.returncode})")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def machine_info(threads: int) -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "threads": threads,
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import ferric

        b = ferric.build_info()
        info["ferric"] = (
            f"{b.get('version')} @ {str(b.get('commit'))[:7]} ({b.get('profile')}, libint {b.get('libint_version')})"
        )
    except Exception as exc:  # noqa: BLE001
        info["ferric"] = f"unavailable: {exc}"
    try:
        import numpy
        import pyscf

        info["pyscf"] = pyscf.__version__
        info["numpy"] = numpy.__version__
        cfg = numpy.show_config(mode="dicts") or {}
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        info["pyscf_blas"] = (
            f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
        )
    except Exception as exc:  # noqa: BLE001
        info["pyscf"] = f"unavailable: {exc}"
    return info


def table(rows: list[dict], title: str, thresholds: bool) -> str:
    lines = [
        f"### {title}",
        "",
        "| System | Method | ferric (Ha) | PySCF (Ha) | abs dE (uHa) | ferric (s) | PySCF (s) |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        flag = ""
        if thresholds and r["diff_uha"] > THRESHOLDS_UHA[r["method"]]:
            flag = " (over)"
        lines.append(
            f"| {r['system']} | {r['method']} | {r['e_ferric']:.8f} | {r['e_pyscf']:.8f} | "
            f"{r['diff_uha']:.4f}{flag} | {r['s_ferric']:.2f} | {r['s_pyscf']:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument(
        "--defaults", action="store_true", help="also time each code's defaults (PBE0)"
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if a matched |dE| is over threshold",
    )
    ap.add_argument("--json", help="write raw results to this path")
    ap.add_argument(
        "--systems", default=",".join(SYSTEMS), help="comma-separated subset"
    )
    args = ap.parse_args()

    if args.worker:
        spec = json.loads(args.worker)
        print(json.dumps(worker(spec["engine"], spec["jobs"], spec["repeat"])))
        return 0

    systems = [s for s in args.systems.split(",") if s]
    jobs = [(s, m, "matched") for s in systems for m in METHODS]
    if args.defaults:
        jobs += [(s, "PBE0", "defaults") for s in systems]

    fe = run_engine("ferric", jobs, args.threads, args.repeat)
    py = run_engine("pyscf", jobs, args.threads, args.repeat)
    rows = []
    for a, b in zip(fe, py):
        assert (a["system"], a["method"], a["mode"]) == (
            b["system"],
            b["method"],
            b["mode"],
        )
        rows.append(
            {
                "system": a["system"],
                "method": a["method"],
                "mode": a["mode"],
                "e_ferric": a["energy"],
                "e_pyscf": b["energy"],
                "diff_uha": abs(a["energy"] - b["energy"]) * HARTREE_TO_UHA,
                "s_ferric": a["seconds"],
                "s_pyscf": b["seconds"],
                "all_s_ferric": a["all_seconds"],
                "all_s_pyscf": b["all_seconds"],
            }
        )

    info = machine_info(args.threads)
    print(
        f"Machine: {info.get('cpu')}, {info.get('logical_cpus')} logical CPUs; {args.threads} threads per code"
    )
    print(
        f"ferric: {info.get('ferric')}; PySCF {info.get('pyscf')} (numpy BLAS: {info.get('pyscf_blas', '?')})"
    )
    print(f"def2-SVP; median of {args.repeat} runs after a warm-up.\n")
    matched = [r for r in rows if r["mode"] == "matched"]
    print(table(matched, "Matched settings", thresholds=True))
    if args.defaults:
        print()
        print(
            table(
                [r for r in rows if r["mode"] == "defaults"],
                "Each code's defaults (PBE0)",
                False,
            )
        )

    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {"machine": info, "repeat": args.repeat, "rows": rows}, f, indent=2
            )

    over = [r for r in matched if r["diff_uha"] > THRESHOLDS_UHA[r["method"]]]
    for r in over:
        print(
            f"PARITY: {r['system']} {r['method']} abs dE = {r['diff_uha']:.3f} uHa "
            f"> {THRESHOLDS_UHA[r['method']]} uHa",
            file=sys.stderr,
        )
    return 1 if (args.check and over) else 0


if __name__ == "__main__":
    raise SystemExit(main())
