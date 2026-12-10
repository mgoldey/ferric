"""Ferric's amplitude-threshold local MP2 (Wang/Shen/Head-Gordon, JCTC 19, 7577
(2023)) on the attenuated operator erfc(0.42/A r)/r: error against the exact
attenuated RI-MP2 and wall time versus eps, along the alkane series.

The reference is ferric's own RI-JK RHF in both calls (reference_file shares it),
so the difference is the local truncation alone.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import ferric

from pao_df import MOLECULES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--ri-aux", default="cc-pvdz-rifit")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--direct", action="store_true", help="integral_direct=True")
    ap.add_argument("--memory-gb", type=float, default=8.0)
    args = ap.parse_args()
    basis = ferric.BasisSet.bundled(args.basis)
    ri = ferric.BasisSet.bundled(args.ri_aux)
    common = dict(scf_jk="rijk", jk_auxbasis=args.jk_aux, memory_budget_gb=args.memory_gb)
    print(
        f"{'n':>3} {'N':>5} {'eps':>7} {'keep':>7} {'pairs':>6} {'E_corr':>14} "
        f"{'err uEh':>9} {'err/C uEh':>9} {'local s':>8} {'exact s':>8} {'spaces':>7} {'assem':>7} {'solve':>7}  (SCF excluded)",
        flush=True,
    )
    tmp = Path(tempfile.mkdtemp())
    for n in args.sizes:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz"))
        ref = str(tmp / f"ref_{args.basis}_{n}.npz")
        # first call solves and saves the SCF, the second reads it: the
        # difference is the SCF, which the local driver always solves itself
        t = time.perf_counter()
        ferric.run_attenuated_rimp2(
            mol, basis, ri, omega=args.omega, reference_file=ref, read_reference_other_build=True, **common
        )
        t_first = time.perf_counter() - t
        t = time.perf_counter()
        exact = ferric.run_attenuated_rimp2(
            mol, basis, ri, omega=args.omega, reference_file=ref, read_reference_other_build=True, **common
        )
        t_exact = time.perf_counter() - t
        t_scf = t_first - t_exact
        nbf = ferric.AoIntegrals(mol, basis).overlap().shape[0]
        for eps in args.eps:
            t = time.perf_counter()
            try:
                loc = ferric.run_rimp2(
                    mol,
                    basis,
                    ri,
                    local="amplitude-threshold",
                    eps=eps,
                    att_operator="erfc",
                    omega=args.omega,
                    integral_direct=args.direct or None,
                    **common,
                )
            except Exception as exc:  # report and carry on with the series
                print(f"{n:>3} {nbf:>5} {eps:>7.0e}  failed: {type(exc).__name__}: {exc}"[:300], flush=True)
                continue
            t_loc = time.perf_counter() - t - t_scf
            d = loc.local
            err = (loc.mp2_corr - exact.mp2_corr) * 1e6
            print(
                f"{n:>3} {nbf:>5} {eps:>7.0e} {d['keep_fraction']:>7.4f} {d['n_pairs_unique']:>6} "
                f"{loc.mp2_corr:>14.8f} {err:>9.2f} {err / n:>9.2f} {t_loc:>8.1f} "
                f"{t_exact:>8.1f} {d['t_spaces_s']:>7.1f} {d['t_assembly_s']:>7.1f} {d['t_solve_s']:>7.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
