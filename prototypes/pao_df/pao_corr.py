"""The whole PAO route: PAO-space SCF -> dual-basis correction -> attenuated
amplitude-threshold local MP2 on the corrected orbitals.

The local MP2 is ferric's Wang/Shen/Head-Gordon amplitude-threshold model,
run through ``run_rimp2(local="amplitude-threshold", orbitals=(C, e),
reference_energy=E_db)``: C, e are the eigenvectors and eigenvalues of the
full-basis Fock matrix of the PAO density, the orbitals dual-basis RI-MP2 uses.

Compared with the full-basis route, RI-JK RHF + exact attenuated RI-MP2,
on all-anti alkanes with the C8-optimized PAOs transferred unchanged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ferric
import numpy as np

from pao_df import df_rhf
from pao_scale import FullBasis, _orthogonalizer, alkane, pao_factor, transfer_paos

CACHE = Path(__file__).with_name(".pao_scale_cache")
MOLECULES = Path(__file__).resolve().parents[2] / "testdata" / "molecules"


def db_orbitals(sys, full: FullBasis, a: np.ndarray):
    """PAO SCF, then F[P0] in the full basis: (E_db, C, e, seconds)."""
    t0 = time.perf_counter()
    b = pao_factor(sys, a)
    pao = df_rhf(b, a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, full.e_nuc)
    c0 = a @ pao.mo_coeff[:, : sys.nocc]
    f0, e0 = full.fock(c0)
    x = _orthogonalizer(sys.s)
    e1, v = np.linalg.eigh(x.T @ f0 @ x)
    c1 = x @ v
    co = c1[:, : sys.nocc]
    e_db = e0 + float(np.sum((2.0 * co @ co.T - 2.0 * c0 @ c0.T) * f0))
    return e_db, c1, e1, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default="cc-pvdz-rifit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--template", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-5, 1e-6])
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--memory-gb", type=float, default=4.0)
    args = ap.parse_args()
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    ri = ferric.BasisSet.bundled(args.ri_aux)
    a_t = np.load(CACHE / f"paos_{args.basis}_{args.jk_aux}_C{args.template}.npy")
    tmpl = alkane(args.template, bs, jk)
    common = dict(memory_budget_gb=args.memory_gb)
    print(
        f"{args.basis}; errors per carbon in uEh vs full-basis RI-JK RHF + exact att-RI-MP2"
    )
    print(
        f"{'n':>3} {'eps':>7} {'HF part':>9} {'corr part':>10} {'total':>9} "
        f"{'PAO+DB s':>9} {'LMP2 s':>8} {'full SCF s':>10} {'exact MP2 s':>11}"
    )
    for n in args.sizes:
        sys = alkane(n, bs, jk)
        mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz"))
        t = time.perf_counter()
        ref = ferric.run_rhf(mol, bs, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux,
                             energy_conv=1e-10, **common)
        t_scf = time.perf_counter() - t
        t = time.perf_counter()
        exact = ferric.run_attenuated_rimp2(
            mol, bs, ri, omega=args.omega, scf_jk="rijk", jk_auxbasis=args.jk_aux,
            scf_energy_conv=1e-10, **common
        )
        t_exact = time.perf_counter() - t - t_scf  # its own SCF is the same one
        full = FullBasis(sys, args.memory_gb)
        a = transfer_paos(tmpl, a_t, sys, sys.counts(0))
        e_db, c1, e1, t_pao = db_orbitals(sys, full, a)
        del full
        for eps in args.eps:
            t = time.perf_counter()
            loc = ferric.run_rimp2(
                mol, bs, ri, local="amplitude-threshold", eps=eps, att_operator="erfc",
                omega=args.omega, orbitals=(c1, e1), reference_energy=e_db, **common
            )
            t_loc = time.perf_counter() - t
            d_hf = (e_db - ref.energy) * 1e6 / n
            d_c = (loc.mp2_corr - exact.mp2_corr) * 1e6 / n
            print(
                f"{n:>3} {eps:>7.0e} {d_hf:>9.1f} {d_c:>10.1f} {d_hf + d_c:>9.1f} "
                f"{t_pao:>9.1f} {t_loc:>8.1f} {t_scf:>10.1f} {t_exact:>11.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
