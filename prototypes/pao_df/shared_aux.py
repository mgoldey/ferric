"""Brainstorm item 3: one erfc 3-index tensor for both K_sr and attenuated MP2.

Sharing needs ONE auxiliary basis that fits both: the SR exchange (normally a
JK fit) and the attenuated MP2 pair densities (normally an RI fit). Measures,
at the converged HF orbitals: att-MP2 correlation with each aux, and the SR-HF
energy E_sr[P_HF] with each aux, against the matching reference fit. Also the
timing of one erfc half-transform B^P_{mu i} (what both consumers start from).
"""

from __future__ import annotations

import argparse
import time

import ferric
import numpy as np

from dual_operator import Ham
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System, att_mp2_correlation, split_dimer

MH = 627.509474


def measure(mol, basis, auxes, omega):
    bs = ferric.BasisSet.bundled(basis)
    out = {}
    jk0 = ferric.BasisSet.bundled(auxes[0])
    sys = System(mol, bs, jk0)
    ham = Ham(sys, jk0, None)
    c, _ = ham.scf(ham.aufbau(sys.h), short=False, builds=80)
    f, e_hf = ham.fock(c, short=False)
    eps, cmo = np.linalg.eigh(ham.x.T @ f @ ham.x)
    cmo = ham.x @ cmo
    p = 2.0 * c @ c.T
    for name in auxes:
        aux = ferric.BasisSet.bundled(name)
        sr = sys.ints.df_jk(aux, operator="erfc", omega=omega / ANGSTROM_TO_BOHR)
        k_sr = sr.k_occ(np.sqrt(2.0) * c)
        e_ksr = -0.25 * float(np.sum(p * k_sr))
        t0 = time.perf_counter()
        sys.ints.df_mo(aux, cmo, cmo[:, : sys.nocc], operator="erfc",
                       omega=omega / ANGSTROM_TO_BOHR)
        t_half = time.perf_counter() - t0
        e_c = att_mp2_correlation(sys.ints, aux, cmo, eps, sys.nocc, omega)
        out[name] = (e_ksr, e_c, t_half, sys.ints.n_aux(aux))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--omega", type=float, default=0.42)
    args = ap.parse_args()
    cases = [
        ("cc-pvdz", ["def2-universal-jkfit", "cc-pvdz-rifit"]),
        ("aug-cc-pvdz", ["def2-universal-jkfit", "aug-cc-pvdz-rifit"]),
    ]
    for basis, auxes in cases:
        print(f"\n{basis}: SR exchange energy and att-MP2 correlation per aux (mEh); "
              "'d' = difference from the conventional fit for that quantity")
        for label, mol_n in (("C8", "alkane_8.xyz"),):
            mol = ferric.Molecule.from_xyz(str(MOLECULES / mol_n))
            r = measure(mol, basis, auxes, args.omega)
            jk, ri = auxes
            print(f"  {label}: naux {r[jk][3]} / {r[ri][3]}")
            print(f"    E_Ksr  {jk}: {r[jk][0]*1e3:.4f}   {ri}: {r[ri][0]*1e3:.4f}   d(RI) {(r[ri][0]-r[jk][0])*1e3:+.4f}")
            print(f"    E_att  {ri}: {r[ri][1]*1e3:.4f}   {jk}: {r[jk][1]*1e3:.4f}   d(JK) {(r[jk][1]-r[ri][1])*1e3:+.4f}")
            print(f"    half-transform s  {jk}: {r[jk][2]:.2f}   {ri}: {r[ri][2]:.2f}")
        dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / "water_dimer.xyz"))
        rs = [measure(m, basis, auxes, args.omega) for m in (dimer, *split_dimer(dimer, 3))]
        for name in auxes:
            e_int = (rs[0][name][1] - rs[1][name][1] - rs[2][name][1]) * MH
            print(f"  water dimer att-MP2 corr E_int with {name}: {e_int:.4f} kcal/mol")


if __name__ == "__main__":
    main()
