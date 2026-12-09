"""Checks that the frozen-PAO prototype computes what README.md says it does.

Run from this directory: OPENBLAS_NUM_THREADS=1 python -m pytest -q test_pao_df.py
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric
from pao_df import (
    ANGSTROM_TO_BOHR,
    MOLECULES,
    System,
    att_mp2_correlation,
    df_rhf,
    dual_basis_correction,
    paos_from_atom_matrices,
)

BASIS, JK, RI = "aug-cc-pvdz", "def2-universal-jkfit", "aug-cc-pvdz-rifit"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    sys = System(mol, ferric.BasisSet.bundled(BASIS), ferric.BasisSet.bundled(JK))
    n = sys.s.shape[0]
    b_ao = sys.ints.df_mo(sys.jk_aux, np.eye(n), np.eye(n))
    ref = df_rhf(b_ao, sys.s, sys.h, sys.nocc, sys.ints.nuclear_repulsion())
    return sys, b_ao, ref


def _pao_scf(sys, b_ao, a):
    b = sys.ints.df_mo(sys.jk_aux, a, a)
    e_nuc = sys.ints.nuclear_repulsion()
    pao = df_rhf(b, a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, e_nuc)
    return pao, dual_basis_correction(sys, b_ao, a @ pao.mo_coeff[:, : sys.nocc])


def test_reference_matches_run_rhf_rijk(water):
    """The numpy DF-RHF is ferric's RI-JK SCF with the same fitting basis."""
    sys, _, ref = water
    e = ferric.run_rhf(
        sys.mol,
        sys.basis,
        scf_jk="rijk",
        jk_auxbasis=JK,
        energy_conv=1e-11,
        density_conv=1e-9,
    ).energy
    assert abs(ref.e_tot - e) < 1e-8


def test_paos_spanning_every_ao_reproduce_the_reference(water):
    """With every AO of every atom kept, the PAO space is the full space."""
    sys, b_ao, ref = water
    ms = [sys.s[idx] @ ref.dm @ sys.s[:, idx] for idx in sys.blocks]
    a = paos_from_atom_matrices(sys.s, sys.blocks, ms, [len(i) for i in sys.blocks])
    pao, corr = _pao_scf(sys, b_ao, a)
    assert abs(pao.e_tot - ref.e_tot) < 1e-8
    assert abs(corr.e_db - ref.e_tot) < 1e-8


@pytest.mark.parametrize("source", ["projected", "minimal", "oracle"])
def test_correction_bookkeeping(water, source):
    """E[P0] in the full basis is the PAO-SCF energy (the fit is linear in the
    pair, so the PAO factor is the AO factor transformed); E[P1] is
    variational; the dual-basis estimate lowers the energy."""
    sys, b_ao, ref = water
    a = sys.paos(source, p_ref=ref.dm)
    assert a.shape[1] == 7  # O: 5, H: 1 + 1
    pao, corr = _pao_scf(sys, b_ao, a)
    assert abs(corr.e0 - pao.e_tot) < 1e-9
    assert pao.e_tot > ref.e_tot
    assert corr.e_p1 >= ref.e_tot - 1e-9
    assert corr.e_db < corr.e0


def test_att_mp2_matches_run_attenuated_rimp2():
    """att_mp2_correlation on canonical RI-JK orbitals is ferric's
    attenuated RI-MP2 (erfc, omega 0.42 / Angstrom) on the same SCF."""
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    bs, ri = ferric.BasisSet.bundled(BASIS), ferric.BasisSet.bundled(RI)
    res = ferric.run_attenuated_rimp2(
        mol,
        bs,
        ri,
        omega=0.42,
        scf_jk="rijk",
        jk_auxbasis=JK,
        scf_energy_conv=1e-11,
        scf_density_conv=1e-9,
    )
    rhf = ferric.run_rhf(
        mol, bs, scf_jk="rijk", jk_auxbasis=JK, energy_conv=1e-11, density_conv=1e-9
    )
    ints = ferric.AoIntegrals(mol, bs)
    e = att_mp2_correlation(
        ints, ri, rhf.mo_coefficients(), np.asarray(rhf.mo_energies), ints.nelec // 2, 0.42
    )
    assert abs(e - res.correlation_energy) < 1e-8
    assert ANGSTROM_TO_BOHR > 1.0
