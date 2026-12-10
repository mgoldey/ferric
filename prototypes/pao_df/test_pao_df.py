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
    """The numpy DF-RHF is ferric's RI-J/RI-K SCF with the same fitting basis."""
    sys, _, ref = water
    e = ferric.run_rhf(
        sys.mol,
        sys.basis,
        df_j_aux=JK,
        df_k_aux=JK,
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
        mol, bs, df_j_aux=JK, df_k_aux=JK, energy_conv=1e-11, density_conv=1e-9
    )
    ints = ferric.AoIntegrals(mol, bs)
    e = att_mp2_correlation(
        ints, ri, rhf.mo_coefficients(), rhf.orbital_energies(), ints.nelec // 2, 0.42
    )
    assert abs(e - res.mp2_corr) < 1e-8
    assert ANGSTROM_TO_BOHR > 1.0


def test_pao_gradient_matches_central_differences(water):
    """dE/dA = 2 (F A P' - S A W') at a converged PAO-space SCF."""
    from pao_opt import PaoEnergy, normalize_blocks

    sys, b_ao, _ = water
    counts = sys.counts(0)
    fun = PaoEnergy(sys, b_ao, counts)
    x = fun.pack(normalize_blocks(sys, sys.paos("projected"), counts))
    _, g = fun(x)
    d = np.random.default_rng(0).standard_normal(x.size)
    d /= np.linalg.norm(d)
    h = 1e-4
    fd = (fun(x + h * d)[0] - fun(x - h * d)[0]) / (2 * h)
    assert abs(fd - g @ d) < 1e-8


def test_optimized_paos_beat_frozen_and_stay_above_the_reference(water):
    """Optimizing from the projected PAOs lowers the PAO-SCF energy by over
    0.1 Eh for water and stays variational."""
    from pao_opt import optimize_paos

    sys, b_ao, ref = water
    counts = sys.counts(0)
    opt = optimize_paos(sys, b_ao, sys.paos("projected"), counts)
    assert opt.converged
    assert opt.e_start - opt.energy > 0.1
    assert ref.e_tot < opt.energy < ref.e_tot + 0.02


def test_lmp2_without_truncation_is_canonical_att_mp2():
    """Pair-screened attenuated LMP2 on Pipek-Mezey orbitals, with every pair
    kept and none weak, equals canonical attenuated RI-MP2; a distance cut
    only ever drops pairs."""
    from pao_lmp2 import centroids, lmp2
    from pao_local import pipek_mezey

    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    basis = ferric.BasisSet.bundled("cc-pvdz")
    ri = ferric.BasisSet.bundled("cc-pvdz-rifit")
    sys = System(mol, basis, ferric.BasisSet.bundled(JK))
    ref = ferric.run_rhf(mol, basis, df_j_aux=JK, df_k_aux=JK, energy_conv=1e-11)
    c, e = np.asarray(ref.mo_coefficients()), np.asarray(ref.orbital_energies())
    nocc = sys.nocc
    e_canon = att_mp2_correlation(sys.ints, ri, c, e, nocc)
    c_loc = pipek_mezey(c[:, :nocc], sys.s, sys.blocks)
    u = c[:, :nocc].T @ sys.s @ c_loc
    b = sys.ints.df_mo(ri, c_loc, c[:, nocc:], operator="erfc", omega=0.42 * 0.529177210903)
    cen = centroids(c_loc, sys)
    full = lmp2(b, u.T @ np.diag(e[:nocc]) @ u, e[nocc:], cen, 1e9, 0.0, conv=1e-12, max_iter=500)
    assert full.dropped == 0 and full.weak == 0
    assert full.energy == pytest.approx(e_canon, abs=1e-8)
    cut = lmp2(b, u.T @ np.diag(e[:nocc]) @ u, e[nocc:], cen, 0.5, 0.0)
    assert cut.dropped > 0
