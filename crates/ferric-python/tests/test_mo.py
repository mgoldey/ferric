"""ferric.mo: the orbital-space objects the method ports share.

Each map is checked against the AO-side quantity it stands for, so a wrong
index order or a transposed coefficient block fails here rather than inside a
method's energy:

* ``Reference`` slices, gaps and denominators against the orbital energies,
  and its occupied count after an ECP (HI, def2-SVP) against the SCF density;
* ``transition_densities`` / ``ov_part`` / ``vo_part`` with ``jk(hermi=0)``
  against (ia|jb), (ib|ja) and (ij|ab) contracted with the same amplitudes,
  from ``ao2mo`` (water 6-31G, round-off: 1e-12);
* ``ThreeIndex.density_fitted`` equal to ``df_mo`` block by block and
  ``ThreeIndex.exact`` reproducing ``ao2mo`` (1e-12);
* ``stream_ov`` equal to ``df_mo``'s ov block for several batch sizes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
from ferric.mo import Reference, ThreeIndex, stream_ov  # noqa: E402

MOLECULES = Path(__file__).resolve().parents[3] / "testdata" / "molecules"
EXACT = {
    "df_j_aux": "exact",
    "df_k_aux": "exact",
    "energy_conv": 1e-11,
    "density_conv": 1e-9,
}


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(MOLECULES / "water.xyz"))
    bs = ferric.BasisSet.bundled("6-31g")
    ints = ferric.AoIntegrals(mol, bs)
    ref = Reference.from_result(ferric.run_rhf(mol, bs, **EXACT), ints)
    return mol, bs, ints, ref


def test_reference_slices_and_denominators(water):
    _, _, _, ref = water
    assert (ref.nocc, ref.nvir, ref.nmo) == (5, 8, 13)
    assert ref.c_occ.shape == (ref.nao, 5) and ref.c_vir.shape == (ref.nao, 8)
    gaps = ref.excitation_gaps().reshape(5, 8)
    assert np.array_equal(gaps, ref.e_vir[None, :] - ref.e_occ[:, None])
    d = ref.denominators()
    i, j, a, b = 1, 3, 2, 6
    # Same association as the implementation, (e_i - e_a) + (e_j - e_b): any other
    # order agrees only to a rounding error, which depends on the orbital energies.
    assert d[i, j, a, b] == (ref.e_occ[i] - ref.e_vir[a]) + (
        ref.e_occ[j] - ref.e_vir[b]
    )
    assert d[i, j, a, b] == pytest.approx(
        ref.e_occ[i] + ref.e_occ[j] - ref.e_vir[a] - ref.e_vir[b], rel=1e-14
    )
    assert np.array_equal(ref.denominators("iajb"), d.transpose(0, 2, 1, 3))
    with pytest.raises(ValueError, match="layout"):
        ref.denominators("abij")


def test_reference_validates_its_inputs(water):
    _, bs, _, ref = water
    with pytest.raises(ValueError, match="nocc"):
        Reference(ref.mo_coeff, ref.mo_energy, 0)
    with pytest.raises(ValueError, match="mo_energy"):
        Reference(ref.mo_coeff, ref.mo_energy[:-1], 5)
    cation = ferric.Molecule.from_xyz(
        str(MOLECULES / "water.xyz"), charge=1, multiplicity=2
    )

    class _Result:
        def mo_coefficients(self):
            return ref.mo_coeff

        def orbital_energies(self):
            return ref.mo_energy

    with pytest.raises(ValueError, match="closed-shell"):
        Reference.from_result(_Result(), ferric.AoIntegrals(cation, bs))
    # A Molecule does not know the basis set's ECP: refused, not miscounted.
    with pytest.raises(TypeError, match="AoIntegrals"):
        Reference.from_result(_Result(), cation)


def test_reference_counts_electrons_after_the_ecp():
    """HI in def2-SVP: iodine's 28-electron ECP leaves 26 electrons, so 13
    occupied orbitals (Molecule.nelec() says 54). The occupied block rebuilds
    the SCF density to the convergence of the SCF (a split at 27 would be off
    by order one)."""
    mol = ferric.Molecule.from_xyz_string("2\nhi\nH 0 0 0\nI 0 0 1.61\n", 0, 1)
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    scf = ferric.run_rhf(mol, bs, **EXACT)
    ref = Reference.from_result(scf, ints)
    assert mol.nelec() == 54 and ref.nocc == 13
    assert np.abs(2.0 * ref.c_occ @ ref.c_occ.T - scf.density()).max() < 1e-8


def test_transition_density_maps_give_the_response_integrals(water):
    """jk(hermi=0) of D_k = C_v X_k^T C_o^T through ov_part / vo_part equals
    (ia|jb) x_jb, (ib|ja) x_jb and (ij|ab) x_jb from ao2mo."""
    _, _, ints, ref = water
    o, v = ref.c_occ, ref.c_vir
    x = np.random.default_rng(3).standard_normal((ref.nocc * ref.nvir, 4))
    j, k = ints.jk(ref.transition_densities(x), hermi=0)
    xs = x.reshape(ref.nocc, ref.nvir, -1)
    iajb = ints.ao2mo(o, v, o, v)
    ijab = ints.ao2mo(o, o, v, v)
    want_coul = np.einsum("iajb,jbk->iak", iajb, xs).reshape(-1, 4)
    want_cross = np.einsum("ibja,jbk->iak", iajb, xs).reshape(-1, 4)
    want_direct = np.einsum("ijab,jbk->iak", ijab, xs).reshape(-1, 4)
    assert np.abs(ref.ov_part(j) - want_coul).max() < 1e-12
    assert np.abs(ref.ov_part(k) - want_cross).max() < 1e-12
    assert np.abs(ref.vo_part(k) - want_direct).max() < 1e-12


def test_transition_densities_shapes_and_refusals(water):
    _, _, _, ref = water
    n = ref.nocc * ref.nvir
    one = ref.transition_densities(np.ones(n))
    assert one.shape == (1, ref.nao, ref.nao)
    assert ref.ov_part(one[0]).shape == (n, 1)
    with pytest.raises(ValueError, match="ov amplitudes"):
        ref.transition_densities(np.ones(n + 1))
    with pytest.raises(ValueError, match="nao"):
        ref.ov_part(np.ones((2, 2, 2, 2)))


def test_three_index_factors(water):
    mol, bs, ints, ref = water
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    f = ThreeIndex.density_fitted(ints, aux, ref)
    o, v = ref.c_occ, ref.c_vir
    assert np.array_equal(f.ov, ints.df_mo(aux, o, v))
    assert np.array_equal(f.oo, ints.df_mo(aux, o, o))
    assert f.naux == f.ov.shape[0] and f.ovov().shape == (5, 8, 5, 8)
    x = ThreeIndex.exact(ints, ref)
    assert np.abs(x.ovov() - ints.ao2mo(o, v, o, v)).max() < 1e-12
    assert (
        np.abs(np.einsum("Pij,Pab->ijab", x.oo, x.vv) - ints.ao2mo(o, o, v, v)).max()
        < 1e-12
    )


@pytest.mark.parametrize("batch_size", [1, 3, None])
def test_stream_ov_equals_df_mo(water, tmp_path, batch_size):
    _, _, ints, ref = water
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    store, bounds, plan = stream_ov(
        ints, aux, ref, tmp_path / "b.npy", batch_size=batch_size
    )
    want = ints.df_mo(aux, ref.c_occ, ref.c_vir)
    assert np.abs(np.asarray(store) - want).max() < 1e-12
    assert bounds[0][0] == 0 and bounds[-1][1] == ref.nocc
    assert plan["n_batches"] == len(bounds) == {1: 5, 3: 2, None: 1}[batch_size]
    del store
