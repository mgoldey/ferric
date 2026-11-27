"""TddftResult.hole_weights / particle_weights from run_tddft(atom_character=).

The numbers are validated against PySCF in
crates/ferric-tddft/tests/validation_tddft_atom_character.rs; this file pins
that the binding exposes them consistently: the rows sum to 1, they are off
unless asked for, both partitions are accepted and a typo is refused, a list
of schemes comes out of one solve bit-identical to separate runs, and on two
fragments 8 A apart every root comes out on one fragment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def basis():
    return ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.mark.parametrize("partition", ["mulliken", "lowdin"])
@pytest.mark.parametrize("method", ["tda", "casida"])
def test_rows_sum_to_one_and_follow_the_orbitals(basis, partition, method):
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    r = ferric.run_tddft(
        mol,
        bs,
        aux,
        functional="B3LYP",
        n_roots=3,
        method=method,
        solver="davidson",
        atom_character=partition,
    )
    assert r.atom_partition == partition
    assert r.hole_weights.shape == (3, 4) and r.particle_weights.shape == (3, 4)
    assert np.allclose(r.hole_weights.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose(r.particle_weights.sum(axis=1), 1.0, atol=1e-10)
    # The lowest root of formaldehyde is the n -> pi* of the carbonyl: the hole
    # is on oxygen (atom 1), the particle mostly on carbon (atom 0).
    hole, particle = r.hole_weights[0], r.particle_weights[0]
    assert hole[1] > 0.6 and hole[1] == hole.max()
    assert particle[0] > 0.5 and particle[0] == particle.max()
    assert hole[2:].sum() < 0.25 and particle[2:].sum() < 0.05


def test_off_by_default_and_a_typo_is_refused(basis):
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    r = ferric.run_tddft(mol, bs, aux, n_roots=2, solver="davidson")
    assert r.hole_weights is None and r.particle_weights is None
    assert r.atom_partition is None
    with pytest.raises(ValueError, match="atom_character"):
        ferric.run_tddft(
            mol, bs, aux, n_roots=2, solver="davidson", atom_character="hirshfeld"
        )


def test_separated_fragments_put_each_root_on_one_side(basis):
    """Formaldehyde and ethylene 8 A apart: no root may straddle the gap.

    Root 1 is locally excited on formaldehyde; roots 2 and 4 are
    charge-transfer, with the hole on one fragment and the particle on the
    other, which is what a hole/particle transposition would break.
    """
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(
        str(ROOT / "testdata/molecules/validation/h2co_c2h4_8ang.xyz")
    )
    r = ferric.run_tddft(
        mol,
        bs,
        aux,
        functional="B3LYP",
        n_roots=3,
        method="tda",
        solver="davidson",
        atom_character="mulliken",
    )
    a, b = list(range(4)), list(range(4, 10))
    hole = np.stack([r.hole_weights[:, a].sum(1), r.hole_weights[:, b].sum(1)], axis=1)
    part = np.stack(
        [r.particle_weights[:, a].sum(1), r.particle_weights[:, b].sum(1)], axis=1
    )
    assert np.all(hole.max(axis=1) > 0.98), hole
    assert np.all(part.max(axis=1) > 0.98), part
    # Locally excited on formaldehyde, then hole on ethylene / particle on
    # formaldehyde, then the reverse.
    assert np.argmax(hole, axis=1).tolist() == [0, 1, 0]
    assert np.argmax(part, axis=1).tolist() == [0, 0, 1]


@pytest.mark.parametrize("method", ["tda", "casida"])
def test_unrestricted_weights_sum_over_both_spin_blocks(basis, method):
    """The alpha and beta pair spaces are two blocks of one root: the weights
    sum to 1 over the whole root, not to 1 per spin."""
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(
        str(ROOT / "testdata/molecules/nh2.xyz"), multiplicity=2
    )
    r = ferric.run_tddft(
        mol,
        bs,
        aux,
        n_roots=3,
        method=method,
        solver="davidson",
        atom_character="lowdin",
    )
    assert r.reference == "unrestricted"
    assert r.hole_weights.shape == (3, 3)
    assert np.allclose(r.hole_weights.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose(r.particle_weights.sum(axis=1), 1.0, atol=1e-10)
    # The hole of every root is mostly on nitrogen (atom 0).
    assert np.all(r.hole_weights[:, 0] > 0.5)


@pytest.mark.parametrize("method", ["tda", "casida"])
def test_several_schemes_come_out_of_one_solve(basis, method):
    """A list of schemes gives what two single-scheme runs give, bit for bit.

    Comparing Mulliken against Loewdin on a 70-atom complex otherwise costs a
    second response solve; it is a second partition pass over the same roots.
    """
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    kw = dict(functional="B3LYP", n_roots=3, method=method, solver="davidson", **{})
    both = ferric.run_tddft(mol, bs, aux, atom_character=["mulliken", "lowdin"], **kw)
    assert both.atom_partitions == ["mulliken", "lowdin"]
    assert both.atom_partition == "mulliken"
    assert sorted(both.hole_weights_by_partition) == ["lowdin", "mulliken"]
    for scheme in ("mulliken", "lowdin"):
        one = ferric.run_tddft(mol, bs, aux, atom_character=scheme, **kw)
        assert one.atom_partitions == [scheme]
        assert np.array_equal(both.hole_weights_by_partition[scheme], one.hole_weights)
        assert np.array_equal(
            both.particle_weights_by_partition[scheme], one.particle_weights
        )
        assert np.array_equal(one.excitation_energies, both.excitation_energies)
    # hole_weights is the first scheme asked for, not an average of them.
    assert np.array_equal(both.hole_weights, both.hole_weights_by_partition["mulliken"])
    assert not np.array_equal(
        both.hole_weights_by_partition["mulliken"],
        both.hole_weights_by_partition["lowdin"],
    )


def test_scheme_list_is_deduplicated_and_validated(basis):
    bs, aux = basis
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    kw = dict(n_roots=2, solver="davidson")
    r = ferric.run_tddft(
        mol, bs, aux, atom_character=["lowdin", "lowdin", "mulliken"], **kw
    )
    assert r.atom_partitions == ["lowdin", "mulliken"]
    r0 = ferric.run_tddft(mol, bs, aux, **kw)
    assert r0.atom_partitions == []
    assert r0.hole_weights_by_partition is None
    with pytest.raises(ValueError, match="atom_character"):
        ferric.run_tddft(mol, bs, aux, atom_character=["mulliken", "hirshfeld"], **kw)
    with pytest.raises(ValueError, match="atom_character"):
        ferric.run_tddft(mol, bs, aux, atom_character=5, **kw)
