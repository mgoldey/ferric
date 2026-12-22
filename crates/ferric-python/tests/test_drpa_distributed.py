"""``run_drpa_distributed`` on one rank: the untruncated ``run_pdep_rpa`` energy.

The multi-rank runs are in ``test_mpi_world.py`` (needs an MPI build), the
ring itself on simulated ranks in ``test_store_blocks.py`` and in
``crates/ferric-rpa/tests/dist_rpa.rs``.
"""

from pathlib import Path

import pytest

import ferric
import ferric.parallel

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
SCF = {"scf_energy_conv": 1e-10, "scf_density_conv": 1e-8}


@pytest.fixture(scope="module")
def system():
    return (
        ferric.Molecule.from_xyz(str(WATER)),
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def test_one_rank_gives_the_untruncated_energy(system):
    if ferric.parallel.world().size > 1:
        pytest.skip("a one-rank test")
    got = ferric.run_drpa_distributed(*system, frozen_core=1, n_quad=16, **SCF)
    ref = ferric.run_pdep_rpa(
        *system, frozen_core=1, n_quad=16, trunc_thresh=0.0, **SCF
    )
    assert got["e_rpa"] < -0.1
    # Eigenvalues against log-determinants of the same matrices.
    assert abs(got["e_rpa"] - ref.e_rpa) < 1e-9
    assert (got["ranks"], got["distributed"], got["bytes_sent"]) == (1, False, 0)
    assert got["aux_rows"] is None and got["tier"] is None


def test_bad_arguments_are_value_errors(system):
    with pytest.raises(ValueError, match="n_quad"):
        ferric.run_drpa_distributed(*system, n_quad=0)
    triplet = ferric.Molecule.from_xyz(str(WATER), multiplicity=3)
    with pytest.raises(ValueError, match="closed shell"):
        ferric.run_drpa_distributed(triplet, *system[1:])
