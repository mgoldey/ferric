"""The main-grid default: a meta-GGA gets 150x434, the rest 75x302.

The reference SCF and the f_xc kernel share the grid TddftResult.grid
reports, so asserting it pins the grid both used. The ground state has the
same default: the energy with no grid kwarg is the one with it spelled out.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
PRODUCTION = (75, 302, "nwchem-radial", 1e-14)
META_GGA = (150, 434, "nwchem-radial", 1e-14)


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(WATER))
    return mol, ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")


def test_meta_gga_defaults_to_the_finer_grid(water):
    r = ferric.run_tddft(*water, functional="r2SCAN", n_roots=2)
    assert r.grid == META_GGA


def test_explicit_grid_kwarg_overrides_the_meta_gga_default(water):
    r = ferric.run_tddft(*water, functional="r2SCAN", n_roots=2, grid_angular=194)
    assert r.grid == (150, 194, "nwchem-radial", 1e-14)


def test_non_meta_gga_keeps_the_production_grid(water):
    r = ferric.run_tddft(*water, functional="PBE", n_roots=2)
    assert r.grid == PRODUCTION
    assert ferric.run_tddft(*water, n_roots=2).grid is None


@pytest.mark.parametrize(
    ("functional", "radial", "angular"), [("r2SCAN", 150, 434), ("PBE", 75, 302)]
)
def test_the_ground_state_has_the_same_default(water, functional, radial, angular):
    mol, basis, _ = water
    sizes = {"grid_radial": radial, "grid_angular": angular}
    default = ferric.run_dft(mol, basis, functional=functional)
    assert (
        default.energy
        == ferric.run_dft(mol, basis, functional=functional, **sizes).energy
    )
    assert ferric.dft_grid_point_count(mol, functional=functional) == (
        ferric.dft_grid_point_count(mol, **sizes)
    )


def test_grid_kwarg_on_an_hf_reference_is_refused(water):
    with pytest.raises(ValueError, match="HF reference"):
        ferric.run_tddft(*water, n_roots=2, grid_radial=99)
