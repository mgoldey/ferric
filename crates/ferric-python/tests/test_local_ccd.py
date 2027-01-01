"""``run_ccd(local="amplitude-threshold")``; the numerical anchors are
crates/ferric-cc/tests/ccd_amplitude.rs."""

from pathlib import Path

import pytest

import ferric

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(WATER))
    return mol, ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")


def _run(water, **kw):
    return ferric.run_ccd(*water, local="amplitude-threshold", **kw)


def test_zero_threshold_is_the_canonical_energy(water):
    r = _run(water, eps=0.0, compute_reference=True)
    assert r.local["keep_fraction"] == 1.0
    assert r.correlation_energy == pytest.approx(r.local["e_corr_exact"], abs=1e-8)
    canonical = ferric.run_ccd(*water)
    assert canonical.local is None
    assert r.local["e_corr_exact"] == canonical.correlation_energy


def test_a_threshold_drops_amplitudes(water):
    r = _run(water, eps=1e-2)
    assert 0.0 < r.local["keep_fraction"] < 1.0
    assert r.local["iterations"] > 0 and r.local["e_corr_exact"] is None
    assert r.correlation_energy < 0.0


def test_the_direct_route_agrees_on_a_small_molecule(water):
    direct = _run(water, eps=1e-3, integral_direct=True)
    assert direct.local["integral_direct"]
    assert direct.correlation_energy == pytest.approx(
        _run(water, eps=1e-3).correlation_energy, abs=1e-6
    )
    with pytest.raises(ValueError):
        _run(water, eps=1e-3, aux_radius=8.0)


def test_eps_without_local_is_refused(water):
    with pytest.raises(ValueError):
        ferric.run_ccd(*water, eps=1e-3)
