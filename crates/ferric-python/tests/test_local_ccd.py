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


def test_the_direct_maps_are_recorded_and_not_graded(water):
    """They stay active at eps = 0, so the canonical evidence does not cover them."""
    in_core = _run(water, eps=0.0).certificate
    direct = _run(water, eps=0.0, integral_direct=True).certificate
    assert in_core["grade"] != direct["grade"]
    assert direct["grade"] == "ungraded"
    (maps,) = [a for a in direct["approximations"] if a["name"] == "integral-direct"]
    assert "aux_radius = 10" in maps["detail"] and "virt_radius = 20" in maps["detail"]


def test_direct_drpa_is_not_charged_for_the_global_factor():
    """A budget between what the two routes hold: the in-core route is refused,
    the direct one runs."""
    mol = ferric.Molecule.from_xyz(str(WATER.with_name("alkane_4.xyz")))
    sets = ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    kw = dict(local="amplitude-threshold", eps=1e-2)
    free = ferric.run_drpa(mol, *sets, integral_direct=True, **kw)
    tight = dict(memory_budget_gb=0.003, **kw)
    with pytest.raises(MemoryError):
        ferric.run_drpa(mol, *sets, **tight)
    got = ferric.run_drpa(mol, *sets, integral_direct=True, **tight)
    assert got["e_corr"] == pytest.approx(free["e_corr"], abs=1e-9)


@pytest.mark.parametrize("run", [ferric.run_drpa, ferric.run_linlccd])
def test_direct_drpa_and_linlccd_maps_are_recorded_and_not_graded(water, run):
    """The production maps stay active at eps = 0, as for CCD."""
    kw = dict(local="amplitude-threshold", eps=0.0)
    in_core = run(*water, **kw)["certificate"]
    direct = run(*water, integral_direct=True, **kw)["certificate"]
    assert in_core["grade"] != direct["grade"]
    assert direct["grade"] == "ungraded"
    (maps,) = [a for a in direct["approximations"] if a["name"] == "integral-direct"]
    assert "aux_radius = 10" in maps["detail"] and "virt_radius = 20" in maps["detail"]


@pytest.mark.parametrize(
    "run,ladder",
    [(ferric.run_ccd, {}), (ferric.run_linlccd, {"variant": "full"})],
)
def test_the_result_says_where_the_ladder_factors_were(water, run, ladder):
    """None in core, where there are none; memory or disk on the direct route."""
    kw = dict(local="amplitude-threshold", eps=1e-3, **ladder)

    def factors(**route):
        r = run(*water, **kw, **route)
        return (r["local"] if isinstance(r, dict) else r.local)["pp_factors"]

    assert factors() is None
    assert factors(integral_direct=True) == "memory"


def test_the_hh_ladder_has_no_particle_particle_factors(water):
    r = ferric.run_linlccd(
        *water, local="amplitude-threshold", eps=1e-3, integral_direct=True
    )
    assert r["variant"] == "hh" and r["local"]["pp_factors"] is None
