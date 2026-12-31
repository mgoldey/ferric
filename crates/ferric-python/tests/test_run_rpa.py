"""`run_rpa`, `run_u_rpa`, `run_laplace_rpa`, `run_plasmon_rpa`: full-rank dRPA
under names that do not mention PDEP.

* The three routes against `run_pdep_rpa` at full rank and `run_drpa` (the
  Riccati solve, which shares no response matrix with them).
* The Laplace route really changes the denominator: 3 points move the energy by
  far more than the agreement with `run_pdep_rpa(chi0_backend=...)`.
* Every refusal is raised before the SCF.
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

WATER = "3\n\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"
OH = "2\n\nO 0 0 0\nH 0 0 0.97\n"
TIGHT = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9, "scf_max_iter": 200}
# A mapped grid: more of its frequencies take the Laplace form than of the default's.
GRID = {"quadrature": "gauss-legendre", "n_quad": 20, "u0": 0.5}


def _system(xyz, mult=1):
    mol = ferric.Molecule.from_xyz_string(xyz, charge=0, multiplicity=mult)
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


@pytest.fixture(scope="module")
def water():
    return _system(WATER)


def test_the_default_is_the_full_rank_energy(water):
    r = ferric.run_rpa(*water, frozen_core=1, **TIGHT)
    pdep = ferric.run_pdep_rpa(*water, frozen_core=1, **TIGHT)
    drpa = ferric.run_drpa(*water, frozen_core=1, **TIGHT)
    assert isinstance(r, ferric.RpaResult)
    assert r.route == "log-det"
    assert abs(r.e_rpa - pdep.e_rpa) < 1e-9
    assert abs(r.e_rpa - drpa["e_corr"]) < 1e-8
    assert r.total_energy == r.rhf_energy + r.e_rpa
    assert r.e_singles is None and r.gradient() is None
    assert len(r.quad_freqs) == len(r.quad_weights) == 20
    assert r.certificate["capability"] == "drpa"
    assert "PDEP" not in repr(r)


def test_the_plasmon_route(water):
    r = ferric.run_plasmon_rpa(*water, frozen_core=1, **TIGHT)
    drpa = ferric.run_drpa(*water, frozen_core=1, **TIGHT)
    assert r.route == "plasmon"
    assert abs(r.e_rpa - drpa["e_corr"]) < 1e-9
    assert len(r.quad_freqs) == 0


@pytest.mark.parametrize("n", [3, 5, 7])
def test_the_laplace_route(water, n):
    kw = {"frozen_core": 1, **GRID, **TIGHT}
    r = ferric.run_laplace_rpa(*water, n_laplace=n, **kw)
    pdep = ferric.run_pdep_rpa(*water, chi0_backend=f"laplace:{n}", **kw)
    assert r.route == f"laplace:{n}"
    assert abs(r.e_rpa - pdep.e_rpa) < 1e-9
    assert any("aplace" in str(a) for a in r.certificate["approximations"])
    if n == 3:
        exact = ferric.run_rpa(*water, **kw)
        assert abs(r.e_rpa - exact.e_rpa) > 1e-6
        assert not any("aplace" in str(a) for a in exact.certificate["approximations"])


def test_the_imaginary_time_route(water):
    kw = {"frozen_core": 1, **TIGHT}
    exact = ferric.run_rpa(*water, **kw)
    r = ferric.run_imaginary_time_rpa(*water, **kw)
    assert r.route == "imaginary-time"
    assert abs(r.e_rpa - exact.e_rpa) < 5e-8
    np.testing.assert_array_equal(r.quad_freqs, exact.quad_freqs)
    names = {a["name"] for a in r.certificate["approximations"]}
    assert "imaginary-time" in names and "local-rpa" not in names
    # Windows that hold the molecule leave nothing out; narrow ones do, and say so.
    wide = ferric.run_rpa(
        *water, route="imaginary-time", local_fit=(50, 60), propagator=(50, 60), **kw
    )
    assert abs(wide.e_rpa - r.e_rpa) < 1e-8
    narrow = ferric.run_rpa(*water, route="imaginary-time", local_fit=(0.3, 0.9), **kw)
    assert abs(narrow.e_rpa - r.e_rpa) > 1e-6
    names = {a["name"] for a in narrow.certificate["approximations"]}
    assert "local-rpa" in names


@pytest.mark.parametrize("reference", ["uhf", "rohf"])
def test_open_shell(reference):
    s = _system(OH, 2)
    kw = {"reference": reference, "frozen_core": 1, **TIGHT}
    r = ferric.run_u_rpa(*s, **kw)
    pdep = ferric.run_u_pdep_rpa(*s, **kw)
    plasmon = ferric.run_u_rpa(*s, route="plasmon", **kw)
    assert abs(r.e_rpa - pdep.e_rpa) < 1e-9
    assert abs(r.total_energy - pdep.total_energy) < 1e-9
    assert abs(plasmon.e_rpa - r.e_rpa) < 1e-7
    assert (r.e_singles is None) == (reference == "uhf")
    lap = ferric.run_u_rpa(*s, route="laplace:3", **kw, **GRID)
    ref = ferric.run_u_pdep_rpa(*s, chi0_backend="laplace:3", **kw, **GRID)
    assert abs(lap.e_rpa - ref.e_rpa) < 1e-9


def test_a_closed_shell_through_the_open_shell_entry(water):
    for route in ("log-det", "plasmon"):
        a = ferric.run_rpa(*water, route=route, **TIGHT)
        b = ferric.run_u_rpa(*water, route=route, **TIGHT)
        assert abs(a.e_rpa - b.e_rpa) < 1e-9


def test_gradient_is_run_pdep_rpas(water):
    a = ferric.run_rpa(*water, with_gradient=True, n_quad=8)
    b = ferric.run_pdep_rpa(*water, with_gradient=True, n_quad=8)
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"route": "pdep"}, "unknown route"),
        ({"route": "laplace:4"}, "unknown route"),
        ({"route": "plasmon", "n_quad": 20}, "no frequency grid"),
        ({"n_quad": 0}, "at least 1"),
        ({"route": "laplace", "with_gradient": True}, "log-det"),
        ({"local_fit": (6, 9)}, "imaginary-time"),
        ({"route": "imaginary-time", "local_fit": (9, 6)}, "local-fit window"),
        ({"route": "imaginary-time", "propagator": (8, 10)}, "needs the local-fit"),
        ({"route": "imaginary-time", "with_gradient": True}, "log-det"),
        ({"k_builder": "cosx", "with_gradient": True}, "run_rpa: with_gradient"),
    ],
)
def test_refusals(water, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ferric.run_rpa(*water, **kwargs)


def test_the_shorthands_refuse_a_route(water):
    with pytest.raises(ValueError, match="run_plasmon_rpa"):
        ferric.run_plasmon_rpa(*water, route="log-det")


def test_open_shell_is_sent_to_run_u_rpa():
    with pytest.raises(ValueError, match="run_u_rpa"):
        ferric.run_rpa(*_system(OH, 2))


def test_plasmon_refuses_a_small_budget(water):
    with pytest.raises(MemoryError):
        ferric.run_plasmon_rpa(*water, memory_budget_gb=1e-4)


def test_optimize_takes_the_name():
    h2 = ferric.Molecule.from_xyz_string("2\n\nH 0 0 0\nH 0 0 0.80\n")
    kw = {"auxbasis": "cc-pvdz-ri", "n_quad": 8}
    a = ferric.run_optimize(h2, "cc-pvdz", method="rpa", **kw)
    b = ferric.run_optimize(h2, "cc-pvdz", method="pdep-rpa", **kw)
    assert a.energy == pytest.approx(b.energy, abs=1e-10)
    with pytest.raises(ValueError, match="trunc_thresh"):
        ferric.run_optimize(h2, "cc-pvdz", method="rpa", trunc_thresh=1e-3, **kw)
    with pytest.raises(ValueError, match="trunc_thresh"):
        ferric.run_frequencies(h2, "cc-pvdz", method="rpa", trunc_thresh=1e-3, **kw)
