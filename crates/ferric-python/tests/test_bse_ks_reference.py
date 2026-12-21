"""The ``xc`` keyword of ``run_bse_tda`` and ``run_bse_full``: BSE on a Kohn-Sham
starting point (G0W0@KS quasiparticle energies on KS orbitals).

The numerics are tested in Rust against an independent numpy BSE and against PySCF
``gw_ac`` (``crates/ferric-gw/tests/validation_bse_ks.rs``); this file checks the
keyword reaches the solver, that the KS route is a different calculation from the HF
one, that its certificate is not graded, and that bad input is refused.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"


@pytest.fixture(scope="module")
def runs():
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled("sto-3g")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    kw = dict(n_quad=40)
    return {
        ("tda", None): ferric.run_bse_tda(mol, bs, aux, **kw),
        ("tda", "pbe0"): ferric.run_bse_tda(mol, bs, aux, xc="pbe0", **kw),
        ("full", "pbe0"): ferric.run_bse_full(mol, bs, aux, xc="pbe0", **kw),
        ("tda", "pbe"): ferric.run_bse_tda(mol, bs, aux, xc="pbe", **kw),
    }, (mol, bs, aux)


def test_the_ks_route_runs_and_reports_its_method(runs):
    out, _ = runs
    assert out[("tda", "pbe0")].method == "tda"
    assert out[("full", "pbe0")].method == "full"
    for r in out.values():
        assert len(r.omega) > 0
        assert np.all(np.isfinite(r.omega))
        assert np.all(np.asarray(r.omega) > 0)
        assert np.all(np.isfinite(r.oscillator_strength))


def test_the_starting_point_changes_the_spectrum(runs):
    out, _ = runs
    hf = np.asarray(out[("tda", None)].omega)
    pbe0 = np.asarray(out[("tda", "pbe0")].omega)
    pbe = np.asarray(out[("tda", "pbe")].omega)
    n = min(len(hf), len(pbe0), len(pbe))
    # A different approximation, not a rounding difference: > 10 meV on the lowest root.
    assert abs(hf[0] - pbe0[0]) * 27.2114 > 1e-2
    assert abs(pbe[0] - pbe0[0]) * 27.2114 > 1e-3
    assert n > 0


def test_the_full_problem_lies_below_the_tda_on_the_same_quasiparticle_energies(runs):
    out, _ = runs
    tda, full = out[("tda", "pbe0")], out[("full", "pbe0")]
    assert np.array_equal(tda.eps_qp, full.eps_qp)
    assert full.omega[0] < tda.omega[0]


def test_a_ks_run_is_ungraded_and_says_why(runs):
    out, _ = runs
    c = out[("tda", "pbe0")].certificate
    assert c["grade"] == "ungraded"
    text = " ".join(c.get("warnings", []))
    assert "Kohn-Sham" in text
    c_full = out[("full", "pbe0")].certificate
    assert c_full["grade"] == "ungraded"
    # The HF route keeps its own certificate and carries no such warning.
    hf = out[("tda", None)].certificate
    assert "Kohn-Sham reference is not in the graded" not in " ".join(
        hf.get("warnings", [])
    )


def test_the_default_route_is_unchanged_by_the_keyword(runs):
    out, (mol, bs, aux) = runs
    again = ferric.run_bse_tda(mol, bs, aux, n_quad=40, xc=None)
    assert np.array_equal(again.omega, out[("tda", None)].omega)
    assert np.array_equal(again.eps_qp, out[("tda", None)].eps_qp)


def test_an_unknown_functional_is_refused(runs):
    _, (mol, bs, aux) = runs
    with pytest.raises(Exception, match=r"(?i)functional|xc"):
        ferric.run_bse_tda(mol, bs, aux, xc="not-a-functional", n_quad=40)
