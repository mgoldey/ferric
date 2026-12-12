"""`solver="davidson"` of run_bse_tda / run_bse_full: the matrix-free solver reproduces the
dense one (lowest n_roots roots, oscillator strengths) and refuses nonsense arguments."""

import ferric
import numpy as np
import pytest

WATER = (
    "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n"
)


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
@pytest.mark.parametrize("xc", [None, "pbe0"])
def test_davidson_matches_dense(system, fn, xc):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    kw = dict(n_quad=24) if xc is None else dict(n_quad=24, xc=xc)
    dense = run(mol, bs, aux, **kw)
    dav = run(mol, bs, aux, solver="davidson", n_roots=6, davidson_conv_tol=1e-9, **kw)
    assert (
        dense.solver == "dense" and dense.iterations == 0 and len(dense.residuals) == 0
    )
    assert dav.solver == "davidson" and dav.iterations > 0
    assert len(dav.omega) == 6 and len(dav.residuals) == 6
    assert np.all(dav.residuals <= 1e-9)
    np.testing.assert_allclose(dav.omega, dense.omega[:6], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        dav.oscillator_strength, dense.oscillator_strength[:6], atol=1e-6, rtol=0
    )
    assert "davidson" in repr(dav)


def test_dense_refuses_davidson_controls(system):
    mol, bs, aux = system
    with pytest.raises(ValueError, match="only to solver"):
        ferric.run_bse_tda(mol, bs, aux, n_roots=4)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(solver="lanczos"), "unknown BSE solver"),
        (dict(solver="davidson", n_roots=0), "at least 1"),
        (dict(solver="davidson", davidson_conv_tol=0.0), "positive"),
        (dict(solver="davidson", davidson_max_iter=0), "at least 1"),
    ],
)
def test_bad_solver_arguments_raise(system, kw, match):
    mol, bs, aux = system
    with pytest.raises(ValueError, match=match):
        ferric.run_bse_tda(mol, bs, aux, **kw)
