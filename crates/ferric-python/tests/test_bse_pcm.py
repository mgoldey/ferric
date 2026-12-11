"""`solvent=` of run_bse_tda / run_bse_full: the IEF-PCM response term in the BSE kernel on a
solvated reference. The term itself is the one `run_tddft(solvent=)` has validated; this checks
the keywords reach the solver, the two response models differ the right way, the dense and
Davidson routes agree with it, and bad input is refused."""

from __future__ import annotations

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


KW = dict(n_quad=24)


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_davidson_matches_dense_with_a_solvent(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    dense = run(mol, bs, aux, solvent="water", **KW)
    dav = run(
        mol,
        bs,
        aux,
        solvent="water",
        solver="davidson",
        n_roots=6,
        davidson_conv_tol=1e-10,
        **KW,
    )
    assert dense.pcm_response_epsilon == pytest.approx(1.3328**2, rel=1e-3)
    assert dav.pcm_response_epsilon == dense.pcm_response_epsilon
    np.testing.assert_allclose(dav.omega, dense.omega[:6], atol=1e-9, rtol=0)
    assert any("pcm-response" in a["name"] for a in dense.certificate["approximations"])
    assert any("PCM" in w for w in dense.certificate["warnings"])


def test_equilibrium_response_lowers_the_lowest_root_more(system):
    mol, bs, aux = system
    neq = ferric.run_bse_tda(mol, bs, aux, solvent="water", **KW)
    eq = ferric.run_bse_tda(
        mol, bs, aux, solvent="water", pcm_solvation="equilibrium", **KW
    )
    assert eq.pcm_response_epsilon > neq.pcm_response_epsilon
    assert eq.omega[0] < neq.omega[0] - 1e-5


def test_vacuum_run_reports_no_solvent(system):
    mol, bs, aux = system
    r = ferric.run_bse_tda(mol, bs, aux, **KW)
    assert r.pcm_response_epsilon is None
    assert not any("pcm" in a["name"] for a in r.certificate["approximations"])


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(pcm_eps_optical=1.7), "set solvent="),
        (dict(pcm_lebedev_order=17), "set solvent="),
        (dict(solvent="water", pcm_solvation="sideways"), "pcm_solvation"),
        (dict(solvent=40.0), "optical dielectric"),
        (
            dict(solvent="water", pcm_solvation="equilibrium", pcm_eps_optical=1.7),
            "equilibrium",
        ),
    ],
)
def test_bad_solvent_arguments_raise(system, kw, match):
    mol, bs, aux = system
    with pytest.raises(ValueError, match=match):
        ferric.run_bse_tda(mol, bs, aux, **kw)


def test_the_error_names_the_bse_driver(system):
    mol, bs, aux = system
    with pytest.raises(ValueError, match="run_bse_full"):
        ferric.run_bse_full(mol, bs, aux, pcm_eps_optical=1.7)


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_state_specific_davidson_matches_dense(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    dense = run(mol, bs, aux, solvent="water", pcm_state_specific=True, **KW)
    dav = run(
        mol,
        bs,
        aux,
        solvent="water",
        pcm_state_specific=True,
        solver="davidson",
        n_roots=6,
        davidson_conv_tol=1e-10,
        **KW,
    )
    assert dense.pcm_state_specific and dav.pcm_state_specific
    np.testing.assert_allclose(dav.omega, dense.omega[:6], atol=1e-9, rtol=0)
    names = [a["name"] for a in dense.certificate["approximations"]]
    assert "pcm-state-specific" in names and "pcm-response" in names
    assert any("diagonal-in-orbitals" in w for w in dense.certificate["warnings"])


def test_state_specific_shrinks_the_quasiparticle_gap(system):
    mol, bs, aux = system
    local = ferric.run_bse_tda(mol, bs, aux, solvent="water", **KW)
    state = ferric.run_bse_tda(
        mol, bs, aux, solvent="water", pcm_state_specific=True, **KW
    )
    eq = ferric.run_bse_tda(
        mol,
        bs,
        aux,
        solvent="water",
        pcm_solvation="equilibrium",
        pcm_state_specific=True,
        **KW,
    )
    assert not local.pcm_state_specific
    nocc = local.nocc
    gap = lambda r: r.eps_qp[nocc] - r.eps_qp[nocc - 1]  # noqa: E731
    assert gap(state) < gap(local) - 1e-3
    assert gap(eq) < gap(state) - 1e-3
    assert not any(
        "pcm-state-specific" in a["name"] for a in local.certificate["approximations"]
    )


def test_state_specific_needs_a_solvent(system):
    mol, bs, aux = system
    with pytest.raises(ValueError, match="needs solvent"):
        ferric.run_bse_tda(mol, bs, aux, pcm_state_specific=True, **KW)


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_full_self_energy_davidson_matches_dense_and_moves_the_gap(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    kw = dict(solvent="water", pcm_state_specific=True, **KW)
    diag = run(mol, bs, aux, **kw)
    dense = run(mol, bs, aux, pcm_full_self_energy=True, **kw)
    dav = run(
        mol,
        bs,
        aux,
        pcm_full_self_energy=True,
        solver="davidson",
        n_roots=6,
        davidson_conv_tol=1e-10,
        **kw,
    )
    assert dense.pcm_full_self_energy and dav.pcm_full_self_energy
    assert not diag.pcm_full_self_energy
    np.testing.assert_allclose(dav.omega, dense.omega[:6], atol=1e-9, rtol=0)
    nocc = dense.nocc
    gap = lambda r: r.eps_qp[nocc] - r.eps_qp[nocc - 1]  # noqa: E731
    assert abs(gap(dense) - gap(diag)) > 1e-4
    names = [a["name"] for a in dense.certificate["approximations"]]
    assert "pcm-full-cohsex" in names
    assert not any(
        a["name"] == "pcm-full-cohsex" for a in diag.certificate["approximations"]
    )


def test_full_self_energy_needs_the_state_specific_terms(system):
    mol, bs, aux = system
    with pytest.raises(ValueError, match="pcm_state_specific"):
        ferric.run_bse_tda(
            mol, bs, aux, solvent="water", pcm_full_self_energy=True, **KW
        )
