"""``frozen_core=`` of ``run_bse_tda``, ``run_bse_full`` and ``run_gw``: ``eps_qp`` starts at
the first active orbital, and the core stays in the exchange self-energy, so that freezing it
hardly moves anything on a Kohn-Sham reference either. The numbers are compared with
independent references in ``validation_bse_full.rs``, ``validation_bse_ks.rs`` and
``validation_gw.rs`` (``crates/ferric-gw/tests``)."""

import ferric
import numpy as np
import pytest

WATER = (
    "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n"
)
SETTINGS = {"n_quad": 16, "trunc_thresh": 0.0}


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return (
        mol,
        ferric.BasisSet.bundled("6-31g"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_eps_qp_starts_at_the_first_active_orbital(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    every = run(mol, bs, aux, **SETTINGS)
    fc = run(mol, bs, aux, frozen_core="auto", **SETTINGS)
    assert (every.nocc, fc.nocc) == (5, 4)
    assert fc.nvir == every.nvir
    assert len(fc.eps_qp) == len(every.eps_qp) - 1
    names = [a["name"] for a in fc.certificate["approximations"]]
    assert "frozen-core" in names

    # HOMO and LUMO by absolute orbital from GW itself.
    gw = ferric.run_gw(
        mol,
        bs,
        aux,
        qp_mos=(4, 6),
        qp_continuation="pade",
        frozen_core=1,
        **SETTINGS,
    )
    np.testing.assert_allclose(
        fc.eps_qp[fc.nocc - 1 : fc.nocc + 1], gw.eps_qp, atol=1e-8, rtol=0
    )
    # The core moves the lowest root by about 1e-4 Ha.
    assert 1e-6 < abs(fc.omega[0] - every.omega[0]) < 1e-3


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_a_frozen_core_barely_moves_the_bse_on_pbe(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    every = run(mol, bs, aux, xc="pbe", **SETTINGS)
    fc = run(mol, bs, aux, xc="pbe", frozen_core=1, **SETTINGS)
    # Without the core in Sigma_x the gap would close by about 0.013 Ha.
    assert 1e-6 < abs(fc.omega[0] - every.omega[0]) < 2e-3


@pytest.mark.parametrize("method", ["g0w0", "cohsex"])
def test_sigma_x_keeps_the_frozen_core(system, method):
    mol, bs, aux = system
    every, fc = (
        ferric.run_gw(
            mol,
            bs,
            aux,
            xc="pbe",
            method=method,
            qp_mos=(4, 6),
            qp_continuation="pade",
            frozen_core=n,
            **SETTINGS,
        )
        for n in (0, 1)
    )
    np.testing.assert_allclose(fc.sigma_x, every.sigma_x, atol=1e-8, rtol=0)
    # The exchange with the O 1s is 0.03 Ha on the HOMO; the core moves W and
    # Sigma_c by less than 3e-3 Ha.
    assert np.max(np.abs(fc.eps_qp - every.eps_qp)) < 5e-3
