"""``frozen_core=`` of ``run_bse_tda`` and ``run_bse_full``: it runs, ``eps_qp`` starts at the
first active orbital, and a frozen core on a Kohn-Sham reference is refused before the SCF.
The numbers are compared with an independent reference in
``crates/ferric-gw/tests/validation_bse_full.rs``."""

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
def test_a_frozen_core_on_a_kohn_sham_reference_is_refused(system, fn):
    mol, bs, aux = system
    with pytest.raises(ferric.UnsupportedError, match="Kohn-Sham reference"):
        getattr(ferric, fn)(mol, bs, aux, xc="pbe0", frozen_core=1)
