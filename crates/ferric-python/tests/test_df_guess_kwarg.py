"""The ``df_guess`` keyword of ``run_rhf`` and ``run_dft``.

It runs ``ferric_scf::ladder``'s DF pre-stage (Psi4's ``DF_SCF_GUESS``): the
SCF converged loosely with RI-J/RI-K on ``def2-universal-jkfit``, then the
exact four-centre SCF from that density. ``None`` runs it wherever the SCF
has a four-centre build to save and no starting point of its own (``DfGuessPlan::decide``, shared with the
CLI ``rhf`` ladder); ``False`` never runs; ``True`` where it cannot apply
raises ``ValueError`` naming why. ``result.df_guess`` reports the decision.
The Rust side of the rule is ``crates/ferric-scf/tests/df_guess_plan.rs``.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

TIGHT = {"energy_conv": 1e-10, "density_conv": 1e-8}
EXACT = {"df_j_aux": "", "df_k_aux": "", "eri": "direct"}
WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"


@pytest.fixture(scope="module")
def water():
    return ferric.Molecule.from_xyz_string(WATER)


@pytest.fixture(scope="module")
def dz():
    return ferric.BasisSet.bundled("cc-pvdz")


@pytest.fixture(scope="module")
def plain(water, dz):
    return ferric.run_rhf(water, dz, df_guess=False, **EXACT, **TIGHT)


def test_true_runs_the_pre_stage_at_the_same_energy_in_fewer_exact_builds(
    water, dz, plain
):
    on = ferric.run_rhf(water, dz, df_guess=True, **EXACT, **TIGHT)
    assert plain.converged and on.converged
    assert on.df_guess["ran"] and on.df_guess["df_iterations"] > 0
    assert on.df_guess["aux"] == "def2-universal-jkfit"
    assert not plain.df_guess["ran"]
    assert plain.df_guess["df_iterations"] == 0
    # Same fixed point to the convergence level; only the start differs.
    assert abs(on.energy - plain.energy) < 1e-9
    assert on.iterations < plain.iterations, (on.iterations, plain.iterations)


def test_unset_follows_the_default(water, dz, plain):
    unset = ferric.run_rhf(water, dz, **EXACT, **TIGHT)
    assert unset.df_guess["ran"] is True
    assert unset.df_guess["reason"] is None
    assert abs(unset.energy - plain.energy) < 1e-9


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"guess": "hcore"}, "core-Hamiltonian"),
        ({"guess_basis": "sto-3g"}, "secondary-basis"),
        ({"mom_after_iter": 3}, "MOM"),
        (
            {"df_j_aux": "def2-universal-jkfit", "df_k_aux": "def2-universal-jkfit"},
            "no four-centre",
        ),
        ({"fock_hook": lambda d: (0.0, np.zeros_like(d))}, "fock_hook"),
        # A hooked gradient run is blocked by its hook, not by the gradient.
        (
            {
                "fock_hook": lambda d: (0.0, np.zeros_like(d)),
                "fock_hook_grad": lambda d, mol: np.zeros((len(mol.symbols()), 3)),
                "with_gradient": True,
            },
            "fock_hook",
        ),
    ],
)
def test_each_gate_keeps_unset_off_and_refuses_true(water, dz, kwargs, needle):
    kw = {**EXACT, **TIGHT, **kwargs}
    r = ferric.run_rhf(water, dz, **kw)
    assert r.df_guess["ran"] is False
    assert needle in r.df_guess["reason"], r.df_guess
    with pytest.raises(ValueError, match=needle):
        ferric.run_rhf(water, dz, df_guess=True, **kw)


# A gradient is taken from the converged exact stage, so the pre-stage moves
# it only as far as it moves that stage's fixed point. Each run stops once its
# density step is below ``density_conv`` (tau), so each density lies within
# about tau of the fixed point and two runs within 2 tau of each other; the
# gradient is first order in the density with a coefficient below 1 Ha/bohr
# per unit element here (measured on this water/cc-pVDZ: max |g_on - g_off|
# = 2.3e-9 for RHF and 3.9e-9 for PBE0 at tau = 1e-8, 1.4e-7 for RHF at the
# default tau = 1e-6; slope 0.14-0.39). Bound: 2 tau.
GRADIENT_BOUND = 2 * TIGHT["density_conv"]


@pytest.mark.parametrize(
    "run, kw",
    [
        (ferric.run_rhf, {}),
        (ferric.run_dft, {"functional": "PBE0"}),
    ],
    ids=["run_rhf", "run_dft"],
)
def test_a_gradient_run_takes_the_pre_stage_at_the_same_gradient(water, dz, run, kw):
    kw = {**EXACT, **TIGHT, **kw}
    on = run(water, dz, with_gradient=True, **kw)
    off = run(water, dz, with_gradient=True, df_guess=False, **kw)
    assert on.df_guess["ran"] is True and on.df_guess["reason"] is None
    assert off.df_guess["ran"] is False
    diff = np.abs(np.asarray(on.gradient()) - np.asarray(off.gradient())).max()
    assert diff < GRADIENT_BOUND, diff
    # An explicit True is accepted with a gradient: it is the unset default.
    explicit = run(water, dz, with_gradient=True, df_guess=True, **kw)
    np.testing.assert_array_equal(explicit.gradient(), on.gradient())


def test_dm0_keeps_unset_off(water, dz, plain):
    r = ferric.run_rhf(water, dz, dm0=np.asarray(plain.density()), **EXACT, **TIGHT)
    assert r.df_guess["ran"] is False and "starting density" in r.df_guess["reason"]
    with pytest.raises(ValueError, match="starting density"):
        ferric.run_rhf(
            water, dz, dm0=np.asarray(plain.density()), df_guess=True, **EXACT, **TIGHT
        )


def test_symmetry_refuses_true(water, dz):
    with pytest.raises(ValueError, match="symmetry"):
        ferric.run_rhf(water, dz, symmetry=True, df_guess=True, **EXACT, **TIGHT)


def test_run_dft_hybrid_exact_k(water, dz):
    kw = {"functional": "PBE0", **EXACT, **TIGHT}
    off = ferric.run_dft(water, dz, df_guess=False, **kw)
    on = ferric.run_dft(water, dz, df_guess=True, **kw)
    assert on.df_guess["ran"] and not off.df_guess["ran"]
    assert abs(on.energy - off.energy) < 1e-9
    assert on.iterations < off.iterations, (on.iterations, off.iterations)


def test_run_dft_default_fits_jk_so_unset_stays_off(water, dz):
    r = ferric.run_dft(water, dz, functional="PBE0", **TIGHT)
    assert r.df_guess["ran"] is False and "no four-centre" in r.df_guess["reason"]
    with pytest.raises(ValueError, match="no four-centre"):
        ferric.run_dft(water, dz, functional="PBE0", df_guess=True, **TIGHT)


# The correlated drivers that solve their own closed-shell reference decide the
# pre-stage by the same rule with ``df_guess`` unset
# (``PreparedSystem::reference_df_guess``), so their reference IS ``run_rhf``'s
# default solve, bit for bit, ``with_gradient=True`` included: the gradient is
# taken from the converged solve, as ``run_rhf(with_gradient=True)``'s is.
@pytest.fixture(scope="module")
def dz_ri():
    return ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.fixture(scope="module")
def default_rhf(water, dz):
    r = ferric.run_rhf(water, dz)
    assert r.df_guess["ran"], r.df_guess
    return r


def test_correlated_driver_reference_is_run_rhf_default(water, dz, dz_ri, default_rhf):
    mp2 = ferric.run_rimp2(water, dz, dz_ri)
    assert mp2.rhf_energy == default_rhf.energy


def test_gradient_driver_reference_runs_the_pre_stage(water, dz, dz_ri, default_rhf):
    # run_rimp2 takes no df_guess keyword, so its gradient without the
    # pre-stage is not reachable here; its reference is run_rhf's default solve
    # bit for bit, whose gradient the test above bounds against df_guess=False.
    mp2 = ferric.run_rimp2(water, dz, dz_ri, with_gradient=True)
    assert mp2.rhf_energy == default_rhf.energy
    assert mp2.gradient() is not None
