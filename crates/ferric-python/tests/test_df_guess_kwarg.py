"""The ``df_guess`` keyword of ``run_rhf`` and ``run_dft``, and its
``scf_df_guess`` twin on the correlated drivers' reference SCF.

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


def test_run_dft_unset_runs_unless_jk_are_fitted(water, dz):
    r = ferric.run_dft(water, dz, functional="PBE0", **TIGHT)
    assert r.df_guess["ran"] is True and r.df_guess["reason"] is None
    fit = {"df_j_aux": "def2-universal-jkfit", "df_k_aux": "def2-universal-jkfit"}
    r = ferric.run_dft(water, dz, functional="PBE0", **fit, **TIGHT)
    assert r.df_guess["ran"] is False and "no four-centre" in r.df_guess["reason"]
    with pytest.raises(ValueError, match="no four-centre"):
        ferric.run_dft(water, dz, functional="PBE0", df_guess=True, **fit, **TIGHT)


# The correlated drivers that solve their own closed-shell reference take
# ``scf_df_guess`` (the ``scf_`` prefix of their other reference-SCF options),
# run_rhf's ``df_guess`` rule on that reference (``crate::scf::reference_plan``):
# unset, their reference IS ``run_rhf``'s default solve, bit for bit; False is
# ``run_rhf(df_guess=False)``'s; True where a blocker applies raises the shared
# ``ValueError``. ``with_gradient=True`` follows the same rule.
@pytest.fixture(scope="module")
def dz_ri():
    return ferric.BasisSet.bundled("cc-pvdz-ri")


# The default density threshold of a correlated energy's reference SCF.
CORRELATED = {"density_conv": 1e-8}


@pytest.fixture(scope="module")
def default_rhf(water, dz):
    r = ferric.run_rhf(water, dz, **CORRELATED)
    assert r.df_guess["ran"], r.df_guess
    return r


NH2 = ferric.Molecule.from_xyz_string(
    "3\nNH2\nN 0 0 0.15\nH 0 0.80 -0.40\nH 0 -0.80 -0.40\n", multiplicity=2
)


@pytest.fixture(scope="module")
def plain_rhf(water, dz):
    return ferric.run_rhf(water, dz, df_guess=False, **CORRELATED)


def _rimp2(mol, bs, aux, **kw):
    return ferric.run_rimp2(mol, bs, aux, **kw).rhf_energy


def _eom_ccsd(mol, bs, aux, **kw):
    return ferric.run_eom_ccsd(mol, bs, aux, n_roots=1, **kw).rhf_energy


def _cc2(mol, bs, aux, **kw):
    return ferric.run_cc2(mol, bs, aux, **kw).rhf_energy


def _adc2(mol, bs, aux, **kw):
    return ferric.run_adc2(mol, bs, aux, n_roots=1, **kw).rhf_energy


def _adc3(mol, bs, aux, **kw):
    return ferric.run_adc3(mol, bs, aux, n_roots=1, **kw).rhf_energy


def _pdep(mol, bs, aux, **kw):
    return ferric.run_pdep_rpa(mol, bs, aux, n_quad=4, **kw).rhf_energy


def _gw(mol, bs, aux, **kw):
    return ferric.run_gw(mol, bs, aux, qp_mos=(4, 5), **kw).ref_energy


# (driver, a blocker of the pre-stage for that driver, the reason it names)
DRIVERS = [
    (_rimp2, {"scf_jk": "rijk"}, "no four-centre"),
    (_eom_ccsd, {"mol": "nh2"}, "closed-shell solve only"),
    (_cc2, {"mol": "nh2"}, "closed-shell solve only"),
    (_adc2, {"mol": "nh2"}, "closed-shell solve only"),
    (_adc3, {"mol": "nh2"}, "closed-shell solve only"),
    (
        _pdep,
        {"df_j_aux": "def2-universal-jkfit", "df_k_aux": "def2-universal-jkfit"},
        "no four-centre",
    ),
    (
        _gw,
        {
            "xc": "PBE",
            "df_j_aux": "def2-universal-jkfit",
            "df_k_aux": "def2-universal-jkfit",
        },
        "no four-centre",
    ),
]
IDS = [
    "run_rimp2",
    "run_eom_ccsd",
    "run_cc2",
    "run_adc2",
    "run_adc3",
    "run_pdep_rpa",
    "run_gw",
]


@pytest.mark.parametrize("run, blocker, needle", DRIVERS, ids=IDS)
def test_correlated_scf_df_guess_is_run_rhf_df_guess(
    water, dz, dz_ri, default_rhf, plain_rhf, run, blocker, needle
):
    assert run(water, dz, dz_ri) == default_rhf.energy
    assert run(water, dz, dz_ri, scf_df_guess=False) == plain_rhf.energy
    assert run(water, dz, dz_ri, scf_df_guess=True) == default_rhf.energy
    kw = dict(blocker)
    mol = NH2 if kw.pop("mol", None) == "nh2" else water
    with pytest.raises(
        ValueError, match=f"df_guess = true does not apply here: .*{needle}"
    ):
        run(mol, dz, dz_ri, scf_df_guess=True, **kw)


def test_tddft_scf_df_guess(water, dz, dz_ri):
    # TddftResult carries no SCF energy: the excitation energies stand in.
    # Unset and True are the same solve; False starts elsewhere and lands on
    # the same fixed point: the excitation energies are first order in the
    # reference density, so they differ by at most 2 * density_conv (default
    # 1e-8), the bound of GRADIENT_BOUND's derivation.
    def omegas(**kw):
        r = ferric.run_tddft(water, dz, dz_ri, n_roots=2, **kw)
        return np.asarray(r.excitation_energies)

    on = omegas()
    np.testing.assert_array_equal(omegas(scf_df_guess=True), on)
    assert np.abs(omegas(scf_df_guess=False) - on).max() < 2e-8
    omegas(functional="PBE", scf_df_guess=True)
    with pytest.raises(ValueError, match="closed-shell solve only"):
        omegas(reference="unrestricted", scf_df_guess=True)


def test_correlated_scf_df_guess_true_refuses_an_open_shell(dz, dz_ri):
    # run_ccsd solves UHF for an open shell: there is no pre-stage to require.
    with pytest.raises(ValueError, match="closed-shell solve only"):
        ferric.run_ccsd(NH2, dz, dz_ri, scf_df_guess=True)


def test_rimp2_gradient_takes_the_pre_stage_at_the_same_gradient(water, dz, dz_ri):
    kw = {
        "scf_energy_conv": TIGHT["energy_conv"],
        "scf_density_conv": TIGHT["density_conv"],
    }
    on = ferric.run_rimp2(water, dz, dz_ri, with_gradient=True, **kw)
    off = ferric.run_rimp2(
        water, dz, dz_ri, with_gradient=True, scf_df_guess=False, **kw
    )
    diff = np.abs(np.asarray(on.gradient()) - np.asarray(off.gradient())).max()
    # The bound of the SCF gradient test above: the MP2 gradient is first order
    # in the reference density as well (measured: see GRADIENT_BOUND's comment).
    assert diff < GRADIENT_BOUND, diff
