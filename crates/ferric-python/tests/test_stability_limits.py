"""The limits of the stability eigensolves: `stability_max_iter` and
`stability_max_subspace` of the SCF drivers, `casscf_stability_max_*` of CASSCF.

Two iterations on at most 8 vectors cannot settle the 40-dimensional singlet
Hessian of water / 6-31G, so such limits must reach the solver (the check says
it was extended, and is INDETERMINATE); the defaults settle it.
"""

import pytest

ferric = pytest.importorskip("ferric")

H2O = (
    "3\n\nO 0.000000 0.000000 0.117790\n"
    "H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n"
)
NAMES = ("stability_max_iter", "stability_max_subspace")
SHORT = {"stability_max_iter": 1, "stability_max_subspace": 4}


def water():
    return ferric.Molecule.from_xyz_string(H2O), ferric.BasisSet.bundled("6-31g")


def scf_runs():
    mol, bs = water()
    return {
        "run_rhf": lambda **kw: ferric.run_rhf(mol, bs, **kw),
        "run_uhf": lambda **kw: ferric.run_uhf(mol, bs, **kw),
        "run_dft": lambda **kw: ferric.run_dft(mol, bs, "pbe", **kw),
        "run_uks": lambda **kw: ferric.run_uks(mol, bs, "pbe", **kw),
    }


@pytest.mark.parametrize("name", ["run_rhf", "run_uhf", "run_dft", "run_uks"])
def test_scf_limits_reach_the_eigensolve(name, capfd):
    run = scf_runs()[name]
    run(stability_descent=True)
    assert "INDETERMINATE" not in capfd.readouterr().err
    run(stability_descent=True, **SHORT)
    err = capfd.readouterr().err
    assert "INDETERMINATE" in err
    assert "extended once, to 2 iterations with a subspace of 8" in err
    for key in NAMES:
        assert f"[scf] {key}" in err and f"{key}=" in err


@pytest.mark.parametrize("name", ["run_rhf", "run_uhf", "run_dft", "run_uks"])
def test_scf_limits_are_checked(name):
    run = scf_runs()[name]
    for key, low in zip(NAMES, (0, 3)):
        with pytest.raises(ValueError, match=f"{key} must be at least"):
            run(stability_descent=True, **{key: low})
        with pytest.raises(ValueError, match="does not run"):
            run(**{key: 50})


def test_cdft_limits_follow_its_own_descent_switch():
    mol, bs = water()
    cons = [ferric.CdftConstraint([0], 8.5)]
    with pytest.raises(ValueError, match="does not run"):
        ferric.run_cdft(mol, bs, cons, stability_descent=False, stability_max_iter=50)
    with pytest.raises(ValueError, match="stability_max_iter must be at least 1"):
        ferric.run_cdft(mol, bs, cons, stability_max_iter=0)


def test_casscf_limits():
    mol, bs = water()

    def run(**kw):
        return ferric.run_casscf(mol, bs, 4, (2, 2), **kw)

    short = run(
        casscf_stability="check",
        casscf_stability_max_iter=1,
        casscf_stability_max_subspace=4,
    )
    assert short.stability_verdict == "INDETERMINATE (eigensolver not converged)"
    with pytest.raises(
        ValueError, match="casscf_stability_max_iter must be at least 1"
    ):
        run(casscf_stability_max_iter=0)
    with pytest.raises(ValueError, match="does not run"):
        run(casscf_stability="off", casscf_stability_max_iter=50)
    with pytest.raises(ValueError, match="does not run"):
        ferric.run_nevpt2(
            mol, bs, 4, (2, 2), reference="casci", casscf_stability_max_subspace=50
        )
