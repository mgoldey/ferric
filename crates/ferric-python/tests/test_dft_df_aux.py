"""`run_dft` builds J and K exactly unless `df_j_aux` / `df_k_aux` name a fit.

MEASURED RI-J error at PBE/STO-3G: water 0.28, benzene 1.16, and a 71-atom drug
molecule 9.5 kcal/mol. A caller comparing ferric against an exact-Coulomb
reference (ORCA `NORI`, PySCF without `density_fit()`) must not meet that error
by default.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

WATER = str(
    Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
)
HARTREE_TO_KCAL = 627.5095
JK = "def2-universal-jkfit"


@pytest.fixture(scope="module")
def setup():
    return ferric.Molecule.from_xyz(WATER), ferric.BasisSet.bundled("sto-3g")


@pytest.mark.parametrize("xc", ["PBE", "B3LYP", "wB97X-V"])
def test_the_default_is_exact(setup, xc):
    mol, bs = setup
    default = ferric.run_dft(mol, bs, xc)
    exact = ferric.run_dft(mol, bs, xc, df_j_aux="", df_k_aux="")
    assert default.total_energy == exact.total_energy
    names = {a["name"] for a in default.certificate["approximations"]}
    assert not names & {"ri-j", "ri-k"}, names


def test_naming_a_fit_changes_the_energy(setup):
    mol, bs = setup
    rij = ferric.run_dft(mol, bs, "PBE", df_j_aux=JK).total_energy
    exact = ferric.run_dft(mol, bs, "PBE").total_energy
    err = (rij - exact) * HARTREE_TO_KCAL
    assert abs(err) > 0.05, (
        f"RI-J and exact J differ by only {err:.4f} kcal/mol: the fit did not "
        "reach the SCF"
    )
    # Water's RI-J error is ~0.28 kcal/mol; a wildly different value means
    # something other than density fitting changed.
    assert abs(err) < 2.0, f"implausible RI-J error {err:.3f} kcal/mol"


@pytest.mark.parametrize("spelling", ["", "none", "off", "exact", "conventional"])
def test_every_opt_out_spelling_agrees(setup, spelling):
    mol, bs = setup
    ref = ferric.run_dft(mol, bs, "PBE", df_j_aux="").total_energy
    assert ferric.run_dft(mol, bs, "PBE", df_j_aux=spelling).total_energy == ref


def test_exact_J_moves_TOWARD_an_independent_reference(setup):
    """The point of the default: it agrees better, it does not just differ.

    PySCF conventional-J PBE/STO-3G on this geometry is -75.225640 Ha. Exact J
    must land closer to that than RI-J does.
    """
    mol, bs = setup
    reference = -75.225640
    rij = ferric.run_dft(mol, bs, "PBE", df_j_aux=JK).total_energy
    exact = ferric.run_dft(mol, bs, "PBE").total_energy
    assert abs(exact - reference) < abs(rij - reference), (
        f"exact J ({exact:.6f}) is not closer to PySCF ({reference}) than "
        f"RI-J ({rij:.6f})"
    )


def test_RSH_honours_each_fit_on_its_own(setup):
    """J and the two ranges of K are fitted only where named."""
    mol, bs = setup
    e = {
        name: ferric.run_dft(mol, bs, "wB97X-V", **kw).total_energy
        for name, kw in {
            "exact": {},
            "j": {"df_j_aux": JK},
            "k": {"df_k_aux": JK},
            "jk": {"df_j_aux": JK, "df_k_aux": JK},
        }.items()
    }
    assert len(set(e.values())) == 4, e
    for name in ("j", "k", "jk"):
        assert abs(e[name] - e["exact"]) * HARTREE_TO_KCAL < 2.0, (name, e)


def test_a_global_hybrid_honours_a_named_ri_k_set(setup):
    """PBE builds no K, so without this case a regression that ignored
    `df_k_aux` for a global hybrid would pass."""
    mol, bs = setup
    ri_k = ferric.run_dft(mol, bs, "B3LYP", df_k_aux=JK).total_energy
    exact_k = ferric.run_dft(mol, bs, "B3LYP").total_energy
    err = (ri_k - exact_k) * HARTREE_TO_KCAL
    assert abs(err) > 1e-4, "df_k_aux did not reach the B3LYP K build"
    assert abs(err) < 2.0, f"implausible RI-K error {err:.3f} kcal/mol"
