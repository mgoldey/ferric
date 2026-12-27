"""Integral-direct local MP2 under a small memory budget: it completes at the least
budgets the route with one fit per pair completed at, with the energy of an ample
one, and makes each local fit once.
"""

import pathlib

import pytest

ferric = pytest.importorskip("ferric")

MOLECULES = pathlib.Path(__file__).resolve().parents[3] / "testdata" / "molecules"

# (carbons, eps, least budget of that route in MB, by bisection within 2 %)
LEAST = [
    (4, 0.0, 4.981),
    (4, 1e-3, 4.522),
    (4, 1e-2, 3.736),
    (6, 0.0, 14.680),
    (6, 1e-3, 10.486),
    (6, 1e-2, 9.175),
]


def run(carbons, eps, budget_gb):
    mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{carbons}.xyz"))
    return ferric.run_rimp2(
        mol,
        ferric.BasisSet.bundled("6-31g"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
        frozen_core=carbons,
        local="amplitude-threshold",
        eps=eps,
        integral_direct=True,
        aux_radius=10.0,
        virt_radius=8.0,
        ao_tail=1e-3,
        memory_budget_gb=budget_gb,
    )


@pytest.mark.parametrize("carbons, eps, megabytes", LEAST)
def test_completes_at_the_least_budget_with_each_fit_made_once(carbons, eps, megabytes):
    ample = run(carbons, eps, 1.0)
    tight = run(carbons, eps, megabytes * 1e6 / 2**30)
    assert abs(tight.mp2_corr - ample.mp2_corr) < 1e-11
    # CnH2n+2 has 3n + 1 valence pairs of electrons
    for result in (ample, tight):
        fit = result.local["pair_fit"]
        assert fit["n_fit_solves"] == 3 * carbons + 1
        assert fit["fits_kept"] is True
    counts = [r.local["pair_products_at_once"] for r in (ample, tight)]
    assert counts[0] >= counts[1] >= 1
