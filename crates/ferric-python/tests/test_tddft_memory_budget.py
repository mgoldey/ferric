"""run_tddft(memory_budget_gb=) and TddftResult.memory_*.

The refusal-before-allocation property is measured in
crates/ferric-tddft/tests/tddft_memory_budget_hwm.rs; this file pins the
binding: the kwarg reaches the plan, a budget below the requirement raises
before the roots exist, a generous budget changes nothing bit for bit, and the
reported peak is consistent with the breakdown and the certificate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    return mol, ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.mark.parametrize("solver", ["dense", "davidson"])
def test_a_budget_below_the_requirement_is_refused(system, solver):
    mol, bs, aux = system
    # Half the response's declared peak: the reference SCF, which shares the
    # budget, still runs there (it takes its smaller tiers), so the refusal is
    # the response plan's.
    peak_gb = ferric.run_tddft(
        mol, bs, aux, n_roots=3, solver=solver
    ).memory_projected_peak_gb
    budget_gib = 0.5 * peak_gb * 1e9 / 1024**3
    with pytest.raises(ferric.MemoryBudgetError) as excinfo:
        ferric.run_tddft(
            mol, bs, aux, n_roots=3, solver=solver, memory_budget_gb=budget_gib
        )
    msg = str(excinfo.value)
    # The breakdown is the point: which method, which ceiling, which term.
    assert "TDDFT/TDA" in msg
    assert "budget is" in msg
    assert "memory plan" in msg
    assert "B(P|ia) [b_ov]" in msg


@pytest.mark.parametrize("solver", ["dense", "davidson"])
def test_a_generous_budget_changes_nothing(system, solver):
    mol, bs, aux = system
    kw = dict(n_roots=3, solver=solver, functional="B3LYP")
    free = ferric.run_tddft(mol, bs, aux, **kw)
    held = ferric.run_tddft(mol, bs, aux, memory_budget_gb=8.0, **kw)
    assert np.array_equal(free.excitation_energies, held.excitation_energies)
    assert np.array_equal(free.oscillator_strengths, held.oscillator_strengths)
    assert np.array_equal(free.transition_dipoles, held.transition_dipoles)
    # Same shapes, so the same declared peak; only the ceiling differs.
    assert free.memory_projected_peak_gb == held.memory_projected_peak_gb
    assert not free.memory_budget_explicit
    assert held.memory_budget_explicit
    # memory_budget_gb is GiB in, and the report prints GB (10^9 B). The
    # integrals of the reference SCF do not count against the response.
    assert held.memory_budget_gb == pytest.approx(8 * 1024**3 / 1e9, rel=1e-12)
    assert free.memory_budget_gb > held.memory_budget_gb or free.memory_budget_gb > 1.0


def test_the_response_does_not_plan_beside_the_reference_integrals(system):
    """At a budget the response fits but the response and the in-core integrals
    of the reference do not, twice on the same molecule object."""
    mol, bs, aux = system
    kw = dict(n_roots=3, solver="dense")
    free = ferric.run_tddft(mol, bs, aux, **kw)
    n = 22  # H2CO / 6-31G
    pairs = n * (n + 1) // 2
    integrals = 8 * pairs * (pairs + 1) // 2
    peak = free.memory_projected_peak_gb * 1e9
    budget = peak + integrals / 2
    assert integrals < budget / 4, "vacuous: the reference would not keep them"
    for _ in range(2):
        held = ferric.run_tddft(mol, bs, aux, memory_budget_gb=budget / 1024**3, **kw)
        assert np.array_equal(free.excitation_energies, held.excitation_energies)
        assert held.memory_budget_gb * 1e9 == pytest.approx(budget, abs=2)


def test_the_report_and_the_certificate_agree(system):
    mol, bs, aux = system
    r = ferric.run_tddft(
        mol, bs, aux, functional="B3LYP", n_roots=3, memory_budget_gb=8.0
    )
    assert 0.0 < r.memory_projected_peak_gb < r.memory_budget_gb
    head = r.memory_plan.splitlines()[0]
    assert "memory plan [TDDFT/TDA]" in head
    assert f"{r.memory_projected_peak_gb:.3f} GB" in head
    entry = [a for a in r.certificate["approximations"] if a.get("name") == "memory"]
    assert len(entry) == 1
    detail = entry[0]["detail"]
    assert "declared peak" in detail and "caller budget" in detail
    assert "excludes the reference SCF" in detail


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reads VmHWM from /proc/self/status, which only Linux has",
)
def test_the_declared_peak_is_a_lower_bound_on_the_process_peak(system):
    """The number is the plan's own reservations, not a predicted process peak.

    Measured here rather than asserted from the docs: the resident high-water
    mark of this process after one run already exceeds what the run declared,
    because the reference SCF, the integral engine and the Python interpreter
    are not in the plan.
    """
    mol, bs, aux = system
    r = ferric.run_tddft(
        mol, bs, aux, functional="B3LYP", n_roots=3, memory_budget_gb=8.0
    )
    hwm_kb = next(
        int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    assert hwm_kb * 1024 / 1e9 > r.memory_projected_peak_gb
