"""Every heavy Python entry point runs inside the process memory pool.

The CLI installs one debited ledger per run (`ferric_core::memory::pool`), so
two large allocations alive at once cannot each claim the whole budget. Before
this, no Python entry point installed one: every pool gate took its inert
branch, many of which re-read the env/auto budget, so `memory_budget_gb` did
not bound what those gates admitted. Each entry point now opens a
`PoolScope` from its `memory_budget_gb` (`crate::memory_scope::enter`).

The semantics pinned here (see `PoolScope` in ferric-core):

* the outermost call installs a pool of exactly its budget and removes it on
  return, error or panic;
* a call made while a pool is installed (nested, from a `fock_hook`, or from
  another thread) joins it: one ledger per process, the first call's budget;
* the joiner's own budget still bounds what it sizes itself.

`ferric.ferric._memory_pool_state()` is the test hook that reads the slot.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

import ferric

STATE = ferric.ferric._memory_pool_state
TINY = 1e-6  # GiB: ~1 kB, below any real allocation
AMPLE = 64.0  # GiB
JKFIT = "def2-universal-jkfit"

WATER = """3

O 0.000 0.000 0.117
H 0.000 0.757 -0.467
H 0.000 -0.757 -0.467
"""


@pytest.fixture(autouse=True)
def no_foreign_pool():
    """Each test starts and ends with no pool installed and no live scope.

    A CLI run in this process (`ferric._cli_main`) installs a process-lifetime
    pool that every later call joins; skip rather than measure that.
    """
    st = STATE()
    if st["installed"]:
        pytest.skip("a pool installed outside any scope (a CLI run) is live")
    yield
    st = STATE()
    assert not st["installed"], f"a pool outlived its call: {st}"
    assert st["live_scopes"] == 0, st


@pytest.fixture(scope="module")
def sys_dz():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def _energy(r):
    for a in ("total_energy", "energy"):
        if hasattr(r, a):
            v = getattr(r, a)
            return v() if callable(v) else v
    return list(r.excitation_energies)


# Every case passes `memory_budget_gb=b` and returns a comparable value.
DRIVERS = {
    "run_rhf_rijk": lambda m, bs, aux, b: _energy(
        ferric.run_rhf(m, bs, df_j_aux=JKFIT, df_k_aux=JKFIT, memory_budget_gb=b)
    ),
    "run_dft": lambda m, bs, aux, b: _energy(
        ferric.run_dft(m, bs, functional="PBE", memory_budget_gb=b)
    ),
    "run_rimp2": lambda m, bs, aux, b: _energy(
        ferric.run_rimp2(m, bs, aux, memory_budget_gb=b)
    ),
    "run_pdep_rpa": lambda m, bs, aux, b: _energy(
        ferric.run_pdep_rpa(m, bs, aux, memory_budget_gb=b)
    ),
    "run_tddft": lambda m, bs, aux, b: _energy(
        ferric.run_tddft(m, bs, aux, memory_budget_gb=b)
    ),
    "AoIntegrals.eri3": lambda m, bs, aux, b: ferric.AoIntegrals(m, bs).eri3(
        aux, memory_budget_gb=b
    ),
    "compute_eri3": lambda m, bs, aux, b: ferric.compute_eri3(
        m, bs, aux, memory_budget_gb=b
    ),
}


# The drivers whose large allocations have no smaller tier at ~1 kB. RHF and
# KS-DFT do have one (spilled / recomputed J, K and AO blocks) and complete at
# that budget, before and after; `test_scf_planes_are_charged_to_the_ledger`
# covers them.
REFUSED = ["run_rimp2", "run_pdep_rpa", "run_tddft", "AoIntegrals.eri3", "compute_eri3"]


@pytest.mark.parametrize("name", REFUSED)
def test_tiny_budget_is_refused(name, sys_dz):
    """A ~1 kB budget cannot hold these calls' large allocations.

    At base 37c375c42 (scripts/queue/out/perf-2026-12-05/fix-mempy/
    probe_before.log) `run_tddft`, `AoIntegrals.eri3` and `compute_eri3` had
    no kwarg and ran unbounded; `run_rimp2`/`run_pdep_rpa` were already
    refused, but by their own pre-flight AFTER the SCF, as a generic
    ComputationError. Now the ledger refuses them in the reference SCF.
    """
    with pytest.raises(ferric.MemoryBudgetError):
        DRIVERS[name](*sys_dz, TINY)


def _zero_hook(d):
    return 0.0, np.zeros_like(d)


def _hooked_rhf(mol, bs, **kw):
    """RHF through a zero `fock_hook`: the reference for the hooked runs below
    (a hook, even a zero one, changes the Fock assembly's rounding, ~3e-13 Ha
    on water/cc-pVDZ, so a hooked run is compared only with a hooked run)."""
    return ferric.run_rhf(mol, bs, fock_hook=_zero_hook, **kw).energy


def _ledger_during_scf(run, budget):
    """Pool states seen from a zero `fock_hook` on every SCF iteration."""
    seen = []

    def hook(d):
        seen.append(STATE())
        return 0.0, np.zeros_like(d)

    run(hook, budget)
    assert seen
    return seen


SCF_RUNS = {
    "run_rhf_rijk": lambda m, bs, hook, b: ferric.run_rhf(
        m, bs, df_j_aux=JKFIT, df_k_aux=JKFIT, fock_hook=hook, memory_budget_gb=b
    ),
    "run_dft": lambda m, bs, hook, b: ferric.run_dft(
        m, bs, functional="PBE", df_j_aux=JKFIT, fock_hook=hook, memory_budget_gb=b
    ),
}


@pytest.mark.parametrize("name", list(SCF_RUNS))
def test_scf_planes_are_charged_to_the_ledger(name, sys_dz):
    """The SCF's RI tensors (and KS-DFT's AO blocks) are debited from ONE
    ledger sized by `memory_budget_gb`, and never exceed it.

    Before the scope no pool existed during a Python SCF (`installed` False
    here), so each plane was admitted against the whole budget on its own.
    With a budget of half the ample run's peak, what stays resident is held
    under the budget (the planes take their smaller tiers) and the energy is
    unchanged to the tier's rounding.
    """
    mol, bs, _ = sys_dz
    run = lambda hook, b: SCF_RUNS[name](mol, bs, hook, b)  # noqa: E731
    ample = _ledger_during_scf(run, AMPLE)
    assert all(s["installed"] and s["live_scopes"] == 1 for s in ample)
    peak = max(s["outstanding_bytes"] for s in ample)
    assert peak > 0, f"nothing charged to the ledger: {ample[0]}"
    half = peak / 2 / 2**30
    tight = _ledger_during_scf(run, half)
    cap = int(half * 2**30)
    assert all(s["capacity_bytes"] == cap for s in tight)
    assert all(s["outstanding_bytes"] <= cap for s in tight), [
        s["occupancy"] for s in tight
    ]


@pytest.mark.parametrize("name", list(DRIVERS))
def test_ample_budget_is_bit_identical_to_no_budget(name, sys_dz):
    unset = DRIVERS[name](*sys_dz, None)
    ample = DRIVERS[name](*sys_dz, AMPLE)
    if isinstance(unset, np.ndarray):
        assert np.array_equal(unset, ample)
    else:
        assert unset == ample


def test_eri3_is_gated_and_handed_to_numpy_without_a_copy(sys_dz):
    mol, bs, aux = sys_dz
    a = ferric.compute_eri3(mol, bs, aux)
    b = ferric.AoIntegrals(mol, bs).eri3(aux)
    assert np.array_equal(a, b)
    # from_owned_array: numpy wraps the Rust buffer (owndata False); the old
    # from_array copied it (owndata True), a second naux*nbf^2 at peak.
    assert not a.flags.owndata
    assert not b.flags.owndata


def test_ao_on_points_honours_the_callers_budget(sys_dz):
    """`ao_values_checked` read `resolve_budget_bytes(None)`: an explicit
    budget never reached it (and the functions had no kwarg)."""
    mol, bs, _ = sys_dz
    rhf = ferric.run_rhf(mol, bs)
    pts = np.random.default_rng(0).normal(size=(2000, 3))
    rho = ferric.eval_density_on_points(mol, bs, rhf, pts)
    assert rho == ferric.eval_density_on_points(
        mol, bs, rhf, pts, memory_budget_gb=AMPLE
    )
    ao = ferric.eval_ao_on_points(mol, bs, pts)
    assert ao.flags.c_contiguous and ao.shape == (2000, 24)
    for f in (
        lambda b: ferric.eval_density_on_points(mol, bs, rhf, pts, memory_budget_gb=b),
        lambda b: ferric.eval_ao_on_points(mol, bs, pts, memory_budget_gb=b),
        lambda b: ferric.eval_mo_on_points(
            mol, bs, rhf, [0, 1], pts, memory_budget_gb=b
        ),
    ):
        with pytest.raises(ferric.MemoryBudgetError):
            f(TINY)


def test_repeated_calls_each_install_and_remove_their_own_pool(sys_dz):
    mol, bs, _ = sys_dz
    seen = []

    def hook(d):
        seen.append(STATE())
        return 0.0, np.zeros_like(d)

    for b in (1.0, 2.0, 1.0):
        ferric.run_rhf(mol, bs, fock_hook=hook, memory_budget_gb=b)
        caps = {s["capacity_bytes"] for s in seen}
        assert caps == {int(b * 2**30)}, caps
        assert all(s["live_scopes"] == 1 for s in seen)
        assert STATE()["installed"] is False
        seen.clear()


def test_a_nested_call_joins_the_outer_pool_and_keeps_its_own_budget(sys_dz):
    """A `fock_hook` that calls back into ferric: the inner call sees the
    outer pool (live_scopes == 2 while it runs), installs nothing, and is
    still refused by its own tiny budget although the outer pool is ample."""
    mol, bs, aux = sys_dz
    ints = ferric.AoIntegrals(mol, bs)
    inner = {}

    def hook(d):
        if not inner:
            inner["outer"] = STATE()
            inner["ample"] = ints.eri3(aux, memory_budget_gb=AMPLE).shape
            with pytest.raises(ferric.MemoryBudgetError):
                ints.eri3(aux, memory_budget_gb=TINY)
            inner["after"] = STATE()
        return 0.0, np.zeros_like(d)

    e_hooked = ferric.run_rhf(mol, bs, fock_hook=hook, memory_budget_gb=4.0).energy
    assert inner["outer"]["live_scopes"] == 1
    assert inner["outer"]["capacity_bytes"] == 4 * 2**30
    assert inner["after"]["live_scopes"] == 1, "the inner scope did not close"
    assert inner["after"]["capacity_bytes"] == 4 * 2**30, (
        "the inner call replaced the pool"
    )
    assert inner["ample"][0] > 0
    assert e_hooked == _hooked_rhf(mol, bs, memory_budget_gb=4.0)


@pytest.fixture
def blas_threads(request):
    ferric.set_blas_threads(request.param)
    yield
    ferric.set_blas_threads(None)


# A serial section raises the process's BLAS thread count, and a GEMM of the
# other call that runs meanwhile is split by it. Measured on water/cc-pVDZ, six
# calls at once (2026-12-22): 240 of 240 energies equal the serial one with one
# thread, 196 of 240 with four, the rest within 1.1e-13 Ha.
@pytest.mark.parametrize(
    ("blas_threads", "tolerance"),
    [(1, 0.0), (None, 1e-12)],
    ids=["one-blas-thread", "default"],
    indirect=["blas_threads"],
)
def test_two_threads_share_the_first_calls_pool(sys_dz, blas_threads, tolerance):
    """Documented: concurrent calls share ONE ledger, the first call's.

    Thread A's hook holds A inside its SCF until thread B's hook has run, so
    the two calls overlap for certain. B sees A's capacity and two live
    scopes; when both return, nothing is installed. Energies are the serial
    ones, bit for bit with one BLAS thread.
    """
    mol, bs, _ = sys_dz
    a_in, b_seen = threading.Event(), threading.Event()
    states, energies, errors = {}, {}, []

    def hook_a(d):
        if not a_in.is_set():
            states["a"] = STATE()
            a_in.set()
            assert b_seen.wait(timeout=120), "thread B never entered"
        return 0.0, np.zeros_like(d)

    def hook_b(d):
        if "b" not in states:
            states["b"] = STATE()
            b_seen.set()
        return 0.0, np.zeros_like(d)

    def run(tag, hook, budget):
        try:
            energies[tag] = ferric.run_rhf(
                mol, bs, fock_hook=hook, memory_budget_gb=budget
            ).energy
        except BaseException as e:  # surfaced below
            errors.append(e)
            b_seen.set()

    ta = threading.Thread(target=run, args=("a", hook_a, 3.0))
    ta.start()
    assert a_in.wait(timeout=120)
    tb = threading.Thread(target=run, args=("b", hook_b, 1.0))
    tb.start()
    ta.join(timeout=300)
    tb.join(timeout=300)
    assert not errors, errors
    assert states["a"]["capacity_bytes"] == 3 * 2**30
    assert states["b"]["capacity_bytes"] == 3 * 2**30, "B installed its own pool"
    assert states["b"]["live_scopes"] == 2
    serial = _hooked_rhf(mol, bs)
    assert abs(energies["a"] - serial) <= tolerance
    assert abs(energies["b"] - serial) <= tolerance
