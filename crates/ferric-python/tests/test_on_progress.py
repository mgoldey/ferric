"""`ferric.on_progress`: per-iteration SCF events while a solve runs.

Anchors:

* observing is invisible to the number: the energy is bit-identical with and
  without a callback (the same contract as the JSON run log);
* the callback sees every iteration of the molecular SCF, and the last SCF's
  count equals the result's `iterations`;
* a raising callback does not fail the solve: it warns once and the result
  is the unobserved one;
* the observer is per thread and per `with` block.
"""

from __future__ import annotations

import threading
import warnings

import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
OH = "2\n\nO 0 0 0\nH 0 0 0.97\n"
KEYS = {
    "event",
    "method",
    "rung",
    "guess",
    "iter",
    "energy",
    "de",
    "dp_rms",
    "dp_max",
    "err_max",
    "grad_rms",
}


def _water():
    return ferric.Molecule.from_xyz_string(WATER), ferric.BasisSet.bundled("sto-3g")


def _observed(run):
    events = []
    with ferric.on_progress(events.append) as scope:
        assert scope.active
        res = run()
    assert not scope.active
    return res, events


def _last_scf(events):
    """Molecular-SCF events of the last SCF the driver ran (counts restart at 1)."""
    mol = [e for e in events if not e["guess"]]
    starts = [i for i, e in enumerate(mol) if e["iter"] == 1]
    assert starts, "no molecular SCF started"
    return mol[starts[-1] :]


@pytest.mark.parametrize(
    ("label", "run"),
    [
        ("rhf", lambda: ferric.run_rhf(*_water())),
        ("rks", lambda: ferric.run_dft(*_water(), functional="PBE")),
        (
            "uhf",
            lambda: ferric.run_uhf(
                ferric.Molecule.from_xyz_string(OH, charge=0, multiplicity=2),
                ferric.BasisSet.bundled("sto-3g"),
            ),
        ),
        (
            "rohf",
            lambda: ferric.run_rohf(
                ferric.Molecule.from_xyz_string(OH, charge=0, multiplicity=2),
                ferric.BasisSet.bundled("sto-3g"),
            ),
        ),
    ],
)
def test_observing_is_invisible_and_sees_every_iteration(label, run):
    plain = run()
    res, events = _observed(run)
    assert res.energy == plain.energy  # bit-identical, not approx
    assert events, f"{label}: no event reached the callback"
    for e in events:
        assert set(e) == KEYS
        assert e["event"] == "scf_iteration"
    last = _last_scf(events)
    assert {e["method"] for e in last} == {label}
    assert [e["iter"] for e in last] == list(range(1, len(last) + 1))
    assert len(last) == res.iterations


def test_a_raising_callback_warns_once_and_the_solve_completes():
    plain = ferric.run_rhf(*_water())
    calls = []

    def bad(ev):
        calls.append(ev["iter"])
        raise ValueError("callback bug")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with ferric.on_progress(bad):
            res = ferric.run_rhf(*_water())
    assert res.energy == plain.energy
    assert len(calls) > 1, "the callback should keep being called"
    mine = [w for w in caught if "on_progress" in str(w.message)]
    assert len(mine) == 1
    assert issubclass(mine[0].category, RuntimeWarning)
    assert "callback bug" in str(mine[0].message)


def test_no_events_outside_the_block_or_on_other_threads():
    events = []
    scope = ferric.on_progress(events.append)
    ferric.run_rhf(*_water())
    assert events == []

    other = []

    def in_thread():
        other.append(ferric.run_rhf(*_water()).energy)

    with scope:
        t = threading.Thread(target=in_thread)
        t.start()
        t.join()
    assert other, "the threaded solve did not run"
    assert events == [], "a solve on another thread reached this thread's callback"

    # Reusable once exited.
    with scope:
        ferric.run_rhf(*_water())
    assert events


def test_nested_blocks_both_listen_and_reentry_is_refused():
    outer, inner = [], []
    scope = ferric.on_progress(outer.append)
    with scope:
        with ferric.on_progress(inner.append):
            ferric.run_rhf(*_water())
        with pytest.raises(ferric.InputError):
            scope.__enter__()
    assert outer and outer == inner


def test_a_non_callable_is_refused():
    with pytest.raises(TypeError):
        ferric.on_progress(42)
