"""scripts/bench_scaling_ab.py: statistics, discard logic and report guards.

Recorded timings and a fake load reader stand in for the machine; nothing here
runs ferric (the one subprocess test runs the Python interpreter).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "bench_scaling_ab.py"
spec = importlib.util.spec_from_file_location("bench_scaling_ab", SCRIPT)
b = importlib.util.module_from_spec(spec)
sys.modules["bench_scaling_ab"] = b
spec.loader.exec_module(b)


# ---- fit -------------------------------------------------------------------
def test_amdahl_fit_recovers_the_serial_fraction():
    ns = [1, 2, 4, 6]
    ts = [20.0 * (0.1 + 0.9 / n) for n in ns]
    fit = b.amdahl_fit(ns, ts)
    assert fit["serial_fraction"] == pytest.approx(0.1, abs=1e-12)
    assert fit["t1_fit"] == pytest.approx(20.0, abs=1e-10)
    assert fit["clamped"] is None
    assert fit["rms_rel_residual"] < 1e-12


def test_amdahl_fit_is_not_vacuous_a_wrong_model_leaves_a_residual():
    # T = 10 + 1/n^2 is not of the form a + b/n: the residual must show it.
    ns = [1, 2, 4, 6]
    ts = [10 + 1 / n**2 for n in ns]
    assert b.amdahl_fit(ns, ts)["rms_rel_residual"] > 1e-4


def test_amdahl_fit_with_noise_stays_near_truth():
    ns = [1, 2, 4, 6]
    noise = [1.01, 0.99, 1.02, 0.98]
    ts = [20.0 * (0.1 + 0.9 / n) * f for n, f in zip(ns, noise)]
    s = b.amdahl_fit(ns, ts)["serial_fraction"]
    assert 0.05 < s < 0.15


def test_amdahl_fit_clamps_superlinear_scaling():
    ns = [1, 2, 4]
    ts = [10.0, 4.0, 1.5]  # faster than 1/n: serial part would be negative
    fit = b.amdahl_fit(ns, ts)
    assert fit["serial_fraction"] == 0.0
    assert fit["clamped"]


def test_amdahl_fit_needs_two_thread_counts():
    assert b.amdahl_fit([4, 4], [3.0, 3.1]) is None


def test_karp_flatt_matches_amdahl_exactly():
    s = 0.2
    t = lambda n: s + (1 - s) / n
    for n in (2, 4, 6):
        assert b.karp_flatt(t(1), t(n), n) == pytest.approx(s, abs=1e-12)
    assert b.karp_flatt(1.0, 1.0, 1) is None


# ---- noise verdict ---------------------------------------------------------
A = [10.00, 10.05, 9.97, 10.02, 9.99]


def test_verdict_resolves_a_clear_speedup():
    bb = [x - 0.8 for x in A]
    v = b.paired_verdict(A, bb)
    assert v["verdict"] == "B faster"
    assert v["median_diff"] == pytest.approx(-0.8)


def test_verdict_resolves_a_clear_slowdown():
    assert b.paired_verdict(A, [x + 0.8 for x in A])["verdict"] == "B slower"


def test_verdict_is_unresolved_inside_the_noise():
    # B - A alternates in sign and is smaller than the spread of the runs
    bb = [x + d for x, d in zip(A, [0.05, -0.06, 0.04, -0.05, 0.0])]
    v = b.paired_verdict(A, bb)
    assert v["verdict"] == "unresolved"
    assert v["reason"]


def test_verdict_needs_agreeing_signs_even_with_a_big_median():
    a = [10.0] * 5
    bb = [9.0, 9.0, 9.0, 11.5, 11.5]  # median -1 s but 2 of 5 pairs the other way
    v = b.paired_verdict(a, bb, z=0.1)
    assert v["sign_agreement"] == pytest.approx(0.6)
    assert v["verdict"] == "unresolved"


def test_verdict_refuses_with_too_few_pairs():
    v = b.paired_verdict([10.0, 10.1], [9.0, 9.1], min_pairs=3)
    assert v["verdict"] is None and "need 3" in v["reason"]


def test_identical_timings_do_not_give_zero_noise():
    v = b.paired_verdict([10.0] * 5, [10.0] * 5)
    assert v["noise"] > 0 and v["verdict"] == "unresolved"


# ---- discard logic with a fake load reader ----------------------------------
class FakeLoad:
    """probe() pops scripted readings; window_others pops scripted 'during'."""

    def __init__(self, probes, during):
        self.probes, self.during = list(probes), list(during)
        self.probe_calls = 0

    def probe(self, secs):
        self.probe_calls += 1
        return self.probes.pop(0)

    def window_start(self):
        return None

    def window_others(self, token, cpu, wall):
        return self.during.pop(0)


def fake_run(ok=True, wall=5.0):
    calls = []

    def once():
        calls.append(1)
        return {
            "ok": ok,
            "wall_s": wall,
            "cpu_s": 4 * wall,
            "max_rss_kb": 1,
            "energy": -1.0,
        }

    once.calls = calls
    return once


def test_clean_run_is_accepted_first_time():
    load = FakeLoad([0.1, 0.2], [0.3])
    res, att = b.run_clean(fake_run(), load, 1.0, 4, 0.0)
    assert res["status"] == "clean" and len(att) == 1
    assert (
        res["load_before"] == 0.1
        and res["load_during"] == 0.3
        and res["load_after"] == 0.2
    )


def test_run_disturbed_during_is_discarded_and_repeated():
    load = FakeLoad([0.1, 0.1, 0.1, 0.1], [1.7, 0.2])
    run = fake_run()
    _res, att = b.run_clean(run, load, 1.0, 4, 0.0)
    assert [a["status"] for a in att] == ["disturbed", "clean"]
    assert len(run.calls) == 2


def test_run_disturbed_after_is_discarded():
    load = FakeLoad([0.1, 1.5, 0.1, 0.1], [0.2, 0.2])
    _res, att = b.run_clean(fake_run(), load, 1.0, 4, 0.0)
    assert [a["status"] for a in att] == ["disturbed", "clean"]


def test_busy_box_before_a_run_defers_without_running():
    load = FakeLoad([2.0, 0.1, 0.1], [0.1])
    run = fake_run()
    _res, att = b.run_clean(run, load, 1.0, 4, 0.0)
    assert [a["status"] for a in att] == ["deferred", "clean"]
    assert len(run.calls) == 1


def test_limit_is_inclusive_of_equal_load():
    load = FakeLoad([1.0, 1.0], [1.0])
    res, _ = b.run_clean(fake_run(), load, 1.0, 1, 0.0)
    assert res is not None


def test_discards_stop_at_the_limit():
    load = FakeLoad([0.1, 0.1] * 3, [5.0] * 3)
    run = fake_run()
    res, att = b.run_clean(run, load, 1.0, 3, 0.0)
    assert res is None and len(att) == 3 and len(run.calls) == 3


def test_failed_run_is_not_retried():
    load = FakeLoad([0.1, 0.1], [0.1])
    run = fake_run(ok=False)
    res, att = b.run_clean(run, load, 1.0, 4, 0.0)
    assert res is None and att[-1]["status"] == "failed" and len(run.calls) == 1


def test_pause_hook_runs_before_every_attempt():
    seen = []
    load = FakeLoad([0.1, 0.1, 0.1, 0.1], [9.0, 0.1])
    b.run_clean(fake_run(), load, 1.0, 4, 0.0, pause=lambda: seen.append(1))
    assert len(seen) == 2


def test_proc_load_subtracts_the_childs_own_cpu(tmp_path):
    stat = tmp_path / "stat"
    hz = b.os.sysconf("SC_CLK_TCK")

    def write(busy_s):
        j = int(busy_s * hz)
        stat.write_text(f"cpu {j} 0 0 1000 0 0 0 0 0 0\ncpu0 0 0 0 0\n")

    write(0)
    load = b.ProcLoad(str(stat), sleep=lambda s: None)
    tok = load.window_start()
    write(10.0)  # box busy for 10 CPU-s
    t, b0 = tok
    tok = (t - 5.0, b0)  # pretend the window lasted 5 s
    # the child used 8 CPU-s of those 10: 2 CPU-s over 5 s = 0.4 cores of others
    assert load.window_others(tok, 8.0, 5.0) == pytest.approx(0.4, rel=0.05)
    # a child that used more than the box saw cannot make load negative
    assert load.window_others(tok, 50.0, 5.0) == 0.0


# ---- cells and the refusal to print ----------------------------------------
def run_rec(w, cpu=None, rss=1 << 20, e=-1.0):
    return {"wall_s": w, "cpu_s": cpu or 4 * w, "max_rss_kb": rss, "energy": e}


def scaling_cells(table, discarded=0):
    return {
        str(n): {
            "clean": [run_rec(t) for t in ts],
            "discarded": [{}] * discarded,
            "failed": False,
        }
        for n, ts in table.items()
    }


def test_scaling_analysis_gives_speedup_and_fit():
    base = {1: 20.0, 2: 11.0, 4: 6.5, 6: 5.3333333}
    cells = scaling_cells({n: [t * 0.99, t, t * 1.01] for n, t in base.items()})
    a = b.analyze_scaling(cells, [1, 2, 4, 6], 3)
    assert a["cells"][4]["speedup"] == pytest.approx(20 / 6.5)
    assert a["fit"]["serial_fraction"] == pytest.approx(0.1, abs=0.02)


def test_scaling_refuses_a_cell_with_too_few_clean_runs():
    cells = scaling_cells({1: [20.0] * 3, 2: [11.0] * 2, 4: [6.5] * 3, 6: [5.3] * 3})
    a = b.analyze_scaling(cells, [1, 2, 4, 6], 3)
    assert a["cells"][2]["status"].startswith("insufficient")
    assert "wall_median" not in a["cells"][2]
    assert a["fit"] is not None  # still three good thread counts


def test_scaling_refuses_the_fit_with_fewer_than_three_clean_counts():
    cells = scaling_cells({1: [20.0] * 3, 2: [11.0] * 1, 4: [6.5] * 1, 6: [5.3] * 3})
    a = b.analyze_scaling(cells, [1, 2, 4, 6], 3)
    assert a["fit"] is None and "need 3" in a["fit_note"]


def test_scaling_without_one_thread_has_no_speedup():
    cells = scaling_cells({2: [11.0] * 3, 4: [6.5] * 3, 6: [5.3] * 3})
    a = b.analyze_scaling(cells, [2, 4, 6], 3)
    assert a["cells"][4]["speedup"] is None and a["fit"] is not None


def test_failed_cell_has_no_numbers():
    cells = scaling_cells({1: [20.0] * 3})
    cells["1"]["failed"] = True
    assert b.analyze_scaling(cells, [1], 3)["cells"][1]["status"] == "failed"


def ab_args(**kw):
    d = dict(min_clean=3, noise_z=3.0, energy_tol=1e-6, allow_energy_mismatch=False)
    d.update(kw)
    return argparse.Namespace(**d)


def ab_cell(n, shift, ea=-10.0, eb=-10.0):
    pairs = []
    for i in range(n):
        w = 10.0 + 0.02 * (i % 3)
        pairs.append(
            {"a": run_rec(w, e=ea), "b": run_rec(w + shift, e=eb), "order": "AB"}
        )
    return {"pairs": pairs, "discarded": [], "failed": False}


def test_ab_reports_a_verdict_when_energies_agree():
    a = b.analyze_ab(ab_cell(5, -1.0, eb=-10.0 + 1e-9), ab_args())
    assert a["status"] == "ok"
    assert a["wall_s"]["verdict"] == "B faster" and a["energy"]["agree"]


def test_ab_withholds_the_verdict_when_energies_disagree():
    a = b.analyze_ab(ab_cell(5, -1.0, eb=-10.001), ab_args())
    assert not a["energy"]["agree"]
    assert (
        a["wall_s"]["verdict"] is None and a["wall_s"]["verdict_withheld"] == "B faster"
    )
    assert "disagree" in a["status"]
    text = b.ab_table(
        {
            "environment": {
                "binaries": {
                    k: {"version": "v", "sha256": "0" * 64, "path": "p"} for k in "ab"
                },
                "cpu_governors": ["x"],
                "cpu_model": "m",
                "load_limit_cores": 1.0,
                "min_clean": 3,
                "energy_tol_hartree": 1e-6,
            },
            "threads": 4,
            "runs": 5,
            "cells": {"c": ab_cell(5, -1.0, eb=-10.001)},
            "analysis": {"c": a},
        },
        [b.Case("c", "fam", "x", (), "1-2")],
        ab_args(),
    )
    assert "ENERGIES DISAGREE" in text and "WITHHELD" in text


def test_ab_energy_not_parsed_counts_as_not_checked():
    cell = ab_cell(5, -1.0, ea=None, eb=None)
    a = b.analyze_ab(cell, ab_args())
    assert not a["energy"]["agree"] and a["wall_s"]["verdict"] is None


def test_ab_refuses_with_too_few_clean_pairs():
    a = b.analyze_ab(ab_cell(2, -1.0), ab_args())
    assert "wall_s" not in a and "insufficient" in a["status"]


# ---- inputs, parsing, helpers ------------------------------------------------
def test_set_toml_key_replaces_inserts_and_adds():
    t = '[basis]\nname = "sto-3g"  # c\n[mp2]\nauxbasis = "x"\n'
    t = b.set_toml_key(t, "basis", "name", '"cc-pvdz"')
    assert 'name = "cc-pvdz"' in t and "# c" not in t
    t = b.set_toml_key(t, "mp2", "frozen_core", "3")
    assert t.index("frozen_core") < t.index("auxbasis")
    t = b.set_toml_key(t, "dft", "functional", '"PBE"')
    assert t.rstrip().endswith('functional = "PBE"') and "[dft]" in t
    assert t.count("name =") == 1


def test_set_toml_key_leaves_same_key_in_other_sections_alone():
    t = "[a]\nname = 1\n[b]\nname = 2\n"
    t = b.set_toml_key(t, "b", "name", "9")
    assert "[a]\nname = 1\n" in t and "name = 9" in t


@pytest.mark.parametrize("case", b.CASES, ids=lambda c: c.name)
def test_every_case_derives_from_a_committed_example(case):
    text = b.derive_input(case)
    for section, key, literal in case.edits:
        assert f"{key} = {literal}" in text
    import re

    xyz = re.findall(r'xyz\s*=\s*"([^"]+)"', text)
    assert xyz and all((b.REPO / x).exists() for x in xyz)
    assert case.guess_s  # every size is labelled a guess until measured


def test_case_names_are_unique_and_cover_the_families():
    names = [c.name for c in b.CASES]
    assert len(names) == len(set(names)) == 10


def test_parse_energy_takes_the_last_total():
    out = "  RHF energy = -1.0 Hartree\n  Total      = -2.5000000000 Hartree\n  Total      = -3.5000000000 Hartree\n"
    assert b.parse_energy(out) == -3.5
    assert b.parse_energy("nothing here") is None
    assert (
        b.parse_energy("  total energy          = -76.1234567890 Ha\n")
        == -76.1234567890
    )


def test_energies_agree_tolerance_and_missing():
    assert b.energies_agree([-1.0], [-1.0 + 5e-7], 1e-6)[0]
    assert not b.energies_agree([-1.0], [-1.0 + 2e-6], 1e-6)[0]
    assert b.energies_agree([None], [-1.0], 1e-6) == (False, None)


def test_default_run_only_lists(capsys):
    assert b.main([]) == 0
    assert "rijk_hf" in capsys.readouterr().out
    assert b.main(["scaling", "--out", "/nonexistent/never-created"]) == 0
    assert "add --run" in capsys.readouterr().out
    assert not Path("/nonexistent/never-created").exists()


def test_run_child_measures_wall_cpu_rss_and_timeout(tmp_path):
    ok = b.run_child(
        [
            sys.executable,
            "-c",
            "x=bytearray(30_000_000); print('Total = -1.5 Hartree')",
        ],
        {},
        str(tmp_path),
        tmp_path / "o.log",
        60,
    )
    assert ok["ok"] and ok["returncode"] == 0
    assert ok["max_rss_kb"] > 20_000 and ok["wall_s"] > 0
    assert "Total" in (tmp_path / "o.log").read_text()
    slow = b.run_child(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        {},
        str(tmp_path),
        tmp_path / "s.log",
        0.3,
    )
    assert not slow["ok"] and slow["returncode"] == "timeout" and slow["wall_s"] < 5
    bad = b.run_child(
        [sys.executable, "-c", "raise SystemExit(3)"],
        {},
        str(tmp_path),
        tmp_path / "f.log",
        60,
    )
    assert not bad["ok"] and bad["returncode"] == 3
