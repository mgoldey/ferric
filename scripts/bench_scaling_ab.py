#!/usr/bin/env python3
"""On-demand thread-scaling and A/B timing of the ferric CLI. Not for CI.

Two questions, answered with the same guards against bad numbers:

  scaling   One small input per method family, wall and CPU time at 1, 2, 4 and
            6 threads: speedup, Karp-Flatt serial fraction per thread count, and
            an Amdahl fit T(n) = T1 (s + (1 - s) / n).
  ab        Two ferric binaries on the same inputs, runs interleaved (A B, B A,
            A B, ...): median difference, and whether it exceeds the run-to-run
            noise. The energies of A and B must agree to --energy-tol.

Nothing runs without --run; without it each mode prints its plan and exits. So
does `list`. Run one job at a time on a quiet box, under the lease:

    scripts/bench_scaling_ab.py list
    scripts/bench_scaling_ab.py scaling --bin target/release/ferric --out DIR
    box-lease run --label scaling -- scripts/bench_scaling_ab.py scaling \\
        --bin target/release/ferric --out /home/matt/qc/results/scaling-bench --run
    scripts/bench_scaling_ab.py ab --bin-a OLD --bin-b NEW --out DIR --run

Protection against bad numbers
  * Load from OTHER processes is measured before a run (a --probe-secs window of
    /proc/stat), over the run (system busy CPU minus the child's own CPU) and
    after it. Above --load-limit cores (default 1.0) in any of the three, the run
    is discarded and repeated, up to --max-discards per slot. A box that is busy
    before a run defers the run without spending it.
  * Fewer than --min-clean clean runs in a cell: no median, no speedup, no
    verdict is printed for that cell, and the table says so. The fit needs three
    clean thread counts.
  * A failed run (nonzero exit, timeout) is not retried: the cell is marked failed.
  * Recorded per run: wall, CPU (user+sys of the child tree), peak RSS (wait4
    rusage), the energy parsed from the output, and the three load readings.
    Recorded once: binary path, size, sha256, `--version`, thread variables, CPU
    governor(s), CPU model, logical CPUs, kernel, python, repo commit.
  * A pause file (default OUT/PAUSE) is honoured between runs: while it exists
    the script sleeps. A lock file keeps two benchmark jobs from overlapping.
  * Results go to OUT/results.json (rewritten atomically after every run) and
    OUT/report.txt. An existing results.json is never overwritten; --resume
    continues it (finished cells are kept, unfinished ones restart).

Input sizes marked "guess" were NOT measured: the box was busy when this was
written. The scaling report flags a 4-thread median outside 5-60 s, where the
numbers are startup- or noise-dominated or too slow to repeat. Change the case
table (CASES) when it does.

The helpers that other campaign scripts already use are reused, not copied:
atomic_json.atomic_write_json (crash-safe result writes). The thread-variable
scrub and the ru_maxrss convention follow benchmarks/crosscode/tools/run_timings.py
and benchmarks/rsh-sr-ace/run.py, which are not importable (fire/pydantic, no
package).
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atomic_json import atomic_write_json, atomic_write_text

REPO = Path(__file__).resolve().parents[1]
THREAD_VARS = (
    "RAYON_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "FERRIC_BLAS_THREADS",
)
TARGET_S = (5.0, 60.0)  # wanted 4-thread wall time of one run

# ---------------------------------------------------------------------------
# Cases: one small input per method family. Each starts from a committed
# example and overrides keys (section, key) -> value. Timings are guesses.
# ---------------------------------------------------------------------------
BENZENE = "testdata/molecules/benzene.xyz"
DME = "testdata/molecules/ch3och3.xyz"
C2H4 = "testdata/molecules/c2h4.xyz"


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    family: str
    example: str
    edits: tuple  # ((section, key, toml_literal), ...)
    guess_s: str  # guessed wall seconds at 4 threads; NOT measured
    energy_regex: str | None = None  # overrides DEFAULT_ENERGY_PATTERNS


def _q(s: str) -> str:
    return json.dumps(s)


CASES = (
    Case("rijk_hf", "RI-JK HF", "examples/benzene-rhf-rijk.toml", (), "5-15"),
    Case(
        "pbe",
        "PBE (RI-J)",
        "examples/full/ksdft.toml",
        (
            ("molecule", "xyz", _q(BENZENE)),
            ("basis", "name", _q("cc-pvdz")),
            ("dft", "functional", _q("PBE")),
        ),
        "10-30",
    ),
    Case(
        "rimp2",
        "RI-MP2",
        "examples/water-rimp2.toml",
        (("molecule", "xyz", _q(BENZENE)),),
        "5-15",
    ),
    Case(
        "opmp3",
        "OP-MP3",
        "examples/full/opmp3.toml",
        (("molecule", "xyz", _q(DME)), ("basis", "name", _q("cc-pvdz"))),
        "5-30",
    ),
    Case(
        "ccsd",
        "CCSD",
        "examples/water-ccsd.toml",
        (("molecule", "xyz", _q(DME)),),
        "3-15",
    ),
    Case(
        "ccsd_t",
        "CCSD(T)",
        "examples/water-ccsd-t.toml",
        (("molecule", "xyz", _q(DME)), ("basis", "name", _q("cc-pvdz"))),
        "10-40",
    ),
    Case(
        "drpa",
        "dRPA",
        "examples/water-drpa.toml",
        (
            ("molecule", "xyz", _q(DME)),
            ("basis", "name", _q("cc-pvdz")),
            ("mp2", "frozen_core", "3"),
        ),
        "5-30",
    ),
    Case(
        "srlr",
        "SR-MP2 + LR-RPA",
        "examples/water-rs-mp2-rpa.toml",
        (("molecule", "xyz", _q(C2H4)),),
        "10-60",
    ),
    Case(
        "tddft",
        "TDDFT (PBE)",
        "examples/water-tddft-pbe.toml",
        (("molecule", "xyz", _q(BENZENE)),),
        "10-40",
    ),
    Case(
        "linlccd",
        "LinLCCD",
        "examples/water-linlccd.toml",
        (
            ("molecule", "xyz", _q(DME)),
            ("basis", "name", _q("cc-pvdz")),
            ("mp2", "frozen_core", "3"),
        ),
        "5-30",
    ),
)

# Last match of the first pattern that matches anywhere in stdout.
DEFAULT_ENERGY_PATTERNS = (
    r"^\s*Total(?:\s+energy)?\s*=\s*(-?\d+\.\d+)\s*(?:Hartree|Ha)\b",
    r"^\s*total energy\s*=\s*(-?\d+\.\d+)\s*(?:Hartree|Ha)\b",
    r"^\s*(?:RHF |KS |UHF )?energy\s*[=:]\s*(-?\d+\.\d+)\s*(?:Hartree|Ha)\b",
    r"^\s*Total \(.*\):\s*(-?\d+\.\d+)\s*Hartree",
)


# ---------------------------------------------------------------------------
# Pure statistics and text helpers (tested without running ferric).
# ---------------------------------------------------------------------------
def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of nothing")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad_sigma(xs):
    """Robust standard deviation: 1.4826 x median absolute deviation."""
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def amdahl_fit(ns, ts):
    """Fit T(n) = a + b/n by least squares on relative error (weights 1/T^2).

    a = T1 s and b = T1 (1 - s), so s is the serial fraction. A negative a or b
    (super-linear scaling, or negative overhead) is clamped to the boundary and
    refit; `clamped` says so. Needs two distinct thread counts.
    """
    pts = [(float(n), float(t)) for n, t in zip(ns, ts) if t > 0]
    if len({n for n, _ in pts}) < 2:
        return None
    w = [1.0 / t**2 for _, t in pts]
    sx = sum(wi / n for wi, (n, _) in zip(w, pts))
    sxx = sum(wi / n**2 for wi, (n, _) in zip(w, pts))
    sy = sum(wi * t for wi, (_, t) in zip(w, pts))
    sxy = sum(wi * t / n for wi, (n, t) in zip(w, pts))
    sw = sum(w)
    det = sw * sxx - sx * sx
    a = (sy * sxx - sx * sxy) / det
    b = (sw * sxy - sx * sy) / det
    clamped = None
    if a < 0:
        a, b, clamped = 0.0, sxy / sxx, "serial part fitted negative: set to 0"
    elif b < 0:
        a, b, clamped = sy / sw, 0.0, "parallel part fitted negative: set to 0"
    t1 = a + b
    resid = [(a + b / n - t) / t for n, t in pts]
    return {
        "serial_fraction": a / t1,
        "t1_fit": t1,
        "clamped": clamped,
        "rms_rel_residual": math.sqrt(sum(r * r for r in resid) / len(resid)),
        "points": len(pts),
    }


def karp_flatt(t1, tn, n):
    """Experimentally determined serial fraction at n threads (n > 1)."""
    if n <= 1 or tn <= 0 or t1 <= 0:
        return None
    s = t1 / tn
    return (1.0 / s - 1.0 / n) / (1.0 - 1.0 / n)


def paired_verdict(a, b, z=3.0, min_pairs=3, sign_frac=0.75, floor_rel=0.002):
    """Does B - A (paired, interleaved runs) exceed the run-to-run noise?

    noise = the larger of the robust spread of the per-pair differences and
    sqrt(2) x the pooled robust spread of the two arms (each floored at
    floor_rel x its median, so identical timings cannot give zero noise). The
    median of n differences has a standard error 1.2533 noise / sqrt(n); the
    difference is resolved when |median| > z x that AND at least sign_frac of
    the pairs have the median's sign. Fewer than min_pairs pairs: no verdict.
    """
    n = len(a)
    if n != len(b):
        raise ValueError("unpaired samples")
    if n < min_pairs:
        return {
            "verdict": None,
            "reason": f"{n} clean pairs, need {min_pairs}",
            "pairs": n,
        }
    d = [bi - ai for ai, bi in zip(a, b)]
    md = median(d)
    ma, mb = median(a), median(b)
    sa = max(mad_sigma(a), floor_rel * ma)
    sb = max(mad_sigma(b), floor_rel * mb)
    noise = max(mad_sigma(d), math.sqrt(2.0) * math.sqrt(0.5 * (sa**2 + sb**2)))
    thresh = z * 1.2533 * noise / math.sqrt(n)
    same = sum(1 for x in d if x * md > 0) / n if md != 0 else 0.0
    resolved = abs(md) > thresh and same >= sign_frac
    return {
        "verdict": ("B faster" if md < 0 else "B slower") if resolved else "unresolved",
        "median_a": ma,
        "median_b": mb,
        "median_diff": md,
        "rel_diff": md / ma if ma else None,
        "noise": noise,
        "threshold": thresh,
        "sign_agreement": same,
        "pairs": n,
        "reason": None
        if resolved
        else f"|median diff| {abs(md):.4g} s not above threshold {thresh:.4g} s "
        f"or signs mixed ({same:.0%})",
    }


def set_toml_key(text, section, key, literal):
    """Set `key = literal` in [section] of a TOML text, keeping other lines.

    Replaces the key's line (its trailing comment is dropped) or inserts it
    directly after the section header; adds the section if absent.
    """
    lines = text.splitlines()
    cur, head = None, None
    key_re = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$", ln)
        if m:
            cur = m.group(1).strip()
            if cur == section:
                head = i
            continue
        if cur == section and key_re.match(ln):
            lines[i] = f"{key} = {literal}"
            return "\n".join(lines) + "\n"
    if head is None:
        lines += ["", f"[{section}]", f"{key} = {literal}"]
    else:
        lines.insert(head + 1, f"{key} = {literal}")
    return "\n".join(lines) + "\n"


def derive_input(case, repo=REPO):
    text = (Path(repo) / case.example).read_text()
    for section, key, literal in case.edits:
        text = set_toml_key(text, section, key, literal)
    return text


def parse_energy(stdout, patterns=DEFAULT_ENERGY_PATTERNS):
    """Last match of the first pattern that matches at all; None if none do."""
    for p in patterns:
        found = re.findall(p, stdout, flags=re.MULTILINE | re.IGNORECASE)
        if found:
            return float(found[-1])
    return None


def energies_agree(ea, eb, tol):
    """(agree, max_abs_diff). Unparsed energies never agree: nothing was checked."""
    ea = [e for e in ea if e is not None]
    eb = [e for e in eb if e is not None]
    if not ea or not eb:
        return False, None
    return abs(median(ea) - median(eb)) <= tol, abs(median(ea) - median(eb))


# ---------------------------------------------------------------------------
# Load from other processes, and the clean-run loop.
# ---------------------------------------------------------------------------
class ProcLoad:
    """Other-process load in cores, from /proc/stat busy time.

    probe(secs): busy CPU of the whole box over a window with nothing of ours
    running. window_*: busy CPU over a run minus the child's own CPU seconds.
    """

    def __init__(self, stat_path="/proc/stat", sleep=time.sleep):
        self.stat_path, self.sleep = stat_path, sleep
        self.hz = os.sysconf("SC_CLK_TCK")

    def _busy(self):
        f = Path(self.stat_path).read_text().splitlines()[0].split()
        v = [int(x) for x in f[1:]]
        # user nice system irq softirq steal (idle and iowait excluded)
        busy = v[0] + v[1] + v[2] + v[5] + v[6] + (v[7] if len(v) > 7 else 0)
        return busy / self.hz

    def probe(self, secs):
        t0, b0 = time.perf_counter(), self._busy()
        self.sleep(secs)
        return (self._busy() - b0) / max(time.perf_counter() - t0, 1e-9)

    def window_start(self):
        return time.perf_counter(), self._busy()

    def window_others(self, token, child_cpu_s, wall_s):
        t0, b0 = token
        dt = max(time.perf_counter() - t0, 1e-9)
        return max((self._busy() - b0) - child_cpu_s, 0.0) / dt


def run_clean(run_once, load, limit, max_attempts, probe_secs, pause=None):
    """One clean run, or None. Returns (result_or_None, attempts).

    Each attempt: wait while paused; probe the load; if it is over the limit
    defer (no run spent); else run, read the load over the run, probe again.
    A run is discarded if any reading is over `limit` cores. A failed run
    (result["ok"] false) ends the slot at once: retrying a bad input is waste.
    """
    attempts = []
    for _ in range(max_attempts):
        if pause:
            pause()
        pre = load.probe(probe_secs)
        if pre > limit:
            attempts.append({"status": "deferred", "load_before": pre})
            continue
        tok = load.window_start()
        res = run_once()
        during = load.window_others(tok, res["cpu_s"], res["wall_s"])
        post = load.probe(probe_secs)
        rec = dict(res, load_before=pre, load_during=during, load_after=post)
        if not res["ok"]:
            rec["status"] = "failed"
            attempts.append(rec)
            return None, attempts
        if max(pre, during, post) > limit:
            rec["status"] = "disturbed"
            attempts.append(rec)
            continue
        rec["status"] = "clean"
        attempts.append(rec)
        return rec, attempts
    return None, attempts


# ---------------------------------------------------------------------------
# Running ferric.
# ---------------------------------------------------------------------------
def run_child(cmd, env, cwd, log_path, timeout):
    """Run cmd, stdout+stderr to log_path. wall, CPU and peak RSS from wait4."""
    t0 = time.perf_counter()
    with open(log_path, "wb") as log:
        p = subprocess.Popen(
            cmd,
            env=env,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        status, ru, timed_out = None, None, False
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.perf_counter() - t0 > timeout:
                timed_out = True
                os.killpg(p.pid, signal.SIGKILL)
                pid, status, ru = os.wait4(p.pid, 0)
                break
            time.sleep(0.05)
    wall = time.perf_counter() - t0
    p.returncode = os.waitstatus_to_exitcode(status)
    return {
        "ok": p.returncode == 0 and not timed_out,
        "returncode": "timeout" if timed_out else p.returncode,
        "wall_s": wall,
        "cpu_s": ru.ru_utime + ru.ru_stime,
        "max_rss_kb": ru.ru_maxrss,  # KiB on Linux
        "log": str(log_path),
    }


def make_runner(binary, input_path, threads, workdir, log_dir, tag, timeout):
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
    env["RAYON_NUM_THREADS"] = str(threads)
    serial = [0]

    def once():
        serial[0] += 1
        log = Path(log_dir) / f"{tag}.{serial[0]}.log"
        r = run_child(
            [str(binary), str(input_path), "--no-json"], env, workdir, log, timeout
        )
        text = log.read_text(errors="replace")
        r["energy"] = parse_energy(text)
        r["threads"] = threads
        return r

    return once


def read_governors():
    gov = set()
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"):
        try:
            gov.add(p.read_text().strip())
        except OSError:
            pass
    return sorted(gov) or ["unavailable"]


def cpu_model():
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_binary(path):
    path = Path(path)
    out = subprocess.run(
        [str(path), "--version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": sha256_of(path),
        "version": (out.stdout + out.stderr).strip(),
    }


def git_rev():
    r = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() or "unknown"


def environment_record(args, binaries):
    return {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "binaries": binaries,
        "repo_commit": git_rev(),
        "thread_variables_in_parent": {k: os.environ.get(k) for k in THREAD_VARS},
        "thread_variables_set_for_runs": "all of the above removed; RAYON_NUM_THREADS=n set",
        "cpu_governors": read_governors(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "loadavg_at_start": os.getloadavg(),
        "load_limit_cores": args.load_limit,
        "probe_secs": args.probe_secs,
        "max_discards": args.max_discards,
        "min_clean": args.min_clean,
        "energy_tol_hartree": getattr(args, "energy_tol", None),
    }


class Session:
    """Output directory, lock, pause file, results file."""

    def __init__(self, args, mode):
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "logs").mkdir(exist_ok=True)
        (self.out / "inputs").mkdir(exist_ok=True)
        self.results_path = self.out / "results.json"
        self.pause_file = Path(args.pause_file or self.out / "PAUSE")
        self.poll = args.pause_poll_secs
        self.lock = open(args.lock, "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"another benchmark job holds {args.lock}; one job at a time")
        if self.results_path.exists() and not args.resume:
            sys.exit(f"{self.results_path} exists; use --resume or another --out")
        self.data = (
            json.loads(self.results_path.read_text())
            if self.results_path.exists()
            else {"mode": mode, "cells": {}}
        )
        if self.data.get("mode") != mode:
            sys.exit(f"{self.results_path} holds mode {self.data.get('mode')!r}")

    def pause(self):
        announced = False
        while self.pause_file.exists():
            if not announced:
                print(f"paused: remove {self.pause_file} to continue", flush=True)
                announced = True
            time.sleep(self.poll)

    def save(self):
        atomic_write_json(self.results_path, self.data)


def select_cases(spec):
    if not spec:
        return list(CASES)
    names = {c.name: c for c in CASES}
    bad = [n for n in spec.split(",") if n not in names]
    if bad:
        sys.exit(f"unknown case(s) {bad}; known: {', '.join(names)}")
    return [names[n] for n in spec.split(",")]


def write_inputs(session, cases, workdir):
    paths, missing = {}, []
    for c in cases:
        text = derive_input(c)
        for m in re.findall(r'xyz\s*=\s*"([^"]+)"', text):
            if not (Path(workdir) / m).exists():
                missing.append(f"{c.name}: {m}")
        p = session.out / "inputs" / f"{c.name}.toml"
        p.write_text(text)
        paths[c.name] = p
    if missing:
        sys.exit(
            "missing geometry files (relative to --workdir): " + "; ".join(missing)
        )
    return paths


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------
def scaling_cell_summary(cell, min_clean):
    clean = cell["clean"]
    if cell.get("failed"):
        return {"status": "failed"}
    if len(clean) < min_clean:
        return {"status": f"insufficient: {len(clean)} clean of {min_clean} needed"}
    w = [r["wall_s"] for r in clean]
    c = [r["cpu_s"] for r in clean]
    return {
        "status": "ok",
        "n_clean": len(clean),
        "wall_median": median(w),
        "wall_min": min(w),
        "wall_max": max(w),
        "wall_rel_spread": (max(w) - min(w)) / median(w),
        "cpu_median": median(c),
        "max_rss_gib": max(r["max_rss_kb"] for r in clean) / 2**20,
    }


def analyze_scaling(case_data, threads, min_clean):
    cells = {n: scaling_cell_summary(case_data[str(n)], min_clean) for n in threads}
    ok = {n: s for n, s in cells.items() if s["status"] == "ok"}
    out = {"cells": cells, "fit": None, "fit_note": None}
    t1 = ok[1]["wall_median"] if 1 in ok else None
    for n, s in ok.items():
        s["speedup"] = t1 / s["wall_median"] if t1 else None
        s["efficiency"] = s["speedup"] / n if t1 else None
        s["karp_flatt"] = karp_flatt(t1, s["wall_median"], n) if t1 else None
        s["cpu_ratio"] = s["cpu_median"] / ok[1]["cpu_median"] if 1 in ok else None
    if len(ok) >= 3:
        out["fit"] = amdahl_fit(list(ok), [s["wall_median"] for s in ok.values()])
    else:
        out["fit_note"] = f"no fit: {len(ok)} thread counts with clean data, need 3"
    return out


def run_scaling(args):
    cases = select_cases(args.cases)
    threads = sorted({int(x) for x in args.threads.split(",")})
    s = Session(args, "scaling")
    inputs = write_inputs(s, cases, args.workdir)
    binary = Path(args.bin)
    s.data["environment"] = environment_record(args, {"bin": describe_binary(binary)})
    s.data["threads"], s.data["runs"] = threads, args.runs
    load = ProcLoad()
    for c in cases:
        cd = s.data["cells"].setdefault(c.name, {})
        if all(str(n) in cd and (cd[str(n)].get("done")) for n in threads):
            continue
        for n in threads:
            cd[str(n)] = {"clean": [], "discarded": [], "done": False, "failed": False}
        for rnd in range(args.runs):  # rounds interleave thread counts
            for n in threads:
                cell = cd[str(n)]
                if cell["failed"]:
                    continue
                once = make_runner(
                    binary,
                    inputs[c.name],
                    n,
                    args.workdir,
                    s.out / "logs",
                    f"{c.name}.t{n}.r{rnd}",
                    args.timeout,
                )
                res, att = run_clean(
                    once,
                    load,
                    args.load_limit,
                    args.max_discards + 1,
                    args.probe_secs,
                    s.pause,
                )
                cell["discarded"] += [a for a in att if a["status"] != "clean"]
                if res:
                    cell["clean"].append(res)
                elif att and att[-1]["status"] == "failed":
                    cell["failed"] = True
                print(
                    f"{c.name} t={n} round {rnd + 1}/{args.runs}: "
                    f"{att[-1]['status']}"
                    + (f" wall {res['wall_s']:.2f}s" if res else ""),
                    flush=True,
                )
                s.save()
        for n in threads:
            cd[str(n)]["done"] = True
        s.save()
    finish_scaling(s, cases, threads, args)


def finish_scaling(s, cases, threads, args):
    s.data["analysis"] = {
        c.name: analyze_scaling(s.data["cells"][c.name], threads, args.min_clean)
        for c in cases
    }
    s.save()
    text = scaling_table(s.data, cases, threads, args.min_clean)
    atomic_write_text(s.out / "report.txt", text)
    print(text)


def scaling_table(data, cases, threads, min_clean):
    env = data["environment"]
    b = env["binaries"]["bin"]
    lines = [
        "SCALING (wall seconds, median of clean runs)",
        f"binary   {b['version']}  sha256 {b['sha256'][:12]}",
        f"threads  RAYON_NUM_THREADS=n; other thread variables removed; governor "
        f"{','.join(env['cpu_governors'])}; {env['logical_cpus']} logical CPUs; "
        f"{env['cpu_model']}",
        f"guards   other-process load <= {env['load_limit_cores']} cores "
        f"(before, during, after); >= {min_clean} clean runs or no number",
        "",
    ]
    for c in cases:
        a = data["analysis"][c.name]
        lines.append(f"{c.name}  ({c.family}; guessed {c.guess_s} s at 4 threads)")
        lines.append(
            "  thr  clean  wall_med    min..max          cpu_med  speedup  eff   "
            "KarpFlatt  cpu/cpu1  maxRSS_GiB"
        )
        for n in threads:
            cell = data["cells"][c.name][str(n)]
            s = a["cells"][n]
            if s["status"] != "ok":
                lines.append(
                    f"  {n:>3}  {len(cell['clean']):>5}  no value ({s['status']}; "
                    f"{len(cell['discarded'])} discarded)"
                )
                continue
            f = lambda x, p: "   -  " if x is None else f"{x:{p}}"
            lines.append(
                f"  {n:>3}  {s['n_clean']:>5}  {s['wall_median']:>8.2f}  "
                f"{s['wall_min']:>7.2f}..{s['wall_max']:<7.2f}  {s['cpu_median']:>8.1f}  "
                f"{f(s.get('speedup'), '6.2f')}  {f(s.get('efficiency'), '4.2f')}  "
                f"{f(s.get('karp_flatt'), '8.3f')}  {f(s.get('cpu_ratio'), '7.2f')}  "
                f"{s['max_rss_gib']:>9.2f}"
            )
        fit = a["fit"]
        if fit:
            lines.append(
                f"  Amdahl fit: serial fraction {fit['serial_fraction']:.3f}, "
                f"T1 {fit['t1_fit']:.2f} s, rms residual "
                f"{100 * fit['rms_rel_residual']:.1f}% over {fit['points']} points"
                + (f"  [{fit['clamped']}]" if fit["clamped"] else "")
            )
        else:
            lines.append(f"  {a['fit_note']}")
        s4 = a["cells"].get(4, {})
        if (
            s4.get("status") == "ok"
            and not TARGET_S[0] <= s4["wall_median"] <= TARGET_S[1]
        ):
            lines.append(
                f"  NOTE: 4-thread wall {s4['wall_median']:.1f} s is outside "
                f"{TARGET_S[0]:.0f}-{TARGET_S[1]:.0f} s: resize this input before "
                f"trusting the fit"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# A/B
# ---------------------------------------------------------------------------
def analyze_ab(cell, args):
    pairs = cell["pairs"]
    out = {"pairs": len(pairs)}
    if cell.get("failed"):
        out["status"] = "failed"
        return out
    if len(pairs) < args.min_clean:
        out["status"] = (
            f"insufficient: {len(pairs)} clean pairs of {args.min_clean} needed"
        )
        return out
    for metric in ("wall_s", "cpu_s"):
        out[metric] = paired_verdict(
            [p["a"][metric] for p in pairs],
            [p["b"][metric] for p in pairs],
            z=args.noise_z,
            min_pairs=args.min_clean,
        )
    ea = [p["a"]["energy"] for p in pairs]
    eb = [p["b"]["energy"] for p in pairs]
    agree, diff = energies_agree(ea, eb, args.energy_tol)
    out["energy"] = {
        "agree": agree,
        "abs_diff": diff,
        "tol": args.energy_tol,
        "a": median([e for e in ea if e is not None])
        if any(e is not None for e in ea)
        else None,
        "b": median([e for e in eb if e is not None])
        if any(e is not None for e in eb)
        else None,
        "unparsed": sum(e is None for e in ea + eb),
    }
    out["max_rss_gib"] = {
        arm: max(p[arm]["max_rss_kb"] for p in pairs) / 2**20 for arm in ("a", "b")
    }
    if not agree and not args.allow_energy_mismatch:
        out["status"] = "energies disagree: timing verdict withheld"
        for m in ("wall_s", "cpu_s"):
            out[m]["verdict_withheld"] = out[m]["verdict"]
            out[m]["verdict"] = None
    else:
        out["status"] = "ok"
    return out


def run_ab(args):
    cases = select_cases(args.cases)
    s = Session(args, "ab")
    inputs = write_inputs(s, cases, args.workdir)
    bins = {"a": Path(args.bin_a), "b": Path(args.bin_b)}
    descr = {k: describe_binary(v) for k, v in bins.items()}
    if descr["a"]["sha256"] == descr["b"]["sha256"]:
        print("WARNING: A and B are the same binary (equal sha256): a null A/B test")
    s.data["environment"] = environment_record(args, descr)
    s.data["threads"], s.data["runs"] = args.threads, args.runs
    load = ProcLoad()
    for c in cases:
        cell = s.data["cells"].setdefault(
            c.name, {"pairs": [], "discarded": [], "done": False, "failed": False}
        )
        if cell["done"]:
            continue
        slots = 0
        while len(cell["pairs"]) < args.runs and not cell["failed"]:
            if slots - len(cell["pairs"]) > args.max_discards:
                break
            order = ("a", "b") if slots % 2 == 0 else ("b", "a")  # AB, BA, AB, ...
            slots += 1
            got, bad = {}, None
            for arm in order:
                once = make_runner(
                    bins[arm],
                    inputs[c.name],
                    args.threads,
                    args.workdir,
                    s.out / "logs",
                    f"{c.name}.{arm}.s{slots}",
                    args.timeout,
                )
                res, att = run_clean(
                    once, load, args.load_limit, 1, args.probe_secs, s.pause
                )
                cell["discarded"] += [
                    dict(x, arm=arm) for x in att if x["status"] != "clean"
                ]
                if res is None:
                    bad = att[-1]["status"]
                    if bad == "failed":
                        cell["failed"] = True
                    break  # the pair is dropped; the other arm is not run
                got[arm] = res
            if not bad:
                cell["pairs"].append(
                    {"a": got["a"], "b": got["b"], "order": "".join(order)}
                )
            print(
                f"{c.name} pair {len(cell['pairs'])}/{args.runs} slot {slots}: "
                f"{bad or 'clean'}",
                flush=True,
            )
            s.save()
        cell["done"] = True
        s.save()
    s.data["analysis"] = {
        c.name: analyze_ab(s.data["cells"][c.name], args) for c in cases
    }
    s.save()
    text = ab_table(s.data, cases, args)
    atomic_write_text(s.out / "report.txt", text)
    print(text)


def ab_table(data, cases, args):
    env = data["environment"]
    ba, bb = env["binaries"]["a"], env["binaries"]["b"]
    lines = [
        f"A/B at {data['threads']} threads, {data['runs']} interleaved pairs per case "
        "(B - A; negative = B faster)",
        f"A  {ba['version']}  sha256 {ba['sha256'][:12]}  {ba['path']}",
        f"B  {bb['version']}  sha256 {bb['sha256'][:12]}  {bb['path']}",
        f"governor {','.join(env['cpu_governors'])}; RAYON_NUM_THREADS={data['threads']}, "
        f"other thread variables removed; {env['cpu_model']}",
        f"guards   other-process load <= {env['load_limit_cores']} cores; >= "
        f"{env['min_clean']} clean pairs or no verdict; energies must agree to "
        f"{env['energy_tol_hartree']:g} Ha",
        "",
    ]
    for c in cases:
        a = data["analysis"][c.name]
        cell = data["cells"][c.name]
        lines.append(
            f"{c.name}  ({c.family}): {a['pairs']} clean pairs, "
            f"{len(cell['discarded'])} discarded attempts"
        )
        if "wall_s" not in a:
            lines.append(f"  NO VERDICT: {a['status']}")
            lines.append("")
            continue
        for m, label in (
            ("wall_s", "wall"),
            ("cpu_s", "cpu "),
        ):
            v = a[m]
            lines.append(
                f"  {label} A {v['median_a']:8.2f} s  B {v['median_b']:8.2f} s  "
                f"diff {v['median_diff']:+8.3f} s ({100 * v['rel_diff']:+.1f}%)  "
                f"noise {v['noise']:.3f} s  threshold {v['threshold']:.3f} s  "
                f"-> {v['verdict'] or ('WITHHELD' if 'verdict_withheld' in v else 'none')}"
                + (f"  ({v['reason']})" if v["verdict"] == "unresolved" else "")
            )
        e = a["energy"]
        if e["abs_diff"] is None:
            lines.append("  ENERGY NOT CHECKED: no energy parsed from the output")
        elif e["agree"]:
            lines.append(
                f"  energies agree: |dE| {e['abs_diff']:.2e} Ha <= {e['tol']:g}"
            )
        else:
            lines.append(
                f"  ENERGIES DISAGREE: |dE| {e['abs_diff']:.3e} Ha > {e['tol']:g}; "
                "the two binaries do not compute the same thing here"
            )
        lines.append(
            f"  peak RSS  A {a['max_rss_gib']['a']:.2f} GiB  B {a['max_rss_gib']['b']:.2f} GiB"
        )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_plan(cases, args, mode):
    tot = 0.0
    print(
        f"{'case':<9} {'family':<17} example  (guessed wall at 4 threads, NOT measured)"
    )
    for c in cases:
        print(f"{c.name:<9} {c.family:<17} {c.example}  guess {c.guess_s} s")
        for sec, key, lit in c.edits:
            print(f"{'':<9} {'':<17}   [{sec}] {key} = {lit}")
        hi = float(c.guess_s.split("-")[1])
        tot += hi
    if mode == "list":
        return
    if mode == "scaling":
        n = len(args.threads.split(",")) * args.runs
        print(
            f"\nplan: {len(cases)} cases x threads {args.threads} x {args.runs} runs = "
            f"{len(cases) * n} runs; upper guess ~{tot * n * 1.6 / 60:.0f} min "
            f"before discards (1-thread runs are ~3x slower than 4)"
        )
    else:
        print(
            f"\nplan: {len(cases)} cases x {args.runs} pairs x 2 binaries = "
            f"{len(cases) * args.runs * 2} runs at {args.threads} threads; upper guess "
            f"~{tot * args.runs * 2 / 60:.0f} min before discards"
        )
    print("nothing was run; add --run to start")


def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="mode")
    sub.add_parser("list", help="list the cases and exit (the default)")

    def common(p):
        p.add_argument(
            "--out", required=True, help="results directory (durable storage)"
        )
        p.add_argument(
            "--run",
            action="store_true",
            help="start the runs; without it only the plan prints",
        )
        p.add_argument(
            "--resume", action="store_true", help="continue an existing results.json"
        )
        p.add_argument("--cases", help="comma list of case names (default all)")
        p.add_argument(
            "--workdir",
            default=str(REPO),
            help="cwd of every run; geometry paths are relative to it",
        )
        p.add_argument(
            "--load-limit",
            type=float,
            default=1.0,
            help="max other-process load in cores (default 1.0)",
        )
        p.add_argument(
            "--probe-secs",
            type=float,
            default=2.0,
            help="length of each before/after load probe",
        )
        p.add_argument(
            "--max-discards",
            type=int,
            default=3,
            help="discarded attempts allowed per slot (scaling) or per case in pairs (ab)",
        )
        p.add_argument(
            "--min-clean",
            type=int,
            default=3,
            help="clean runs (pairs) needed for any number or verdict",
        )
        p.add_argument(
            "--timeout",
            type=float,
            default=1800.0,
            help="seconds before a run is killed and the cell marked failed",
        )
        p.add_argument(
            "--pause-file",
            help="while this exists the script waits between runs (default OUT/PAUSE)",
        )
        p.add_argument("--pause-poll-secs", type=float, default=10.0)
        p.add_argument(
            "--lock",
            default=os.path.join(tempfile.gettempdir(), "ferric-bench-scaling-ab.lock"),
            help="one benchmark job at a time",
        )

    s = sub.add_parser("scaling", help="thread scaling per method family")
    common(s)
    s.add_argument("--bin", default=str(REPO / "target/release/ferric"))
    s.add_argument("--threads", default="1,2,4,6")
    s.add_argument("--runs", type=int, default=3, help="clean runs per (case, threads)")
    a = sub.add_parser("ab", help="two binaries, interleaved, on the same inputs")
    common(a)
    a.add_argument("--bin-a", required=True)
    a.add_argument("--bin-b", required=True)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--runs", type=int, default=5, help="clean pairs per case")
    a.add_argument(
        "--energy-tol",
        type=float,
        default=1e-6,
        help="max |E_A - E_B| in Hartree (default 1e-6)",
    )
    a.add_argument(
        "--noise-z",
        type=float,
        default=3.0,
        help="a difference must exceed z standard errors of the median",
    )
    a.add_argument(
        "--allow-energy-mismatch",
        action="store_true",
        help="print the timing verdict even when energies disagree (still flagged)",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mode in (None, "list"):
        print_plan(list(CASES), args, "list")
        return 0
    cases = select_cases(args.cases)
    if not args.run:
        print_plan(cases, args, args.mode)
        return 0
    if args.mode == "scaling":
        run_scaling(args)
    else:
        run_ab(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
