#!/usr/bin/env python3
"""Check the kernel sets the OpenBLAS bundled in an INSTALLED ferric wheel runs.

    python check_wheel_openblas_kernels.py

The Linux wheel's OpenBLAS dispatches at load time between two kernel sets,
Haswell (AVX2) and SkylakeX (AVX-512) (wheels.yml, build-native-deps). This
check runs the configurations the wheel actually uses, each in a fresh
process (OPENBLAS_CORETYPE is read once, when the library loads), and in each
compares against NumPy's own BLAS:

1. DGEMM at four shapes (one is the 48-atom RI-MP2 pair GEMM), DSYRK, DPOTRF
   and DSYEVD, at 1, 2 and 4 OpenBLAS threads, to 1e-10 relative;
2. a two-water RI-MP2/def2-SVP energy from ferric itself, to 1e-8 Ha of the
   reference (PySCF 2.15.1 agrees to 1e-7 Ha, launch pack 2026-12-19).

The configurations:

- unforced: the set the library picks on this runner, which must be SkylakeX
  on a CPU with AVX-512 and Haswell on one without;
- with AVX-512 only, ``OPENBLAS_CORETYPE=Cooperlake``, which must report
  SkylakeX: the set Zen 4 and Sapphire Rapids receive (OpenBLAS detects them
  as Cooperlake / SapphireRapids and, neither being compiled, remaps them),
  and COOPERLAKE itself must never be in the wheel (OpenBLAS 0.3.20's
  COOPERLAKE DGEMM was the 2026-08-28 CI incident);
- without AVX-512 only, ``OPENBLAS_CORETYPE=Excavator``, which must report
  Haswell: AMD Excavator has AVX2, and the 0.3.27-excavator-haswell patch
  maps it to Haswell (unpatched, a HASWELL/SKYLAKEX list gives it the SSE3
  Prescott set). Not run with AVX-512, where it would force Haswell (below).

Forcing Haswell on a CPU with AVX-512 is NOT checked, because the wheel never
does it and it is not supported: on one AMD Zen 4 (EPYC 9V74) and one Zen 5
(EPYC 9V45) runner a forced-Haswell DGEMM in this OpenBLAS 0.3.27 build died
with SIGSEGV (wheels.yml runs 50597838187 and 50614464219, 2026-12-20), though
it passed on another 9V45 host and on Intel AVX-512; root cause not found.
The unforced sets passed on every host.

The library also must report DYNAMIC_ARCH in ``openblas_get_config()``.

Needs NumPy (a ferric dependency). Run it outside any ferric source tree.
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile

# Two waters 2.85 Å apart (the launch pack's water chain, n = 2).
WATER2_XYZ = """6
water dimer chain
O 0.00000000 0.00000000 0.00000000
H 0.95720000 0.00000000 0.00000000
H -0.23998700 0.92662700 0.00000000
O 2.85000000 0.00000000 0.00000000
H 3.80720000 0.00000000 0.00000000
H 2.61001300 0.92662700 0.00000000
"""
WATER2_TOML = """[molecule]
xyz = "w2.xyz"

[basis]
name = "def2-svp"

[method]
kind = "rimp2"

[mp2]
auxbasis = "def2-svp-rifit"

[scf]
max_iter = 200
energy_conv = 1e-8
density_conv = 1e-7
df_j_aux = "def2-universal-jkfit"
df_k_aux = "def2-universal-jkfit"
"""
# ferric 0.1.0rc15 and main (2026-12-19) on Haswell and SkylakeX kernels.
WATER2_REF = -152.332318379
ENERGY_TOL = 1e-8
BLAS_TOL = 1e-10


def bundled_openblas() -> str:
    import ferric  # loads the bundled OpenBLAS (as a dependency of the extension)

    pkg = os.path.dirname(os.path.abspath(ferric.__file__))
    site = os.path.dirname(pkg)
    patterns = [
        os.path.join(site, "ferric.libs", "*openblas*"),  # auditwheel, delvewheel
        os.path.join(pkg, ".dylibs", "*openblas*"),  # delocate
    ]
    found = sorted(p for pat in patterns for p in glob.glob(pat))
    if len(found) != 1:
        raise SystemExit(f"FAIL: expected one bundled OpenBLAS, found {found}")
    return found[0]


def has_avx512() -> bool:
    try:
        with open("/proc/cpuinfo") as f:
            return any(line.startswith("flags") and " avx512f" in line for line in f)
    except OSError:
        return False


def child(path: str) -> int:
    """Runs in a process whose OPENBLAS_CORETYPE is already set."""
    import numpy as np

    # The grafted library carries no RPATH: its own dependencies (the
    # renamed libgfortran/libquadmath next to it) are found only through the
    # extension's, so load it the way ferric does, by importing ferric first.
    import ferric  # noqa: F401

    lib = ctypes.CDLL(path)
    lib.openblas_get_corename.restype = ctypes.c_char_p
    lib.openblas_get_config.restype = ctypes.c_char_p
    lib.openblas_set_num_threads.argtypes = [ctypes.c_int]
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)

    def ptr(a):
        return a.ctypes.data_as(dp)

    def by(v):
        return ctypes.byref(v)

    rng = np.random.default_rng(7)
    worst: dict[str, float] = {}

    def stage(text: str) -> None:
        print(f"  [{text}]", file=sys.stderr, flush=True)

    stage(f"core {lib.openblas_get_corename().decode()}")

    def rec(name: str, err: float) -> None:
        # max() keeps the old value when err is NaN, so a NaN result would
        # read as a pass: count anything non-finite as an infinite error.
        if not math.isfinite(err):
            err = math.inf
        worst[name] = max(worst.get(name, 0.0), err)

    uplo = ctypes.c_char(b"L")
    jobz = ctypes.c_char(b"V")
    for nt in (1, 2, 4):
        lib.openblas_set_num_threads(nt)
        for m, n, k in [
            (1000, 700, 900),
            (304, 24320, 1216),
            (37, 513, 2049),
            (1500, 1500, 1500),
        ]:
            a = np.asfortranarray(rng.standard_normal((m, k)))
            b = np.asfortranarray(rng.standard_normal((k, n)))
            c = np.zeros((m, n), order="F")
            stage(f"dgemm {m}x{n}x{k}, {nt} threads")
            lib.cblas_dgemm(
                102,
                111,
                111,
                m,
                n,
                k,
                ctypes.c_double(1.0),
                ptr(a),
                m,
                ptr(b),
                k,
                ctypes.c_double(0.0),
                ptr(c),
                m,
            )
            ref = a @ b
            rec("dgemm", float(np.abs(c - ref).max() / np.abs(ref).max()))
        n, k = 1200, 900
        a = np.asfortranarray(rng.standard_normal((n, k)))
        c = np.zeros((n, n), order="F")
        stage(f"dsyrk, {nt} threads")
        lib.cblas_dsyrk(
            102,
            121,
            111,
            n,
            k,
            ctypes.c_double(1.0),
            ptr(a),
            n,
            ctypes.c_double(0.0),
            ptr(c),
            n,
        )
        ref = a @ a.T
        rec("dsyrk", float(np.abs(np.triu(c) - np.triu(ref)).max() / np.abs(ref).max()))
        spd = ref + n * np.eye(n)
        s = np.asfortranarray(spd)
        nn, info = ctypes.c_int(n), ctypes.c_int(0)
        stage(f"dpotrf, {nt} threads")
        lib.dpotrf_(by(uplo), by(nn), ptr(s), by(nn), by(info))
        low = np.tril(s)
        rec(
            "dpotrf",
            float(np.abs(low @ low.T - spd).max() / np.abs(spd).max())
            if info.value == 0
            else float("inf"),
        )
        h0 = rng.standard_normal((n, n))
        h0 = h0 + h0.T
        h = np.asfortranarray(h0)
        w = np.zeros(n)
        wq = np.zeros(1)
        iwq = np.zeros(1, dtype=np.int32)
        m1 = ctypes.c_int(-1)
        stage(f"dsyevd, {nt} threads")
        lib.dsyevd_(
            by(jobz),
            by(uplo),
            by(nn),
            ptr(h),
            by(nn),
            ptr(w),
            ptr(wq),
            by(m1),
            iwq.ctypes.data_as(ip),
            by(m1),
            by(info),
        )
        work = np.zeros(int(wq[0]))
        iwork = np.zeros(int(iwq[0]), dtype=np.int32)
        lw, liw = ctypes.c_int(work.size), ctypes.c_int(iwork.size)
        lib.dsyevd_(
            by(jobz),
            by(uplo),
            by(nn),
            ptr(h),
            by(nn),
            ptr(w),
            ptr(work),
            by(lw),
            iwork.ctypes.data_as(ip),
            by(liw),
            by(info),
        )
        if info.value != 0:
            rec("dsyevd", float("inf"))
        else:
            rec("dsyevd", float(np.abs(h0 @ h - h * w).max() / np.abs(w).max()))
            rec("dsyevd_orth", float(np.abs(h.T @ h - np.eye(n)).max()))
    print(
        json.dumps(
            {
                "core": lib.openblas_get_corename().decode(),
                "config": lib.openblas_get_config().decode(),
                "worst": worst,
            }
        )
    )
    return 0


def exit_text(code: int) -> str:
    """'exited 1', or 'killed by SIGSEGV' for a negative return code."""
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exited {code}"


def ferric_cli() -> str:
    """The wheel's console script: next to this interpreter, else on PATH."""
    here = os.path.join(os.path.dirname(sys.executable), "ferric")
    found = here if os.path.exists(here) else shutil.which("ferric")
    if not found:
        raise SystemExit("FAIL: the ferric console script is not installed")
    return found


def ferric_energy(env: dict[str, str]) -> tuple[float | None, str]:
    """The RI-MP2 total energy, or None and the end of ferric's output."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "w2.xyz"), "w") as f:
            f.write(WATER2_XYZ)
        with open(os.path.join(d, "w2.toml"), "w") as f:
            f.write(WATER2_TOML)
        res = subprocess.run(
            [ferric_cli(), "w2.toml"], cwd=d, env=env, text=True, capture_output=True
        )
    for line in res.stdout.splitlines():
        parts = line.split()
        if res.returncode == 0 and parts[:2] == ["Total", "="]:
            return float(parts[2]), ""
    tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-5:])
    return None, f"ferric exited {res.returncode}: {tail}"


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    if argv[:1] == ["--child"]:
        return child(argv[1])
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    path = bundled_openblas()
    avx512 = has_avx512()
    # (OPENBLAS_CORETYPE, or None for unforced; the core it must run)
    runs: list[tuple[str | None, str]] = [(None, "SkylakeX" if avx512 else "Haswell")]
    if avx512:
        runs.append(("Cooperlake", "SkylakeX"))
    else:
        runs.append(("Excavator", "Haswell"))
        print(
            "::notice::no AVX-512 on this runner: the SkylakeX kernel set is not exercised here"
        )

    failures = []
    for forced, expect in runs:
        env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"}
        env["OPENBLAS_NUM_THREADS"] = "1"
        if forced is not None:
            env["OPENBLAS_CORETYPE"] = forced
        label = f"OPENBLAS_CORETYPE={forced}" if forced else "unforced"
        res = subprocess.run(
            [
                sys.executable,
                "-X",
                "faulthandler",
                os.path.abspath(__file__),
                "--child",
                path,
            ],
            env=env,
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            failures.append(f"{label}: child {exit_text(res.returncode)}\n{res.stderr}")
            continue
        r = json.loads(res.stdout.strip().splitlines()[-1])
        print(
            f"{label}: core {r['core']}; "
            + ", ".join(f"{k} {v:.1e}" for k, v in r["worst"].items())
        )
        if "DYNAMIC_ARCH" not in r["config"]:
            failures.append(f"not a DYNAMIC_ARCH build: {r['config']!r}")
        if r["core"].lower() != expect.lower():
            failures.append(f"{label} ran core {r['core']}, expected {expect}")
        bad = {k: v for k, v in r["worst"].items() if not v < BLAS_TOL}
        if bad:
            failures.append(
                f"{label}: BLAS/LAPACK off by more than {BLAS_TOL:g}: {bad}"
            )
        e, why = ferric_energy(env)
        if e is None:
            failures.append(f"{label}: two-water RI-MP2 failed: {why}")
            continue
        print(
            f"{label}: two-water RI-MP2 {e:.10f} Ha "
            f"(reference {WATER2_REF:.10f}, |diff| {abs(e - WATER2_REF):.1e})"
        )
        if not abs(e - WATER2_REF) < ENERGY_TOL:
            failures.append(
                f"{label}: RI-MP2 energy {e:.10f} differs from {WATER2_REF:.10f}"
            )

    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("Bundled OpenBLAS kernel sets OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
