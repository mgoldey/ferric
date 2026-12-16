"""Peak-RSS and per-phase memory probe for one ferric KS-DFT SCF.

usage: memprobe.py N [--budget GB] [--variant NAME] [--dt S] [--out JSON]

Runs ferric.run_dft on testdata/molecules/alkane_N.xyz (def2-SVP) while a
thread samples /proc/self/status (VmRSS, VmHWM) and ferric's process memory
pool (outstanding bytes and the per-label occupancy report) every `dt`
seconds. stderr is captured line by line with a timestamp, so the ferric
notes ([jk_storage], [scf-ladder], tier drops ...) mark the phases on the
RSS time series. Prints one JSON summary line (prefixed SUMMARY) and writes
the full trace to --out.

Run with OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 (see run_sweep.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import ferric

ROOT = Path(__file__).resolve().parents[2]

# name -> (functional, run_dft kwargs)
VARIANTS = {
    # the failing call
    "wb97x_link": ("HYB_GGA_XC_WB97X", dict(rsh_sr_exchange="link", screening="csb")),
    # SR/LR both fitted (two DF-K bands)
    "wb97x_fitted": ("HYB_GGA_XC_WB97X", dict()),
    # global hybrid: one RI-K band at omega = 0
    "pbe0": ("HYB_GGA_XC_PBEH", dict()),
    # pure GGA: RI-J + XC only
    "pbe": ("PBE", dict()),
    # the failing call on a small grid (XC share)
    "wb97x_link_smallgrid": (
        "HYB_GGA_XC_WB97X",
        dict(rsh_sr_exchange="link", screening="csb", grid_radial=40, grid_angular=110),
    ),
    # the failing call with the LR band stored f32
    "wb97x_link_f32": (
        "HYB_GGA_XC_WB97X",
        dict(rsh_sr_exchange="link", screening="csb", ri_k_precision="f32"),
    ),
    # the failing call with J exact (no RI-J tensor)
    "wb97x_link_noj": (
        "HYB_GGA_XC_WB97X",
        dict(rsh_sr_exchange="link", screening="csb", df_j_aux=""),
    ),
}


def status_kb(key: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    return -1


def mem_available_kb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return -1


# The machine is shared: abort this probe (not the other jobs) before the
# kernel OOM killer has to choose. Both the host's MemAvailable and the room
# left in this process's (v1) memory cgroup (limit less its anonymous memory)
# are watched: the OOM kills on the
# test box were the cgroup's, not the machine's.
GUARD_KB = int(float(os.environ.get("MEMPROBE_GUARD_GB", "1.5")) * 1e6)


def cgroup_v1_memory_dir() -> str | None:
    with open("/proc/self/cgroup") as f:
        for line in f:
            parts = line.strip().split(":", 2)
            if len(parts) == 3 and "memory" in parts[1].split(","):
                return "/sys/fs/cgroup/memory" + parts[2]
    return None


CG_DIR = cgroup_v1_memory_dir()


def cgroup_sample() -> dict:
    """The memory cgroup (v1) this probe is charged to: usage and its dirty pages."""
    if not CG_DIR:
        return {}
    out = {}
    try:
        with open(CG_DIR + "/memory.usage_in_bytes") as f:
            out["usage"] = int(f.read())
        with open(CG_DIR + "/memory.stat") as f:
            for line in f:
                k, v = line.split()
                if k in ("rss", "cache", "dirty", "writeback", "inactive_file"):
                    out[k] = int(v)
    except OSError:
        pass
    return out


def cg_limit_gb():
    try:
        with open(CG_DIR + "/memory.limit_in_bytes") as f:
            return int(f.read()) / 1e9
    except (OSError, TypeError):
        return None


def pool_state():
    try:
        return ferric.ferric._memory_pool_state()
    except Exception:  # noqa: BLE001 - informational only
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--variant", default="wb97x_link", choices=sorted(VARIANTS))
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{args.n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    nbf = bs.n_functions(mol)
    naux = ferric.BasisSet.bundled("def2-universal-jkfit").n_functions(mol)
    xc, kw = VARIANTS[args.variant]
    kw = dict(kw)
    if args.budget is not None:
        kw["memory_budget_gb"] = args.budget
    if args.max_iter is not None:
        kw["max_iter"] = args.max_iter

    # stderr -> pipe, timestamped by a reader thread, echoed to the real stderr
    t0 = time.perf_counter()
    real_err = os.dup(2)
    rfd, wfd = os.pipe()
    os.dup2(wfd, 2)
    os.close(wfd)
    lines: list[tuple[float, int, str]] = []

    def reader() -> None:
        buf = b""
        while True:
            chunk = os.read(rfd, 65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                ln, buf = buf.split(b"\n", 1)
                txt = ln.decode(errors="replace")
                lines.append((time.perf_counter() - t0, status_kb("VmRSS"), txt))
                os.write(real_err, ln + b"\n")

    samples: list[tuple[float, int, int]] = []  # t, rss kB, pool outstanding B
    cg_samples: list[tuple[float, dict]] = []
    peak_cg: dict = {}
    occ_changes: list[tuple[float, int, str]] = []  # t, rss kB, occupancy report
    peak = {"rss_kb": 0, "pool": 0, "occ_at_rss_peak": None, "occ_at_pool_peak": None, "t": 0.0}
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            rss = status_kb("VmRSS")
            cg_now = cgroup_sample()
            cg_room_kb = None
            if cg_now and cg_limit_gb():
                # anonymous memory only: page cache is reclaimed under pressure
                cg_room_kb = (cg_limit_gb() * 1e9 - cg_now.get("rss", 0)) / 1e3
            if mem_available_kb() < GUARD_KB or (cg_room_kb is not None and cg_room_kb < GUARD_KB):
                os.write(real_err, f"GUARD: MemAvailable below guard at rss {rss} kB\n".encode())
                print("SUMMARY " + json.dumps({"n": args.n, "variant": args.variant,
                      "budget_gb": args.budget, "error": "aborted by MemAvailable guard",
                      "peak_rss_gb": max(peak["rss_kb"], rss) * 1024 / 1e9,
                      "occ_at_rss_peak": peak["occ_at_rss_peak"]}), flush=True)
                if args.out:
                    Path(args.out).write_text(json.dumps({"aborted": True, "samples": samples,
                                                          "stderr": lines}))
                os._exit(3)
            st = pool_state()
            out = (st or {}).get("outstanding_bytes") or 0
            t = time.perf_counter() - t0
            samples.append((round(t, 3), rss, out))
            cg = cgroup_sample()
            if cg:
                cg_samples.append((round(t, 3), cg))
                for k in ("usage", "dirty", "writeback"):
                    peak_cg[k] = max(peak_cg.get(k, 0), cg.get(k, 0))
            occ = (st or {}).get("occupancy")
            body = occ.split("\n", 1)[-1] if occ else None
            if occ and (not occ_changes or occ_changes[-1][3] != body):
                occ_changes.append((round(t, 3), rss, occ, body))
            if rss > peak["rss_kb"]:
                peak.update(rss_kb=rss, t=t, occ_at_rss_peak=(st or {}).get("occupancy"))
            if out > peak["pool"]:
                peak.update(pool=out, occ_at_pool_peak=(st or {}).get("occupancy"))
            stop.wait(args.dt)

    th_r = threading.Thread(target=reader, daemon=True)
    th_s = threading.Thread(target=sampler, daemon=True)
    th_r.start()
    th_s.start()
    err = None
    t_start = time.perf_counter() - t0
    try:
        r = ferric.run_dft(mol, bs, xc, **kw)
        e, iters = r.total_energy, r.iterations
    except Exception as ex:  # noqa: BLE001 - record the failure
        err, e, iters = f"{type(ex).__name__}: {ex}", None, None
    wall = time.perf_counter() - t0 - t_start
    stop.set()
    th_s.join()
    os.dup2(real_err, 2)
    th_r.join(timeout=2)

    final_state = pool_state()
    summary = {
        "n": args.n,
        "variant": args.variant,
        "budget_gb": args.budget,
        "nbf": nbf,
        "naux_jkfit": naux,
        "energy": e,
        "iters": iters,
        "error": err,
        "wall_s": round(wall, 1),
        "vmhwm_gb": status_kb("VmHWM") / 1e6 * 1.024,
        "peak_rss_gb": peak["rss_kb"] * 1024 / 1e9,
        "peak_rss_t": round(peak["t"], 2),
        "pool_peak_gb": peak["pool"] / 1e9,
        "pool_capacity_gb": ((final_state or {}).get("capacity_bytes") or 0) / 1e9,
        "cgroup_peak_gb": {k: v / 1e9 for k, v in peak_cg.items()},
        "cgroup_limit_gb": cg_limit_gb(),
        "occ_at_rss_peak": peak["occ_at_rss_peak"],
        "occ_at_pool_peak": peak["occ_at_pool_peak"],
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({**summary, "samples": samples, "stderr": lines,
                                                "occupancy": [o[:3] for o in occ_changes],
                                                "cgroup": cg_samples[::10]}))


if __name__ == "__main__":
    sys.exit(main())
