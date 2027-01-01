#!/usr/bin/env python3
"""One point of the local-correlation scaling study per process.

    local_scaling.py point XYZ METHOD EPS [--route direct|trivial|incore] ...
    local_scaling.py anchor XYZ [--eps 1e-4] --json OUT

METHOD is mp2, drpa, linlccd-hh, linlccd or ccd. `point` prints one JSON line:
energy, kept fraction, wall time of the call (SCF included), the seconds of the
RI-JK SCF alone, peak resident memory, and the [timing] stages of the direct
routes. `anchor` compares the direct route with every locality map at its no-op
limit against the in-core route, for each method, in subprocesses.
"""

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time

TRIVIAL = dict(
    aux_radius=1e6, virt_radius=1e6, ao_tail=0.0, schwarz_skip=0.0, gate_cal="off"
)
METHODS = ("mp2", "drpa", "linlccd-hh", "linlccd", "ccd")


def run_point(a):
    import ferric

    mol = ferric.Molecule.from_xyz(a.xyz)
    bs = ferric.BasisSet.bundled(a.basis)
    ax = ferric.BasisSet.bundled(a.aux)
    # one frozen 1s per C, N and O
    nc = sum(
        1
        for line in open(a.xyz).read().split("\n")[2:]
        if line.split() and line.split()[0] in ("C", "N", "O")
    )
    kw = dict(local="amplitude-threshold", eps=a.eps, frozen_core=nc)
    if a.localization != "boys":
        kw["localization"] = a.localization
    if a.lambda_boys is not None:
        kw["lambda_boys"] = a.lambda_boys
    if a.route != "incore":
        kw["integral_direct"] = True
    if a.route == "trivial":
        kw.update(TRIVIAL)
    t0 = time.time()
    if a.method == "mp2":
        r = ferric.run_rimp2(mol, bs, ax, **kw)
        e, local = r.mp2_corr, r.local
    elif a.method == "ccd":
        r = ferric.run_ccd(mol, bs, ax, **kw)
        e, local = r.correlation_energy, r.local
    elif a.method == "drpa":
        r = ferric.run_drpa(mol, bs, ax, **kw)
        e, local = r["e_corr"], r["local"]
    else:
        variant = "full" if a.method == "linlccd" else "hh"
        r = ferric.run_linlccd(mol, bs, ax, variant, **kw)
        e, local = r["e_corr"], r["local"]
    wall = time.time() - t0
    return {
        "xyz": a.xyz,
        "method": a.method,
        "eps": a.eps,
        "route": a.route,
        "basis": a.basis,
        "aux": a.aux,
        "localization": a.localization,
        "lambda_boys": a.lambda_boys,
        "frozen_core": nc,
        "e_corr": e,
        "keep_fraction": local["keep_fraction"],
        "wall_s": round(wall, 2),
        "peak_rss_gb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 3
        ),
    }


def spawn(args):
    """`point` in a subprocess, with its stage timings."""
    env = dict(os.environ, FERRIC_TIMING="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run(
        [sys.executable, __file__, "point", *args],
        capture_output=True,
        text=True,
        env=env,
    )
    if p.returncode != 0:
        return {"failed": p.stderr.strip().split("\n")[-1], "args": args}
    row = json.loads(p.stdout.strip().split("\n")[-1])
    stages = re.findall(r"\[timing\] (.*?direct.*?)\s+([\d.]+) ms", p.stderr)
    row["stages_ms"] = {k.strip(): float(v) for k, v in stages}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["point", "anchor"])
    ap.add_argument("xyz")
    ap.add_argument("method", nargs="?", choices=METHODS)
    ap.add_argument("eps_pos", nargs="?", type=float)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument(
        "--route", default="direct", choices=["direct", "trivial", "incore"]
    )
    ap.add_argument("--basis", default="6-31g")
    ap.add_argument("--aux", default="cc-pvdz-ri")
    ap.add_argument("--localization", default="boys")
    ap.add_argument("--lambda-boys", type=float)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.eps_pos is not None:
        a.eps = a.eps_pos
    if a.mode == "point":
        print(json.dumps(run_point(a)))
        return
    for method in METHODS:
        rows = [
            spawn([a.xyz, method, str(a.eps), "--route", route])
            for route in ("incore", "trivial", "direct")
        ]
        if any("failed" in r for r in rows):
            print(method, [r.get("failed") for r in rows])
            continue
        inc, tri, prod = (r["e_corr"] for r in rows)
        print(
            f"{method:11s} incore {inc:.10f}  trivial-incore {tri - inc:+.2e}  "
            f"production-incore {prod - inc:+.2e}",
            flush=True,
        )
        if a.json:
            with open(a.json, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
