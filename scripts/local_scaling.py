#!/usr/bin/env python3
"""One point of the local-correlation scaling study per process.

    local_scaling.py point XYZ METHOD EPS [--route direct|trivial|incore] ...
    local_scaling.py anchor XYZ [--eps 1e-4] --json OUT
    local_scaling.py sweep XYZ... --json OUT [--eps-list 1e-3 1e-4 1e-5]

METHOD is mp2, drpa, linlccd-hh, linlccd, ccd, lccsd or ccsd. ferric has no
canonical LCCSD: its route "canonical" is the local one at eps 0. ccsd is
canonical only and is left out of a sweep unless named. `point` prints one JSON line:
energy, kept fraction, wall time of the call (SCF included), peak resident
memory, the [timing] stages and the load average. `anchor` compares the direct
route with every locality map at its no-op limit against the in-core route.
`sweep` runs every system, method, scheme and eps, one subprocess at a time,
appends to OUT and skips what OUT already holds: per system and method first
the canonical in-core energy (route "canonical"), then the direct points, then
up to
--incore-max carbons every scheme in core at eps 1e-4, and at every eps where
the direct route failed. Each point is capped at --cap-gb; one that does not
fit is recorded as failed.
"""

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time

TRIVIAL = {
    "aux_radius": 1e6,
    "virt_radius": 1e6,
    "ao_tail": 0.0,
    "schwarz_skip": 0.0,
    "gate_cal": "off",
}
METHODS = ("mp2", "drpa", "linlccd-hh", "linlccd", "ccd", "lccsd", "ccsd")
# name: (localization, lambda_boys)
SCHEMES = {
    "boys": ("boys", None),
    "boys-l0": ("boys", 0.0),
    "pm": ("pipek-mezey", None),
    "pm-lowdin": ("pipek-mezey-lowdin", None),
    "ibo": ("ibo", None),
    "cholesky": ("cholesky", None),
}


def run_point(a):
    import ferric

    mol = ferric.Molecule.from_xyz(a.xyz)
    bs = ferric.BasisSet.bundled(a.basis)
    ax = ferric.BasisSet.bundled(a.aux)
    # one frozen 1s per C, N and O
    with open(a.xyz) as fh:
        atoms = fh.read().split("\n")[2:]
    nc = sum(1 for at in atoms if at.split() and at.split()[0] in ("C", "N", "O"))
    kw = {"frozen_core": nc, "memory_budget_gb": a.memory_gb}
    if a.route == "canonical" and a.method == "lccsd":
        kw["eps"] = 0.0
    if a.route != "canonical":
        kw.update(local="amplitude-threshold", eps=a.eps)
        if a.localization != "boys":
            kw["localization"] = a.localization
        if a.lambda_boys is not None:
            kw["lambda_boys"] = a.lambda_boys
    if a.route in ("direct", "trivial"):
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
    elif a.method == "lccsd":
        kw.pop("local", None)
        r = ferric.run_lccsd(mol, bs, ax, **kw)
        e, local = r.correlation_energy, r.local
    elif a.method == "ccsd":
        if a.route != "canonical":
            raise ValueError("ccsd runs on the canonical route only")
        e, local = ferric.run_ccsd(mol, bs, ax, **kw).correlation_energy, None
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
        "keep_fraction": 1.0 if local is None else local["keep_fraction"],
        "local": None if local is None else dict(local),
        "load": round(os.getloadavg()[0], 1),
        "threads": int(os.environ.get("RAYON_NUM_THREADS", "0")),
        "wall_s": round(wall, 2),
        "peak_rss_gb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 3
        ),
    }


def spawn(args, timeout=None, cap_gb=None):
    """`point` in a subprocess, with its stage timings. With `cap_gb` it runs
    in its own cgroup (systemd) with that much memory and no swap, so a point
    that does not fit is killed instead of paging the box."""
    cap = []
    if cap_gb:
        cap = ["systemd-run", "--user", "--scope", "-q"]
        cap += ["-p", f"MemoryMax={int(cap_gb * 1024)}M", "-p", "MemorySwapMax=0"]
    env = dict(os.environ, FERRIC_TIMING="1", OPENBLAS_NUM_THREADS="1")
    try:
        p = subprocess.run(
            [*cap, sys.executable, __file__, "point", *args],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"failed": f"over {timeout} s", "args": args}
    stages = {}
    for label, ms in re.findall(r"\[timing\] (.+?)\s+([\d.]+) ms", p.stderr):
        stages[label.strip()] = round(stages.get(label.strip(), 0.0) + float(ms), 1)
    if p.returncode in (-9, 137):
        why = f"killed at the {cap_gb} GB memory cap"
        return {"failed": why, "args": args, "stages_ms": stages}
    if p.returncode != 0:
        tail = p.stderr.strip().split("\n")
        errors = [t for t in tail if "Error" in t or "error" in t]
        return {"failed": (errors or tail)[-1][:400], "args": args}
    row = json.loads(p.stdout.strip().split("\n")[-1])
    row["stages_ms"] = stages
    return row


def identity(row):
    """What makes two sweep rows the same calculation. `None` for a row that
    does not record its bases, which therefore matches nothing."""
    fields = ("xyz", "method", "route", "scheme", "eps", "basis", "aux")
    if any(f not in row for f in fields):
        return None
    return tuple(row[f] for f in fields)


def sweep(a):
    done = {}
    if os.path.exists(a.json):
        with open(a.json) as fh:
            rows = map(json.loads, fh)
            done = {identity(r): "failed" not in r for r in rows}

    def run(xyz, method, route, scheme, eps):
        key = f"{xyz} {method} {route} {scheme} {eps!r} {a.basis}/{a.aux}"
        point = dict(xyz=xyz, method=method, route=route, scheme=scheme)
        point.update(eps=eps, basis=a.basis, aux=a.aux)
        if identity(point) in done:
            return done[identity(point)]
        args = [xyz, method, str(eps), "--route", route]
        args += ["--basis", a.basis, "--aux", a.aux, "--memory-gb", str(a.memory_gb)]
        localization, lambda_boys = SCHEMES[scheme]
        args += ["--localization", localization]
        if lambda_boys is not None:
            args += ["--lambda-boys", str(lambda_boys)]
        row = spawn(args, a.timeout, a.cap_gb)
        row.update(point, key=key)
        with open(a.json, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        done[identity(point)] = "failed" not in row
        state = row.get("failed") or (
            f"E={row['e_corr']:.10f} kept={row['keep_fraction']:.4f} "
            f"{row['wall_s']}s {row['peak_rss_gb']}GB"
        )
        print(f"{key}: {state}", flush=True)
        return done[identity(point)]

    for xyz in a.systems:
        carbons = int(re.sub(r"\D", "", os.path.basename(xyz)) or 0)
        for method in a.methods:
            run(xyz, method, "canonical", "boys", 0.0)
            if method == "ccsd":
                continue
            for scheme in SCHEMES:
                ok = [run(xyz, method, "direct", scheme, e) for e in a.eps_list]
                if carbons > a.incore_max:
                    continue
                # in core at one eps beside the direct points; at every eps
                # where the direct route did not run
                for eps in a.eps_list if not all(ok) else [1e-4]:
                    run(xyz, method, "incore", scheme, eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["point", "anchor", "sweep"])
    ap.add_argument("rest", nargs="+", help="XYZ [METHOD EPS], or systems of sweep")
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--eps-list", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    ap.add_argument(
        "--route",
        default="direct",
        choices=["direct", "trivial", "incore", "canonical"],
    )
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:-1]))
    ap.add_argument("--incore-max", type=int, default=12)
    ap.add_argument("--cap-gb", type=float, default=8.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--memory-gb", type=float, default=6.0)
    ap.add_argument("--basis", default="6-31g")
    ap.add_argument("--aux", default="cc-pvdz-ri")
    ap.add_argument("--localization", default="boys")
    ap.add_argument("--lambda-boys", type=float)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.mode == "sweep":
        a.systems = a.rest
        sweep(a)
        return
    a.xyz = a.rest[0]
    if a.mode == "point":
        a.method = a.rest[1]
        if len(a.rest) > 2:
            a.eps = float(a.rest[2])
        print(json.dumps(run_point(a)))
        return
    options = ["--basis", a.basis, "--aux", a.aux, "--memory-gb", str(a.memory_gb)]
    options += ["--localization", a.localization]
    if a.lambda_boys is not None:
        options += ["--lambda-boys", str(a.lambda_boys)]
    for method in a.methods:
        rows = [
            spawn(
                [a.xyz, method, str(a.eps), "--route", route, *options],
                a.timeout,
                a.cap_gb,
            )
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
