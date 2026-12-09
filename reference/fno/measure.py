#!/usr/bin/env python3
"""Reproduce the FNO + DeltaMP2 measurements in this directory.

    python3 reference/fno/measure.py accuracy [system ...]   # runs ferric, writes runs/
    python3 reference/fno/measure.py stages                  # CCSD and (T) stage times
    python3 reference/fno/measure.py summary reference/fno/accuracy_cc-pvtz.jsonl
    python3 reference/fno/measure.py reaction reference/fno/accuracy_cc-pvtz.jsonl

`accuracy` and `stages` need the release `ferric` binary of this checkout and print
one JSON line per run. `summary` and `reaction` read those lines.
"""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV = {
    **os.environ,
    "LIBINT2_PREFIX": "/opt/libint2",
    "LIBXC_PREFIX": "/opt/libxc",
    "LD_LIBRARY_PATH": "/opt/libint2/lib:/opt/libxc/lib",
}
CRITERIA = [
    None,
    ("fno_threshold", "1e-5"),
    ("fno_threshold", "1e-4"),
    ("fno_threshold", "3e-4"),
    ("fno_retained", "0.999"),
    ("fno_retained", "0.995"),
    ("fno_retained", "0.99"),
]
TAGS = ["thr1e-5", "thr1e-4", "thr3e-4", "ret0.999", "ret0.995", "ret0.99"]
TZ_SYSTEMS = ["h2", "hf", "water", "nh3", "n2", "h2co", "ch3oh", "c2h4", "c2h6"]
STAGE_SYSTEMS = [
    ("benzene", "cc-pvdz"),
    ("c2h6", "cc-pvtz"),
    ("thiel_set/furan", "cc-pvdz"),
]
MH = 1e3


def tag_of(crit):
    if crit is None:
        return "full"
    return ("thr" if crit[0] == "fno_threshold" else "ret") + crit[1]


def write_input(path, xyz, basis, crit):
    body = (
        f'[molecule]\nxyz = "{ROOT}/testdata/molecules/{xyz}.xyz"\n'
        f'[basis]\nname = "{basis}"\n[method]\nkind = "ccsd(t)"\n'
        f'[mp2]\nauxbasis = "{basis}-ri"\nfrozen_core = "auto"\n'
    )
    if crit:
        body += f"[cc]\n{crit[0]} = {crit[1]}\n"
    path.write_text(body)


def run_ferric(toml, log, extra_env=None):
    start = time.time()
    cmd = [str(ROOT / "target/release/ferric"), "--json", str(log), str(toml)]
    proc = subprocess.run(
        cmd,
        env={**ENV, **(extra_env or {})},
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    if proc.returncode != 0:
        sys.exit(
            f"ferric failed on {toml} (exit {proc.returncode}); no measurement written\n"
            f"{proc.stderr}"
        )
    return proc, time.time() - start


def accuracy(systems):
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    for xyz in systems or TZ_SYSTEMS:
        for crit in CRITERIA:
            tag = f"{xyz.replace('/', '_')}_cc-pvtz_{tag_of(crit)}"
            toml, log = out / f"{tag}.toml", out / f"{tag}.jsonl"
            write_input(toml, xyz, "cc-pvtz", crit)
            _, sec = run_ferric(toml, log)
            result = None
            for line in log.read_text().splitlines():
                rec = json.loads(line)
                if rec["record"] == "result":
                    result = rec["components"]
            if result is None:
                sys.exit(f"{log} has no result record; no measurement written")
            row = {
                "tag": tag,
                "sys": xyz,
                "sec": sec,
                "ccsd": result["e_ccsd_corr"],
                "t": result["e_t"],
                "scf": result["e_scf_reference"],
                "fno": result.get("fno"),
            }
            print(json.dumps(row), flush=True)


def stages():
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    for xyz, basis in STAGE_SYSTEMS:
        for crit in (None, *CRITERIA[4:]):
            tag = xyz.replace("/", "_") + "_" + (crit[1] if crit else "full")
            toml, log = out / f"ct_{tag}.toml", out / f"ct_{tag}.jsonl"
            write_input(toml, xyz, basis, crit)
            proc, wall = run_ferric(toml, log, {"FERRIC_TIMING": "1"})
            totals, block = {}, None
            for line in proc.stderr.splitlines():
                head = re.search(
                    r"\[timing\] (closed-shell CCSD|closed-shell \(T\)) phase", line
                )
                if head:
                    block = head.group(1)
                tot = re.search(r"TOTAL \(timed phases\)\s+([\d.]+)", line)
                if tot and block:
                    totals[block] = float(tot.group(1))
                    block = None
            total = re.search(r"Total\s+=\s+(-?[\d.]+)", proc.stdout)
            kept = re.search(r"kept (\d+) of (\d+)", proc.stderr)
            row = {
                "tag": tag,
                "wall": round(wall, 1),
                "ccsd": totals.get("closed-shell CCSD"),
                "t": totals.get("closed-shell (T)"),
                "nv": kept.groups() if kept else None,
                "total": float(total.group(1)) if total else None,
            }
            print(json.dumps(row), flush=True)


def load(paths):
    by = defaultdict(dict)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                by[row["sys"]][row["tag"].rsplit("_", 1)[1]] = row
    return by


def summary(paths):
    by = load(paths)
    print("system  nv  " + "  ".join(TAGS) + "   (virtuals kept / error in mHa)")
    # Committed systems first, in their order, then any extra system the input holds.
    for xyz in [x for x in TZ_SYSTEMS if x in by] + sorted(set(by) - set(TZ_SYSTEMS)):
        ref = by[xyz]["full"]
        e_ref = ref["ccsd"] + ref["t"]
        cells = []
        for tag in TAGS:
            row = by[xyz][tag]
            cells.append(
                f"{row['fno']['nv_kept']}/{(row['ccsd'] + row['t'] - e_ref) * MH:+.2f}"
            )
        print(f"{xyz:6s} {by[xyz][TAGS[0]]['fno']['nv_full']:3d}  " + "  ".join(cells))
    print(
        "\ncriterion  mean|err| max|err| | without ΔMP2: mean max | kept mean min max sd"
    )
    for tag in TAGS:
        errs, raw, kept, mp2s, ccsds = [], [], [], [], []
        for xyz, rows in by.items():
            ref = rows["full"]
            fno = rows[tag]["fno"]
            err = (rows[tag]["ccsd"] + rows[tag]["t"] - ref["ccsd"] - ref["t"]) * MH
            errs.append(abs(err))
            raw.append(abs(err - fno["delta_mp2"] * MH))
            kept.append(fno["nv_kept"] / fno["nv_full"])
            row = rows[tag]
            ratio_mp2 = fno["e_mp2_full"] / fno["e_mp2_kept"]
            ratio_ccsd = row["ccsd"] / (row["ccsd"] - fno["delta_mp2"])
            e_ref = ref["ccsd"] + ref["t"]
            mp2s.append(abs(row["ccsd"] + row["t"] * ratio_mp2 - e_ref) * MH)
            ccsds.append(abs(row["ccsd"] + row["t"] * ratio_ccsd - e_ref) * MH)
        print(
            f"{tag:9s} {statistics.mean(errs):.3f} {max(errs):.3f} | "
            f"{statistics.mean(raw):.2f} {max(raw):.2f} | "
            f"{statistics.mean(kept):.2f} {min(kept):.2f} {max(kept):.2f} {statistics.pstdev(kept):.3f} | "
            f"{statistics.mean(mp2s):.3f} / {statistics.mean(ccsds):.3f}"
        )


def reaction(paths):
    by = load(paths)
    kcal = 627.5095

    def energy(xyz, tag):
        row = by[xyz][tag]
        return row["scf"] + row["ccsd"] + row["t"]

    def dh(tag):
        return energy("c2h6", tag) - energy("c2h4", tag) - energy("h2", tag)

    ref = dh("full")
    print(f"C2H4 + H2 -> C2H6, cc-pVTZ: canonical {ref * kcal:.3f} kcal/mol")
    for tag in TAGS:
        print(f"{tag:9s} {dh(tag) * kcal:9.3f}  error {(dh(tag) - ref) * kcal:+.3f}")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "accuracy":
        accuracy(args)
    elif cmd == "stages":
        stages()
    elif cmd == "summary":
        summary(args)
    elif cmd == "reaction":
        reaction(args)
    else:
        print(__doc__)
        sys.exit(2)
