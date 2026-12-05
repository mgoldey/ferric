"""Measure ferric's HAB11 hole-transfer couplings and their error statistics.

Not a reference generator: this runs FERRIC (run_cdft + cdft_coupling) over the
HAB11 set written by gen_cdft_hab11.py and compares with its literature table.
The numbers in site/src/reference/validation.md ("cDFT-ET coupling on molecular
dimers") come from this script's JSONL (committed as
testdata/reference/validation/cdft_hab11/ferric_measured_<commit>.jsonl).

    uv run --no-sync python scripts/validation/measure_cdft_hab11.py run OUT.jsonl \
        --functional HYB_GGA_XC_PBE50 [--basis 6-31+g*] [--level-shift 0.3]
    uv run --no-sync python scripts/validation/measure_cdft_hab11.py stats OUT.jsonl

Protocol (as the validation test): cation dimer, doublet; state a holds the
Becke population of monomer A at Z_A, state b monomer B at Z_B; SAD guess,
max_outer 80, scf_max_iter 300, lambda_tol 1e-5; RI-J and RI-K on
def2-universal-jkfit; default grids (weight operator 99x302, XC 75x110).
Resumable: a (system, d, functional, basis, level_shift) already in OUT is skipped.
Statistics: MRUE / MRSE (relative errors), mean signed log error, and beta from
a least-squares fit of ln|H_ab| over the four distances (|H| = A exp(-beta d/2)),
over the points that converged (failures are counted, not imputed).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOL = ROOT / "testdata" / "molecules" / "validation" / "hab11"
REF = (
    ROOT
    / "testdata"
    / "reference"
    / "validation"
    / "cdft_hab11"
    / "hab11_reference.json"
)
HA2MEV = 27211.386245988
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}
AUX = "def2-universal-jkfit"


def run(out: Path, functional: str, basis: str, level_shift: float | None) -> None:
    import ferric

    lit = json.loads(REF.read_text())
    done = set()
    if out.exists():
        done = {tuple(json.loads(x)["key"]) for x in out.read_text().splitlines()}
    for system in lit["systems"]:
        for d in lit["distances_A"]:
            key = (system, d, functional, basis, level_shift)
            if key in done:
                continue
            text = (MOL / f"{system}_d{d:.2f}.xyz").read_text()
            syms = [ln.split()[0] for ln in text.splitlines()[2:] if ln.strip()]
            n = len(syms) // 2
            rec = {"key": list(key)}
            t0 = time.time()
            try:
                mol = ferric.Molecule.from_xyz_string(text, 1, 2)
                bs = ferric.BasisSet.bundled(basis)
                kw = dict(
                    functional=functional,
                    guess="sad",
                    max_outer=80,
                    scf_max_iter=300,
                    lambda_tol=1e-5,
                    df_j_aux=AUX,
                    df_k_aux=AUX,
                )
                if level_shift is not None:
                    kw["level_shift"] = level_shift
                za = float(sum(Z[s] for s in syms[:n]))
                a = ferric.run_cdft(
                    mol, bs, [ferric.CdftConstraint(list(range(n)), za)], **kw
                )
                b = ferric.run_cdft(
                    mol, bs, [ferric.CdftConstraint(list(range(n, 2 * n)), za)], **kw
                )
                c = ferric.cdft_coupling(a, b)
                rec.update(
                    ok=True,
                    hab_meV=abs(c.h_ab) * HA2MEV,
                    s_ab=c.s_ab,
                    e_a=c.e_a,
                    e_b=c.e_b,
                    lambdas=[a.lambdas[0], b.lambdas[0]],
                )
            except Exception as exc:  # recorded, not imputed
                rec.update(
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    tb=traceback.format_exc()[-1500:],
                )
            rec["wall_s"] = time.time() - t0
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(system, d, rec.get("hab_meV"), rec.get("error", ""), flush=True)


def stats(out: Path) -> None:
    lit = json.loads(REF.read_text())
    dists = lit["distances_A"]
    groups: dict = {}
    for line in out.read_text().splitlines():
        r = json.loads(line)
        system, d, functional, basis, ls = r["key"]
        g = groups.setdefault((functional, basis, ls), {"ok": {}, "fail": 0})
        if r.get("ok"):
            g["ok"][(system, d)] = r["hab_meV"]
        else:
            g["fail"] += 1
    for (functional, basis, ls), g in sorted(groups.items(), key=str):
        pts = [
            (v, lit["systems"][s]["hab_meV"][dists.index(d)])
            for (s, d), v in g["ok"].items()
        ]
        if not pts:
            print(
                f"{functional} / {basis} (level_shift {ls}): n = 0 ok, {g['fail']} failed"
            )
            continue
        c, y = np.array(pts).T
        rel = (c - y) / y
        betas = []
        for s, row in lit["systems"].items():
            if all((s, d) in g["ok"] for d in dists):
                h = [g["ok"][(s, d)] for d in dists]
                betas.append(
                    (-2 * np.polyfit(dists, np.log(h), 1)[0], row["beta_per_A"])
                )
        bc, br = np.array(betas).T if betas else (np.array([]), np.array([]))
        print(
            f"{functional} / {basis} (level_shift {ls}): n = {len(pts)} ok, {g['fail']} failed; "
            f"MRUE {100 * np.mean(abs(rel)):.1f} %, MRSE {100 * np.mean(rel):+.1f} %, "
            f"mean signed log error {np.mean(np.log(c / y)):+.3f}, max |rel| {100 * np.max(abs(rel)):.1f} %"
        )
        if len(betas):
            print(
                f"    beta: n = {len(betas)}, mean {bc.mean():.2f} vs ref {br.mean():.2f} 1/A, "
                f"MRUE {100 * np.mean(abs(bc - br) / br):.1f} %, MRSE {100 * np.mean((bc - br) / br):+.1f} %"
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "stats"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--functional", default="HYB_GGA_XC_PBE50")
    ap.add_argument("--basis", default="6-31+g*")
    ap.add_argument("--level-shift", type=float, default=None)
    a = ap.parse_args()
    if a.mode == "run":
        run(a.out, a.functional, a.basis, a.level_shift)
    else:
        stats(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
