"""Guess x schedule grid: iterations, exact SR-K builds, energy error.

python experiment.py N TEMPLATE [--schedules ...] [--guesses ...]

Reference: the exact-every-iteration loop from MINAO converged to rms(dD) < 1e-9.
Every reported energy is an exact-K energy of the final density (see scf.py).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import scf
from fb import System, minao_guess
from scf import CheapK, run
from stitch import natural_density, stitch

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"


def converged(sys: System, tag: str, start: np.ndarray | None = None):
    """Tightly converged exact density, energy and Fock (cached)."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return z["d"], float(z["e"]), z["f"], int(z["iters"])
    saved = scf.DENSITY_CONV
    scf.DENSITY_CONV = 1e-9
    r = run(sys, minao_guess(sys) if start is None else start, exact=True, max_iter=80)
    scf.DENSITY_CONV = saved
    d = r["d"]
    fk, e = sys.fock(d, sys.k_sr_exact(d))
    np.savez(f, d=d, e=e, f=fk, iters=r["iters"])
    return d, e, fk, r["iters"]


SCHEDULES = {
    "X": dict(exact=True),
    "C>V": dict(),
    "A>V": dict(anchor_start=True),
    "A/4>V": dict(anchor_start=True, every=4),
    "A/3>V": dict(anchor_start=True, every=3),
    "C>V keepdiis": dict(reset_diis=False),
    "L3>V": dict(loose=1e-3),
    "L4>V": dict(loose=1e-4),
    "L4 noverify": dict(loose=1e-4, verify=False),
    "C noverify": dict(verify=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("template", type=int)
    ap.add_argument("--schedules", nargs="*", default=list(SCHEDULES))
    ap.add_argument("--guesses", nargs="+", default=["minao", "stitchD", "stitchF"])
    ap.add_argument("--cheap", default="fit",
                    help="fit | link:<thresh> | cosx:R,A[,PRUNE][:nofit][:direct]")
    ap.add_argument("--lr-trim", action="store_true", help="LR fit basis exponent<=1 (C20 speed)")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--start", help="start density for the tight reference loop")
    ap.add_argument("--no-diag", action="store_true", help="skip guess/cheap diagnostics")
    args = ap.parse_args()

    kw = {}
    if args.lr_trim:  # README pao_df: exponent<=1 LR fit costs 0.25 uEh at C20
        import sys as _s

        import ferric

        _s.path.insert(0, "/home/user/ferric/prototypes/pao_df")
        from lr_aux import trimmed

        mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{args.n}.xyz")
        kw["lr_aux"] = trimmed(mol, 1.0, 9)[0]
    sys = System(args.n, **kw)
    tsys = System(args.template)
    t0 = time.perf_counter()
    start = np.load(args.start) if args.start else None
    d_ref, e_ref, _, it_ref = converged(sys, f"C{args.n}{'_lrtrim' if args.lr_trim else ''}",
                                        start)
    td, te, tf, _ = converged(tsys, f"C{args.template}")
    print(f"C{args.n}: nao {sys.nao}, E_ref {e_ref:.10f} ({it_ref} iters to 1e-9, "
          f"{time.perf_counter()-t0:.0f}s); template C{args.template}", flush=True)

    guesses = {}
    for g in args.guesses:
        if g == "minao":
            guesses[g] = minao_guess(sys)
        elif g == "stitchD":
            dt, frac = stitch(tsys.ints, td, sys.ints, tsys.mol, sys.mol)
            guesses[g] = natural_density(sys, dt)
            print(f"  stitched D: {frac:.2f} of atom-pair blocks filled, "
                  f"max|D~ - Dref| {np.abs(dt - d_ref).max():.1e}", flush=True)
        elif g == "stitchF":
            ft, _ = stitch(tsys.ints, tf, sys.ints, tsys.mol, sys.mol)
            guesses[g] = sys.aufbau(ft)[0]
        elif g == "ref":
            guesses[g] = d_ref
    for g, d0 in guesses.items():
        if args.no_diag:
            break
        e0 = sys.energy_exact(d0)
        print(f"  guess {g}: E[D0] - E_ref = {(e0 - e_ref)*1e3:.3f} mEh, "
              f"rms(D0 - Dref) {np.sqrt(np.mean((d0 - d_ref)**2)):.1e}", flush=True)

    if args.cheap == "fit":
        cheap = CheapK(sys, "fit")
    elif args.cheap.startswith("cosx:"):
        parts = args.cheap.split(":")
        g = parts[1].split(",")
        grid = (int(g[0]), int(g[1]), g[2] if len(g) > 2 else "none")
        cheap = CheapK(sys, "cosx", grid=grid, fit="nofit" not in parts[2:],
                       direct="direct" in parts[2:])
    else:
        cheap = CheapK(sys, "link", float(args.cheap.split(":")[1]))
    # fixed-density error of the cheap builder
    if not args.no_diag:
        k_c, k_x = cheap(d_ref), sys.k_sr_exact(d_ref)
        print(f"  cheap K_sr at D_ref: dE_x = {-0.25*sys.c_sr*np.sum(d_ref*(k_c-k_x))*1e6:.1f} uEh",
              flush=True)

    rows = []
    print(f"{'guess':>8} {'schedule':>13} {'iters':>5} {'exact':>5} {'cheap':>5} "
          f"{'dE uEh':>9} {'log':<s}")
    for g, d0 in guesses.items():
        for name in args.schedules:
            st0 = dict(sys.stats)
            t = time.perf_counter()
            r = run(sys, d0, cheap=cheap, verbose=args.v, **SCHEDULES[name])
            row = dict(n=args.n, guess=g, schedule=name, cheap_kind=args.cheap,
                       iters=r["iters"], exact=r["exact"],
                       cheap=sys.stats["cheap"] - st0["cheap"],
                       de_uEh=(r["energy"] - e_ref) * 1e6, verified=r["verified"],
                       log=r["log"], fock=r["fock"], wall=time.perf_counter() - t,
                       de_exact_diag_uEh=(r["e_exact_diag"] - e_ref) * 1e6
                       if "e_exact_diag" in r else None,
                       gate_diag=r.get("gate_diag"), rms_diag=r.get("rms_diag"),
                       t_exact=sys.stats["t_exact"] - st0["t_exact"],
                       t_cheap=sys.stats["t_cheap"] - st0["t_cheap"])
            rows.append(row)
            print(f"{g:>8} {name:>13} {row['iters']:>5} {row['exact']:>5} {row['cheap']:>5} "
                  f"{row['de_uEh']:>9.4f} {row['log']}"
                  + (f"  [exact-at-final {row['de_exact_diag_uEh']:.4f} uEh, gate "
                     f"{'pass' if row['gate_diag'] else 'FAIL'} rms {row['rms_diag']:.1e}]"
                     if row["de_exact_diag_uEh"] is not None else ""), flush=True)
    out = HERE / f"results_C{args.n}_{args.cheap.replace(':', '').replace(',', '-')}{args.tag}.json"
    out.write_text(json.dumps(rows, indent=1))
    print("per-build seconds: exact %.2f  cheap %.2f" % (
        sys.stats["t_exact"] / max(sys.stats["exact"], 1),
        sys.stats["t_cheap"] / max(sys.stats["cheap"], 1)))


if __name__ == "__main__":
    main()
