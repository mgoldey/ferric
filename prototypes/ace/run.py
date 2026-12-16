"""python run.py SYSTEM [--lr-trim] [--configs CFG ...]

SYSTEM: C8 | C16 | C20 | C32 (alkane_N.xyz) | sulfa | dimerC8 (two C8 50 bohr apart)
CFG: MODE:WHICH:INNER[:reset]   MODE ace|frozen|occri, WHICH sr|joint|both|lr,
     INNER kN (fixed N Fock builds per outer) | tolX (inner gate rms<X) | adX (adaptive)
Reference = exact-every-iteration loop from ferric's MINAO guess to rms(dD)<1e-9,
cached in .cache/; its first pass of ferric's gate is the baseline 'X' count.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys as _s
import time
from pathlib import Path

import numpy as np

import ace
from fb import minao_guess

HERE = Path(__file__).resolve().parent
MOLS = Path("/home/user/ferric/testdata/molecules")
CACHE = HERE / ".cache"
BOHR = 0.529177210903


def xyz_for(name: str) -> Path:
    if name.startswith("C"):
        return MOLS / f"alkane_{int(name[1:])}.xyz"
    if name == "sulfa":
        return MOLS / "sulfamethoxazole.xyz"
    if name == "dimerC8":
        p = HERE / "dimer_C8_50bohr.xyz"
        if not p.exists():
            lines = (MOLS / "alkane_8.xyz").read_text().splitlines()
            n = int(lines[0])
            atoms = [l.split() for l in lines[2 : 2 + n]]
            out = [str(2 * n), "two all-anti C8H18, second shifted 50 bohr along z"]
            for dz in (0.0, 50.0 * BOHR):
                for a in atoms:
                    out.append(f"{a[0]} {float(a[1]):.6f} {float(a[2]):.6f} "
                               f"{float(a[3]) + dz:.6f}")
            p.write_text("\n".join(out) + "\n")
        return p
    raise SystemExit(f"unknown system {name}")


def make(name: str, lr_trim: bool) -> ace.Sys:
    kw = {}
    if lr_trim:
        import ferric

        _s.path.insert(0, "/home/user/ferric/prototypes/pao_df")
        from lr_aux import trimmed

        kw["lr_aux"] = trimmed(ferric.Molecule.from_xyz(str(xyz_for(name))), 1.0, 9)[0]
    return ace.Sys(xyz_for(name), **kw)


def reference(sys, tag, d0, verbose):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return z["d"], float(z["e"]), json.loads(str(z["base"]))
    first, d, e, it = ace.exact_scf(sys, d0, verbose=verbose)
    first["tight_iters"] = it
    np.savez(f, d=d, e=e, base=json.dumps(first))
    return d, e, first


def parse(cfg: str) -> dict:
    p = cfg.split(":")
    kw = dict(mode=p[0], which=p[1], keep_diis="reset" not in p[3:] and "odiis" not in p[3:],
              odiis="odiis" in p[3:])
    inn = p[2]
    if inn.startswith("k"):
        kw["inner"] = int(inn[1:])
    elif inn.startswith("tol"):
        kw["inner_tol"] = float(inn[3:])
    elif inn.startswith("ad"):
        kw["adaptive"] = float(inn[2:])
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--lr-trim", action="store_true")
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--guess", default="minao", help="minao | stitchF:N (few_builds' C<N> Fock)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t = time.perf_counter()
    sys = make(a.system, a.lr_trim)
    tag = a.system + ("_lrtrim" if a.lr_trim else "")
    d0 = minao_guess(sys)
    print(f"{tag}: nao {sys.nao} nocc {sys.nocc} stored-LR {sys.stored} "
          f"setup {time.perf_counter()-t:.0f}s", flush=True)
    d_ref, e_ref, base = reference(sys, tag, d0, a.v)
    if a.guess.startswith("stitchF"):
        from fb import System
        from stitch import stitch

        nt = int(a.guess.split(":")[1])
        z = np.load(f"/home/user/ferric/prototypes/few_builds/.cache/C{nt}.npz")
        tsys = System(nt)
        ft, _ = stitch(tsys.ints, z["f"], sys.ints, tsys.mol, sys.mol)
        d0 = sys.aufbau_c(ft)[0]
        del tsys
        print(f"  guess stitchF from C{nt}", flush=True)
    print(f"  reference E {e_ref:.10f}; baseline X: {base['iters']} exact builds, "
          f"dE {(base['energy']-e_ref)*1e6:.4f} uEh, wall {base['wall']:.0f}s", flush=True)
    out = HERE / (a.out or f"results_{tag}.json")
    rows = json.loads(out.read_text()) if out.exists() else []
    if not any(r.get("config") == "X" for r in rows):
        rows.append(dict(system=tag, nao=sys.nao, nocc=sys.nocc, config="X", guess="minao",
                         exact_sr=base["iters"], lr_builds=base["iters"], fock=base["iters"],
                         de_uEh=(base["energy"] - e_ref) * 1e6, wall=base["wall"],
                         t_exact=base["t_exact"], t_lr=base["t_lr"], t_j=base["t_j"],
                         t_xc=base["t_xc"], e_ref=e_ref))
    for cfg in a.configs:
        r = ace.ace_scf(sys, d0, verbose=a.v, **parse(cfg.split("@")[0]))
        cfg = cfg if a.guess == "minao" else f"{cfg}@{a.guess}"
        row = dict(system=tag, nao=sys.nao, nocc=sys.nocc, config=cfg, guess=a.guess,
                   **{k: v for k, v in r.items() if k not in ("d", "energy")},
                   de_uEh=(r["energy"] - e_ref) * 1e6,
                   rms_vs_ref=float(np.sqrt(np.mean((r["d"] - d_ref) ** 2))))
        rows = [x for x in rows if x.get("config") != cfg] + [row]
        print(f"  {cfg:<22} outer {r['outer']:2d} exactSR {row['exact_sr']:2d} "
              f"LR {row['lr_builds']:3d} fock {row['fock']:3d} inner {r['inner']} "
              f"dE {row['de_uEh']:.5f} uEh {'' if r['converged'] else 'NOT CONVERGED'} "
              f"wall {r['wall']:.0f}s t_ace {r['t_ace']:.2f}s "
              f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)
        out.write_text(json.dumps(rows, indent=1))
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
