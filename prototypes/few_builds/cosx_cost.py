"""Cost, fixed-density error and linearity of COSX K_erfc vs exact LinK K_erfc.

python cosx_cost.py N [--grids 35,194,sgx 50,302,sgx ...]

Density: the tight reference (.cache) at C8/C20, the MINAO guess otherwise
(C40: no reference is affordable here; the timing needs only a realistic
density, the guess has the converged one's locality).

Linearity: delta = a late-SCF-sized symmetric perturbation (rms 1e-5, shaped
like D_guess - D), and the anchored increment is built both ways:
  diff   = K_c(D + delta) - K_c(D)   (what scf.CheapK(direct=False) does)
  direct = K_c(delta)
each compared with the exact K_x(delta) (LinK, 1e-12). A linear builder has
diff == direct; the defect is what the density-driven screen adds.
One thread everywhere (env_cosx.sh). Single-shot timings on a shared box.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import ferric
from fb import ROOT, minao_guess

HERE = Path(__file__).resolve().parent
OMEGA = 0.3


class _Mol:
    def __init__(self, n):
        self.mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{n}.xyz"))
        self.bs = ferric.BasisSet.bundled("def2-svp")


def density(n):
    for tag in (f"C{n}", f"C{n}_lrtrim"):
        f = HERE / ".cache" / f"{tag}.npz"
        if f.exists():
            return np.load(f)["d"], f"reference ({tag})"
    st = HERE / ".cache" / f"C{n}_stitchF20.npy"
    if st.exists():
        return np.load(st), "stitched C20 Fock, aufbau"
    if (HERE / ".cache" / "C20_lrtrim.npz").exists():
        # A converged-like density: the C20 Fock stitched on (README lever 1:
        # +0.034 mEh at C20 from C8). The MINAO guess is nearly atom-block
        # diagonal, which LinK's density screening exploits (C40: 23 s), so it
        # is NOT a fair density for timing.
        from stitch import stitch

        src, dst = _Mol(20), _Mol(n)
        si, di = ferric.AoIntegrals(src.mol, src.bs), ferric.AoIntegrals(dst.mol, dst.bs)
        ft, _ = stitch(si, np.load(HERE / ".cache" / "C20_lrtrim.npz")["f"], di, src.mol, dst.mol)
        w, u = np.linalg.eigh(di.overlap())
        x = u / np.sqrt(w)
        _, v = np.linalg.eigh(x.T @ ft @ x)
        c = (x @ v)[:, : di.nelec // 2]
        d = 2.0 * c @ c.T
        np.save(st, d)
        return d, "stitched C20 Fock, aufbau"
    return minao_guess(_Mol(n)), "MINAO guess"


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--grids", nargs="+", default=["35,194,sgx", "50,302,sgx"])
    ap.add_argument("--nofit", action="store_true")
    args = ap.parse_args()
    m = _Mol(args.n)
    ints = ferric.AoIntegrals(m.mol, m.bs)
    d, what = density(args.n)
    print(f"C{args.n}: nao {ints.nao}, density = {what}", flush=True)

    quartets = []

    def link(x):
        k, st = ints.link_k(x, operator="erfc", omega=OMEGA, thresh=1e-12, screening="csb")
        quartets.append(int(st["quartets"]))
        return np.asarray(k)

    kx, t_link = timed(lambda: link(d))
    print(f"  LinK+CSB erfc 1e-12: {t_link:.2f} s, {quartets[0]} quartets", flush=True)
    rng = np.random.default_rng(0)
    g0 = minao_guess(m) if what.startswith("reference") else None
    shape = (g0 - d) if g0 is not None else rng.standard_normal(d.shape) * np.abs(d)
    shape = 0.5 * (shape + shape.T)
    delta = shape * (1e-5 / np.sqrt(np.mean(shape**2)))
    kx_delta = link(delta)
    row = dict(n=args.n, nao=ints.nao, density=what, t_link=t_link, quartets=quartets[0],
               grids=[])
    for gs in args.grids:
        p = gs.split(",")
        grid = (int(p[0]), int(p[1]), p[2] if len(p) > 2 else "none")

        def cosx(x, grid=grid):
            return np.asarray(ints.cosx_k(x, grid=grid, overlap_fit=not args.nofit,
                                          operator="erfc", omega=OMEGA))

        kc, t_c = timed(lambda: cosx(d))
        kc2 = cosx(d + delta)
        kc_delta, t_cd = timed(lambda: cosx(delta))
        diff = kc2 - kc
        r = dict(
            grid=gs, t_cosx=t_c, t_cosx_delta=t_cd,
            de_x_uEh=-0.25 * float(np.sum(d * (kc - kx))) * 1e6,
            max_dk=float(np.abs(kc - kx).max()),
            kdelta_max=float(np.abs(kx_delta).max()),
            err_diff=float(np.abs(diff - kx_delta).max()),
            err_direct=float(np.abs(kc_delta - kx_delta).max()),
            defect=float(np.abs(diff - kc_delta).max()),
        )
        row["grids"].append(r)
        print(f"  COSX erfc {gs}{' nofit' if args.nofit else ''}: {t_c:.2f} s "
              f"(K(delta) {t_cd:.2f} s), ratio LinK/COSX {t_link / t_c:.1f}; "
              f"dE_K {r['de_x_uEh']:.1f} uEh (x c_sr for E), max|dK| {r['max_dk']:.1e}; "
              f"increment max|K_x(delta)| {r['kdelta_max']:.1e}: err diff "
              f"{r['err_diff']:.1e} direct {r['err_direct']:.1e}, defect {r['defect']:.1e}",
              flush=True)
    import resource

    row["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"  peak RSS {row['peak_rss_gb']:.2f} GB", flush=True)
    out = HERE / f"cost_C{args.n}{'_nofit' if args.nofit else ''}.json"
    out.write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
