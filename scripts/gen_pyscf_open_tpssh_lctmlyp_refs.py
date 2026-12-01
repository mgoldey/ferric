"""PySCF open-shell TPSSh and LC-TMLYP references (issue #492, "energies first":
pins for crates/ferric-pbc/tests/pbc_open_tpssh_lctmlyp.rs).

Cell: the polarized H3 doublet of scripts/gen_pyscf_gamma_open_mgga_refs.py
(three H in the cubic a = 4 Bohr cell, N_a = 2, N_b = 1, STO-3G H), AFTDF +
UniformGrids(61^3), exxdiv 'ewald', conv_tol 1e-12, cell.precision 1e-12.
Rows: the single-Gamma-point pbc.dft.UKS / pbc.dft.ROKS, and pbc.dft.KUKS /
pbc.dft.KROKS on the gamma-centred 1x1x2 mesh (mf.nelec = (N_a N_k, N_b N_k)),
plus the 1x1x1 mesh for LC-TMLYP (the k-point code path at one point),
for xc = TPSSH (HYB_MGGA_XC_TPSSH, a = 0.10) and HYB_MGGA_XC_LC_TMLYP
(omega 0.28, c_sr 0, c_lr 1, no VV10; the attenuated K is AFTDF only).

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u \
           scripts/gen_pyscf_open_tpssh_lctmlyp_refs.py [out.json] [--only SUBSTR]
Each SCF takes several minutes (the 1x1x2 rows tens of minutes); the ten rows
run in a pool of four. `--only SUBSTR` runs the rows whose key contains SUBSTR
(e.g. `LC_TMLYP`) and MERGES them into an existing `out.json`, so the rows can
be produced in separate invocations.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyscf
from pyscf.pbc import df, dft

from gen_pyscf_gamma_open_mgga_refs import MESH, NA, NB, build_cell

XCS = {"TPSSh": "TPSSH", "LC_TMLYP": "HYB_MGGA_XC_LC_TMLYP"}
KMESH = [1, 1, 2]


def run_row(args):
    method, xc_name, kmesh = args
    cell = build_cell()
    xc = XCS[xc_name]
    if kmesh is None:
        mf = {"UKS": dft.UKS, "ROKS": dft.ROKS}[method](cell)
        mf.with_df = df.AFTDF(cell)
    else:
        kpts = cell.make_kpts(kmesh, with_gamma_point=True)
        mf = {"UKS": dft.KUKS, "ROKS": dft.KROKS}[method](cell, kpts=kpts)
        mf.with_df = df.AFTDF(cell, kpts=kpts)
        mf.nelec = (NA * len(kpts), NB * len(kpts))
    from pyscf.pbc.dft import gen_grid

    mf.grids = gen_grid.UniformGrids(cell)
    mf.grids.mesh = [MESH] * 3
    mf.with_df.mesh = [MESH] * 3
    mf.exxdiv = "ewald"
    mf.xc = xc
    mf.conv_tol = 1e-12
    mf.max_cycle = 300
    e = float(mf.kernel())
    assert mf.converged, args
    key = key_of(args)
    print(f"{key}: e_tot {e:.12f}", flush=True)
    return key, {"e_tot": e}


def key_of(job):
    method, xc_name, kmesh = job
    where = "Gamma" if kmesh is None else "K" + "".join(map(str, kmesh))
    return f"{where} {method} {xc_name}"


if __name__ == "__main__":
    argv = sys.argv[1:]
    only = ""
    if "--only" in argv:
        i = argv.index("--only")
        only = argv[i + 1]
        del argv[i : i + 2]
    out = argv[0] if argv else None
    jobs = [(m, x, k) for x in XCS for m in ("UKS", "ROKS") for k in (None, KMESH)] + [
        (m, "LC_TMLYP", [1, 1, 1]) for m in ("UKS", "ROKS")
    ]
    jobs = [j for j in jobs if only in key_of(j)]
    with Pool(4) as p:
        rows = dict(p.map(run_row, jobs))
    if only and out and os.path.exists(out):
        with open(out) as f:
            old = json.load(f)
        # Only a partial run (--only) keeps old rows; the versions are recorded
        # once per file, so it may only merge into rows generated with the same
        # PySCF and NumPy. A full run replaces the file.
        have = (old.get("pyscf_version"), old.get("numpy_version"))
        if have != (pyscf.__version__, np.__version__):
            sys.exit(
                f"refusing to merge into {out}: its rows were generated with "
                f"PySCF/NumPy {have}, this run uses "
                f"{(pyscf.__version__, np.__version__)}; regenerate every row (no --only)"
            )
        rows = {**old["rows"], **rows}
    doc = {
        "pyscf_version": pyscf.__version__,
        "numpy_version": np.__version__,
        "cell": "H3 doublet (N_a=2, N_b=1) in the a = 4 Bohr cube, atoms "
        "(0.3,0.2,0.1),(0.3,0.2,1.5),(0.3,1.9,0.4), STO-3G H",
        "settings": "pbc.dft.UKS / ROKS (Gamma) and KUKS / KROKS (gamma-centred 1x1x2), "
        "AFTDF + UniformGrids 61^3, exxdiv ewald, conv_tol 1e-12, cell.precision 1e-12",
        "generator": "scripts/gen_pyscf_open_tpssh_lctmlyp_refs.py",
        "unit": "Hartree",
        "rows": dict(sorted(rows.items())),
    }
    if out:
        with open(out, "w") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        print("wrote", out)
