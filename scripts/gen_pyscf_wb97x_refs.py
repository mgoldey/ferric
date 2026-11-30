"""PySCF references for the wB97X (libxc HYB_GGA_XC_WB97X) range-separated
hybrid ENERGY on the cells of the open-shell RSH pins
(crates/ferric-pbc/tests/validation_wb97x_derivs.rs, issue #492): the energy
that ferric's wB97X force and stress differentiate.

Settings as scripts/gen_pyscf_oshell_rsh_refs.py: pbc.dft.KRKS / KUKS /
KROKS (Gamma-centred 1x1x1 and 1x1x2 meshes) with AFTDF (the attenuated K is
only on AFTDF), UniformGrids 41^3, conv_tol 1e-12, cell.precision 1e-11,
exxdiv ewald, STO-3G H spelled out digit for digit, TRICLINIC lattice TRI_A;
h3d the polarized doublet, h2s the singlet (the H2 of the closed-shell RS-GDF
RSH file). For N_k points mf.nelec = (N_a N_k, N_b N_k).

Output: testdata/reference/pbc_wb97x_rsh.json.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/gen_pyscf_wb97x_refs.py
"""

import json
import os
import time

import numpy as np
import pyscf
from pyscf.dft import libxc
from pyscf.pbc import df, dft, gto

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "testdata", "reference", "pbc_wb97x_rsh.json")

LATTICE = [[4.6, 0.0, 0.0], [0.9, 4.3, 0.0], [0.5, 0.7, 4.8]]
CELLS = {
    "h3d": ([[0.3, 0.2, 0.1], [0.3, 0.2, 1.5], [0.3, 0.2, 2.9]], (2, 1)),
    "h2s": ([[0.13, 0.25, 0.31], [0.02, 0.27, 1.66]], (1, 1)),
}
STO3G_H = [
    [0, [3.42525091, 0.15432897], [0.62391373, 0.53532814], [0.1688554, 0.44463454]]
]
MESH = 41
PRECISION = 1e-11
XC = "wB97X"
CLASSES = {"RKS": dft.KRKS, "UKS": dft.KUKS, "ROKS": dft.KROKS}
# (cell, spin treatment, kmesh)
ROWS = [
    ("h3d", "UKS", (1, 1, 1)),
    ("h3d", "UKS", (1, 1, 2)),
    ("h3d", "ROKS", (1, 1, 1)),
    ("h3d", "ROKS", (1, 1, 2)),
    ("h2s", "RKS", (1, 1, 2)),
]


def make_cell(name):
    atoms, (na, nb) = CELLS[name]
    c = gto.Cell()
    c.atom = [["H", tuple(x)] for x in atoms]
    c.a = np.array(LATTICE)
    c.unit = "B"
    c.basis = {"H": STO3G_H}
    c.spin = na - nb
    c.mesh = [MESH] * 3
    c.precision = PRECISION
    c.verbose = 0
    c.build()
    return c, (na, nb)


def run(c, nab, spin, kmesh):
    nk = int(np.prod(kmesh))
    kp = c.make_kpts(kmesh)
    mf = CLASSES[spin](c, kpts=kp, xc=XC)
    mf.with_df = df.AFTDF(c, kpts=kp)
    if spin != "RKS":
        mf.nelec = (nab[0] * nk, nab[1] * nk)
    mf.exxdiv = "ewald"
    mf.conv_tol = 1e-12
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged, (spin, kmesh)
    return float(mf.e_tot)


def main():
    rows = []
    for cell, spin, kmesh in ROWS:
        c, nab = make_cell(cell)
        t0 = time.time()
        e = run(c, nab, spin, kmesh)
        print(f"{cell} {spin} {kmesh}: {e:.12f} ({time.time() - t0:.0f} s)", flush=True)
        rows.append({"cell": cell, "spin": spin, "kmesh": list(kmesh), "e_tot": e})
    omega, c_lr, d_sr = libxc.rsh_coeff(XC)
    meta = {
        "pyscf_version": pyscf.__version__,
        "libxc_version": libxc.libxc_version(),
        "generator": "scripts/gen_pyscf_wb97x_refs.py",
        "xc": {
            "pyscf": XC,
            "ferric": "HYB_GGA_XC_WB97X",
            "omega_bohr_inv": omega,
            "c_lr": c_lr,
            "c_sr": c_lr + d_sr,
        },
        "grids": f"XC grid (UniformGrids) and AFTDF mesh both {MESH}^3; "
        f"cell.precision {PRECISION}",
        "lattice": LATTICE,
        "cells": {k: {"atoms": v[0], "nab": list(v[1])} for k, v in CELLS.items()},
        "setup": "pbc.dft.KRKS / KUKS / KROKS, AFTDF, exxdiv ewald, conv_tol 1e-12, "
        "nelec (Na Nk, Nb Nk)",
        "rows": rows,
    }
    with open(OUT, "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
