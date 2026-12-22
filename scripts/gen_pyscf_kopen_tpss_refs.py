"""PySCF pbc.dft.KUKS / KROKS TPSS energies on the POLARIZED H3 cell, the
oracle of ferric's k-point open-shell TPSS energy
(crates/ferric-pbc/tests/pbc_kopen_tpss.rs, issue #492).

Same cell, basis and settings as scripts/gen_pyscf_kuks_mgga_rsgdf_refs.py and
scripts/gen_pyscf_kroks_mgga_refs.py (three H in the a = 4 Bohr cube, doublet,
one s per H of exponent 0.5, FFTDF cell.mesh 40^3, XC on UniformGrids 32^3,
gamma-centred meshes 1x1x1 and 1x1x3, conv_tol 1e-12, cell.precision 1e-12,
mf.nelec = (N_a N_k, N_b N_k)), with xc = "TPSS" (libxc MGGA_X_TPSS +
MGGA_C_TPSS).

Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python \
           scripts/gen_pyscf_kopen_tpss_refs.py
"""

import json
import os

import numpy as np
import pyscf
from pyscf.pbc import df, dft, gto
from pyscf.pbc.dft import gen_grid

A = 4.0
ATOMS = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5], [0.3, 1.9, 0.4]]
NA, NB = 2, 1
ALPHA = 0.5
J_MESH = 40
XC_MESH = 32
OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "testdata",
    "reference",
    "pbc_h3_s05_kopen_tpss.json",
)


def make_cell():
    c = gto.Cell()
    c.atom = [["H", tuple(x)] for x in ATOMS]
    c.a = np.eye(3) * A
    c.unit = "B"
    c.basis = {"H": [[0, [ALPHA, 1.0]]]}
    c.spin = NA - NB
    c.mesh = [J_MESH] * 3
    c.precision = 1e-12
    c.verbose = 0
    c.build()
    return c


def run(cls, xc, kmesh):
    c = make_cell()
    kp = c.make_kpts(kmesh, with_gamma_point=True)
    mf = cls(c, kpts=kp, xc=xc)
    mf.grids = gen_grid.UniformGrids(c)
    mf.grids.mesh = [XC_MESH] * 3
    mf.exxdiv = "ewald"
    mf.conv_tol = 1e-12
    mf.max_cycle = 300
    mf.with_df = df.FFTDF(c, kpts=kp)
    mf.nelec = (NA * len(kp), NB * len(kp))
    mf.kernel()
    assert mf.converged, (cls.__name__, xc, kmesh)
    return float(mf.e_tot)


def main():
    uks, roks = {}, {}
    for kmesh in ([1, 1, 1], [1, 1, 3]):
        key = f"TPSS {kmesh[0]}x{kmesh[1]}x{kmesh[2]}"
        uks[key] = run(dft.KUKS, "TPSS", kmesh)
        roks[key] = run(dft.KROKS, "TPSS", kmesh)
        print(f"{key}: KUKS {uks[key]:.12f} KROKS {roks[key]:.12f}")
        assert roks[key] > uks[key], key
    meta = {
        "pyscf_version": pyscf.__version__,
        "cell": "H3 doublet (N_a=2, N_b=1) in the a = 4 Bohr cube, atoms "
        "(0.3,0.2,0.1),(0.35,0.12,1.5),(0.3,1.9,0.4) Bohr, one s per H (alpha 0.5)",
        "settings": "KUKS and KROKS, xc TPSS, FFTDF cell.mesh 40^3, UniformGrids 32^3, "
        "gamma-centred kmesh, exxdiv ewald, conv_tol 1e-12, cell.precision 1e-12, "
        "nelec (2 N_k, N_k)",
        "unit": "e_tot per cell, Hartree",
        "e_tot_kuks": uks,
        "e_tot_kroks": roks,
    }
    with open(OUT, "w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
