"""Which PySCF periodic meta-GGA derivatives exist, per density-fitting class.

Context: issue #492 lists "PySCF `kuks_stress` supports meta-GGA" as an oracle
for ferric's RS-GDF meta-GGA derivatives. This probe asks PySCF itself (energy,
`pbc.grad.kuks_stress.kernel`, `pbc.grad.kuks.Gradients().kernel()`) for SCAN on
the H3 doublet of the ferric tests (STO-3G, a = 4 Bohr, 1x1x2 gamma-centred) with
FFTDF, GDF and RSGDF. MEASURED 2026-12-01 with PySCF 2.15.1:

    FFTDF  energy yes   stress yes              force NotImplementedError
    GDF    energy yes   stress AssertionError   force NotImplementedError
    RSGDF  energy yes   stress AssertionError   force NotImplementedError

So PySCF has a meta-GGA STRESS on its exact-J FFTDF only and no meta-GGA force
anywhere; a density-fitted meta-GGA derivative has no PySCF oracle. The pins that
use it (the FFTDF stress, `testdata/reference/pbc_h3_sto3g_kuks_stress_mgga.json`
from `scripts/gen_pyscf_kuks_mgga_stress_refs.py`) are compared with ferric's
RS-GDF stress up to the aux basis's fit error in
`crates/ferric-pbc/tests/validation_pbc_kuks_mgga_rsgdf_pyscf_stress.rs`.

Run: OPENBLAS_NUM_THREADS=1 uv run --no-project --with pyscf==2.15.1 \
         python scripts/probe_pyscf_mgga_deriv_support.py
"""

import numpy as np
import pyscf
from pyscf.pbc import df, dft, gto
from pyscf.pbc.grad import kuks, kuks_stress

A = 4.0
ATOMS = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5], [0.3, 1.9, 0.4]]
STO3G_H = [
    [0, [3.42525091, 0.15432897], [0.62391373, 0.53532814], [0.1688554, 0.44463454]]
]


def make_cell():
    c = gto.Cell()
    c.atom = [["H", tuple(x)] for x in ATOMS]
    c.a = np.eye(3) * A
    c.unit = "B"
    c.basis = {"H": STO3G_H}
    c.spin = 1
    c.precision = 1e-10
    c.verbose = 0
    c.build()
    return c


def attempt(label, fn):
    try:
        out = fn()
        print(f"  {label}: ok ({out})")
    except Exception as e:  # noqa: BLE001 - the probe reports every failure kind
        print(f"  {label}: {type(e).__name__} {str(e)[:100]}")


def main():
    print("PySCF", pyscf.__version__)
    for name in ("FFTDF", "GDF", "RSGDF"):
        c = make_cell()
        kpts = c.make_kpts([1, 1, 2])
        mf = dft.KUKS(c, kpts=kpts)
        mf.xc = "SCAN"
        mf.conv_tol = 1e-10
        mf.nelec = (2 * len(kpts), 1 * len(kpts))
        mf.grids = dft.gen_grid.UniformGrids(c)
        if name == "GDF":
            mf.with_df = df.GDF(c, kpts)
        elif name == "RSGDF":
            mf.with_df = df.RSGDF(c, kpts)
        print(name)
        mf.kernel()
        print(f"  energy: ok ({mf.e_tot:.10f}, converged {mf.converged})")
        g = kuks.Gradients(mf)
        attempt(
            "stress", lambda: f"sigma_zz {np.asarray(kuks_stress.kernel(g))[2, 2]:.6e}"
        )
        attempt("force", lambda: f"F[0,2] {g.kernel()[0, 2]:.6e}")


if __name__ == "__main__":
    main()
