"""Cost of one residual vs one Jacobi/PCG iteration vs the converged solve vs building g (propane, (H2O)3).

usage: timing.py DATADIR
"""

import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ampbracket import System, fop, mdot
from gate import pcg
from geoms import distort
from mlamp import Geo, predict


def tm(f, n=3):
    best = 1e9
    for _ in range(n):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


for name, seed in (("water2", 1), ("propane", 20000), ("water3", 20000)):
    el, xyz = distort(name, seed)
    t = time.perf_counter()
    S = System(el, xyz, with_rimp2=False)
    t_sys = time.perf_counter() - t
    # g only: SCF excluded -> time the DF ovov build separately
    import ferric
    from ferric.mo import Reference, ThreeIndex

    mol = ferric.Molecule.from_arrays(el, xyz)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    scf = ferric.run_rhf(
        mol,
        bs,
        df_j_aux="exact",
        df_k_aux="exact",
        energy_conv=1e-11,
        density_conv=1e-9,
    )
    ref = Reference.from_result(scf, ints)
    t_g, _ = tm(lambda: ThreeIndex.density_fitted(ints, aux, ref).ovov(), 1)
    t1 = S.t1()
    t_res, _ = tm(lambda: S.jr(t1))
    t_b, _ = tm(lambda: S.jacobi_basis(3))
    t_ex, te = tm(lambda: S.exact_amplitudes())
    ref_e = mdot(S.g, te)
    t0 = time.perf_counter()
    rows = pcg(S, np.zeros_like(t1), 40, ref_e)
    t_cg = time.perf_counter() - t0
    k = next(r["k"] for r in rows if abs(r["err"]) < 1e-10)
    t0 = time.perf_counter()
    rows1 = pcg(S, t1, 40, ref_e)
    t_cg1 = time.perf_counter() - t0
    k1 = next(r["k"] for r in rows1 if abs(r["err"]) < 1e-10)
    print(
        f"{name}: o={S.no} v={S.nv} naux~; SCF+loc+g+rimp2-free build {t_sys:.2f}s | g(ovov) {t_g * 1e3:.0f} ms | "
        f"J+residual of a guess {t_res * 1e3:.0f} ms | Jacobi basis B0..B2 {t_b * 1e3:.0f} ms | "
        f"semicanonical exact solve {t_ex * 1e3:.0f} ms | PCG from 0 to 1e-10: {k} its | from t1: {k1} its | each it ~{t_cg / max(len(rows), 1) * 1e3:.0f} ms"
    )
