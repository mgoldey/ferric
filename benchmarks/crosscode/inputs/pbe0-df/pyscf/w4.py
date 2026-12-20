import time

from pyscf import dft, gto

t0 = time.perf_counter()
mol = gto.M(
    atom="""
    O 0.00000000 0.00000000 0.00000000
    H 0.95720000 0.00000000 0.00000000
    H -0.23998700 0.92662700 0.00000000
    O 2.85000000 0.00000000 0.00000000
    H 3.80720000 0.00000000 0.00000000
    H 2.61001300 0.92662700 0.00000000
    O 5.70000000 0.00000000 0.00000000
    H 6.65720000 0.00000000 0.00000000
    H 5.46001300 0.92662700 0.00000000
    O 8.55000000 0.00000000 0.00000000
    H 9.50720000 0.00000000 0.00000000
    H 8.31001300 0.92662700 0.00000000
""",
    basis="def2-svp",
    unit="Angstrom",
    verbose=0,
    max_memory=12000,
)
mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "pbe0"
mf.grids.atom_grid = (75, 302)
mf.grids.prune = None
mf.conv_tol = 1e-8
mf.conv_tol_grad = 3e-5
e = mf.kernel()
print(f"FINAL_ENERGY {e:.10f}")
print(f"INTERNAL_SECONDS {time.perf_counter() - t0:.3f}")
