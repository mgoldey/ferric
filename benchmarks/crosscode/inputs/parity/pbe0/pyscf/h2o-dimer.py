from pyscf import dft, gto

mol = gto.M(
    atom="""
    O -1.55100700 -0.11452000 0.00000000
    H -1.93425900 0.76250300 0.00000000
    H -0.59967700 0.04071200 0.00000000
    O 1.35062500 0.11146900 0.00000000
    H 1.68039800 -0.37374100 -0.75856100
    H 1.68039800 -0.37374100 0.75856100
""",
    basis="def2-svp",
    unit="Angstrom",
    verbose=0,
)
mf = dft.RKS(mol, xc="pbe0")
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-6
mf.max_cycle = 200
mf.grids.atom_grid = (75, 302)
mf.grids.prune = None
mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
e = mf.kernel()
print(f"FINAL_ENERGY {e:.10f}")
