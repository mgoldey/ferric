from pyscf import dft, gto

mol = gto.M(
    atom="""
    C 0.00000000 1.39679200 0.00000000
    C 1.20965700 0.69839600 0.00000000
    C 1.20965700 -0.69839600 0.00000000
    C 0.00000000 -1.39679200 0.00000000
    C -1.20965700 -0.69839600 0.00000000
    C -1.20965700 0.69839600 0.00000000
    H 0.00000000 2.48421200 0.00000000
    H 2.15139000 1.24210600 0.00000000
    H 2.15139000 -1.24210600 0.00000000
    H 0.00000000 -2.48421200 0.00000000
    H -2.15139000 -1.24210600 0.00000000
    H -2.15139000 1.24210600 0.00000000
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
