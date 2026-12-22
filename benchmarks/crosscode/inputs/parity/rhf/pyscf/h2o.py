from pyscf import gto, scf

mol = gto.M(
    atom="""
    O 0.00000000 0.00000000 0.11779000
    H 0.00000000 0.75545300 -0.47116100
    H 0.00000000 -0.75545300 -0.47116100
""",
    basis="def2-svp",
    unit="Angstrom",
    verbose=0,
)
mf = scf.RHF(mol)
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-6
mf.max_cycle = 200
e = mf.kernel()
print(f"FINAL_ENERGY {e:.10f}")
