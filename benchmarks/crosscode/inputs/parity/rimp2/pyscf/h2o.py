from pyscf import gto, scf
from pyscf.mp.dfmp2 import DFMP2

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
mf.kernel()
pt = DFMP2(mf)
pt.with_df.auxbasis = "def2-svp-ri"
pt.kernel()
e = mf.e_tot + pt.e_corr
print(f"FINAL_ENERGY {e:.10f}")
