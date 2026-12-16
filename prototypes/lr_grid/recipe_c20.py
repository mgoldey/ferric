"""C20H42 at the cached converged density: omega-recipe LR fit vs EXACT erf exchange
(the full jkfit fit is 0.0013 uEh from exact; its DF object needs >6 GB, too much here)."""
import sys, time, resource
import numpy as np, ferric
sys.path.insert(0,'/home/user/ferric/prototypes/pao_df'); import lr_aux
from lr_basis import omega_basis
n=int(sys.argv[1]) if len(sys.argv)>1 else 20
mol=ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{n}.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
ints=ferric.AoIntegrals(mol,bs); D=np.load(lr_aux.CACHE/f'D_C{n}.npy')
b=omega_basis(mol.atomic_numbers()); nfull=ferric.BasisSet.bundled(lr_aux.AUX).n_functions(mol)
t=time.perf_counter(); df=ints.df_jk(b,operator='erf',omega=0.3,memory_budget_gb=1.5); tb=time.perf_counter()-t
t=time.perf_counter(); Kf=np.asarray(df.k(D)); tk=time.perf_counter()-t; del df
print(f'recipe naux={b.n_functions(mol)}/{nfull} ({b.n_functions(mol)/nfull:.3f}) build {tb:.1f}s k {tk:.1f}s maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
t=time.perf_counter(); _,Kx=ints.jk(D,operator='erf',omega=0.3); Kx=np.asarray(Kx); tx=time.perf_counter()-t
e=lambda K:-0.25*float(np.sum(D*K))
print(f'C{n}: exact jk {tx:.0f}s; recipe dE={(e(Kf)-e(Kx))*1e6:.3f} uEh max|dK|={np.abs(Kf-Kx).max():.2e} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB')
