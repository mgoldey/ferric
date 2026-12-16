"""The omega recipe (lr_basis.omega_basis) at fixed density (fast) or in a whole SCF."""
import argparse, time, resource
import numpy as np, ferric
from lr_basis import FixedDensity, omega_basis, scf_err, reference, recipe_nl, raw_exponents
ap=argparse.ArgumentParser(); ap.add_argument('--mols',nargs='+',default=["alkane_4","water","hcl","hf","ch3br","sulfamethoxazole"])
ap.add_argument('--scf',action='store_true'); ap.add_argument('--x0',type=float,default=0.9); ap.add_argument('--r',type=float,default=1.2)
a=ap.parse_args()
for z in (1,6,17,35): print('Z',z,'n_l',recipe_nl(z))
print('raw exponents per l (n=5):',[round(x,3) for x in raw_exponents(a.x0,a.r,5)])
for name in a.mols:
    if a.scf:
        mol=reference(name)[0]; b=omega_basis(mol.atomic_numbers(),a.x0,a.r)
        de,fr,t=scf_err(name,b); print(f'{name:>17} SCF dE={de:8.3f} uEh frac={fr:.3f} naux={b.n_functions(mol)} [{t:.0f}s] maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
    else:
        fx=FixedDensity(name); b=omega_basis(fx.mol.atomic_numbers(),a.x0,a.r); de,fr=fx.err(b)
        print(f'{name:>17} fixed-D dE={de:8.3f} uEh frac={fr:.3f}',flush=True)
