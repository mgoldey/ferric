"""Occupied-pair ISDF: how many points does psi_i psi_j need (energy only, E = -1/2 sum_ij (ij|ij))?
And mixed mu-i pairs (what K C_occ / ACE needs)."""
import sys, numpy as np, ferric
import isdf
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df'); sys.path.insert(0, '/home/user/ferric/prototypes/lr_grid')
import lr_aux
from lrgrid import occupied_from_density
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
OM = 0.3
mol = ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{n}.xyz')
bs = ferric.BasisSet.bundled('def2-svp'); aux = ferric.BasisSet.bundled(lr_aux.AUX)
ints = ferric.AoIntegrals(mol, bs); nao = ints.nao; nat = mol.natoms(); nocc = ints.nelec // 2
D = np.load(lr_aux.CACHE / f'D_C{n}.npy')
C, _ = occupied_from_density(D, ints.overlap(), nocc)
Bo = np.asarray(ints.df_mo(aux, C, C, operator='erf', omega=OM))  # (naux, nocc, nocc)
Edf = -0.5 * np.einsum('pij,pij->', Bo, Bo)
pts, own, w = isdf.candidates(mol, nrad=24)
Psi = C.T @ isdf.ao_values(mol, bs, pts)  # (nocc, ncand)
W = isdf.w_matrix(Bo, Psi)
piv, _ = isdf.select_erf_greedy(Psi, W, int(40 * nat))
print(f'C{n} occupied-pair ISDF, nocc={nocc} pairs={nocc*(nocc+1)//2} naux={Bo.shape[0]}')
for ppa in (2, 4, 6, 8, 10, 15, 20, 30, 40):
    k = min(int(ppa * nat), len(piv)); s = piv[:k]
    V = isdf.isdf_V(Psi[:, s], W[:, s])
    M = Psi[:, s].T @ Psi[:, s]  # sum_i psi_i(k) psi_i(l)
    E = -0.5 * np.sum(V * M * M)
    print(f'ppa {ppa:4} k {k:5} dE {(E-Edf)*1e6:12.4f} uEh')
