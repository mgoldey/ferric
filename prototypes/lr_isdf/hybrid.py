"""Hybrid: pairs with a 'tight' AO kept exact (DF tensor rows), valence-valence pairs by ISDF.
Diagnostic for whether the point count is driven by tight AOs. C4 only (full B in memory)."""
import argparse, time, sys
import numpy as np, ferric
import isdf
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df')
import lr_aux

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=4)
ap.add_argument('--tight', type=float, nargs='+', default=[1e9, 100.0, 5.0])
ap.add_argument('--ppa', type=float, nargs='+', default=[5, 10, 15, 20, 30, 40])
a = ap.parse_args()
OM = 0.3
mol = ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz')
bs = ferric.BasisSet.bundled('def2-svp'); aux = ferric.BasisSet.bundled(lr_aux.AUX)
ints = ferric.AoIntegrals(mol, bs); nao = ints.nao; nat = mol.natoms()
D = np.load(lr_aux.CACHE / f'D_C{a.n}.npy')
B = np.asarray(ints.df_mo(aux, np.eye(nao), np.eye(nao), operator='erf', omega=OM))
Kdf = isdf.df_K(B, D); Edf = -0.25 * np.sum(D * Kdf)
# max exponent per AO
offs = ints.shell_offsets(); zs = mol.atomic_numbers(); maxexp = np.zeros(nao)
si = 0
for ia, z in enumerate(zs):
    for l, pure, ex, co in bs.shells(z):
        maxexp[offs[si]:offs[si + 1]] = max(ex); si += 1
pts, own, w = isdf.candidates(mol, nrad=30)
Phi = isdf.ao_values(mol, bs, pts)
for cut in a.tight:
    T = maxexp > cut; Vm = ~T
    BV = B[:, Vm][:, :, Vm]
    PhiV = Phi[Vm]
    W = isdf.w_matrix(np.ascontiguousarray(BV), PhiV)
    kmax = int(max(a.ppa) * nat)
    t = time.perf_counter(); piv, _ = isdf.select_erf_greedy(PhiV, W, kmax); ts = time.perf_counter() - t
    print(f'tight cut {cut}: {T.sum()} tight AOs of {nao}; selection {ts:.1f}s', flush=True)
    for ppa in a.ppa:
        k = min(int(ppa * nat), len(piv)); sel = piv[:k]
        Pk = PhiV[:, sel]
        G = (Pk.T @ Pk) ** 2; e, U = np.linalg.eigh(G); kp = e > 1e-12 * e.max()
        C = W[:, sel] @ ((U[:, kp] / e[kp]) @ U[:, kp].T)  # (naux,k)
        Bh = B.copy()
        idx = np.ix_(np.arange(B.shape[0]), np.where(Vm)[0], np.where(Vm)[0])
        Bh[idx] = np.einsum('mk,pk,nk->pmn', Pk, C, Pk, optimize=True)
        K = isdf.df_K(Bh, D); E = -0.25 * np.sum(D * K)
        print(f'  ppa {ppa:5.1f} k {k:5d} dE {(E-Edf)*1e6:12.4f} uEh  maxdK {np.abs(K-Kdf).max():.2e}', flush=True)
