"""Is the accuracy floor the normal equations (G = X^T X squares cond(X))? C4: compare
V from G^+ (rcond sweep) with V from a QR least-squares fit on the explicit pair matrix X."""
import sys, numpy as np, ferric, scipy.linalg as sl
import isdf
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df'); import lr_aux
OM = 0.3; n = 4
mol = ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{n}.xyz')
bs = ferric.BasisSet.bundled('def2-svp'); aux = ferric.BasisSet.bundled(lr_aux.AUX)
ints = ferric.AoIntegrals(mol, bs); nao = ints.nao; nat = mol.natoms()
D = isdf.density(n, mol, bs)
B = np.asarray(ints.df_mo(aux, np.eye(nao), np.eye(nao), operator='erf', omega=OM))
Kdf = isdf.df_K(B, D); Edf = -0.25 * np.sum(D * Kdf)
pts, own, w = isdf.candidates(mol, nrad=36)
Phi = isdf.ao_values(mol, bs, pts); W = isdf.w_matrix(B, Phi)
piv, _ = isdf.select_erf_greedy(Phi, W, 160 * nat)
iu = np.triu_indices(nao); wt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))  # symmetric pair space
Bp = B[:, iu[0], iu[1]] * wt  # (naux, npair)
for ppa in (80, 120, 160):
    s = piv[:ppa * nat]; Pk = Phi[:, s]
    G = (Pk.T @ Pk) ** 2
    print(f'ppa {ppa}: cond(G) = {np.linalg.cond(G):.2e}')
    for rc in (1e-10, 1e-12, 1e-14, 1e-16):
        V = isdf.isdf_V(Pk, W[:, s], rcond=rc); K = isdf.isdf_K(Pk, V, D)
        print(f'   G^+ rcond {rc:.0e}: dE {(-0.25*np.sum(D*K)-Edf)*1e6:10.4f} uEh maxdK {np.abs(K-Kdf).max():.2e}')
    X = (Pk[iu[0]] * Pk[iu[1]]) * wt[:, None]  # (npair, k)
    Q, R, P = sl.qr(X, mode='economic', pivoting=True)
    rk = np.sum(np.abs(np.diag(R)) > 1e-13 * abs(R[0, 0]))
    Cc = np.zeros((B.shape[0], len(s)))
    Cc[:, P[:rk]] = sl.solve_triangular(R[:rk, :rk], (Bp @ Q[:, :rk]).T).T
    V = Cc.T @ Cc; K = isdf.isdf_K(Pk, V, D)
    print(f'   QR lstsq (rank {rk}): dE {(-0.25*np.sum(D*K)-Edf)*1e6:10.4f} uEh maxdK {np.abs(K-Kdf).max():.2e}', flush=True)
