"""Points-per-atom vs error for ISDF LR exchange; C4 (default) or any n."""
import argparse, time, resource, sys
import numpy as np, ferric
import isdf
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df')
import lr_aux

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=4)
ap.add_argument('--ppa', type=float, nargs='+', default=[5, 10, 15, 20, 30, 40, 60])
ap.add_argument('--sel', default='erf', choices=['erf', 'l2', 'l2w'])
ap.add_argument('--nrad', type=int, default=24)
ap.add_argument('--ref', action='store_true')
ap.add_argument('--nang', type=int, nargs=3, default=[14, 26, 50])
ap.add_argument('--rmax', type=float, default=9.0)
a = ap.parse_args()
OM = 0.3
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
mol = ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz')
bs = ferric.BasisSet.bundled('def2-svp'); aux = ferric.BasisSet.bundled(lr_aux.AUX)
ints = ferric.AoIntegrals(mol, bs); nao = ints.nao; nat = mol.natoms()
D = isdf.density(a.n, mol, bs)
t = time.perf_counter(); _, Kex = ints.jk(D, operator='erf', omega=OM); Kex = np.asarray(Kex); tex = time.perf_counter() - t
Eex = -0.25 * np.sum(D * Kex)
t = time.perf_counter(); Kl = np.asarray(ints.link_k(D, operator='erf', omega=OM, thresh=1e-11, screening='csb')[0]) if hasattr(ints, 'link_k') else None; tl = time.perf_counter() - t
print(f'C{a.n} nao={nao} natoms={nat} E_LR exact={Eex:.9f} jk {tex:.2f}s link_k {tl:.2f}s' + (f' dE_link={(-0.25*np.sum(D*Kl)-Eex)*1e6:.4f}' if Kl is not None else ''), flush=True)
t = time.perf_counter(); B = np.asarray(ints.df_mo(aux, np.eye(nao), np.eye(nao), operator='erf', omega=OM)); tb = time.perf_counter() - t
t = time.perf_counter(); Kdf = isdf.df_K(B, D); tdk = time.perf_counter() - t
Edf = -0.25 * np.sum(D * Kdf)
print(f'DF naux={B.shape[0]} B build {tb:.2f}s numpy K {tdk:.2f}s dE(DF-exact)={(Edf-Eex)*1e6:.4f} uEh maxdK={np.abs(Kdf-Kex).max():.1e}', flush=True)
if a.ref:
    t = time.perf_counter(); dj = ints.df_jk(aux, operator='erf', omega=OM); t1 = time.perf_counter() - t
    t = time.perf_counter(); Kd = np.asarray(dj.k(D)); t2 = time.perf_counter() - t
    print(f'ferric df_jk build {t1:.2f}s k {t2:.2f}s dE={(-0.25*np.sum(D*Kd)-Eex)*1e6:.4f}', flush=True)
pts, own, w = isdf.candidates(mol, nrad=a.nrad, nang=tuple(a.nang), rmax=a.rmax)
t = time.perf_counter(); Phi = isdf.ao_values(mol, bs, pts); W = isdf.w_matrix(B, Phi) if a.sel == 'erf' else None; tw = time.perf_counter() - t
print(f'candidates {pts.shape[0]} ({pts.shape[0]/nat:.0f}/atom), Phi+W {tw:.1f}s rss {rss():.2f}GB', flush=True)
kmax = int(max(a.ppa) * nat)
t = time.perf_counter()
if a.sel == 'erf':
    piv, gains = isdf.select_erf_greedy(Phi, W, kmax)
else:
    piv = isdf.select_l2_cholesky(Phi, kmax, w if a.sel == 'l2w' else None)
ts = time.perf_counter() - t
if W is None:
    t = time.perf_counter(); Phi = Phi[:, piv]; W = isdf.w_matrix(B, Phi); own = own[piv]; piv = np.arange(len(piv)); print(f'W for selected {time.perf_counter()-t:.1f}s', flush=True)
print(f'selection {a.sel}: {len(piv)} pts in {ts:.1f}s', flush=True)
print('ppa   k   dE_vsDF(uEh)  dE_vsExact  maxdK_vsDF  maxdK_vsExact  tV(s)  tK(s)  C/H share')
for ppa in a.ppa:
    k = min(int(ppa * nat), len(piv)); sel = piv[:k]
    Pk = Phi[:, sel]
    t = time.perf_counter(); V = isdf.isdf_V(Pk, W[:, sel]); tv = time.perf_counter() - t
    t = time.perf_counter(); K = isdf.isdf_K(Pk, V, D); tk = time.perf_counter() - t
    E = -0.25 * np.sum(D * K)
    zc = np.array(mol.atomic_numbers())[own[sel]]
    print(f'{ppa:5.1f} {k:5d} {(E-Edf)*1e6:12.4f} {(E-Eex)*1e6:11.4f} {np.abs(K-Kdf).max():11.2e} {np.abs(K-Kex).max():12.2e} {tv:6.2f} {tk:6.3f}  {np.sum(zc==6)/max(1,np.sum(mol.atomic_numbers()==np.int64(6)) if False else 1)}/{np.sum(zc==1)}', flush=True)
pass
print(f'peak rss {rss():.2f}GB')
