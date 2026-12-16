"""Single-thread wall time at C20: exact erf K (jk, link_k CSB), ferric DF-K (jkfit), and the
ISDF K contraction at k = ppa * natoms (random Phi/V of the right shape: cost only)."""
import sys, time, resource, numpy as np, ferric
import isdf
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df'); import lr_aux
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
skip_df = '--nodf' in sys.argv
OM = 0.3
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
mol = ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{n}.xyz')
bs = ferric.BasisSet.bundled('def2-svp'); ints = ferric.AoIntegrals(mol, bs); nao = ints.nao; nat = mol.natoms()
D = isdf.density(n, mol, bs)
t = time.perf_counter(); Kl, st = ints.link_k(D, operator='erf', omega=OM, thresh=1e-11, screening='csb'); print(f'C{n} nao={nao} link_k csb {time.perf_counter()-t:.1f}s rss {rss():.2f}', flush=True)
t = time.perf_counter(); _, Kj = ints.jk(D, operator='erf', omega=OM); print(f'jk erf {time.perf_counter()-t:.1f}s dE(link-jk)={-0.25*np.sum(D*(np.asarray(Kl)-np.asarray(Kj)))*1e6:.4f} uEh rss {rss():.2f}', flush=True)
if not skip_df:
    aux = ferric.BasisSet.bundled(lr_aux.AUX)
    t = time.perf_counter(); dj = ints.df_jk(aux, operator='erf', omega=OM, memory_budget_gb=2.0); t1 = time.perf_counter() - t
    t = time.perf_counter(); Kd = np.asarray(dj.k(D)); t2 = time.perf_counter() - t
    print(f'df_jk naux={ints.n_aux(aux)} build {t1:.1f}s k {t2:.1f}s rss {rss():.2f}', flush=True); del dj
rng = np.random.default_rng(0)
for ppa in (40, 80, 120, 160):
    k = ppa * nat
    Phi = rng.normal(size=(nao, k)); V = rng.normal(size=(k, k)); V = V + V.T
    t = time.perf_counter(); K = isdf.isdf_K(Phi, V, D); tk = time.perf_counter() - t
    print(f'ISDF K ppa {ppa} k {k}: {tk:.2f}s  V {V.nbytes/1e9:.2f} GB rss {rss():.2f}', flush=True)
    del Phi, V, K
