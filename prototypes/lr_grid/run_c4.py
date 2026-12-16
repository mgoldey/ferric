"""Energy + K matrix of LR (erf) exchange on a grid vs exact and DF, C4H10 / any n."""
import argparse, math, time, resource, sys
from pathlib import Path
import numpy as np, ferric
from lrgrid import *
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df')
import lr_aux

ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=4)
ap.add_argument('--h',type=float,nargs='+',default=[1.5,1.2,1.0,0.8])
ap.add_argument('--beta',type=str,default='opt'); ap.add_argument('--margin',type=float,default=12.0)
ap.add_argument('--eps',type=float,default=1e-11); ap.add_argument('--kmat',action='store_true')
ap.add_argument('--ref',action='store_true')
a=ap.parse_args()
OM=0.3
mol=ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
ints=ferric.AoIntegrals(mol,bs); nao=ints.nao; nocc=ints.nelec//2
D=np.load(lr_aux.CACHE/f'D_C{a.n}.npy')
cache=Path(__file__).with_name('.cache'); cache.mkdir(exist_ok=True)
fk=cache/f'Kerf_C{a.n}.npy'
if fk.exists(): Kex=np.load(fk)
else:
    t=time.perf_counter(); _,Kex=ints.jk(D,operator='erf',omega=OM); Kex=np.asarray(Kex); np.save(fk,Kex)
    print(f'exact erf jk {time.perf_counter()-t:.1f}s')
Eex=-0.25*np.sum(D*Kex); print(f'E_K,LR exact = {Eex:.9f}  nao={nao} nocc={nocc}')
if a.ref:
    for name,aux in (('jkfit',ferric.BasisSet.bundled(lr_aux.AUX)),('trim1',lr_aux.trimmed(mol,1.0,9)[0])):
        t=time.perf_counter(); df=ints.df_jk(aux,operator='erf',omega=OM); t1=time.perf_counter()-t
        t=time.perf_counter(); Kd=np.asarray(df.k(D)); t2=time.perf_counter()-t
        print(f'DF {name} naux={ints.n_aux(aux)} build {t1:.1f}s k {t2:.1f}s dE={(-0.25*np.sum(D*Kd)-Eex)*1e6:.4f} uEh maxK={np.abs(Kd-Kex).max():.2e} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
S=ints.overlap(); C,occ=occupied_from_density(D,S,nocc)
print('occ range',occ.min(),occ.max(),'D recon',np.abs(2*C@C.T-D).max())
sh=build_shells(mol,bs); coords=np.array(mol.coords_bohr())
beta=optimal_beta(OM) if a.beta=='opt' else float(a.beta); wr=kernel_split(OM,beta)
print(f'beta={beta:.4f} wr={wr:.4f}')
for h in a.h:
    g=make_grid(coords,h,a.margin)
    t0=time.perf_counter(); bl=collocate_all(sh,g,beta,a.eps); tc=time.perf_counter()-t0
    mb=sum(b[-1].nbytes for b in bl)/1e6
    hk=Hockney(g,wr)
    t0=time.perf_counter()
    K=np.zeros((nao,nao)); E=0.0
    for i in range(nocc):
        Ri=half_transformed(bl,sh,C[:,i:i+1],g,nao)[0]  # (nao, grid)
        if a.kmat:
            V=np.concatenate([hk.potential(Ri[m:m+16]) for m in range(0,nao,16)])
            K+=2*h**3*Ri.reshape(nao,-1)@V.reshape(nao,-1).T
        else:
            rho=np.einsum('mj,mxyz->jxyz',C,Ri)  # rho~_ij
            V=hk.potential(rho)
            E-=h**3*np.sum(rho*V)
    tk=time.perf_counter()-t0
    if a.kmat:
        K=(K+K.T)/2; E=-0.25*np.sum(D*K); extra=f' maxK={np.abs(K-Kex).max():.2e}'
    else: extra=''
    print(f'h={h} grid={g.n} ({np.prod(g.n)}) blocks={len(bl)} {mb:.0f}MB colloc {tc:.1f}s contract+FFT {tk:.1f}s dE={(E-Eex)*1e6:.4f} uEh{extra} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
