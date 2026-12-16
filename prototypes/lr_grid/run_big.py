"""LR exchange energy on a grid for large n, streaming: blocks are recollocated per
batch of occupied orbitals so nothing of size (npairs x grid) is ever stored.
--ktime also times the K-matrix route on the first batch and extrapolates."""
import argparse, math, time, resource, sys
from pathlib import Path
import numpy as np, ferric
from lrgrid import *
sys.path.insert(0, '/home/user/ferric/prototypes/pao_df')
import lr_aux
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=20)
ap.add_argument('--h',type=float,default=1.2); ap.add_argument('--margin',type=float,default=12.0)
ap.add_argument('--nb',type=int,default=6); ap.add_argument('--ref',action='store_true')
ap.add_argument('--ktime',action='store_true'); ap.add_argument('--stop',type=int,default=0)
a=ap.parse_args(); OM=0.3
mol=ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
ints=ferric.AoIntegrals(mol,bs); nao=ints.nao; nocc=ints.nelec//2
D=np.load(lr_aux.CACHE/f'D_C{a.n}.npy')
cache=Path(__file__).with_name('.cache'); cache.mkdir(exist_ok=True)
fk=cache/f'Kerf_C{a.n}.npy'
if fk.exists(): Kex=np.load(fk)
else:
    t=time.perf_counter(); _,Kex=ints.jk(D,operator='erf',omega=OM); Kex=np.asarray(Kex); np.save(fk,Kex)
    print(f'exact erf jk {time.perf_counter()-t:.1f}s',flush=True)
Eex=-0.25*np.sum(D*Kex); print(f'E_K,LR exact = {Eex:.9f} nao={nao} nocc={nocc}',flush=True)
if a.ref:
    for name,aux in (('jkfit',ferric.BasisSet.bundled(lr_aux.AUX)),('trim1',lr_aux.trimmed(mol,1.0,9)[0])):
        t=time.perf_counter(); df=ints.df_jk(aux,operator='erf',omega=OM); t1=time.perf_counter()-t
        t=time.perf_counter(); Kd=np.asarray(df.k(D)); t2=time.perf_counter()-t
        print(f'DF {name} naux={ints.n_aux(aux)} build {t1:.1f}s k {t2:.1f}s dE={(-0.25*np.sum(D*Kd)-Eex)*1e6:.4f} uEh maxK={np.abs(Kd-Kex).max():.2e} maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
        del df
S=ints.overlap(); C,_=occupied_from_density(D,S,nocc)
sh=build_shells(mol,bs); coords=np.array(mol.coords_bohr())
beta=optimal_beta(OM); wr=kernel_split(OM,beta)
g=make_grid(coords,a.h,a.margin); hk=Hockney(g,wr)
print(f'h={a.h} grid={g.n} ({np.prod(g.n)} pts, padded {np.prod(hk.N)})',flush=True)
t0=time.perf_counter(); tcol=0; tcon=0; tfft=0; E=0.0; done=0
for i0 in range(0,nocc,a.nb):
    Cb=C[:,i0:i0+a.nb]; nb=Cb.shape[1]
    R=np.zeros((nb,nao)+tuple(g.n))
    for A in range(len(sh)):
        for B in range(A+1):
            t=time.perf_counter(); r=collocate_pair(sh[A],sh[B],g,beta); tcol+=time.perf_counter()-t
            if r is None: continue
            t=time.perf_counter(); lo,hi,blk=r; sa,sb=sh[A],sh[B]
            sl=(slice(lo[0],hi[0]),slice(lo[1],hi[1]),slice(lo[2],hi[2]))
            R[(slice(None),slice(sa.off,sa.off+sa.nf))+sl]+=np.einsum('abxyz,bi->iaxyz',blk,Cb[sb.off:sb.off+sb.nf],optimize=True)
            if A!=B: R[(slice(None),slice(sb.off,sb.off+sb.nf))+sl]+=np.einsum('abxyz,ai->ibxyz',blk,Cb[sa.off:sa.off+sa.nf],optimize=True)
            tcon+=time.perf_counter()-t
    if a.ktime and i0==0:
        t=time.perf_counter(); Ri=R[0]
        V=np.concatenate([hk.potential(Ri[m:m+16]) for m in range(0,nao,16)])
        Kc=Ri.reshape(nao,-1)@V.reshape(nao,-1).T; tk=time.perf_counter()-t
        print(f'K route: one orbital (nao={nao} Poisson + projection) {tk:.1f}s -> x{nocc} = {tk*nocc:.0f}s',flush=True)
    t=time.perf_counter()
    for k in range(nb):
        i=i0+k; Cj=C[:,i:]  # j >= i
        for j0 in range(0,Cj.shape[1],16):
            rho=np.einsum('mj,mxyz->jxyz',Cj[:,j0:j0+16],R[k],optimize=True)
            V=hk.potential(rho); w=np.where(np.arange(j0,j0+rho.shape[0])==0,1.0,2.0)
            E-=a.h**3*float(np.einsum('j,jxyz,jxyz->',w,rho,V))
    tfft+=time.perf_counter()-t; done+=nb
    print(f'  {done}/{nocc} colloc {tcol:.0f}s contract {tcon:.0f}s pairs+FFT {tfft:.0f}s maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
    del R
    if a.stop and done>=a.stop: break
if done==nocc:
    print(f'RESULT n={a.n} h={a.h} dE={(E-Eex)*1e6:.4f} uEh total {time.perf_counter()-t0:.0f}s',flush=True)
