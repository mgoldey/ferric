"""Timing only (no density needed): one collocation pass for one orbital column and the
K-route cost for that orbital (nao Poisson solves + projection), any n. Fake orbital."""
import argparse, time, resource
import numpy as np, ferric
from lrgrid import *
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,nargs='+',default=[4,10,20,40]); ap.add_argument('--h',type=float,default=1.2)
ap.add_argument('--margin',type=float,default=10.); a=ap.parse_args(); OM=0.3
beta=optimal_beta(OM); wr=kernel_split(OM,beta)
for n in a.n:
    mol=ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{n}.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
    ints=ferric.AoIntegrals(mol,bs); nao=ints.nao; nocc=ints.nelec//2
    sh=build_shells(mol,bs); g=make_grid(np.array(mol.coords_bohr()),a.h,a.margin); hk=Hockney(g,wr)
    c=np.random.default_rng(0).normal(size=(nao,1)); R=np.zeros((1,nao)+tuple(g.n)); t=time.perf_counter(); nbl=0; byt=0
    for A in range(len(sh)):
        for B in range(A+1):
            r=collocate_pair(sh[A],sh[B],g,beta)
            if r is None: continue
            lo,hi,blk=r; sa,sb=sh[A],sh[B]; nbl+=1; byt+=blk.nbytes
            sl=(slice(lo[0],hi[0]),slice(lo[1],hi[1]),slice(lo[2],hi[2]))
            R[(slice(None),slice(sa.off,sa.off+sa.nf))+sl]+=np.einsum('abxyz,bi->iaxyz',blk,c[sb.off:sb.off+sb.nf],optimize=True)
            if A!=B: R[(slice(None),slice(sb.off,sb.off+sb.nf))+sl]+=np.einsum('abxyz,ai->ibxyz',blk,c[sa.off:sa.off+sa.nf],optimize=True)
    tc=time.perf_counter()-t; Ri=R[0]; t=time.perf_counter()
    V=np.concatenate([hk.potential(Ri[m:m+16]) for m in range(0,nao,16)]); tp=time.perf_counter()-t
    t=time.perf_counter(); K=Ri.reshape(nao,-1)@V.reshape(nao,-1).T; tm=time.perf_counter()-t
    print(f'n={n} nao={nao} nocc={nocc} grid={g.n} ({np.prod(g.n)}; padded {np.prod(hk.N)}) shellpairs={nbl} stored-blocks={byt/1e9:.2f}GB '
          f'colloc-pass {tc:.1f}s | per orbital: Poisson {tp:.2f}s proj {tm:.2f}s -> K build ~{(tp+tm)*nocc:.0f}s  R_i {Ri.nbytes/1e6:.0f}MB maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB',flush=True)
    del R,Ri,V
