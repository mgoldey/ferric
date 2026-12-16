"""How local is the grid K route with Boys orbitals? For a few mid-chain Boys
orbitals i: keep only AOs mu whose smoothed pair function rho~_{mu i} has norm
above tau, restrict the grid to the bounding box of what is kept (+pad), and
compare that orbital's K contribution to the full-box one. Timing-only for big n."""
import argparse, time, sys, resource
import numpy as np, ferric
from lrgrid import *
sys.path.insert(0,'/home/user/ferric/prototypes/pao_df'); import lr_aux
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=20); ap.add_argument('--h',type=float,default=1.2)
ap.add_argument('--margin',type=float,default=10.); ap.add_argument('--norb',type=int,default=3)
ap.add_argument('--taus',type=float,nargs='+',default=[1e-4,1e-5,1e-6,1e-7])
a=ap.parse_args(); OM=0.3
mol=ferric.Molecule.from_xyz(f'/home/user/ferric/testdata/molecules/alkane_{a.n}.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
ints=ferric.AoIntegrals(mol,bs); nao=ints.nao; nocc=ints.nelec//2
D=np.load(lr_aux.CACHE/f'D_C{a.n}.npy'); S=ints.overlap(); C,_=occupied_from_density(D,S,nocc)
b=ferric.boys_localize(mol,bs,C); Cl=np.asarray(b.c_loc()); cen=np.asarray(b.centers())
mid=np.argsort(np.abs(cen[:,np.argmax(np.ptp(cen,0))]-cen[:,np.argmax(np.ptp(cen,0))].mean()))[:a.norb]
sh=build_shells(mol,bs); coords=np.array(mol.coords_bohr())
beta=optimal_beta(OM); wr=kernel_split(OM,beta); g=make_grid(coords,a.h,a.margin); hk=Hockney(g,wr)
Cb=Cl[:,mid]; R=np.zeros((len(mid),nao)+tuple(g.n))
for A in range(len(sh)):
    for B in range(A+1):
        r=collocate_pair(sh[A],sh[B],g,beta)
        if r is None: continue
        lo,hi,blk=r; sa,sb=sh[A],sh[B]; sl=(slice(lo[0],hi[0]),slice(lo[1],hi[1]),slice(lo[2],hi[2]))
        R[(slice(None),slice(sa.off,sa.off+sa.nf))+sl]+=np.einsum('abxyz,bi->iaxyz',blk,Cb[sb.off:sb.off+sb.nf],optimize=True)
        if A!=B: R[(slice(None),slice(sb.off,sb.off+sb.nf))+sl]+=np.einsum('abxyz,ai->ibxyz',blk,Cb[sa.off:sa.off+sa.nf],optimize=True)
print(f'grid {g.n} padded {np.prod(hk.N)}')
for k,i in enumerate(mid):
    Ri=R[k]; t=time.perf_counter()
    V=np.concatenate([hk.potential(Ri[m:m+16]) for m in range(0,nao,16)])
    Kf=Ri.reshape(nao,-1)@V.reshape(nao,-1).T*a.h**3; tf=time.perf_counter()-t
    nrm=np.sqrt((Ri**2).sum((1,2,3))*a.h**3)
    for tau in a.taus:
        keep=np.where(nrm>tau*nrm.max())[0]
        sup=np.abs(Ri[keep]).max(0)>tau*np.abs(Ri).max()
        idx=[np.where(sup.any(axis=tuple(x for x in range(3) if x!=d)))[0] for d in range(3)]
        lo=[ix.min() for ix in idx]; hi=[ix.max()+1 for ix in idx]
        sub=Ri[keep][:,lo[0]:hi[0],lo[1]:hi[1],lo[2]:hi[2]]
        gs=Grid(g.origin,a.h,sub.shape[1:]); hks=Hockney(gs,wr)
        t=time.perf_counter()
        Vs=np.concatenate([hks.potential(sub[m:m+16]) for m in range(0,len(keep),16)])
        Ks=sub.reshape(len(keep),-1)@Vs.reshape(len(keep),-1).T*a.h**3; ts=time.perf_counter()-t
        Kt=np.zeros_like(Kf); Kt[np.ix_(keep,keep)]=Ks
        print(f'orb {i} tau={tau:g} kept {len(keep)}/{nao} AOs box {sub.shape[1:]} ({np.prod(sub.shape[1:])} vs {np.prod(g.n)}) '
              f't {ts:.2f}s vs full {tf:.2f}s  max|dK_i|={2*np.abs(Kt-Kf).max():.1e}  dE_i={-0.5*np.sum(D*(Kt-Kf))*1e6:.4f} uEh',flush=True)
