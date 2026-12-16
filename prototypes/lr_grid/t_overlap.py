import numpy as np, ferric, time
from lrgrid import *
mol=ferric.Molecule.from_xyz('/home/user/ferric/testdata/molecules/alkane_4.xyz'); bs=ferric.BasisSet.bundled('def2-svp')
ints=ferric.AoIntegrals(mol,bs); S=ints.overlap(); nao=ints.nao
sh=build_shells(mol,bs)
coords=np.array(mol.coords_bohr())
for beta,h in ((0.3,1.0),(0.3,0.7),(float('inf'),0.15)):
    g=make_grid(coords,h,12.0 if beta<1e9 else 6.0)
    t=time.perf_counter(); bl=collocate_all(sh,g,beta); t1=time.perf_counter()-t
    Sg=np.zeros((nao,nao))
    for A,B,lo,hi,blk in bl:
        a,b=sh[A],sh[B]; v=blk.sum((2,3,4))*h**3
        Sg[a.off:a.off+a.nf,b.off:b.off+b.nf]=v; Sg[b.off:b.off+b.nf,a.off:a.off+a.nf]=v.T
    print(beta,h,g.n,len(bl),f'{t1:.1f}s',np.abs(Sg-S).max())
