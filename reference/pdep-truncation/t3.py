import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *; from pno import *; import time
from ferric import AoIntegrals
atoms=WATER_DIMER
d=prepare(atoms,'cc-pvdz',tag='water2_cc-pvdz'); b=blocks(d)
mol=Molecule.from_xyz_string(xyz(atoms)); bs=BasisSet.bundled('cc-pvdz'); ao=AoIntegrals(mol,bs)
r=run_rhf(mol,bs); C=r.mo_coefficients(); no=int(d['no'])
dip=ao.dipole()
t=time.time(); L=boys_localize(C[:,:no],dip); print('boys',time.time()-t)
# centers
R=np.array([L.T@(C[:,:no].T@x@C[:,:no])@L for x in dip]); print('loc spread',np.sum(R[:,range(no),range(no)]**2))
R0=np.array([(C[:,:no].T@x@C[:,:no]) for x in dip]); print('canon',np.sum(R0[:,range(no),range(no)]**2))
Bl,=local_blocks(L,b['Bov']); K=pair_integrals(Bl)
Floc=L.T@np.diag(b['eo'])@L
ref=mp2_parts(b['Bov'],b['eo'],b['ev'])[2]; print('ref',ref)
for tc in (0,1e-5,1e-6,1e-7,1e-8):
    pr=pno_bases(K,np.diag(Floc),b['ev'],tc); e,it=pno_lmp2(K,Floc,b['ev'],pr)
    st=pno_stats(pr,no,b['Bov'].shape[2]); corr=sum((1 if i==j else 2)*(p['e0_full']-p['e0_pno']) for (i,j),p in pr.items())
    print(tc,e-ref,'corrected',e+corr-ref,it,st['n_mean'],st['n_max'])
