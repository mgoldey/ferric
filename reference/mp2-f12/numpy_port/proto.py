import numpy as np, sys
def load(p):
    with open(p,'rb') as f:
        raw=f.read()
    nd=None
    # header: ndim unknown -> infer from meta by trying shapes
    return raw
def rd(path, ndim):
    raw=np.fromfile(path,dtype=np.uint8)
    sh=np.frombuffer(raw[:8*ndim].tobytes(),dtype='<u8')
    data=np.frombuffer(raw[8*ndim:].tobytes(),dtype='<f8')
    return data.reshape(tuple(sh))
d=sys.argv[1]
G={k:rd(f'{d}/{k}.bin',4) for k in ['coul','stg','stg2','yuk']}
f=rd(f'{d}/fock.bin',2); K=rd(f'{d}/kmat.bin',2); eps=rd(f'{d}/eps.bin',1); meta=rd(f'{d}/meta.bin',1)
nocc,nmo,ncab=int(meta[0]),int(meta[1]),int(meta[2]); gam=meta[4]; NP=nmo+ncab
print('nocc',nocc,'nmo',nmo,'ncabs',ncab,'gamma',gam)
O=slice(0,nocc); OBS=slice(0,nmo); C=slice(nmo,NP)
Gs=G['stg']; Gc=G['coul']; Gy=G['yuk']; Gb=G['stg2']
# R[m,P,n,Q]=(mP|nQ)=G[P,m,Q,n]
R=Gs.transpose(1,0,3,2)          # [m,P,n,Q]
# dense pair-space projection
keep=np.zeros((NP,NP),bool)
for P in range(NP):
    for Q in range(NP):
        Pv=(nocc<=P<nmo); Qv=(nocc<=Q<nmo); Pc=P>=nmo; Qc=Q>=nmo
        keep[P,Q]=(Pv and Qc) or (Pc and Qv) or (Pc and Qc)
kf=keep.reshape(-1)
Rk=R.transpose(0,2,1,3)*keep[None,None,:,:]     # [m,n,P,Q] masked <mn|F|PQ>
vk=Gc.transpose(1,3,0,2)*keep[None,None,:,:]     # [i,j,P,Q] <ij|1/r|PQ>
Vd=np.einsum('ijPQ,mnPQ->mnij',vk,Rk)
Xd=np.einsum('mnPQ,ijPQ->mnij',Rk,Rk)
t1=np.einsum('mnPQ,PR->mnRQ',Rk,f)*keep[None,None,:,:]
t2=np.einsum('mnPQ,QR->mnPR',Rk,f)*keep[None,None,:,:]
Bd=np.einsum('mnPQ,ijPQ->mnij',t1+t2,Rk)
def energy(V,X,B,eps,gam,fc=0):
    A=list(range(fc,nocc)); n=nocc
    t=np.zeros((n,n,n,n)); fcoef=-1/gam
    for a in A:
        for b in A:
            t[a,b,a,b]+=3/8*fcoef; t[a,b,b,a]+=1/8*fcoef
    cs=2*t-t.transpose(1,0,2,3)
    e=2*np.einsum('mnij,mnij->',V,cs)
    e+=np.einsum('mnij,mnij->',np.einsum('mnkl,klij->mnij',t,B),cs)
    emn=eps[:n,None]+eps[None,:n]
    e-=np.einsum('mn,mnij,mnij->',emn,np.einsum('mnkl,klij->mnij',t,X),cs)
    return e
# ---- 3C pieces
Y=Gy[O,:,:,:][:,O][:,:,O][:,:,:,O] if False else Gy[:nocc,:,:nocc,:][:,:nocc,:,:nocc]  # (m i|n j)
Y=np.einsum('minj->mnij',Gy[:nocc,:nocc,:nocc,:nocc])   # <mn|F/r|ij> = (m i|n j)
def proj_sub(Rm_, vv):  # Rm_[m,P,n,Q] , vv[P,i,Q,j]
    t=np.einsum('mpnq,piqj->mnij',Rm_[:,OBS,:,OBS] if False else R[:,:nmo,:,:nmo],vv[:nmo,:,:nmo,:])
    t+=np.einsum('mlnc,licj->mnij',R[:,:nocc,:,nmo:],vv[:nocc,:,nmo:,:])
    t+=np.einsum('mcnl,cilj->mnij',R[:,nmo:,:,:nocc],vv[nmo:,:,:nocc,:])
    return t
V3=Y-proj_sub(R,Gc)
X3=np.einsum('minj->mnij',Gb[:nocc,:nocc,:nocc,:nocc])-proj_sub(R,Gs)
print('V3-Vd',abs(V3-Vd).max(), 'X3-Xd',abs(X3-Xd).max(), 'V ',V3.ravel()[:2],Vd.ravel()[:2])
tau=gam**2*np.einsum('minj->mnij',Gb[:nocc,:nocc,:nocc,:nocc])
np.savez(f'{d}/proto.npz',V3=V3,Vd=Vd,X3=X3,Xd=Xd,Bd=Bd,tau=tau)
print('E dense  ',energy(Vd,Xd,Bd,eps,gam))
print('E V3,X3,Bd',energy(V3,X3,Bd,eps,gam))
