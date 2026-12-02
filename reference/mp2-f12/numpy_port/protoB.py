import numpy as np, sys
exec(open('proto.py').read().split("def energy")[0])      # tensors, dense V/X/B
kin=rd(f'{d}/kin.bin',2)
exec("def energy"+open('proto.py').read().split("def energy")[1].split("# ---- 3C pieces")[0])
n=nocc
W=np.zeros((NP,NP),bool)
for P in range(NP):
    for Q in range(NP):
        W[P,Q]= (P<nmo and Q<nmo) or (P<nocc and Q>=nmo) or (P>=nmo and Q<nocc)
Rfull=R.transpose(0,2,1,3)                # [m,n,P,Q]=<mn|F|PQ>
RW=Rfull*W[None,None]
def eletwo(M):  # apply f1+f2 on pair index of M[...,P,Q]
    return np.einsum('...PQ,PR->...RQ',M,f)+np.einsum('...PQ,QR->...PR',M,f)
# <RS|F|ij> = Rfull[ij,R,S]
t_ii = np.einsum('mnPQ,ijPQ->mnij',RW,eletwo(Rfull))     # (ii) <mn|F W f F|ij>
t_iv = np.einsum('mnPQ,ijPQ->mnij',RW,eletwo(RW))
# U
G2=Gb
X0=np.einsum('minj->mnij',G2[:n,:n,:n,:n])
eo=eps[:n]
U=0.5*(eo[:,None,None,None]+eo[None,:,None,None]+eo[None,None,:,None]+eo[None,None,None,:])*X0
U+=gam**2*X0
# 1/2{K,F^2}
KF=np.einsum('mP,Pinj->mnij',K[:n],G2[:,:n,:n,:n])            # K1 on bra m : sum_P K_mP (P i|n j)
KF+=np.einsum('nP,Pjmi->mnij',K[:n],G2[:,:n,:n,:n])           # K2 on bra n : (m i|P j)=(P j|m i)
KF+=np.einsum('iP,Pmnj->mnij',K[:n],G2[:,:n,:n,:n])           # K1 on ket i : sum_P K_iP (m P|n j)=(P m|n j)
KF+=np.einsum('jP,Pnmi->mnij',K[:n],G2[:,:n,:n,:n])           # K2 on ket j : (m i|n P)=(P n|m i)
U+=0.5*KF
# -F K F
FKF=np.einsum('mnPQ,PR,ijRQ->mnij',Rfull,K,Rfull)+np.einsum('mnPQ,QS,ijPS->mnij',Rfull,K,Rfull)
U-=FKF
B_der=U-t_ii-t_ii.transpose(2,3,0,1)+t_iv
print('max|Bd|',abs(Bd).max(),'  max|B_der-Bd|',abs(B_der-Bd).max())
np.save(f'{d}/B_der.npy',B_der)
# literal pyscf
hloc=f-kin+K     # v+J
def lit():
    Rbar_miPj=lambda: None
    # tmp[m,n,i,j]: sum_P Rb[m i|P j] h[n,P]  -> phys [m,n,i,j]
    tmp=np.einsum('Pjmi,nP->mnij',G2[:,:n,:n,:n],hloc[:n])
    B=0.5*(tmp+tmp.transpose(1,0,3,2))
    # - R K R  (electron 1 only here)
    B-=np.einsum('mnPQ,PR,ijRQ->mnij',Rfull,K,Rfull)
    # - R f R pieces  (projector terms) following pyscf
    # mPnk,PQ->mQnk ; RQikj : sum (m P|n k) f_PQ (Q i|k j)
    B-=np.einsum('mPnk,PQ,Qikj->mnij',R[:,:,:,:n],f,R[:,:,:,:n].transpose(1,0,2,3)) if False else 0
    return B
print('lit skipped; B_der vs Bd shape ok')
print('E dense', energy(Vd,Xd,Bd,eps,gam), ' E with B_der', energy(Vd,Xd,B_der,eps,gam))
Bnk=B_der-(0.5*KF-FKF)
print('K-terms magnitude',abs(0.5*KF-FKF).max(),' |Bnoncoul K - Bd|',abs(Bnk-Bd).max())
Bnt=B_der-gam**2*X0
print('no tau: ',abs(Bnt-Bd).max())
z=np.load(f'{d}/proto.npz'); print('E(V3,X3,B_der)=',energy(z['V3'],z['X3'],B_der,eps,gam))
