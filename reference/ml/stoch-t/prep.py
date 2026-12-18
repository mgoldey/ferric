"""Build a water cluster, run numpy CCSD (cached), evaluate EVERY unique-triple e_ijk (the exact population),
plus the cheap per-triple features. Saves cache/sys_<n>.npz.   usage: prep.py n"""

import ferric, numpy as np, time, sys, os
from stt_core import *
from geom import *

n = int(sys.argv[1])
fc = n
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
tag = "%d" % n if seed == 1 else "%d_s%d" % (n, seed)
els, xyz = water_cluster(n, seed=seed)
mol = to_mol(els, xyz)
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
R = reference(mol, bs, aux, "cache/t3_%s" % tag)
out = "cache/sys_%s.npz" % tag
t0 = time.time()
r = ccsd(R["eps"], R["B"], R["nocc"], frozen=fc)
print(
    "ccsd",
    r["ecorr"],
    r["iters"],
    "no,nv",
    r["no"],
    r["nv"],
    "time %.1f" % (time.time() - t0),
    flush=True,
)
no, nv = r["no"], r["nv"]
T = Triples(r)
tr, w = unique_triples(no)
t1, t2, B = r["t1"], r["t2"], r["B"]
tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
ovov = T.ovov
eps_pair = np.einsum(
    "ijab,iajb->ij", 2 * tau - tau.transpose(0, 1, 3, 2), ovov
)  # CCSD pair energies
nt = np.sqrt((tau**2).sum((2, 3)))  # ||tau_ij||
Boo = B[:, :no, :no]
K = np.einsum("Qij,Qij->ij", Boo, Boo)  # (ij|ij)
Jd = np.einsum("Qii,Qjj->ij", Boo, Boo)  # (ii|jj)
# localization-derived pair distances for canonical active occupieds
C = R["C"]
ints = R["ints"]
S = ints.overlap()
Cocc = C[:, fc : R["nocc"]]
loc = ferric.boys_localize(mol, bs, Cocc)
Cl = loc.c_loc()
cen = loc.centers()
U = Cocc.T @ S @ Cl
Wp = U**2
Wp /= Wp.sum(1, keepdims=True)
Dl = np.linalg.norm(cen[:, None] - cen[None], axis=2)
dpair = Wp @ Dl @ Wp.T  # population-weighted distance
t1n = np.sqrt((t1**2).sum(1))


# truncated-virtual evaluation: virtuals by amplitude weight in the three pairs
def subset(i, j, k, kk):
    sc = np.zeros(nv)
    for p, q in ((i, j), (j, k), (i, k)):
        sc += (tau[p, q] ** 2).sum(1) + (tau[p, q] ** 2).sum(0)
    sc += t1[i] ** 2 + t1[j] ** 2 + t1[k] ** 2
    return np.sort(np.argsort(-sc)[:kk])


k8, k4 = max(3, int(np.ceil(nv / 8))), max(4, int(np.ceil(nv / 4)))
N = len(tr)
e = np.zeros(N)
e8 = np.zeros(N)
e4 = np.zeros(N)
tfull = 0
t8 = 0
t4 = 0
for a, (i, j, k) in enumerate(tr):
    s = time.time()
    e[a] = T.e_ijk(i, j, k)
    tfull += time.time() - s
    s = time.time()
    e8[a] = T.e_ijk(i, j, k, subset(i, j, k, k8))
    t8 += time.time() - s
    s = time.time()
    e4[a] = T.e_ijk(i, j, k, subset(i, j, k, k4))
    t4 += time.time() - s
    if a % 200 == 0:
        print(a, N, "elapsed %.0f" % (time.time() - t0), flush=True)
E = float((w * e).sum())
print(
    "E_T numpy",
    E,
    "N",
    N,
    "k8,k4",
    k8,
    k4,
    "time/triple full %.4f tv8 %.5f tv4 %.5f" % (tfull / N, t8 / N, t4 / N),
)
np.savez(
    out,
    tr=tr,
    w=w,
    e=e,
    e8=e8,
    e4=e4,
    eps_pair=eps_pair,
    nt=nt,
    K=K,
    Jd=Jd,
    dpair=dpair,
    t1n=t1n,
    eo=r["eps"][:no],
    ev=r["eps"][no:],
    ecc=r["ecorr"],
    no=no,
    nv=nv,
    cost=np.array([tfull / N, t8 / N, t4 / N]),
)
try:
    ref = ferric.run_ccsd_t(mol, bs, aux, frozen_core=fc)
    print(
        "ferric run_ccsd_t: ccsd %.10f  (T) %.10f   numpy ccsd %.10f (T) %.10f   |dT| = %.2e  |dCCSD| = %.2e"
        % (
            ref.correlation_energy,
            ref.t_correction,
            r["ecorr"],
            E,
            abs(ref.t_correction - E),
            abs(ref.correlation_energy - r["ecorr"]),
        )
    )
    np.save(
        "cache/oracle_%s.npy" % tag,
        np.array([ref.correlation_energy, ref.t_correction]),
    )
except Exception as ex:
    print("oracle failed", ex)
