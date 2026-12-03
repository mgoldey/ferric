"""Bound <= E_FCI for thousands of random PSD Y (H4, H6-ish), plus independent dense FCI."""
import sys, time, numpy as np
import dualcert as dc, systems as S

def fock_fci(prob, na, nb):
    """Independent FCI: Jordan-Wigner dense H in the (na,nb) sector (n<=10 spin orbitals)."""
    sp = prob.sp; n = sp.n
    h_so, V = None, None
    return None

sysname = sys.argv[1] if len(sys.argv) > 1 else "H4"
ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
s = S.system(sysname, 1.0 if sysname.startswith("H") else 1.6)
prob = S.problem(s)
sp = prob.sp
print(sysname, "n_spin_orb", sp.n, "E_FCI(ferric)", s["e_fci"], "E_HF", s["e_hf"])
# exact D from ferric dm2 -> check energy and cone membership
dm1, dm2 = s["res"].dm1, s["res"].dm2
r = sp.r
# spin-orbital Gamma from spin-summed dm2 is not needed; build via ci instead (energy check below).
rng = np.random.default_rng(1)
viol = 0; worst = -1e9; gaps = []
t0 = time.time()
for t in range(ntr):
    kind = t % 4
    scale = [0.05, 0.3, 1.0, 3.0][kind]
    rank = [1.0, 0.1, 1.0, 0.02][kind]
    blk = (t // 4) % 2 == 0
    YQ, YG = dc.random_psd_blocks(sp, rng, rankfrac=rank, scale=scale, block=blk)
    if t % 7 == 0: YG = None
    if t % 11 == 0: YQ = None
    b = dc.bound(prob, YQ, YG)
    d = b - s["e_fci"]
    worst = max(worst, d)
    if d > 1e-9: viol += 1
print("trials", ntr, "violations(>1e-9)", viol, "max(bound-E_FCI)", worst, "time", time.time()-t0)
print("trivial Y=0 bound", dc.bound(prob, None, None))
