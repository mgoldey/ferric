"""Own-optimiser bound for systems whose reference SDP is out of reach (N2): certified lower bound
from smoothed L-BFGS on the dual, compared to E_FCI and the P-only bound.  usage: big_opt.py SYS x [maxiter]"""

import sys, time, numpy as np
import dualcert as dc, systems as S, opt

name, x = sys.argv[1], float(sys.argv[2])
mi = int(sys.argv[3]) if len(sys.argv) > 3 else 300
s = S.system(name, x, with_rdm=False, frame="lowdin")
prob = S.problem(s)
print(
    f"{name} x={x}: n_spin_orb={prob.sp.n} geminals={prob.sp.ng} E_FCI={s['e_fci']:.8f} E_HF={s['e_hf']:.8f}",
    flush=True,
)
print(f"  P-only (Y=0) bound {dc.bound(prob, None, None):.6f}", flush=True)
t = time.time()
YQ, YG, b, h = opt.maximize(
    prob,
    mus=(1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5),
    maxiter=mi,
    trace=lambda r: print(
        "  mu %.0e bound %.8f (gap to FCI %.3f mEh) nit %d t=%.0fs"
        % (r[0], r[1], 1e3 * (s["e_fci"] - r[1]), r[2], time.time() - t),
        flush=True,
    ),
)
print(
    f"  final certified bound {dc.certified_bound(prob, YQ, YG):.8f}; E_FCI - bound = {1e3 * (s['e_fci'] - b):.3f} mEh; violation {b - s['e_fci']:.2e}"
)
np.savez_compressed(
    f"/home/user/ferric-ml/ms-dual-cert/labels/bigopt_{name}_{x:.3f}.npz",
    YQ=YQ,
    YG=YG,
    bound=b,
    e_fci=s["e_fci"],
)
