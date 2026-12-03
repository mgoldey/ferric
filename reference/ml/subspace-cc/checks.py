"""Verification of the machinery.  python checks.py"""

import sys, os, time, numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learned-cc")
)
import ad, lcc
from sscc import *
import geoms

es = np.einsum
t0 = time.time()
P = Problem(geoms.h2o(0.9572, 104.52))
H = P.H
print("no,nv", H.no, H.nv, "setup %.1fs" % (time.time() - t0))
rng = np.random.default_rng(0)
t1 = 0.05 * rng.standard_normal((H.no, H.nv))
t2 = antisym(0.05 * rng.standard_normal((H.no, H.no, H.nv, H.nv)))
t = time.time()
e, R1, R2 = residuals(H, t1, t2, W1)
print("numpy residual %.3fs" % (time.time() - t))
Ea, R1a, R2a = res_ad(H, ad.V(t1), ad.V(t2))
print(
    "1. AD residual vs lcc.residuals:",
    abs(Ea.val - e),
    np.abs(R1a.val - R1).max(),
    np.abs(R2a.val - R2).max(),
)

# 2. gradient of the Lagrangian vs finite differences along random antisym directions
L1 = 0.05 * rng.standard_normal(t1.shape)
L2 = antisym(0.05 * rng.standard_normal(t2.shape))
t = time.time()
Lv, g1, g2, E, LR = lagr_grad(H, t1, t2, L1, L2)
print("AD gradient %.3fs" % (time.time() - t))
d1 = rng.standard_normal(t1.shape)
d2 = antisym(rng.standard_normal(t2.shape))


def Lof(a, b):
    e, r1, r2 = residuals(H, a, b, W1)
    return e + pair(L1, L2, r1, r2)


eps = 1e-5
fd = (Lof(t1 + eps * d1, t2 + eps * d2) - Lof(t1 - eps * d1, t2 - eps * d2)) / (2 * eps)
# directional derivative from gradient: g1.d1 + 1/4 g2.d2 (g2 = 4 P dL/dt2, pairing uses 1/4 sum)
an = np.sum(g1 * d1) + 0.25 * np.sum(g2 * d2)
print("2. directional derivative AD vs FD:", an, fd, abs(an - fd))

# 3. Lambda: converge T, Lambda; stationarity + first-order energy response to a one-body perturbation
r = solve_ccsd(H)
print("CCSD E_corr", r["e"], "iters", r["iters"], "conv", r["converged"])
t = time.time()
L1, L2, it, res = solve_lambda(H, r["t1"], r["t2"])
print("Lambda: iters", it, "res", res, "%.1fs" % (time.time() - t))
# perturbation V: random symmetric spatial one-body operator in the MO basis (frozen orbitals)
V = rng.standard_normal((P.nact, P.nact))
V = 0.5 * (V + V.T)
hso_V, _, _ = spin_orbital(V, np.zeros((P.nact,) * 4), P.nocc)


def ecorr_total(lam):
    # total correlation-part CCSD energy incl. changed reference: E(lam) = e0t(lam)-e0 + corr; the
    # lcc 'ecorr' subtracts H.e0 of the *unperturbed* H, so compare perturbed E_total = e0_pert + ecorr
    h2 = P.h + lam * V
    hso, d, no = spin_orbital(h2, P.eri, P.nocc)
    H2 = Ham(hso, d, no)
    rr = lcc.solve(H2, W1, None, tol=1e-11)
    return H2.e0 + rr["e"], rr["converged"]


hd = hso_V


def Ltot(l):
    H2 = Ham(P.H.h + l * hd, P.H.d, P.H.no)
    E_, a, b = res_ad(H2, ad.V(r["t1"]), ad.V(r["t2"]))
    return H2.e0 + E_.val + pair(L1, L2, a.val, b.val)


def Etot(l):
    H2 = Ham(P.H.h + l * hd, P.H.d, P.H.no)
    E_, a, b = res_ad(H2, ad.V(r["t1"]), ad.V(r["t2"]))
    return H2.e0 + E_.val


for lam in (1e-3, 1e-4):
    ep, c1 = ecorr_total(lam)
    em, c2 = ecorr_total(-lam)
    dfd = (ep - em) / (2 * lam)
    dl = (Ltot(lam) - Ltot(-lam)) / (2 * lam)
    d0 = (Etot(lam) - Etot(-lam)) / (2 * lam)
    print(
        "3. lam=%g dE/dlam: FD of converged CCSD %.10f | Lagrangian(T,Lambda) %.10f (diff %.2e) | Lambda=0 %.10f (diff %.2e)"
        % (lam, dfd, dl, abs(dfd - dl), d0, abs(dfd - d0))
    )
# 4. Lambda=0 would be 'unrelaxed': also check Lagrangian dL/dT=0 residual
print("4. |dL/dT|max at solution:", res)
# 5. transport: identity at same geometry, and tiny displacement
P2 = Problem(geoms.h2o(0.9572 + 0.01, 104.52))
r2 = solve_ccsd(P2.H)
Wo, Wv = procrustes_rotations(P, P2)
tt = transport((r["t1"], r["t2"]), Wo, Wv)
print(
    "5. transport: |T_snap - T_new| rms before/after Procrustes: ",
    np.sqrt(np.mean((r["t2"] - r2["t2"]) ** 2)),
    np.sqrt(np.mean((tt[1] - r2["t2"]) ** 2)),
)
e_t, R1t, R2t = residuals(P2.H, tt[0], tt[1], W1)
print(
    "   E(transported T) - E_ccsd_new (mEh): %.4f ; E(untransported) %.4f"
    % (
        1e3 * (e_t - r2["e"]),
        1e3 * (residuals(P2.H, r["t1"], r["t2"], W1)[0] - r2["e"]),
    )
)
