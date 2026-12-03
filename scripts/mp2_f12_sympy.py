#!/usr/bin/env python3
"""MP2-F12 (3C, SP fixed amplitudes, exact Slater geminal): kernels, cusp, commutator,
spin adaptation, the Q12 projector and the 3C removal algebra.

Derivation: `book/src/10-mp2/12-mp2-f12.md#mp2-f12`. Code:
crates/ferric-mp2/src/f12_mp2.rs (build_tensors, intermediates,
energy_from_intermediates, dense_intermediates, default_gamma).

Working equations (geminal F = exp(-g r12), correlation factor f = -F/g, closed shell,
occupied i,j,k,l,m,n; P,Q over the RIBS orbitals = OBS orbitals p (occupied o, virtual a)
plus CABS c):

  V_mn,ij = <mn|F Q r12^-1|ij>, X_mn,ij = <mn|F Q F|ij>, B_mn,ij = <mn|F Q (f1+f2) Q F|ij>
  Q12 = 1 - P1P2 - O1C2 - C1O2   (P = OBS projector, O occupied, C CABS)
  t_mn,kl = -(3/8 d_mk d_nl + 1/8 d_ml d_nk)/g,   c = 2 t - t(k<->l)
  E_F12 = sum 2 c V + t B c - (e_m + e_n) t X c

Checks (each label carries "[name]"):
  [kernels]      f/r12, f^2 and |grad f|^2 are the libint2 yukawa/stg kernels:
                 f/r = -yukawa(g)/g, f^2 = stg(2g)/g^2, |grad f|^2 = stg(2g); f'(0) = 1.
  [cusp]         the Kato conditions (singlet 1/2, triplet 1/4) fix the fixed-amplitude
                 pair function: direct 3/8, exchange 1/8.
  [commutator]   F (T1+T2) F = 1/2 {T1+T2, F^2} + (F')^2 for any psi (sympy, 6 variables);
                 a local potential commutes with F.
  [spin]         the closed-shell Hylleraas functional 2 sum c K + sum c D t, c = 2t - t^T,
                 equals the spin-orbital MP2 energy at its stationary point (tiny random
                 model, brute force over spin orbitals).
  [Q-projector]  (1-O1)(1-O2) - V1V2 = 1 - P1P2 - O1C2 - C1O2 as matrices on the pair space
                 of a random orthonormal partition O+V+C; idempotent.
  [3C-vs-dense]  the 3C removal algebra (V = Y - sum_W R v, X = X0 - sum_W R R,
                 B = U - (ii) - (ii)^T + (iv)) equals the dense Q-projector sums when the
                 exact integrals Y, X0, U are replaced by their all-RI contractions
                 (random Hermitian data in a finite orthonormal pair space).
  [gamma-limit]  as g -> oo the three intermediates and E_F12 vanish as g^-3: symbolic
                 coalescence integrals; E = 0 at g = oo recovers MP2.
  [singles]      the CABS singles energy 2 f_v^T t, t = -(F_vv - e)^-1 f_v, is the
                 second-order energy of a closed-shell (two-electron) single-excitation
                 block, checked against the lowest eigenvalue shift of the block matrix
                 [[e, f^T], [f, F_vv]] scaled to second order.
  [df-robust]    the robust density-fitting form (Manby): with Coulomb-metric fit
                 coefficients d, (ab|O|cd) = d_ab^T E_cd + E_ab^T d_cd - d_ab^T W d_cd + e_ab^T O e_cd
                 exactly, so the fit error of the robust form is the product of the two
                 residual densities (second order), while the plain fit error is first
                 order.
  [coupling2]    eliminating the conventional doubles amplitudes from the Hylleraas functional
                 E(T) = sum D T(2T - T^T) + 2 sum (2T - T^T)(g + f c) (g the integrals, c the
                 F12-conventional coupling C of the fixed amplitudes) leaves the stationary
                 value -sum x(2x - x^T)/D, x = g + f c: first order 2 f sum c(2T0 - T0^T)
                 with T0 = -g/D (the coupling), second order -f^2 sum c(2c - c^T)/D, the
                 `-C D^-1 C` lowering of B~ (random nonsymmetric g, c; exact quadratic).
  [cgtg]         the Gaussian-geminal kernels: the 1D Gaussian integral of two Gaussian
                 charge densities with exp(-z (x1-x2)^2) is pi/sqrt(Delta) exp(-lam R^2),
                 Delta = pq + (p+q) z, lam = pq z/Delta (sympy); |grad F|^2 and F^2 of a sum
                 of Gaussians have the weights 4 a_i a_j r^2 and 1; and the STG-6G fit
                 moments against the Slater ones (int r F dr -10.9, int r^2 F^2 dr -4.4,
                 int r^2 F'^2 dr +2.9 percent) -- why the fit is not the Slater geminal.
  [b-identity]   the kinetic energy of B is removed by the Fock equation:
                 <mn|F f F|ij> - 1/2 (e_m+e_n+e_i+e_j) <F^2> - (F')^2 =
                 1/2 <{K,F^2}> - <F K F>  (check on the operator level with random
                 symmetric matrices standing for K and f = t + u - K with u local).

Mutations (each turns the script red; exact one-occurrence substitutions):
  C_SINGLET = sp.Rational(1, 2)  ->  sp.Rational(1, 4)            ([cusp] fails)
  KERNEL_F2_EXPONENT = 2  ->  1                                    ([kernels] fails)
  COMMUTATOR_COEFF = sp.Rational(1, 2)  ->  sp.Rational(1, 4)      ([commutator] fails)
  SPIN_FACTOR = 2.0  ->  1.0                                       ([spin] fails)
  REMOVE_OCC_CABS = True  ->  False                                ([Q-projector] fails)
  B_IV_SIGN = 1.0  ->  -1.0                                        ([3C-vs-dense] fails)
  B_TAU_COEFF = 1.0  ->  0.5                                       ([b-identity] fails)
  SINGLES_FACTOR = 2.0  ->  1.0                                    ([singles] fails)
  ROBUST_LAST = 1.0  ->  0.0                                       ([df-robust] fails)
  COUPLING2_SIGN = -1.0  ->  1.0                                   ([coupling2] fails)
  GAUSS_DELTA_ZETA = 1  ->  2                                      ([cgtg] fails)
Exits nonzero on any failed check; prints "FAIL [name]".
"""

import itertools
import sys

import numpy as np
import sympy as sp

failures = []


def check(label, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{label}] {detail}")
    if not ok:
        failures.append(label)


# --- transcriptions of the code ---------------------------------------------------

C_SINGLET = sp.Rational(1, 2)  # Kato: singlet pair, d psi/d r12 = 1/2 psi at r12 = 0
C_TRIPLET = sp.Rational(1, 4)  # Kato: triplet pair, 1/4
KERNEL_F2_EXPONENT = 2  # f^2 and |grad f|^2 are exp(-2 g r12): stg(2g)
# F T F - 1/2 {T,F^2} = COEFF * (|grad_1 F|^2 + |grad_2 F|^2)
COMMUTATOR_COEFF = sp.Rational(1, 2)  # commutator
SPIN_FACTOR = 2.0  # E = SPIN_FACTOR * sum c K + sum c D t  (closed-shell Hylleraas)
REMOVE_OCC_CABS = True  # Q12 also removes occupied x CABS and CABS x occupied
B_IV_SIGN = 1.0  # B = U - (ii) - (ii)^T + B_IV_SIGN * (iv)
SINGLES_FACTOR = 2.0  # two electrons per occupied orbital
ROBUST_LAST = 1.0  # weight of the -D^T W D term of the robust fit
# elimination: B~ = B + COUPLING2_SIGN * C D^-1 C, E2 = t^2 (..) of it
COUPLING2_SIGN = -1.0  # sign of the second-order term
# Delta = p q + GAUSS_DELTA_ZETA (p + q) z in the Gaussian-geminal kernel
GAUSS_DELTA_ZETA = 1  # Gaussian-geminal Delta
B_TAU_COEFF = 1.0  # tau = B_TAU_COEFF * g^2 <F^2> in U


# --- [kernels] --------------------------------------------------------------------


def claim_kernels():
    g, r = sp.symbols("g r", positive=True)
    f = -sp.exp(-g * r) / g
    stg = lambda z: sp.exp(-z * r)
    yuk = lambda z: sp.exp(-z * r) / r
    ok = sp.simplify(f / r + yuk(g) / g) == 0
    ok &= sp.simplify(f**2 - stg(KERNEL_F2_EXPONENT * g) / g**2) == 0
    ok &= sp.simplify(sp.diff(f, r) ** 2 - stg(KERNEL_F2_EXPONENT * g)) == 0
    ok &= sp.simplify(sp.diff(f, r).subs(r, 0) - 1) == 0
    check(
        "kernels",
        bool(ok),
        "f/r = -yukawa/g, f^2 = stg(2g)/g^2, |f'|^2 = stg(2g), f'(0) = 1",
    )


# --- [cusp] -----------------------------------------------------------------------


def claim_cusp():
    # The F12 part of a pair function with spatial symmetry s = +1 (singlet) or -1
    # (triplet), at coalescence: psi_F12 ~ f'(0) r12 * a_s * phi_i phi_j with the
    # coefficient a_s of the symmetrized product; Kato demands a_s = 1/2 / 1/4 times
    # the value of the (pair-symmetrized) HF pair function. The fixed amplitudes
    # t_direct d_ik d_jl + t_exch d_il d_jk act on (phi_i phi_j + s phi_j phi_i)/2:
    td, te = sp.symbols("td te")
    sol = sp.solve([td + te - C_SINGLET, td - te - C_TRIPLET], [td, te], dict=True)[0]
    check(
        "cusp",
        sol[td] == sp.Rational(3, 8) and sol[te] == sp.Rational(1, 8),
        f"direct {sol[td]}, exchange {sol[te]} (singlet {C_SINGLET}, triplet {C_TRIPLET})",
    )


# --- [commutator] -----------------------------------------------------------------


def claim_commutator():
    x1, y1, z1, x2, y2, z2, g = sp.symbols("x1 y1 z1 x2 y2 z2 g", positive=True)
    q1, q2 = (x1, y1, z1), (x2, y2, z2)
    r12 = sp.sqrt(sum((a - b) ** 2 for a, b in zip(q1, q2)))
    psi = sp.Function("psi")(*q1, *q2)
    F = sp.exp(-g * r12)

    def T(u):
        return -sp.Rational(1, 2) * sum(sp.diff(u, v, 2) for v in (*q1, *q2))

    lhs = F * T(F * psi)
    rhs = sp.Rational(1, 2) * (T(F**2 * psi) + F**2 * T(psi))
    grad2 = sum(sp.diff(F, v) ** 2 for v in (*q1, *q2))  # |grad_1 F|^2 + |grad_2 F|^2
    resid = sp.simplify(sp.expand(lhs - rhs - COMMUTATOR_COEFF * grad2 * psi))
    # (F')^2 = g^2 F^2 and |grad_1 F|^2 + |grad_2 F|^2 = 2 (F')^2
    resid2 = sp.simplify(grad2 - 2 * g**2 * F**2)
    # a local potential u(r1) + w(r2) commutes with F
    u, w = sp.Function("u")(*q1), sp.Function("w")(*q2)
    resid3 = sp.simplify(F * ((u + w) * F * psi) - ((u + w) * F**2 * psi))
    check(
        "commutator",
        resid == 0 and resid2 == 0 and resid3 == 0,
        "F T F = 1/2 {T,F^2} + (F')^2, |grad F|^2 = 2 g^2 F^2, [u, F] = 0",
    )


# --- [spin] -----------------------------------------------------------------------


def claim_spin():
    rng = np.random.default_rng(3)
    no, nv = 2, 3
    # random "integrals" (ia|jb) with the real-orbital symmetries
    k = rng.normal(size=(no, nv, no, nv))
    k = k + k.transpose(2, 3, 0, 1)  # (ia|jb) = (jb|ia)
    eo = -rng.random(no) - 0.5
    ev = rng.random(nv) + 0.5
    kab = k.transpose(0, 2, 1, 3)  # K[i,j,a,b] = (ia|jb)
    d = (ev[None, None, :, None] + ev[None, None, None, :]) - (
        eo[:, None, None, None] + eo[None, :, None, None]
    )
    # spin-orbital MP2: 1/4 sum |<ij||ab>|^2 / D
    n2o, n2v = 2 * no, 2 * nv
    so_k = np.zeros((n2o, n2o, n2v, n2v))
    for i, j, a, b in itertools.product(range(n2o), range(n2o), range(n2v), range(n2v)):
        ii, si = i % no, i // no
        jj, sj = j % no, j // no
        aa, sa = a % nv, a // nv
        bb, sb = b % nv, b // nv
        v = 0.0
        if si == sa and sj == sb:
            v += kab[ii, jj, aa, bb]
        if si == sb and sj == sa:
            v -= kab[ii, jj, bb, aa]
        so_k[i, j, a, b] = v
    dso = np.zeros_like(so_k)
    for i, j, a, b in itertools.product(range(n2o), range(n2o), range(n2v), range(n2v)):
        dso[i, j, a, b] = ev[a % nv] + ev[b % nv] - eo[i % no] - eo[j % no]
    e_so = -0.25 * np.sum(so_k**2 / dso)

    # closed-shell Hylleraas functional with c = 2t - t^T, stationary at t = -K/D
    def functional(t):
        c = 2 * t - t.transpose(0, 1, 3, 2)
        return SPIN_FACTOR * np.sum(c * kab) + np.sum(c * d * t)

    t_star = -kab / d
    e_cs = functional(t_star)
    # stationarity by finite difference along a random direction
    dt = rng.normal(size=t_star.shape)
    h = 1e-6
    grad = (functional(t_star + h * dt) - functional(t_star - h * dt)) / (2 * h)
    check(
        "spin",
        abs(e_cs - e_so) < 1e-10 and abs(grad) < 1e-6,
        f"closed-shell Hylleraas {e_cs:.10f} vs spin-orbital MP2 {e_so:.10f}, dJ/dt = {grad:.1e}",
    )


# --- [Q-projector] ----------------------------------------------------------------


def claim_q_projector():
    no, nv, nc = 2, 3, 4
    n = no + nv + nc
    sl_o, sl_v, sl_c = slice(0, no), slice(no, no + nv), slice(no + nv, n)

    def proj(sl):
        p = np.zeros((n, n))
        idx = np.arange(n)[sl]
        p[idx, idx] = 1.0
        return p

    O, Vv, C = proj(sl_o), proj(sl_v), proj(sl_c)
    P = O + Vv
    I = np.eye(n)
    kron = np.kron
    q_def = kron(I - O, I - O) - kron(Vv, Vv)
    if REMOVE_OCC_CABS:
        q_code = np.eye(n * n) - kron(P, P) - kron(O, C) - kron(C, O)
    else:
        q_code = np.eye(n * n) - kron(P, P)
    ok = np.allclose(q_def, q_code) and np.allclose(q_code @ q_code, q_code)
    check(
        "Q-projector", bool(ok), "(1-O1)(1-O2) - V1V2 = 1 - P1P2 - O1C2 - C1O2, Q^2 = Q"
    )


# --- [3C-vs-dense] ----------------------------------------------------------------


def claim_3c_vs_dense():
    rng = np.random.default_rng(11)
    no, nv, nc = 2, 3, 4
    n = no + nv + nc
    pairs = list(itertools.product(range(n), repeat=2))
    removed = np.array(
        [
            (p < no + nv and q < no + nv)
            or (p < no and q >= no + nv)
            or (p >= no + nv and q < no)
            for p, q in pairs
        ]
    )
    npair = no * no
    # R[(mn),(PQ)] = <mn|F|PQ>, v[(ij),(PQ)] = <ij|1/r|PQ>: random; f one-electron Fock, hermitian
    R = rng.normal(size=(npair, n * n))
    v = rng.normal(size=(npair, n * n))
    f = rng.normal(size=(n, n))
    f = f + f.T
    kron_f = np.kron(f, np.eye(n)) + np.kron(np.eye(n), f)  # f1 + f2 on the pair space
    keep = ~removed
    # dense (RI in the pair space, Q applied as the diagonal projector)
    Rk, vk = R * keep, v * keep
    V_d = Rk @ vk.T
    X_d = Rk @ Rk.T
    B_d = Rk @ kron_f @ Rk.T
    # 3C: exact parts replaced by their all-RI contractions Y = R v^T, X0 = R R^T, U = R (f1+f2) R^T
    Rw, vw = R * removed, v * removed
    Y = R @ v.T
    X0 = R @ R.T
    U = R @ kron_f @ R.T
    V_c = Y - Rw @ vw.T
    X_c = X0 - Rw @ Rw.T
    ii = Rw @ kron_f @ R.T
    iv = Rw @ kron_f @ Rw.T
    B_c = U - ii - ii.T + B_IV_SIGN * iv
    ok = np.allclose(V_d, V_c) and np.allclose(X_d, X_c) and np.allclose(B_d, B_c)
    err = max(abs(V_d - V_c).max(), abs(X_d - X_c).max(), abs(B_d - B_c).max())
    check("3C-vs-dense", bool(ok), f"V, X, B max deviation {err:.1e}")


# --- [gamma-limit] ----------------------------------------------------------------


def claim_gamma_limit():
    g, r = sp.symbols("g r", positive=True)
    f = -sp.exp(-g * r) / g
    # leading coalescence integrals int d^3r12 (kernel) = 4 pi int r^2 (kernel) dr
    ang = 4 * sp.pi
    v_int = sp.integrate(ang * r**2 * f / r, (r, 0, sp.oo))  # f/r12
    x_int = sp.integrate(ang * r**2 * f**2, (r, 0, sp.oo))  # f^2
    tau_int = sp.integrate(ang * r**2 * sp.diff(f, r) ** 2, (r, 0, sp.oo))  # (f')^2
    # amplitudes of the fixed ansatz carry 1/g in the F-normalization; in the f
    # normalization used here t = 1/2 (the cusp coefficient), so
    # E ~ 2 t V + t^2 (tau-part) ~ g^-3
    e_lead = sp.simplify(2 * sp.Rational(1, 2) * v_int + sp.Rational(1, 4) * tau_int)
    p_v = sp.limit(sp.log(abs(v_int)) / sp.log(g), g, sp.oo)
    p_x = sp.limit(sp.log(abs(x_int)) / sp.log(g), g, sp.oo)
    p_t = sp.limit(sp.log(abs(tau_int)) / sp.log(g), g, sp.oo)
    ok = (p_v, p_x, p_t) == (-3, -5, -3) or (p_v, p_x, p_t) == (
        sp.Integer(-3),
        sp.Integer(-5),
        sp.Integer(-3),
    )
    check(
        "gamma-limit",
        bool(ok) and sp.limit(e_lead, g, sp.oo) == 0,
        f"V ~ g^{p_v}, X ~ g^{p_x}, tau ~ g^{p_t}; E_F12 -> 0",
    )


# --- [coupling2] ------------------------------------------------------------------


def claim_coupling2():
    rng = np.random.default_rng(7)
    nv = 3
    g = rng.normal(size=(nv, nv))
    c = rng.normal(size=(nv, nv))
    d = rng.uniform(0.5, 2.0, size=(nv, nv))
    d = d + d.T  # D_ab = D_ba (e_a + e_b - e_i - e_j)
    f = -0.8
    n = nv * nv
    perm = np.zeros((n, n))
    for a in range(nv):
        for b in range(nv):
            perm[a * nv + b, b * nv + a] = 1.0
    q = 2.0 * np.eye(n) - perm  # (2T - T^T) on vec(T)
    s_d = np.diag(d.reshape(-1))

    def e_min(tau):
        x = (g + tau * f * c).reshape(-1)
        # E(T) = T^T S Q T + 2 T^T Q x, stationary at 2 S Q T = -2 Q x
        t = np.linalg.solve(s_d @ q, -(q @ x))
        return t @ s_d @ q @ t + 2.0 * t @ q @ x

    e0, e1, e2 = e_min(0.0), e_min(1.0), e_min(-1.0)
    lin, quad = (
        (e1 - e2) / 2.0,
        (e1 + e2) / 2.0 - e0,
    )  # E(tau) is exactly quadratic in tau
    t0 = -g / d
    first = 2.0 * f * np.sum(c * (2.0 * t0 - t0.T))
    second = COUPLING2_SIGN * f * f * np.sum(c * (2.0 * c - c.T) / d)
    ok = abs(lin - first) < 1e-10 and abs(quad - second) < 1e-10
    ok = (
        ok and abs(e0 + np.sum(g * (2.0 * g - g.T) / d)) < 1e-10
    )  # tau = 0 is plain MP2
    check(
        "coupling2",
        bool(ok),
        f"first {lin:.6f} vs {first:.6f}, second {quad:.6f} vs {second:.6f}",
    )


# --- [cgtg] -----------------------------------------------------------------------

STG6G_COEFFS = [
    -0.31442480597241274,
    -0.30369575353387201,
    -0.16806968430232927,
    -0.098115812152857612,
    -0.060246640234342785,
    -0.037263541968504843,
]
STG6G_EXPS = [
    0.22085085450735284,
    1.0040191632019282,
    3.6212173098378728,
    12.162483236221904,
    45.855332448029337,
    254.23460688554644,
]


def claim_cgtg():
    p, q, z = sp.symbols("p q z", positive=True)
    pa, qb = sp.symbols("P Q", real=True)
    x1, x2 = sp.symbols("x1 x2", real=True)
    expr = sp.exp(-p * (x1 - pa) ** 2 - q * (x2 - qb) ** 2 - z * (x1 - x2) ** 2)
    inner = sp.integrate(expr, (x1, -sp.oo, sp.oo))
    full = sp.simplify(sp.integrate(sp.simplify(inner), (x2, -sp.oo, sp.oo)))
    delta = p * q + GAUSS_DELTA_ZETA * (p + q) * z
    lam = p * q * z / delta
    closed = sp.pi / sp.sqrt(delta) * sp.exp(-lam * (pa - qb) ** 2)
    # sympy does not simplify the ratio to 1 symbolically; compare at exact rational points
    ok = True
    for vals in (
        (1.3, 0.7, 0.4, 0.3, -0.5),
        (0.2, 2.5, 3.0, -1.0, 0.8),
        (4.0, 0.9, 0.05, 0.0, 1.7),
    ):
        sub = dict(zip((p, q, z, pa, qb), vals))
        want, got = complex(sp.N(full.subs(sub))), complex(sp.N(closed.subs(sub)))
        ok = ok and abs(want - got) < 1e-10 * abs(want)

    # weights: F = sum d_i exp(-a_i r^2): F^2 -> d_i d_j exp(-(a_i+a_j) r^2),
    # |grad F|^2 -> 4 a_i a_j d_i d_j r^2 exp(-(a_i+a_j) r^2)
    r = sp.symbols("r", positive=True)
    d1, d2, a1, a2 = sp.symbols("d1 d2 a1 a2", positive=True)
    fg = d1 * sp.exp(-a1 * r**2) + d2 * sp.exp(-a2 * r**2)
    grad2 = sp.diff(fg, r) ** 2
    terms = sum(
        4 * da * db * aa * ab * r**2 * sp.exp(-(aa + ab) * r**2)
        for da, aa in ((d1, a1), (d2, a2))
        for db, ab in ((d1, a1), (d2, a2))
    )
    ok = ok and sp.simplify(grad2 - terms) == 0

    # the fit moments against the Slater F = exp(-r)
    cf = np.array(STG6G_COEFFS)
    af = np.array(STG6G_EXPS)
    s = af[:, None] + af[None, :]
    m_v = np.sum(-cf / (2.0 * af))  # int r F dr, exact 1
    m_x = np.sum(np.outer(cf, cf) * np.sqrt(np.pi) / 4.0 * s**-1.5) / 0.25 - 1.0
    m_t = (
        np.sum(
            np.outer(cf, cf)
            * 4.0
            * np.outer(af, af)
            * 3.0
            * np.sqrt(np.pi)
            / 8.0
            * s**-2.5
        )
        / 0.25
        - 1.0
    )
    ok = ok and abs((m_v - 1.0) + 0.109) < 2e-3 and abs(m_x + 0.044) < 2e-3
    ok = ok and abs(m_t - 0.029) < 2e-3
    check(
        "cgtg",
        bool(ok),
        f"Gaussian kernel closed form, |grad F|^2 weights; fit moments "
        f"{100 * (m_v - 1):.1f}%, {100 * m_x:.1f}%, {100 * m_t:+.1f}%",
    )


# --- [b-identity] -----------------------------------------------------------------


def claim_b_identity():
    # Operator level, with matrices on a finite pair space standing for the one-electron
    # operators: f = t + u - K with [u, F] = 0 and F t F = 1/2 {t, F^2} + tau (the
    # [commutator] check), F (u - K) F = 1/2 {u, F^2} - F K F + ... Verify the
    # bookkeeping: <F f F> = 1/2<{f,F^2}> + tau + (1/2<{K,F^2}> - <F K F>) where
    # <{f,F^2}>/2 reduces to (e_m+e_n+e_i+e_j)/2 <F^2> for eigenfunctions of f.
    rng = np.random.default_rng(5)
    n = 6
    Fm = rng.normal(size=(n, n))
    Fm = (
        Fm + Fm.T
    )  # F as a symmetric matrix (stands for exp(-g r12) in the model space)
    f1 = rng.normal(size=(n, n))
    f1 = f1 + f1.T
    kmat = rng.normal(size=(n, n))
    kmat = kmat + kmat.T
    # model "t" and "local u" chosen so that [u, F] = 0: take u diagonal in F's eigenbasis
    _, vec = np.linalg.eigh(Fm)
    u_loc = vec @ np.diag(rng.normal(size=n)) @ vec.T
    t_op = f1 - u_loc + kmat
    tau = rng.normal(size=(n, n))
    tau = tau + tau.T
    # model commutator identity: F t F = 1/2 {t, F^2} + tau  defines tau here
    tau = Fm @ t_op @ Fm - 0.5 * (t_op @ Fm @ Fm + Fm @ Fm @ t_op)
    lhs = Fm @ f1 @ Fm
    rhs = (
        0.5 * (f1 @ Fm @ Fm + Fm @ Fm @ f1)
        + B_TAU_COEFF * tau
        + 0.5 * (kmat @ Fm @ Fm + Fm @ Fm @ kmat)
        - Fm @ kmat @ Fm
    )
    # f1 = t + u_loc - K: F f F = F t F + F u F - F K F; F u F = 1/2 {u,F^2} since [u,F]=0
    ok = np.allclose(lhs, rhs)
    check("b-identity", bool(ok), "F f F = 1/2 {f,F^2} + (F')^2 + 1/2 {K,F^2} - F K F")


def claim_singles():
    rng = np.random.default_rng(21)
    nv = 6
    fvv = rng.normal(size=(nv, nv))
    fvv = fvv + fvv.T + 8.0 * np.eye(nv)
    fv = rng.normal(size=nv)
    e = -1.0
    t = -np.linalg.solve(fvv - e * np.eye(nv), fv)
    e_code = SINGLES_FACTOR * fv @ t

    # one electron in orbital i with energy e, coupling f to the virtual space: the
    # lowest eigenvalue of [[e, lam f^T], [lam f, F_vv]] shifts by -lam^2 f^T (F-e)^-1 f
    def shift(lam):
        m = np.block([[np.array([[e]]), lam * fv[None, :]], [lam * fv[:, None], fvv]])
        return np.linalg.eigvalsh(m)[0] - e

    lam = 1e-3
    second = shift(lam) / lam**2
    one_electron = fv @ t
    ok = (
        abs(second - one_electron) < 1e-4 * abs(one_electron)
        and abs(e_code - 2 * one_electron) < 1e-12
    )
    check(
        "singles",
        bool(ok),
        f"2nd-order shift {second:.6f} vs f.t {one_electron:.6f}; E_code {e_code:.6f}",
    )


def claim_df_robust():
    rng = np.random.default_rng(8)
    n, naux = 12, 5
    basis = rng.normal(size=(n, naux))  # fitting functions in a model function space
    metric = np.eye(n) + 0.1 * np.ones((n, n))  # Coulomb-like SPD metric
    o_mat = rng.normal(size=(n, n))
    o_mat = o_mat + o_mat.T  # another operator
    rho1, rho2 = rng.normal(size=n), rng.normal(size=n)
    v = basis.T @ metric @ basis  # (A|B)
    d = lambda rho: np.linalg.solve(v, basis.T @ metric @ rho)  # Coulomb-metric fit
    w = basis.T @ o_mat @ basis
    e_ = lambda rho: basis.T @ o_mat @ rho  # (A|O|rho)
    d1, d2 = d(rho1), d(rho2)
    robust = d1 @ e_(rho2) + e_(rho1) @ d2 - ROBUST_LAST * d1 @ w @ d2
    exact = rho1 @ o_mat @ rho2
    r1, r2 = rho1 - basis @ d1, rho2 - basis @ d2
    plain = d1 @ e_(rho2)
    ok = abs((exact - robust) - r1 @ o_mat @ r2) < 1e-10 * max(1.0, abs(exact))

    # the fit residual is metric-orthogonal to the fitting space, so scaling the residuals
    # by 0.1 scales the robust error by 0.01 and the plain error by 0.1
    def err(scale):
        a, b = basis @ d1 + scale * r1, basis @ d2 + scale * r2
        ex = a @ o_mat @ b
        da, db = d(a), d(b)
        rb = da @ e_(b) + e_(a) @ db - ROBUST_LAST * da @ w @ db
        return abs(ex - rb), abs(ex - da @ e_(b))

    r_big, p_big = err(1.0)
    r_small, p_small = err(0.1)
    ok = ok and r_small < 0.02 * r_big and p_small > 0.05 * p_big
    check(
        "df-robust",
        bool(ok),
        f"robust error {r_big:.2e} -> {r_small:.2e}, plain {p_big:.2e} -> {p_small:.2e}",
    )
    _ = plain


def main():
    claim_kernels()
    claim_cusp()
    claim_commutator()
    claim_spin()
    claim_q_projector()
    claim_3c_vs_dense()
    claim_gamma_limit()
    claim_coupling2()
    claim_cgtg()
    claim_b_identity()
    claim_singles()
    claim_df_robust()
    if failures:
        print("FAILED:", ", ".join(failures))
        sys.exit(1)
    print("all MP2-F12 identities hold")


if __name__ == "__main__":
    main()
