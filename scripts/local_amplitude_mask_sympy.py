#!/usr/bin/env python3
"""Sympy/numpy checks of the amplitude mask in local LinLCCD and local dRPA.

Theory: `book/src/16-coupled-cluster/07-local-cc.md#local-cc-mask-error` and
`book/src/18-rpa/06-local-drpa.md#local-drpa-error-identity`.
Code: crates/ferric-cc/src/linlccd_amplitude.rs (linlccd_masked_solve),
crates/ferric-mp2/src/ragged.rs (matvec_indexed_from, apply_pattern),
crates/ferric-mp2/src/ladders.rs (apply_ladders_into) and
crates/ferric-mp2/src/drpa_amplitude.rs (riccati_masked_solve). Every check
prints "FAIL [<name>]" when it fails, and the script exits nonzero if any did.

Notation (atomic units). P the mask, Q = 1 - P. LinLCCD: b = (ia|jb),
A T = F(T) + sum_kl (ik|jl) T_kalb + sum_cd (ac|bd) T_icjd, S the exchange swap
T_iajb -> T_ibja, G = 2 - S, E = <b, G T>. dRPA: K = 2 (ia|jb), D the matrix of
f_ab d_ij - f_ij d_ab, R(T) = K + D T + T D + K T + T K + T K T, E = 1/2 <K, T>.

LinLCCD (numpy on random symmetric integrals, non-diagonal Fock blocks)
  1  operator-structure: A is symmetric, commutes with S, and the ladders
     (ik|jl), (ac|bd) of a positive multiplicative interaction are positive
     semidefinite, so A is positive definite when the gap is.
  2  mask-error-identity: E(P) - E(0) = <r, G A^-1 r>, r = Q (b + A T_P), for the
     masked solve P A P T_P = -P b on a swap-closed pattern; both sides are >= 0.
  3  mask-error-bounds: the error is at most <Q T0, G A Q T0> and at most
     3 |r|^2/lambda_min(A).
  4  mask-open-pattern: on a pattern that is not swap-closed the identity fails
     (the control for the code's swap-closed test).
  5  hylleraas-symbolic (sympy): the identity for a 2 + 1 partition, G = 1.
dRPA
  6  riccati-expansion (sympy): with noncommuting symbols, R(T + d) = R(T) +
     L d + d L^T + d K d, L = D + K + T K, for symmetric T, K, D.
  7  riccati-error-identity (numpy): E(P) - E(0) = <X, Q R(T_P)> + <X, d K d>
     with L^T X + X L = K/2 and d = T0 - T_P; the second term is >= 0.
  8  riccati-error-order (numpy): scaling the dropped couplings by s scales
     the error by s^2 when the ring terms do not refill them.
  9  riccati-equal-gaps (sympy): with equal gaps Delta the error through third
     order in K is sum_dropped (K - 2 K K/Delta)(K - (K k + k K)/Delta)/(2 Delta),
     k = P K. Its two factors differ, so their product can be negative.
 10  riccati-sign (numpy): a positive definite 3 x 3 model where the masked
     energy lies BELOW the full one, so the sign is not a theorem.

Mutations (each turns the named check red):
  - the metric G left out of <r, G A^-1 r>        [mask-error-identity]
  - the pp ladder with the opposite sign          [operator-structure]
  - the Riccati term T K T dropped from R         [riccati-error-identity]
  - the ring term K T counted twice               [riccati-expansion]

Run: python3 scripts/local_amplitude_mask_sympy.py  (needs sympy, numpy, scipy)
"""

import sys

import numpy as np
import sympy as sp
from scipy.linalg import eigvals, solve_continuous_lyapunov

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


# ---- LinLCCD ---------------------------------------------------------------

NO, NV = 3, 4


def linlccd_model(rng, ladders=("hh", "pp")):
    """b, A and the swap S as matrices over (i, a, j, b).

    The interaction is sum_g,h w(g, h) phi_p(g) phi_q(g) phi_r(h) phi_s(h) with
    every w > 0, the discrete form of 1/r12.
    """
    n, ng = NO + NV, 9
    phi = rng.standard_normal((n, ng)) * 0.45
    x = rng.standard_normal((ng, 3))
    w = 1.0 / np.sqrt(0.3 + np.sum((x[:, None] - x[None]) ** 2, -1))
    eri = np.einsum("pg,qg,gh,rh,sh->pqrs", phi, phi, w, phi, phi, optimize=True)
    u = np.linalg.qr(rng.standard_normal((NO, NO)))[0]
    v = np.linalg.qr(rng.standard_normal((NV, NV)))[0]
    f_oo = u @ np.diag(rng.uniform(-1.5, -0.5, NO)) @ u.T  # localized: not diagonal
    f_vv = v @ np.diag(rng.uniform(0.2, 1.5, NV)) @ v.T
    o, vir = slice(0, NO), slice(NO, None)
    b = eri[o, vir, o, vir].ravel()
    dim = b.size
    a_mat = np.empty((dim, dim))
    for m in range(dim):
        t = np.zeros(dim)
        t[m] = 1.0
        t = t.reshape(NO, NV, NO, NV)
        out = np.einsum("ac,icjb->iajb", f_vv, t) + np.einsum("bc,iajc->iajb", f_vv, t)
        out -= np.einsum("ik,kajb->iajb", f_oo, t) + np.einsum("jk,iakb->iajb", f_oo, t)
        if "hh" in ladders:
            out += np.einsum("ikjl,kalb->iajb", eri[o, o, o, o], t)
        if "pp" in ladders:
            out += np.einsum("acbd,icjd->iajb", eri[vir, vir, vir, vir], t)
        a_mat[:, m] = out.ravel()
    idx = np.arange(dim).reshape(NO, NV, NO, NV).transpose(0, 3, 2, 1).ravel()
    return b, a_mat, np.eye(dim)[idx]


def masked_linlccd(b, a_mat, keep):
    t = np.zeros_like(b)
    t[keep] = np.linalg.solve(a_mat[np.ix_(keep, keep)], -b[keep])
    return t


def linlccd_checks():
    rng = np.random.default_rng(11)
    sym = ident = bounds = 0.0
    low, least, open_gap = 1.0, 1.0, 0.0
    for _ in range(12):
        b, a_mat, swap = linlccd_model(rng)
        g = 2.0 * np.eye(len(b)) - swap
        sym = max(sym, np.max(np.abs(a_mat - a_mat.T)))
        sym = max(sym, np.max(np.abs(a_mat @ swap - swap @ a_mat)))
        bare = linlccd_model_bare(a_mat, rng)
        low = min(low, bare)
        t0 = np.linalg.solve(a_mat, -b)
        e0 = b @ g @ t0
        eps = np.quantile(np.abs(b), rng.uniform(0.2, 0.8))
        keep = (np.abs(b) > eps) | (np.abs(swap @ b) > eps)
        t = masked_linlccd(b, a_mat, keep)
        err = b @ g @ t - e0
        r = np.where(keep, 0.0, b + a_mat @ t)
        ident = max(ident, abs(err - r @ g @ np.linalg.solve(a_mat, r)) / abs(e0))
        least = min(least, err)
        lost = np.where(keep, 0.0, t0)
        cap = min(lost @ g @ a_mat @ lost, 3.0 * r @ r / np.linalg.eigvalsh(a_mat)[0])
        bounds = max(bounds, err / cap)
        half = np.abs(b) > eps  # not swap-closed
        t = masked_linlccd(b, a_mat, half)
        r = np.where(half, 0.0, b + a_mat @ t)
        miss = b @ g @ t - e0 - r @ g @ np.linalg.solve(a_mat, r)
        open_gap = max(open_gap, abs(miss / e0))
    check(
        "operator-structure",
        sym < 1e-12 and low > -1e-10,
        f"asymmetry {sym:.0e}, lowest ladder eigenvalue {low:.1e}",
    )
    check(
        "mask-error-identity",
        ident < 1e-12 and least > 0.0,
        f"rel {ident:.1e}, smallest error {least:.1e}",
    )
    check("mask-error-bounds", bounds <= 1.0 + 1e-10, f"error/bound {bounds:.3f}")
    check("mask-open-pattern", open_gap > 1e-6, f"identity off by {open_gap:.1e}")


def linlccd_model_bare(a_mat, rng):
    """Lowest eigenvalue of the ladder part of a fresh model (no Fock part)."""
    state = rng.bit_generator.state
    _, full, _ = linlccd_model(rng)
    rng.bit_generator.state = state
    _, fock, _ = linlccd_model(rng, ladders=())
    return np.linalg.eigvalsh(full - fock)[0]


def hylleraas_symbolic():
    a = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"a{min(i, j)}{max(i, j)}"))
    b = sp.Matrix(sp.symbols("b0:3"))
    kept = a[:2, :2].LUsolve(-b[:2, :])
    t = sp.Matrix([kept[0], kept[1], 0])
    r = sp.Matrix([0, 0, (b + a * t)[2]])
    inv = a.adjugate() / a.det()
    diff = (b.T * t)[0] + (b.T * inv * b)[0] - (r.T * inv * r)[0]
    check("hylleraas-symbolic", sp.cancel(sp.together(diff)) == 0)


# ---- dRPA ------------------------------------------------------------------


def residual(t, k, d):
    """riccati_masked_solve: B + F(T) + B T + T B + T B T."""
    return k + d @ t + t @ d + k @ t + t @ k + t @ k @ t


def newton(k, d, keep):
    """The root of the masked equation P R(T) = 0, T = P T, from T = 0."""
    n = len(k)
    t = np.zeros((n, n))
    where = np.flatnonzero(keep.ravel())
    for _ in range(60):
        r = residual(t, k, d).ravel()[where]
        if np.max(np.abs(r)) < 1e-14:
            return t
        ell = d + k + t @ k
        jac = np.kron(ell, np.eye(n)) + np.kron(np.eye(n), ell)
        step = np.linalg.solve(jac[np.ix_(where, where)], -r)
        t.ravel()[where] += step
    return t


def energy(k, t):
    return 0.5 * np.sum(k * t)


def riccati_checks():
    t, dt, k, d = sp.symbols("T delta K D", commutative=False)

    def res(x):
        return k + d * x + x * d + k * x + x * k + x * k * x

    ell, ell_t = d + k + t * k, d + k + k * t
    diff = res(t + dt) - res(t) - (ell * dt + dt * ell_t + dt * k * dt)
    check("riccati-expansion", sp.expand(diff) == 0)

    rng = np.random.default_rng(5)
    ident, least = 0.0, 1.0
    for _ in range(20):
        n = 8
        f = rng.standard_normal((n, 12)) * rng.uniform(0.1, 0.35)
        k = f @ f.T
        u = np.linalg.qr(rng.standard_normal((n, n)))[0]
        d = u @ np.diag(rng.uniform(0.5, 1.6, n)) @ u.T
        full = newton(k, d, np.ones((n, n), bool))
        keep = np.abs(k) > np.quantile(np.abs(k), rng.uniform(0.2, 0.7))
        tm = newton(k, d, keep)
        ell = d + k + tm @ k
        x = solve_continuous_lyapunov(ell.T, 0.5 * k)
        assert np.min(eigvals(ell).real) > 0
        delta = full - tm
        second = np.sum(x * (delta @ k @ delta))
        first = np.sum(x * np.where(keep, 0.0, residual(tm, k, d)))
        err = energy(k, tm) - energy(k, full)
        ident = max(ident, abs(err - first - second) / abs(energy(k, full)))
        least = min(least, second)
    check(
        "riccati-error-identity",
        ident < 1e-12 and least >= 0.0,
        f"rel {ident:.1e}, smallest quadratic term {least:.1e}",
    )

    # Two blocks coupled only through the dropped elements.
    f = rng.standard_normal((6, 9)) * 0.3
    k0 = f @ f.T
    block = np.zeros((6, 6), bool)
    block[:3, :3] = block[3:, 3:] = True
    d = np.diag(rng.uniform(0.6, 1.4, 6))

    def error(s):
        k = np.where(block, k0, s * k0)
        return energy(k, newton(k, d, block)) - energy(k, newton(k, d, block | True))

    ratio = error(0.02) / error(0.01)
    check("riccati-error-order", abs(ratio - 4.0) < 0.01, f"ratio {ratio:.4f}")


def riccati_leading():
    gap, lam = sp.symbols("Delta lambda", positive=True)
    n = 3
    k = lam * sp.Matrix(n, n, lambda i, j: sp.Symbol(f"k{min(i, j)}{max(i, j)}"))

    def low(m, order):  # drop lambda^(order+1) and higher
        return m.applyfunc(
            lambda e: sum(sp.expand(e).coeff(lam, p) * lam**p for p in range(order + 1))
        )

    keep = sp.Matrix(n, n, lambda i, j: 0 if {i, j} == {0, 2} else 1)
    full_t, masked = sp.zeros(n, n), sp.zeros(n, n)
    for _ in range(4):
        full_t = low(-(k + k * full_t + full_t * k + full_t * k * full_t) / gap, 3)
        masked = low(-(k + k * masked + masked * k + masked * k * masked) / gap, 3)
        masked = masked.multiply_elementwise(keep)
    err = sum((k.multiply_elementwise(masked - full_t)) / 2)
    kept = k.multiply_elementwise(keep)
    dual = (k - 2 * k * k / gap)[0, 2]
    r = (k - (k * kept + kept * k) / gap)[0, 2]
    guess = 2 * dual * r / (2 * gap)  # the elements (0, 2) and (2, 0)
    diff = sp.expand(err - guess)
    check(
        "riccati-equal-gaps",
        all(sp.simplify(diff.coeff(lam, p)) == 0 for p in range(4)),
        "through third order in K",
    )


def riccati_sign():
    k = np.array([[0.3, 0.2, 0.045], [0.2, 0.3, 0.2], [0.045, 0.2, 0.3]])
    d = 0.3 * np.eye(3)
    keep = np.ones((3, 3), bool)
    keep[0, 2] = keep[2, 0] = False
    full = energy(k, newton(k, d, keep | True))
    err = energy(k, newton(k, d, keep)) - full
    check(
        "riccati-sign",
        np.linalg.eigvalsh(k)[0] > 0 and -2.0e-4 < err / abs(full) < -1.7e-4,
        f"E(P) - E(0) = {err:.3e}, {err / abs(full):.2e} of |E(0)|",
    )


if __name__ == "__main__":
    linlccd_checks()
    hylleraas_symbolic()
    riccati_checks()
    riccati_leading()
    riccati_sign()
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("\nthe mask error identities hold")
