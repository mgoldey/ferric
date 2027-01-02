#!/usr/bin/env python3
"""Spin-adapted closed-shell CCD in a localized basis, in compound-matrix form.

Theory: `book/src/16-coupled-cluster/13-local-ccd.md#local-ccd-equations`. Every
check asserts; the script exits nonzero on any failure and prints "FAIL [label]".

Notation. A pair index is (ia), and every rank-4 quantity is a matrix over it:
T[ia,jb] = t_ij^ab, T~[ia,jb] = t_ij^ba, V[ia,jb] = (ia|jb), V~[ia,jb] =
(ib|ja), J[ia,jb] = (ij|ab), U = 2T - T~, S(X)[ia,jb] = X[ib,ja] and
P X = X + X^T. The residual is

    R = V + F(T) + HH(T) + PP(T) + P{ F'vv T - T F'oo + W1 U - W2 T - S(W2 T~) }

with M = U V, W1 = V + (M - T V~)/2, W2 = J - (T~ V~)/2,
F'vv[a,c] = -sum_k M[ka,kc], F'oo[k,i] = sum_c M[ic,kc],
F(T) = f_vv t + t f_vv - f_oo t - t f_oo (both pair members),
HH_ij^ab = sum_kl [(ki|lj) + sum_cd (kc|ld) t_ij^cd] t_kl^ab,
PP_ij^ab = sum_cd (ac|bd) t_ij^cd, and E = sum V[ia,jb] U[ia,jb].

Checks (labels in brackets are printed and cited by the book):
  [symbolic-ring]  exact (sympy, symbols for every amplitude and integral on
                   two occupied and two virtual orbitals): the ring part
                   P{W1 U - W2 T - S(W2 T~)} equals the closed-shell ring
                   terms of Hirata et al. (JCP 120, 2581, Eqs. 42-45, the form
                   ccsd_closed_shell.rs evaluates) at t1 = 0, and the two
                   partial traces of M equal F_ac and F_ki (Eqs. 37-38).
  [residual]       against brute force, <Phi_ij^ab| e^{-T2} H e^{T2} |0> in
                   the alpha-beta block, on a reference whose occupied-occupied
                   and virtual-virtual Fock blocks are NOT diagonal (localized
                   orbitals): the compound form above is the CCD residual.
  [energy]         sum V U equals <0|e^{-T}He^{T}|0> - E_ref.
  [mask-symmetry]  with amplitudes restricted to a swap-closed pattern, the
                   residual keeps R[ia,jb] = R[jb,ia], so the projected
                   equations P R(P T) = 0 are closed on the pattern.
  [split]          the ring and quadratic terms split into the linear-ring
                   part (W1 = V, W2 = J) and a part quadratic in T, and
                   dropping both leaves the LinLCCD residual V + F + HH0 + PP.

Mutations (each turns the script red with the marker given):
  - W1's 1/2 set to 1 (marker "FAIL [symbolic-ring]");
  - the sign of the T~ V~ term of W2 flipped (marker "FAIL [symbolic-ring]");
  - the sign of F'vv flipped (marker "FAIL [symbolic-ring]");
  - the virtual labels of the HH dressing's amplitude swapped (marker
    "FAIL [residual]");
  - the 2 of U dropped in the energy (marker "FAIL [energy]").
"""

import itertools
import sys

import numpy as np
import scipy.sparse as sps
import sympy

FAILED = []


def check(ok, label, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} [{label}] {detail}")
    if not ok:
        FAILED.append(label)


# ------------------------------------------------------ the compound equations
def compound(t2):
    """t2[i,j,a,b] -> (T, T~) over the pair index (ia)."""
    no, _, nv, _ = t2.shape
    T = t2.transpose(0, 2, 1, 3).reshape(no * nv, no * nv)
    Tx = t2.transpose(0, 1, 3, 2).transpose(0, 2, 1, 3).reshape(no * nv, no * nv)
    return T, Tx


def swap_virtuals(x, no, nv):
    """S(X)[ia,jb] = X[ib,ja]."""
    return x.reshape(no, nv, no, nv).transpose(0, 3, 2, 1).reshape(no * nv, no * nv)


def ring_terms(T, Tx, V, Vx, J, no, nv, dot, half, w1_half=1, w2_sign=-1, fvv_sign=-1):
    """P{F'vv T - T F'oo + W1 U - W2 T - S(W2 T~)} as a compound matrix."""
    U = 2 * T - Tx
    M = dot(U, V)
    W1 = V + half * w1_half * (M - dot(T, Vx))
    W2 = J + w2_sign * half * dot(Tx, Vx)
    m4 = M.reshape(no, nv, no, nv)
    fvv = fvv_sign * sum(m4[k, :, k, :] for k in range(no))
    foo = sum(m4[:, c, :, c] for c in range(nv)).T  # foo[k,i] = sum_c M[ic,kc]
    T4 = T.reshape(no, nv, no, nv)
    one = np.empty_like(T4)
    for i, a, j, b in itertools.product(range(no), range(nv), range(no), range(nv)):
        one[i, a, j, b] = sum(fvv[a, c] * T4[i, c, j, b] for c in range(nv)) - sum(
            foo[k, i] * T4[k, a, j, b] for k in range(no)
        )
    x = (
        one.reshape(no * nv, no * nv)
        + dot(W1, U)
        - dot(W2, T)
        - swap_virtuals(dot(W2, Tx), no, nv)
    )
    return x + x.T


def residual(t2, ints, fock, ring=True, quadratic_hh=True, hh_wrong=False, **kw):
    """The full compound residual, returned as r[i,j,a,b] (float)."""
    V4, J4, oooo, vvvv = ints["iajb"], ints["ijab"], ints["ijkl"], ints["abcd"]
    foo, fvv = fock
    no, _, nv, _ = t2.shape
    dim = no * nv
    V = V4.reshape(dim, dim)
    Vx = V4.transpose(0, 3, 2, 1).reshape(dim, dim)
    J = J4.transpose(0, 2, 1, 3).reshape(dim, dim)  # (ij|ab) at [ia,jb]
    T, Tx = compound(t2)
    r = V4.transpose(0, 2, 1, 3).copy()
    r += np.einsum("ac,ijcb->ijab", fvv, t2) + np.einsum("bc,ijac->ijab", fvv, t2)
    r -= np.einsum("ik,kjab->ijab", foo, t2) + np.einsum("jk,ikab->ijab", foo, t2)
    # HH_ij^ab = sum_kl [(ki|lj) + G_{kl,ij}] t_kl^ab, G = sum_cd (kc|ld) t_ij^cd
    w = oooo.transpose(0, 2, 1, 3).copy()  # [k,l,i,j] = (ki|lj)
    if quadratic_hh:
        if hh_wrong:
            w += np.einsum("kcld,ijdc->klij", V4, t2)
        else:
            w += np.einsum("kcld,ijcd->klij", V4, t2)
    r += np.einsum("klij,klab->ijab", w, t2)
    r += np.einsum("acbd,ijcd->ijab", vvvv, t2)
    if ring:
        x = ring_terms(T, Tx, V, Vx, J, no, nv, np.dot, 0.5, **kw)
        r += x.reshape(no, nv, no, nv).transpose(0, 2, 1, 3)
    return r


def energy(t2, V4, two=2.0):
    theta = two * t2 - t2.transpose(0, 1, 3, 2)
    return np.einsum("iajb,ijab->", V4, theta)


# ------------------------------------------------------------- [symbolic-ring]
def claim_symbolic_ring(**kw):
    no = nv = 2
    dim = no * nv

    def sym_name(name, *idx):
        return sympy.Symbol(name + "".join(map(str, idx)))

    # t_ij^ab = t_ji^ba
    t2 = np.empty((no, no, nv, nv), dtype=object)
    for i, j, a, b in itertools.product(range(no), range(no), range(nv), range(nv)):
        key = min((i, a, j, b), (j, b, i, a))
        t2[i, j, a, b] = sym_name("t", *key)

    def eri(p, q, r, s):  # (pq|rs), eight-fold symmetric; 0..no occ, then vir
        pq, rs = tuple(sorted((p, q))), tuple(sorted((r, s)))
        a, b = sorted((pq, rs))
        return sym_name("g", *a, *b)

    occ, vir = range(no), range(no, no + nv)
    ov = {}
    for k, c, m, d in itertools.product(occ, range(nv), occ, range(nv)):
        ov[k, c, m, d] = eri(k, no + c, m, no + d)
    V = np.array(
        [
            [eri(i, vir[a], j, vir[b]) for j in occ for b in range(nv)]
            for i in occ
            for a in range(nv)
        ],
        dtype=object,
    )
    Vx = swap_virtuals(V, no, nv)
    J = np.array(
        [
            [eri(i, j, vir[a], vir[b]) for j in occ for b in range(nv)]
            for i in occ
            for a in range(nv)
        ],
        dtype=object,
    )
    T, Tx = compound(t2)
    ours = ring_terms(
        T, Tx, V, Vx, J, no, nv, lambda a, b: a.dot(b), sympy.Rational(1, 2), **kw
    ).reshape(no, nv, no, nv)

    # Hirata Eqs. 37-45 at t1 = 0, written index by index.
    R = range
    half = sympy.Rational(1, 2)

    def t(i, j, a, b):
        return t2[i, j, a, b]

    def g(p, a, q, b):  # (pa|qb) with a, b virtual
        return ov[p, a, q, b]

    Fki = {
        (k, i): sum(
            (2 * g(k, c, m, d) - g(k, d, m, c)) * t(i, m, c, d)
            for m in R(no)
            for c in R(nv)
            for d in R(nv)
        )
        for k in R(no)
        for i in R(no)
    }
    Fac = {
        (a, c): -sum(
            (2 * g(k, c, m, d) - g(k, d, m, c)) * t(k, m, a, d)
            for k in R(no)
            for m in R(no)
            for d in R(nv)
        )
        for a in R(nv)
        for c in R(nv)
    }

    def Wakic(a, k, i, c):
        return (
            eri(k, vir[c], vir[a], i)
            + sum(
                g(m, d, k, c) * (t(i, m, a, d) - half * t(i, m, d, a))
                for m in R(no)
                for d in R(nv)
            )
            - half * sum(g(m, c, k, d) * t(i, m, a, d) for m in R(no) for d in R(nv))
        )

    def Wakci(a, k, c, i):
        return eri(k, i, vir[a], vir[c]) - half * sum(
            g(m, c, k, d) * t(i, m, d, a) for m in R(no) for d in R(nv)
        )

    def x_half(i, j, a, b):
        return (
            sum(Fac[a, c] * t(i, j, c, b) for c in R(nv))
            - sum(Fki[k, i] * t(k, j, a, b) for k in R(no))
            + sum(
                (2 * Wakic(a, k, i, c) - Wakci(a, k, c, i)) * t(k, j, c, b)
                - Wakic(a, k, i, c) * t(k, j, b, c)
                - Wakci(b, k, c, i) * t(k, j, a, c)
                for k in R(no)
                for c in R(nv)
            )
        )

    bad = 0
    for i, a, j, b in itertools.product(R(no), R(nv), R(no), R(nv)):
        ref = x_half(i, j, a, b) + x_half(j, i, b, a)
        if sympy.expand(ours[i, a, j, b] - ref) != 0:
            bad += 1
    check(bad == 0, "symbolic-ring", f"{dim * dim} elements, {bad} differ")


# ------------------------------------------- brute force on a local reference
NO, NV = 2, 3
NSP = NO + NV
NO2, NV2 = 2 * NO, 2 * NV
NSO = 2 * NSP
rng = np.random.default_rng(20261231)
NAUX = 7
B = rng.normal(scale=0.18, size=(NAUX, NSP, NSP))
B = 0.5 * (B + B.transpose(0, 2, 1))
G = np.einsum("Ppq,Prs->pqrs", B, B)


def _sym(n, scale):
    x = rng.normal(scale=scale, size=(n, n))
    return 0.5 * (x + x.T)


FOO = np.diag([-1.1, -0.8]) + _sym(NO, 0.15)
FVV = np.diag([0.35, 0.6, 0.9]) + _sym(NV, 0.15)
F = np.zeros((NSP, NSP))
F[:NO, :NO], F[NO:, NO:] = FOO, FVV
HSP = F - (
    2.0 * np.einsum("pqkk->pq", G[:, :, :NO, :NO])
    - np.einsum("pkkq->pq", G[:, :NO, :NO, :])
)
INTS = {
    "iajb": G[:NO, NO:, :NO, NO:],
    "ijab": G[:NO, :NO, NO:, NO:],
    "ijkl": G[:NO, :NO, :NO, :NO],
    "abcd": G[NO:, NO:, NO:, NO:],
}

spin = np.arange(NSO) % 2
spat = np.arange(NSO) // 2
same = spin[:, None] == spin[None, :]
H1 = HSP[np.ix_(spat, spat)] * same
PH = G[np.ix_(spat, spat, spat, spat)].transpose(0, 2, 1, 3)
PH = PH * same[:, None, :, None] * same[None, :, None, :]
VA = PH - PH.transpose(0, 1, 3, 2)


def annihilator(p):
    rows, cols, vals = [], [], []
    for s in range(1 << NSO):
        if s >> p & 1:
            rows.append(s ^ (1 << p))
            cols.append(s)
            vals.append(-1.0 if bin(s & ((1 << p) - 1)).count("1") % 2 else 1.0)
    return sps.csr_matrix((vals, (rows, cols)), shape=(1 << NSO, 1 << NSO))


class Brute:
    def __init__(self):
        self.A = [annihilator(p) for p in range(NSO)]
        self.C = [a.T.tocsr() for a in self.A]
        self.ref = np.zeros(1 << NSO)
        self.ref[(1 << NO2) - 1] = 1.0
        A, C = self.A, self.C
        h = sps.csr_matrix((1 << NSO, 1 << NSO))
        for p, q in itertools.product(range(NSO), repeat=2):
            if abs(H1[p, q]) > 0:
                h = h + H1[p, q] * (C[p] @ A[q])
        for p, q in itertools.combinations(range(NSO), 2):
            cc = C[p] @ C[q]
            for r, s in itertools.combinations(range(NSO), 2):
                if abs(VA[p, q, r, s]) > 0:
                    h = h + VA[p, q, r, s] * (cc @ A[s] @ A[r])
        self.h = h
        self.e_ref = self.ref @ (h @ self.ref)

    def project(self, t2, t1=None):
        """E and the alpha-beta doubles block of e^{-T} H e^T|0>, T = T2; with
        t1[i,a] also the alpha singles, T = T1 + T2."""
        A, C = self.A, self.C
        t = sps.csr_matrix((1 << NSO, 1 << NSO))
        # spin orbital amplitudes of the spatial t2 (closed shell)
        so = np.zeros((NO2, NO2, NV2, NV2))
        for i, j, a, b in itertools.product(
            range(NO2), range(NO2), range(NV2), range(NV2)
        ):
            v = 0.0
            if i % 2 == a % 2 and j % 2 == b % 2:
                v += t2[i // 2, j // 2, a // 2, b // 2]
            if i % 2 == b % 2 and j % 2 == a % 2:
                v -= t2[i // 2, j // 2, b // 2, a // 2]
            so[i, j, a, b] = v
        for i, j in itertools.combinations(range(NO2), 2):
            for a, b in itertools.combinations(range(NV2), 2):
                if so[i, j, a, b] != 0:
                    t = t + so[i, j, a, b] * (C[NO2 + a] @ C[NO2 + b] @ A[j] @ A[i])
        if t1 is not None:
            for i, a in itertools.product(range(NO2), range(NV2)):
                if i % 2 == a % 2:
                    t = t + t1[i // 2, a // 2] * (C[NO2 + a] @ A[i])

        def exp_apply(v, sign):
            out, term = v.copy(), v.copy()
            for k in range(1, NO2 + 1):
                term = sign * (t @ term) / k
                out = out + term
            return out

        u = exp_apply(self.h @ exp_apply(self.ref, 1.0), -1.0)
        r = np.zeros((NO, NO, NV, NV))
        for i, j, a, b in itertools.product(range(NO), range(NO), range(NV), range(NV)):
            det = C[NO2 + 2 * a] @ (
                C[NO2 + 2 * b + 1] @ (A[2 * j + 1] @ (A[2 * i] @ self.ref))
            )
            r[i, j, a, b] = det @ u
        energy = self.ref @ u - self.e_ref
        if t1 is None:
            return energy, r
        r1 = np.zeros((NO, NV))
        for i, a in itertools.product(range(NO), range(NV)):
            r1[i, a] = (C[NO2 + 2 * a] @ (A[2 * i] @ self.ref)) @ u
        return energy, r1, r


def random_t2(scale=0.15):
    t = rng.normal(scale=scale, size=(NO, NO, NV, NV))
    return 0.5 * (t + t.transpose(1, 0, 3, 2))


def swap_closed_mask():
    """A random pattern closed under (ia)<->(jb) and a<->b."""
    m = rng.random((NO, NO, NV, NV)) < 0.5
    m = m | m.transpose(0, 1, 3, 2)
    return m | m.transpose(1, 0, 3, 2)


if __name__ == "__main__":
    print("[symbolic-ring] exact ring identity")
    claim_symbolic_ring()

    print("[residual] / [energy] brute force, non-diagonal Fock")
    brute = Brute()
    fock = (FOO, FVV)
    for trial in range(2):
        t2 = random_t2()
        e, r_ref = brute.project(t2)
        r = residual(t2, INTS, fock)
        d = np.abs(r - r_ref).max()
        check(
            d < 1e-11,
            "residual",
            f"trial {trial}: max |dR| = {d:.1e}, |R| = {np.abs(r_ref).max():.2f}",
        )
        de = abs(energy(t2, INTS["iajb"]) - e)
        check(de < 1e-12, "energy", f"trial {trial}: |dE| = {de:.1e}")

    print("[mask-symmetry]")
    mask = swap_closed_mask()
    r = residual(random_t2() * mask, INTS, fock) * mask
    d = np.abs(r - r.transpose(1, 0, 3, 2)).max()
    check(
        d < 1e-13, "mask-symmetry", f"max |R - R^T| = {d:.1e}, kept {mask.mean():.2f}"
    )

    print("[split]")
    t2 = random_t2()
    T, Tx = compound(t2)
    dim = NO * NV
    V4 = INTS["iajb"]
    V = V4.reshape(dim, dim)
    Vx = V4.transpose(0, 3, 2, 1).reshape(dim, dim)
    J = INTS["ijab"].transpose(0, 2, 1, 3).reshape(dim, dim)
    U = 2 * T - Tx
    full = ring_terms(T, Tx, V, Vx, J, NO, NV, np.dot, 0.5)
    linear = np.dot(V, U) - np.dot(J, T) - swap_virtuals(np.dot(J, Tx), NO, NV)
    linear = linear + linear.T
    scale = 2.0
    t_s = scale * t2
    Ts, Tsx = compound(t_s)
    quad_full = full - linear
    full_s = ring_terms(Ts, Tsx, V, Vx, J, NO, NV, np.dot, 0.5)
    lin_s = (
        np.dot(V, 2 * Ts - Tsx) - np.dot(J, Ts) - swap_virtuals(np.dot(J, Tsx), NO, NV)
    )
    lin_s = lin_s + lin_s.T
    d = np.abs((full_s - lin_s) - scale**2 * quad_full).max()
    check(d < 1e-11, "split", f"the remainder is quadratic in T: {d:.1e}")
    lin = residual(t2, INTS, fock, ring=False, quadratic_hh=False)
    ref = (
        V4.transpose(0, 2, 1, 3)
        + np.einsum("ac,ijcb->ijab", FVV, t2)
        + np.einsum("bc,ijac->ijab", FVV, t2)
        - np.einsum("ik,kjab->ijab", FOO, t2)
        - np.einsum("jk,ikab->ijab", FOO, t2)
        + np.einsum("ikjl,klab->ijab", INTS["ijkl"], t2)
        + np.einsum("acbd,ijcd->ijab", INTS["abcd"], t2)
    )
    d = np.abs(lin - ref).max()
    check(d < 1e-12, "split", f"without ring and quadratic terms: LinLCCD ({d:.1e})")

    if FAILED:
        print("FAILED:", sorted(set(FAILED)))
        sys.exit(1)
    print("all checks passed")
