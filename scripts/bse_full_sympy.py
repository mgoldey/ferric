#!/usr/bin/env python3
"""Proofs: ferric-gw's full (non-Tamm-Dancoff) BSE, `run_bse_full`.

Derivation: `book/src/20-gw-bse/08-bse-tda.md#bse-full`. The code transcribed here (index
ia = i * nvir + a, chemist integrals, real orbitals, `bare(p,q,r,s) = (pq|rs)`,
`screened(p,q,r,s) = (pq|W|rs)` with the static W):

  * bse.rs run_bse (full branch), per pair (ia, jb):
        A[ia,jb] = (e_a - e_i)^QP delta + 2 bare(i,a,j,b) - screened(a,b,i,j)
        B[ia,jb] =                        2 bare(i,a,b,j) - screened(i,b,a,j)
  * bse.rs solve_bse_casida: (A-B)^(1/2) (A+B) (A-B)^(1/2) Z = Omega^2 Z,
        (X+Y) = (A-B)^(1/2) Z / sqrt(Omega)
  * the oscillator strength of a singlet root, f_n = (2/3) Omega_n |sqrt2 r . (X+Y)_n|^2

Checked:
  S1  (symbolic) the spin-orbital blocks, with a Hartree term h between every spin pair
      and the screened exchanges wx = W(ab|ij), wy = W(ib|aj) between equal spins only,
      rotated by U = [[1,1],[1,-1]]/sqrt2, give the singlet B = 2h - wy (and the
      triplet B = -wy), the form the code fills.
  S2  (symbolic) the scalar Casida identity: Omega^2 = (A-B)(A+B); with
      X+Y = sqrt(A-B) / sqrt(Omega) and X-Y = (A+B)(X+Y)/Omega the normalization
      (X+Y)(X-Y) = X^2 - Y^2 = 1 holds.
  N   Numerical, a random closed-shell model (2 occ, 3 vir, 7 aux functions), W from the
      matrix inverse W = B^T eps^-1 B (no eigendecomposition):
      N1  the singlet Casida roots of the code's A and B are roots of the full
          non-symmetric spin-orbital problem [[A, B], [-B, -A]], and the triplet roots
          (A = d - wx, B = -wy) are the rest of its positive spectrum.
      N2  B = 0 gives the TDA roots (the solver reduces to eigh(A)); the full singlet
          roots differ from the TDA ones (negative control: B matters).
      N3  the oscillator strengths: for each singlet root the spin-orbital transition
          moment <0|r|n> = sum (X+Y)_so . r, with X.X - Y.Y = 1 over the spin orbitals,
          equals sqrt2 r . (X+Y)_code, so f_n agrees; normalization of the code's
          (X+Y) is checked against X.X - Y.Y = 1 explicitly.
      N4  the f-sum rule, sum_n f_n = (4/3) r^T (A-B) r over all singlet roots (the
          full-RPA form; the TDA one has A in place of A-B), an independent check of the
          Omega factor and the X+Y normalization.

Mutations (the runner substitutes the code line once; each exits 1):
  B's Hartree prefactor 2 -> 1 (`2.0 * coul_x` -> `1.0 * coul_x`)            -> N1 fails
  B's screened term sign flipped (`- screened(i, b_loc, a_loc, j)` -> `+`)    -> N1 fails
  the Casida matrix built with (A-B) in place of (A+B)                        -> N1 fails
  (X+Y) normalized by 1/Omega in place of 1/sqrt(Omega)                       -> N3 fails

Run: python3 scripts/bse_full_sympy.py   (needs numpy, sympy)
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILS = []
SQRT2 = np.sqrt(2.0)


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILS.append(name)


def maxabs(x):
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


# ============================================================ symbolic
def symbolic():
    d, h, wx, wy = sp.symbols("d h wx wy", real=True)
    a_so = sp.Matrix([[d + h - wx, h], [h, d + h - wx]])
    b_so = sp.Matrix([[h - wy, h], [h, h - wy]])
    rot = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    ar = (rot.T * a_so * rot).applyfunc(sp.simplify)
    br = (rot.T * b_so * rot).applyfunc(sp.simplify)
    ok = (
        sp.simplify(ar[0, 0] - (d + 2 * h - wx)) == 0
        and sp.simplify(ar[1, 1] - (d - wx)) == 0
        and sp.simplify(br[0, 0] - (2 * h - wy)) == 0
        and sp.simplify(br[1, 1] + wy) == 0
        and sp.simplify(br[0, 1]) == 0
        and sp.simplify(ar[0, 1]) == 0
    )
    check("S1", ok, "singlet B = 2h-wy, triplet B = -wy; A as in the TDA")

    p, q = sp.symbols(
        "p q", positive=True
    )  # p = A-B, q = A+B (positive: stable kernel)
    omega = sp.sqrt(p * q)
    xpy = sp.sqrt(p) / sp.sqrt(omega)
    xmy = q * xpy / omega
    ok = (
        sp.simplify(xpy * xmy - 1) == 0
        and sp.simplify((sp.sqrt(p) * q * sp.sqrt(p)) - omega**2) == 0
    )
    check("S2", ok, "Omega^2 = (A-B)(A+B); (X+Y)(X-Y) = X^2 - Y^2 = 1")


# ============================================================ numerical model
def make_model(rng):
    nocc, nvir, naux = 2, 3, 7
    nmo = nocc + nvir
    eps = np.concatenate(
        [np.sort(rng.uniform(-1.2, -0.6, nocc)), np.sort(rng.uniform(0.4, 1.0, nvir))]
    )
    eps_qp = eps + rng.uniform(-0.15, 0.15, nmo)
    b = rng.standard_normal((naux, nmo, nmo)) * 0.15
    b = 0.5 * (b + b.transpose(0, 2, 1))
    m = rng.standard_normal((nmo, nmo))
    r = 0.5 * (m + m.T)
    return nocc, nvir, nmo, eps, eps_qp, b, r


def integrals(b, eps, nocc, nvir):
    """bare (pq|rs) and screened (pq|W|rs) with W = B^T eps~^-1 B from a matrix inverse."""
    naux = b.shape[0]
    bov = b[:, :nocc, nocc:].reshape(naux, -1)
    gaps = (eps[None, nocc:] - eps[:nocc, None]).ravel()
    eps_mat = np.eye(naux) + 4.0 * (bov / gaps) @ bov.T
    winv = np.linalg.inv(eps_mat)

    def bare(p, q, r, s):
        return float(np.dot(b[:, p, q], b[:, r, s]))

    def screened(p, q, r, s):
        return float(b[:, p, q] @ winv @ b[:, r, s])

    return bare, screened


def code_ab(nocc, nvir, eps_qp, bare, screened):
    """bse.rs run_bse: the singlet A and B."""
    n = nocc * nvir
    a_mat, b_mat = np.zeros((n, n)), np.zeros((n, n))
    for i, a, j, bb in itertools.product(
        range(nocc), range(nvir), range(nocc), range(nvir)
    ):
        ia, jb = i * nvir + a, j * nvir + bb
        a_loc, b_loc = nocc + a, nocc + bb
        coul = bare(i, a_loc, j, b_loc)
        coul_x = bare(i, a_loc, b_loc, j)
        a_mat[ia, jb] = 2.0 * coul - screened(a_loc, b_loc, i, j)
        b_mat[ia, jb] = 2.0 * coul_x - screened(i, b_loc, a_loc, j)
        if ia == jb:
            a_mat[ia, jb] += eps_qp[a_loc] - eps_qp[i]
    return a_mat, b_mat


def casida(a_mat, b_mat):
    """bse.rs solve_bse_casida."""
    w, u = np.linalg.eigh(a_mat - b_mat)
    assert w.min() > 0.0, "A-B not positive definite"
    amb_sqrt = (u * np.sqrt(w)) @ u.T
    m = amb_sqrt @ (a_mat + b_mat) @ amb_sqrt
    omega_sq, z = np.linalg.eigh(m)
    omega = np.sqrt(omega_sq)
    xpy = (amb_sqrt @ z) / np.sqrt(omega)
    return omega, xpy


def spin_orbital_ab(nocc, nvir, eps_qp, bare, screened):
    """Spin-orbital A and B over pairs ordered (alpha ia..., beta ia...): Hartree between all
    spin pairs, the screened exchanges between equal spins only."""
    n = nocc * nvir
    a_so, b_so = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, 2 * n))
    for s, t in itertools.product((0, 1), repeat=2):
        for i, a, j, bb in itertools.product(
            range(nocc), range(nvir), range(nocc), range(nvir)
        ):
            x, y = s * n + i * nvir + a, t * n + j * nvir + bb
            a_loc, b_loc = nocc + a, nocc + bb
            h = bare(i, a_loc, j, b_loc)
            a_so[x, y] = h - (screened(a_loc, b_loc, i, j) if s == t else 0.0)
            b_so[x, y] = h - (screened(i, b_loc, a_loc, j) if s == t else 0.0)
            if x == y:
                a_so[x, y] += eps_qp[a_loc] - eps_qp[i]
    return a_so, b_so


def full_rpa(a_so, b_so):
    """Eigen-decomposition of [[A, B], [-B, -A]]: positive roots, with (X, Y) normalized to
    X.X - Y.Y = 1."""
    n = a_so.shape[0]
    big = np.block([[a_so, b_so], [-b_so, -a_so]])
    vals, vecs = np.linalg.eig(big)
    keep = np.where((vals.real > 1e-9) & (np.abs(vals.imag) < 1e-9))[0]
    keep = keep[np.argsort(vals.real[keep])]
    omegas, xs, ys = [], [], []
    for k in keep:
        x, y = vecs[:n, k].real, vecs[n:, k].real
        nrm = x @ x - y @ y
        assert nrm > 0.0, "a positive root must have positive X.X - Y.Y"
        s = 1.0 / np.sqrt(nrm)
        omegas.append(vals[k].real)
        xs.append(x * s)
        ys.append(y * s)
    return np.array(omegas), np.array(xs), np.array(ys)


def numerical(rng):
    nocc, nvir, _nmo, eps, eps_qp, b, r = make_model(rng)
    n = nocc * nvir
    bare, screened = integrals(b, eps, nocc, nvir)
    a_mat, b_mat = code_ab(nocc, nvir, eps_qp, bare, screened)
    omega, xpy = casida(a_mat, b_mat)

    # N1 singlet roots inside the spin-orbital RPA spectrum; triplet roots are the rest
    a_so, b_so = spin_orbital_ab(nocc, nvir, eps_qp, bare, screened)
    om_so, x_so, y_so = full_rpa(a_so, b_so)
    a_t = a_mat - 2.0 * np.array(
        [
            [bare(i, nocc + a, j, nocc + bb) for j in range(nocc) for bb in range(nvir)]
            for i in range(nocc)
            for a in range(nvir)
        ]
    )
    b_t = b_mat - 2.0 * np.array(
        [
            [bare(i, nocc + a, nocc + bb, j) for j in range(nocc) for bb in range(nvir)]
            for i in range(nocc)
            for a in range(nvir)
        ]
    )
    om_t, _ = casida(a_t, b_t)
    expected = np.sort(np.concatenate([omega, om_t]))
    d1 = maxabs(om_so - expected) if om_so.size == expected.size else np.inf
    check(
        "N1",
        d1 < 1e-9,
        f"singlet U triplet Casida roots = spin-orbital RPA roots, max |d| {d1:.1e}",
    )

    # N2 B = 0 is the TDA; the B block moves the roots
    om0, _ = casida(a_mat, np.zeros_like(b_mat))
    tda = np.linalg.eigvalsh(a_mat)
    d2 = maxabs(om0 - tda)
    shift = float(np.min(tda - omega))
    check(
        "N2",
        d2 < 1e-10 and shift > 1e-6,
        f"B=0 reproduces TDA to {d2:.1e}; the lowest full root is {shift:.2e} Ha below TDA",
    )

    # N3 oscillator strengths against the spin-orbital transition moments
    r_ov = r[:nocc, nocc:].reshape(n)
    # (X+Y).(X-Y) = X.X - Y.Y = 1, with X-Y = (A+B)(X+Y)/Omega
    xnorm = maxabs(
        [xpy[:, k] @ (a_mat + b_mat) @ xpy[:, k] / omega[k] - 1.0 for k in range(n)]
    )
    f_code = (2.0 / 3.0) * omega * (SQRT2 * (r_ov @ xpy)) ** 2
    r_so = np.concatenate([r_ov, r_ov])
    worst = 0.0
    matched = 0
    for k in range(n):
        j = int(np.argmin(np.abs(om_so - omega[k])))
        if abs(om_so[j] - omega[k]) > 1e-9:
            continue
        mu = r_so @ (x_so[j] + y_so[j])
        f_so = (2.0 / 3.0) * om_so[j] * mu**2
        worst = max(worst, abs(f_so - f_code[k]))
        matched += 1
    check(
        "N3",
        matched == n and worst < 1e-9 and xnorm < 1e-12,
        f"{matched}/{n} singlet roots matched, max |f_so - f_code| {worst:.1e}",
    )

    # N4 f-sum rule with A-B
    lhs = float(np.sum(f_code))
    rhs = (4.0 / 3.0) * float(r_ov @ (a_mat - b_mat) @ r_ov)
    wrong = (4.0 / 3.0) * float(r_ov @ a_mat @ r_ov)
    check(
        "N4",
        abs(lhs - rhs) < 1e-10 and abs(lhs - wrong) > 1e-6,
        f"sum f = {lhs:.8f} = (4/3) r(A-B)r = {rhs:.8f}; the TDA form (A) gives {wrong:.8f}",
    )


def main():
    symbolic()
    numerical(np.random.default_rng(20261201))
    print(f"{len(FAILS)} failed: {FAILS}" if FAILS else "all identities hold")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
