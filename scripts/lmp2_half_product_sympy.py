#!/usr/bin/env python3
"""Sympy/numpy checks of the local MP2 operator on one block per pair.

Book: `book/src/13-local-mp2/01-amplitude-lmp2.md#amplitude-lmp2-half-product`.

Conventions. F and f are the virtual and occupied Fock blocks in localized
orbitals, both symmetric. t[i, j] is the virtual matrix of the ordered pair
(i, j), with t[j, i] = s t[i, j]^T, s = 1 or -1. The operator and its half are
    (A t)_ij = F t_ij + t_ij F - sum_k (f_ik t_kj + f_kj t_ik),
    Z_ij     = t_ij F - sum_k t_ik f_kj.

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  1 [half-product]    sympy, 2 occupied, 2 virtuals, generic symmetric Fock
                      blocks, both s: Z_ij + s (Z_ji)^T = (A t)_ij.
  2 [masked]          with a pattern whose mirror is the transposed pattern, the
                      projection of A t is the projection of the sum, and it has
                      the symmetry of t, for both s. Dense A by Kronecker products.
  3 [needs-symmetry]  for t without the symmetry the two products differ, so the
                      code may not store one block of such a vector.
  4 [fock-asymmetry]  F + G/2 and f + g/2 with antisymmetric G, g: the half
                      differs from A t by sum_k g_ik t_kj - G t_ij, and
                      the difference has no overlap with t or its exchange
                      partner, so the energy does not move to first order.
  5 [parts]           any t: the products of its even part (s = 1) and its odd
                      part (s = -1) add up to A t.

Mutations (each turns the named check red):
  - the occupied term of the half has the other sign      [half-product]
  - the mirror is added without its transpose             [masked]
  - the unsymmetric amplitudes are symmetrised            [needs-symmetry]
  - the asymmetry G is taken as symmetric                 [fock-asymmetry]
  - the odd part gets the product of an even one          [parts]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lmp2_half_product_sympy.py
"""

import sys

import numpy as np
import sympy as sp

FAILED = []
HALF_OCC = -1  # sign of the occupied term of the half


def check(name, ok, note=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {note}")
    if not ok:
        FAILED.append(name)


def in_symbols():
    n = 2
    f = sp.Matrix(n, n, lambda i, k: sp.Symbol(f"f{min(i, k)}{max(i, k)}"))
    g = sp.Matrix(n, n, lambda a, c: sp.Symbol(f"g{min(a, c)}{max(a, c)}"))
    zero = sp.zeros(n)

    def z(t, i, j):
        occ = sum((t[i, k] * f[k, j] for k in range(n)), zero)
        return t[i, j] * g + HALF_OCC * occ

    ok = True
    for s in (1, -1):
        t = {}
        for i in range(n):
            for j in range(i, n):
                x = sp.Matrix(n, n, sp.symbols(f"t{i}{j}_:{n * n}"))
                t[i, j] = (x + s * x.T) / 2 if i == j else x
                t[j, i] = s * t[i, j].T
        for i in range(n):
            for j in range(n):
                occ = (f[i, k] * t[k, j] + t[i, k] * f[k, j] for k in range(n))
                full = g * t[i, j] + t[i, j] * g - sum(occ, zero)
                ok &= sp.expand(z(t, i, j) + s * z(t, j, i).T - full) == zero
    check("half-product", ok, "Z_ij + s (Z_ji)^T = (A t)_ij, s = 1 and -1")


def mirror(x):
    """x_ji^T of a tensor [i, j, a, b]."""
    return x.transpose(1, 0, 3, 2)


def numeric():
    rng = np.random.default_rng(20261226)
    no, nv = 3, 4
    f, g = (x + x.T for x in (rng.normal(size=(no, no)), rng.normal(size=(nv, nv))))
    # A on the vector t[i, j, a, b]
    eo, ev = np.eye(no), np.eye(nv)

    def kron(a, b, c, d):
        return np.kron(np.kron(np.kron(a, b), c), d)

    dense = kron(eo, eo, g, ev) + kron(eo, eo, ev, g)
    dense -= kron(f, eo, ev, ev) + kron(eo, f, ev, ev)

    def full(t):
        return (dense @ t.ravel()).reshape(t.shape)

    def halved(t, s=1):
        z = t @ g - np.einsum("ikab,kj->ijab", t, f)
        return z + s * mirror(z)

    x = rng.normal(size=(no, no, nv, nv))
    keep = rng.random(x.shape) < 0.6
    keep = keep & mirror(keep)
    for s in (1, -1):
        t = (x + s * mirror(x)) * keep
        got, want = halved(t, s) * keep, full(t) * keep
        off = np.abs(got - want).max()
        assert np.abs(want).max() > 1, "vacuous"
        same = np.array_equal(got, s * mirror(got))
        check("masked", off < 1e-13 and same, f"s = {s}, deviation {off:.1e}")

    bare = x * keep
    off = np.abs(halved(bare) - full(bare)).max()
    check("needs-symmetry", off > 0.1, f"deviation {off:.1e} without the symmetry")

    any_t = x * keep
    even, odd = (any_t + mirror(any_t)) / 2, (any_t - mirror(any_t)) / 2
    off = np.abs(halved(even) + halved(odd, -1) - full(any_t)).max()
    check("parts", off < 1e-13, f"deviation {off:.1e}")

    big = rng.normal(size=(nv, nv))
    skew = big - big.T
    small = rng.normal(size=(no, no))
    skew_oo = small - small.T
    fv, fo = g + skew / 2, f + skew_oo / 2
    t = x + mirror(x)
    z = t @ fv - np.einsum("ikab,kj->ijab", t, fo)
    general = fv @ t + t @ fv
    general -= np.einsum("ik,kjab->ijab", fo, t) + np.einsum("ikab,kj->ijab", t, fo)
    moved = z + mirror(z) - general
    want = np.einsum("ik,kjab->ijab", skew_oo, t) - skew @ t
    off = np.abs(moved - want).max()
    exchange = t.transpose(0, 1, 3, 2)
    energy = max(abs((moved * t).sum()), abs((moved * exchange).sum()))
    ok = off < 1e-12 and energy < 1e-11 and np.abs(moved).max() > 1
    check("fock-asymmetry", ok, f"deviation {off:.1e}, energy {energy:.1e}")


in_symbols()
numeric()
if FAILED:
    sys.exit(f"failed: {FAILED}")
print("all checks passed")
