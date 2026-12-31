#!/usr/bin/env python3
"""Checks of the hard virtuals of the local methods: the atoms' own complement.

Book: `book/src/13-local-mp2/01-amplitude-lmp2.md#amplitude-lmp2-hard-virtuals`.

Model: three atoms with 4, 3 and 3 basis functions and 2, 1 and 1 minimal ones,
generic one-centre blocks, overlaps between the atoms that vary smoothly with a
coordinate x, and an occupied space of 2 orbitals inside the projected minimal
functions. E is an orthonormal basis of occupied + valence (4 functions).

Checks (each prints "FAIL [<name>]" when it fails; exit status nonzero):
  1  [covariance]  sympy: X = Y (Y^T S Y)^(-1/2) turns into X Q when Y turns
                   into Y Q with Q orthogonal, for a 2x2 Gram matrix.
  2  [span]        the projected complements are as many as the hard virtuals
                   and, with E, span the whole space.
  3  [choice]      another basis of each atom's complement gives the same hard
                   virtuals after the per-atom diagonalization, up to sign.
  4  [no-step]     along x the locality measure of the hard virtuals has no
                   step where the pivoted choice of basis functions changes;
                   that of the pivoted ones has.

Mutations (each turns the named check red):
  - the complement is normalized after the projection       [choice]
  - the complement of one atom misses a function            [span]
  - the complement is replaced by the pivoted choice        [no-step]

Run: OPENBLAS_NUM_THREADS=1 python3 scripts/lmp2_hard_virtuals_sympy.py
"""

import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


# ------------------------------------------------------------------- 1
a, b, c, th = sp.symbols("a b c theta", real=True)
g = sp.Matrix([[a, b], [b, c]])
q = sp.Matrix([[sp.cos(th), -sp.sin(th)], [sp.sin(th), sp.cos(th)]])


def root(m):
    """The square root of a positive 2x2 matrix, in closed form."""
    d = sp.sqrt(m.det())
    return (m + d * sp.eye(2)) / sp.sqrt(m.trace() + 2 * d)


turned = q.T * g * q
at = {a: sp.Rational(7, 5), b: sp.Rational(3, 10), c: sp.Rational(9, 10)}
square = sp.simplify(root(g) * root(g) - g)
gap = sp.simplify((root(turned) - q.T * root(g) * q).subs(at))
check("covariance", square == sp.zeros(2) and gap == sp.zeros(2))

# --------------------------------------------------------------- 2, 3, 4
RNG = np.random.default_rng(5)
AO = np.repeat([0, 1, 2], [4, 3, 3])
MIN = np.repeat([0, 1, 2], [2, 1, 1])
N, NMIN, NOCC = len(AO), len(MIN), 2
NH = N - NMIN
ONE = [
    np.eye(n) + 0.35 * (m + m.T) / 2
    for n, m in ((k, RNG.uniform(-1, 1, (k, k))) for k in (4, 3, 3))
]
LINK = RNG.uniform(-1, 1, (N, N))
OWN = [RNG.uniform(-1, 1, (n, m)) for n, m in ((4, 2), (3, 1), (3, 1))]
FOCK = RNG.uniform(-1, 1, (N, N))
FOCK = FOCK + FOCK.T
SITE = np.array([0.0, 1.0, 2.0])[AO] + 0.1 * np.arange(N)
MIX = np.linalg.qr(RNG.uniform(-1, 1, (NMIN, NMIN)))[0]


def inv_root(m):
    w, v = np.linalg.eigh(m)
    return v / np.sqrt(w) @ v.T


def system(x):
    """Overlap, one-centre minimal functions and E at the coordinate x."""
    s = np.zeros((N, N))
    m = np.zeros((N, NMIN))
    for k in range(3):
        s[np.ix_(AO == k, AO == k)] = ONE[k]
        m[np.ix_(AO == k, MIN == k)] = OWN[k]
    far = AO[:, None] != AO[None, :]
    s[far] = (0.08 * (LINK + LINK.T) * np.cos(x + LINK + LINK.T))[far]
    e = m + 0.1 * np.sin(x) * LINK[:, :NMIN]
    return s, m, e @ inv_root(e.T @ s @ e) @ MIX


def complement(s, m):
    z, atoms = [], []
    for k in range(3):
        block = s[np.ix_(AO == k, AO == k)]
        h = inv_root(block)
        u = np.linalg.svd(h @ block @ m[np.ix_(AO == k, MIN == k)])[0]
        first = (MIN == k).sum()
        kept = h @ u[:, first:]
        own = np.zeros((N, kept.shape[1]))
        own[AO == k] = kept
        z.append(own)
        atoms += [k] * own.shape[1]
    return np.hstack(z), np.array(atoms)


def finish(y, atoms, s, e):
    y = y - e @ (e.T @ s @ y)
    x = y @ inv_root(y.T @ s @ y)
    for k in range(3):
        own = x[:, atoms == k]
        x[:, atoms == k] = own @ np.linalg.eigh(own.T @ FOCK @ own)[1]
    return x


def pivoted(s, e):
    p = np.eye(N) - e @ e.T @ s
    p = p / np.sqrt(np.diag(p.T @ s @ p))
    o, picks = p.T @ s @ p, []
    rest = np.diag(o).copy()
    for _ in range(NH):
        rest = np.diag(o) - (
            0
            if not picks
            else np.einsum(
                "pi,pq,qi->i",
                o[picks],
                np.linalg.inv(o[np.ix_(picks, picks)]),
                o[picks],
            )
        )
        rest[picks] = -1
        picks.append(int(np.argmax(rest)))
    picks = sorted(picks)
    return p[:, picks], AO[picks], picks


S, M, E = system(0.3)
Z, ATOMS = complement(S, M)
hard = finish(Z, ATOMS, S, E)
full = np.hstack([E, hard])
orth = (
    abs(full.T @ S @ full - np.eye(full.shape[1])).max()
    if full.shape[1] == N
    else np.inf
)
check("span", Z.shape[1] == NH and orth < 1e-12, f"{Z.shape[1]} of {NH}, {orth:.1e}")

other = Z.copy()
for k in range(3):
    n = (ATOMS == k).sum()
    other[:, ATOMS == k] = (
        Z[:, ATOMS == k] @ np.linalg.qr(RNG.uniform(-1, 1, (n, n)))[0]
    )
again = finish(other, ATOMS, S, E)
moved = abs(abs(np.diag(hard.T @ S @ again)) - 1).max()
check("choice", moved < 1e-12, f"{moved:.1e}")


def spread(x, s):
    r = np.diag(SITE) @ s
    r = (r + r.T) / 2
    return np.sum(np.diag(x.T @ r @ x) ** 2)


def scan(grid):
    fixed, ranked, picks = [], [], []
    for x in grid:
        s, m, e = system(x)
        fixed.append(spread(finish(*complement(s, m), s, e), s))
        y, atoms, p = pivoted(s, e)
        ranked.append(spread(finish(y, atoms, s, e), s))
        picks.append(p)
    return np.array(fixed), np.array(ranked), picks


# bracket the change of the pivoted choice with the largest effect
grid = np.linspace(0, 6, 601)
_, ranked, picks = scan(grid)
changes = [k for k in range(600) if picks[k] != picks[k + 1]]
swap = max(changes, key=lambda k: abs(ranked[k + 1] - ranked[k]))
lo, hi = grid[swap], grid[swap + 1]
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if scan([mid])[2][0] == picks[swap] else (lo, mid)
fixed, ranked, _ = scan([lo, hi])
step, jump = abs(np.diff(fixed))[0], abs(np.diff(ranked))[0]
check(
    "no-step",
    step < 1e-7 and jump > 1e-3,
    f"{step:.1e} against {jump:.1e} at x = {lo:.4f}",
)

if FAILED:
    sys.exit(f"failed: {', '.join(FAILED)}")
print("all checks passed")
