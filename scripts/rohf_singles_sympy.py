#!/usr/bin/env python3
"""Proofs for the second-order singles energy of a ROHF reference.

Theory: `book/src/10-mp2/02-unrestricted-ri-mp2.md#unrestricted-ri-mp2-singles`.
Code: crates/ferric-scf/src/singles.rs (spin_singles_energy, singles_energy),
crates/ferric-mp2/src/u_rimp2.rs (u_ri_mp2).

    E_S = sum_s sum_ia |f_ia^s|^2 / (e_i^s - e_a^s)

in the orbitals that diagonalize the occupied and the virtual block of each
spin's Fock matrix f^s (semicanonical orbitals).

Claims (the book cites claim S1, claim S2, claim S3 and claim S4):

  S1  Orbital-invariant form (sympy, 2 occupied and 2 virtual orbitals,
      symbolic f_ia and energies, exact rational rotations inside each space).
      With A_ia,jb = d_ij F_ab - d_ab F_ij the functional
      J[t] = 2 f.t + t.A.t has the minimum -f.A^-1.f, which equals E_S and does
      not change under the rotations.
  S2  Brute force (numpy). A random spin-free Hamiltonian in 4 orthonormal
      spatial orbitals, 2 alpha and 1 beta electrons in COMMON orbitals (a
      restricted open-shell determinant), semicanonicalized per spin. H is
      applied to the reference by second quantization on bit strings, with no
      Slater-Condon rules. Then
        a) <i->a|H|0> = f_ia^s for every single excitation;
        b) sum_K |<K|H|0>|^2 / (E0_0 - E0_K) = E_S + E_aa + E_bb + E_ab with
           H0 the diagonal blocks of f, so singles and doubles add without a
           cross term;
        c) E_S and both of its spin parts are nonzero;
        d) E_S equals -f.A^-1.f solved in the common orbitals, where the blocks
           of f^s are not diagonal.
  S3  The operator of the correlation. Replace the two-electron operator of the
      doubles by another one (a random positive g', standing for an attenuated
      1/r) while the mean field keeps g. The first-order wave function is
      unchanged in its singles, and E2 = E_S[g] + E_D[g'] with the same E_S;
      g' -> g recovers S2. E_S[g'] differs, so the choice is visible.
  S4  UHF limit. For the UHF determinant of the same Hamiltonian (own alpha and
      beta orbitals, converged) E_S vanishes through the formula, and E2 is
      the doubles alone.

Mutations (the runner applies each as an exact substitution):
  * GAP_SIGN 1.0 -> -1.0 (e_a - e_i in the denominator): FAIL [S2b].
  * SEMICANONICAL True -> False (diagonal of f in the common orbitals, blocks
    not diagonalized): FAIL [S2d].
  * K_WEIGHT 1.0 -> 0.0 (Fock matrix without exchange): FAIL [S2a].
  * CROSS 0 -> 1 (A without its occupied block): FAIL [S1].
  * MEAN_FIELD_FOLLOWS False -> True (f built from g'): FAIL [S3].

Tolerances: S1 is exact. S2 and S3 compare two double-precision evaluations of
O(0.01 to 1) numbers with fewer than 100 terms: bar 1e-12. S4: E_S is
quadratic in the UHF orbital gradient, converged to 1e-11, so E_S < 1e-20.

Run: python3 scripts/rohf_singles_sympy.py  (needs sympy, numpy)
"""

from __future__ import annotations

import itertools
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import sympy as sp

GAP_SIGN = 1.0
SEMICANONICAL = True
K_WEIGHT = 1.0
CROSS = 0
MEAN_FIELD_FOLLOWS = False

BAR = 1e-12
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


# --- S1 --------------------------------------------------------------------


def claim_s1() -> None:
    e1, e2, v1, v2 = sp.symbols("e1 e2 v1 v2", real=True)
    f = sp.Matrix(2, 2, sp.symbols("f11 f12 f21 f22", real=True))
    semi = sum(
        f[i, a] ** 2 / (e - v)
        for i, e in enumerate((e1, e2))
        for a, v in enumerate((v1, v2))
    )

    def rot(c, s):
        return sp.Matrix([[c, -s], [s, c]])

    uo = rot(sp.Rational(3, 5), sp.Rational(4, 5))
    uv = rot(sp.Rational(5, 13), sp.Rational(12, 13))
    foo = uo.T * sp.diag(e1, e2) * uo
    fvv = uv.T * sp.diag(v1, v2) * uv
    g = uo.T * f * uv
    pairs = [(i, a) for i in range(2) for a in range(2)]
    amat = sp.Matrix(
        4,
        4,
        lambda x, y: (
            (fvv[pairs[x][1], pairs[y][1]] if pairs[x][0] == pairs[y][0] else 0)
            - (
                foo[pairs[x][0], pairs[y][0]]
                if pairs[x][1] == pairs[y][1] and not CROSS
                else 0
            )
        ),
    )
    rhs = sp.Matrix([g[p] for p in pairs])
    # Stationary t of J = 2 f.t + t.A.t, and J there. Evaluated at exact
    # rational points: a rational function of 8 symbols, checked at 4 points.
    worst = 0
    for k in range(4):
        vals = {
            e1: -2 - sp.Rational(k, 3),
            e2: -1 - sp.Rational(k, 7),
            v1: 1 + sp.Rational(k, 5),
            v2: 3 + sp.Rational(k, 2),
        }
        vals |= {s: sp.Rational(3 * n + k + 1, 17 + n) for n, s in enumerate(f)}
        am, r = amat.subs(vals), rhs.subs(vals)
        t = -am.LUsolve(r)
        j = (2 * r.T * t + t.T * am * t)[0]
        assert all(m > 0 for m in (am + am.T).eigenvals(multiple=True)) or CROSS
        worst = max(worst, abs(sp.nsimplify(j - semi.subs(vals))))
    check("S1", worst == 0, f"min J - E_S = {worst} (exact, rotated orbitals)")


# --- the model Hamiltonian ---------------------------------------------------

N = 4  # spatial orbitals
NOCC = (2, 1)


def model(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """`(h, g)`: a one-electron matrix with a gap and `(pq|rs) = B.B`."""
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(N, N)) * 0.15
    h = 0.5 * (h + h.T) + np.diag([-2.0, -1.2, 0.4, 0.9])
    b = rng.normal(size=(5, N, N)) * 0.18
    b = 0.5 * (b + b.transpose(0, 2, 1))
    return h, np.einsum("Ppq,Prs->pqrs", b, b)


def focks(h, g, cs):
    d = [c[:, :n] @ c[:, :n].T for c, n in zip(cs, NOCC)]
    j = np.einsum("pqrs,rs->pq", g, d[0] + d[1])
    return [h + j - K_WEIGHT * np.einsum("prqs,rs->pq", g, ds) for ds in d]


def semicanonicalize(c, f, nocc):
    fm = c.T @ f @ c
    u = np.zeros_like(fm)
    if SEMICANONICAL:
        for s in (slice(0, nocc), slice(nocc, N)):
            u[s, s] = np.linalg.eigh(fm[s, s])[1]
    else:
        u = np.eye(N)
    c = c @ u
    fm = c.T @ f @ c
    return c, np.diag(fm).copy(), fm[:nocc, nocc:]


def singles(eps, fov, nocc) -> float:
    gap = GAP_SIGN * (eps[:nocc, None] - eps[None, nocc:])
    return float(np.sum(fov**2 / gap))


def singles_by_solve(h, g, cs) -> float:
    """`-sum_s f.A^-1.f` in the orbitals `cs`, no block diagonalized."""
    e = 0.0
    for c, f, n in zip(cs, focks(h, g, cs), NOCC):
        fm = c.T @ f @ c
        nv = N - n
        a = np.kron(np.eye(n), fm[n:, n:]) - np.kron(fm[:n, :n], np.eye(nv))
        r = fm[:n, n:].ravel()
        e -= r @ np.linalg.solve(a, r)
    return float(e)


def doubles(g, cs, eps) -> float:
    """`E_aa + E_bb + E_ab` of the book's spin-block formula."""
    ov = [(c[:, :n], c[:, n:], e[:n], e[n:]) for c, e, n in zip(cs, eps, NOCC)]
    e2 = 0.0
    for s, t in ((0, 0), (1, 1), (0, 1)):
        (oi, va, ei, ea), (oj, vb, ej, eb) = ov[s], ov[t]
        k = np.einsum("pqrs,pi,qa,rj,sb->iajb", g, oi, va, oj, vb, optimize=True)
        d = ei[:, None, None, None] + ej[None, None, :, None]
        d = d - ea[None, :, None, None] - eb[None, None, None, :]
        if s == t:
            k = k - k.transpose(0, 3, 2, 1)
            e2 += 0.25 * np.sum(k**2 / d)
        else:
            e2 += np.sum(k**2 / d)
    return float(e2)


# --- second quantization on bit strings --------------------------------------


def ladder(state: dict, p: int, create: bool) -> dict:
    out = {}
    for det, x in state.items():
        if bool(det >> p & 1) == create:
            continue
        sign = -1.0 if (det & ((1 << p) - 1)).bit_count() % 2 else 1.0
        out[det ^ (1 << p)] = out.get(det ^ (1 << p), 0.0) + sign * x
    return out


def h_on_reference(h, g, cs) -> tuple[dict, int]:
    """`H|0>` in the spin-orbital determinant basis of `cs` (alpha: bits
    0..N, beta: bits N..2N)."""
    ref = sum(1 << i for i in range(NOCC[0])) | sum(
        1 << (N + i) for i in range(NOCC[1])
    )
    out: dict[int, float] = {}

    def add(state, w):
        for det, x in state.items():
            out[det] = out.get(det, 0.0) + w * x

    for s in range(2):
        hm = cs[s].T @ h @ cs[s]
        for p, q in itertools.product(range(N), repeat=2):
            add(ladder(ladder({ref: 1.0}, s * N + q, False), s * N + p, True), hm[p, q])
    for s, t in itertools.product(range(2), repeat=2):
        gm = np.einsum(
            "pqrs,pi,qj,rk,sl->ijkl", g, cs[s], cs[s], cs[t], cs[t], optimize=True
        )
        for p, q, r, u in itertools.product(range(N), repeat=4):
            # 1/2 (pq|ru) p+ r+ u q
            st = ladder({ref: 1.0}, s * N + q, False)
            st = ladder(st, t * N + u, False)
            st = ladder(st, t * N + r, True)
            add(ladder(st, s * N + p, True), 0.5 * gm[p, q, r, u])
    return out, ref


def second_order(hpsi: dict, ref: int, eps) -> tuple[float, float, dict]:
    """Brute-force `(E2 from singles, E2 from doubles, <K|H|0> of singles)`."""
    e = np.concatenate(eps)
    es = ed = 0.0
    elements = {}
    for det, x in hpsi.items():
        holes = [p for p in range(2 * N) if ref >> p & 1 and not det >> p & 1]
        parts = [p for p in range(2 * N) if det >> p & 1 and not ref >> p & 1]
        if not holes:
            continue
        term = x * x / (sum(e[p] for p in holes) - sum(e[p] for p in parts))
        if len(holes) == 1:
            es += term
            elements[holes[0], parts[0]] = x
        else:
            ed += term
    return es, ed, elements


def semicanonical_reference(h, g, cs):
    fs = focks(h, g, cs)
    r = [semicanonicalize(c, f, n) for c, f, n in zip(cs, fs, NOCC)]
    return [x[0] for x in r], [x[1] for x in r], [x[2] for x in r]


def claim_s2_s3() -> None:
    for seed in (1, 2, 3):
        h, g = model(seed)
        c0 = np.linalg.eigh(h)[1]  # common alpha and beta orbitals
        cs, eps, fov = semicanonical_reference(h, g, [c0, c0])
        hpsi, ref = h_on_reference(h, g, cs)
        es, ed, el = second_order(hpsi, ref, eps)
        dev = max(
            abs(abs(x) - abs(fov[p // N][p % N, a % N - NOCC[p // N]]))
            for (p, a), x in el.items()
        )
        check("S2a", dev < BAR, f"seed {seed}: max ||<i->a|H|0>| - |f_ia|| = {dev:.1e}")
        part = [singles(eps[s], fov[s], NOCC[s]) for s in range(2)]
        e_s, e_d = sum(part), doubles(g, cs, eps)
        d = max(abs(es - e_s), abs(ed - e_d), abs(es + ed - e_s - e_d))
        check(
            "S2b",
            d < BAR,
            f"seed {seed}: E_S {e_s:.6f} E_D {e_d:.6f}, |brute - formula| {d:.1e}",
        )
        check(
            "S2c", min(abs(x) for x in part) > 1e-5, f"seed {seed}: E_S per spin {part}"
        )

        d = abs(e_s - singles_by_solve(h, g, [c0, c0]))
        check(
            "S2d",
            d < BAR,
            f"seed {seed}: |E_S - linear solve in the common orbitals| {d:.1e}",
        )

        # S3: another operator in the doubles, the mean field unchanged. The
        # perturbation is W' = (f_ov singles) + (doubles of g'): brute force
        # takes the double-excitation elements from H[g'] and the singles from
        # H[g].
        _, g2 = model(seed + 10)
        hpsi2, _ = h_on_reference(h, g2, cs)
        _, ed2, _ = second_order(hpsi2, ref, eps)
        want = es + ed2
        f_code = focks(h, g2 if MEAN_FIELD_FOLLOWS else g, cs)
        fov_code = [(c.T @ f @ c)[:n, n:] for c, f, n in zip(cs, f_code, NOCC)]
        s_code = [singles(eps[s], fov_code[s], NOCC[s]) for s in range(2)]
        got = sum(s_code) + doubles(g2, cs, eps)
        fov2 = [(c.T @ f @ c)[:n, n:] for c, f, n in zip(cs, focks(h, g2, cs), NOCC)]
        moved = abs(sum(singles(eps[s], fov2[s], NOCC[s]) for s in range(2)) - e_s)
        check(
            "S3",
            abs(got - want) < BAR and moved > 1e-5,
            f"seed {seed}: |E2 - brute| {abs(got - want):.1e}; E_S[g'] - E_S[g] {moved:.1e}",
        )


def claim_s4() -> None:
    h, g = model(1)
    c0 = np.linalg.eigh(h)[1]
    cs = [c0, c0]
    for _ in range(500):
        cs = [np.linalg.eigh(f)[1] for f in focks(h, g, cs)]
    cs, eps, fov = semicanonical_reference(h, g, cs)
    grad = max(np.abs(f).max() for f in fov)
    e_s = sum(singles(eps[s], fov[s], NOCC[s]) for s in range(2))
    es, ed, _ = second_order(*h_on_reference(h, g, cs), eps)
    e_d = doubles(g, cs, eps)
    check(
        "S4",
        grad < 1e-11 and abs(e_s) < 1e-20 and abs(es + ed - e_d) < BAR,
        f"UHF: max |f_ia| {grad:.1e}, E_S {e_s:.1e}, |E2 - doubles| {abs(es + ed - e_d):.1e}",
    )


def main() -> int:
    claim_s1()
    claim_s2_s3()
    claim_s4()
    if FAILED:
        print(f"FAILED: {sorted(set(FAILED))}")
        return 1
    print("all claims hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
