#!/usr/bin/env python3
"""Laplace opposite-spin MP2 for two spins: the factorization and the range of the grid.

Theory: `book/src/12-oo-laplace/03-laplace-mp2.md#laplace-mp2-open-shell`.
Code: crates/ferric-mp2/src/laplace_os.rs (opposite_spin_range, accumulate_j,
lower_dot, opposite_spin_energy). Each check prints "FAIL [<name>]" when it
fails; the script exits 1 if any did.

  1  mixed-spin-factorization (sympy): with 2 occupied x 2 virtual alpha
     orbitals, 1 occupied x 2 virtual beta orbitals, 2 auxiliary functions, all
     factors B and the weights e^{t e_i}, e^{-t e_a} free symbols,
     sum_PQ J^a_PQ J^b_PQ equals sum (ia|jb)^2 e^{-t(e_a + e_b - e_i - e_j)}
     with (ia|jb) = sum_P B^P_ia B^P_jb. Control: sum_PQ (J^a_PQ)^2, the
     closed-shell formula on the alpha factor, is a different polynomial.
  2  closed-shell-limit (sympy): with beta = alpha the same sum is
     sum_PQ J_PQ^2.
  3  panels-add (sympy): J^a is the sum over the occupied orbitals of their
     separate contributions, so occupied panels may be accumulated one by one.
  4  lower-triangle (numpy): the lower triangle of J^a * J^b, off-diagonal
     elements twice, sums to the full trace.
  5  range-lower, range-upper (sympy): writing e_a = L_s + p, e_i = H_s - q
     with p, q >= 0 for each spin s, x - sum_s (L_s - H_s) is p + q + p' + q',
     a sum of nonnegative terms, zero at the frontier orbitals; likewise from
     above. Control: x - 2 (L_a - H_a), the doubled alpha gap, is negative at
     the frontier orbitals when the beta gap is smaller.
  6  range-enumerated (numpy): the formula gives the smallest and largest of
     all the denominators of a model whose two spins differ in both ends.
  7  energy-bound (numpy): with the tabulated K-term minimax sum of the
     mixed-spin range and its worst error d there, the Laplace energy differs from
     the canonical sum -sum (ia|jb)^2 / x by at most d ymax |E|, for K = 3, 5, 7
     with decreasing d. Control (single-spin-range): the sum of the
     doubled alpha range breaks that bound at K = 7 and is at least ten times
     worse.

Tolerances. Checks 4 and 6 compare orderings of double-precision sums of O(1)
terms: 1e-11 relative. Check 7 uses its own derived bound.

Mutations (each turns the named check red):
  - the weight e^{-t e_a} -> e^{+t e_a} on J     [mixed-spin-factorization]
  - strict lower triangle once instead of twice    [lower-triangle]
  - ymin = sum of gaps -> twice the alpha gap      [range-enumerated]
  - ymax = sum of spreads -> twice the alpha spread  [range-enumerated]
"""

import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


# ------------------------------------------------------------------ symbolic
NAUX = 2


def spin_symbols(tag, no, nv):
    b = [
        [[sp.Symbol(f"B{tag}_{p}{i}{a}") for a in range(nv)] for i in range(no)]
        for p in range(NAUX)
    ]
    x = sp.symbols(f"x{tag}:{no}", positive=True)  # e^{t e_i}
    y = sp.symbols(f"y{tag}:{nv}", positive=True)  # e^{-t e_a}
    return b, x, y


def j_matrix(b, x, y, occupied=None):
    occ = range(len(x)) if occupied is None else occupied

    def weight(i, a):
        return x[i] * y[a]

    return sp.Matrix(
        NAUX,
        NAUX,
        lambda p, q: sum(
            b[p][i][a] * b[q][i][a] * weight(i, a) for i in occ for a in range(len(y))
        ),
    )


def trace(m, n):
    return sum(m[p, q] * n[p, q] for p in range(NAUX) for q in range(NAUX))


def symbolic_factorization():
    al = spin_symbols("a", 2, 2)
    be = spin_symbols("b", 1, 2)

    def direct(s, u):
        (b, x, y), (c, v, w) = s, u
        return sum(
            sum(b[p][i][a] * c[p][j][d] for p in range(NAUX)) ** 2
            * (x[i] * y[a] * v[j] * w[d])
            for i in range(len(x))
            for a in range(len(y))
            for j in range(len(v))
            for d in range(len(w))
        )

    ja, jb = j_matrix(*al), j_matrix(*be)
    want = direct(al, be)
    check("mixed-spin-factorization", sp.expand(trace(ja, jb) - want) == 0)
    check("alpha-only-control", sp.expand(trace(ja, ja) - want) != 0)
    check("closed-shell-limit", sp.expand(trace(ja, ja) - direct(al, al)) == 0)
    parts = j_matrix(*al, occupied=[0]) + j_matrix(*al, occupied=[1])
    check("panels-add", (ja - parts).expand() == sp.zeros(NAUX, NAUX))


def symbolic_range():
    lo_a, ho_a, lo_b, ho_b = sp.symbols("L_a H_a L_b H_b", real=True)
    p, q, r, s = sp.symbols("p q r s", nonnegative=True)
    x = (lo_a + p) + (lo_b + r) - (ho_a - q) - (ho_b - s)
    gap = (lo_a - ho_a) + (lo_b - ho_b)
    rest = sp.expand(x - gap)
    zero = {p: 0, q: 0, r: 0, s: 0}
    check("range-lower", rest == p + q + r + s and rest.subs(zero) == 0)
    # From above: e_a = M_s - p, e_i = m_s + q.
    top_a, bot_a, top_b, bot_b = sp.symbols("M_a m_a M_b m_b", real=True)
    x = (top_a - p) + (top_b - r) - (bot_a + q) - (bot_b + s)
    rest = sp.expand((top_a - bot_a) + (top_b - bot_b) - x)
    check("range-upper", rest == p + q + r + s and rest.subs(zero) == 0)
    # The doubled alpha gap against the smallest denominator, g_b = g_a - d.
    g_a, d = sp.symbols("g_a d", positive=True)
    check("doubled-alpha-gap-control", sp.expand(g_a + (g_a - d) - 2 * g_a) == -d)


# ----------------------------------------------------------------- numerical
def denominator_range(spins):
    """crates/ferric-mp2/src/laplace_os.rs opposite_spin_range."""
    ends = [(v.min() - o.max(), v.max() - o.min()) for o, v in spins]
    (g0, w0), (g1, w1) = ends[0], ends[-1]
    ymin = g0 + g1
    ymax = w0 + w1
    return ymin, ymax


# The K = 3, 5, 7 rows of crates/ferric-quadrature/src/minimax.rs for R = 5 and
# 10: exponents and weights of 1/x on [1, R].
TABLES = {
    (3, 5.0): (
        [1.6607313750141492e-01, 9.7843720854537763e-01, 3.0530159808682455e00],
        [4.3657921050336840e-01, 1.2723305210744182e00, 3.2151540832501007e00],
    ),
    (3, 10.0): (
        [1.0644554843011034e-01, 6.7919336467354152e-01, 2.4024163101166760e00],
        [2.8473486758368682e-01, 9.5831151180023555e-01, 2.8443772254878890e00],
    ),
    (5, 5.0): (
        [
            1.0333512117595546e-01,
            5.6589985547987387e-01,
            1.5002594864446179e00,
            3.1563889823905420e00,
            6.1935841722085909e00,
        ],
        [
            2.6751449382571008e-01,
            6.7316481854106480e-01,
            1.2341495375414908e00,
            2.1730749987606481e00,
            4.2400491045957720e00,
        ],
    ),
    (5, 10.0): (
        [
            6.4797316294974178e-02,
            3.6329423979113412e-01,
            1.0098084995269310e00,
            2.2813077174805523e00,
            4.8771539519428151e00,
        ],
        [
            1.6861003324210627e-01,
            4.4474622263913965e-01,
            8.9143002224546830e-01,
            1.7540776690871602e00,
            3.7773593670209080e00,
        ],
    ),
    (7, 5.0): (
        [
            7.5178012053935581e-02,
            4.0394057377108084e-01,
            1.0300953839123785e00,
            2.0257208844822334e00,
            3.5300416178849785e00,
            5.8202600945046035e00,
            9.5718793022987914e00,
        ],
        [
            1.9380100796794852e-01,
            4.6924355863005290e-01,
            7.9463765966869560e-01,
            1.2188241997775222e00,
            1.8330663504453952e00,
            2.8441417219183061e00,
            5.0081428000286365e00,
        ],
    ),
    (7, 10.0): (
        [
            4.6784971919695058e-02,
            2.5413109177030713e-01,
            6.6202063661281685e-01,
            1.3468236945914096e00,
            2.4608175652259985e00,
            4.3018718689144126e00,
            7.5591271744403050e00,
        ],
        [
            1.2090244093952099e-01,
            2.9921214711072491e-01,
            5.2876236081329564e-01,
            8.6523254061261390e-01,
            1.4096599453909606e00,
            2.3721982300004751e00,
            4.4850705608595405e00,
        ],
    ),
}


def exponential_sum(k, lo, hi):
    """LaplaceQuadrature::new: the first row with R >= hi / lo, scaled by 1/lo."""
    r = min(r for kk, r in TABLES if kk == k and r >= 0.99 * hi / lo)
    t, w = TABLES[k, r]
    return np.array(t) / lo, np.array(w) / lo


def worst_error(t, w, lo, hi):
    x = np.geomspace(lo, hi, 20001)
    return np.abs(1.0 / x - np.exp(-np.outer(x, t)) @ w).max()


def numerical():
    rng = np.random.default_rng(7)
    naux = 9
    # Alpha: gap 0.9, spread 4.0. Beta: gap 0.3, spread 5.2 (unsorted).
    spins = [
        (np.array([-2.0, -0.8, -0.6]), np.array([0.3, 0.9, 1.4, 2.0])),
        (np.array([-0.4, -2.2]), np.array([3.0, -0.1, 0.5, 1.1, 2.4])),
    ]
    b = [rng.standard_normal((naux, len(o), len(v))) for o, v in spins]
    delta = [v[None, :] - o[:, None] for o, v in spins]
    g = np.einsum("pia,pjb->iajb", b[0], b[1])
    x = delta[0][:, :, None, None] + delta[1][None, None, :, :]

    def j(s, t):
        bt = b[s] * np.exp(-0.5 * t * delta[s])
        return np.einsum("pia,qia->pq", bt, bt)

    def lower_dot(m, n):
        prod = m * n
        off = 2.0 * np.tril(prod, -1).sum()
        return off + np.trace(prod)

    t = 0.37
    want = (g**2 * np.exp(-t * x)).sum()
    got = lower_dot(j(0, t), j(1, t))
    check("lower-triangle", abs(got - want) < 1e-11 * want, f"{got} vs {want}")

    lo, hi = denominator_range(spins)
    ok = abs(lo - x.min()) < 1e-12 and abs(hi - x.max()) < 1e-12
    check("range-enumerated", ok, f"[{lo}, {hi}] vs [{x.min()}, {x.max()}]")

    exact = -(g**2 / x).sum()

    def energy(ts, ws):
        return -sum(w * lower_dot(j(0, t), j(1, t)) for t, w in zip(ts, ws))

    worst = []
    for k in (3, 5, 7):
        ts, ws = exponential_sum(k, lo, hi)
        d = worst_error(ts, ws, lo, hi)
        err = abs(energy(ts, ws) - exact)
        bar = 1.01 * d * hi * abs(exact)
        check("energy-bound", err <= bar, f"K={k}: error {err:.2e}, bound {bar:.2e}")
        worst.append((d, err, bar))
    check(
        "bound-converges",
        worst[2][0] < worst[1][0] < worst[0][0],
        " > ".join(f"{d:.1e}" for d, _, _ in worst),
    )
    lo_a, hi_a = denominator_range(spins[:1])
    ts, ws = exponential_sum(7, lo_a, hi_a)
    err = abs(energy(ts, ws) - exact)
    bad = err > worst[2][2] and err > 10.0 * worst[2][1]
    check("single-spin-range-control", bad, f"error {err:.2e} vs {worst[2][1]:.2e}")


def main():
    symbolic_factorization()
    symbolic_range()
    numerical()
    if FAILED:
        print(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
