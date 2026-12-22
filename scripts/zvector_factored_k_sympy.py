#!/usr/bin/env python3
"""The factored response J/K of the RI-MP2 and U-RI-MP2 Z-vector solves.

Derivation: `book/src/15-correlated-gradients/01-lagrangian-zvector.md#lagrangian-zvector-factored-k`.
Code: crates/ferric-scf/src/response_jk.rs (ResponseJk::occupied_half_transform,
ResponseJk::jk_factored), crates/ferric-scf/src/df_k/response.rs
(DfK::build_factored_many: G^T = sum_P L_P (B_P X)^T, K = G + G^T),
crates/ferric-mp2/src/zvector.rs (response_factor, az_product_with_jk,
solve_zvector_with_imat) and crates/ferric-mp2/src/u_rimp2_gradient.rs
(response_factor, veff_vo, solve_u_zvector).

What the code computes. Raw three-index T^P_mn = (P|mn) (symmetric in m, n),
metric V_PQ = (P|Q) (positive definite). RI-J solves V c = gamma (DfJ):
J[D] = sum_PQ T^P (V^-1)_PQ tr(T^Q D). RI-K uses the dressed B^P = sum_Q M_PQ T^Q
with M^T M = V^-1 (M = L^-1 from V = L L^T, or the symmetric V^-1/2):
K[D] = sum_P B^P D B^P. Both equal the fitted four-index contraction with
(ml|ns)_fit = sum_PQ T^P_ml (V^-1)_PQ T^Q_ns.

  Closed shell (zvector.rs, factored branch). z is (n_v x n_o), n_o = every
  occupied orbital (frozen core included; the code requires first_occ = 0).
  s = 2^ceil(log2 max|z|) (rhf::pow2_normalizer), X = C_v (z / s),
  C_o = C[:, :n_o], D = X C_o^T + C_o X^T,
    J = RI-J of D,  K = G + G^T,  G = sum_P (B^P X)(B^P C_o)^T,
    az_ao = 4 J - K - K^T,  az2_ai = s [C^T az_ao C]_{a i},  az = az2 / 2,
  and the solution carries (s J, s K) as J, K of the unscaled D^z.
  Claim: az_ai = sum_bj [4 (ai|bj) - (ab|ij) - (aj|bi)] z_bj (fitted MO
  integrals), and s K = K_fit[D^z] for D^z = C_v z C_o^T + h.c.

  Open shell (u_rimp2_gradient.rs). One s for both spins (max over z^a, z^b);
  per spin X_s = C_{s,v} (z^s / s), C_{s,o} = C_s[:, :n_s],
  (J_s, K_s) = jk_factored(L_s, X_s) scaled by s, and
    coupling^s_ai = [C_s^T (J_a + J_b - K_s) C_s]_{a i}   (no 1/2).
  Claim: coupling^s_ai = sum_t sum_bj 2 (a_s i_s|b_t j_t) z^t_bj
                         - sum_bj [(ab|ij) + (aj|ib)]_ss z^s_bj,
  the coupling of the unrestricted (A + B) orbital Hessian.

Symbolic checks (sympy, exact):
  Z1  K through the whitened factor is the V^-1 contraction, for a factor of
      the code's non-symmetric form: n = 3 AOs, two auxiliary functions, free
      symbols for T^P (symmetric), the Cholesky factor L of V (so V = L L^T is
      positive definite and V^-1 = L^-T L^-1 exactly), X and C_o (3 x 2, no
      relation between them). G + G^T with B = L^-1 T equals
      sum_ls (ml|ns)_fit D_ls.
  Z2  Closed-shell Hessian product: free symbols for a symmetric B^P (two
      auxiliary functions), a non-orthogonal C (3 x 3, n_o = 1, n_v = 2) and z.
      (1/2) [C^T (4 J - K - K^T) C]_vo with the factored K equals
      sum_bj [4 (ai|bj) - (ab|ij) - (aj|bi)] z_bj, (pq|rs) = sum_P B^P_pq B^P_rs
      in the MO basis.
  Z3  Open-shell coupling: free C_a, C_b (3 x 3 each, n_a = 2, n_b = 1), z^a,
      z^b, symmetric B^P. [C_s^T (J_a + J_b - K_s) C_s]_vo with the per-spin
      factored K equals the unrestricted Hessian coupling above.
Numerical checks (float64; independent route = the explicit four-index
fitted tensor built with np.linalg.inv(V), contracted by einsum; it never
forms B^P D B^P or a factor). Bar 1e-12 relative (max-norm).
  N1  K identity, both dressings (Cholesky L^-1 and symmetric V^-1/2), for a
      non-orthogonal C_o and an unrelated X: rank r = 3 < n = 8 and r = n = 8.
  N2  Closed-shell Z-vector product with the power-of-two scale (max|z| =
      3e-5, s = 2^-15): az equals the MO Hessian product from four-index MO
      integrals; s J and s K equal J_fit, K_fit of the unscaled D^z.
  N3  Open-shell coupling (n_a = 4, n_b = 2, non-orthogonal C_a, C_b): each
      spin's coupling equals the unrestricted Hessian product from four-index
      MO integrals; each spin's s K_s equals K_fit[D^z_s].
  N4  Closed-shell limit: C_a = C_b = C, z^a = z^b = z: the open-shell
      coupling of each spin equals the closed-shell az.

Mutations (each turns the script red; the runner applies them as exact
one-occurrence substitutions):
  drop the transposed term: return g + g.T -> return g   (every claim fails)
  X X^T in place of X C_o^T + C_o X^T (L_P = B_P X)       (Z2, Z3, N2, N3 fail)
  closed-shell factor 1/2 -> 1                            (Z2, N2, N4 fail)
  wrong occupied index: C_o -> C[:, 1:n_o + 1]            (Z2, N2, N4 fail)
  beta K from the alpha occupied block                    (Z3, N3 fail)
Exits nonzero if any check fails; prints "FAIL [<claim>] ...".
"""

import sys

import numpy as np
import sympy as sp

failures = []


def check(label, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {label} {detail}")
    if not ok:
        failures.append(label)


# ---------------------------------------------------------------------------
# The code's route (works on numpy arrays and on sympy matrices)
# ---------------------------------------------------------------------------
def half_transform(bs, c_o):
    """ResponseJk::occupied_half_transform: L_P = B_P C_o."""
    return [b @ c_o for b in bs]


def k_factored(bs, ls, x):
    """DfK::build_factored_many: G = sum_P (B_P X)(L_P)^T, K = G + G^T."""
    g = sum((b @ x @ lp.T for b, lp in zip(bs[1:], ls[1:])), bs[0] @ x @ ls[0].T)
    return g + g.T


def j_ri(bs, d):
    """RI-J on the whitened factor: sum_P B_P tr(B_P D) (= T V^-1 tr(T D))."""
    return sum((b * _tr(b, d) for b in bs[1:]), bs[0] * _tr(bs[0], d))


def _tr(b, d):
    if isinstance(b, np.ndarray):
        return np.sum(b * d)
    return sum(b[i, j] * d[i, j] for i in range(b.rows) for j in range(b.cols))


def pow2_normalizer(zmax):
    """rhf::pow2_normalizer: (scale, inv_scale), max|z| inv in (1/2, 1]."""
    e = int(np.ceil(np.log2(zmax)))
    return 2.0**e, 2.0**-e


def jk_factored(bs, c_o, x):
    """ResponseJk::jk_factored: J of D = X C_o^T + C_o X^T, K factored."""
    t = x @ c_o.T
    d = t + t.T
    return j_ri(bs, d), k_factored(bs, half_transform(bs, c_o), x)


def closed_az(bs, c, nocc, z, scaled=True):
    """zvector.rs az_product_with_jk (factored branch) and the 1/2 of
    solve_zvector_with_imat. Returns (az, s J, s K)."""
    scale, inv = pow2_normalizer(np.max(np.abs(z))) if scaled else (1, 1)
    c_o = c[:, :nocc]  # every occupied orbital (first_occ = 0)
    x = c[:, nocc:] @ (z * inv)  # response_factor
    jz, kz = jk_factored(bs, c_o, x)
    az_ao = 4 * jz - kz - kz.T
    az2 = scale * (c.T @ az_ao @ c)[nocc:, :nocc]
    return az2 / 2, scale * jz, scale * kz


def open_coupling(bs, cs, noccs, zs, scaled=True):
    """u_rimp2_gradient.rs solve_u_zvector coupling + veff_vo.
    Returns ([coupling_a, coupling_b], [s K_a, s K_b])."""
    zmax = max(np.max(np.abs(z)) for z in zs) if scaled else 1
    scale, inv = pow2_normalizer(zmax) if scaled else (1, 1)
    jks = []
    for s in range(2):
        c_o = cs[s][:, : noccs[s]]
        x = cs[s][:, noccs[s] :] @ (zs[s] * inv)  # response_factor
        j, k = jk_factored(bs, c_o, x)
        jks.append((scale * j, scale * k))
    j_t = jks[0][0] + jks[1][0]
    out = []
    for s in range(2):
        v = j_t - jks[s][1]
        out.append((cs[s].T @ v @ cs[s])[noccs[s] :, : noccs[s]])
    return out, [jks[0][1], jks[1][1]]


# ---------------------------------------------------------------------------
# Reference contractions from MO integrals
# ---------------------------------------------------------------------------
def closed_hessian_product(mo, nocc, z):
    """sum_bj [4 (ai|bj) - (ab|ij) - (aj|bi)] z_bj; mo(p,q,r,s) = (pq|rs)."""
    nv = z.shape[0]
    return [
        [
            sum(
                (
                    4 * mo(nocc + a, i, nocc + b, j)
                    - mo(nocc + a, nocc + b, i, j)
                    - mo(nocc + a, j, nocc + b, i)
                )
                * z[b, j]
                for b in range(nv)
                for j in range(nocc)
            )
            for i in range(nocc)
        ]
        for a in range(nv)
    ]


def open_hessian_product(mo2, noccs, zs, s):
    """sum_t sum_bj 2 (a_s i_s|b_t j_t) z^t_bj - sum_bj [(ab|ij) + (aj|ib)]_ss z^s_bj;
    mo2(s, t, p, q, r, u) = (p_s q_s | r_t u_t)."""
    no = noccs[s]
    nv = zs[s].shape[0]
    rows = []
    for a in range(nv):
        row = []
        for i in range(no):
            v = 0
            for t in range(2):
                nt = noccs[t]
                for b in range(zs[t].shape[0]):
                    for j in range(nt):
                        v += 2 * mo2(s, t, no + a, i, nt + b, j) * zs[t][b, j]
            for b in range(nv):
                for j in range(no):
                    v -= (
                        mo2(s, s, no + a, no + b, i, j)
                        + mo2(s, s, no + a, j, i, no + b)
                    ) * zs[s][b, j]
            row.append(v)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Symbolic part
# ---------------------------------------------------------------------------
def sym_sym_matrix(n, name):
    return sp.Matrix(n, n, lambda i, j: sp.Symbol(f"{name}_{min(i, j)}{max(i, j)}"))


def sym_matrix(r, c, name):
    return sp.Matrix(r, c, lambda i, j: sp.Symbol(f"{name}_{i}{j}"))


def z1_symbolic():
    n, o, naux = 3, 2, 2
    ts = [sym_sym_matrix(n, f"t{p}") for p in range(naux)]
    l11, l21, l22 = sp.symbols("l11 l21 l22", positive=True)
    ell = sp.Matrix([[l11, 0], [l21, l22]])
    v = ell * ell.T
    vinv = v.inv()
    m = ell.inv()  # M = L^-1, M^T M = V^-1
    bs = [
        sum((m[p, q] * ts[q] for q in range(naux)), sp.zeros(n, n)) for p in range(naux)
    ]
    x = sym_matrix(n, o, "x")
    c_o = sym_matrix(n, o, "c")
    d = x * c_o.T + c_o * x.T
    k_fit = sp.zeros(n, n)
    for mu in range(n):
        for nu in range(n):
            k_fit[mu, nu] = sum(
                ts[p][mu, lam] * vinv[p, q] * ts[q][nu, sig] * d[lam, sig]
                for p in range(naux)
                for q in range(naux)
                for lam in range(n)
                for sig in range(n)
            )
    k_fac = k_factored(bs, half_transform(bs, c_o), x)
    diff = (k_fac - k_fit).applyfunc(lambda e: sp.expand(sp.cancel(e)))
    check(
        "[Z1] G + G^T on B = L^-1 T equals sum_ls (ml|ns)_fit D_ls, D = X C_o^T + C_o X^T (symbolic)",
        diff == sp.zeros(n, n),
    )


def sym_mo(bs, c):
    bmo = [c.T * b * c for b in bs]
    return lambda p, q, r, s: sum(bm[p, q] * bm[r, s] for bm in bmo)


def z2_symbolic():
    n, nocc, naux = 3, 1, 2
    bs = [sym_sym_matrix(n, f"b{p}") for p in range(naux)]
    c = sym_matrix(n, n, "C")
    z = sym_matrix(n - nocc, nocc, "z")
    az, _, _ = closed_az(bs, c, nocc, z, scaled=False)
    want = sp.Matrix(closed_hessian_product(sym_mo(bs, c), nocc, z))
    diff = (az - want).applyfunc(sp.expand)
    check(
        "[Z2] (1/2)[C^T (4J - K - K^T) C]_vo = sum_bj [4(ai|bj) - (ab|ij) - (aj|bi)] z_bj (symbolic)",
        diff == sp.zeros(n - nocc, nocc),
    )


def z3_symbolic():
    n, naux = 3, 2
    noccs = (2, 1)
    bs = [sym_sym_matrix(n, f"b{p}") for p in range(naux)]
    cs = [sym_matrix(n, n, "Ca"), sym_matrix(n, n, "Cb")]
    zs = [sym_matrix(n - noccs[s], noccs[s], f"z{'ab'[s]}") for s in range(2)]
    got, _ = open_coupling(bs, cs, noccs, zs, scaled=False)
    bmo = [[cs[s].T * b * cs[s] for b in bs] for s in range(2)]

    def mo2(s, t, p, q, r, u):
        return sum(bmo[s][k][p, q] * bmo[t][k][r, u] for k in range(naux))

    ok = True
    for s in range(2):
        want = sp.Matrix(open_hessian_product(mo2, noccs, zs, s))
        ok &= (got[s] - want).applyfunc(sp.expand) == sp.zeros(*want.shape)
    check(
        "[Z3] [C_s^T (J_a + J_b - K_s) C_s]_vo = unrestricted (A + B) coupling, both spins (symbolic)",
        ok,
    )


# ---------------------------------------------------------------------------
# Numerical part
# ---------------------------------------------------------------------------
rng = np.random.default_rng(20261207)
N, NAUX = 8, 20
T3 = rng.standard_normal((NAUX, N, N))
T3 = 0.5 * (T3 + T3.transpose(0, 2, 1))  # (P|mn), symmetric in m, n
_q = rng.standard_normal((NAUX, NAUX))
VMET = _q @ _q.T + NAUX * np.eye(NAUX)  # SPD metric
# Independent route: explicit four-index fitted tensor via inv(V).
ERI = np.einsum("pml,pq,qns->mlns", T3, np.linalg.inv(VMET), T3)
TOL = 1e-12


def dress_cholesky():
    ell = np.linalg.cholesky(VMET)
    m = np.linalg.solve(ell, np.eye(NAUX))
    return list(np.einsum("pq,qmn->pmn", m, T3))


def dress_symmetric():
    lam, u = np.linalg.eigh(VMET)
    m = (u * lam**-0.5) @ u.T
    return list(np.einsum("pq,qmn->pmn", m, T3))


def j_fit(d):
    return np.einsum("mnls,ls->mn", ERI, d)


def k_fit(d):
    return np.einsum("mlns,ls->mn", ERI, d)


def num_mo(c1, c2=None):
    c2 = c1 if c2 is None else c2
    t = np.einsum("mnls,mp,nq,lr,su->pqru", ERI, c1, c1, c2, c2)
    return lambda p, q, r, s: t[p, q, r, s]


def rel(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


def n1_k_identity():
    worst = 0.0
    for bs in (dress_cholesky(), dress_symmetric()):
        for r in (3, N):
            c_o = rng.standard_normal((N, r))
            x = rng.standard_normal((N, r))
            d = x @ c_o.T + c_o @ x.T
            worst = max(
                worst, rel(k_factored(bs, half_transform(bs, c_o), x), k_fit(d))
            )
            worst = max(worst, rel(j_ri(bs, d), j_fit(d)))
    check(
        "[N1] factored K (and RI-J) = four-index fitted K (J), r = 3 and r = n, both dressings",
        worst < TOL,
        f"rel {worst:.1e}",
    )


def n2_closed():
    nocc = 3
    c = rng.standard_normal((N, N))  # non-orthogonal MOs
    z = 3e-5 * rng.uniform(-1, 1, (N - nocc, nocc))
    bs = dress_cholesky()
    az, sj, sk = closed_az(bs, c, nocc, z)
    want = np.array(closed_hessian_product(num_mo(c), nocc, z))
    d = c[:, nocc:] @ z @ c[:, :nocc].T
    d = d + d.T
    e_az = rel(az, want)
    e_jk = max(rel(sj, j_fit(d)), rel(sk, k_fit(d)))
    scale = pow2_normalizer(np.max(np.abs(z)))[0]
    check(
        "[N2] closed-shell az = MO Hessian product (scaled, s = 2^-15)",
        e_az < TOL and scale == 2.0**-15,
        f"rel {e_az:.1e}, s = 2^{int(np.log2(scale))}",
    )
    check(
        "[N2] closed-shell s J, s K = J_fit, K_fit of the unscaled D^z",
        e_jk < TOL,
        f"rel {e_jk:.1e}",
    )
    return bs, c, nocc, z, az


def n3_open():
    noccs = (4, 2)
    cs = [rng.standard_normal((N, N)), rng.standard_normal((N, N))]
    zs = [0.2 * rng.uniform(-1, 1, (N - noccs[s], noccs[s])) for s in range(2)]
    bs = dress_symmetric()
    got, sks = open_coupling(bs, cs, noccs, zs)
    t = {
        (s, u): np.einsum("mnls,mp,nq,lr,sv->pqrv", ERI, cs[s], cs[s], cs[u], cs[u])
        for s in range(2)
        for u in range(2)
    }

    def mo2(s, u, p, q, r, v):
        return t[(s, u)][p, q, r, v]

    e_c = max(
        rel(got[s], np.array(open_hessian_product(mo2, noccs, zs, s))) for s in range(2)
    )
    e_k = 0.0
    for s in range(2):
        d = cs[s][:, noccs[s] :] @ zs[s] @ cs[s][:, : noccs[s]].T
        e_k = max(e_k, rel(sks[s], k_fit(d + d.T)))
    check(
        "[N3] open-shell coupling = unrestricted Hessian product, both spins (n_a = 4, n_b = 2)",
        e_c < TOL,
        f"rel {e_c:.1e}",
    )
    check(
        "[N3] open-shell s K_s = K_fit[D^z_s], both spins", e_k < TOL, f"rel {e_k:.1e}"
    )


def n4_limit(bs, c, nocc, z, az):
    got, _ = open_coupling(bs, [c, c], (nocc, nocc), [z, z])
    e = max(rel(got[s], az) for s in range(2))
    check(
        "[N4] closed-shell limit: open-shell coupling at C_a = C_b, z^a = z^b is az",
        e < TOL,
        f"rel {e:.1e}",
    )


if __name__ == "__main__":
    z1_symbolic()
    z2_symbolic()
    z3_symbolic()
    n1_k_identity()
    bs, c, nocc, z, az = n2_closed()
    n3_open()
    n4_limit(bs, c, nocc, z, az)
    if failures:
        sys.exit(1)
