#!/usr/bin/env python3
"""Proofs: the IEF-PCM term of ferric-tddft's linear-response matrices.

Derivation: `book/src/19-tddft/07-pcm.md#pcm-kernel`. The code transcribed
here (index ia = i * nvir + a, real orbitals):

  * ferric-pcm/src/response.rs PcmContext::response_matrix:
      Q_sym = (K^-1 R + (K^-1 R)^T) / 2
  * ferric-pcm/src/response.rs tessera_mo_potentials:
      L[k, ia] = (C_occ^T L^k C_vir)[i, a],  L^k_mn = <m| phi_k |n> (repulsive)
  * ferric-tddft/src/pcm.rs PcmKernel::dense / apply:
      M[(s, ia), (t, jb)] = (L_s^T Q_sym L_t)[ia, jb]  over the spin-stacked space
  * ferric-tddft/src/tddft.rs solve_dense / matvec.rs apply_a, apply_pm:
      restricted A += c_J M, B += c_J M with c_J = coulomb_factor(spin)
      (2 singlet, 0 triplet); unrestricted.rs dense_matrices: A += M, B += M
  * the SCF side it must linearize, ferric-pcm/src/lib.rs pcm_step:
      v_k(D) = v_k^nuc - sum_mn D_mn L^k_mn,  q = Q_sym v,  E = q.v / 2,
      V_pcm(D) = -sum_k q_k L^k

Checked (claim P1, claim P2, claim P3, claim P4, claim P5):
  P1  (symbolic, 2 tesserae, 2 density coordinates, general non-symmetric Q)
      the Hessian of E(D) = v(D)^T Q v(D) / 2 is L^T Q_sym L, Q_sym the
      symmetric part; dE/dD = V_pcm with q = Q_sym v (the SCF operator).
      Negative control: L^T Q L (unsymmetrized) is not the Hessian.
  P2  (symbolic) spin blocks: the PCM term couples the total density, so in
      spin orbitals M_aa = M_ab = M_bb = L^T Q_sym L; the singlet
      combination M_aa + M_ab = 2 M (c_J = 2) and the triplet M_aa - M_ab = 0.
  P3  (symbolic) the IEF-PCM operators at eps = 1: f(1) = 0, so R = 0 and
      Q_sym = 0 (vacuum), for any S, D, A; f(eps) = (eps-1)/(eps+1).
  P4  Numerical, random closed-shell model (6 AO, 2 occ, 4 vir, 9 tesserae,
      random symmetric L^k, random S, D, areas):
      P4a the code's Q_sym equals the symmetrized charge of
          solver.rs::solve_pcm_charges (K q1 = R v, q2 = R^T K^-T v).
      P4b the derivative of the SCF's V_pcm(D) along the singlet transition
          density (both spins by C_occ X C_vir^T), projected on (ia), is
          c_J M x with the code's c_J = 2 (finite difference of an affine
          map, so exact up to rounding).
      P4c M enters A and B equally: (ia|Q|jb) = (ia|Q|bj) for symmetric L^k.
  P5  Numerical, unrestricted model (2 alpha, 1 beta occupied, different
      alpha and beta orbitals): the derivative of V_pcm(D_a + D_b) along the
      spin transition densities equals the code's two-spin block (cross-spin
      blocks included, no factor 2).

Mutations (each turns the script red):
  response_matrix without the symmetrization (Q_sym = K^-1 R) -> P4a fails
  coulomb_factor singlet 2 -> 1 in the PCM term -> P4b fails
  the triplet PCM factor 0 -> 2 -> P2 fails
  pcm_dense drops the cross-spin blocks -> P5 fails

Run: python3 scripts/tddft_pcm_sympy.py
"""

import sys

import numpy as np
import sympy as sp

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def maxabs(x):
    return float(np.max(np.abs(x))) if np.size(x) else 0.0


# ================================================================ code transcriptions


def response_matrix(k, r):
    """response.rs PcmContext::response_matrix."""
    q = np.linalg.solve(k, r)
    return 0.5 * (q + q.T)


def solve_pcm_charges(k, r, v):
    """solver.rs solve_pcm_charges (the SCF's symmetrized charges)."""
    q1 = np.linalg.solve(k, r @ v)
    q2 = r.T @ np.linalg.solve(k.T, v)
    return 0.5 * (q1 + q2)


def build_k_r(s, d, area, eps):
    """matrices.rs build_k_r."""
    f = (eps - 1.0) / (eps + 1.0)
    da = d * area[None, :]
    k = s - f / (2 * np.pi) * (da @ s)
    r = -f * (np.eye(len(area)) - da / (2 * np.pi))
    return k, r


def tessera_mo_potentials(lk, c_l, c_r):
    """response.rs tessera_mo_potentials: rows k, columns p * n_r + q."""
    return np.einsum("kmn,mp,nq->kpq", lk, c_l, c_r).reshape(lk.shape[0], -1)


def pcm_dense(ls, q):
    """pcm.rs PcmKernel::dense over the spin-stacked space."""
    return np.block([[li.T @ q @ lj for lj in ls] for li in ls])


def pcm_coulomb_factor(spin):
    """tddft.rs coulomb_factor as the PCM term uses it."""
    return 2.0 if spin == "singlet" else 0.0


def v_pcm(d, lk, v_nuc, q_sym):
    """lib.rs pcm_step: V_pcm(D) = -sum_k q_k L^k, q = Q_sym v(D)."""
    v = v_nuc - np.einsum("mn,kmn->k", d, lk)
    q = q_sym @ v
    return -np.einsum("k,kmn->mn", q, lk)


# ================================================================ P1-P3 symbolic


def part_p1_p3():
    q = sp.Matrix(2, 2, sp.symbols("q00 q01 q10 q11"))
    lm = sp.Matrix(2, 2, sp.symbols("l00 l01 l10 l11"))
    vn = sp.Matrix(sp.symbols("vn0 vn1"))
    d = sp.Matrix(sp.symbols("d0 d1"))
    v = vn - lm * d
    e = (v.T * q * v)[0, 0] / 2
    hess = sp.hessian(e, list(d))
    qs = (q + q.T) / 2
    check(
        "P1 Hessian of v^T Q v / 2 is L^T Q_sym L",
        sp.simplify(hess - lm.T * qs * lm) == sp.zeros(2, 2),
    )
    grad = sp.Matrix([sp.diff(e, x) for x in d])
    check(
        "P1 dE/dD = -L^T (Q_sym v), the SCF operator with q = Q_sym v",
        sp.simplify(grad + lm.T * (qs * v)) == sp.zeros(2, 1),
    )
    check(
        "P1 negative control: L^T Q L (unsymmetrized) is not the Hessian",
        sp.simplify(hess - lm.T * q * lm) != sp.zeros(2, 2),
    )

    # P2: spin blocks. The PCM energy depends on D_a + D_b only.
    m = sp.Symbol("M")
    m_aa = m_ab = m_bb = m
    singlet = m_aa + m_ab
    triplet = m_aa - m_ab
    check(
        "P2 singlet M_aa + M_ab = c_J M with c_J = coulomb_factor(singlet) = 2",
        sp.simplify(singlet - pcm_coulomb_factor("singlet") * m) == 0,
    )
    check(
        "P2 triplet M_aa - M_ab = c_J M with c_J = coulomb_factor(triplet) = 0",
        sp.simplify(triplet - pcm_coulomb_factor("triplet") * m) == 0,
    )
    check("P2 M_bb = M_aa", sp.simplify(m_bb - m_aa) == 0)

    eps = sp.Symbol("epsilon", positive=True)
    f = (eps - 1) / (eps + 1)
    s2, d2 = sp.Matrix(2, 2, sp.symbols("s0:4")), sp.Matrix(2, 2, sp.symbols("dd0:4"))
    a2 = sp.diag(*sp.symbols("a0 a1", positive=True))
    r = -f * (sp.eye(2) - d2 * a2 / (2 * sp.pi))
    check(
        "P3 R(eps = 1) = 0, so Q_sym = 0", sp.simplify(r.subs(eps, 1)) == sp.zeros(2, 2)
    )
    k = s2 - f / (2 * sp.pi) * d2 * a2 * s2
    check("P3 K(eps = 1) = S", sp.simplify(k.subs(eps, 1) - s2) == sp.zeros(2, 2))


# ================================================================ numerical models


def random_model(rng, nao, ntess):
    lk = rng.normal(size=(ntess, nao, nao))
    lk = 0.5 * (lk + lk.transpose(0, 2, 1))
    pts = rng.normal(size=(ntess, 3)) * 2.0
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(ntess)
    s = 1.0 / dist + np.diag(rng.uniform(2.0, 3.0, ntess))
    s = 0.5 * (s + s.T)
    d = 0.1 * rng.normal(size=(ntess, ntess))
    area = rng.uniform(0.2, 0.6, ntess)
    return lk, s, d, area, rng.normal(size=ntess)


def orthonormal(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q


def part_p4(rng):
    nao, nocc, ntess = 6, 2, 9
    lk, s, d, area, v_nuc = random_model(rng, nao, ntess)
    k, r = build_k_r(s, d, area, 78.4)
    q = response_matrix(k, r)
    v = rng.normal(size=ntess)
    check(
        "P4a Q_sym v = solve_pcm_charges(K, R, v)",
        maxabs(q @ v - solve_pcm_charges(k, r, v)) < 1e-12,
        f"{maxabs(q @ v - solve_pcm_charges(k, r, v)):.1e}",
    )
    c = orthonormal(rng, nao)
    co, cv = c[:, :nocc], c[:, nocc:]
    nvir = nao - nocc
    lov = tessera_mo_potentials(lk, co, cv)
    m = pcm_dense([lov], q)
    x = rng.normal(size=nocc * nvir)
    xm = x.reshape(nocc, nvir)
    # Singlet transition density of a closed shell: the A_aa + A_ab spin
    # combination moves both spins by dD_sigma = C_occ X C_vir^T, so the
    # total density by 2 dD_sigma. A's PCM term is C_occ^T dV_pcm C_vir.
    dd_total = 2.0 * (co @ xm @ cv.T)
    h = 1e-3
    dv = (v_pcm(h * dd_total, lk, v_nuc, q) - v_pcm(0 * dd_total, lk, v_nuc, q)) / h
    got = (co.T @ dv @ cv).reshape(-1)
    want = pcm_coulomb_factor("singlet") * (m @ x)
    check(
        "P4b dV_pcm/dD along the singlet transition density = c_J M x (c_J = 2)",
        maxabs(got - want) < 1e-8 * max(1.0, maxabs(want)),
        f"{maxabs(got - want):.1e}",
    )
    # B uses (ia|Q|bj): the same entry, L^k being symmetric.
    lvo = tessera_mo_potentials(lk, cv, co).reshape(ntess, nvir, nocc)
    lvo_as_ov = lvo.transpose(0, 2, 1).reshape(ntess, -1)
    check(
        "P4c (ia|Q|bj) = (ia|Q|jb): the PCM term enters A and B equally",
        maxabs(pcm_dense([lvo_as_ov], q) - m) < 1e-12,
    )
    check("P4 M is symmetric", maxabs(m - m.T) < 1e-12)


def part_p5(rng):
    nao, na, nb, ntess = 6, 2, 1, 9
    lk, s, d, area, v_nuc = random_model(rng, nao, ntess)
    k, r = build_k_r(s, d, area, 1.78)
    q = response_matrix(k, r)
    ca, cb = orthonormal(rng, nao), orthonormal(rng, nao)
    pairs = [(ca[:, :na], ca[:, na:]), (cb[:, :nb], cb[:, nb:])]
    ls = [tessera_mo_potentials(lk, co, cv) for co, cv in pairs]
    m = pcm_dense(ls, q)
    dims = [l.shape[1] for l in ls]
    x = rng.normal(size=sum(dims))
    xs = [x[: dims[0]], x[dims[0] :]]
    # One transition density per spin, C_occ X_sigma C_vir^T; the PCM term
    # sees their sum.
    dd = sum(co @ xi.reshape(co.shape[1], -1) @ cv.T for (co, cv), xi in zip(pairs, xs))
    h = 1e-3
    dv = (v_pcm(h * dd, lk, v_nuc, q) - v_pcm(0 * dd, lk, v_nuc, q)) / h
    got = np.concatenate([(co.T @ dv @ cv).reshape(-1) for co, cv in pairs])
    want = m @ x
    check(
        "P5 dV_pcm/dD along the spin transition densities = the two-spin block",
        maxabs(got - want) < 1e-8 * max(1.0, maxabs(want)),
        f"{maxabs(got - want):.1e}",
    )
    cross = m[: dims[0], dims[0] :]
    check("P5 the cross-spin block is nonzero", maxabs(cross) > 1e-3)


def main():
    rng = np.random.default_rng(20261127)
    part_p1_p3()
    part_p4(rng)
    part_p5(rng)
    print(f"{len(FAILS)} failed: {FAILS}" if FAILS else "all identities hold")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
