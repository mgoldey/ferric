#!/usr/bin/env python3
"""Closed-shell CC2: the RI working equations against a determinant brute force.

Theory: `book/src/16-coupled-cluster/12-cc2.md#cc2-equations`. Every check prints
"ok" or "FAIL [label]"; the script exits nonzero on any failure.

Model. Five spatial orbitals (two occupied, three virtual), a random symmetric
factor B with (pq|rs) = sum_P B^P_pq B^P_rs, and a one-electron h chosen so that
the Fock matrix of the reference is diag(eps): the canonical Hartree-Fock case
ferric-cc/src/cc2.rs assumes.

Independent route. H, T1 and T2 are matrices on the 210 four-electron
determinants, built by applying creation and annihilation operators to bit
strings. CC2 is then its definition, with no diagram or spin adaptation:
  0 = <S| Hhat + [Hhat, T2] |0>,   0 = <D| Hhat + [F, T2] |0>,
  Hhat = e^{-T1} H e^{T1},         E = <0| Hhat + [Hhat, T2] |0> - E_ref.

Checks (labels in brackets are printed and cited by the book):
  [t1-transform]   Hhat equals the Hamiltonian whose integrals carry
                   X_a = a - sum_k t_k^a k on creation and
                   Y_i = i + sum_c t_i^c c on annihilation indices.
  [transform-nilpotent] (sympy) for one occupied and one virtual orbital
                   X^T Y = 1: the two transformations are each other's inverse,
                   so orthonormality is kept at any t1.
  [doubles]        at a random t1, t_ij^ab = (ai|bj)^ / (e_i + e_j - e_a - e_b)
                   solves the doubles equation.
  [singles]        at that t1 the residual of cc2.rs::Factors::evaluate
                   (transcribed from the B factors) is <S|...|0>.
  [energy]         at that t1 its energy is <0|...|0> - E_ref.
  [blocks]         doubles formed one occupied orbital at a time give the same
                   residual and energy as all at once.
  [mp2-limit]      at t1 = 0 the energy is the closed-shell MP2 energy.
  [solution]       the iteration t <- rest / (e_i - e_a), with 0.3 of the old t
                   mixed in (cc2.rs extrapolates with DIIS instead; without
                   either it oscillates on this strongly coupled model),
                   converges to a t1 at which both determinant equations hold.

Mutations (each turns the script red with the marker given):
  - the 2 of u = 2 t - t(swap) replaced by 1   (marker "FAIL [singles]");
  - the sign of the hole term S replaced        (marker "FAIL [singles]");
  - the 2 of the singles energy replaced by 1   (marker "FAIL [energy]");
  - the dressing of the occupied index dropped  (marker "FAIL [doubles]").
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILED = []


def check(ok, label, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} [{label}] {detail}")
    if not ok:
        FAILED.append(label)


# ------------------------------------------------------------------ the model
NO, NV = 2, 3
N = NO + NV
NSO = 2 * N
O, V = slice(0, NO), slice(NO, N)
rng = np.random.default_rng(20261231)
B = rng.normal(scale=0.2, size=(8, N, N))
B = 0.5 * (B + B.transpose(0, 2, 1))
EPS = np.array([-1.1, -0.75, 0.3, 0.55, 0.95])
EO, EV = EPS[:NO], EPS[NO:]
ERI = np.einsum("Ppq,Prs->pqrs", B, B)
H = np.diag(EPS) - (
    2.0 * np.einsum("pqkk->pq", ERI[:, :, O, O])
    - np.einsum("pkkq->pq", ERI[:, O, O, :])
)
B_OV, B_OO, B_VV = B[:, O, V], B[:, O, O], B[:, V, V]
D2 = (
    EO[:, None, None, None]
    - EV[None, :, None, None]
    + EO[None, None, :, None]
    - EV[None, None, None, :]
)

# ------------------------------------------------- determinants as bit strings
DETS = [sum(1 << p for p in occ) for occ in itertools.combinations(range(NSO), 2 * NO)]
INDEX = {d: k for k, d in enumerate(DETS)}
REF = INDEX[(1 << 2 * NO) - 1]


def act(det, p, create):
    if bool(det >> p & 1) == create:
        return None, 0.0
    sign = -1.0 if bin(det & ((1 << p) - 1)).count("1") % 2 else 1.0
    return det ^ (1 << p), sign


def excitation(p, q):
    """The matrix of a+_p a_q in spin orbitals."""
    m = np.zeros((len(DETS), len(DETS)))
    for col, det in enumerate(DETS):
        mid, s = act(det, q, False)
        if mid is None:
            continue
        out, s2 = act(mid, p, True)
        if out is not None:
            m[INDEX[out], col] = s * s2
    return m


# E_pq = a+_pa a_qa + a+_pb a_qb, the spin-free generators.
E = {
    (p, q): excitation(2 * p, 2 * q) + excitation(2 * p + 1, 2 * q + 1)
    for p in range(N)
    for q in range(N)
}


def hamiltonian(h, g):
    """sum h_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr E_ps)."""
    m = sum(h[p, q] * E[p, q] for p in range(N) for q in range(N))
    for p, q, r, s in itertools.product(range(N), repeat=4):
        m = m + 0.5 * g[p, q, r, s] * (E[p, q] @ E[r, s])
        if q == r:
            m = m - 0.5 * g[p, q, r, s] * E[p, s]
    return m


HAM = hamiltonian(H, ERI)
FOCK = sum(EPS[p] * E[p, p] for p in range(N))
E_REF = HAM[REF, REF]


def singles_operator(t1):
    return sum(t1[i, a] * E[NO + a, i] for i in range(NO) for a in range(NV))


def doubles_operator(t2):
    m = np.zeros_like(HAM)
    for i, a, j, b in itertools.product(range(NO), range(NV), range(NO), range(NV)):
        m += 0.5 * t2[i, a, j, b] * (E[NO + a, i] @ E[NO + b, j])
    return m


def dressed_hamiltonian(t1):
    """e^{-T1} H e^{T1}; T1 is nilpotent with T1^5 = 0 on four electrons."""
    t = singles_operator(t1)
    out, term = HAM.copy(), HAM
    for n in range(1, 9):
        term = (term @ t - t @ term) / n
        out = out + term
    return out


def cc2_projections(t1, t2):
    """(<S|...|0> as [i, a], <D|...|0> as [i, a, j, b], energy)."""
    hhat, tt = dressed_hamiltonian(t1), doubles_operator(t2)
    one = (hhat + hhat @ tt - tt @ hhat)[:, REF]
    two = (hhat + FOCK @ tt - tt @ FOCK)[:, REF]
    singles = np.zeros((NO, NV))
    doubles = np.zeros((NO, NV, NO, NV))
    for i, a in itertools.product(range(NO), range(NV)):
        up = excitation(2 * (NO + a), 2 * i)[:, REF]
        singles[i, a] = up @ one
        for j, b in itertools.product(range(NO), range(NV)):
            both = excitation(2 * (NO + b) + 1, 2 * j + 1) @ up
            doubles[i, a, j, b] = both @ two
    return singles, doubles, one[REF] - E_REF


# ----------------------------------- transcription of cc2.rs::Factors::evaluate
def dressed_factor(t1):
    m = np.einsum("Pkc,kc->P", B_OV, t1)
    big_m = np.einsum("Pkc,ic->Pki", B_OV, t1)
    s = np.einsum("Pac,ic->Pia", B_VV, t1)
    s = s - np.einsum("Pli,la->Pia", big_m, t1)
    b_ai = B_OV + s
    b_ai = b_ai - np.einsum("Pki,ka->Pia", B_OO, t1)
    return m, big_m, s, b_ai


def doubles(b_ai, rows=slice(None)):
    t = np.einsum("Pia,Pjb->iajb", b_ai[:, rows], b_ai) / D2[rows]
    return t, 2.0 * t - t.transpose(0, 3, 2, 1)


def evaluate(t1, block=NO):
    m, big_m, s, b_ai = dressed_factor(t1)
    b_ki = B_OO + big_m
    f_kc = 2.0 * np.einsum("Pkc,P->kc", B_OV, m)
    f_kc -= np.einsum("Pkl,Plc->kc", big_m, B_OV)
    y, rest = np.zeros_like(b_ai), np.zeros((NO, NV))
    for i0 in range(0, NO, block):
        rows = slice(i0, i0 + block)
        _, u = doubles(b_ai, rows)
        y[:, rows] = np.einsum("iajb,Pjb->Pia", u, B_OV)
        rest[rows] = np.einsum("iajb,jb->ia", u, f_kc)
    rest += 2.0 * np.einsum("Pia,P->ia", b_ai, m)
    rest -= np.einsum("Pki,Pka->ia", b_ki, s)
    rest += np.einsum("Pic,Pac->ia", y, B_VV)
    rest -= np.einsum("ik,ka->ia", np.einsum("Pic,Pkc->ik", y, B_OV), t1)
    rest -= np.einsum("Pki,Pka->ia", b_ki, y)
    energy = np.vdot(y, B_OV)
    energy += 2.0 * (m @ m)
    energy -= np.einsum("Pki,Pik->", big_m, big_m)
    return rest, energy


GAP = EV[None, :] - EO[:, None]


# ---------------------------------------------------------------------- checks
def main():
    t1 = rng.normal(scale=0.08, size=(NO, NV))
    x, y = np.eye(N), np.eye(N)
    x[O, V] = -t1
    y[V, O] = t1.T
    g = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ERI, x, y, x, y, optimize=True)
    err = np.abs(hamiltonian(x.T @ H @ y, g) - dressed_hamiltonian(t1)).max()
    check(err < 1e-12, "t1-transform", f"largest element difference {err:.1e}")

    t = sp.Symbol("t", real=True)
    product = sp.Matrix([[1, -t], [0, 1]]).T * sp.Matrix([[1, 0], [t, 1]])
    # (X^T)_{pq} (Y)_{qr}: X^T = [[1, 0], [-t, 1]], Y = [[1, 0], [t, 1]].
    check(sp.simplify(product - sp.eye(2)) == sp.zeros(2), "transform-nilpotent")

    t2, _ = doubles(dressed_factor(t1)[3])
    singles, residual2, energy = cc2_projections(t1, t2)
    err = np.abs(residual2).max()
    check(err < 1e-12, "doubles", f"largest doubles residual {err:.1e}")

    rest, e_code = evaluate(t1)
    err = np.abs(rest + GAP * t1 - singles).max()
    size = np.abs(singles).max()
    check(err < 1e-12 < size, "singles", f"difference {err:.1e} of {size:.1e}")
    check(abs(e_code - energy) < 1e-12, "energy", f"difference {e_code - energy:.1e}")

    rest1, e1 = evaluate(t1, block=1)
    err = max(np.abs(rest1 - rest).max(), abs(e1 - e_code))
    check(err < 1e-14, "blocks", f"difference {err:.1e}")

    ovov = ERI[O, V, O, V]
    mp2 = np.sum(ovov / D2 * (2.0 * ovov - ovov.transpose(0, 3, 2, 1)))
    err = abs(evaluate(np.zeros_like(t1))[1] - mp2)
    check(err < 1e-14, "mp2-limit", f"difference {err:.1e} of {mp2:.4f}")

    t1 = np.zeros_like(t1)
    for _ in range(200):
        t1 = 0.3 * t1 - 0.7 * evaluate(t1)[0] / GAP
    t2, _ = doubles(dressed_factor(t1)[3])
    singles, residual2, energy = cc2_projections(t1, t2)
    err = max(np.abs(singles).max(), np.abs(residual2).max())
    err = max(err, abs(evaluate(t1)[1] - energy))
    ok = err < 1e-12 and np.abs(t1).max() > 1e-4
    check(ok, "solution", f"residual {err:.1e}, largest t1 {np.abs(t1).max():.1e}")


main()
if FAILED:
    print(f"{len(FAILED)} check(s) failed: {', '.join(FAILED)}")
    sys.exit(1)
print("all checks passed")
