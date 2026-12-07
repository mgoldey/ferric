#!/usr/bin/env python3
"""Strict ADC(2) singlets: the closed-shell product against a spin-orbital brute force.

Theory: `book/src/16-coupled-cluster/10-adc2.md#adc2-equations`,
`book/src/16-coupled-cluster/10-adc2.md#adc2-folding`. Every check prints
"ok" or "FAIL [label]"; the script exits nonzero on any failure.

Model. Five spatial orbitals (two occupied, three virtual), ten spin orbitals
interleaved as in ferric (2p = alpha, 2p + 1 = beta), a random real
8-fold-symmetric (pq|rs) = sum_P B^P_pq B^P_rs, and a one-electron h chosen so
that the Fock matrix of the reference is diag(eps): a canonical Hartree-Fock
stationary point, the case ferric-cc/src/adc2.rs assumes.

Independent route. The Hamiltonian, the MP1 doubles operator T and the
determinants are built on the 210 four-electron determinants of the model by
applying creation and annihilation operators to bit strings (no diagram,
intermediate or spin adaptation). The spin-orbital strict ADC(2) matrix is
then assembled from its definition in the form of Hattig (Adv. Quantum Chem.
50, 37 (2005)): the singles block is the symmetrized CC Jacobian
1/2 (A + A^T), A_mu,nu = <mu| e^{-T} H e^{T} |nu> - E_MP2 delta_mu,nu at
t1 = 0 and t2 = MP1; the singles-doubles block is <S|H|D>; the doubles block is
the orbital-energy difference.

Checks (labels in brackets are printed and cited by the book):
  [mp2-energy]          sum Theta (ia|jb) of adc2.rs::Adc2Operator::new equals
                        1/4 <ij||ab> t_ij^ab and <0|e^{-T}He^{T}|0> - E_ref.
  [cis-limit]           at Theta = 0 the closed-shell M11 is
                        delta (eps_a - eps_i) + 2 (ia|jb) - (ij|ab) and equals
                        the spin-orbital <S|H|S> - E_ref on singlet vectors.
  [m11-jacobian]        the closed-shell M11 of adc2.rs::Adc2Operator::m11
                        (transcribed in numpy: CIS, Theta K' + K' Theta and
                        the Xi, Upsilon diagonal blocks) maps a singlet vector
                        as the spin-orbital 1/2 (A + A^T) does:
                        M_so U = U M11, U the singlet expansion.
  [m11-symmetric]       M11 is symmetric.
  [spin-orbital-spectrum] the singlet roots of the closed-shell matrix
                        [[M11, M21^T G^1/2], [G^1/2 M21, D]] with the M21 of
                        adc2.rs::Adc2Operator::folded and G = 1 - 1/2 P_ab
                        are eigenvalues of the spin-orbital ADC(2) matrix, and
                        that matrix has no other singlet root below them.
  [folded-newton]       Newton on theta_n(omega) - omega with
                        theta' = -<y, G y> (the iteration of
                        adc2.rs::adc2_singlets) converges to the dense roots,
                        and 1/(1 - theta') is the dense singles weight.
  [g-metric]            (sympy) on the (ab, ba) pair G has eigenvalues 1/2
                        and 3/2, so <y, G y> > 0, theta' < 0 and the Newton
                        denominator 1 - theta' exceeds 1.
  [theta-derivative]    (sympy) for one single and an (ab, ba) doubles pair,
                        d/d omega of M_eff(omega) is -<y, G y>, and the
                        unfolded matrix has the eigenvector (x, G^1/2 y), so
                        its singles weight is 1/(1 + <y, G y>) = 1/(1 - theta')
                        (checked numerically in [folded-newton]).
  [negative-controls]   each deliberately wrong variant fails its check.

Mutations (each turns the script red with the marker given):
  - the -1/2 of Xi replaced by -1 (marker "FAIL [m11-jacobian]");
  - the 1/2 of the K' exchange term replaced by 1
    (marker "FAIL [m11-jacobian]");
  - the 1/2 of G = 1 - 1/2 P_ab replaced by 1
    (marker "FAIL [spin-orbital-spectrum]");
  - the (i<->j, a<->b) half of the M21 product dropped
    (marker "FAIL [spin-orbital-spectrum]").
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
NSP = NO + NV
NO2, NV2 = 2 * NO, 2 * NV
NSO = 2 * NSP
OC = slice(0, NO2)
VI = slice(NO2, NSO)
rng = np.random.default_rng(20261207)

NAUX = 8
B = rng.normal(scale=0.2, size=(NAUX, NSP, NSP))
B = 0.5 * (B + B.transpose(0, 2, 1))
ERI = np.einsum("Ppq,Prs->pqrs", B, B)  # chemist (pq|rs)
EPS = np.array([-1.1, -0.75, 0.3, 0.55, 0.95])
EO, EV = EPS[:NO], EPS[NO:]
# h such that f_pq = h_pq + sum_k [2 (pq|kk) - (pk|kq)] = eps_p delta_pq.
HSP = np.diag(EPS) - (
    2.0 * np.einsum("pqkk->pq", ERI[:, :, :NO, :NO])
    - np.einsum("pkkq->pq", ERI[:, :NO, :NO, :])
)

spin = np.arange(NSO) % 2
spat = np.arange(NSO) // 2
same = spin[:, None] == spin[None, :]
H1 = HSP[np.ix_(spat, spat)] * same
PH = ERI[np.ix_(spat, spat, spat, spat)].transpose(0, 2, 1, 3)
PH = PH * same[:, None, :, None] * same[None, :, None, :]
VA = PH - PH.transpose(0, 1, 3, 2)  # <PQ||RS>
EOS, EVS = EPS[spat[:NO2]], EPS[spat[NO2:]]
D2SO = (
    EOS[:, None, None, None]
    + EOS[None, :, None, None]
    - EVS[None, None, :, None]
    - EVS[None, None, None, :]
)
T2SO = VA[OC, OC, VI, VI] / D2SO  # MP1 amplitudes t_ij^ab

# ----------------------------------------- determinants as bit strings, N = 4
DETS = [sum(1 << p for p in occ) for occ in itertools.combinations(range(NSO), NO2)]
INDEX = {d: k for k, d in enumerate(DETS)}
NDET = len(DETS)
REF_DET = (1 << NO2) - 1


def annihilate(det, p):
    if not det >> p & 1:
        return None, 0.0
    sign = -1.0 if bin(det & ((1 << p) - 1)).count("1") % 2 else 1.0
    return det ^ (1 << p), sign


def create(det, p):
    if det >> p & 1:
        return None, 0.0
    sign = -1.0 if bin(det & ((1 << p) - 1)).count("1") % 2 else 1.0
    return det | (1 << p), sign


def apply_string(det, ops):
    """ops applied right to left: [(p, True=create / False=annihilate), ...]."""
    sign = 1.0
    for p, is_create in reversed(ops):
        det, s = (create if is_create else annihilate)(det, p)
        if det is None:
            return None, 0.0
        sign *= s
    return det, sign


def operator_matrix(terms):
    """Dense matrix of sum coef * ops on the four-electron determinants."""
    m = np.zeros((NDET, NDET))
    for col, det in enumerate(DETS):
        for coef, ops in terms:
            out, s = apply_string(det, ops)
            if out is not None:
                m[INDEX[out], col] += coef * s
    return m


ham_terms = [
    (H1[p, q], [(p, True), (q, False)])
    for p, q in itertools.product(range(NSO), repeat=2)
    if abs(H1[p, q]) > 0
]
ham_terms += [
    (VA[p, q, r, s], [(p, True), (q, True), (s, False), (r, False)])
    for p, q in itertools.combinations(range(NSO), 2)
    for r, s in itertools.combinations(range(NSO), 2)
    if abs(VA[p, q, r, s]) > 0
]
HAM = operator_matrix(ham_terms)
T2OP = operator_matrix(
    [
        (
            T2SO[i, j, a, b],
            [(NO2 + a, True), (NO2 + b, True), (j, False), (i, False)],
        )
        for i, j in itertools.combinations(range(NO2), 2)
        for a, b in itertools.combinations(range(NV2), 2)
    ]
)


def expm_nilpotent(t, sign=1.0):
    out, term = np.eye(NDET), np.eye(NDET)
    for k in range(1, NO2 + 1):
        term = sign * (t @ term) / k
        out = out + term
    return out


HBAR = expm_nilpotent(T2OP, -1.0) @ HAM @ expm_nilpotent(T2OP)
E_REF = HAM[INDEX[REF_DET], INDEX[REF_DET]]
SINGLES = [(i, a) for i in range(NO2) for a in range(NV2)]
DOUBLES = [
    (i, j, a, b)
    for i, j in itertools.combinations(range(NO2), 2)
    for a, b in itertools.combinations(range(NV2), 2)
]


def det_index(holes, parts):
    """Index and sign of a+_parts ... a_holes |ref> (operators as in T)."""
    ops = [(NO2 + a, True) for a in parts] + [(i, False) for i in reversed(holes)]
    out, s = apply_string(REF_DET, ops)
    return INDEX[out], s


S_IDX = [det_index([i], [a]) for i, a in SINGLES]
D_IDX = [det_index([i, j], [a, b]) for i, j, a, b in DOUBLES]


def block(mat, rows, cols):
    return np.array([[sr * sc * mat[r, c] for c, sc in cols] for r, sr in rows])


# --------------------------------------- ferric's closed-shell working equations
BOV = B[:, :NO, NO:]
BOO = B[:, :NO, :NO]
BVV = B[:, NO:, NO:]
VCS = np.einsum("Pia,Pjb->ijab", BOV, BOV)  # (ia|jb)
D2CS = (
    EO[:, None, None, None]
    + EO[None, :, None, None]
    - EV[None, None, :, None]
    - EV[None, None, None, :]
)
TCS = VCS / D2CS
THETA = 2.0 * TCS - TCS.transpose(0, 1, 3, 2)  # theta_of


def k_prime(x, exchange=0.5):
    """(J x, K' x), K'_{ia,jb} = (ia|jb) - 1/2 (ib|ja) (Adc2Operator::k_prime)."""
    g = np.einsum("Pjb,jb->P", BOV, x)
    j = np.einsum("Pia,P->ia", BOV, g)
    r = np.einsum("Pib,jb->Pij", BOV, x)
    k = np.einsum("Pij,Pja->ia", r, BOV)
    return j, j - exchange * k


def adc2_m11(x, theta=THETA, xi_scale=-0.5):
    """Adc2Operator::m11 (with Xi and Upsilon built as in Adc2Operator::new)."""
    xi = xi_scale * np.einsum("ikab,jkab->ij", theta, VCS)
    ups = -0.5 * np.einsum("ijbc,ijac->ab", theta, VCS)
    x_oo, x_vv = xi + xi.T, ups + ups.T
    out = (EV[None, :] - EO[:, None]) * x
    j, kp = k_prime(x)
    q = np.einsum("Pab,jb->Pja", BVV, x)
    out = out + 2.0 * j - np.einsum("Pij,Pja->ia", BOO, q)
    out = out + np.einsum("ijab,jb->ia", theta, kp)
    _, kps = k_prime(np.einsum("ijab,jb->ia", theta, x))
    out = out + kps
    out = out + np.einsum("ij,ja->ia", x_oo, x) + np.einsum("ib,ba->ia", x, x_vv)
    return out


def adc2_m21(x, both_halves=True):
    """u = M21 x of Adc2Operator::folded."""
    h = np.einsum("ic,Pca->Pia", x, BVV) - np.einsum("Pik,ka->Pia", BOO, x)
    half = np.einsum("Pia,Pjb->ijab", h, BOV)
    return half + half.transpose(1, 0, 3, 2) if both_halves else half


G_PAB = 0.5  # G = 1 - G_PAB P_ab


def g_metric(y, g_pab=G_PAB):
    """(G y)_ijab = y_ijab - 1/2 y_ijba."""
    return y - g_pab * y.transpose(0, 1, 3, 2)


def matrix_of(f, shape_in):
    n = int(np.prod(shape_in))
    cols = []
    for k in range(n):
        e = np.zeros(n)
        e[k] = 1.0
        cols.append(np.asarray(f(e.reshape(shape_in))).ravel())
    return np.array(cols).T


def singlet_expansion():
    """U[(i_so, a_so), (i, a)] = 1 when both spins of i -> a."""
    u = np.zeros((NO2 * NV2, NO * NV))
    for k, (i, a) in enumerate(SINGLES):
        if spin[i] == spin[NO2 + a]:
            u[k, spat[i] * NV + (spat[NO2 + a] - NO)] = 1.0
    return u


def closed_shell_dense(m11, m21, g_pab=G_PAB):
    """[[M11, M21^T G^1/2], [G^1/2 M21, D]] on the full ijab doubles space."""
    gmat = matrix_of(lambda y: g_metric(y, g_pab), (NO, NO, NV, NV))
    w, v = np.linalg.eigh(gmat)
    ghalf = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T
    c = ghalf @ m21
    top = np.hstack([m11, c.T])
    bottom = np.hstack([c, np.diag(D2CS.ravel() * -1.0)])
    return np.vstack([top, bottom])


# -------------------------------------------------------------------- claims
def claim_mp2_energy():
    e_cs = float(np.sum(THETA * VCS))
    e_so = 0.25 * float(np.sum(VA[OC, OC, VI, VI] * T2SO))
    r = INDEX[REF_DET]
    e_bf = HBAR[r, r] - E_REF
    check(
        abs(e_cs - e_so) < 1e-12 and abs(e_cs - e_bf) < 1e-12,
        "mp2-energy",
        f"closed shell {e_cs:.12f}, spin orbital {e_so:.12f}, brute force {e_bf:.12f}",
    )
    return e_bf


def claim_cis_limit(u):
    m_cs = matrix_of(lambda x: adc2_m11(x, theta=np.zeros_like(THETA)), (NO, NV))
    cis = np.diag((EV[None, :] - EO[:, None]).ravel()) + (
        2.0 * VCS.transpose(0, 2, 1, 3) - np.einsum("Pij,Pab->iajb", BOO, BVV)
    ).reshape(NO * NV, NO * NV)
    a_so = block(HAM, S_IDX, S_IDX) - E_REF * np.eye(len(SINGLES))
    err1 = np.abs(m_cs - cis).max()
    err2 = np.abs(a_so @ u - u @ m_cs).max()
    check(err1 < 1e-12 and err2 < 1e-12, "cis-limit", f"{err1:.1e}, {err2:.1e}")


def m11_against_jacobian(u, e_mp2, **kw):
    m_cs = matrix_of(lambda x: adc2_m11(x, **kw), (NO, NV))
    a_so = block(HBAR, S_IDX, S_IDX) - (E_REF + e_mp2) * np.eye(len(SINGLES))
    m_so = 0.5 * (a_so + a_so.T)
    return m_cs, m_so, np.abs(m_so @ u - u @ m_cs).max(), np.abs(a_so - a_so.T).max()


def claim_m11(u, e_mp2):
    m_cs, m_so, err, asym = m11_against_jacobian(u, e_mp2)
    check(
        err < 1e-12 and asym > 1e-4,
        "m11-jacobian",
        f"|M_so U - U M11| = {err:.1e} (A itself asymmetric by {asym:.1e})",
    )
    check(np.abs(m_cs - m_cs.T).max() < 1e-13, "m11-symmetric")
    return m_cs, m_so


def spin_orbital_adc2(m_so):
    h_sd = block(HAM, S_IDX, D_IDX)
    d = np.array([-D2SO[i, j, a, b] for i, j, a, b in DOUBLES])
    return np.block([[m_so, h_sd], [h_sd.T, np.diag(d)]])


def compare_spectra(m11, m21, g_pab, m_so, tol=1e-10):
    dense = closed_shell_dense(m11, m21, g_pab)
    w_cs = np.linalg.eigvalsh(dense)
    floor = -D2CS.max()  # lowest doubles energy
    roots = w_cs[w_cs < floor - 1e-3]
    w_so, v_so = np.linalg.eigh(spin_orbital_adc2(m_so))
    u = singlet_expansion()
    p_singlet = u @ np.linalg.pinv(u)  # projector onto singlet singles
    ns = NO2 * NV2
    singlet = [
        k
        for k in range(len(w_so))
        if w_so[k] < floor - 1e-3
        and np.linalg.norm(v_so[:ns, k]) > 1e-6
        and np.linalg.norm(p_singlet @ v_so[:ns, k] - v_so[:ns, k]) < 1e-8
    ]
    w_singlet = w_so[singlet]
    if len(w_singlet) != len(roots):
        return np.inf, roots, w_singlet
    return np.abs(np.sort(w_singlet) - roots).max(), roots, w_singlet


def claim_spectrum(m_cs, m_so):
    m21 = matrix_of(adc2_m21, (NO, NV))
    err, roots, _ = compare_spectra(m_cs, m21, G_PAB, m_so)
    ok = err < 1e-10 and len(roots) >= 3
    check(
        ok, "spin-orbital-spectrum", f"{len(roots)} singlet roots, max |d| = {err:.1e}"
    )
    return ok, roots, m21


def claim_folded_newton(m_cs, m21, roots):
    """Newton on theta_n(omega) - omega as adc2_singlets does (dense inner eig)."""
    gmat = matrix_of(g_metric, (NO, NO, NV, NV))
    dvec = -D2CS.ravel()  # D_ijab = eps_a + eps_b - eps_i - eps_j
    dense = closed_shell_dense(m_cs, m21)
    w_d, v_d = np.linalg.eigh(dense)
    worst, worst_w = 0.0, 0.0
    for n, target in enumerate(roots):
        omega = np.linalg.eigvalsh(m_cs)[n]
        for _ in range(50):
            inv = 1.0 / (omega - dvec)
            m_eff = m_cs + m21.T @ (gmat * inv[None, :]) @ m21
            th, xv = np.linalg.eigh(m_eff)
            x = xv[:, n]
            y = inv * (m21 @ x)
            dth = -float(y @ gmat @ y)
            step = (th[n] - omega) / (1.0 - dth)
            omega += step
            if abs(step) < 1e-13:
                break
        k = int(np.argmin(np.abs(w_d - omega)))
        weight_dense = float(np.sum(v_d[: NO * NV, k] ** 2))
        worst = max(worst, abs(omega - target))
        worst_w = max(worst_w, abs(1.0 / (1.0 - dth) - weight_dense))
    check(
        worst < 1e-11 and worst_w < 1e-9,
        "folded-newton",
        f"max |omega - dense| = {worst:.1e}, max |weight - dense| = {worst_w:.1e}",
    )


def claim_g_metric():
    g = sp.Matrix([[1, -sp.Rational(1, 2)], [-sp.Rational(1, 2), 1]])
    ev = sorted(g.eigenvals().keys())
    check(ev == [sp.Rational(1, 2), sp.Rational(3, 2)], "g-metric", f"eigenvalues {ev}")


def claim_theta_derivative():
    w, m, d, c1, c2 = sp.symbols("omega m d c1 c2", real=True)
    g = sp.Matrix([[1, -sp.Rational(1, 2)], [-sp.Rational(1, 2), 1]])
    c = sp.Matrix([c1, c2])  # M21 x for unit x: the (ab, ba) doubles pair
    m_eff = m + (c.T * g * c)[0, 0] / (w - d)
    y = c / (w - d)
    ygy = (y.T * g * y)[0, 0]
    ok1 = sp.simplify(sp.diff(m_eff, w) + ygy) == 0
    # The unfolded matrix [[m, c^T G^1/2], [G^1/2 c, d]] has, at a root omega of
    # omega = M_eff(omega), the eigenvector (1, G^1/2 y): its lower rows read
    # G^1/2 c + d G^1/2 y = omega G^1/2 y, i.e. y = c / (omega - d).
    lower = g * c + d * (g * y) - w * (g * y)
    ok2 = all(sp.simplify(e) == 0 for e in lower)
    check(
        ok1 and ok2,
        "theta-derivative",
        "dM_eff/domega = -<y,Gy>; eigenvector (1, G^1/2 y), weight 1/(1 + <y,Gy>)",
    )


def claim_negative_controls(u, e_mp2, m_cs, m_so):
    bad = []
    _, _, err, _ = m11_against_jacobian(u, e_mp2, xi_scale=-1.0)
    bad.append(("Xi with -1", err > 1e-6))
    m21_bad = matrix_of(lambda x: adc2_m21(x, both_halves=False), (NO, NV))
    err, _, _ = compare_spectra(m_cs, m21_bad, 0.5, m_so)
    bad.append(("half of M21", err > 1e-6))
    m21 = matrix_of(adc2_m21, (NO, NV))
    err, _, _ = compare_spectra(m_cs, m21, 1.0, m_so)
    bad.append(("G = 1 - P_ab", err > 1e-6))
    check(all(ok for _, ok in bad), "negative-controls", ", ".join(n for n, _ in bad))


def main():
    print("strict ADC(2) singlets, five-orbital model")
    u = singlet_expansion()
    e_mp2 = claim_mp2_energy()
    claim_cis_limit(u)
    m_cs, m_so = claim_m11(u, e_mp2)
    ok, roots, m21 = claim_spectrum(m_cs, m_so)
    if ok:
        claim_folded_newton(m_cs, m21, roots)
    claim_g_metric()
    claim_theta_derivative()
    claim_negative_controls(u, e_mp2, m_cs, m_so)
    if FAILED:
        print(f"FAILED: {sorted(set(FAILED))}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
