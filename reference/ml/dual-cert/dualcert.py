"""Lagrangian dual of the DQG variational-2RDM SDP, as a certified lower-bound function.

Spin-orbital formulation, real orbitals.  See README.md for the derivation.

    Gamma[p,q,r,s] = <a+_p a+_q a_s a_r>      (antisymmetric in pq and in rs)
    D = geminal matrix of Gamma (p<q, r<s), PSD, block-diagonal in Sz
    gamma[p,r] = <a+_p a_r> = sum_k Gamma[p,k,r,k] / (N-1)
    Q[pq,rs]   = <a_p a_q a+_s a+_r>   (two-hole)         PSD
    G[pq,rs]   = <a+_p a_q a+_s a_r>   (particle-hole)    PSD

For ANY PSD Y_Q, Y_G (block structure optional):

    E_FCI >= E_core - tr Y_Q + sum_b tau_b * lambda_min( M_b(Y) )

with M = K - A_Q^*(Y_Q) - A_G^*(Y_G), b ranging over the Sz blocks of the geminal space
(aa, bb, ab) whose traces tau_b = N_b(N_b-1)/2, N_a N_b are fixed by the sector.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


# --------------------------------------------------------------------------------------
# Hamiltonian in spin orbitals
# --------------------------------------------------------------------------------------
def spin_orbital_hamiltonian(h, eri):
    """h[p,q] spatial, eri[p,q,r,s]=(pq|rs) chemist.  Returns h_so (n,n), V[p,q,r,s]=<pq||rs>.

    Spin-orbital order: all alpha (0..r-1), then all beta (r..2r-1)."""
    r = h.shape[0]
    n = 2 * r
    h_so = np.zeros((n, n))
    h_so[:r, :r] = h
    h_so[r:, r:] = h
    # physicist <pq|rs> = (pr|qs) * delta(sp,sr) delta(sq,ss)
    phys = np.einsum("prqs->pqrs", eri)
    W = np.zeros((n, n, n, n))
    for sp in (0, 1):
        for sq in (0, 1):
            W[
                sp * r : (sp + 1) * r,
                sq * r : (sq + 1) * r,
                sp * r : (sp + 1) * r,
                sq * r : (sq + 1) * r,
            ] = phys
    V = W - W.transpose(0, 1, 3, 2)
    return h_so, V


@dataclass
class Space:
    """Index bookkeeping for n spin orbitals (first n/2 alpha), N_a, N_b electrons."""

    n: int
    na: int
    nb: int

    def __post_init__(self):
        n = self.n
        self.r = n // 2
        self.N = self.na + self.nb
        spin = np.array([0] * self.r + [1] * self.r)
        self.spin = spin
        self.pairs = list(combinations(range(n), 2))
        self.ng = len(self.pairs)
        gi = np.zeros((n, n), dtype=int)
        sg = np.zeros((n, n))
        for k, (p, q) in enumerate(self.pairs):
            gi[p, q] = gi[q, p] = k
            sg[p, q] = 1.0
            sg[q, p] = -1.0
        self.gi, self.sg = gi, sg
        self.pp = np.array([p for p, q in self.pairs])
        self.pq = np.array([q for p, q in self.pairs])
        # geminal Sz blocks: 0 = aa, 1 = ab, 2 = bb  (p<q so ab means p alpha, q beta)
        tot = spin[self.pp] + spin[self.pq]
        self.gblocks = [np.where(tot == t)[0] for t in (0, 1, 2)]
        self.tau = np.array(
            [
                self.na * (self.na - 1) / 2,
                self.na * self.nb,
                self.nb * (self.nb - 1) / 2,
            ]
        )
        # ordered pairs (p,q) for G: block by (spin p, spin q): same-spin pairs form one block
        # (Delta Sz = 0); (a,b) and (b,a) are the Delta Sz = +-1 blocks.
        idx = np.arange(n * n).reshape(n, n)
        sp = spin[:, None]
        sq = spin[None, :]
        self.hblocks = [
            idx[(sp == sq)].ravel(),
            idx[(sp == 0) & (sq == 1)].ravel(),
            idx[(sp == 1) & (sq == 0)].ravel(),
        ]

    # ---- tensor <-> geminal matrix ----
    def full_from_gem(self, Y):
        """Antisymmetric 4-tensor T[p,q,r,s] = Y[(pq),(rs)] (with signs)."""
        gi, sg = self.gi, self.sg
        return (
            sg[:, :, None, None]
            * sg[None, None, :, :]
            * Y[gi[:, :, None, None], gi[None, None, :, :]]
        )

    def gem_from_full(self, T):
        return T[self.pp[:, None], self.pq[:, None], self.pp[None, :], self.pq[None, :]]


def _delta(n):
    return np.eye(n)


def C_from_gamma_coeff(w, N):
    """Antisymmetric tensor C with  (1/4) sum C Gamma = sum_{pr} w[p,r] gamma[p,r]."""
    n = w.shape[0]
    d = _delta(n)
    C = (
        np.einsum("pr,qs->pqrs", w, d)
        - np.einsum("qr,ps->pqrs", w, d)
        - np.einsum("ps,qr->pqrs", w, d)
        + np.einsum("qs,pr->pqrs", w, d)
    )
    return C / (N - 1)


def K_tensor(h_so, V, N):
    # E = (1/4) sum V Gamma + sum h gamma = (1/4) sum (V + C_h) Gamma  ->  K = V + C_h
    return V + C_from_gamma_coeff(h_so, N)


# --------------------------------------------------------------------------------------
# Forward maps (D -> gamma, Q, G) -- used by the supergradient and by verification
# --------------------------------------------------------------------------------------
def gamma_from_Gamma(Gam, N):
    return np.einsum("pkrk->pr", Gam) / (N - 1)


def Q_full(Gam, gam):
    """Q[p,q,r,s] = <a_p a_q a+_s a+_r> (n^4 tensor)."""
    n = gam.shape[0]
    d = _delta(n)
    t = np.einsum("pr,qs->pqrs", d, d) - np.einsum("ps,qr->pqrs", d, d)
    t = t - np.einsum("qs,rp->pqrs", d, gam) + np.einsum("qr,sp->pqrs", d, gam)
    t = t + np.einsum("ps,rq->pqrs", d, gam) - np.einsum("pr,sq->pqrs", d, gam)
    t = t + np.einsum("rspq->pqrs", Gam)
    return t


def G_full(Gam, gam):
    """G[p,q,r,s] = <a+_p a_q a+_s a_r> = delta_qs gamma_pr - Gamma[p,s,r,q]."""
    n = gam.shape[0]
    d = _delta(n)
    return np.einsum("qs,pr->pqrs", d, gam) - np.einsum("psrq->pqrs", Gam)


# --------------------------------------------------------------------------------------
# Dual
# --------------------------------------------------------------------------------------
@dataclass
class Problem:
    sp: Space
    e_core: float
    K: np.ndarray  # n^4 antisymmetric
    Kg: np.ndarray  # geminal matrix of K

    @staticmethod
    def build(h, eri, e_core, na, nb):
        h_so, V = spin_orbital_hamiltonian(h, eri)
        n = h_so.shape[0]
        sp = Space(n, na, nb)
        K = K_tensor(h_so, V, sp.N)
        return Problem(sp, e_core, K, sp.gem_from_full(K))


def adjoint_matrix(prob: Problem, YQ, YG, _mut=(1.0, 1.0, 1.0, 1.0)):
    """Geminal matrix M with  tr(K D) - <YQ,Q(D)> - <YG,G(D)> = const + tr(M D).

    YQ: (ng,ng) symmetric PSD (geminal basis); YG: (n^2,n^2) symmetric PSD (ordered-pair basis).
    Returns (M, const).  `_mut` scales the four adjoint terms (gamma_Q, D_Q, gamma_G, D_G): test-only
    hook for the negative-control mutation test; leave at 1."""
    sp = prob.sp
    n, N = sp.n, sp.N
    C = prob.K.copy()
    const = 0.0
    if YQ is not None:
        Yf = sp.full_from_gem(YQ)
        # coefficient of gamma[r,p] is -sum_q Y[p,q,r,q]  (w[r,p] in C_from_gamma_coeff)
        wQ = -np.einsum("pqrq->rp", Yf)
        C = C - _mut[0] * C_from_gamma_coeff(wQ, N) - _mut[1] * Yf.transpose(2, 3, 0, 1)
        const -= np.trace(YQ)
    if YG is not None:
        Y4 = YG.reshape(n, n, n, n)  # [p,q,r,s]
        wG = np.einsum("pqrq->pr", Y4)
        CD = -(
            np.einsum("adcb->abcd", Y4)
            - np.einsum("bdca->abcd", Y4)
            - np.einsum("acdb->abcd", Y4)
            + np.einsum("bcda->abcd", Y4)
        )
        C = C - _mut[2] * C_from_gamma_coeff(wG, N) - _mut[3] * CD
    return sp.gem_from_full(C), const


def bound(prob: Problem, YQ, YG, want_vecs=False, _mut=(1.0, 1.0, 1.0, 1.0)):
    """Certified lower bound on E_FCI (total energy incl. e_core)."""
    sp = prob.sp
    M, const = adjoint_matrix(prob, YQ, YG, _mut)
    val = prob.e_core + const
    vecs = []
    for b, idx in enumerate(sp.gblocks):
        if sp.tau[b] == 0 or len(idx) == 0:
            vecs.append(None)
            continue
        w, v = np.linalg.eigh(M[np.ix_(idx, idx)])
        val += sp.tau[b] * w[0]
        vecs.append((w, v))
    return (val, vecs) if want_vecs else val


def supergradient(prob: Problem, vecs):
    """(-Q(D*), -G(D*)) in geminal / ordered-pair bases for D* = sum_b tau_b v_b v_b^T."""
    sp = prob.sp
    Dg = np.zeros((sp.ng, sp.ng))
    for b, idx in enumerate(sp.gblocks):
        if vecs[b] is None:
            continue
        v = vecs[b][1][:, 0]
        Dg[np.ix_(idx, idx)] = sp.tau[b] * np.outer(v, v)
    Gam = sp.full_from_gem(Dg)
    gam = gamma_from_Gamma(Gam, sp.N)
    Qg = sp.gem_from_full(Q_full(Gam, gam))
    Gf = G_full(Gam, gam).reshape(sp.n**2, sp.n**2)
    return -Qg, -Gf, Dg


def block_mask_Q(sp):
    m = np.zeros((sp.ng, sp.ng), bool)
    for idx in sp.gblocks:
        m[np.ix_(idx, idx)] = True
    return m


def block_mask_G(sp):
    n2 = sp.n**2
    m = np.zeros((n2, n2), bool)
    for idx in sp.hblocks:
        m[np.ix_(idx, idx)] = True
    return m


def random_psd_blocks(sp, rng, rankfrac=1.0, scale=1.0, block=True):
    """Random PSD (YQ, YG), optionally block diagonal (as a transferred dual would be)."""
    nq, ng2 = sp.ng, sp.n**2
    A = rng.standard_normal((nq, max(1, int(nq * rankfrac)))) * scale
    B = rng.standard_normal((ng2, max(1, int(ng2 * rankfrac)))) * scale
    YQ, YG = A @ A.T, B @ B.T
    if block:
        YQ = np.where(block_mask_Q(sp), YQ, 0.0)
        YG = np.where(block_mask_G(sp), YG, 0.0)
    return YQ, YG


def psd_project(sp, YQ, YG):
    """Nearest PSD (per Sz block, symmetrised): any external Y (SDP solver output, regression,
    interpolation) goes through this before being used, so validity never depends on the producer."""

    def proj(Y, blocks):
        out = np.zeros_like(Y)
        for idx in blocks:
            if len(idx) == 0:
                continue
            B = Y[np.ix_(idx, idx)]
            w, v = np.linalg.eigh((B + B.T) / 2)
            out[np.ix_(idx, idx)] = (v * np.clip(w, 0, None)) @ v.T
        return out

    return proj(YQ, sp.gblocks), proj(YG, sp.hblocks)


EPS = np.finfo(float).eps


def certified_bound(prob, YQ, YG):
    """bound() minus a floating-point safety margin: eigh backward error <= c*m*eps*||M||, c=10
    (generous); the margin is ~1e-13 Eh here.  Not interval arithmetic -- see README caveats."""
    sp = prob.sp
    M, const = adjoint_matrix(prob, YQ, YG)
    val = prob.e_core + const
    for b, idx in enumerate(sp.gblocks):
        if sp.tau[b] == 0 or len(idx) == 0:
            continue
        B = M[np.ix_(idx, idx)]
        w = np.linalg.eigvalsh((B + B.T) / 2)
        val += sp.tau[b] * (w[0] - 10 * len(idx) * EPS * max(abs(w[0]), abs(w[-1])))
    # the same margin for the trace/constant term
    return val - 10 * EPS * (abs(const) + abs(prob.e_core) + 1.0)
