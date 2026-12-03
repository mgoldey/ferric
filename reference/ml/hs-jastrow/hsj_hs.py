"""Hubbard-Stratonovich / Gauss-Hermite expansion of a rank-r orbital-space Jastrow and
NOCI (generalised Wick) energy evaluation.

    exp(-lam/2 (v.n)^2) = E_t[ exp(i sqrt(lam) t v.n) ]      (lam > 0, t ~ N(0,1))
                        = E_t[ exp(sqrt(-lam) t v.n) ]       (lam < 0)
v.n = sum_p v_p n_p is a ONE-body operator diagonal in the local basis, so on a determinant it just
scales orbital rows: det(C) -> det(diag(d) C), d_p = exp(i s t v_p).  psi = sum_K W_K Phi_K,
K = (k_1..k_r), q Gauss-Hermite nodes per factor => q^r non-orthogonal determinants.
"""
import itertools
import numpy as np
from numpy.polynomial.hermite_e import hermegauss


def hs_nodes(lams, V, q):
    """Return (W[K], d[K,p]) for all q^r node combinations (d complex or real)."""
    x, w = hermegauss(q)
    w = w / np.sqrt(2 * np.pi)
    n, r = V.shape
    per = []
    for g in range(r):
        lam = lams[g]
        if lam >= 0:
            d = np.exp(1j * np.sqrt(lam) * np.outer(x, V[:, g]))
        else:
            d = np.exp(np.sqrt(-lam) * np.outer(x, V[:, g]))
        per.append(d)
    combos = np.array(list(itertools.product(range(q), repeat=r)))
    Wk = np.prod(w[combos], axis=1)
    dk = np.ones((len(combos), n), dtype=complex)
    for g in range(r):
        dk *= per[g][combos[:, g]]
    return Wk, dk


def fci_amplitudes(space, C, Wk, dk):
    """psi_I = sum_K W_K det(Y_K[Ia]) det(Y_K[Ib]) in the FCI basis (tests the quadrature only)."""
    psi = np.zeros((len(space.sa), len(space.sb)), dtype=complex)
    for W, d in zip(Wk, dk):
        Y = d[:, None] * C
        ph, _ = space.minors(Y, "a")
        psi += W * np.outer(ph, ph)
    return psi


def noci_energy(h, eri, C, Wk, dk, chunk=4000):
    """E = <psi|H|psi>/<psi|psi> (no core energy) from generalised Wick between determinants."""
    n = h.shape[0]
    K = len(Wk)
    Y = dk[:, :, None] * C[None]          # (K,n,k)
    Xh = np.conj(Y).transpose(0, 2, 1)    # (K,k,n)   bra orbitals dagger
    eri2 = eri.reshape(n * n, n * n)
    erik = eri.transpose(1, 2, 0, 3).reshape(n * n, n * n)  # (q r),(p s)
    num = 0j; den = 0j
    I, L = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    I = I.ravel(); L = L.ravel()
    for a in range(0, len(I), chunk):
        ii, ll = I[a:a + chunk], L[a:a + chunk]
        M = np.einsum("bkp,bpl->bkl", Xh[ii], Y[ll])             # X^dag Y  (k,k)
        det = np.linalg.det(M)
        Minv = np.linalg.inv(M)
        P = np.einsum("bpk,bkl,blq->bpq", Y[ll], Minv, Xh[ii])  # Y M^-1 X^dag
        g = P.transpose(0, 2, 1)                                  # g[p,q] = <a+_p a_q>
        S = det ** 2
        gf = g.reshape(len(ii), n * n)
        e1 = 2 * np.einsum("pq,bpq->b", h, g)
        Jm = gf @ eri2.T                                          # J_pq = sum_rs eri_pqrs g_rs
        e2c = 2 * np.einsum("bx,bx->b", gf, Jm)                   # 1/2 * 4 g_pq J_pq
        Kx = gf @ erik.T                                          # Kx_{qr} = sum_ps eri_pqrs g_ps
        e2x = -np.einsum("bqr,brq->b", Kx.reshape(-1, n, n), g)   # -1/2*2 sum Kx_qr g_rq
        e = e1 + e2c + e2x
        w = Wk[ii] * Wk[ll]
        num += (w * S * e).sum(); den += (w * S).sum()
    return (num / den).real, (num / den).imag
