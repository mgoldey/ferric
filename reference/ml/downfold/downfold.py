"""Second-order canonical-transformation downfolding in a spin-orbital basis.
Full space = HF canonical spin orbitals (occupied first); P = occupied + a virtual subspace
given by the first nP spin orbitals of the (possibly rotated) basis; Q = rest."""

from __future__ import annotations
import numpy as np
from nocomm import comm, lin, dagger
import lib


def ext_mask(N, no, nP):
    """True for orbitals that are external (virtual outside P)."""
    m = np.zeros(N, bool)
    m[no + nP :] = True
    return m


def sigma_from_amps(t1, t2, no, N, nP, hermitian=True):
    """sigma = T_ext - T_ext^+  with T_ext the amplitudes having >=1 external virtual index."""
    nv = N - no
    ext = np.zeros(nv, bool)
    ext[nP:] = True
    m2 = ext[:, None] | ext[None, :]  # (a,b) external pair mask
    T2 = np.zeros((N, N, N, N))
    tt = np.where(m2[None, None, :, :], t2, 0.0)  # t[i,j,a,b]
    T2[no:, no:, :no, :no] = np.transpose(tt, (2, 3, 0, 1))
    T = {2: T2}
    if t1 is not None:
        T1 = np.zeros((N, N))
        T1[no:, :no] = np.where(ext[:, None], t1.T, 0.0)
        T[1] = T1
    return T


def heff(
    e0,
    f,
    v,
    no,
    nP,
    amps="mp1",
    nested=4,
    maxrank=2,
    ccsd_t=None,
    gamma=None,
    all_orders=False,
):
    """Return the P-space (e0', f', v') of exp(-sigma) H exp(sigma), BCH to `nested` orders."""
    N = f.shape[0]
    if gamma is None:
        gamma = np.zeros(N)
        gamma[:no] = 1
    if amps == "mp1":
        t2 = lib.mp1_t2(f, v, no)
        t1 = None
    else:
        t1, t2 = ccsd_t
    T = sigma_from_amps(t1, t2, no, N, nP)
    sig = lin((1.0, T), (-1.0, dagger(T)))
    H = {0: e0, 1: f, 2: v}
    term = H
    tot = dict(H)
    fact = 1.0
    cum = [dict(H)]
    # exp(-s) H exp(s) = H + [H, s] + 1/2 [[H,s],s] + ...
    for n in range(1, nested + 1):
        term = comm(term, sig, gamma, maxrank=maxrank)
        fact *= n
        tot = lin((1.0, tot), (1.0 / fact, term))
        cum.append(tot)
    return cum if all_orders else tot


def p_block(op, no, nP):
    n = no + nP
    return op[0], op[1][:n, :n], op[2][:n, :n, :n, :n]
