"""Local (IAO-like) orthonormal basis of the model space P' = occ + k canonical virtuals, plain-form
dressing dH = H_eff - H_bare in that basis, spatial-orbital reduction, and an SCF+CCSD solver on plain
(const, h, G) so learned dressings can be dropped in."""

from __future__ import annotations
import numpy as np, ferric
import lib, downfold as df
from geoms import GEOMS


def to_plain(e0, f, v, no):
    o = slice(0, no)
    h = f - np.einsum("piqi->pq", v[:, o, :, o])
    c = e0 - np.einsum("ii->", f[o, o]) + 0.5 * np.einsum("ijij->", v[o, o, o, o])
    return c, h, v


def spatial(h_so, v_so):
    """spin orbital (alpha,beta interleaved) -> spatial h[p,q], G[p,r,q,s]=<p_a q_b|r_a s_b> (chem order (pr|qs))"""
    return h_so[0::2, 0::2], v_so[
        0::2, 1::2, 0::2, 1::2
    ]  # v[p_a, q_b, r_a, s_b] -> index [p,q,r,s]


def spin_expand(h, G):
    """G[p,q,r,s] = <p_a q_b | r_a s_b>. returns antisym spin-orbital v (interleaved a,b)"""
    n = h.shape[0]
    N = 2 * n
    v = np.zeros((N, N, N, N))
    hs = np.zeros((N, N))
    hs[0::2, 0::2] = h
    hs[1::2, 1::2] = h
    ia = np.arange(n) * 2
    ib = ia + 1
    # <pa qb|ra sb> = G[p,q,r,s]
    v[np.ix_(ia, ib, ia, ib)] = G
    v[np.ix_(ib, ia, ib, ia)] = G.transpose(1, 0, 3, 2)
    # <pa qb||ra sb> antisym: <pa qb|sb ra> exchange = 0 for opposite spin; also alpha-alpha / beta-beta
    # <pa qb|| sb ra> = -<pa qb|ra sb>... fill via antisymmetry
    v[np.ix_(ia, ib, ib, ia)] = -G.transpose(0, 1, 3, 2)
    v[np.ix_(ib, ia, ia, ib)] = -G.transpose(1, 0, 2, 3)
    # same-spin: <pa qa||ra sa> = G[p,q,r,s] - G[p,q,s,r]
    A = G - G.transpose(0, 1, 3, 2)
    v[np.ix_(ia, ia, ia, ia)] = A
    v[np.ix_(ib, ib, ib, ib)] = A
    return hs, v


def scf_so(c, h, v, nel, C0=None, maxit=300, tol=1e-11):
    """general spin-orbital HF on plain (c,h,v); returns E, C (columns = orbitals sorted by energy)"""
    N = h.shape[0]
    if C0 is None:
        e, C = np.linalg.eigh(h)
    else:
        C = C0
    Eold = 0
    fl = []
    el = []
    for it in range(maxit):
        Co = C[:, :nel]
        F = (
            h + np.einsum("piqj,ai,aj->pq", v, Co, Co, optimize=True)
            if False
            else h + np.einsum("pmqn,mn->pq", v, Co @ Co.T, optimize=True)
        )
        D = Co @ Co.T
        E = (
            c
            + np.einsum("pq,pq->", h, D)
            + 0.5 * np.einsum("pmqn,pq,mn->", v, D, D, optimize=True)
        )
        err = F @ D - D @ F
        fl.append(F)
        el.append(err)
        if len(fl) > 8:
            fl.pop(0)
            el.pop(0)
        Fd = F
        if len(fl) > 2:
            m = len(fl)
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0
            for i in range(m):
                for j in range(m):
                    B[i, j] = np.sum(el[i] * el[j])
            rhs = np.zeros(m + 1)
            rhs[m] = -1
            try:
                cc = np.linalg.solve(B, rhs)[:m]
                Fd = sum(ci * Fi for ci, Fi in zip(cc, fl))
            except np.linalg.LinAlgError:
                pass
        e, C = np.linalg.eigh(Fd)
        if abs(E - Eold) < tol and np.abs(err).max() < 1e-7:
            break
        Eold = E
    else:
        raise RuntimeError("SCF not converged")
    return E, C, e


def solve_plain(c, h, v, nel, C0=None):
    """SCF + CCSD on plain spin-orbital Hamiltonian. Returns total energy."""
    E, C, e = scf_so(c, h, v, nel, C0)
    h2 = C.T @ h @ C
    v2 = np.einsum("pqrs,pa,qb,rc,sd->abcd", v, C, C, C, C, optimize=True)
    e0, f, vn = lib.normal_order_hf(h2, v2, nel, c)
    return e0 + lib.ccsd_so(f, vn, nel), e0


def dressing(atoms, basis, K, spec="min", nested=4, with_full=False):
    """H_eff (MP1 generator, canonical lowest-K virtuals) in the anchor-Loewdin local basis of P'.
    Returns dict with plain spatial const/h/G for 'eff' and 'bare', canonical-occupied guess, E_full."""
    from exp_gate1 import system
    from exp_gate1b import SPECS
    import downfold2 as d2

    S = system(atoms, basis)
    e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
    nP = 2 * K
    n = no + nP
    keep = d2.ao_subset(atoms, basis, SPECS[spec])
    I = S["I"]
    nocc = S["nocc"]
    C = S["C"]
    Cp = C[:, : nocc + K]
    M = Cp.T @ I["S"][:, keep]
    assert M.shape[0] == M.shape[1], M.shape
    w, U = np.linalg.eigh(M.T @ M)
    Lm = M @ U @ np.diag(w**-0.5) @ U.T
    H = df.heff(e0, f, v, no, nP, nested=nested)
    e0p, fp, vp = df.p_block(H, no, nP)
    fb, vb = f[:n, :n], v[:n, :n, :n, :n]
    Us = np.kron(Lm, np.eye(2))
    out = {}
    for tag, (ff, vv, ee) in dict(eff=(fp, vp, e0p), bare=(fb, vb, e0)).items():
        c, h, vpl = to_plain(ee, ff, vv, no)
        h = Us.T @ h @ Us
        vpl = np.einsum("pqrs,pa,qb,rc,sd->abcd", vpl, Us, Us, Us, Us, optimize=True)
        hs, G = spatial(h, vpl)
        out[f"c_{tag}"] = c
        out[f"h_{tag}"] = hs
        out[f"G_{tag}"] = G
    out["Cocc"] = Us.T @ np.eye(n)[:, :no]
    out["e0"] = e0
    out["Ef"] = (lib.ccsd_so(f, v, no) + e0) if with_full else np.nan
    # which atom each local orbital sits on (anchor order = AO order of kept functions)
    ao_atoms = np.array(I["ao_atoms"])[keep]
    out["orb_atom"] = ao_atoms
    return out
