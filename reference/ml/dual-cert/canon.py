"""Canonical (minimum-norm) optimal duals.

The optimal dual face of the DQG SDP is hugely non-unique (the D block has O(ng^2) degrees of freedom,
Y has O(ng^2 + n^4)), so a solver's Y* is an arbitrary point of it (norms ~3e3 for H4, almost entirely
null-space) and is useless as a regression target.  canonicalize() picks, among duals whose bound is at
least E_DQG - delta, the one of minimum Frobenius norm: a unique, smooth-in-geometry representative."""

import sys, time

sys.path.insert(0, "/home/user/ferric-ml/ms-dual-cert/deps")
import numpy as np, scipy.sparse as sps, cvxpy as cp
import dualcert as dc, opt


def phi_maps(prob):
    """Linear (in Y) part of the dual: for every Y block parameter-matrix unit, the change of
    (M restricted to D blocks, const).  Returns per Y-block lists of sparse column matrices."""
    sp = prob.sp
    M0, c0 = dc.adjoint_matrix(prob, None, None)

    # restrict to the three D blocks, flatten
    def flat(M):
        return np.concatenate([M[np.ix_(ib, ib)].ravel() for ib in sp.gblocks])

    v0 = flat(M0)
    out = []
    for kind, idx in opt.blocks(sp):
        m = len(idx)
        cols = []
        cc = []
        for i in range(m):
            for j in range(i, m):
                E = np.zeros((m, m))
                E[i, j] = 1.0
                E[j, i] = 1.0
                YQ = np.zeros((sp.ng, sp.ng))
                YG = np.zeros((sp.n**2, sp.n**2))
                (YQ if kind == "Q" else YG)[np.ix_(idx, idx)] = E
                M, c = dc.adjoint_matrix(prob, YQ, YG)
                d = flat(M) - v0
                d = np.where(np.abs(d) > 1e-13, d, 0.0)
                cols.append(sps.csc_matrix(d.reshape(-1, 1)))
                cc.append(c - c0)
        out.append((kind, idx, sps.hstack(cols, format="csc"), np.array(cc)))
    return v0, c0, out


def canonicalize(
    prob, e_target, delta=1e-6, norm="fro", maps=None, verbose=False, eps=None
):
    """min ||Y||  s.t.  dual bound >= e_target - delta, Y >= 0 (blocks).  Returns (YQ, YG)."""
    sp = prob.sp
    v0, c0, mp = maps if maps is not None else phi_maps(prob)
    Ys = []
    expr = v0.copy() * 0 + v0
    const = c0
    obj = 0
    offs = np.cumsum([0] + [len(ib) ** 2 for ib in sp.gblocks])
    lin = v0
    for kind, idx, T, cc in mp:
        m = len(idx)
        Y = cp.Variable((m, m), PSD=True)
        Ys.append(Y)
        iu = np.triu_indices(m)
        y = Y[iu[0], iu[1]]
        lin = lin + T @ y
        const = const + cc @ y
        # Frobenius^2 of the symmetric matrix: diag + 2*offdiag
        if norm == "fro":
            obj = obj + cp.sum_squares(
                cp.multiply(np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)), y)
            )
        else:  # trace (nuclear) norm of a PSD matrix: linear
            obj = obj + cp.trace(Y)
    t = cp.Variable(3)
    cons = []
    for b, ib in enumerate(sp.gblocks):
        mb = len(ib)
        Mb = cp.reshape(lin[offs[b] : offs[b + 1]], (mb, mb), order="C")
        cons.append((Mb + Mb.T) / 2 - t[b] * np.eye(mb) >> 0)
    dual_obj = prob.e_core + const + cp.sum(cp.multiply(sp.tau, t))
    if eps is None:
        cons.append(dual_obj >= e_target - delta)
        pr = cp.Problem(cp.Minimize(obj), cons)
    else:  # penalised form: always strictly feasible; unique optimum of  -g(Y) + eps*||Y||_F^2
        pr = cp.Problem(cp.Minimize(eps * obj - dual_obj), cons)
    pr.solve(
        solver="CLARABEL",
        verbose=verbose,
        tol_gap_abs=1e-7,
        tol_gap_rel=1e-7,
        tol_feas=1e-7,
        max_iter=500,
    )
    YQ = np.zeros((sp.ng, sp.ng))
    YG = np.zeros((sp.n**2, sp.n**2))
    for (kind, idx, _, _), Y in zip(mp, Ys):
        (YQ if kind == "Q" else YG)[np.ix_(idx, idx)] = Y.value
    YQ, YG = dc.psd_project(sp, YQ, YG)
    return YQ, YG, pr.status
