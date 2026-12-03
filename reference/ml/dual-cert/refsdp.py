"""Reference DQG v2RDM SDP via cvxpy (independent of the dual code's adjoint algebra):
the linear maps D -> Q, G are built by PROBING the verified forward maps with unit matrices."""

import sys, time, os

sys.path.insert(0, "/home/user/ferric-ml/ms-dual-cert/deps")
import numpy as np, scipy.sparse as sps
import cvxpy as cp
import dualcert as dc


def _thr(a):
    return np.where(np.abs(a) > 1e-13, a, 0.0)


def build_maps(sp, N):
    """Return per-block sparse maps. Dvar: for each geminal block b a (nb x nb) symmetric matrix.
    Output: Qg (ng x ng) restricted to geminal blocks (diagonal blocks only, others are 0 for
    Sz-conserving D), Gf (n^2 x n^2) restricted to G blocks."""
    n = sp.n

    def fwd(Dg):
        Gam = sp.full_from_gem(Dg)
        gam = dc.gamma_from_Gamma(Gam, N)
        return sp.gem_from_full(dc.Q_full(Gam, gam)), dc.G_full(Gam, gam).reshape(
            n * n, n * n
        )

    Q0, G0 = fwd(np.zeros((sp.ng, sp.ng)))
    maps = []  # per D block: (idx, list of (i,j))
    cols_Q, cols_G = [], []
    for b, idx in enumerate(sp.gblocks):
        m = len(idx)
        for i in range(m):
            for j in range(i, m):
                Dg = np.zeros((sp.ng, sp.ng))
                Dg[idx[i], idx[j]] += 1.0
                if i != j:
                    Dg[idx[j], idx[i]] += 1.0
                Q, G = fwd(Dg)
                cols_Q.append(sps.csc_matrix(_thr((Q - Q0).reshape(-1, 1))))
                cols_G.append(sps.csc_matrix(_thr((G - G0).reshape(-1, 1))))
    return Q0, G0, cols_Q, cols_G


def solve(prob, solver="CLARABEL", verbose=False):
    sp = prob.sp
    N = sp.N
    n = sp.n
    t0 = time.time()
    Q0, G0, cQ, cG = build_maps(sp, N)
    TQ = sps.hstack(cQ, format="csc")
    TG = sps.hstack(cG, format="csc")
    # one variable vector per block (upper-tri entries), PSD via explicit matrices
    Dvars, xs = [], []
    cons = []
    for b, idx in enumerate(sp.gblocks):
        m = len(idx)
        Dvars.append(cp.Variable((m, m), PSD=True))
    # assemble x in the same order as probing
    x = []
    for b, idx in enumerate(sp.gblocks):
        m = len(idx)
        iu = np.triu_indices(m)
        x.append(Dvars[b][iu[0], iu[1]])
    x = cp.hstack(x)
    # trace constraints
    for b in range(3):
        cons.append(cp.trace(Dvars[b]) == sp.tau[b])
    Qexpr = Q0.ravel() + TQ @ x
    Gexpr = G0.ravel() + TG @ x
    zq, zg = [], []
    ng = sp.ng
    Qm = cp.reshape(Qexpr, (ng, ng), order="C")
    Gm = cp.reshape(Gexpr, (n * n, n * n), order="C")
    cQc, cGc = [], []
    for idx in sp.gblocks:
        if len(idx) == 0:
            continue
        E = Qm[idx][:, idx]
        c = (E + E.T) / 2 >> 0
        cQc.append((idx, c))
        cons.append(c)
    for idx in sp.hblocks:
        E = Gm[idx][:, idx]
        c = (E + E.T) / 2 >> 0
        cGc.append((idx, c))
        cons.append(c)
    # energy: tr(Kg D) summed over blocks
    obj = 0
    for b, idx in enumerate(sp.gblocks):
        obj = obj + cp.sum(cp.multiply(prob.Kg[np.ix_(idx, idx)], Dvars[b]))
    pr = cp.Problem(cp.Minimize(obj), cons)
    pr.solve(
        solver=solver,
        verbose=verbose,
        tol_gap_abs=1e-9,
        tol_gap_rel=1e-9,
        tol_feas=1e-9,
        max_iter=400,
    )
    e = prob.e_core + pr.value
    YQ = np.zeros((sp.ng, sp.ng))
    YG = np.zeros((n * n, n * n))
    for idx, c in cQc:
        YQ[np.ix_(idx, idx)] = c.dual_value
    for idx, c in cGc:
        YG[np.ix_(idx, idx)] = c.dual_value
    YQ, YG = dc.psd_project(
        sp, YQ, YG
    )  # solver duals may carry ~1e-9 negative eigenvalues
    D = np.zeros((ng, ng))
    for b, idx in enumerate(sp.gblocks):
        D[np.ix_(idx, idx)] = Dvars[b].value
    return dict(e=e, YQ=YQ, YG=YG, D=D, time=time.time() - t0, status=pr.status)


if __name__ == "__main__":
    import systems as S

    name = sys.argv[1]
    x = float(sys.argv[2])
    s = S.system(name, x)
    prob = S.problem(s)
    out = solve(prob)
    b = dc.bound(prob, out["YQ"], out["YG"])
    print(
        name,
        x,
        "status",
        out["status"],
        "E_DQG(primal)",
        out["e"],
        "dual-code bound at extracted Y",
        b,
        "E_FCI",
        s["e_fci"],
        "gap mEh",
        1e3 * (s["e_fci"] - out["e"]),
        "time",
        out["time"],
    )
