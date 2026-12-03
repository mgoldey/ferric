"""Maximise the dual bound over block-diagonal PSD Y = L L^T (smoothed-min L-BFGS) and
supergradient utilities.  Everything the optimiser touches goes through dualcert.bound, so the
returned value is always a certified bound; the optimiser only chooses Y."""

import numpy as np
from scipy.optimize import minimize
import dualcert as dc


def blocks(sp):
    """Index lists of the six Y blocks: 3 geminal (Q), 3 ordered-pair (G)."""
    return [("Q", idx) for idx in sp.gblocks if len(idx)] + [
        ("G", idx) for idx in sp.hblocks if len(idx)
    ]


def pack_L(sp, YQ, YG, ridge=1e-10):
    ps = []
    for kind, idx in blocks(sp):
        Y = (YQ if kind == "Q" else YG)[np.ix_(idx, idx)]
        w, v = np.linalg.eigh(Y)
        L = v * np.sqrt(np.clip(w, 0, None))
        ps.append(L.ravel())
    return np.concatenate(ps)


def unpack_L(sp, x):
    YQ = np.zeros((sp.ng, sp.ng))
    YG = np.zeros((sp.n**2, sp.n**2))
    Ls = []
    o = 0
    for kind, idx in blocks(sp):
        m = len(idx)
        L = x[o : o + m * m].reshape(m, m)
        o += m * m
        Ls.append(L)
        Y = L @ L.T
        if kind == "Q":
            YQ[np.ix_(idx, idx)] = Y
        else:
            YG[np.ix_(idx, idx)] = Y
    return YQ, YG, Ls


def smooth_value_grad(prob, YQ, YG, mu):
    """softmin objective and its gradient wrt (YQ, YG).  Returns (value_soft, gQ, gG)."""
    sp = prob.sp
    M, const = dc.adjoint_matrix(prob, YQ, YG)
    val = prob.e_core + const
    Dg = np.zeros((sp.ng, sp.ng))
    for b, idx in enumerate(sp.gblocks):
        if sp.tau[b] == 0 or len(idx) == 0:
            continue
        w, v = np.linalg.eigh(M[np.ix_(idx, idx)])
        if mu > 0:
            a = -(w - w[0]) / mu
            e = np.exp(a)
            z = e.sum()
            soft = w[0] - mu * np.log(z)
            p = e / z
        else:
            soft = w[0]
            p = np.zeros_like(w)
            p[0] = 1.0
        val += sp.tau[b] * soft
        Dg[np.ix_(idx, idx)] = sp.tau[b] * (v * p) @ v.T
    Gam = sp.full_from_gem(Dg)
    gam = dc.gamma_from_Gamma(Gam, sp.N)
    Qg = sp.gem_from_full(dc.Q_full(Gam, gam))
    Gf = dc.G_full(Gam, gam).reshape(sp.n**2, sp.n**2)
    return val, -Qg, -Gf


def maximize(
    prob,
    YQ0=None,
    YG0=None,
    mus=(1e-2, 3e-3, 1e-3, 3e-4, 1e-4),
    maxiter=200,
    init_scale=1e-3,
    trace=None,
    rng=None,
):
    """Smoothed L-BFGS on Cholesky factors.  Returns (YQ, YG, bound, history)."""
    sp = prob.sp
    if YQ0 is None:
        YQ0 = init_scale * np.eye(sp.ng)
        YG0 = init_scale * np.eye(sp.n**2)
        YQ0 = np.where(dc.block_mask_Q(sp), YQ0, 0)
        YG0 = np.where(dc.block_mask_G(sp), YG0, 0)
    x = pack_L(sp, YQ0, YG0)
    hist = []
    for mu in mus:

        def fun(x):
            YQ, YG, Ls = unpack_L(sp, x)
            val, gQ, gG = smooth_value_grad(prob, YQ, YG, mu)
            g = []
            for (kind, idx), L in zip(blocks(sp), Ls):
                gY = (gQ if kind == "Q" else gG)[np.ix_(idx, idx)]
                g.append((2 * (gY + gY.T) / 2 @ L).ravel())
            return -val, -np.concatenate(g)

        r = minimize(
            fun,
            x,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, maxcor=30),
        )
        x = r.x
        YQ, YG, _ = unpack_L(sp, x)
        b = dc.bound(prob, YQ, YG)
        hist.append((mu, b, r.nit))
        if trace is not None:
            trace(hist[-1])
    YQ, YG, _ = unpack_L(sp, x)
    return YQ, YG, dc.bound(prob, YQ, YG), hist


def polish(prob, YQ, YG, steps=5, mu=1e-3, lr=None):
    """A few smoothed supergradient-ascent steps with backtracking, staying PSD by Cholesky refactor.
    (Used for the transfer experiments.)  Returns list of bounds after each step."""
    sp = prob.sp
    x = pack_L(sp, YQ, YG)
    out = [dc.bound(prob, YQ, YG)]

    def fun(x):
        YQ, YG, Ls = unpack_L(sp, x)
        val, gQ, gG = smooth_value_grad(prob, YQ, YG, mu)
        g = []
        for (kind, idx), L in zip(blocks(sp), Ls):
            gY = (gQ if kind == "Q" else gG)[np.ix_(idx, idx)]
            g.append((2 * (gY + gY.T) / 2 @ L).ravel())
        return -val, -np.concatenate(g)

    # L-BFGS with exactly `steps` iterations
    r = minimize(
        fun, x, jac=True, method="L-BFGS-B", options=dict(maxiter=steps, maxcor=10)
    )
    YQ2, YG2, _ = unpack_L(sp, r.x)
    return YQ2, YG2, dc.bound(prob, YQ2, YG2), r.nit
