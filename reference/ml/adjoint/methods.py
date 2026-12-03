"""Methods written ONCE as traced tensor programs; derivatives come from
``ferric.tensor_adjoint`` with no method-specific derivation.

* LCCD (spin-orbital linearized CCD): amplitude residual and energies.
* MP2 on the Hylleraas residual (closed shell, spatial orbitals, RI integrals).
"""

from __future__ import annotations

import numpy as np
from ferric.tensor_program import Program, contract

# --------------------------------------------------------------------------
# LCCD, spin-orbital, antisymmetrized integrals
# --------------------------------------------------------------------------


def _anti(t):
    """Projector onto amplitudes antisymmetric in (ij) and in (ab). Spin-orbital
    codes store the redundant tensor; projecting makes the residual map the
    antisymmetric subspace to itself with a symmetric Jacobian there."""
    return 0.25 * (
        t - t.transpose(0, 1, 3, 2) - t.transpose(1, 0, 2, 3) + t.transpose(1, 0, 3, 2)
    )


def lccd_residual_fn(t, f_oo, f_vv, v_oovv, v_vvvv, v_oooo, v_ovvo):
    """R_ij^ab = <ij||ab> + P(ab) f_bc t_ij^ac - P(ij) f_kj t_ik^ab
    + 1/2 <ab||cd> t_ij^cd + 1/2 <kl||ij> t_kl^ab + P(ij)P(ab) <kb||cj> t_ik^ac."""
    t = _anti(t)
    x1 = contract("bc,ijac->ijab", f_vv, t)
    x2 = contract("kj,ikab->ijab", f_oo, t)
    x3 = contract("abcd,ijcd->ijab", v_vvvv, t, scale=0.5)
    x4 = contract("klij,klab->ijab", v_oooo, t, scale=0.5)
    x5 = contract("kbcj,ikac->ijab", v_ovvo, t)
    p5 = (
        x5
        - x5.transpose(1, 0, 2, 3)
        - x5.transpose(0, 1, 3, 2)
        + x5.transpose(1, 0, 3, 2)
    )
    return _anti(
        v_oovv
        + (x1 - x1.transpose(0, 1, 3, 2))
        - (x2 - x2.transpose(1, 0, 2, 3))
        + x3
        + x4
        + p5
    )


def lccd_energy_fn(t, f_oo, f_vv, v_oovv, v_vvvv, v_oooo, v_ovvo):
    """E = 1/4 <ij||ab> t_ij^ab."""
    return contract("ijab,ijab->", v_oovv, _anti(t), scale=0.25)


def lccd_weighted_fn(t, f_oo, f_vv, v_oovv, v_vvvv, v_oooo, v_ovvo, w):
    """A NON-symmetric functional: sum_ijab w_ijab t_ijab (a property-like
    expectation whose Lambda is not T)."""
    return contract("ijab,ijab->", w, _anti(t))


def lccd_shapes(no, nv):
    return [
        (no, no, nv, nv),  # t
        (no, no),
        (nv, nv),
        (no, no, nv, nv),
        (nv, nv, nv, nv),
        (no, no, no, no),
        (no, nv, nv, no),
    ]


def lccd_programs(no, nv, weighted=False):
    sh = lccd_shapes(no, nv)
    res = Program.trace(lccd_residual_fn, *sh, name="lccd_residual")
    if weighted:
        obj = Program.trace(
            lccd_weighted_fn, *sh, (no, no, nv, nv), name="lccd_weighted"
        )
        res = Program.trace(
            lambda *a: lccd_residual_fn(*a[:7]),
            *sh,
            (no, no, nv, nv),
            name="lccd_residual_w",
        )
    else:
        obj = Program.trace(lccd_energy_fn, *sh, name="lccd_energy")
    return res, obj


def random_lccd_integrals(no, nv, seed=0, coupling=0.25, noise=0.05):
    """Antisymmetrized spin-orbital-like integrals from a random symmetric
    3-index factor (so every permutational symmetry LCCD relies on holds), and
    a non-canonical Fock (diagonal gap plus symmetric off-diagonal noise)."""
    rng = np.random.default_rng(seed)
    n = no + nv
    naux = 12
    b = rng.normal(size=(naux, n, n)) * coupling / np.sqrt(naux)
    b = 0.5 * (b + b.transpose(0, 2, 1))
    g = np.einsum("Ppq,Prs->pqrs", b, b)  # (pq|rs)
    anti = np.einsum("prqs->pqrs", g) - np.einsum("psqr->pqrs", g)  # <pq||rs>
    o, v = slice(0, no), slice(no, n)
    f_oo = np.diag(-1.0 - rng.uniform(size=no))
    f_vv = np.diag(1.0 + rng.uniform(size=nv))
    nz = rng.normal(size=(no, no)) * noise
    f_oo += 0.5 * (nz + nz.T)
    nz = rng.normal(size=(nv, nv)) * noise
    f_vv += 0.5 * (nz + nz.T)
    return dict(
        f_oo=f_oo,
        f_vv=f_vv,
        v_oovv=anti[o, o, v, v].copy(),
        v_vvvv=anti[v, v, v, v].copy(),
        v_oooo=anti[o, o, o, o].copy(),
        v_ovvo=anti[o, v, v, o].copy(),
    )


INT_KEYS = ["f_oo", "f_vv", "v_oovv", "v_vvvv", "v_oooo", "v_ovvo"]


# --------------------------------------------------------------------------
# LCCD verification (shared by tests/test_tensor_adjoint_methods.py and the
# command-line report: `python reference/ml/adjoint/verify_lccd.py`)
# --------------------------------------------------------------------------


def lccd_solve(res, x, tol=1e-13):
    from ferric import tensor_adjoint as ta

    return ta.solve_linear_residual(res, *x, tol=tol)


def lccd_checks(no=4, nv=6, seed=0, n_fd=8, h=1e-5):
    """Numbers for item 3: Lambda == T in the symmetric case, implicit gradient
    vs central finite differences (re-solving the amplitudes) in both."""
    from ferric import tensor_adjoint as ta

    ints = random_lccd_integrals(no, nv, seed)
    x = [ints[k] for k in INT_KEYS]
    out = {}
    # symmetric (energy) functional
    res, obj = lccd_programs(no, nv)
    t = lccd_solve(res, x)
    out["residual_max"] = float(np.abs(res(t, *x)).max())
    fp = ta.FixedPoint(res, obj)
    val, gx, lam = fp.gradient(t, *x, tol=1e-14)
    out["energy"] = val
    out["lambda_minus_T_max"] = float(np.abs(4.0 * lam - t).max())
    out["lambda_minus_T_rel"] = out["lambda_minus_T_max"] / float(np.abs(t).max())
    rng = np.random.default_rng(seed + 1)

    def fd_err(res, obj, xs, gxs, extra=()):
        worst = 0.0
        scale = max(float(np.abs(g).max()) for g in gxs)
        for k, a in enumerate(xs):
            for _ in range(n_fd):
                idx = tuple(int(rng.integers(n)) for n in a.shape)
                vals = []
                for s in (1, -1):
                    xp = [b.copy() for b in xs]
                    xp[k][idx] += s * h
                    tp_ = ta.solve_linear_residual(res, *xp, *extra, tol=1e-14)
                    v = obj(tp_, *xp, *extra)
                    vals.append(float(v))
                fd = (vals[0] - vals[1]) / (2 * h)
                worst = max(worst, abs(fd - float(gxs[k][idx])) / scale)
        return worst

    out["fd_symmetric_rel"] = fd_err(res, obj, x, gx)
    # non-symmetric functional sum w t
    resw, objw = lccd_programs(no, nv, weighted=True)
    w = rng.normal(size=(no, no, nv, nv))
    xw = x + [w]
    tw = ta.solve_linear_residual(resw, *xw, tol=1e-14)
    fpw = ta.FixedPoint(resw, objw)
    valw, gw, lamw = fpw.gradient(tw, *xw, tol=1e-14)
    out["weighted_value"] = valw
    out["weighted_lambda_minus_T_rel"] = float(
        np.abs(lamw - 0.25 * tw).max() / np.abs(0.25 * tw).max()
    )
    # w is the 7th integral-like input; its gradient is just P(t)
    out["fd_weighted_rel"] = fd_err(resw, objw, xw, gw)
    return out


# --------------------------------------------------------------------------
# RI-MP2 (closed shell, exact-JK RHF reference) as ONE traced program.
# Inputs: t (amplitudes), Co, Cv (MO coefficients), h, g (AO 4-index ERI),
# T = (P|mn), Jinv = (P|Q)^-1.  No method-specific derivative is written.
# --------------------------------------------------------------------------


def _rhf_fock(Co, h, g):
    """D = 2 Co Co^T, F = h + J[D] - K[D]/2, E_HF = 1/2 tr D (h + F)."""
    d = contract("mi,ni->mn", Co, Co, scale=2.0)
    j = contract("mnls,ls->mn", g, d)
    k = contract("mlns,ls->mn", g, d)
    f = h + j - k * 0.5
    e = contract("mn,mn->", d, h + f, scale=0.5)
    return f, e


def _mp2_pieces(t, Co, Cv, f, T, Jinv):
    """K_ij^ab = (ia|jb) (RI) and the MP2 amplitude residual with the full
    (non-diagonal) occupied and virtual Fock blocks."""
    f_oo = contract("mi,mn,nj->ij", Co, f, Co)
    f_vv = contract("ma,mn,nb->ab", Cv, f, Cv)
    tia = contract("Pmn,mi,na->Pia", T, Co, Cv)
    k = contract("Pia,PQ,Qjb->ijab", tia, Jinv, tia)
    r = (
        k
        + contract("ac,ijcb->ijab", f_vv, t)
        + contract("bc,ijac->ijab", f_vv, t)
        - contract("ki,kjab->ijab", f_oo, t)
        - contract("kj,ikab->ijab", f_oo, t)
    )
    return k, r


def rimp2_residual_fn(t, Co, Cv, h, g, T, Jinv):
    f, _ = _rhf_fock(Co, h, g)
    return _mp2_pieces(t, Co, Cv, f, T, Jinv)[1]


def rimp2_objective_fn(t, Co, Cv, h, g, T, Jinv):
    """E_HF + sum K (2t - t^T): the plain energy, NOT stationary in t."""
    f, e = _rhf_fock(Co, h, g)
    k, _ = _mp2_pieces(t, Co, Cv, f, T, Jinv)
    tt = t * 2.0 - t.transpose(0, 1, 3, 2)
    return e + contract("ijab,ijab->", k, tt)


def rimp2_hylleraas_fn(t, Co, Cv, h, g, T, Jinv):
    """E_HF + <K,t> + <t,R(t)>: stationary in t, equal to E at R = 0."""
    f, e = _rhf_fock(Co, h, g)
    k, r = _mp2_pieces(t, Co, Cv, f, T, Jinv)
    tt = t * 2.0 - t.transpose(0, 1, 3, 2)
    return e + contract("ijab,ijab->", k, tt) + contract("ijab,ijab->", tt, r)


def rimp2_shapes(nao, no, nv, naux):
    return [
        (no, no, nv, nv),
        (nao, no),
        (nao, nv),
        (nao, nao),
        (nao,) * 4,
        (naux, nao, nao),
        (naux, naux),
    ]


def rimp2_programs(nao, no, nv, naux):
    sh = rimp2_shapes(nao, no, nv, naux)
    return (
        Program.trace(rimp2_residual_fn, *sh, name="rimp2_residual"),
        Program.trace(rimp2_objective_fn, *sh, name="rimp2_energy"),
        Program.trace(rimp2_hylleraas_fn, *sh, name="rimp2_hylleraas"),
    )
