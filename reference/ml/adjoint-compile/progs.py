"""RI-MP2, spin-orbital MP3, LCCD and CCD written ONCE as traced tensor programs
over the orthonormalised DF tensors B_pq^P (spatial). Every program takes

    base inputs ... , then one ADDITIVE perturbation input d_<site> per named
    intermediate ("site").

At d = 0 the program is the method; the vjp w.r.t. d_<site> is the adjoint
Xbar of that intermediate, and running the program with d = (approx(X) - X)
evaluates the method with that intermediate replaced by its approximation, so
`<Xbar, dX>` (first order) and the actual error come from the same program.
"""

from __future__ import annotations

import numpy as np
from ferric import tensor_adjoint as ta
from ferric.tensor_program import Program, contract

# --------------------------------------------------------------------------
# site injection
# --------------------------------------------------------------------------


class Inj:
    """record mode: eager numpy, collects (name, shape). trace mode: adds the
    next perturbation input to the value."""

    def __init__(self, deltas=None):
        self.deltas = deltas  # dict name -> Sym (trace mode)
        self.sites: list[tuple[str, tuple]] = []

    def __call__(self, name, x):
        if self.deltas is None:
            self.sites.append((name, tuple(x.shape)))
            return x
        d = self.deltas.get(name)
        return x if d is None else x + d

    def stage(self, name, spec, *ops):
        """A contraction whose output is a site (eager hooks can evaluate it in float32)."""
        return self(name, contract(spec, *ops))


class Method:
    """A traced method: program(base..., d...) -> outputs; sites and shapes."""

    def __init__(self, fn, base_shapes, name, sites=None):
        self.fn, self.base_shapes, self.name = fn, list(base_shapes), name
        zeros = [np.zeros(s) for s in base_shapes]
        rec = Inj()
        fn(rec, *zeros)
        self.sites = rec.sites if sites is None else list(sites)
        self.site_names = [n for n, _ in self.sites]
        self.site_shapes = [s for _, s in self.sites]
        nb = len(base_shapes)

        names = self.site_names

        def traced(*args):
            inj = Inj(dict(zip(names, args[nb:])))
            return fn(inj, *args[:nb])

        self.nb = nb
        self.prog = Program.trace(traced, *base_shapes, *self.site_shapes, name=name)
        self._adj = None

    def zeros(self):
        return [np.zeros(s) for s in self.site_shapes]

    def energy(self, base, deltas=None):
        d = self.zeros() if deltas is None else deltas
        out = self.prog(*base, *d)
        return float(out[0] if isinstance(out, (tuple, list)) else out)

    def adjoints(self, base, deltas=None):
        """(E, {site: Xbar}, [dE/dbase_k]) at the given perturbation point."""
        if self._adj is None:
            self._adj = ta.vjp(
                self.prog,
                wrt=range(len(self.base_shapes) + len(self.sites)),
                primal=True,
            )
        d = self.zeros() if deltas is None else deltas
        res = self._adj(*base, *d, 1.0)
        e = float(np.asarray(res[0]).reshape(-1)[0])
        g = [np.asarray(a) for a in res[1:]]
        gb = g[: self.nb]
        gs = dict(zip(self.site_names, g[self.nb :]))
        return e, gs, gb


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def delta_so(eps, no):
    """Delta_ijab = e_a + e_b - e_i - e_j over spin orbitals ordered [alpha..., beta...]."""
    eo = np.concatenate([eps[:no], eps[:no]])
    ev = np.concatenate([eps[no:], eps[no:]])
    return (
        ev[None, None, :, None]
        + ev[None, None, None, :]
        - eo[:, None, None, None]
        - eo[None, :, None, None]
    )


def delta_sp(eps, no):
    eo, ev = eps[:no], eps[no:]
    return (
        ev[None, None, :, None]
        + ev[None, None, None, :]
        - eo[:, None, None, None]
        - eo[None, :, None, None]
    )


def spin_expanders(n):
    z = np.zeros((n, n))
    i = np.eye(n)
    return np.hstack([i, z]), np.hstack([z, i])


def _anti(t):
    return 0.25 * (
        t - t.transpose(0, 1, 3, 2) - t.transpose(1, 0, 2, 3) + t.transpose(1, 0, 3, 2)
    )


def _p_ij(x):
    return x - x.transpose(1, 0, 2, 3)


def _p_ab(x):
    return x - x.transpose(0, 1, 3, 2)


def _p_both(x):
    return (
        x - x.transpose(1, 0, 2, 3) - x.transpose(0, 1, 3, 2) + x.transpose(1, 0, 3, 2)
    )


# --------------------------------------------------------------------------
# RI-MP2 (closed shell, spatial)
# --------------------------------------------------------------------------


def mp2_fn(inj, Bov, Dl):
    Bov = inj("Bov", Bov)
    K = inj.stage("K", "Pia,Pjb->ijab", Bov, Bov)
    t = inj("t", K / Dl)
    # E2 = - sum K (2 K - K^T)/Delta  with t = K/Delta
    kt = K * 2.0 - K.transpose(0, 1, 3, 2)
    return contract("ijab,ijab->", kt, t, scale=-1.0)


def mp2_method(no, nv, naux):
    return Method(mp2_fn, [(naux, no, nv), (no, no, nv, nv)], "ri_mp2")


def mp2_base(d):
    return [d["Bov"], delta_sp(d["eps"], d["no"])]


# --------------------------------------------------------------------------
# spin-orbital machinery shared by MP3 / LCCD / CCD
# --------------------------------------------------------------------------


def _expand(Eoa, Eob, Eva, Evb, Boo, Bov, Bvv):
    def two(L1, L2, B, R1, R2):
        return contract("ix,Pij,jy->Pxy", L1, B, R1) + contract(
            "ix,Pij,jy->Pxy", L2, B, R2
        )

    return (
        two(Eoa, Eob, Boo, Eoa, Eob),
        two(Eoa, Eob, Bov, Eva, Evb),
        two(Eva, Evb, Bvv, Eva, Evb),
    )


def _terms(inj, Poo, Pov, Pvv, t):
    """The linear (ladder, oooo, ring) terms W(t), with named outputs."""
    L = inj.stage("Lad", "Pac,Pbd,ijcd->ijab", Pvv, Pvv, t)
    O = inj.stage("Oooo", "Pki,Plj,klab->ijab", Poo, Poo, t)
    r1 = inj.stage("Ring1", "Pkc,Pjb,ikac->ijab", Pov, Pov, t)
    r2 = inj.stage("Ring2", "Pkj,Pbc,ikac->ijab", Poo, Pvv, t)
    return L + O + _p_both(r1 - r2)


def _vint(inj, Pov):
    K = inj.stage("K", "Pia,Pjb->ijab", Pov, Pov)
    return K - K.transpose(0, 1, 3, 2)


def mp3_fn(inj, Boo, Bov, Bvv, Dl, Eoa, Eob, Eva, Evb):
    Boo, Bov, Bvv = inj("Boo", Boo), inj("Bov", Bov), inj("Bvv", Bvv)
    Poo, Pov, Pvv = _expand(Eoa, Eob, Eva, Evb, Boo, Bov, Bvv)
    v = _vint(inj, Pov)
    t1 = inj("t1", v * (-1.0) / Dl)
    w = _terms(inj, Poo, Pov, Pvv, t1)
    t2 = inj("t2", w * (-1.0) / Dl)
    e2 = contract("ijab,ijab->", v, t1, scale=0.25)
    e3 = contract("ijab,ijab->", v, t2, scale=0.25)
    return e2 + e3


def mp3_method(no, nv, naux):
    n, v = 2 * no, 2 * nv
    sh = [
        (naux, no, no),
        (naux, no, nv),
        (naux, nv, nv),
        (n, n, v, v),
        (no, n),
        (no, n),
        (nv, v),
        (nv, v),
    ]
    return Method(mp3_fn, sh, "mp3")


def so_base(d):
    no, nv = d["no"], d["nv"]
    Eoa, Eob = spin_expanders(no)
    Eva, Evb = spin_expanders(nv)
    return [d["Boo"], d["Bov"], d["Bvv"], delta_so(d["eps"], no), Eoa, Eob, Eva, Evb]


def _quadratic(inj, v, t):
    """CCD quadratic terms (Stanton-Gauss intermediates with singles = 0)."""
    y = contract("ijef,mnef->ijmn", t, v)
    q1 = contract("ijmn,mnab->ijab", y, t, scale=0.25)
    fv = contract("mnbf,mnef->be", t, v)
    q2 = _p_ab(contract("ijae,be->ijab", t, fv, scale=-0.5))
    fo = contract("jnef,mnef->mj", t, v)
    q3 = _p_ij(contract("imab,mj->ijab", t, fo, scale=-0.5))
    wq = contract("jnfb,mnef->mbej", t, v)
    q4 = _p_both(contract("imae,mbej->ijab", t, wq, scale=-0.5))
    return q1 + q2 + q3 + q4


def cc_residual_fn(quadratic):
    def fn(inj, t, Boo, Bov, Bvv, Dl, Eoa, Eob, Eva, Evb):
        Boo, Bov, Bvv = inj("Boo", Boo), inj("Bov", Bov), inj("Bvv", Bvv)
        Poo, Pov, Pvv = _expand(Eoa, Eob, Eva, Evb, Boo, Bov, Bvv)
        v = _vint(inj, Pov)
        ta_ = _anti(t)
        r = v + Dl * ta_ + _terms(inj, Poo, Pov, Pvv, ta_)
        if quadratic:
            r = r + _quadratic(inj, v, ta_)
        return r

    return fn


def cc_energy_fn(inj, t, Boo, Bov, Bvv, Dl, Eoa, Eob, Eva, Evb):
    Boo, Bov, Bvv = inj("Boo", Boo), inj("Bov", Bov), inj("Bvv", Bvv)
    Poo, Pov, Pvv = _expand(Eoa, Eob, Eva, Evb, Boo, Bov, Bvv)
    v = _vint(inj, Pov)
    return contract("ijab,ijab->", v, _anti(t), scale=0.25)


def cc_methods(no, nv, naux, quadratic):
    """(residual Method, energy Method). Sites of the energy method are only the
    B blocks and K (the residual's own intermediates enter through lambda)."""
    n, v = 2 * no, 2 * nv
    sh = [
        (n, n, v, v),
        (naux, no, no),
        (naux, no, nv),
        (naux, nv, nv),
        (n, n, v, v),
        (no, n),
        (no, n),
        (nv, v),
        (nv, v),
    ]
    res = Method(cc_residual_fn(quadratic), sh, "ccd_res" if quadratic else "lccd_res")
    en = Method(cc_energy_fn, sh, "cc_energy", sites=res.sites)
    return res, en


# --------------------------------------------------------------------------
# amplitude solvers
# --------------------------------------------------------------------------


def diis_fixed_point(F, x0, dl, tol=1e-12, max_iter=300, nvec=8):
    """Solve F(x) = 0 by x <- x - F(x)/dl with DIIS (dl = diagonal Delta)."""
    x = x0
    hx, he = [], []
    err = np.inf
    for _ in range(max_iter):
        r = F(x)
        err = np.abs(r).max()
        if err < tol:
            return x
        xn = x - r / dl
        hx.append(xn)
        he.append((xn - x).reshape(-1))
        if len(hx) > nvec:
            hx.pop(0)
            he.pop(0)
        m = len(hx)
        if m >= 2:
            Bm = np.ones((m + 1, m + 1))
            Bm[-1, -1] = 0
            for a in range(m):
                for b in range(m):
                    Bm[a, b] = he[a] @ he[b]
            rhs = np.zeros(m + 1)
            rhs[-1] = 1
            try:
                c = np.linalg.solve(Bm, rhs)[:m]
                xn = sum(ci * hi for ci, hi in zip(c, hx))
            except np.linalg.LinAlgError:
                pass
        x = xn
    raise RuntimeError(f"fixed point did not converge (|F|={err:.2e})")


def solve_cc(res: Method, base, d=None, tol=1e-12):
    """Amplitudes of R(t) = 0 (t is input 0 of the residual; Delta = base[3])."""
    dl = base[3]
    dz = res.zeros() if d is None else d

    def R(t):
        o = res.prog(t, *base, *dz)
        return np.asarray(o[0] if isinstance(o, (tuple, list)) else o)

    t0 = -R(np.zeros_like(dl)) / dl
    return diis_fixed_point(R, _anti_np(t0), dl, tol)


def _anti_np(t):
    return 0.25 * (
        t - t.transpose(0, 1, 3, 2) - t.transpose(1, 0, 2, 3) + t.transpose(1, 0, 3, 2)
    )


class Implicit:
    """Lagrangian adjoints of E(t*(x), x) with R(t*, x) = 0 (Lambda equations
    (dR/dt)^T lam = -dE/dt solved by DIIS over VJP programs; dE/dx_total =
    dE/dx|_t + (dR/dx)^T lam). Covers linear (LCCD) and nonlinear (CCD) R."""

    def __init__(self, res: Method, en: Method):
        self.res, self.en = res, en
        n = len(res.prog._input_shapes)
        self._en = ta.vjp(en.prog, primal=True)
        self._rt = ta.vjp(res.prog, wrt=0)
        self._ra = ta.vjp(res.prog)
        self.n = n

    def gradient(self, t, base, d=None, tol=1e-12):
        x = list(base) + (self.res.zeros() if d is None else list(d))
        out = self._en(t, *x, 1.0)
        val = float(np.asarray(out[0]).reshape(-1)[0])
        gt, gx = np.asarray(out[1]), [np.asarray(a) for a in out[2:]]
        dl = base[3]

        def F(lam):
            return (
                np.asarray(
                    self._rt(t, *x, lam)[0]
                    if isinstance(self._rt(t, *x, lam), (tuple, list))
                    else self._rt(t, *x, lam)
                )
                + gt
            )

        lam = diis_fixed_point(F, -gt / dl, dl, tol)
        full = self._ra(t, *x, lam)
        gtot = [a + np.asarray(b) for a, b in zip(gx, full[1:])]
        # lam-only (no explicit-objective part) is not needed; naive = gx (fixed t)
        return val, gtot, gx, lam


# --------------------------------------------------------------------------
# eager mirror (numpy) with per-site approximation HOOKS, and site values
# --------------------------------------------------------------------------


class HookInj:
    """Eager injection: records the value at each site and applies hooks[name]."""

    def __init__(self, hooks=None, record=None, stage_dtypes=None):
        self.hooks, self.record = hooks or {}, record
        self.stage_dtypes = stage_dtypes or {}

    def stage(self, name, spec, *ops):
        if self.stage_dtypes.get(name) == "f32":
            o32 = [np.asarray(o, dtype=np.float32) for o in ops]
            out = np.einsum(spec, *o32, optimize=True).astype(np.float64)
        else:
            out = np.asarray(contract(spec, *ops))
        return self(name, out)

    def __call__(self, name, x):
        x = np.asarray(x)
        if self.record is not None:
            self.record[name] = x.copy()
        h = self.hooks.get(name)
        return x if h is None else h(x)


def eager(method: Method, *args, hooks=None, record=None, stage_dtypes=None):
    out = method.fn(HookInj(hooks, record, stage_dtypes), *args)
    return float(np.asarray(out).reshape(-1)[0]) if np.ndim(out) else float(out)


def eager_array(method: Method, *args, hooks=None, record=None):
    return np.asarray(method.fn(HookInj(hooks, record), *args))


def solve_cc_hooked(res: Method, base, hooks, tol=1e-11):
    """Amplitudes with the site hooks applied inside every residual evaluation."""
    dl = base[3]

    def R(t):
        return eager_array(res, t, *base, hooks=hooks)

    t0 = -R(np.zeros_like(dl)) / dl
    return diis_fixed_point(R, _anti_np(t0), dl, tol)


def _hvp_setup(self):
    nb, ns = self.nb, len(self.sites)
    adj = ta.vjp(self.prog, wrt=range(nb, nb + ns))
    hv = ta.jvp(adj.program, wrt=range(nb, nb + ns))
    self._hv_adj, self._hv = adj, hv


def hessian_form(self, base, site, delta):
    """delta^T H delta for a perturbation of the site(s) (jvp of the vjp program):
    the second-order term of the energy is half of it. `site` is a name (delta an
    array) or None with `delta` a dict {site: array}."""
    if not hasattr(self, "_hv"):
        _hvp_setup(self)
    dd = {site: delta} if site is not None else delta
    tang = [np.zeros(s) for s in self.site_shapes]
    for n, a in dd.items():
        tang[self.site_names.index(n)] = a
    out = self._hv(*base, *self.zeros(), 1.0, *self._hv_adj.consts, *tang)
    tot = 0.0
    for n, a in dd.items():
        k = self.site_names.index(n)
        tot += float((np.asarray(out[k]) * a).sum())
    return tot


Method.hessian_form = hessian_form
