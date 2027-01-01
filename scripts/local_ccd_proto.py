#!/usr/bin/env python3
"""Local (amplitude-threshold) closed-shell CCD on ferric's blocks: prototype.

Equations: book/src/16-coupled-cluster/13-local-ccd.md, proved by
scripts/cc_local_ccd_sympy.py. Amplitudes are kept dense (no, no, nv, nv) and
masked, so this measures errors and kept counts, not speed.

The mask is the sharp test |(ia|jb)| > eps or |(ib|ja)| > eps on the localized
integrals (no smooth switch, no Fock-propagated screen).

Where the quadratic and ring intermediates may live (`domain`):
  "none"   amplitudes masked, every intermediate dense;
  "pair"   every compound matrix (V, J, M, W1, W2 and the products) kept only
           where the pair (ij) is kept and a, b are in its virtual domain;
  "mask"   every compound matrix kept only on the amplitude mask itself.
At eps = 0 all three are canonical CCD.

    python scripts/local_ccd_proto.py testdata/molecules/water.xyz cc-pvdz \
        --eps 0 1e-4 --method ccd linlccd
"""

import argparse
import json
import sys
import time

import numpy as np

import ferric

METHODS = ("ccd", "lccd", "linlccd")


class System:
    """Localized integrals of one molecule."""

    def __init__(
        self, xyz, basis, aux, frozen_core=0, localization="boys", lambda_boys=10.0
    ):
        mol = ferric.Molecule.from_xyz(xyz)
        bs = ferric.BasisSet.bundled(basis)
        ax = ferric.BasisSet.bundled(aux)
        rhf = ferric.run_rhf(mol, bs, energy_conv=1e-11, density_conv=1e-9)
        ints = ferric.AoIntegrals(mol, bs)
        if localization != "boys":
            lambda_boys = 0.0
        sp = ferric.LocalizedSpaces(
            ints,
            rhf,
            frozen_core=frozen_core,
            lambda_boys=lambda_boys,
            # builds older than the setting have no such keyword
            **({} if localization == "boys" else {"localization": localization}),
        )
        co, cv = sp.c_occ, sp.c_vir
        self.mol, self.bs, self.aux, self.rhf = mol, bs, ax, rhf
        self.no, self.nv = sp.n_occ, sp.n_vir
        self.foo, self.fvv = np.array(sp.f_oo), np.array(sp.f_vv)
        self.bov = ints.df_mo(ax, co, cv)
        self.boo = ints.df_mo(ax, co, co)
        self.bvv = ints.df_mo(ax, cv, cv)
        no, nv = self.no, self.nv
        b = self.bov.reshape(len(self.bov), no * nv)
        self.V = b.T @ b  # (ia|jb) at [ia, jb]
        self.Vx = swapv(self.V, no, nv)  # (ib|ja)
        boo = self.boo.reshape(len(self.boo), no * no)
        bvv = self.bvv.reshape(len(self.bvv), nv * nv)
        self.oooo = (boo.T @ boo).reshape(no, no, no, no)  # (ij|kl)
        j = (boo.T @ bvv).reshape(no, no, nv, nv)  # (ij|ab)
        self.J = j.transpose(0, 2, 1, 3).reshape(no * nv, no * nv)
        # (ac|bd) at [cd, ab]
        g = (bvv.T @ bvv).reshape(nv, nv, nv, nv)
        self.pp = g.transpose(1, 3, 0, 2).reshape(nv * nv, nv * nv)
        # semicanonical rotations, for the preconditioner
        self.eo, self.uo = np.linalg.eigh(self.foo)
        self.ev, self.uv = np.linalg.eigh(self.fvv)


def precondition(sys_, R):
    """R / (canonical denominator), taken in the semicanonical basis."""
    no, nv = sys_.no, sys_.nv
    u = np.kron(sys_.uo, sys_.uv)
    e = (sys_.ev[None, :] - sys_.eo[:, None]).reshape(no * nv)
    return u @ ((u.T @ R @ u) / (e[:, None] + e[None, :])) @ u.T


def swapv(x, no, nv):
    """S(X)[ia,jb] = X[ib,ja]."""
    return x.reshape(no, nv, no, nv).transpose(0, 3, 2, 1).reshape(no * nv, no * nv)


def masks(sys_, eps, domain):
    """(amplitude mask, intermediate mask) as compound matrices; None = all."""
    no, nv = sys_.no, sys_.nv
    if eps == 0.0:
        return np.ones((no * nv, no * nv), bool), None
    keep = (np.abs(sys_.V) > eps) | (np.abs(sys_.Vx) > eps)
    if domain == "none":
        return keep, None
    if domain == "mask":
        return keep, keep
    k4 = keep.reshape(no, nv, no, nv)
    first = k4.any(axis=3)  # [i, a, j]: a has a kept partner in (ij)
    dom = (first | first.transpose(2, 1, 0)).transpose(0, 2, 1)  # [i, j, a]
    inter = dom[:, :, :, None] & dom[:, :, None, :]  # [i, j, a, b]
    return keep, inter.transpose(0, 2, 1, 3).reshape(no * nv, no * nv)


def residual(sys_, T, method, V, J, cut):
    """The residual of `method` at the compound amplitudes T."""
    no, nv = sys_.no, sys_.nv
    d = no * nv
    t = T.reshape(no, nv, no, nv).transpose(0, 2, 1, 3)  # t[i,j,a,b]
    Tx = swapv(T, no, nv)
    U = 2 * T - Tx
    # Fock and ladders
    r = np.einsum("ac,ijcb->ijab", sys_.fvv, t, optimize=True)
    r -= np.einsum("ik,kjab->ijab", sys_.foo, t, optimize=True)
    r = r + r.transpose(1, 0, 3, 2)
    w = sys_.oooo.transpose(0, 2, 1, 3)  # [k,l,i,j] = (ki|lj)
    if method == "ccd":
        # sum_cd (kc|ld) t_ij^cd at [kl, ij]
        v_klcd = (
            cut(V)
            .reshape(no, nv, no, nv)
            .transpose(0, 2, 1, 3)
            .reshape(no * no, nv * nv)
        )
        g = v_klcd @ t.reshape(no * no, nv * nv).T
        w = w + g.reshape(no, no, no, no)
    r += (w.reshape(no * no, no * no).T @ t.reshape(no * no, nv * nv)).reshape(
        no, no, nv, nv
    )
    # particle ladder: sum_cd (ac|bd) t_ij^cd
    r += (t.reshape(no * no, nv * nv) @ sys_.pp).reshape(no, no, nv, nv)
    out = r.transpose(0, 2, 1, 3).reshape(d, d) + V
    if method == "lccd":
        x = cut(V @ U) - cut(J @ T) - swapv(cut(J @ Tx), no, nv)
        out += x + x.T
    elif method == "ccd":
        Vx = swapv(V, no, nv)
        M = cut(U @ V)
        W1 = V + 0.5 * (M - cut(T @ Vx))
        W2 = J - 0.5 * cut(Tx @ Vx)
        m4 = M.reshape(no, nv, no, nv)
        fvv = -np.einsum("kakc->ac", m4)
        foo = np.einsum("ickc->ik", m4).T  # foo[k,i]
        t4 = T.reshape(no, nv, no, nv)
        x = np.einsum("ac,icjb->iajb", fvv, t4, optimize=True)
        x -= np.einsum("ki,kajb->iajb", foo, t4, optimize=True)
        x = x.reshape(d, d) + cut(W1 @ U) - cut(W2 @ T) - swapv(cut(W2 @ Tx), no, nv)
        out += x + x.T
    return out


def solve(
    sys_, eps, method, domain="pair", tol=1e-10, max_iter=100, diis=8, guess=None
):
    """Energy, kept fraction and iterations of `method` at threshold eps."""
    no, nv = sys_.no, sys_.nv
    keep, inter = masks(sys_, eps, domain)
    V, J = sys_.V, sys_.J
    if inter is not None:
        V, J = V * inter, J * inter

    def cut(x):
        return x if inter is None else x * inter

    # the energy and the driver use the unrestricted V on the amplitude mask
    if guess is None:
        T = np.where(keep, -precondition(sys_, sys_.V), 0.0)
    else:
        T = guess * keep
    hist_t, hist_r = [], []
    for it in range(max_iter):
        R = residual(sys_, T, method, V, J, cut)
        R = np.where(keep, R, 0.0)
        rnorm = np.abs(R).max()
        if rnorm < tol:
            break
        step = np.where(keep, precondition(sys_, R), 0.0)
        hist_t.append(T - step)
        hist_r.append(step)
        if len(hist_t) > diis:
            hist_t.pop(0)
            hist_r.pop(0)
        n = len(hist_t)
        a = -np.ones((n + 1, n + 1))
        a[n, n] = 0
        for p in range(n):
            for q in range(p, n):
                a[p, q] = a[q, p] = np.vdot(hist_r[p], hist_r[q])
        rhs = np.zeros(n + 1)
        rhs[n] = -1
        c = np.linalg.lstsq(a, rhs, rcond=None)[0][:n]
        T = sum(ci * ti for ci, ti in zip(c, hist_t))
    else:
        raise RuntimeError(f"{method} eps={eps} did not converge: |R| = {rnorm:.1e}")
    U = 2 * T - swapv(T, no, nv)
    return {
        "method": method,
        "eps": eps,
        "domain": domain,
        "e_corr": float(np.vdot(sys_.V, U)),
        "kept": int(keep.sum()),
        "kept_fraction": float(keep.mean()),
        "iterations": it,
        "T": T,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xyz")
    ap.add_argument("basis")
    ap.add_argument("--aux", default=None)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0])
    ap.add_argument("--method", nargs="+", default=["ccd"], choices=METHODS)
    ap.add_argument("--domain", default="pair", choices=("none", "pair", "mask"))
    ap.add_argument("--frozen-core", type=int, default=0)
    ap.add_argument("--localization", default="boys")
    ap.add_argument("--json", help="append one JSON line per result to this file")
    args = ap.parse_args(argv)
    aux = args.aux or {"6-31g": "cc-pvdz-ri"}.get(
        args.basis.lower(), f"{args.basis}-ri"
    )
    s = System(args.xyz, args.basis, aux, args.frozen_core, args.localization)
    print(f"# {args.xyz} {args.basis}/{aux} no={s.no} nv={s.nv} fc={args.frozen_core}")
    for method in args.method:
        for eps in args.eps:
            t0 = time.time()
            try:
                res = solve(s, eps, method, args.domain)
            except RuntimeError as err:  # recorded; the other points still run
                print(f"{method:8s} eps={eps:8.1e} FAILED: {err}", flush=True)
                continue
            res.pop("T")
            res.update(
                xyz=args.xyz,
                basis=args.basis,
                aux=aux,
                no=s.no,
                nv=s.nv,
                frozen_core=args.frozen_core,
                localization=args.localization,
                seconds=round(time.time() - t0, 1),
            )
            print(
                f"{method:8s} eps={eps:8.1e} E={res['e_corr']:.10f} "
                f"kept={res['kept_fraction']:.4f} it={res['iterations']} {res['seconds']}s",
                flush=True,
            )
            if args.json:
                with open(args.json, "a") as fh:
                    fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    sys.exit(main())
