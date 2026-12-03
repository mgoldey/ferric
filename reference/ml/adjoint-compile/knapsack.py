"""(c) Knapsack allocation of approximations in RI-MP3 vs the best UNIFORM threshold.

    python knapsack.py MOL [coarse]

Decision variables (one option per variable; first-order error of each option from the
adjoint, second-order from jvp-of-vjp, costs from the IR's own FLOP counts):
  aux_oo, aux_ov, aux_vv : keep k_b of naux auxiliary directions of each DF block, the
                           directions ranked by that block's adjoint-weighted matrix
  f32_<stage>            : evaluate the contraction K / Lad / Oooo / Ring1 / Ring2 in float32
  t1                     : the first-order amplitudes screened (|t| < tau max|t|) or rank-cut
The plan with minimum modelled cost s.t. the summed |predicted error| <= tol is found by
exhaustive search (the option tables are small), then RE-RUN as one program with all
approximations applied together and its realised error compared with the certificate.
Baseline: the cheapest UNIFORM policy (one common NAF/Frobenius auxiliary space, one t1
screening threshold, float32 everywhere or not), chosen with the ACTUAL error (an oracle the
knapsack does not get).
"""

from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np

import approx
import progs
from cases import Case
from ferric.tensor_program import Program

STAGES = ("K", "Lad", "Oooo", "Ring1", "Ring2")
SPEC = {
    "K": "Pia,Pjb->ijab",
    "Lad": "Pac,Pbd,ijcd->ijab",
    "Oooo": "Pki,Plj,klab->ijab",
    "Ring1": "Pkc,Pjb,ikac->ijab",
    "Ring2": "Pkj,Pbc,ikac->ijab",
}
T1_CONSUMERS = ("Lad", "Oooo", "Ring1", "Ring2")
BLK = ("Boo", "Bov", "Bvv")
AUX_FRAC = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
SCREEN = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
RANKF = (0.9, 0.7, 0.5, 0.35, 0.25, 0.15)


class Setup:
    def __init__(self, mol, fast=False):
        self.case = c = Case(mol, "mp3")
        self.P, self.no, self.nv = c.naux, c.no, c.nv
        self.n, self.v = 2 * c.no, 2 * c.nv
        self.rec = {}
        self.e0 = progs.eager(c.m, *c.base, record=self.rec)
        e, self.gs, _ = c.m.adjoints(c.base)
        assert abs(e - self.e0) < 1e-10
        self.ks = sorted(
            {max(2, int(round(f * self.P))) for f in AUX_FRAC}, reverse=True
        )
        self.t1 = self.rec["t1"]
        self.nnz0 = int((np.abs(self.t1) > 1e-14).sum())
        self._flop_cache = {}
        # per-block adjoint-weighted bases
        self.U = {}
        for b in BLK:
            B = c.base[c.bidx[b]].reshape(self.P, -1)
            M = B @ self.gs[b].reshape(self.P, -1).T
            w, U = np.linalg.eigh(0.5 * (M + M.T))
            self.U[b] = U[:, np.argsort(-np.abs(w))]

    # ---- cost model -----------------------------------------------------
    def stage_flops(self, s, kdims):
        n, v = self.n, self.v
        kov, koo, kvv = kdims
        key = (
            s,
            kov if s in ("K", "Ring1") else None,
            koo if s in ("Oooo", "Ring2") else None,
            kvv if s in ("Lad", "Ring2") else None,
        )
        if key in self._flop_cache:
            return self._flop_cache[key]
        shp = {
            "K": [(kov, n, v), (kov, n, v)],
            "Lad": [(kvv, v, v), (kvv, v, v), (n, n, v, v)],
            "Oooo": [(koo, n, n), (koo, n, n), (n, n, v, v)],
            "Ring1": [(kov, n, v), (kov, n, v), (n, n, v, v)],
            # oo and vv live in different reduced aux bases: fold the k_oo x k_vv overlap
            # U_oo^T U_vv into the block with the larger rank, then contract over the smaller.
            "Ring2": [(min(koo, kvv), n, n), (min(koo, kvv), v, v), (n, n, v, v)],
        }[s]
        f = float(sum(op.flops for op in Program.from_contract(SPEC[s], *shp)._ops))
        if s == "Ring2" and koo != kvv:
            f += 2.0 * koo * kvv * (n * n if koo > kvv else v * v)
        self._flop_cache[key] = f
        return f

    def cost(self, kdims, f32, t1mult):
        tot = 0.0
        for s in STAGES:
            c = self.stage_flops(s, kdims)
            if s in T1_CONSUMERS:
                c *= t1mult
            if s in f32:
                c *= 0.5
            tot += c
        return tot

    # ---- applying a plan (everything at once) -------------------------------
    def project(self, ks, common=None):
        c = self.case
        base = list(c.base)
        for b, k in zip(BLK, ks):
            U = common if common is not None else self.U[b]
            Q = U[:, :k]
            base[c.bidx[b]] = np.einsum("PQ,Qxy->Pxy", Q @ Q.T, base[c.bidx[b]])
        return base

    def t1_fn(self, opt):
        if opt is None:
            return None, 1.0
        kind, val = opt
        if kind == "screen":
            tau = val * np.abs(self.t1).max()
            return (lambda t, tau=tau: np.where(np.abs(t) < tau, 0.0, t)), float(
                (np.abs(self.t1) >= tau).sum()
            ) / self.nnz0
        rows, frac = (0, 1), val
        fn = lambda t, frac=frac: approx.low_rank(t, rows, frac)[0]
        m = self.n * self.n
        nn = self.v * self.v
        k = max(1, int(np.ceil(frac * min(m, nn))))
        return fn, min(1.0, k * (m + nn) / (m * nn))

    def realise(self, ks, f32, t1opt, common=None):
        base = self.project(ks, common)
        fn, _ = self.t1_fn(t1opt)
        hooks = {"t1": fn} if fn else None
        sd = {s: "f32" for s in f32}
        return progs.eager(self.case.m, *base, hooks=hooks, stage_dtypes=sd) - self.e0

    # ---- option tables ---------------------------------------------------------
    def tables(self):
        c, m = self.case, self.case.m
        base, gs, rec = c.base, self.gs, self.rec
        T = {"aux": {}, "f32": {}, "t1": []}
        for b in BLK:
            rows = []
            for k in self.ks:
                Q = self.U[b][:, :k]
                B = base[c.bidx[b]]
                d = np.einsum("PQ,Qxy->Pxy", Q @ Q.T, B) - B
                p1 = float((gs[b] * d).sum())
                p2 = p1 + 0.5 * m.hessian_form(base, b, d) if k != self.P else 0.0
                rows.append((k, p1, p2))
            T["aux"][b] = rows
        for s in STAGES:
            r2 = {}
            progs.eager(m, *base, record=r2, stage_dtypes={s: "f32"})
            d = r2[s] - rec[s]
            p1 = float((gs[s] * d).sum())
            p2 = p1 + 0.5 * m.hessian_form(base, s, d)
            T["f32"][s] = (p1, p2)
        T["t1"].append((None, 0.0, 0.0, 1.0))
        opts = [("screen", x) for x in SCREEN] + [("rank", x) for x in RANKF]
        for o in opts:
            fn, mult = self.t1_fn(o)
            d = fn(self.t1) - self.t1
            p1 = float((gs["t1"] * d).sum())
            p2 = p1 + 0.5 * m.hessian_form(base, "t1", d)
            T["t1"].append((o, p1, p2, mult))
        return T


def plan_search(S, T, tol, order=1, allow_f32=True):
    """Minimum-cost plan with sum |predicted| <= tol, exhaustive but vectorised over
    (k_oo, k_ov, k_vv, t1 option) for each of the 32 float32 stage subsets.
    order 1: first-order error only; 2: first + half the jvp-of-vjp term, per option."""
    ix = 1 if order == 1 else 2
    ks = S.ks
    nk = len(ks)
    ea = {b: np.array([abs(r[ix]) for r in T["aux"][b]]) for b in BLK}
    et = np.array([abs(r[ix]) for r in T["t1"]])
    tm = np.array([r[3] for r in T["t1"]])
    ef = {s: abs(T["f32"][s][ix - 1 if order == 1 else 1]) for s in STAGES}
    fl = {s: np.zeros((nk, nk, nk)) for s in STAGES}  # index [i_oo, i_ov, i_vv]
    for a, b, c in itertools.product(range(nk), repeat=3):
        kd = (ks[b], ks[a], ks[c])
        for s in STAGES:
            fl[s][a, b, c] = S.stage_flops(s, kd)
    e_aux = (
        ea["Boo"][:, None, None] + ea["Bov"][None, :, None] + ea["Bvv"][None, None, :]
    )
    best = None
    subsets = (
        [()]
        if not allow_f32
        else [
            tuple(s for s, on in zip(STAGES, bits) if on)
            for bits in itertools.product((0, 1), repeat=5)
        ]
    )
    for fs in subsets:
        efs = sum(ef[s] for s in fs)
        cost = np.zeros((nk, nk, nk, len(tm)))
        for s in STAGES:
            m = (0.5 if s in fs else 1.0) * (tm if s in T1_CONSUMERS else 1.0)
            cost = cost + fl[s][..., None] * m
        err = e_aux[..., None] + efs + et
        cost = np.where(err <= tol, cost, np.inf)
        idx = np.unravel_index(np.argmin(cost), cost.shape)
        if np.isfinite(cost[idx]) and (best is None or cost[idx] < best[0]):
            a, b, c, j = idx
            best = (
                float(cost[idx]),
                (ks[a], ks[b], ks[c]),
                fs,
                T["t1"][j][0],
                float(err[idx]),
            )
    return best


def uniform_search(S, tol, coarse=False):
    """cheapest uniform policy by ACTUAL error: common Frobenius (G eigenvectors) or NAF (W) space of
    k directions for all blocks, one t1 screening threshold, float32 on all stages or off."""
    c = S.case
    P = S.P
    G = sum(
        c.base[c.bidx[b]].reshape(P, -1) @ c.base[c.bidx[b]].reshape(P, -1).T
        for b in BLK
    )
    ov = c.base[c.bidx["Bov"]].reshape(P, -1)
    Wm = ov @ ov.T
    bases = {
        "frob": np.linalg.eigh(G)[1][:, ::-1],
        "naf": np.linalg.eigh(Wm)[1][:, ::-1],
    }
    t1opts = [None] + [("screen", x) for x in SCREEN]
    res = []
    for bn, U in bases.items():
        for k in S.ks:
            for o in t1opts:
                for f32 in ((), STAGES):
                    err = S.realise((k, k, k), f32, o, common=U)
                    cost = S.cost((k, k, k), f32, S.t1_fn(o)[1])
                    res.append(
                        dict(basis=bn, k=k, t1=o, f32=bool(f32), err=err, cost=cost)
                    )
    return res


def best_of(res, tol, **filt):
    cand = [
        r
        for r in res
        if abs(r["err"]) <= tol and all(r[a] == b for a, b in filt.items())
    ]
    return min(cand, key=lambda r: r["cost"]) if cand else None


def main():
    mol = sys.argv[1]
    t0 = time.time()
    S = Setup(mol)
    print(f"setup {time.time() - t0:.0f}s", flush=True)
    T = S.tables()
    print(f"tables {time.time() - t0:.0f}s", flush=True)
    full = S.cost((S.P, S.P, S.P), (), 1.0)
    out = dict(
        mol=mol,
        e0=S.e0,
        naux=S.P,
        ks=S.ks,
        full_flops=full,
        tables={
            "aux": T["aux"],
            "f32": T["f32"],
            "t1": [(str(r[0]), r[1], r[2], r[3]) for r in T["t1"]],
        },
        plans={},
    )
    print(
        f"{mol}: modelled FLOPs of the exact program {full:.3e}; tables {time.time() - t0:.0f}s",
        flush=True,
    )
    import os

    uf = f"results/knap_uniform_{mol}.json"
    if os.path.exists(uf):
        uni = json.load(open(uf))
        for r in uni:
            r["t1"] = tuple(r["t1"]) if r["t1"] else None
    else:
        uni = uniform_search(S, 1e-4)
        json.dump(uni, open(uf, "w"))
    print(f"uniform grid {len(uni)} evaluated {time.time() - t0:.0f}s", flush=True)
    out["uniform_grid_n"] = len(uni)
    for tol in (1e-6, 1e-5):
        row = {}
        for label, kw in (("fp64+fp32 allowed", {}), ("fp64 only", {"f32": False})):
            allow = kw.get("f32", True)
            for order in (1, 2):
                pl = plan_search(S, T, tol, order, allow_f32=allow)
                print(
                    f"  search tol={tol:g} order={order} {label} {time.time() - t0:.0f}s",
                    flush=True,
                )
                if pl is None:
                    continue
                c, ks, fs, t1o, cert = pl
                real = S.realise(ks, fs, t1o)
                row[f"knapsack order{order} [{label}]"] = dict(
                    cost=c,
                    rel_cost=c / full,
                    ks=ks,
                    f32=fs,
                    t1=str(t1o),
                    certificate=cert,
                    realised=real,
                )
            bu = best_of(uni, tol, **kw)
            if bu:
                row[f"uniform [{label}]"] = dict(
                    cost=bu["cost"],
                    rel_cost=bu["cost"] / full,
                    basis=bu["basis"],
                    k=bu["k"],
                    t1=str(bu["t1"]),
                    f32=bu["f32"],
                    realised=bu["err"],
                )
        out["plans"][f"{tol:g}"] = row
        print(f"tol {tol:g} Eh", flush=True)
        for k, v in row.items():
            print(
                "  ",
                k,
                json.dumps(
                    {
                        a: (round(b, 4) if isinstance(b, float) else b)
                        for a, b in v.items()
                    }
                ),
                flush=True,
            )
    json.dump(out, open(f"results/knapsack_{mol}.json", "w"), indent=1, default=str)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
