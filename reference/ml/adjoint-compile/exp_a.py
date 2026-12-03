"""(a) Predicted vs actual first-order error of random single-site approximations.

    python exp_a.py MOL METHOD [N] [SEED]      METHOD in mp2 | mp3 | lccd | ccd

For each trial one named intermediate (site) of the traced program is replaced by a
random approximation (mantissa rounding incl. float32, truncated SVD of a random
matricization, element screening, slab screening). Predicted: <Xbar, dX> with Xbar the
adjoint of the site (explicit methods: vjp; lccd/ccd: Lagrangian with Lambda from the
implicit solve). Actual: the method re-run with the approximation applied (inside
every iteration for lccd/ccd). Second-order: 1/2 dX^T H dX by jvp-of-vjp (explicit).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import approx
import common
import progs


def r2(pred, act):
    pred, act = np.asarray(pred), np.asarray(act)
    ss = ((act - act.mean()) ** 2).sum()
    return float(1 - ((act - pred) ** 2).sum() / ss) if ss > 0 else float("nan")


def _stats(rs, key="pred1"):
    p = np.array([r[key] for r in rs])
    a = np.array([r["actual"] for r in rs])
    ratio = np.abs(a) / np.maximum(np.abs(p), 1e-12)  # >1: first-order UNDERestimates
    return dict(
        n=len(rs),
        R2=r2(p, a),
        under3x=float((ratio > 3).mean()),
        over3x=float((ratio < 1 / 3).mean()),
        max_under=float(ratio.max()),
        median_ratio=float(np.median(ratio)),
        sign_ok=float((np.sign(p) == np.sign(a)).mean()),
    )


SELECTIONS = {
    "actual in [1e-8,1e-4)": lambda r: 1e-8 <= abs(r["actual"]) < 1e-4,
    "pred1 in [1e-8,1e-4)": lambda r: 1e-8 <= abs(r["pred1"]) < 1e-4,
    "rel<1e-2 & actual>=1e-8": lambda r: r["rel"] < 1e-2 and abs(r["actual"]) >= 1e-8,
    "rel>=1e-2 & actual>=1e-8": lambda r: r["rel"] >= 1e-2 and abs(r["actual"]) >= 1e-8,
    "all actual>=1e-8": lambda r: abs(r["actual"]) >= 1e-8,
}


def summarize(rows, label=""):
    out = {"n_diverged": sum(1 for r in rows if r.get("diverged"))}
    rows = [r for r in rows if not r.get("diverged")]
    for name, sel in SELECTIONS.items():
        rs = [r for r in rows if sel(r)]
        if len(rs) < 3:
            continue
        d = dict(first=_stats(rs, "pred1"))
        if "pred2" in rs[0]:
            d["second"] = _stats(rs, "pred2")
        out[name] = d
    kinds = {}
    for k in ("fp", "rank", "screen", "slab"):
        rs = [r for r in rows if r["kind"] == k and 1e-8 <= abs(r["actual"]) < 1e-4]
        if len(rs) >= 3:
            kinds[k] = dict(
                first=_stats(rs, "pred1"),
                **({"second": _stats(rs, "pred2")} if "pred2" in rs[0] else {}),
            )
    out["by kind, actual in [1e-8,1e-4)"] = kinds
    return out


def run_explicit(mol, meth, n, seed):
    d = common.load(mol)
    no, nv, P = d["no"], d["nv"], d["naux"]
    if meth == "mp2":
        m, base = progs.mp2_method(no, nv, P), progs.mp2_base(d)
    else:
        m, base = progs.mp3_method(no, nv, P), progs.so_base(d)
    rec = {}
    progs.eager(m, *base, record=rec)
    e0, gs, _ = m.adjoints(base)
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for k in range(n):
        site = m.site_names[int(rng.integers(len(m.site_names)))]
        x = rec[site]
        kind, params, fn = approx.random_approx(rng, x)
        dx = fn(x) - x
        ds = m.zeros()
        ds[m.site_names.index(site)] = dx
        actual = m.energy(base, ds) - e0
        pred1 = float((gs[site] * dx).sum())
        pred2 = pred1 + 0.5 * m.hessian_form(base, site, dx)
        rows.append(
            dict(
                site=site,
                kind=kind,
                params={
                    a: (b if not isinstance(b, np.generic) else b.item())
                    for a, b in params.items()
                },
                rel=float(np.linalg.norm(dx) / np.linalg.norm(x)),
                pred1=pred1,
                pred2=pred2,
                actual=actual,
            )
        )
    return e0, rows, time.time() - t0


def run_implicit(mol, meth, n, seed):
    d = common.load(mol, with_cc=True)
    no, nv, P = d["no"], d["nv"], d["naux"]
    quad = meth == "ccd"
    res, en = progs.cc_methods(no, nv, P, quad)
    base = progs.so_base(d)
    t = progs.solve_cc(res, base)
    imp = progs.Implicit(res, en)
    val, gtot, gnaive, lam = imp.gradient(t, base)
    nb = len(base)
    rec = {}
    progs.eager_array(res, t, *base, record=rec)
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for k in range(n):
        site = res.site_names[int(rng.integers(len(res.site_names)))]
        j = res.site_names.index(site)
        x = rec[site]
        kind, params, fn = approx.random_approx(rng, x)
        dx = fn(x) - x
        hooks = {site: fn}
        try:
            t2 = progs.solve_cc_hooked(res, base, hooks)
        except RuntimeError:  # the approximated residual has no converged solution
            rows.append(
                dict(
                    site=site,
                    kind=kind,
                    diverged=True,
                    pred1=0.0,
                    naive=0.0,
                    actual=float("nan"),
                    rel=0.0,
                    params={},
                )
            )
            continue
        actual = progs.eager(en, t2, *base, hooks=hooks) - val
        pred1 = float((gtot[nb + j] * dx).sum())
        naive = float((gnaive[nb + j] * dx).sum())
        rows.append(
            dict(
                site=site,
                kind=kind,
                params={
                    a: (b if not isinstance(b, np.generic) else b.item())
                    for a, b in params.items()
                },
                rel=float(np.linalg.norm(dx) / np.linalg.norm(x)),
                pred1=pred1,
                naive=naive,
                actual=actual,
            )
        )
    return val, rows, time.time() - t0


def main():
    mol, meth = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if meth in ("mp2", "mp3"):
        e0, rows, dt = run_explicit(mol, meth, n, seed)
    else:
        e0, rows, dt = run_implicit(mol, meth, n, seed)
    s = summarize(rows)
    if "naive" in rows[0]:
        nv_rows = [dict(r, pred1=r["naive"]) for r in rows]
        s["naive_fixed_t_all"] = summarize(nv_rows)
    f = f"results/exp_a_{mol}_{meth}.json"
    json.dump(
        dict(
            mol=mol,
            method=meth,
            e0=e0,
            n=n,
            seed=seed,
            seconds=dt,
            summary=s,
            rows=rows,
        ),
        open(f, "w"),
        indent=1,
    )
    print(f"{mol} {meth} E={e0:.8f} n={n} {dt:.0f}s -> {f}")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
