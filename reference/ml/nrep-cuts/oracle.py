"""Oracle direction selection from the optimal dual of the FULL DQG+T2 problem.
The multiplier of each T2 PSD constraint is Y_k >= 0; its eigenvectors (weighted by eigenvalue) are the
operators O_j that the optimum actually uses.  Adding only the top-m of them (as scalar cuts <O+O> >= 0, or as one
PSD slice V^T M V >= 0 per block) is the BEST CASE for a cut generator: it knows the answer.
usage: oracle.py SYSTEM X  -> cache/oracle_<system>_<x>.npz (dual eigen-decomposition) and json of the m-sweep."""

import sys, json, os, numpy as np
import cutgen, nrep, systems as S


def dual_dirs(name, x):
    f = f"{cutgen.CACHE}/dual_{name}_{x:.3f}.npz"
    s, prob, T2 = cutgen.load(name, x)
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return s, prob, T2, list(z["items"]), float(z["e_t2"])
    r = nrep.solve_master(prob, T2, full=("M1", "M2"))
    rf = f"{cutgen.CACHE}/ref_{name}_{x:.3f}.json"
    if not os.path.exists(rf):
        r0 = nrep.solve_master(prob, T2)
        json.dump(
            dict(
                system=name,
                x=x,
                e_fci=s["e_fci"],
                e_dqg=r0["e"],
                e_t2=r["e"],
                st_dqg=r0["status"],
                st_t2=r["status"],
                t_t2=r["time"],
                dims=T2.dims(),
                nnull=T2.nnull,
            ),
            open(rf, "w"),
        )
    items = []  # (mu, kind, ci, lifted vector)
    for (kind, ci), Y in r["duals"].items():
        Y = 0.5 * (Y + Y.T)
        w, U = np.linalg.eigh(Y)
        W = T2.W[ci]
        for j in range(len(w)):
            items.append((float(w[j]), kind, ci, W @ U[:, j]))
    items.sort(key=lambda t: -t[0])
    np.savez(f, items=np.array(items, dtype=object), e_t2=r["e"], status=r["status"])
    return s, prob, T2, items, r["e"]


def sweep(
    name,
    x,
    ms=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192),
    order="dual",
    tag="",
    only=None,
):
    s, prob, T2, items, e_t2 = dual_dirs(name, x)
    ref = cutgen.reference(name, x, s, prob, T2)
    e0, e1 = ref["e_dqg"], ref["e_t2"]
    if only is not None:
        items = [t for t in items if (t[1], t[2]) in only]
    if order == "random":
        rng = np.random.default_rng(0)
        items = [items[i] for i in rng.permutation(len(items))]
    mu = np.array([t[0] for t in items])
    print(
        name,
        x,
        "dual eigenvalue mass: total %.4g; top-1 %.3g; #>1e-6*max: %d; #>1e-3*max: %d; of %d"
        % (
            mu[mu > 0].sum(),
            mu[0],
            (mu > 1e-6 * mu[0]).sum(),
            (mu > 1e-3 * mu[0]).sum(),
            len(mu),
        ),
        flush=True,
    )
    out = []
    for m in ms:
        top = items[:m]
        cuts = [(k, c, v) for _, k, c, v in top]
        try:
            r1 = nrep.solve_master(prob, T2, cuts=cuts)
        except Exception as e:
            r1 = dict(e=float("nan"), status="FAILED")
        subs = {}
        for _, k, c, v in top:
            subs.setdefault((k, c), []).append(v)
        sl = [(k, c, np.linalg.qr(np.array(v).T)[0]) for (k, c), v in subs.items()]
        try:
            r2 = nrep.solve_master(prob, T2, subspaces=sl)
        except Exception as e:
            r2 = dict(e=float("nan"), status="FAILED")
        f1 = (r1["e"] - e0) / (e1 - e0)
        f2 = (r2["e"] - e0) / (e1 - e0)
        out.append(
            dict(
                m=m,
                frac_scalar=f1,
                frac_slice=f2,
                e_scalar=r1["e"],
                e_slice=r2["e"],
                st=(r1["status"], r2["status"]),
            )
        )
        print(
            name,
            x,
            "m=%d scalar frac %.3f  PSD-slice frac %.3f" % (m, f1, f2),
            r1["status"],
            r2["status"],
            flush=True,
        )
        if f1 > 0.995 and f2 > 0.995:
            break
    json.dump(
        dict(ref=ref, mu_top=mu[:20].tolist(), sweep=out),
        open(f"{cutgen.CACHE}/oracle_{name}_{x:.3f}{tag}.json", "w"),
    )


if __name__ == "__main__":
    ms = (
        tuple(int(v) for v in sys.argv[3].split(","))
        if len(sys.argv) > 3
        else (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
    )
    order = sys.argv[4] if len(sys.argv) > 4 else "dual"
    only = None
    tag = "" if order == "dual" and len(sys.argv) <= 3 else f"_{order}_{ms[0]}_{ms[-1]}"
    if len(sys.argv) > 5:  # e.g. M1:1,M2:2
        only = {(p.split(":")[0], int(p.split(":")[1])) for p in sys.argv[5].split(",")}
        tag += "_only_" + sys.argv[5].replace(":", "").replace(",", "_")
    sweep(sys.argv[1], float(sys.argv[2]), ms, order, tag, only)
