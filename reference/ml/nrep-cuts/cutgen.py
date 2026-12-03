"""Greedy cut generation for the T2 cone on top of DQG (+Gamma3 with spin-resolved contraction).
usage: cutgen.py SYSTEM X [batch=1] [maxcuts=60] [mode=scalar|rank]
Writes cache/<system>_<x>_<mode>_b<batch>.json (+ .npz with the cut operators)."""

import sys, os, json, time, numpy as np
import systems as S, nrep

CACHE = "/home/user/ferric-ml/ms-nrep-cuts/cache" + (
    ("_" + os.environ["NREP_TAG"]) if os.environ.get("NREP_TAG") else ""
)
os.makedirs(CACHE, exist_ok=True)


def load(name, x):
    s = S.system(name, x, frame="lowdin")
    prob = S.problem(s)
    return s, prob, nrep.T2Space(prob.sp)


def reference(name, x, s, prob, T2):
    """E_DQG, E_DQGT2 (full M1+M2), cached."""
    f = f"{CACHE}/ref_{name}_{x:.3f}.json"
    if os.path.exists(f):
        return json.load(open(f))
    r0 = nrep.solve_master(prob, T2)
    r1 = nrep.solve_master(prob, T2, full=("M1", "M2"))
    d = dict(
        system=name,
        x=x,
        e_fci=s["e_fci"],
        e_dqg=r0["e"],
        e_t2=r1["e"],
        st_dqg=r0["status"],
        st_t2=r1["status"],
        t_t2=r1["time"],
        dims=T2.dims(),
        nnull=T2.nnull,
    )
    json.dump(d, open(f, "w"))
    return d


def violations(T2, z, tol=1e-6):
    out = []
    for (kind, ci), (w, U) in nrep.min_eigs(T2, z).items():
        for k in range(len(w)):
            if w[k] < -tol:
                out.append((w[k], kind, ci, U[:, k]))
    out.sort(key=lambda t: t[0])
    return out


def run(name, x, batch=1, maxcuts=60, mode="scalar", tol_viol=1e-6, target=0.99):
    s, prob, T2 = load(name, x)
    ref = reference(name, x, s, prob, T2)
    e0, e1 = ref["e_dqg"], ref["e_t2"]
    cuts, subs = [], {}
    hist = []
    r = nrep.solve_master(prob, T2)
    hist.append(dict(ncuts=0, e=r["e"], frac=0.0, st=r["status"], t=r["time"]))
    while True:
        vio = violations(T2, r["z"], tol_viol)
        if not vio or len(cuts) >= maxcuts:
            break
        new = vio[:batch]
        if mode == "scalar":
            cuts += [(k, c, v) for _, k, c, v in new]
            r = nrep.solve_master(prob, T2, cuts=cuts)
            nc = len(cuts)
        else:  # rank: append directions to per-(kind,class) subspaces, one PSD constraint each
            for _, k, c, v in new:
                subs.setdefault((k, c), []).append(v)
            sl = []
            for (k, c), vs in subs.items():
                Q, _ = np.linalg.qr(np.array(vs).T)
                sl.append((k, c, Q))
            r = nrep.solve_master(prob, T2, subspaces=sl)
            nc = sum(len(v) for v in subs.values())
        frac = (r["e"] - e0) / (e1 - e0) if e1 != e0 else float("nan")
        hist.append(
            dict(
                ncuts=nc,
                e=r["e"],
                frac=frac,
                st=r["status"],
                t=r["time"],
                worst=float(vio[0][0]),
                nviol=len(vio),
            )
        )
        print(
            name,
            x,
            mode,
            batch,
            "cuts",
            nc,
            "E %.8f" % r["e"],
            "frac %.3f" % frac,
            "worst eig %.2e" % vio[0][0],
            "nviol",
            len(vio),
            r["status"],
            "%.1fs" % r["time"],
            flush=True,
        )
        if frac >= target:
            break
    tag = f"{name}_{x:.3f}_{mode}_b{batch}"
    json.dump(
        dict(ref=ref, hist=hist, T2dim=sum(T2.dims())), open(f"{CACHE}/{tag}.json", "w")
    )
    if mode == "scalar":
        np.savez(
            f"{CACHE}/{tag}.npz",
            kinds=[c[0] for c in cuts],
            cls=[c[1] for c in cuts],
            vecs=np.array([c[2] for c in cuts], dtype=object),
            allow_pickle=True,
        )
    else:
        np.savez(
            f"{CACHE}/{tag}.npz",
            **{f"{k}_{c}": np.array(v) for (k, c), v in subs.items()},
        )
    return hist


if __name__ == "__main__":
    a = sys.argv
    run(
        a[1],
        float(a[2]),
        int(a[3]) if len(a) > 3 else 1,
        int(a[4]) if len(a) > 4 else 60,
        a[5] if len(a) > 5 else "scalar",
    )
