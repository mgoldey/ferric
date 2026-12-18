"""Reference labels: for each geometry, FCI (ferric full-space CASCI), the DQG optimum from a
cvxpy/Clarabel solve, the optimal dual Y* (Loewdin-AO frame), the Y=0 (P-only) bound.
Cached per geometry in $LABELS/<sys>_<x>.npz so a crash loses nothing.
usage: gen_labels.py SYSTEM x0 x1 step"""

import os, sys, time, numpy as np
import dualcert as dc, systems as S, refsdp

OUT = os.environ.get("LABELS", "/home/user/ferric-ml/ms-dual-cert/labels")
os.makedirs(OUT, exist_ok=True)


def label(name, x, frame="lowdin"):
    f = f"{OUT}/{name}_{frame}_{x:.3f}.npz"
    if os.path.exists(f):
        return dict(np.load(f))
    s = S.system(name, x, with_rdm=False, frame=frame)
    prob = S.problem(s)
    out = refsdp.solve(prob)
    YQ, YG = out["YQ"], out["YG"]
    b = dc.bound(prob, YQ, YG)
    d = dict(
        x=x,
        e_fci=s["e_fci"],
        e_hf=s["e_hf"],
        e_dqg=out["e"],
        e_dual=b,
        e_p=dc.bound(prob, None, None),
        YQ=YQ,
        YG=YG,
        t=out["time"],
        status=out["status"],
    )
    np.savez_compressed(f, **d)
    return d


if __name__ == "__main__":
    name = sys.argv[1]
    x0, x1, st = map(float, sys.argv[2:5])
    for x in np.arange(x0, x1 + 1e-9, st):
        d = label(name, float(round(x, 4)))
        print(
            "%s x=%.3f E_FCI=%.8f E_DQG=%.8f dual@Y*=%.8f P-only=%.8f gap_DQG=%.3f mEh  t=%.0fs %s"
            % (
                name,
                x,
                d["e_fci"],
                d["e_dqg"],
                d["e_dual"],
                d["e_p"],
                1e3 * (d["e_fci"] - d["e_dqg"]),
                d["t"],
                d["status"],
            ),
            flush=True,
        )
