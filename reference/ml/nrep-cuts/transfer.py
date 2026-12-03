"""Transfer of T2 slices: the top-m dual directions of block (kind,ci) found at geometry A, imposed as one PSD slice
V^T M_B V >= 0 at geometry B (valid at every geometry: V is just an operator subspace in the shared Loewdin frame).
usage: transfer.py SYSTEM A B1,B2,... KIND:CI M1,M2,..."""

import sys, json, numpy as np
import cutgen, oracle, nrep


def slice_from(items, kind, ci, m):
    vs = [t[3] for t in items if t[1] == kind and t[2] == ci][:m]
    return np.linalg.qr(np.array(vs).T)[0]


def main(name, A, Bs, kind, ci, ms):
    sA, pA, TA, itemsA, _ = oracle.dual_dirs(name, A)
    out = []
    for B in Bs:
        sB, pB, TB, itemsB, e_t2 = oracle.dual_dirs(name, B)
        ref = cutgen.reference(name, B, sB, pB, TB)
        e0, e1 = ref["e_dqg"], ref["e_t2"]
        for m in ms:
            row = dict(A=A, B=B, m=m, gap_mEh=1e3 * (e1 - e0))
            rng = np.random.default_rng(m)
            d = len(TB.classes[ci])
            for tag, V in (
                ("transfer", slice_from(itemsA, kind, ci, m)),
                ("own", slice_from(itemsB, kind, ci, m)),
                (
                    "random",
                    np.linalg.qr(
                        TB.W[ci] @ rng.standard_normal((TB.W[ci].shape[1], m))
                    )[0],
                ),
            ):
                try:
                    r = nrep.solve_master(pB, TB, subspaces=[(kind, ci, V)])
                    row[tag] = (r["e"] - e0) / (e1 - e0)
                    row[tag + "_st"] = r["status"]
                except Exception:
                    row[tag] = None
            print(json.dumps(row), flush=True)
            out.append(row)
    json.dump(out, open(f"{cutgen.CACHE}/transfer_{name}_{A:.3f}_{kind}{ci}.json", "w"))


if __name__ == "__main__":
    a = sys.argv
    main(
        a[1],
        float(a[2]),
        [float(v) for v in a[3].split(",")],
        a[4].split(":")[0],
        int(a[4].split(":")[1]),
        [int(v) for v in a[5].split(",")],
    )
