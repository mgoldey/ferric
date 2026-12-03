import json, sys, numpy as np


def kept(Ms, errs, tol):
    """smallest M such that |err| <= tol for every scanned M' >= M."""
    errs = np.abs(np.array(errs))
    ok = errs <= tol
    k = len(Ms)
    while k > 0 and ok[k - 1]:
        k -= 1
    return Ms[k] if k < len(Ms) else None


COMP = ["dir", "exch", "mp2", "rpa"]


def table(path, tols=(1e-3, 1e-4, 1e-5, 1e-6)):
    r = json.load(open(path))
    out = {}
    for lab, rows in r["curves"].items():
        rows = np.array(rows)
        out[lab] = {
            c: {t: kept([int(x) for x in rows[:, 0]], rows[:, 1 + i], t) for t in tols}
            for i, c in enumerate(COMP)
        }
    return r, out


if __name__ == "__main__":
    r, out = table(sys.argv[1])
    print(
        r["name"], r["basis"], "naux", r["naux"], "nocc", r["nocc"], "nvir", r["nvir"]
    )
    for c in COMP:
        print("component", c, " M kept at |dE| <= 1e-3 / 1e-4 / 1e-5 / 1e-6 Eh")
        for lab, o in out.items():
            print(f"  {lab:22s}", [o[c][t] for t in o[c]])
