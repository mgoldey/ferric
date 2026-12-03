import json, glob, numpy as np
from kept import kept


def env_kept(xs, errs, tol):
    """smallest compression parameter (xs ascending in 'size') s.t. |err|<=tol for all larger."""
    order = np.argsort(xs)
    xs = np.array(xs)[order]
    errs = np.abs(np.array(errs))[order]
    k = len(xs)
    while k > 0 and errs[k - 1] <= tol:
        k -= 1
    return xs[k] if k < len(xs) else None


def summarize(name, basis="cc-pvdz", tols=(1e-3, 1e-4, 1e-5)):
    r = json.load(open(f"results/exp3_{name}_{basis}.json"))
    o, v, naux = r["o"], r["v"], r["naux"]
    out = {}
    for t in tols:
        row = {}
        row["pdep"] = env_kept(
            [x["frac"] for x in r["pdep"]], [x["err"] for x in r["pdep"]], t
        )
        row["naf"] = env_kept(
            [x["frac"] for x in r["naf"]], [x["err"] for x in r["naf"]], t
        )
        f = env_kept([x["frac"] for x in r["fno"]], [x["err"] for x in r["fno"]], t)
        row["fno_nv"] = f
        # PNO: parameter = tcut descending is 'tighter'; use s2 ratio as the size
        for key, lab in (("err", "pno"), ("err_corr", "pnoc")):
            xs = [x["s2"] / x["full2"] for x in r["pno"]]
            es = [x[key] for x in r["pno"]]
            row[lab] = env_kept(xs, es, t)
            xs4 = [x["s4"] / x["full4"] for x in r["pno"]]
            row[lab + "4"] = env_kept(xs4, es, t)
            row[lab + "n"] = env_kept([x["n_mean"] / v for x in r["pno"]], es, t)
        out[t] = row
    return r, out


if __name__ == "__main__":
    for name, basis in (
        ("h2o", "cc-pvdz"),
        ("nh3", "cc-pvdz"),
        ("water2", "cc-pvdz"),
        ("water3", "cc-pvdz"),
        ("water4", "cc-pvdz"),
        ("alk2", "cc-pvdz"),
        ("alk4", "cc-pvdz"),
        ("h2o", "cc-pvtz"),
    ):
        r, out = summarize(name, basis)
        print(name, basis, "naux", r["naux"], "o", r["o"], "v", r["v"], "ref", r["ref"])
        for t, row in out.items():
            print(
                "  tol",
                t,
                {
                    k: (None if x is None else round(float(x), 3))
                    for k, x in row.items()
                },
            )
