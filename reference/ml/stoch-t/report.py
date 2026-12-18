"""Markdown tables from results/study_<n>.json.   usage: report.py [n ...]"""

import json, sys, numpy as np

ns = sys.argv[1:] or ["1", "2", "3", "4"]


def load(n):
    return json.load(open("results/study_%s.json" % n))


def table(n, frac, base=("uniform", "IS[mp2]", "IS[tv]", "semi IS[tv]")):
    d = load(n)
    rows = [r for r in d["rows"] if abs(r["frac"] - frac) < 1e-9]
    if not rows:
        return
    ref = {r["est"]: r for r in rows}
    print(
        "\n**(H2O)%s: N = %d triples, (T) = %.4f Eh, R = %d, %.0f%% of triples (~%d evaluated)**\n"
        % (n, d["N"], d["E"], d["R"], frac * 100, round(frac * d["N"]))
    )
    print(
        "| estimator | rmse (mEh) | mean 95% half-width (mEh) | var. ratio vs uniform | vs IS[mp2] | vs IS[tv] | vs semi IS[tv] | coverage (t) | bias / sigma_bias |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        v = r["sd"] ** 2
        print(
            "| %s | %.3f | %.3f | %s | %s | %s | %s | %.3f | %+.1f |"
            % (
                r["est"],
                r["rmse"] * 1e3,
                r["half_t"] * 1e3,
                *["%.1f" % (ref[b]["sd"] ** 2 / v) for b in base],
                r["cov_t"],
                r["bias"] / r["bias_se"],
            )
        )


def need(d, lab, tol=1e-4, key="half_t", eff=False):
    rs = sorted([r for r in d["rows"] if r["est"] == lab], key=lambda r: r["frac"])
    xs = [
        (r["evals"] / d["N"]) + (d["c_tv"] if (eff and r["uses_tv"]) else 0.0)
        for r in rs
    ]
    ys = [r[key] for r in rs]
    if ys[0] <= tol:
        return xs[0], "<="
    for i in range(1, len(rs)):
        if ys[i] <= tol:  # log-log interpolation between grid points
            a = (np.log(tol) - np.log(ys[i - 1])) / (np.log(ys[i]) - np.log(ys[i - 1]))
            return float(
                np.exp(np.log(xs[i - 1]) + a * (np.log(xs[i]) - np.log(xs[i - 1])))
            ), ""
    return None, ">"


def need_table(ns, tol, key, eff, labs):
    ds = {n: load(n) for n in ns}
    print(
        "| estimator | "
        + " | ".join("(H2O)%s (N=%d)" % (n, ds[n]["N"]) for n in ns)
        + " |"
    )
    print("|---|" + "---|" * len(ns))
    for l in labs:
        cells = []
        for n in ns:
            f, flag = need(ds[n], l, tol, key, eff)
            cells.append(
                ">%.2f"
                % max(r["evals"] / ds[n]["N"] for r in ds[n]["rows"] if r["est"] == l)
                if f is None
                else "%s%.3f" % (flag, f)
            )
        print("| %s | " % l + " | ".join(cells) + " |")


if __name__ == "__main__":
    for n in ns:
        for f in (0.1, 0.3):
            table(n, f)
    labs = list(dict.fromkeys(r["est"] for r in load(ns[-1])["rows"]))
    for tol in (1e-4, 3e-4):
        print(
            "\n**fraction of triples evaluated for mean 95%% CI half-width <= %.1f mEh** (tv-feature cost NOT included)\n"
            % (tol * 1e3)
        )
        need_table(ns, tol, "half_t", False, labs)
        print(
            "\n**same, tv-feature cost added (c_tv x N full-evaluation equivalents for tv-using estimators)**\n"
        )
        need_table(ns, tol, "half_t", True, labs)
