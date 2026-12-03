"""Tables for the README from results/*.json.  python summarize.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def ratio_stats(recs, key):
    """certificate / truth over points where |truth| > 1e-9 (1 nEh)."""
    t = np.array([r["truth"] if "truth" in r else r["cert"]["truth"] for r in recs])
    c = np.array([r[key] if key in r else r["cert"][key] for r in recs])
    m = np.abs(t) > 1e-9
    if not m.any():
        return None
    q = np.abs(c[m] / t[m])
    return m.sum(), np.median(q), q.min(), q.max(), np.mean((q > 1 / 3) & (q < 3))


def main():
    for scan in ("h2o_stretch", "h2o_bend", "h2o_2d", "n2_stretch"):
        f = os.path.join(R, scan + ".json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        print("\n### %s (30 test points; errors are E_method - E_CCSD(converged), mEh)" % scan)
        print("| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \\|F\\|<1e-5 stop: builds, max err |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for K, recs in d["K"].items():
            m = lambda k: 1e3 * max(abs(r[k]) for r in recs)
            mean = lambda f: np.mean([f(r) for r in recs])
            print("| %s | %.3f | %.4f | %.5f | %.5f | %.1f | %.1f | %.1f | %.1f / %.1f | %.1f, %.5f |" % (
                K, m("err_nearest"), m("err_c0"), m("err_gal"), m("err_amp"),
                mean(lambda r: r["builds_gal"]), mean(lambda r: r["b01_gal"] or np.nan),
                mean(lambda r: r["builds_bro"]),
                mean(lambda r: r["ccsd_from_nearest"]["b_01mEh"]), mean(lambda r: r["ccsd_from_mp2"]["b_01mEh"]),
                mean(lambda r: r["loose"]["builds"]), 1e3 * max(abs(r["loose"]["err"]) for r in recs)))
        print("\nCertificate / true error (converged Galerkin solution; points with |true| > 1 nEh):")
        print("| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |")
        print("|---|---|---|---|")
        for K, recs in d["K"].items():
            a = ratio_stats(recs, "exactL"); b = ratio_stats(recs, "cheap_cstar")
            if a is None:
                print("| %s | 0 | all errors < 1 nEh | |" % K); continue
            print("| %s | %d | %.2f, %.2f..%.2f, %.0f%% | %.2f, %.2f..%.2f, %.0f%% |" % (
                K, a[0], a[1], a[2], a[3], 100 * a[4], b[1], b[2], b[3], 100 * b[4]))
    f = os.path.join(R, "alch.json")
    if os.path.exists(f):
        d = json.load(open(f))
        for mode, v in d.items():
            print("\n### alchemical N2->CO, %s (mEh)" % mode)
            print("| K | max err nearest | c0 | Galerkin(Lambda) | Galerkin(no Lambda) | error at last point (lam=%s) c0 / Galerkin | builds | cert exact-L frac within 3x | cheap |" % ("1.0=CO" if mode == "extrap" else "0.98"))
            print("|---|---|---|---|---|---|---|---|---|")
            for K, recs in v["K"].items():
                m = lambda k: 1e3 * max(abs(r[k]) for r in recs)
                a = ratio_stats(recs, "cert_exactL"); b = ratio_stats(recs, "cert_cheap")
                fa = "%.0f%%" % (100 * a[4]) if a else "n/a"; fb = "%.0f%%" % (100 * b[4]) if b else "n/a"
                print("| %s | %.3f | %.4f | %.4f | %.4f | %.4f / %.4f | %.1f | %s | %s |" % (
                    K, m("err_nearest"), m("err_c0"), m("err_gal"), m("err_amp"), 1e3 * recs[-1]["err_c0"],
                    1e3 * recs[-1]["err_gal"], np.mean([r["builds_gal"] for r in recs]), fa, fb))


main()
