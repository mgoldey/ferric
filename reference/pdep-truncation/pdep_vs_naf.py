"""PDEP (static, weight eps^-1) vs NAF (weight 1) head to head: log10(|dE_NAF| / |dE_PDEP|) at fixed M/naux,
interpolated on the scanned grid; >0 means PDEP is more accurate.  One row per component, median over systems."""

import json, glob, numpy as np

FR = (0.4, 0.5, 0.6, 0.7, 0.8)


def curve(r, lab, k):
    c = np.array(r["curves"][lab])
    return c[:, 0] / r["naux"], np.log10(np.abs(c[:, k]) + 1e-14)


def run(
    files=None,
    comps=(("MP2 total", 3), ("MP2 direct", 1), ("MP2 exchange", 2), ("dRPA", 4)),
):
    files = files or sorted(glob.glob("results/exp1_*.json"))
    out = {}
    for name, k in comps:
        rows = []
        for f in files:
            r = json.load(open(f))
            xp, yp = curve(r, "pdep_static", k)
            xn, yn = curve(r, "naf(p=0)", k)
            rows.append([np.interp(fr, xn, yn) - np.interp(fr, xp, yp) for fr in FR])
        rows = np.array(rows)
        out[name] = (np.median(rows, axis=0), np.mean(rows > 0, axis=0), rows)
    return files, out


def table():
    files, out = run()
    L = [
        f"{len(files)} system/basis cases. log10(|dE_NAF|/|dE_PDEP|) at fixed M/naux (median; fraction of cases where PDEP is more accurate in brackets).",
        "",
        "| component | " + " | ".join(f"M/naux = {f}" for f in FR) + " |",
        "|---|" + "---|" * len(FR),
    ]
    for name, (med, frac, _) in out.items():
        L.append(
            f"| {name} | "
            + " | ".join(f"{m:+.2f} ({p:.0%})" for m, p in zip(med, frac))
            + " |"
        )
    return "\n".join(L)


if __name__ == "__main__":
    print(table())
