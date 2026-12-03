"""Is the PDEP/NAF subspace local?  Block norms of the projector Pi = U U^T between aux functions on
different atoms (orthonormalised aux basis, aux functions grouped by centre: heavy atom 56, H 14 for
cc-pVDZ-RI) as a function of the inter-atomic distance; and the participation of the leading modes."""

import sys, json
from lib import *
from exp1_mp2 import SYS


def run(name, frac=0.6):
    atoms = SYS[name]
    d = prepare(atoms, "cc-pvdz", tag=f"{name}_cc-pvdz")
    b = blocks(d)
    Bov, eo, ev = b["Bov"], b["eo"], b["ev"]
    naux = Bov.shape[0]
    cnt = [14 if a[0] == "H" else 56 for a in atoms]
    assert sum(cnt) == naux
    idx = np.repeat(np.arange(len(atoms)), cnt)
    R = np.array([a[1:] for a in atoms])
    D = np.linalg.norm(R[:, None] - R[None], axis=2)
    out = {}
    M = int(frac * naux)
    for lab, p in (("pdep_static", 1), ("naf", 0)):
        U = leading_eigvecs(weighted_gram(Bov, eo, ev, p))[1][:, :M]
        Pi = U @ U.T
        nat = len(atoms)
        blk = np.zeros((nat, nat))
        for i in range(nat):
            for j in range(nat):
                blk[i, j] = np.linalg.norm(Pi[np.ix_(idx == i, idx == j)])
        # normalise by sqrt(n_i n_j) so blocks of different size compare (rms element)
        n = np.array(cnt, float)
        rms = blk / np.sqrt(np.outer(n * 0 + 1, n * 0 + 1)) / np.sqrt(np.outer(n, n))
        bins = [
            (0, 0.01),
            (0.01, 1.3),
            (1.3, 2.2),
            (2.2, 3.5),
            (3.5, 5.0),
            (5.0, 7.0),
            (7.0, 10.0),
            (10.0, 20.0),
        ]
        rows = []
        for lo, hi in bins:
            m = (D >= lo) & (D < hi)
            if m.any():
                rows.append((lo, hi, float(rms[m].mean()), float(blk[m].max())))
        # fraction of ||Pi||_F^2 held by atom pairs farther than r
        tot = np.sum(blk**2)
        far = {r: float(np.sum(blk[D > r] ** 2) / tot) for r in (4.0, 6.0, 8.0)}
        # spread of leading modes: weight on each atom (Mulliken-like in the orthonormal basis: u_P^2)
        w = np.array(
            [[np.sum(U[idx == a, k] ** 2) for a in range(nat)] for k in range(M)]
        )
        cen = (w[:, :, None] * R[None]).sum(1)
        spread = np.sqrt(
            np.sum(w * np.sum((R[None] - cen[:, None]) ** 2, axis=2), axis=1)
        )
        out[lab] = dict(
            rows=rows,
            far=far,
            mode_rms_radius_mean=float(spread.mean()),
            mode_rms_radius_max=float(spread.max()),
        )
    return out, float(np.max(D))


if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:]:
        o, dmax = run(name)
        res[name] = o
        print(name, "max atom distance", round(dmax, 1))
        for lab, v in o.items():
            print(
                " ",
                lab,
                "far-pair share of ||Pi||^2 (r>4,6,8 A):",
                {k: round(x, 4) for k, x in v["far"].items()},
                "mode rms radius mean/max (A):",
                round(v["mode_rms_radius_mean"], 2),
                round(v["mode_rms_radius_max"], 2),
            )
            print(
                "    distance bin -> rms element of Pi block:",
                [(lo, hi, f"{x:.1e}") for lo, hi, x, _ in v["rows"]],
            )
    json.dump(res, open("results/locality.json", "w"))
