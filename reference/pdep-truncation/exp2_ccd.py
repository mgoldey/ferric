"""Exp 2: CCD (and MP2, dRPA) with the DF tensor projected on M aux directions.
usage: exp2_ccd.py NAME   (h2o nh3 hf2 ...)"""

import sys, json, time
from lib import *
from cc import CCD


def proj(U, B):
    """Pi B in the full (orthonormal) aux space: U U^T B."""
    return np.tensordot(U @ U.T, B, axes=1)


def block_basis(B):
    n = B.shape[0]
    Bf = B.reshape(n, -1)
    return leading_eigvecs(Bf @ Bf.T)[1]


def run(name, basis="cc-pvdz", nM=int(__import__("os").environ.get("PDEP_NM", 11))):
    from exp1_mp2 import SYS

    atoms = SYS[name]
    d = prepare(atoms, basis, tag=f"{name}_{basis}")
    b = blocks(d)
    naux = b["Bov"].shape[0]
    eo, ev = b["eo"], b["ev"]
    ref_cc = CCD(b["Boo"], b["Bov"], b["Bvv"], eo, ev).solve()
    ref_mp = mp2_parts(b["Bov"], eo, ev)
    cache = RpaCache(b["Bov"], eo, ev)
    ref_rpa = cache.rpa()
    U_pdep = leading_eigvecs(weighted_gram(b["Bov"], eo, ev, 1))[1]
    U_naf = leading_eigvecs(weighted_gram(b["Bov"], eo, ev, 0))[1]
    U_frob = frobenius_basis(d["Bmo"])[1]
    U_oo = block_basis(b["Boo"])
    U_vv = block_basis(b["Bvv"])
    Ms = sorted(set(int(x) for x in np.linspace(0.3 * naux, naux, nM)))
    out = dict(
        name=name,
        basis=basis,
        naux=naux,
        ref_cc=ref_cc,
        ref_mp2=ref_mp[2],
        ref_rpa=ref_rpa,
        rows=[],
    )
    # (label, U_ov, U_oo or None, U_vv or None, "common" = same basis for all blocks)
    variants = [
        ("pdep_static", U_pdep, None, None),
        ("naf", U_naf, None, None),
        ("pdep_static|own-oo,vv", U_pdep, U_oo, U_vv),
        ("naf|own-oo,vv", U_naf, U_oo, U_vv),
        ("frobenius(all blocks)", U_frob, U_frob, U_frob),
        ("pdep_static|common(oo,vv)", U_pdep, U_pdep, U_pdep),
        ("exact-ov|own-oo", None, U_oo, None),
        ("exact-ov|own-vv", None, None, U_vv),
    ]
    if __import__("os").environ.get("PDEP_SMALL"):
        variants = [
            v
            for v in variants
            if v[0] in ("pdep_static", "naf", "exact-ov|own-vv")
            and not v[0].endswith("common(oo,vv)")
        ]
        variants = [v for v in variants if v[0] != "naf"]
    for lab, Uov, Uoo, Uvv in variants:
        for M in Ms:
            t = time.time()
            Bov = proj(Uov[:, :M], b["Bov"]) if Uov is not None else b["Bov"]
            Boo = proj(Uoo[:, :M], b["Boo"]) if Uoo is not None else b["Boo"]
            Bvv = proj(Uvv[:, :M], b["Bvv"]) if Uvv is not None else b["Bvv"]
            scope = "ov" if (Uoo is None and Uvv is None) else "all"
            cc = CCD(Boo, Bov, Bvv, eo, ev).solve()
            rpa = cache.rpa(Uov[:, :M]) if Uov is not None else ref_rpa
            mp = mp2_parts(Bov, eo, ev)
            row = dict(
                basis=lab,
                scope=scope,
                M=M,
                d_cc=cc - ref_cc,
                d_mp2=mp[2] - ref_mp[2],
                d_dir=mp[0] - ref_mp[0],
                d_exch=mp[1] - ref_mp[1],
                d_rpa=rpa - ref_rpa,
            )
            out["rows"].append(row)
            print(
                f"{lab:12s}{scope:6s} M={M:4d} dCC={row['d_cc']:+.2e} dMP2={row['d_mp2']:+.2e} dRPA={row['d_rpa']:+.2e} ({time.time() - t:.1f}s)",
                flush=True,
            )
            json.dump(out, open(f"results/exp2_{name}_{basis}.json", "w"))
    return out


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cc-pvdz")
