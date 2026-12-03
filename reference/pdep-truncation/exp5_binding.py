"""Exp 5: interaction energies with truncated DF.
MP2/dRPA binding of the water dimer (S22 geometry, monomers in the dimer geometry, no CP) with
(a) the same fraction M/naux of PDEP-static / NAF modes in dimer and monomers,
(b) an eigenvalue threshold (size-consistent): keep modes with x_k >= tau (static PDEP eigenvalue
    lambda_k - 1) in every system.
CCD binding of the HF dimer (ov-only PDEP, and per-block bases) -> exp5 ccd part.
usage: exp5_binding.py water|hf [basis]"""

import sys, json
from lib import *
from cc import CCD
from exp1_mp2 import SYS
from exp2_ccd import proj, block_basis

FR = [0.5, 0.6, 0.7, 0.8, 0.9]
TAUS = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]


def systems(name):
    if name == "water":
        return dict(AB=WATER_DIMER, A=WATER_DIMER[:3], B=WATER_DIMER[3:])
    return dict(AB=HF_DIMER, A=HF_DIMER[:2], B=HF_DIMER[2:])


def prep_all(name, basis):
    out = {}
    for k, atoms in systems(name).items():
        d = prepare(atoms, basis, tag=f"{name}_{k}_{basis}")
        b = blocks(d)
        out[k] = dict(d=d, b=b, cache=RpaCache(b["Bov"], b["eo"], b["ev"]))
        out[k]["w1"], out[k]["Up"] = leading_eigvecs(
            weighted_gram(b["Bov"], b["eo"], b["ev"], 1)
        )
        out[k]["Un"] = leading_eigvecs(weighted_gram(b["Bov"], b["eo"], b["ev"], 0))[1]
        out[k]["x0"] = out[k]["w1"] * 4.0  # X(0) = 4 sum B B^T/eps  -> eigenvalues x_k
    return out


def energies(s, U):
    b = s["b"]
    Bov = b["Bov"]
    n = Bov.shape[0]
    M = U.shape[1]
    Bp = np.tensordot(U.T, Bov.reshape(n, -1), axes=1).reshape(M, *Bov.shape[1:])
    mp = mp2_parts(Bp, b["eo"], b["ev"])
    return dict(mp2=mp[2], dir=mp[0], exch=mp[1], rpa=s["cache"].rpa(U))


def water(basis):
    S = prep_all("water", basis)
    ex = {k: energies(S[k], np.eye(S[k]["b"]["Bov"].shape[0])) for k in S}
    bind = lambda e, key: e["AB"][key] - e["A"][key] - e["B"][key]
    ref = {key: bind(ex, key) for key in ("mp2", "dir", "exch", "rpa")}
    rows = []
    for lab, uk in (("pdep_static", "Up"), ("naf", "Un")):
        for f in FR:
            e = {
                k: energies(
                    S[k], S[k][uk][:, : int(round(f * S[k]["b"]["Bov"].shape[0]))]
                )
                for k in S
            }
            tot = {key: e["AB"][key] - ex["AB"][key] for key in ref}
            rows.append(
                dict(
                    basis=lab,
                    mode="fraction",
                    param=f,
                    M={k: int(round(f * S[k]["b"]["Bov"].shape[0])) for k in S},
                    **{f"d_bind_{key}": bind(e, key) - ref[key] for key in ref},
                    **{f"d_tot_{key}": tot[key] for key in ref},
                )
            )
    for tau in TAUS:
        Ms = {k: int(np.sum(S[k]["x0"] >= tau)) for k in S}
        e = {k: energies(S[k], S[k]["Up"][:, : Ms[k]]) for k in S}
        tot = {key: e["AB"][key] - ex["AB"][key] for key in ref}
        rows.append(
            dict(
                basis="pdep_static",
                mode="threshold",
                param=tau,
                M=Ms,
                **{f"d_bind_{key}": bind(e, key) - ref[key] for key in ref},
                **{f"d_tot_{key}": tot[key] for key in ref},
            )
        )
    out = dict(
        system="water dimer",
        basis=basis,
        ref_bind={k: v * 627.5094740631 for k, v in ref.items()},
        naux={k: S[k]["b"]["Bov"].shape[0] for k in S},
        rows=rows,
    )
    json.dump(out, open(f"results/exp5_water_{basis}.json", "w"))
    print("binding (kcal/mol)", out["ref_bind"])
    for r in rows:
        print(
            r["basis"],
            r["mode"],
            r["param"],
            r["M"],
            f"tot mp2 {r['d_tot_mp2']:+.1e} bind mp2 {r['d_bind_mp2'] * 627.5:+.1e} kcal  bind rpa {r['d_bind_rpa'] * 627.5:+.1e}",
        )


def hf_cc(basis="cc-pvdz"):
    S = prep_all("hf", basis)
    cc = {}

    def run_cc(s, U_ov, U_oo=None, U_vv=None):
        b = s["b"]
        Bov = proj(U_ov, b["Bov"]) if U_ov is not None else b["Bov"]
        Boo = proj(U_oo, b["Boo"]) if U_oo is not None else b["Boo"]
        Bvv = proj(U_vv, b["Bvv"]) if U_vv is not None else b["Bvv"]
        return CCD(Boo, Bov, Bvv, b["eo"], b["ev"]).solve()

    ref = {k: run_cc(S[k], None) for k in S}
    refb = ref["AB"] - ref["A"] - ref["B"]
    rows = []
    for f in (0.5, 0.7, 0.9):
        for lab, mode in (("pdep ov-only", "ov"), ("pdep ov + own-SVD oo,vv", "own")):
            e = {}
            for k in S:
                n = S[k]["b"]["Bov"].shape[0]
                M = int(round(f * n))
                Uov = S[k]["Up"][:, :M]
                if mode == "ov":
                    e[k] = run_cc(S[k], Uov)
                else:
                    e[k] = run_cc(
                        S[k],
                        Uov,
                        block_basis(S[k]["b"]["Boo"])[:, :M],
                        block_basis(S[k]["b"]["Bvv"])[:, :M],
                    )
            b = e["AB"] - e["A"] - e["B"]
            rows.append(
                dict(variant=lab, frac=f, d_tot=e["AB"] - ref["AB"], d_bind=b - refb)
            )
            print(rows[-1], flush=True)
    out = dict(
        system="HF dimer",
        basis=basis,
        ref_bind_cc_kcal=refb * 627.5094740631,
        rows=rows,
    )
    json.dump(out, open(f"results/exp5_hf_{basis}.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "water":
        water(sys.argv[2] if len(sys.argv) > 2 else "cc-pvdz")
    else:
        hf_cc()
