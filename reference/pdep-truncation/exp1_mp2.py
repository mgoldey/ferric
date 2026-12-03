"""Exp 1: MP2 (direct / exchange / total) and dRPA with B projected on M aux directions.
usage: exp1_mp2.py NAME [basis]   NAME in h2o nh3 hf water2 water4 c4h10 ...
"""

import sys, json, time
from lib import *

SYS = dict(hf2=HF_DIMER, h2o=WATER, nh3=NH3, hf=HF, water2=WATER_DIMER, water1=WATER)
for n in (3, 4, 6):
    SYS[f"water{n}"] = water_stack(n)
for n in (1, 2, 3, 4, 5, 6, 8):
    SYS[f"alk{n}"] = alkane(n)
OMEGAS = [0.25, 0.5, 1.0, 2.0]


def bases(b, d, cache):
    Bov, eo, ev = b["Bov"], b["eo"], b["ev"]
    naux = Bov.shape[0]
    out = {}
    out["pdep_static"] = leading_eigvecs(weighted_gram(Bov, eo, ev, 1))[1]
    out["naf(p=0)"] = leading_eigvecs(weighted_gram(Bov, eo, ev, 0))[1]
    out["w=eps^-2"] = leading_eigvecs(weighted_gram(Bov, eo, ev, 2))[1]
    for w in OMEGAS:
        out[f"pdep_w{w}"] = leading_eigvecs(X_omega(Bov, eo, ev, w))[1]
    out["frobenius"] = frobenius_basis(d["Bmo"])[1]
    return out


def run(name, basis="cc-pvdz", ngrid=28):
    atoms = SYS[name]
    d = prepare(atoms, basis, tag=f"{name}_{basis}")
    b = blocks(d)
    Bov, eo, ev = b["Bov"], b["eo"], b["ev"]
    naux = Bov.shape[0]
    ref = mp2_parts(Bov, eo, ev)
    cache = RpaCache(Bov, eo, ev)
    rpa_ref = cache.rpa()
    ring2 = cache.ring2()
    Ms = sorted(set(int(round(x)) for x in np.unique(np.geomspace(2, naux, ngrid)))) + [
        naux
    ]
    Ms = sorted(set(Ms))
    B = bases(b, d, cache)
    # union of PDEP at w = 0, 0.5, 2 : mode count M split equally; orthonormalised
    res = dict(
        name=name,
        basis=basis,
        naux=naux,
        nocc=int(d["no"]),
        nvir=Bov.shape[2],
        ref=dict(dir=ref[0], exch=ref[1], mp2=ref[2], rpa=rpa_ref, ring2=ring2),
        Ms=Ms,
        curves={},
    )
    B_union_vecs = [B["pdep_static"], B["pdep_w0.5"], B["pdep_w2.0"]]
    for M in Ms:
        pass
    for label in list(B) + ["pdep_union(0,.5,2)"]:
        t = time.time()
        rows = []
        for M in Ms:
            if label == "pdep_union(0,.5,2)":
                U, _ = union_basis(B_union_vecs, [max(1, M // 3)] * 3)
                U = U[:, :M] if U.shape[1] > M else U
            else:
                U = B[label][:, :M]
            Mu = U.shape[1]
            Bp = np.tensordot(U.T, Bov.reshape(naux, -1), axes=1).reshape(
                Mu, *Bov.shape[1:]
            )
            ed, ex, et = mp2_parts(Bp, eo, ev)
            rows.append([Mu, ed - ref[0], ex - ref[1], et - ref[2]])
        # RPA and ring2 via cache
        if label == "pdep_union(0,.5,2)":
            rp = [
                cache.rpa(union_basis(B_union_vecs, [max(1, M // 3)] * 3)[0][:, :M])
                - rpa_ref
                for M in Ms
            ]
        else:
            rp = list(cache.rpa_scan(B[label], Ms) - rpa_ref)
        for r, x in zip(rows, rp):
            r.append(x)
        res["curves"][label] = rows  # [M, d_dir, d_exch, d_mp2, d_rpa]
        print(f"  {label:22s} {time.time() - t:5.1f}s", flush=True)
    json.dump(res, open(f"results/exp1_{name}_{basis}.json", "w"))
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    basis = sys.argv[2] if len(sys.argv) > 2 else "cc-pvdz"
    r = run(name, basis)
    print(name, basis, "naux", r["naux"], r["ref"])
