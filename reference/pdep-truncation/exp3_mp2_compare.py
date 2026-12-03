"""Exp 3: PDEP vs NAF vs FNO vs PNO (and PDEP+PNO) for RI-MP2 at matched accuracy.
usage: exp3_mp2_compare.py NAME [basis]"""

import sys, json, time
from lib import *
from pno import *
from exp1_mp2 import SYS
from ferric import AoIntegrals

TCUTS = [
    1e-4,
    3e-5,
    1e-5,
    3e-6,
    1e-6,
    3e-7,
    1e-7,
    3e-8,
    1e-8,
    3e-9,
    1e-9,
    3e-10,
    1e-10,
    3e-11,
    1e-11,
]


def run(name, basis="cc-pvdz"):
    atoms = SYS[name]
    d = prepare(atoms, basis, tag=f"{name}_{basis}")
    b = blocks(d)
    Bov, eo, ev = b["Bov"], b["eo"], b["ev"]
    naux, o, v = Bov.shape
    ref = mp2_parts(Bov, eo, ev)[2]
    res = dict(
        name=name,
        basis=basis,
        naux=naux,
        o=o,
        v=v,
        ref=ref,
        pdep=[],
        naf=[],
        fno=[],
        pno=[],
        combo=[],
    )
    # --- aux truncations
    Up = leading_eigvecs(weighted_gram(Bov, eo, ev, 1))[1]
    Un = leading_eigvecs(weighted_gram(Bov, eo, ev, 0))[1]
    Ms = sorted(set(int(x) for x in np.linspace(0.25 * naux, naux, 16)))
    for lab, U in (("pdep", Up), ("naf", Un)):
        for M in Ms:
            Bp = np.tensordot(U[:, :M].T, Bov.reshape(naux, -1), axes=1).reshape(
                M, o, v
            )
            res[lab].append(
                dict(M=M, frac=M / naux, err=mp2_parts(Bp, eo, ev)[2] - ref)
            )
    # --- FNO
    occ, W = mp2_natural_virtuals(Bov, eo, ev)
    for nk in sorted(set(int(x) for x in np.linspace(0.3 * v, v, 14))):
        Bk, _, ek, _ = fno_space(Bov, b["Bvv"], eo, ev, W, nk)
        e = mp2_parts(Bk, eo, ek)[2]
        res["fno"].append(
            dict(nv=nk, frac=nk / v, err=e - ref, occ_cut=float(occ[nk - 1]))
        )
    # --- PNO (localised occupied)
    mol = Molecule.from_xyz_string(xyz(atoms))
    bs = BasisSet.bundled(basis)
    ao = AoIntegrals(mol, bs)
    r = run_rhf(mol, bs)
    C = r.mo_coefficients()
    no = int(d["no"])
    L = boys_localize(C[:, :no], ao.dipole())
    Floc = L.T @ np.diag(eo) @ L
    (Bl,) = local_blocks(L, Bov)
    K = pair_integrals(Bl)
    for tc in TCUTS:
        t0 = time.time()
        pr = pno_bases(K, np.diag(Floc), ev, tc)
        e, it = pno_lmp2(K, Floc, ev, pr)
        corr = sum(
            (1 if i == j else 2) * (p["e0_full"] - p["e0_pno"])
            for (i, j), p in pr.items()
        )
        st = pno_stats(pr, no, v)
        res["pno"].append(dict(tcut=tc, err=e - ref, err_corr=e + corr - ref, **st))
        print(
            f"  pno {tc:.0e} err {e - ref:.2e} corr {e + corr - ref:.2e} nmean {st['n_mean']:.1f}/{v} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    # --- combination: PNO on PDEP-projected B
    for frac in (0.9, 0.8, 0.7, 0.6):
        M = int(round(frac * naux))
        Bp = np.tensordot(Up[:, :M].T, Bov.reshape(naux, -1), axes=1).reshape(M, o, v)
        e_pdep = mp2_parts(Bp, eo, ev)[2] - ref
        (Blp,) = local_blocks(L, Bp)
        Kp = pair_integrals(Blp)
        for tc in (1e-6, 1e-7, 1e-8):
            pr = pno_bases(Kp, np.diag(Floc), ev, tc)
            e, it = pno_lmp2(Kp, Floc, ev, pr)
            e_pno = [x for x in res["pno"] if x["tcut"] == tc][0]["err"]
            res["combo"].append(
                dict(
                    M=M, frac=frac, tcut=tc, err=e - ref, err_pdep=e_pdep, err_pno=e_pno
                )
            )
    json.dump(res, open(f"results/exp3_{name}_{basis}.json", "w"))
    return res


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cc-pvdz")
    print("done", r["name"])
