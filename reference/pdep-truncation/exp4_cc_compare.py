"""Exp 4: CCD with FNO (+/- DeltaMP2) and PNO (Galerkin, +/- pair-energy correction) truncations.
usage: exp4_cc_compare.py NAME [basis]"""

import sys, json, time
from lib import *
from pno import *
from cc import CCD
from exp1_mp2 import SYS
from ferric import AoIntegrals

TCUTS = [1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 1e-9]


def run(name, basis="cc-pvdz"):
    atoms = SYS[name]
    d = prepare(atoms, basis, tag=f"{name}_{basis}")
    b = blocks(d)
    Bov, Boo, Bvv, eo, ev = b["Bov"], b["Boo"], b["Bvv"], b["eo"], b["ev"]
    naux, o, v = Bov.shape
    ref = CCD(Boo, Bov, Bvv, eo, ev).solve()
    ref_mp = mp2_parts(Bov, eo, ev)[2]
    res = dict(
        name=name,
        basis=basis,
        naux=naux,
        o=o,
        v=v,
        ref_cc=ref,
        ref_mp2=ref_mp,
        fno=[],
        pno=[],
    )
    occ, W = mp2_natural_virtuals(Bov, eo, ev)
    for nk in sorted(set(int(x) for x in np.linspace(0.4 * v, v, 9))):
        Bk, Bvk, ek, _ = fno_space(Bov, Bvv, eo, ev, W, nk)
        e = CCD(Boo, Bk, Bvk, eo, ek).solve()
        dmp = ref_mp - mp2_parts(Bk, eo, ek)[2]
        res["fno"].append(dict(nv=nk, frac=nk / v, err=e - ref, err_dmp2=e + dmp - ref))
        print(f"  fno nv={nk} err {e - ref:.2e} +dMP2 {e + dmp - ref:.2e}", flush=True)
    mol = Molecule.from_xyz_string(xyz(atoms))
    bs = BasisSet.bundled(basis)
    ao = AoIntegrals(mol, bs)
    r = run_rhf(mol, bs)
    C = r.mo_coefficients()
    no = int(d["no"])
    L = boys_localize(C[:, :no], ao.dipole())
    Floc = L.T @ np.diag(eo) @ L
    Bl, Boll = local_blocks(L, Bov, Boo)
    K = pair_integrals(Bl)
    for tc in TCUTS:
        t0 = time.time()
        pr = pno_bases(K, np.diag(Floc), ev, tc)
        pn = {k: (p["X"], p["eps"]) for k, p in pr.items()}
        e = CCD(Boll, Bl, Bvv, eo, ev, foo=Floc, pno=pn).solve()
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
    json.dump(res, open(f"results/exp4_{name}_{basis}.json", "w"))
    return res


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cc-pvdz")
