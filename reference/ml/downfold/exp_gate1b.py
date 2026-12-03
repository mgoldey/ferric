"""Gate 1 with atom-localised model spaces (projected AO subsets of cc-pVDZ)."""

import sys, time, json, numpy as np
import lib, downfold as df, downfold2 as d2
from exp_gate1 import system, mp2
from geoms import GEOMS

SPECS = {  # name -> {z: {l: nshells}}
    "min": {
        1: {0: 1},
        6: {0: 2, 1: 1},
        7: {0: 2, 1: 1},
        8: {0: 2, 1: 1},
        9: {0: 2, 1: 1},
    },
    "dz": {
        1: {0: 2},
        6: {0: 3, 1: 2},
        7: {0: 3, 1: 2},
        8: {0: 3, 1: 2},
        9: {0: 3, 1: 2},
    },
}


def run(mol, basis, spec, nested=4, kappa=True):
    atoms = GEOMS[mol]
    S = system(atoms, basis)
    e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
    Ef, t1f, t2f = lib.ccsd_so(f, v, no, return_t=True)
    keep = d2.ao_subset(atoms, basis, SPECS[spec])
    B = d2.build(S, keep)
    nP = B["nP"]
    n = no + nP
    print(
        f"{mol}/{basis} P={spec}: {len(keep)} AOs -> kp={B['kp']} virtuals; max|f_PQ|={B['fPQ']:.4f}; "
        f"sing.vals(top/at kp/next)={B['sv'][0]:.3f}/{B['sv'][B['kp'] - 1]:.3f}/{B['sv'][B['kp']]:.3f}",
        flush=True,
    )
    # bare CCSD in P (rotated basis: use its own f, v blocks)
    Ep = lib.ccsd_so(B["f"][:n, :n], B["v"][:n, :n, :n, :n], no)
    gap = Ef - Ep
    print(
        f"  full CCSD corr={Ef:.6f}  CCSD(P) corr={Ep:.6f}  gap={1e3 * gap:.2f} mEh",
        flush=True,
    )
    # delta MP2 baseline (canonical-basis MP2 external)
    t2c = lib.mp1_t2(S["f"], S["v"], S["no"])
    mp2_full = 0.25 * np.einsum("ijab,ijab->", S["v"][:no, :no, no:, no:], t2c)
    # MP2 in P' (non-canonical f): compute first-order amplitudes in P with its own f_PP (diag eigen -> block diagonal ok)
    t2p = lib.mp1_t2(B["f"][:n, :n], B["v"][:n, :n, :n, :n], no)
    mp2_p = 0.25 * np.einsum("ijab,ijab->", B["v"][:no, :no, no:n, no:n], t2p)
    base = Ep + mp2_full - mp2_p
    print(
        f"  CCSD(P)+dMP2: err={1e3 * (base - Ef):+.3f} mEh  recovered={100 * (base - Ep) / gap:.1f}%",
        flush=True,
    )
    res = dict(
        mol=mol,
        basis=basis,
        spec=spec,
        kp=B["kp"],
        Ef=Ef,
        Ep=Ep,
        gap=gap,
        base_err=base - Ef,
    )
    for kap in [True, False] if kappa else [False]:
        cum = d2.heff_rot(B, nested=nested, kappa=kap, all_orders=True)
        for order, H in enumerate(cum):
            if order == 0:
                continue
            e0p, fp, vp = df.p_block(H, no, nP)
            try:
                Eh = lib.ccsd_so(fp, vp, no) + (e0p - e0)
            except RuntimeError:
                print(f"  H_eff kappa={kap} nested={order}: CCSD in P did not converge")
                continue
            print(
                f"  H_eff kappa={kap} nested={order}: err={1e3 * (Eh - Ef):+.3f} mEh  recovered={100 * (Eh - Ep) / gap:.1f}%",
                flush=True,
            )
            res[f"kappa{int(kap)}_n{order}"] = Eh - Ef
    return res


if __name__ == "__main__":
    mol, basis, spec = sys.argv[1:4]
    r = run(mol, basis, spec, int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    json.dump(r, open(f"results_gate1b_{mol}_{basis}_{spec}.json", "w"), indent=1)
