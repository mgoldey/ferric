"""k-step dual basis vs MP1 + MP2 on the PAO reference, on S22 interaction energies.

PAOs are optimized on each ISOLATED monomer (pao_opt.optimize_paos) and then
transferred unchanged: the monomer runs use them as they are, and the dimer runs
use the two sets side by side (A is block-diagonal by atom, so the dimer's A is
the two monomers' A concatenated). Nothing is optimized in the dimer.

Every full-basis Fock build here is UNSCREENED (dense DF), so the numbers are
the method's own errors, not the screening's (pao_refine.py measures that).

Routes, all with attenuated RI-MP2 (erfc, omega = 0.42 / Angstrom):

  ref      canonical full-basis DF-RHF + att-MP2 on its orbitals.
  DB k     k full-basis steps from the PAO density P0: build F[P_k], diagonalize,
           E_DB(k) = E[P_k] + Tr[(P_{k+1} - P_k) F[P_k]], then att-MP2 on the
           canonical orbitals of F[P_k]. k + 1 full-basis builds.
  MP1+MP2  E[P0] + E_S + E_D on the PAO reference itself: one build F[P0],
           occupied and virtual blocks semicanonicalized separately (virtuals =
           the full-basis complement of the PAO occupied space), singles
           E_S = -2 sum_ia F_ia^2 / (e_a - e_i), doubles E_D = att-MP2 with the
           block-diagonal Fock as H0 (the doubles do not see F_ia at this order).
"""

from __future__ import annotations

import argparse
import time

import ferric
import numpy as np

from pao_df import (
    MOLECULES,
    System,
    att_mp2_correlation,
    df_jk,
    df_rhf,
    orthogonalizer,
    split_dimer,
)
from pao_opt import optimize_paos, pao_factor

MH = 627.509474
DIMERS = {  # name: atoms in the first monomer
    "water_dimer": 3,
    "ammonia_dimer": 4,
    "methane_dimer": 5,
    "ethylene_dimer": 6,
    "benzene_dimer_T": 12,
}


def k_step(sys: System, b_ao, c_occ0, steps: int, e_nuc: float):
    """[(E_DB(k), mo_energy, mo_coeff of F[P_k])] for k = 0..steps."""
    x = orthogonalizer(sys.s)
    c_occ, out = c_occ0, []
    for _ in range(steps + 1):
        p = 2.0 * c_occ @ c_occ.T
        j, k = df_jk(b_ao, p, c_occ)
        f = sys.h + j - 0.5 * k
        e = 0.5 * float(np.sum(p * (sys.h + f))) + e_nuc
        eps, v = np.linalg.eigh(x.T @ f @ x)
        c = x @ v
        c_occ = c[:, : sys.nocc]
        p_new = 2.0 * c_occ @ c_occ.T
        out.append((e + float(np.sum((p_new - p) * f)), eps, c, e))
    return out


def mp1_mp2(sys: System, b_ao, c_occ0, e_nuc: float, ri, omega: float):
    """(E[P0], E_S, E_D) on the PAO reference with semicanonical blocks."""
    s, nocc = sys.s, sys.nocc
    p = 2.0 * c_occ0 @ c_occ0.T
    j, k = df_jk(b_ao, p, c_occ0)
    f = sys.h + j - 0.5 * k
    e0 = 0.5 * float(np.sum(p * (sys.h + f))) + e_nuc
    co = c_occ0
    v = (np.eye(s.shape[0]) - co @ co.T @ s) @ orthogonalizer(s)
    w, u = np.linalg.eigh(v.T @ s @ v)
    keep = np.argsort(w)[::-1][: v.shape[1] - nocc]
    cv = v @ (u[:, keep] / np.sqrt(w[keep]))
    eo, uo = np.linalg.eigh(co.T @ f @ co)
    ev, uv = np.linalg.eigh(cv.T @ f @ cv)
    co, cv = co @ uo, cv @ uv
    f_ov = co.T @ f @ cv
    e_s = -2.0 * float(np.sum(f_ov**2 / (ev[None, :] - eo[:, None])))
    e_d = att_mp2_correlation(
        sys.ints, ri, np.hstack([co, cv]), np.concatenate([eo, ev]), nocc, omega
    )
    return e0, e_s, e_d


def evaluate(sys: System, a: np.ndarray, ri, steps: int, omega: float) -> dict:
    n, e_nuc = sys.s.shape[0], sys.ints.nuclear_repulsion()
    b_ao = sys.ints.df_mo(sys.jk_aux, np.eye(n), np.eye(n))
    ref = df_rhf(b_ao, sys.s, sys.h, sys.nocc, e_nuc)
    out = {
        "ref_hf": ref.e_tot,
        "ref_c": att_mp2_correlation(
            sys.ints, ri, ref.mo_coeff, ref.mo_energy, sys.nocc, omega
        ),
    }
    pao = df_rhf(pao_factor(b_ao, a), a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, e_nuc)
    c_occ0 = a @ pao.mo_coeff[:, : sys.nocc]
    for kk, (e_db, eps, c, e_pk) in enumerate(k_step(sys, b_ao, c_occ0, steps, e_nuc)):
        out[f"db{kk}_hf"] = e_db
        out[f"db{kk}_c"] = att_mp2_correlation(sys.ints, ri, c, eps, sys.nocc, omega)
    e0, e_s, e_d = mp1_mp2(sys, b_ao, c_occ0, e_nuc, ri, omega)
    out["mp1_hf"], out["mp1_c"] = e0 + e_s, e_d
    out["e_p0"] = e0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default=None, help="default: <basis>-rifit")
    ap.add_argument("--dimers", nargs="+", default=list(DIMERS))
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--omega", type=float, default=0.42)
    args = ap.parse_args()
    bs = ferric.BasisSet.bundled(args.basis)
    jk = ferric.BasisSet.bundled(args.jk_aux)
    ri = ferric.BasisSet.bundled(args.ri_aux or f"{args.basis}-rifit")
    routes = [f"db{k}" for k in range(args.steps + 1)] + ["mp1"]
    names = {f"db{k}": f"DB k={k}" for k in range(args.steps + 1)}
    names["mp1"] = "MP1+MP2"

    print(
        f"{args.basis}, JK {args.jk_aux}; PAOs optimized on isolated monomers and "
        "transferred to the dimer; unscreened builds.\nE_int in kcal/mol (no "
        "counterpoise); errors vs ref; dE_dimer = absolute dimer error, mEh."
    )
    summary = []
    for name in args.dimers:
        t0 = time.perf_counter()
        dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
        mons = split_dimer(dimer, DIMERS[name])
        sys_m = [System(m, bs, jk) for m in mons]
        a_m, opt_info = [], []
        for sm in sys_m:
            n = sm.s.shape[0]
            b_ao = sm.ints.df_mo(sm.jk_aux, np.eye(n), np.eye(n))
            counts = sm.counts(0)
            opt = optimize_paos(sm, b_ao, sm.paos("projected"), counts)
            a_m.append(opt.a)
            opt_info.append(f"{opt.evaluations} ev{'' if opt.converged else ' NOT CONV'}")
        sys_d = System(dimer, bs, jk)
        a_d = np.zeros((sys_d.s.shape[0], sum(a.shape[1] for a in a_m)))
        a_d[: a_m[0].shape[0], : a_m[0].shape[1]] = a_m[0]
        a_d[a_m[0].shape[0] :, a_m[0].shape[1] :] = a_m[1]
        res = [evaluate(s, a, ri, args.steps, args.omega) for s, a in
               ((sys_d, a_d), (sys_m[0], a_m[0]), (sys_m[1], a_m[1]))]

        def e_int(key: str) -> float:
            d, a, b = (r[key] for r in res)
            return (d - a - b) * MH

        ref_hf = e_int("ref_hf")
        ref_tot = e_int("ref_hf") + e_int("ref_c")
        print(
            f"\n{name}: N {sys_d.s.shape[0]}, M {a_d.shape[1]}; monomer PAO opt "
            f"{', '.join(opt_info)}; {time.perf_counter() - t0:.0f} s"
        )
        print(
            f"  {'route':<10}{'E_int HF':>10}{'err':>9}{'E_int tot':>11}{'err':>9}"
            f"{'dE_dimer HF':>13}{'dE_dimer tot':>14}"
        )
        print(f"  {'ref':<10}{ref_hf:>10.3f}{'':>9}{ref_tot:>11.3f}")
        row = {"name": name, "ref": ref_tot}
        for r in routes:
            hf = e_int(f"{r}_hf")
            tot = hf + e_int(f"{r}_c")
            dhf = (res[0][f"{r}_hf"] - res[0]["ref_hf"]) * 1e3
            dtot = dhf + (res[0][f"{r}_c"] - res[0]["ref_c"]) * 1e3
            print(
                f"  {names[r]:<10}{hf:>10.3f}{hf - ref_hf:>9.3f}{tot:>11.3f}"
                f"{tot - ref_tot:>9.3f}{dhf:>13.3f}{dtot:>14.3f}"
            )
            row[r] = tot - ref_tot
        summary.append(row)

    print("\nE_int(HF + att-MP2) error, kcal/mol")
    print(f"  {'dimer':<18}{'ref':>8}" + "".join(f"{names[r]:>10}" for r in routes))
    for row in summary:
        print(
            f"  {row['name']:<18}{row['ref']:>8.3f}"
            + "".join(f"{row[r]:>10.3f}" for r in routes)
        )
    mae = {r: np.mean([abs(row[r]) for row in summary]) for r in routes}
    print(f"  {'MAE':<18}{'':>8}" + "".join(f"{mae[r]:>10.3f}" for r in routes))


if __name__ == "__main__":
    main()
