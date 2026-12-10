"""Option 1: PAO SCF, then a few screened full-basis SCF steps.

Each step is one full-basis Fock build of the current density with
Split-RI-J (no stored 3-index tensor) and domain-local exchange
(pao_local.LocalK: per-carbon groups of localized occupied orbitals, AO rows
within ``--ext``, fit on aux within ``--fit``), then one diagonalization.
Step 0 is the PAO density itself; the +DB estimate of step k is
E[P_k] + Tr[(P_{k+1} - P_k) F_k].

Second question: are PAOs an efficient guess builder? Each step's density is
handed to ferric's full-basis RI-JK RHF as ``dm0`` and the remaining
iterations and wall time are compared with ferric's own default guess
(same convergence: energy 1e-10, density 1e-8).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import ferric
import numpy as np

from pao_df import MOLECULES, df_rhf
from pao_local import (
    LocalK,
    mulliken_charges,
    pipek_mezey,
    project_local,
    reduced_orthogonalizer,
)
from pao_scale import FullBasis, alkane, pao_factor, reference, transfer_paos

CACHE = Path(__file__).with_name(".pao_scale_cache")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--fit", type=float, default=5.0)
    ap.add_argument("--ext", type=float, default=7.0)
    ap.add_argument("--exact-max-n", type=int, default=16)
    ap.add_argument("--memory-gb", type=float, default=4.0)
    ap.add_argument("--no-guess", action="store_true", help="skip the dm0 SCF runs")
    ap.add_argument(
        "--relocalize",
        action="store_true",
        help="Pipek-Mezey re-localize each step's orbitals in the full basis and rebuild the domains",
    )
    args = ap.parse_args()
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    tmpl = alkane(8, bs, jk)
    a_t = np.load(CACHE / f"paos_{args.basis}_{args.jk_aux}_C8.npy")
    print(
        f"{args.basis}, fit {args.fit} A, ext {args.ext} A. E[P_k]: screened energy of step k's "
        "density; err in mEh/C vs full-basis RI-JK RHF; dscr = screened - exact E[P_k], uEh"
    )
    for n in args.sizes:
        sys = alkane(n, bs, jk)
        mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz"))
        counts = sys.counts(0)
        e_ref, it_ref, t_ref = reference(n, args.basis, args.jk_aux, args.memory_gb, CACHE)
        e_nuc = sys.ints.nuclear_repulsion()

        # PAO SCF
        t0 = time.perf_counter()
        a = transfer_paos(tmpl, a_t, sys, counts)
        sp = a.T @ sys.s @ a
        pao = df_rhf(pao_factor(sys, a), sp, a.T @ sys.h @ a, sys.nocc, e_nuc)
        t_pao = time.perf_counter() - t0

        # localized occupied orbitals (PAO space) and the local-K domains
        t0 = time.perf_counter()
        cols = np.concatenate([[0], np.cumsum(counts)])
        blocks = [np.arange(cols[i], cols[i + 1]) for i in range(len(counts))]
        c_loc_pao = pipek_mezey(pao.mo_coeff[:, : sys.nocc], sp, blocks)
        q_diag = np.einsum("aii->ai", mulliken_charges(c_loc_pao, sp, blocks))
        c_loc0 = a @ c_loc_pao
        lk = LocalK(sys, args.fit, args.ext)
        lk.setup(q_diag, c_loc0)
        sj = sys.ints.split_ri_j(jk)
        x = reduced_orthogonalizer(sys.s, np.ones(sys.s.shape[0], dtype=bool))
        t_setup = time.perf_counter() - t0
        full = FullBasis(sys, args.memory_gb) if n <= args.exact_max_n else None

        print(
            f"\nC{n}: N {sys.s.shape[0]}, PAO SCF {t_pao:.1f} s ({pao.iterations} it), "
            f"local setup {t_setup:.1f} s; reference SCF {it_ref} it, {t_ref:.1f} s"
        )
        print(f"{'k':>3}{'E[P_k] err':>11}{'+DB err':>9}{'+MP1 S':>9}{'dscr':>9}{'step s':>8}{'cum s':>8}"
              f"{'dm0 it':>7}{'dm0 s':>7}{'route s':>9}{'tail':>9}")
        c_occ = c_loc0  # current occupied space, as local orbitals
        cum = t_pao + t_setup
        for k in range(args.steps):
            t0 = time.perf_counter()
            c_l = c_occ if k == 0 else project_local(c_loc0, c_occ, sys.s)
            if k > 0 and args.relocalize:
                c_l = pipek_mezey(c_l, sys.s, sys.blocks)
                q_full = np.einsum("aii->ai", mulliken_charges(c_l, sys.s, sys.blocks))
                lk = LocalK(sys, args.fit, args.ext)
                lk.setup(q_full, c_l)
            tail = max(
                float(1.0 - np.sum(c_l[d.aos][:, d.orbitals] * (sys.s[np.ix_(d.aos, d.aos)] @ c_l[d.aos][:, d.orbitals]), axis=0).min())
                for d in lk.domains
            )
            p = 2.0 * c_l @ c_l.T
            f = sys.h + sj.j(p) - 0.5 * lk.k(c_l)
            e_k = 0.5 * float(np.sum(p * (sys.h + f))) + e_nuc
            _, u = np.linalg.eigh(x.T @ f @ x)
            c_next = (x @ u)[:, : sys.nocc]
            p_next = 2.0 * c_next @ c_next.T
            e_db = e_k + float(np.sum((p_next - p) * f))
            # first-order (MP1) singles of the non-self-consistent P_k: semicanonicalize
            # F_k in P_k's occupied and virtual spaces, E_s = -2 sum |F_ia|^2/(e_a - e_i)
            co = c_l @ np.linalg.inv(np.linalg.cholesky(c_l.T @ sys.s @ c_l)).T
            q = np.eye(len(f)) - co @ co.T @ sys.s
            cv_all = q @ x
            wv, vv = np.linalg.eigh(cv_all.T @ sys.s @ cv_all)
            keep = wv > 1e-6
            cv = cv_all @ (vv[:, keep] / np.sqrt(wv[keep]))
            eo, uo = np.linalg.eigh(co.T @ f @ co)
            ev, uv = np.linalg.eigh(cv.T @ f @ cv)
            f_ov = uo.T @ (co.T @ f @ cv) @ uv
            e_s = -2.0 * float(np.sum(f_ov**2 / (ev[None, :] - eo[:, None])))
            step_s = time.perf_counter() - t0
            cum += step_s
            dscr = float("nan")
            if full is not None:
                dscr = (e_k - full.fock(c_l)[1]) * 1e6
            dm0_it, dm0_s, route = "-", "-", "-"
            if not args.no_guess:
                t1 = time.perf_counter()
                r = ferric.run_rhf(
                    mol, bs, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux, energy_conv=1e-10,
                    density_conv=1e-8, memory_budget_gb=args.memory_gb, dm0=p,
                )
                s = time.perf_counter() - t1
                if abs(r.energy - e_ref) > 1e-7:
                    raise AssertionError(f"dm0 SCF reached {r.energy}, reference {e_ref}")
                dm0_it, dm0_s, route = r.iterations, f"{s:.1f}", f"{cum - step_s + s:.1f}"
            print(
                f"{k:>3}{(e_k - e_ref) * 1e3 / n:>11.4f}{(e_db - e_ref) * 1e3 / n:>9.4f}"
                f"{(e_k + e_s - e_ref) * 1e3 / n:>9.4f}"
                f"{dscr:>9.1f}{step_s:>8.1f}{cum:>8.1f}{dm0_it:>7}{dm0_s:>7}{route:>9}{tail:>9.1e}",
                flush=True,
            )
            c_occ = c_next
        del full


if __name__ == "__main__":
    main()
