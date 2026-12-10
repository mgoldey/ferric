"""The k-step dual-basis route on ferric's compiled DF-JK, against a truncated SCF.

Every full-basis Fock build here is ferric's own RI-J/RI-K (AoIntegrals.df_jk),
unscreened, on the same fitting basis as the reference SCF, so a build costs the
same in both routes and the comparison is in builds and seconds.

From the PAO density P0 (C8-optimized PAOs transferred to C_n, as pao_scale.py):

  Roothaan   P_{k+1} = aufbau(F[P_k]); energy E_DB(k) = E[P_k] + Tr[(P_{k+1}-P_k) F[P_k]]
             (what pao_refine.py does, without screening).
  DIIS       the same builds, but P_{k+1} = aufbau(DIIS-extrapolated F). Each build is
             scored by E[P_k] (what a truncated SCF reports) and by the dual-basis
             energy of F[P_k] (aufbau of F[P_k] itself, one extra diagonalization).
  ref        ferric.run_rhf from its own guess to 1e-10 / 1e-8 (cached, pao_scale.py).
  ferric     ferric.run_rhf from its own guess stopped after b iterations (E and wall
             time, setup included): the truncated SCF the route has to beat.

K is built by DfJk.k_occ (the occupied path, as inside run_rhf); DfJk.k(D) took
the general density path and cost 16 s per build at C24.

Errors are mEh per carbon against ref.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import ferric
import numpy as np

from pao_df import df_rhf, orthogonalizer
from pao_scale import alkane, pao_factor, reference, transfer_paos

CACHE = Path(__file__).parent / ".pao_scale_cache"


class Fock:
    """Closed-shell Fock builds through ferric's compiled DF-JK, timed."""

    def __init__(self, sys, jk_aux, memory_gb: float):
        t0 = time.perf_counter()
        self.sys = sys
        self.dfjk = sys.ints.df_jk(jk_aux, memory_budget_gb=memory_gb)
        self.e_nuc = sys.ints.nuclear_repulsion()
        self.x = orthogonalizer(sys.s)
        self.setup_s = time.perf_counter() - t0
        self.build_s: list[float] = []

    def __call__(self, c: np.ndarray) -> tuple[np.ndarray, float]:
        """F and E of the closed-shell density 2 c c^T (K by the occupied path)."""
        p = 2.0 * c @ c.T
        t0 = time.perf_counter()
        j = self.dfjk.j(p)
        k = self.dfjk.k_occ(np.sqrt(2.0) * c)
        self.build_s.append(time.perf_counter() - t0)
        f = self.sys.h + j - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc

    def aufbau(self, f: np.ndarray) -> np.ndarray:
        _, u = np.linalg.eigh(self.x.T @ f @ self.x)
        return (self.x @ u)[:, : self.sys.nocc]


def roothaan(fock: Fock, c0: np.ndarray, builds: int) -> list[float]:
    c, out = c0, []
    for _ in range(builds):
        f, e = fock(c)
        c_next = fock.aufbau(f)
        out.append(e + 2.0 * float(np.sum((c_next @ c_next.T - c @ c.T) * f)))
        c = c_next
    return out


def diis(fock: Fock, c0: np.ndarray, builds: int, size: int = 8):
    """[(E[P_k], E_DB(F[P_k]))] per build."""
    s, x = fock.sys.s, fock.x
    c, fs, errs, out = c0, [], [], []
    for _ in range(builds):
        f, e = fock(c)
        p = 2.0 * c @ c.T
        c_db = fock.aufbau(f)
        e_db = e + float(np.sum((2.0 * c_db @ c_db.T - p) * f))
        out.append((e, e_db))
        err = x.T @ (f @ p @ s - s @ p @ f) @ x
        fs, errs = (fs + [f])[-size:], (errs + [err])[-size:]
        n = len(fs)
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        b[:n, :n] = [[np.sum(ei * ej) for ej in errs] for ei in errs]
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        coef = np.linalg.solve(b, rhs)[:n]
        c = fock.aufbau(sum(w * fi for w, fi in zip(coef, fs)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
    ap.add_argument("--roothaan", type=int, default=4)
    ap.add_argument("--diis", type=int, default=12)
    ap.add_argument("--memory-gb", type=float, default=8.0)
    ap.add_argument("--ferric-iters", type=int, nargs="*", default=[2, 3, 4, 6, 8])
    args = ap.parse_args()
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    tmpl = alkane(8, bs, jk)
    a_t = np.load(CACHE / f"paos_{args.basis}_{args.jk_aux}_C8.npy")
    print(
        f"{args.basis}, JK {args.jk_aux}; ferric compiled DF-JK builds, unscreened; "
        "errors in mEh/C vs ferric RI-JK RHF"
    )
    for n in args.sizes:
        sys = alkane(n, bs, jk)
        e_ref, it_ref, t_ref = reference(n, args.basis, args.jk_aux, args.memory_gb, CACHE)
        t0 = time.perf_counter()
        a = transfer_paos(tmpl, a_t, sys, sys.counts(0))
        pao = df_rhf(
            pao_factor(sys, a), a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc,
            sys.ints.nuclear_repulsion(),
        )
        t_pao = time.perf_counter() - t0
        c0 = a @ pao.mo_coeff[:, : sys.nocc]
        fock = Fock(sys, jk, args.memory_gb)
        rt = roothaan(fock, c0, args.roothaan)
        dd = diis(fock, c0, args.diis)
        # ferric's own SCF from its default guess, stopped after b iterations
        trunc = {}
        for b in args.ferric_iters:
            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = ferric.run_rhf(
                    sys.mol, bs, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux,
                    max_iter=b, memory_budget_gb=args.memory_gb,
                )
            trunc[b] = (r.energy, time.perf_counter() - t1)
        t_build = float(np.median(fock.build_s))
        err = lambda e: (e - e_ref) * 1e3 / n  # noqa: E731
        print(
            f"\nC{n}: N {sys.s.shape[0]}; PAO SCF {t_pao:.1f} s ({pao.iterations} it); "
            f"DF-JK setup {fock.setup_s:.1f} s, one build {t_build:.2f} s; "
            f"ref SCF {it_ref} it, {t_ref:.1f} s"
        )
        print(
            f"  {'builds':>6}{'Roothaan DB':>13}{'DIIS E[P]':>12}{'DIIS DB':>10}{'route s':>9}"
            f"{'ferric E':>10}{'ferric s':>10}"
        )
        for b in range(max(args.roothaan, args.diis)):
            r = f"{err(rt[b]):13.4f}" if b < len(rt) else " " * 13
            e, edb = dd[b] if b < len(dd) else (float("nan"),) * 2
            route = t_pao + fock.setup_s + (b + 1) * t_build
            fe = f"{err(trunc[b + 1][0]):10.4f}{trunc[b + 1][1]:10.1f}" if b + 1 in trunc else ""
            print(f"  {b + 1:>6}{r}{err(e):12.4f}{err(edb):10.4f}{route:9.1f}{fe}")


if __name__ == "__main__":
    main()
