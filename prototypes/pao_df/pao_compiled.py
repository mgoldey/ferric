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

Errors are mEh per carbon against ref.
"""

from __future__ import annotations

import argparse
import time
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

    def __call__(self, p: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        j, k = self.dfjk.jk(p)
        self.build_s.append(time.perf_counter() - t0)
        f = self.sys.h + j - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc

    def aufbau(self, f: np.ndarray) -> np.ndarray:
        _, u = np.linalg.eigh(self.x.T @ f @ self.x)
        c = (self.x @ u)[:, : self.sys.nocc]
        return 2.0 * c @ c.T


def roothaan(fock: Fock, p0: np.ndarray, builds: int) -> list[float]:
    p, out = p0, []
    for _ in range(builds):
        f, e = fock(p)
        p_next = fock.aufbau(f)
        out.append(e + float(np.sum((p_next - p) * f)))
        p = p_next
    return out


def diis(fock: Fock, p0: np.ndarray, builds: int, size: int = 8):
    """[(E[P_k], E_DB(F[P_k]))] per build."""
    s, x = fock.sys.s, fock.x
    p, fs, errs, out = p0, [], [], []
    for _ in range(builds):
        f, e = fock(p)
        e_db = e + float(np.sum((fock.aufbau(f) - p) * f))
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
        p = fock.aufbau(sum(c * fi for c, fi in zip(coef, fs)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24])
    ap.add_argument("--roothaan", type=int, default=4)
    ap.add_argument("--diis", type=int, default=12)
    ap.add_argument("--memory-gb", type=float, default=8.0)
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
        p0 = 2.0 * c0 @ c0.T
        fock = Fock(sys, jk, args.memory_gb)
        rt = roothaan(fock, p0, args.roothaan)
        dd = diis(fock, p0, args.diis)
        t_build = float(np.median(fock.build_s))
        err = lambda e: (e - e_ref) * 1e3 / n  # noqa: E731
        print(
            f"\nC{n}: N {sys.s.shape[0]}; PAO SCF {t_pao:.1f} s ({pao.iterations} it); "
            f"DF-JK setup {fock.setup_s:.1f} s, one build {t_build:.2f} s; "
            f"ref SCF {it_ref} it, {t_ref:.1f} s"
        )
        print(f"  {'builds':>6}{'Roothaan DB':>13}{'DIIS E[P]':>12}{'DIIS DB':>10}{'route s':>9}")
        for b in range(max(args.roothaan, args.diis)):
            r = f"{err(rt[b]):13.4f}" if b < len(rt) else " " * 13
            e, edb = dd[b] if b < len(dd) else (float("nan"),) * 2
            route = t_pao + fock.setup_s + (b + 1) * t_build
            print(f"  {b + 1:>6}{r}{err(e):12.4f}{err(edb):10.4f}{route:9.1f}")


if __name__ == "__main__":
    main()
