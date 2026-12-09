"""Optimized polarized atomic orbitals: the PAO-SCF of Lee and Head-Gordon.

pao_df.py FREEZES the PAOs. Here the PAO coefficients A (block-diagonal by
atom: each PAO is a combination of its own atom's AOs only) are VARIATIONAL:

    E(A) = min over the PAO-space SCF of E_HF[P = A P' A^T],

minimized over the nonzero blocks of A. At a converged PAO-space SCF the
orbital coefficients c are stationary, so the gradient needs no response
(Hellmann-Feynman in A):

    dE/dA = 2 (F A P' - S A W'),   P' = 2 c c^T,   W' = 2 c eps c^T,

with F = F[A P' A^T] the full-basis Fock matrix and eps the occupied PAO-space
orbital energies, masked to the atom blocks. tests check it against central
differences.

What this measures: the error of an energy-optimal PAO set of a given size.
That is the ceiling for every frozen choice (pao_df.py): if optimized minimal
PAOs are not accurate, no frozen minimal PAOs will be. What it does NOT show
is a cheaper SCF: every gradient needs a full-basis Fock build, which is the
cost frozen PAOs were meant to avoid. A practical scheme needs the optimized
PAOs without that, e.g. predicted from geometry (PAO-ML) or optimized once and
carried along a trajectory.

E(A) is unchanged by any invertible mixing of an atom's own PAOs, so the
minimum is a manifold; L-BFGS does not mind.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.optimize

from pao_df import System, df_jk, df_rhf


def pao_factor(b_ao: np.ndarray, a: np.ndarray) -> np.ndarray:
    """B'^P = A^T B^P A for every P: the fitted factor in the PAO basis, which
    equals ints.df_mo(aux, A, A) because the fit is linear in the pair."""
    naux, n, _ = b_ao.shape
    half = (b_ao.reshape(naux * n, n) @ a).reshape(naux, n, a.shape[1])
    return np.matmul(a.T, half)


@dataclass
class Evaluation:
    energy: float
    grad: np.ndarray  # (nao, M), masked to the atom blocks
    density: np.ndarray  # total AO density A P' A^T
    iterations: int  # PAO-space SCF iterations


class PaoEnergy:
    """E(A) and dE/dA for PAOs confined to atom blocks of fixed sizes."""

    def __init__(self, sys: System, b_ao: np.ndarray, counts: list[int]):
        self.sys, self.b_ao, self.counts = sys, b_ao, counts
        n = sys.s.shape[0]
        self.mask = np.zeros((n, sum(counts)), dtype=bool)
        col = 0
        for idx, k in zip(sys.blocks, counts):
            self.mask[idx, col : col + k] = True
            col += k
        self.e_nuc = sys.ints.nuclear_repulsion()
        self._last_density: np.ndarray | None = None
        self.evaluations = 0
        self.scf_iterations = 0

    def pack(self, a: np.ndarray) -> np.ndarray:
        return a[self.mask]

    def unpack(self, x: np.ndarray) -> np.ndarray:
        a = np.zeros(self.mask.shape)
        a[self.mask] = x
        return a

    def evaluate(
        self, a: np.ndarray, e_conv: float = 1e-12, d_conv: float = 1e-10
    ) -> Evaluation:
        s, h, nocc = self.sys.s, self.sys.h, self.sys.nocc
        sp, hp = a.T @ s @ a, a.T @ h @ a
        dm0 = None
        if self._last_density is not None:
            # The previous AO density, least-squares projected into the new
            # PAO space: P' = S'^-1 A^T S P S A S'^-1.
            t = np.linalg.solve(sp, a.T @ s)
            dm0 = t @ self._last_density @ t.T
        scf = df_rhf(
            pao_factor(self.b_ao, a), sp, hp, nocc, self.e_nuc, dm0, e_conv, d_conv
        )
        cp, eps = scf.mo_coeff[:, :nocc], scf.mo_energy[:nocc]
        c = a @ cp
        p = 2.0 * c @ c.T
        j, k = df_jk(self.b_ao, p, c)
        f = h + j - 0.5 * k
        pp = 2.0 * cp @ cp.T
        wp = 2.0 * (cp * eps) @ cp.T
        grad = 2.0 * (f @ a @ pp - s @ a @ wp)
        grad[~self.mask] = 0.0
        self._last_density = p
        self.evaluations += 1
        self.scf_iterations += scf.iterations
        return Evaluation(scf.e_tot, grad, p, scf.iterations)

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        ev = self.evaluate(self.unpack(x))
        return ev.energy, self.pack(ev.grad)


def normalize_blocks(sys: System, a: np.ndarray, counts: list[int]) -> np.ndarray:
    """Lowdin-orthonormalize each atom's PAOs in its own S_AA (E is invariant)."""
    out = a.copy()
    col = 0
    for idx, k in zip(sys.blocks, counts):
        blk = out[idx, col : col + k]
        m = blk.T @ sys.s[np.ix_(idx, idx)] @ blk
        w, v = np.linalg.eigh(m)
        out[idx, col : col + k] = blk @ (v / np.sqrt(w)) @ v.T
        col += k
    return out


@dataclass
class OptResult:
    a: np.ndarray
    energy: float
    e_start: float
    evaluations: int
    scf_iterations: int
    gradient_norm: float
    seconds: float
    converged: bool
    message: str


def optimize_paos(
    sys: System,
    b_ao: np.ndarray,
    a0: np.ndarray,
    counts: list[int],
    gtol: float = 1e-5,
    max_iter: int = 500,
) -> OptResult:
    """Minimize the PAO-SCF energy over the atom blocks of A from a0 (L-BFGS)."""
    fun = PaoEnergy(sys, b_ao, counts)
    a0 = normalize_blocks(sys, a0, counts)
    e_start = fun.evaluate(a0).energy
    t0 = time.perf_counter()
    res = scipy.optimize.minimize(
        fun,
        fun.pack(a0),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": gtol, "maxiter": max_iter, "maxcor": 20},
    )
    a = normalize_blocks(sys, fun.unpack(res.x), counts)
    final = fun.evaluate(a)
    return OptResult(
        a=a,
        energy=final.energy,
        e_start=e_start,
        evaluations=fun.evaluations,
        scf_iterations=fun.scf_iterations,
        gradient_norm=float(np.abs(fun.pack(final.grad)).max()),
        seconds=time.perf_counter() - t0,
        converged=bool(res.success),
        message=str(res.message),
    )


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

MH = 627.509474  # kcal/mol per Hartree


def run_optimized(sys: System, extra: int, ri_aux=None, omega: float = 0.420) -> dict:
    """Full-basis reference, frozen `projected` PAOs, then optimized PAOs from
    them, each followed by the dual-basis correction (and att-MP2 if ri_aux)."""
    from pao_df import att_mp2_correlation, dual_basis_correction

    n, e_nuc = sys.s.shape[0], sys.ints.nuclear_repulsion()
    b_ao = sys.ints.df_mo(sys.jk_aux, np.eye(n), np.eye(n))
    ref = df_rhf(b_ao, sys.s, sys.h, sys.nocc, e_nuc)
    counts = sys.counts(extra)
    a0 = sys.paos("projected", extra=extra)
    opt = optimize_paos(sys, b_ao, a0, counts)
    out = {
        "n": n,
        "m": sum(counts),
        "e_ref": ref.e_tot,
        "iters_ref": ref.iterations,
        "opt": opt,
    }
    if ri_aux is not None:
        out["att_ref"] = att_mp2_correlation(
            sys.ints, ri_aux, ref.mo_coeff, ref.mo_energy, sys.nocc, omega
        )
    for label, a in (("frozen", a0), ("optimized", opt.a)):
        pao = df_rhf(
            pao_factor(b_ao, a), a.T @ sys.s @ a, a.T @ sys.h @ a, sys.nocc, e_nuc
        )
        corr = dual_basis_correction(sys, b_ao, a @ pao.mo_coeff[:, : sys.nocc])
        row = {"e_pao": pao.e_tot, "e_db": corr.e_db, "e_p1": corr.e_p1}
        if ri_aux is not None:
            row["e_att"] = att_mp2_correlation(
                sys.ints, ri_aux, corr.mo_coeff, corr.mo_energy, sys.nocc, omega
            )
        out[label] = row
    return out


def main() -> None:
    import argparse

    import ferric
    from pao_df import MOLECULES, split_dimer

    ap = argparse.ArgumentParser(description="optimized PAOs vs frozen PAOs")
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default="aug-cc-pvdz-rifit")
    ap.add_argument("--extra", type=int, nargs="*", default=[0, 1])
    ap.add_argument(
        "--molecules",
        nargs="*",
        default=["water.xyz", "nh3.xyz", "methane.xyz", "h2co.xyz", "benzene.xyz"],
    )
    ap.add_argument("--no-dimer", action="store_true")
    args = ap.parse_args()
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)

    print(f"{args.basis}, JK fit {args.jk_aux}: errors vs full-basis DF-RHF, mEh")
    print(
        f"{'molecule':<10}{'x':>3}{'M':>5}{'(N/M)^2':>9}  {'PAOs':<10}"
        f"{'PAO':>9}{'+DB':>9}{'E[P1]':>9}{'evals':>7}{'SCF it':>8}{'s':>7}"
    )
    for name in args.molecules:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / name))
        sys = System(mol, bs, jk)
        for x in args.extra:
            r = run_optimized(sys, x)
            opt = r["opt"]
            for label in ("frozen", "optimized"):
                row = r[label]
                head = (
                    f"{name.removesuffix('.xyz'):<10}{x:>3}{r['m']:>5}{(r['n'] / r['m']) ** 2:>9.1f}  "
                    if label == "frozen"
                    else " " * 29
                )
                tail = (
                    f"{opt.evaluations:>7}{opt.scf_iterations:>8}{opt.seconds:>7.1f}"
                    + ("" if opt.converged else "  (not converged)")
                    if label == "optimized"
                    else ""
                )
                print(
                    f"{head}{label:<10}{(row['e_pao'] - r['e_ref']) * 1e3:>9.3f}"
                    f"{(row['e_db'] - r['e_ref']) * 1e3:>9.3f}"
                    f"{(row['e_p1'] - r['e_ref']) * 1e3:>9.3f}{tail}"
                )

    if args.no_dimer:
        return
    ri = ferric.BasisSet.bundled(args.ri_aux)
    dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / "water_dimer.xyz"))
    parts = [dimer, *split_dimer(dimer, 3)]
    print("\nWater dimer (S22), interaction energies, kcal/mol, no counterpoise")
    print(f"{'route':<22}{'x':>3}{'HF':>9}{'HF+attMP2':>11}")
    for x in args.extra:
        runs = [run_optimized(System(m, bs, jk), x, ri_aux=ri) for m in parts]

        def e_int(get):
            d, a, b = (get(r) for r in runs)
            return (d - a - b) * MH

        if x == args.extra[0]:
            print(
                f"{'full basis':<22}{'':>3}{e_int(lambda r: r['e_ref']):>9.3f}"
                f"{e_int(lambda r: r['e_ref'] + r['att_ref']):>11.3f}"
            )
        for label in ("frozen", "optimized"):
            print(
                f"{label + ' + DB':<22}{x:>3}{e_int(lambda r: r[label]['e_db']):>9.3f}"
                f"{e_int(lambda r: r[label]['e_db'] + r[label]['e_att']):>11.3f}"
            )
            print(
                f"{label + ' PAO only':<22}{x:>3}{e_int(lambda r: r[label][
                        'e_pao'
                    ]):>9.3f}"
            )


if __name__ == "__main__":
    main()
