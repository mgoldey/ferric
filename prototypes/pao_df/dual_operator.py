"""Dual-operator SCF: converge with short-range exchange, correct with full exchange.

Idea (brainstorm item 2): the attenuated MP2 already fixes a range 1/omega. If
the reference is converged with only the short-range exchange
K_sr = K[erfc(omega r)/r] (local by construction, whatever the density's
sparsity) and the long-range exchange enters only in one or two full-exchange
steps scored by the dual-basis energy, the expensive non-local K is built 1-2
times instead of every iteration.

This script measures only the ACCURACY half: from the converged SR-HF density,
b full-HF Fock builds (DIIS), each scored by E[P] and by the dual-basis energy
E[P] + Tr[(P' - P) F[P]] (P' = aufbau of F[P]). Errors against the converged
full HF in the same fit. All builds are ferric DF-JK (dense; no screening yet).
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System, orthogonalizer, split_dimer

MH = 627.509474


class LeanJK:
    """J and K with no stored 3-index tensor, for systems whose dense DF-JK
    tensors (naux * nao^2 each) do not fit: J by Split-RI-J, K of c c^T from
    df_mo(aux, 1, c) in aux batches (memory naux_batch * nao * nocc)."""

    def __init__(self, ints, aux, operator="coulomb", omega=None, batch=400):
        self.ints, self.aux, self.op, self.omega, self.batch = ints, aux, operator, omega, batch
        self.eye = np.eye(ints.nao)
        self.naux = ints.n_aux(aux)
        self._j = ints.split_ri_j(aux) if operator == "coulomb" else None

    def j(self, p):
        return self._j.j(p)

    def k_occ(self, c):
        k = np.zeros((self.ints.nao, self.ints.nao))
        for q0 in range(0, self.naux, self.batch):
            b = self.ints.df_mo(self.aux, self.eye, c, self.op, self.omega,
                                aux_range=(q0, min(q0 + self.batch, self.naux)))
            x = b.transpose(1, 0, 2).reshape(self.ints.nao, -1)
            k += x @ x.T
        return k


class Ham:
    def __init__(self, sys: System, jk_aux, omega_ang: float | None, lean: bool = False):
        self.sys, self.x = sys, orthogonalizer(sys.s)
        om = omega_ang / ANGSTROM_TO_BOHR if omega_ang else None
        if lean:
            self.full = LeanJK(sys.ints, jk_aux)
            self.sr = LeanJK(sys.ints, jk_aux, "erfc", om) if omega_ang else None
        else:
            self.full = sys.ints.df_jk(jk_aux)
            self.sr = sys.ints.df_jk(jk_aux, operator="erfc", omega=om) if omega_ang else None
        self.e_nuc = sys.ints.nuclear_repulsion()

    def fock(self, c: np.ndarray, short: bool) -> tuple[np.ndarray, float]:
        """Closed-shell F and E of 2 c c^T; exchange short-range only if `short`."""
        p = 2.0 * c @ c.T
        k = (self.sr if short else self.full).k_occ(np.sqrt(2.0) * c)
        f = self.sys.h + self.full.j(p) - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc

    def aufbau(self, f: np.ndarray) -> np.ndarray:
        _, u = np.linalg.eigh(self.x.T @ f @ self.x)
        return (self.x @ u)[:, : self.sys.nocc]

    def scf(self, c: np.ndarray, short: bool, builds: int, size: int = 8,
            converge: bool = False):
        """DIIS; returns (c, [(E[P_b], E_DB(F[P_b]))])."""
        s, x = self.sys.s, self.x
        fs, errs, out = [], [], []
        for _ in range(builds):
            f, e = self.fock(c, short)
            p = 2.0 * c @ c.T
            if not short:
                cd = self.aufbau(f)
                out.append((e, e + float(np.sum((2.0 * cd @ cd.T - p) * f))))
            err = x.T @ (f @ p @ s - s @ p @ f) @ x
            fs, errs = (fs + [f])[-size:], (errs + [err])[-size:]
            n = len(fs)
            b = -np.ones((n + 1, n + 1))
            b[n, n] = 0.0
            b[:n, :n] = [[np.sum(ei * ej) for ej in errs] for ei in errs]
            rhs = np.zeros(n + 1)
            rhs[n] = -1.0
            coef = np.linalg.solve(b, rhs)[:n]
            c_new = self.aufbau(sum(w * fi for w, fi in zip(coef, fs)))
            if np.abs(c_new @ c_new.T - c @ c.T).max() < 1e-9 and (short or converge):
                return c_new, out
            c = c_new
        return c, out


def run(sys: System, jk_aux, omegas: list[float], builds: int) -> dict:
    ham = Ham(sys, jk_aux, None)
    c0 = ham.aufbau(sys.h)
    c_ref, _ = ham.scf(c0, short=False, builds=60)
    e_ref = ham.fock(c_ref, short=False)[1]
    out = {"ref": e_ref}
    for w in omegas:
        hw = Ham(sys, jk_aux, w)
        c_sr, _ = hw.scf(c0, short=True, builds=80)
        _, rows = hw.scf(c_sr, short=False, builds=builds)
        out[w] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--omegas", type=float, nargs="+", default=[0.42, 0.2, 0.1])
    ap.add_argument("--builds", type=int, default=4)
    ap.add_argument("--alkanes", type=int, nargs="*", default=[8])
    ap.add_argument("--dimers", nargs="*", default=["water_dimer", "ammonia_dimer"])
    args = ap.parse_args()
    bs, jk = ferric.BasisSet.bundled(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    print(
        f"{args.basis}, JK {args.jk_aux}. SR-HF (erfc, omega in 1/A) converged, then b "
        "full-HF DIIS builds; error of E[P] and of the dual-basis energy."
    )
    for n in args.alkanes:
        sys = System(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz")), bs, jk)
        r = run(sys, jk, args.omegas, args.builds)
        print(f"\nC{n} (mEh per carbon)")
        print(f"  {'omega':>6}" + "".join(f"{'b=' + str(b + 1) + ' E / DB':>22}" for b in range(args.builds)))
        for w in args.omegas:
            print(
                f"  {w:>6}"
                + "".join(
                    f"{(e - r['ref']) * 1e3 / n:>11.4f}{(d - r['ref']) * 1e3 / n:>11.4f}"
                    for e, d in r[w]
                )
            )
    first = {"water_dimer": 3, "ammonia_dimer": 4, "methane_dimer": 5, "ethylene_dimer": 6,
             "benzene_dimer_T": 12}
    for name in args.dimers:
        dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
        res = [run(System(m, bs, jk), jk, args.omegas, args.builds)
               for m in (dimer, *split_dimer(dimer, first[name]))]
        ref = (res[0]["ref"] - res[1]["ref"] - res[2]["ref"]) * MH
        print(f"\n{name}: HF E_int {ref:.3f} kcal/mol; error of E_int (dual-basis energy)")
        print(f"  {'omega':>6}" + "".join(f"{'b=' + str(b + 1):>10}" for b in range(args.builds)))
        for w in args.omegas:
            errs = [
                (res[0][w][b][1] - res[1][w][b][1] - res[2][w][b][1]) * MH - ref
                for b in range(args.builds)
            ]
            print(f"  {w:>6}" + "".join(f"{e:>10.3f}" for e in errs))


if __name__ == "__main__":
    main()
