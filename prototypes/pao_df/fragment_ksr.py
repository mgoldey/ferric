"""Brainstorm item 5: transfer each fragment's short-range exchange block.

Dual-operator route (item 2) with one more saving: during the dimer's SR-HF
iterations the intra-fragment blocks K_sr[AA] and K_sr[BB] are FROZEN at the
isolated monomers' converged values; only the inter-fragment block K_sr[AB] is
rebuilt from the current density (in a cluster, the only part that changes
with the environment). Then b full-HF builds scored by the dual-basis energy.

Measures the HF interaction energy error of that route against converged
full HF, next to item 2 without freezing. Blocks are built dense and then
replaced (accuracy only, not cost).
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from dual_operator import Ham
from pao_df import MOLECULES, System, split_dimer

MH = 627.509474
FIRST = {"water_dimer": 3, "ammonia_dimer": 4, "methane_dimer": 5, "ethylene_dimer": 6,
         "benzene_dimer_T": 12}


class FrozenHam(Ham):
    def __init__(self, sys, jk_aux, omega, k_frozen, blocks):
        super().__init__(sys, jk_aux, omega)
        self.k_frozen, self.blocks = k_frozen, blocks

    def fock(self, c, short):
        if not short:
            return super().fock(c, short)
        p = 2.0 * c @ c.T
        k = self.sr.k_occ(np.sqrt(2.0) * c)
        for sl in self.blocks:
            k[sl, sl] = self.k_frozen[sl, sl]
        f = self.sys.h + self.full.j(p) - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", nargs="+", default=["cc-pvdz", "aug-cc-pvdz"])
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--builds", type=int, default=3)
    ap.add_argument("--dimers", nargs="+", default=list(FIRST))
    args = ap.parse_args()
    jk = ferric.BasisSet.bundled(args.jk_aux)
    for basis in args.basis:
        bs = ferric.BasisSet.bundled(basis)
        print(f"\n{basis}, omega {args.omega}/Å: HF E_int error (kcal/mol) after b full builds, "
              "dual-basis energy; 'free' = item 2, 'frozen' = intra-fragment K_sr from monomers")
        print(f"  {'dimer':<16}{'ref':>8}" + "".join(
            f"{'free b=' + str(b + 1):>11}{'frozen b=' + str(b + 1):>13}" for b in range(args.builds)))
        for name in args.dimers:
            dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
            mons = split_dimer(dimer, FIRST[name])
            e_ref, e_free, k_mono, n_mono = [], [], [], []
            for m in (dimer, *mons):
                sys = System(m, bs, jk)
                ham = Ham(sys, jk, args.omega)
                c0 = ham.aufbau(sys.h)
                c_hf, _ = ham.scf(c0, short=False, builds=100)
                e_ref.append(ham.fock(c_hf, short=False)[1])
                c_sr, _ = ham.scf(c0, short=True, builds=100)
                e_free.append([d for _, d in ham.scf(c_sr, short=False, builds=args.builds)[1]])
                if m is not dimer:
                    k_mono.append(ham.sr.k_occ(np.sqrt(2.0) * c_sr))
                    n_mono.append(sys.s.shape[0])
            sys_d = System(dimer, bs, jk)
            n = sys_d.s.shape[0]
            k_frozen = np.zeros((n, n))
            k_frozen[: n_mono[0], : n_mono[0]] = k_mono[0]
            k_frozen[n_mono[0]:, n_mono[0]:] = k_mono[1]
            blocks = [slice(0, n_mono[0]), slice(n_mono[0], n)]
            fh = FrozenHam(sys_d, jk, args.omega, k_frozen, blocks)
            c0 = fh.aufbau(sys_d.h)
            c_sr, _ = fh.scf(c0, short=True, builds=100)
            e_frozen = [d for _, d in fh.scf(c_sr, short=False, builds=args.builds)[1]]
            ref = (e_ref[0] - e_ref[1] - e_ref[2]) * MH
            row = f"  {name:<16}{ref:>8.3f}"
            for b in range(args.builds):
                mono = e_free[1][b] + e_free[2][b]
                row += f"{(e_free[0][b] - mono) * MH - ref:>11.3f}{(e_frozen[b] - mono) * MH - ref:>13.3f}"
            print(row, flush=True)


if __name__ == "__main__":
    main()
