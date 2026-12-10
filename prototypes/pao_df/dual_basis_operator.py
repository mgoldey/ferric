"""Dual basis x dual operator: short-range HF in cc-pVDZ, full exchange in aug-cc-pVDZ.

Brainstorm follow-up. Idea 1 showed short-range exchange is not sparser than
full exchange in aug-cc-pVDZ (the diffuse functions set the decay), so a
short-range SCF in the augmented basis is not cheaper per build. Short-range
exchange in a compact basis is local (cc-pVDZ screened K was linear at 7 A).
So: converge SR-HF in the SMALL basis, project its occupied orbitals into the
large basis, then b full-exchange DIIS builds in the large basis scored with
the dual-basis energy E[P] + Tr[(P' - P) F[P]].

Starts compared (all then use the same full builds in the large basis):
  hf-small  converged full HF in the small basis (the standard dual-basis start)
  sr-small  converged SR-HF in the small basis   (the new combination)
  sr-big    converged SR-HF in the large basis   (idea 2)
Accuracy only; every build is ferric's dense DF-JK.
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from dual_operator import MH, Ham
from pao_df import MOLECULES, System, split_dimer

FIRST = {"water_dimer": 3, "ammonia_dimer": 4, "methane_dimer": 5, "ethylene_dimer": 6}


def project(big: Ham, small_basis, c_small: np.ndarray) -> np.ndarray:
    """Occupied orbitals of the small basis, projected and S-orthonormalized."""
    s_bs = big.sys.ints.overlap_with(small_basis)
    c = big.x @ (big.x.T @ s_bs @ c_small)
    m = c.T @ big.sys.s @ c
    w, v = np.linalg.eigh(m)
    return c @ (v @ np.diag(w**-0.5) @ v.T)


def run(mol, small, big, jk, omega: float, builds: int) -> dict:
    hs = Ham(System(mol, small, jk), jk, omega)
    hb = Ham(System(mol, big, jk), jk, omega)
    c0s, c0b = hs.aufbau(hs.sys.h), hb.aufbau(hb.sys.h)
    c_ref, _ = hb.scf(c0b, short=False, builds=60)
    out = {"ref": hb.fock(c_ref, short=False)[1]}
    starts = {
        "hf-small": project(hb, small, hs.scf(c0s, short=False, builds=60)[0]),
        "sr-small": project(hb, small, hs.scf(c0s, short=True, builds=80)[0]),
        "sr-big": hb.scf(c0b, short=True, builds=80)[0],
    }
    for k, c in starts.items():
        out[k] = [d for _, d in hb.scf(c, short=False, builds=builds)[1]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--small", default="cc-pvdz")
    ap.add_argument("--big", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--builds", type=int, default=3)
    ap.add_argument("--alkanes", type=int, nargs="*", default=[8])
    ap.add_argument("--dimers", nargs="*", default=list(FIRST))
    a = ap.parse_args()
    small, big, jk = (ferric.BasisSet.bundled(x) for x in (a.small, a.big, a.jk_aux))
    keys = ["hf-small", "sr-small", "sr-big"]
    hdr = "".join(f"{k + ' b=' + str(b + 1):>16}" for k in keys for b in range(a.builds))
    print(f"{a.small} -> {a.big}, omega {a.omega}/A; dual-basis energy after b full builds")
    for n in a.alkanes:
        r = run(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz")),
                small, big, jk, a.omega, a.builds)
        print(f"\nC{n}: error, mEh per carbon\n{'':16}{hdr}")
        print(f"{'':16}" + "".join(f"{(e - r['ref']) * 1e3 / n:>16.4f}"
                                   for k in keys for e in r[k]))
    print(f"\nHF E_int error, kcal/mol\n{'dimer':16}{hdr}")
    for name in a.dimers:
        d = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
        rs = [run(m, small, big, jk, a.omega, a.builds) for m in (d, *split_dimer(d, FIRST[name]))]
        ref = (rs[0]["ref"] - rs[1]["ref"] - rs[2]["ref"]) * MH
        errs = [(rs[0][k][b] - rs[1][k][b] - rs[2][k][b]) * MH - ref
                for k in keys for b in range(a.builds)]
        print(f"{name:16}" + "".join(f"{e:>16.3f}" for e in errs))


if __name__ == "__main__":
    main()
