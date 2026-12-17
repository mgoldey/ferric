"""Per-pair erf-metric fit residual of pure PARI as a function of the atom pair and distance.

A pure-PARI fit of the product (m on A, l on B) uses aux on {A, B} only, so its residual
||r_ml||^2 = (ml|ml) - (d|ml)^T V_dd^-1 (d|ml) (erf metric) is a property of the two-atom
sub-molecule alone: a table over (Z_A, Z_B, R) is the method's whole error model.
Reported: max over the block of ||r_ml|| (absolute, sqrt(Eh)) and the block's relative
residual sqrt(sum ||r_ml||^2 / sum (ml|ml)).
"""

from __future__ import annotations

import sys

import numpy as np
import scipy.linalg as sl

import ferric
from pari_acc import OMEGA, omega_basis

PAIRS = [(1, 1), (6, 1), (6, 6), (8, 1), (35, 6)]
RS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]


def block(za, zb, r, extra):
    mol = ferric.Molecule.from_arrays([za, zb], [[0, 0, 0], [0, 0, r]], units="bohr",
                                      multiplicity=2 if (za + zb) % 2 else 1)
    bs = ferric.BasisSet.bundled("def2-svp")
    aux = omega_basis([za, zb], extra=extra)
    ints = ferric.AoIntegrals(mol, bs)
    at = np.array(ints.ao_atoms())
    a, b = np.where(at == 0)[0], np.where(at == 1)[0]
    g = np.asarray(ints.eri(operator="erf", omega=OMEGA))
    n = g.shape[0]
    dg = np.einsum("ijij->ij", g.reshape(n, n, n, n))[np.ix_(a, b)]
    x = np.asarray(ints.eri3(aux, operator="erf", omega=OMEGA))[:, a][:, :, b]
    V = np.asarray(ferric.compute_metric_2c(mol, bs, aux, operator="erf", omega=OMEGA))
    c = sl.cho_solve(sl.cho_factor(V), x.reshape(len(V), -1)).reshape(x.shape)
    r2 = np.maximum(dg - np.einsum("pml,pml->ml", x, c), 0)
    return float(np.sqrt(r2).max()), float(np.sqrt(r2.sum() / dg.sum()))


def main() -> None:
    extras = [int(e) for e in sys.argv[1:]] or [0, 1]
    print("pair    R  " + "  ".join(f"abs(e{e})    rel(e{e})" for e in extras))
    for za, zb in PAIRS:
        for r in RS:
            vals = [block(za, zb, r, e) for e in extras]
            print(f"{za:>2}-{zb:<2} {r:5.1f}  " + "  ".join(f"{v[0]:.2e}  {v[1]:.2e}" for v in vals),
                  flush=True)


if __name__ == "__main__":
    main()
