"""Periodic forces and stress from k-point Hartree-Fock: H2 in a small cubic cell.

A check of the machinery, not a study of a material. One H2 molecule (0.74
Angstrom bond along z) is repeated in a 4 Bohr cubic cell, with a (1,1,2)
Monkhorst-Pack k-mesh and STO-3G.

What is and is not checked:

- Stress: one component, against a finite difference of ferric's own energy
  (a consistency check).
- Forces: only that they sum to zero.
- Energy: against PySCF 2.13.1 (KRHF with FFTDF, mesh 31^3, the same k-points)
  to 1e-7 Ha per cell.
- Not converged: this k-mesh is far too coarse for the energy to mean anything
  physical. (2,2,2) gives an energy more than 0.2 Ha higher, and (3,3,3)
  changes it again by more than 0.05 Ha.

The periodic entry points take Angstrom for the geometry and lattice rows.
``jk="dense"`` (the default) is the reference route for toy cells;
production-size cells use ``jk="rsgdf"`` with an auxiliary basis.

Run as a script. Hartree and Bohr unless a line says otherwise.
"""

from __future__ import annotations

import numpy as np

import ferric

BOHR = 0.529177210903  # Angstrom per Bohr
GPA = 29421.01569  # GPa per Hartree/Bohr^3
A_BOHR = 4.0
MESH = (1, 1, 2)
PYSCF_ENERGY = -1.4258185084  # Ha per cell


def cell(strain: float = 0.0):
    """H2 in the cubic cell, with the z direction strained by ``strain``."""
    a = A_BOHR * BOHR
    mol = ferric.Molecule.from_xyz_string(
        f"2\nH2\nH 0 0 0\nH 0 0 {0.74 * (1 + strain)}\n"
    )
    lattice = [[a, 0, 0], [0, a, 0], [0, 0, a * (1 + strain)]]
    return mol, lattice


def energy(strain: float, bs) -> float:
    mol, lattice = cell(strain)
    return ferric.run_rhf_kpts(mol, lattice, bs, MESH, centring="mp").energy


def main() -> None:
    bs = ferric.BasisSet.bundled("sto-3g")
    mol, lattice = cell()
    res = ferric.run_rhf_kpts(
        mol, lattice, bs, MESH, centring="mp", with_gradient=True, with_stress=True
    )
    assert res.converged
    print(f"E = {res.energy:.10f} Ha per cell")
    assert abs(res.energy - PYSCF_ENERGY) < 1e-7

    # dE/dR per cell, and sigma = (1/Omega) dE/d(strain).
    grad = np.array(res.gradient())
    sigma = np.array(res.stress())
    print("gradient on atom 2 (Ha/Bohr):", np.round(grad[1], 6))
    print("stress (GPa):\n", np.round(sigma * GPA, 2))
    print(f"pressure = {-np.trace(sigma) / 3 * GPA:.2f} GPa")
    assert np.abs(grad.sum(axis=0)).max() < 1e-10

    # Strain the cell along z (the atoms scale with it) and difference the energy.
    d = 1.0e-3
    sigma_zz_fd = (energy(d, bs) - energy(-d, bs)) / (2 * d * A_BOHR**3)
    print(f"analytic sigma_zz          = {sigma[2, 2]:.9f} Ha/Bohr^3")
    print(f"finite-difference sigma_zz = {sigma_zz_fd:.9f} Ha/Bohr^3")
    # The central difference has a truncation error of order d^2: 1.7e-8 here, so
    # 1e-6 leaves margin and still resolves the value of about 9e-4.
    assert abs(sigma[2, 2] - sigma_zz_fd) < 1e-6


if __name__ == "__main__":
    main()
