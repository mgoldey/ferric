"""HPX step 4: size consistency and translation invariance.

  - dimer: W8 + W8 displaced by 50 bohr along a non-lattice direction, D_AB = D_A ⊕ D_A;
    E_HPX(AB) - 2 E_HPX(A) on the same k set (and the same for exact jk erf);
  - translation: W8 moved by a non-lattice vector; E_HPX(moved) - E_HPX(W8).
Both use the sag kernel on the P = 33 lattice, k_max = 2.5 (the k set is not tied to the
molecule, and ‖Z_k‖² is invariant to Z_k -> e^{-ik·t} Z_k, so both should hold to rounding).
"""

from __future__ import annotations

import json
import time

import numpy as np

import ferric
import kernel
import pw
import systems

BOHR = 0.529177210903
P, KMAX, R = 33.0, 2.5, 16.5


def e_hpx(mol, D, nocc):
    Cp = pw.factor_density(D, nocc)
    A = pw.PlaneWaveAO(mol, systems.basis())
    n, g, mult = kernel.lattice(P, KMAX)
    zz = A.zz_lattice(n, P, A.B @ Cp)
    return -(mult * kernel.vhat_sag(g, R) * zz).sum() / (4 * P**3)


def e_exact(mol, D):
    ints = ferric.AoIntegrals(mol, systems.basis())
    _, K = ints.jk(D, "erf", kernel.OMEGA, 1e-13)
    return -0.25 * float(np.sum(D * np.asarray(K)))


def main():
    t0 = time.perf_counter()
    D = systems.density("W8")
    nocc = 40
    mA = systems.molecule("W8")
    eA = e_hpx(mA, D, nocc)
    xA = e_exact(mA, D)
    # non-lattice translation (Angstrom)
    t = (3.2171, -1.7337, 2.9113)
    eT = e_hpx(systems.molecule("W8", shift=t), D, nocc)
    # dimer: B = A displaced by 50 bohr along a generic direction
    u = np.array([0.6123, 0.5011, 0.6113])
    u /= np.linalg.norm(u)
    d = 50.0 * BOHR * u
    xyz = systems.water_xyz(8).splitlines()[2:] + systems.water_xyz(8, tuple(d)).splitlines()[2:]
    mAB = ferric.Molecule.from_xyz_string(f"{len(xyz)}\nW8 dimer 50 bohr\n" + "\n".join(xyz) + "\n")
    DAB = np.zeros((2 * D.shape[0],) * 2)
    DAB[: D.shape[0], : D.shape[0]] = D
    DAB[D.shape[0]:, D.shape[0]:] = D
    eAB = e_hpx(mAB, DAB, 2 * nocc)
    xAB = e_exact(mAB, DAB)
    row = dict(kind="consistency", P=P, kmax=KMAX, R=R, E_A=eA, E_translated_minus_E_A_uEh=1e6 * (eT - eA),
               E_AB_minus_2E_A_uEh=1e6 * (eAB - 2 * eA), exact_AB_minus_2A_uEh=1e6 * (xAB - 2 * xA),
               hpx_minus_exact_A_uEh=1e6 * (eA - xA), seconds=time.perf_counter() - t0)
    print(json.dumps(row))
    with open("results_consistency.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
