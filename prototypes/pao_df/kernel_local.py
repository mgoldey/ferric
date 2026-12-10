"""Brainstorm item 1: is the short-range exchange local in aug-cc-pVDZ, and does
cutting it keep the SCF stable where the full-Coulomb cut collapsed?

K_sr[mu,nu] = sum_ls (mu l|nu s)_erfc D_ls needs the pair (mu l) near the pair
(nu s) within the kernel range, so it decays with |R_mu - R_nu| whatever the
density does. Diffuse pairs are wide, though, so how far it reaches in an
augmented basis has to be measured.

1. Decay: max |K| per atom-pair distance bin, full Coulomb vs erfc, at the
   converged HF density.
2. Stability: SR-HF converged with K_sr cut to atom pairs within R (dense
   build, then masked: this measures accuracy, not cost), then b full-HF
   builds scored by the dual-basis energy. Errors vs converged full HF.
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from min_aug import load_basis
from dual_operator import Ham
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System


def atom_distance_matrix(sys: System) -> np.ndarray:
    xyz = np.asarray(sys.mol.coords() if callable(sys.mol.coords) else sys.mol.coords)
    centers = np.zeros((sys.s.shape[0], 3))
    for a, idx in enumerate(sys.blocks):
        centers[idx] = xyz[a]
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    return d  # in the units of coords()


class CutHam(Ham):
    """Ham whose short-range K is zeroed beyond an AO-centre distance cut."""

    def __init__(self, sys, jk_aux, omega_ang, mask):
        super().__init__(sys, jk_aux, omega_ang)
        self.mask = mask

    def fock(self, c, short):
        if not short:
            return super().fock(c, short)
        p = 2.0 * c @ c.T
        k = self.sr.k_occ(np.sqrt(2.0) * c) * self.mask
        f = self.sys.h + self.full.j(p) - 0.5 * k
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--cuts", type=float, nargs="+", default=[4.0, 6.0, 8.0, 10.0])
    ap.add_argument("--builds", type=int, default=3)
    args = ap.parse_args()
    bs, jk = load_basis(args.basis), ferric.BasisSet.bundled(args.jk_aux)
    sys = System(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{args.n}.xyz")), bs, jk)
    dist = atom_distance_matrix(sys)
    scale = 1.0 if dist.max() < 60 else 1.0 / ANGSTROM_TO_BOHR  # coords in Å or bohr
    dist = dist * scale
    ham = Ham(sys, jk, args.omega)
    c0 = ham.aufbau(sys.h)
    c_ref, _ = ham.scf(c0, short=False, builds=80)
    e_ref = ham.fock(c_ref, short=False)[1]
    p = 2.0 * c_ref @ c_ref.T
    k_full, k_sr = ham.full.k(p), ham.sr.k(p)
    print(
        f"C{args.n}, {args.basis}, N {sys.s.shape[0]}, omega {args.omega}/Å. "
        "Max |K| per AO-centre distance bin (Å), converged HF density:"
    )
    print(f"  {'bin':>9}{'full K':>11}{'K_sr':>11}{'K_lr':>11}")
    for lo in range(0, int(dist.max()) + 1, 2):
        sel = (dist >= lo) & (dist < lo + 2)
        if sel.any():
            print(
                f"  {lo:>3}-{lo + 2:<3}  {np.abs(k_full[sel]).max():11.2e}"
                f"{np.abs(k_sr[sel]).max():11.2e}{np.abs((k_full - k_sr)[sel]).max():11.2e}"
            )
    c_sr_exact, _ = ham.scf(c0, short=True, builds=100)
    e_sr_exact = ham.fock(c_sr_exact, short=True)[1]
    print(
        f"\nSR-HF with K_sr cut beyond R, then b full-HF builds; mEh per carbon vs HF "
        f"(dE_sr = cut minus uncut SR-HF energy, µEh)"
    )
    print(f"  {'R':>5}{'kept':>7}{'dE_sr':>11}" + "".join(f"{'b=' + str(b + 1) + ' DB':>11}" for b in range(args.builds)))
    for r in args.cuts:
        mask = (dist <= r).astype(float)
        ch = CutHam(sys, jk, args.omega, mask)
        try:
            c_sr, _ = ch.scf(c0, short=True, builds=100)
            e_sr = ch.fock(c_sr, short=True)[1]
            _, rows = ch.scf(c_sr, short=False, builds=args.builds)
            print(
                f"  {r:>5.1f}{mask.mean():>7.2f}{(e_sr - e_sr_exact) * 1e6:>11.1f}"
                + "".join(f"{(d - e_ref) * 1e3 / args.n:>11.4f}" for _, d in rows)
            )
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            print(f"  {r:>5.1f}{mask.mean():>7.2f}  failed: {exc}")


if __name__ == "__main__":
    main()
