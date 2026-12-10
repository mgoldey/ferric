"""Positive-semidefinite local short-range exchange, cut in an orthogonalized basis.

The element-wise cut of K_sr (kernel_local.py) collapses in every augmented
basis tried, and even when one extra, barely diffuse shell is added: the cut
K is no longer positive semidefinite, and the SCF finds the near-null
directions of S where the cut error is largest. Here K_sr is written as
  K = sum_{Q,i} v_Qi v_Qi^T,   v_Qi(mu) = B^Q_{mu i}   (i localized, PM)
and each vector is truncated to the atoms within R of orbital i's core atoms
(Mulliken population > 0.1), so every truncated K is PSD by construction.

  mask   the old element-wise cut of K (reference; not PSD)
  ao     vectors truncated in the raw AO basis (PSD, not orthogonal)
  orth   vectors truncated in the Loewdin basis, w = S^-1/2 v, then
         K_cut = S^1/2 sum (D w)(D w)^T S^1/2 (PSD, and bounded in the
         orthonormal metric: x^T K_cut x <= sum |w|^2 for unit x)

Reported as in kernel_local.py: cut minus uncut SR-HF energy (µEh), then the
dual-basis error after b full builds (mEh per carbon).
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from dual_operator import Ham
from kernel_local import atom_distance_matrix
from min_aug import load_basis
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System
from pao_local import mulliken_charges, pipek_mezey


class PsdHam(Ham):
    def __init__(self, sys, jk_aux, omega_ang, mode: str, radius: float, atom_dist,
                 base: Ham | None = None):
        if base is None:
            super().__init__(sys, jk_aux, omega_ang)
        else:  # share the base's DF-JK tensors (each is naux * nao^2)
            self.sys, self.x, self.full, self.sr, self.e_nuc = (
                base.sys, base.x, base.full, base.sr, base.e_nuc)
        self.mode, self.radius, self.jk_aux = mode, radius, jk_aux
        self.omega_bohr = omega_ang / ANGSTROM_TO_BOHR
        self.atom_dist = atom_dist
        self.ao_atom = np.empty(sys.s.shape[0], dtype=int)
        for a, idx in enumerate(sys.blocks):
            self.ao_atom[idx] = a
        w, v = np.linalg.eigh(sys.s)
        # "orth": Loewdin; "reg@tau": regularized whitening W = (S + tau)^-1/2,
        # back-transform M = (S + tau)^1/2, so M W = 1 and the uncut K is exact.
        # "damp@tau@eta": W = g (S+tau)^-1/2, M = g (S+tau)^1/2, g = S (S+eta)^-1:
        # near-null directions are damped, so the cut error is amplified by at
        # most ~(l+tau) l / (l+eta)^2 whatever lambda_min; M W = g^2, so even
        # the uncut K is damped there (measure with a huge R).
        parts = mode.split("@")
        tau = float(parts[1]) if parts[0] in ("reg", "damp") else 0.0
        g = w / (w + float(parts[2])) if parts[0] == "damp" else np.ones_like(w)
        self.s_half = (v * (g * np.sqrt(w + tau))) @ v.T
        self.s_mhalf = (v * (g / np.sqrt(w + tau))) @ v.T
        self.eye = np.eye(sys.s.shape[0])
        if mode == "mask":
            d = atom_dist[np.ix_(self.ao_atom, self.ao_atom)]
            self.k_mask = (d <= radius).astype(float)

    def k_sr(self, c: np.ndarray) -> np.ndarray:
        """K_sr of the total density 2 c c^T, truncated by `mode`."""
        if self.mode == "mask":
            return self.sr.k_occ(np.sqrt(2.0) * c) * self.k_mask
        s, blocks = self.sys.s, self.sys.blocks
        # warm start: rotate the previous localized orbitals into span(c)
        start = c
        if getattr(self, "_cl", None) is not None:
            t = c @ (c.T @ (s @ self._cl))
            w_, v_ = np.linalg.eigh(t.T @ s @ t)
            if w_[0] > 1e-3:  # else span(c) moved too far: localize afresh
                start = t @ (v_ / np.sqrt(w_)) @ v_.T
        cl = pipek_mezey(start, s, blocks, tol=1e-8, max_sweeps=50)
        self._cl = cl
        q = mulliken_charges(cl, s, blocks)  # (natom, nocc, nocc)
        pops = np.einsum("aii->ai", q)
        b = self.sys.ints.df_mo(self.jk_aux, self.eye, cl, "erfc", self.omega_bohr)
        whiten = self.mode == "orth" or self.mode.startswith(("reg@", "damp@"))
        if whiten:
            b = np.matmul(self.s_mhalf, b)
        k = np.zeros_like(s)
        for i in range(cl.shape[1]):
            core = np.flatnonzero(pops[:, i] > 0.1)
            keep_atoms = np.flatnonzero(self.atom_dist[core].min(axis=0) <= self.radius)
            keep = np.isin(self.ao_atom, keep_atoms)
            v = b[:, keep, i]
            k[np.ix_(keep, keep)] += v.T @ v
        k *= 2.0
        if whiten:
            k = self.s_half @ k @ self.s_half
        return k

    def fock(self, c, short):
        if not short:
            return super().fock(c, short)
        p = 2.0 * c @ c.T
        f = self.sys.h + self.full.j(p) - 0.5 * self.k_sr(c)
        return f, 0.5 * float(np.sum(p * (self.sys.h + f))) + self.e_nuc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--modes", nargs="+", default=["ao", "orth"])
    ap.add_argument("--cuts", type=float, nargs="+", default=[3.0, 4.0, 6.0])
    ap.add_argument("--builds", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lean", action="store_true", help="no stored DF tensors (C16+)")
    a = ap.parse_args()
    bs, jk = load_basis(a.basis), ferric.BasisSet.bundled(a.jk_aux)
    sys = System(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{a.n}.xyz")), bs, jk)
    d_ao = atom_distance_matrix(sys)
    natom = len(sys.blocks)
    atom_dist = np.array([[d_ao[sys.blocks[x][0], sys.blocks[y][0]] for y in range(natom)]
                          for x in range(natom)])
    if atom_dist.max() > 60:
        atom_dist /= ANGSTROM_TO_BOHR
    ham = Ham(sys, jk, a.omega, lean=a.lean)
    from lr_cut import reference  # cached in .ref_cache/

    e_ref, c_sr = reference(sys, ham, a.basis, a.n)
    e_sr = ham.fock(c_sr, short=True)[1]
    if a.check:  # uncut vectors must reproduce K_sr in both representations
        for m in ("ao", "orth", "reg@0.01"):
            h = PsdHam(sys, jk, a.omega, m, 1e9, atom_dist, base=ham)
            print(m, "max |K - K_sr|:",
                  np.abs(h.k_sr(c_sr) - ham.sr.k_occ(np.sqrt(2) * c_sr)).max())
    print(f"C{a.n}, {a.basis}, N {sys.s.shape[0]}, omega {a.omega}/A; min eig(S) "
          f"{np.linalg.eigvalsh(sys.s)[0]:.1e}")
    print(f"  {'mode':>5}{'R':>6}{'dE_sr':>14}" +
          "".join(f"{'b=' + str(b + 1) + ' DB':>11}" for b in range(a.builds)))
    for m in a.modes:
        for r in a.cuts:
            h = PsdHam(sys, jk, a.omega, m, r, atom_dist, base=ham)
            try:
                c1, _ = h.scf(c_sr, short=True, builds=40)
                e1 = h.fock(c1, short=True)[1]
                _, rows = h.scf(c1, short=False, builds=a.builds)
                print(f"  {m:>5}{r:>6.1f}{(e1 - e_sr) * 1e6:>14.1f}"
                      + "".join(f"{(dd - e_ref) * 1e3 / a.n:>11.4f}" for _, dd in rows),
                      flush=True)
            except (np.linalg.LinAlgError, RuntimeError) as exc:
                print(f"  {m:>5}{r:>6.1f}  failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
