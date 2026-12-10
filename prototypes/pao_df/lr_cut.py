"""Damped-whitening cut short-range SCF + frozen long-range exchange.

Every SCF iteration uses only J and the CUT short-range exchange (local) plus
a long-range K_lr = K_erf frozen at the start of the round, built in a
truncated (smooth) aux basis.  Per round, three energies at the converged P:

  cut   E with the cut K_sr (no nonlocal build at all)
  fix   one uncut K_sr build at P: the HF functional with K_lr linearised
  DB    fix + Tr[(P' - P) F], P' from diagonalising that F (free)

The cut SCF starts from the core guess unless --warm (from the uncut SR SCF,
as psd_cut.py did).  e_ref and the uncut SR orbitals are cached in .ref_cache/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ferric
import numpy as np

from dual_operator import Ham, LeanJK
from frozen_lr import smooth_aux
from kernel_local import atom_distance_matrix
from min_aug import load_basis
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System
from psd_cut import PsdHam

CACHE = Path(__file__).with_name(".ref_cache")


def diis_scf(ham: Ham, c, k_of, k_lr0, p0, iters=80, size=8):
    """SCF on F = h + J - 1/2 (k_of(c) + k_lr0); returns (c, E_linearised)."""
    s, x = ham.sys.s, ham.x
    fs, errs, e = [], [], None
    for _ in range(iters):
        p = 2.0 * c @ c.T
        f = ham.sys.h + ham.full.j(p) - 0.5 * (k_of(c) + k_lr0)
        e = (0.5 * float(np.sum(p * (ham.sys.h + f))) + ham.e_nuc
             - 0.25 * float(np.sum((p - p0) * k_lr0)))
        err = x.T @ (f @ p @ s - s @ p @ f) @ x
        fs, errs = (fs + [f])[-size:], (errs + [err])[-size:]
        n = len(fs)
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        b[:n, :n] = [[np.sum(ei * ej) for ej in errs] for ei in errs]
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        c_new = ham.aufbau(sum(w * fi for w, fi in zip(np.linalg.solve(b, rhs)[:n], fs)))
        if np.abs(c_new @ c_new.T - c @ c.T).max() < 1e-8:
            return c_new, e
        c = c_new
    return c, e


def reference(sys, ham, basis, n):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{basis}_C{n}.npz"
    if path.exists():
        d = np.load(path)
        return float(d["e_ref"]), d["c_sr"]
    c0 = ham.aufbau(sys.h)
    c_ref, _ = ham.scf(c0, short=False, builds=80, converge=True)
    e_ref = ham.fock(c_ref, short=False)[1]
    c_sr, _ = ham.scf(c0, short=True, builds=100)
    np.savez(path, e_ref=e_ref, c_sr=c_sr)
    return e_ref, c_sr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--mode", default="damp@0.001@0.0001")
    ap.add_argument("--cuts", type=float, nargs="+", default=[4.0])
    ap.add_argument("--lr-aux", default="0.5:2")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--freeze-sr", action="store_true",
                    help="also freeze the cut's remainder K_sr(P0) - K_cut(P0) each round "
                         "(reuses the previous round's uncut build)")
    a = ap.parse_args()
    bs, jk = load_basis(a.basis), ferric.BasisSet.bundled(a.jk_aux)
    sys = System(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{a.n}.xyz")), bs, jk)
    d_ao = atom_distance_matrix(sys)
    natom = len(sys.blocks)
    atom_dist = np.array([[d_ao[sys.blocks[x][0], sys.blocks[y][0]] for y in range(natom)]
                          for x in range(natom)])
    if atom_dist.max() > 60:
        atom_dist /= ANGSTROM_TO_BOHR
    ham = Ham(sys, jk, a.omega, lean=True)
    e_ref, c_sr = reference(sys, ham, a.basis, a.n)
    amax, lmax = a.lr_aux.split(":")
    aux = smooth_aux(a.jk_aux, float(amax), int(lmax))
    lr = LeanJK(sys.ints, aux, "erf", a.omega / ANGSTROM_TO_BOHR)
    print(f"C{a.n} {a.basis} N {sys.s.shape[0]}  mode {a.mode}  K_lr aux {a.lr_aux} "
          f"({sys.ints.n_aux(aux)}/{sys.ints.n_aux(jk)})  start {'warm' if a.warm else 'core'}")
    print("  mEh per carbon vs full HF;  round r: cut / fix / DB", flush=True)
    zero = np.zeros_like(sys.s)
    for r_cut in a.cuts:
        h = PsdHam(sys, jk, a.omega, a.mode, r_cut, atom_dist, base=ham)
        c = c_sr if a.warm else ham.aufbau(sys.h)
        c, _ = diis_scf(ham, c, h.k_sr, zero, zero, iters=120)  # cut SR only
        row = f"  R {r_cut:>6.1f}"
        k_rem = zero  # frozen K_sr(P0) - K_cut(P0), only with --freeze-sr
        try:
            for _ in range(a.rounds):
                p0 = 2.0 * c @ c.T
                k_lr0 = lr.k_occ(np.sqrt(2.0) * c) + k_rem
                c, e_cut = diis_scf(ham, c, h.k_sr, k_lr0, p0)
                p = 2.0 * c @ c.T
                k_sr_exact = ham.sr.k_occ(np.sqrt(2.0) * c)
                if a.freeze_sr:
                    k_rem = k_sr_exact - h.k_sr(c)
                    k_lr0 = k_lr0 - k_rem_prev if (k_rem_prev := getattr(h, "_rem", None)) is not None else k_lr0
                    h._rem = k_rem
                f = ham.sys.h + ham.full.j(p) - 0.5 * (k_sr_exact + k_lr0)
                e_fix = (0.5 * float(np.sum(p * (ham.sys.h + f))) + ham.e_nuc
                         - 0.25 * float(np.sum((p - p0) * k_lr0)))
                cd = ham.aufbau(f)
                e_db = e_fix + float(np.sum((2.0 * cd @ cd.T - p) * f))
                row += "  |" + "".join(f"{(v - e_ref) * 1e3 / a.n:>9.4f}"
                                       for v in (e_cut, e_fix, e_db))
                print(row, flush=True)
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            print(row + f"  failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
