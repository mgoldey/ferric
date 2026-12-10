"""Attenuated local MP2 with a pair threshold, on Pipek-Mezey occupied orbitals.

The correlation step of the PAO route. Occupied orbitals are localized; the
virtual space stays canonical (no domains yet), so what this measures is the
pair truncation alone:

* pairs whose LMO centroids are farther apart than ``r_cut`` are dropped;
* pairs inside it get the semicanonical first-order energy e_ij^(0); those with
  |e_ij^(0)| < ``tau`` keep that estimate and are not iterated ("weak");
* the rest ("strong") are solved by Jacobi iterations with the full occupied
  Fock coupling, R_ij = K_ij + e_v T_ij + T_ij e_v - sum_k (F_ik T_kj + T_ik F_kj).

The operator is erfc(omega r)/r, omega = 0.42 / Angstrom, all electrons
correlated, so the untruncated limit equals ``pao_df.att_mp2_correlation`` on
the same orbitals (checked in test_pao_df.py).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import ferric
import numpy as np

from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System, att_mp2_correlation
from pao_local import pipek_mezey



@dataclass
class Lmp2Result:
    energy: float
    strong: int
    weak: int
    dropped: int
    iterations: int
    e_weak: float
    seconds: float


def centroids(c: np.ndarray, sys: System) -> np.ndarray:
    """Mulliken-weighted centre of each orbital, bohr."""
    xyz = np.asarray(sys.mol.coords_bohr())
    sc = sys.s @ c
    q = np.stack([np.sum(c[b] * sc[b], axis=0) for b in sys.blocks])  # (atoms, k)
    return (q.T @ xyz) / np.sum(q, axis=0)[:, None]


def lmp2(
    b: np.ndarray,
    f_occ: np.ndarray,
    e_vir: np.ndarray,
    centres: np.ndarray,
    r_cut: float,
    tau: float,
    conv: float = 1e-8,
    max_iter: int = 100,
    f_thresh: float = 1e-6,
) -> Lmp2Result:
    """b: (naux, nocc, nvir) erfc-fitted (P|ia) in LMO x canonical virtuals."""
    t0 = time.perf_counter()
    nocc = b.shape[1]
    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    eab = e_vir[:, None] + e_vir[None, :]
    strong: dict[tuple[int, int], int] = {}
    k_s, t_s, den_s = [], [], []
    e_weak, n_weak, n_drop = 0.0, 0, 0
    for i in range(nocc):
        for j in range(i, nocc):
            if d[i, j] > r_cut:
                n_drop += 1
                continue
            kij = b[:, i, :].T @ b[:, j, :]
            den = eab - f_occ[i, i] - f_occ[j, j]
            t0ij = -kij / den
            eij = (2.0 - (i == j)) * float(np.sum(kij * (2.0 * t0ij - t0ij.T)))
            if abs(eij) < tau:
                e_weak += eij
                n_weak += 1
                continue
            strong[(i, j)] = len(k_s)
            k_s.append(kij)
            t_s.append(t0ij)
            den_s.append(den)

    def amp(i: int, j: int) -> np.ndarray | None:
        if i <= j:
            p = strong.get((i, j))
            return None if p is None else t_s[p]
        p = strong.get((j, i))
        return None if p is None else t_s[p].T

    neigh = [
        [k for k in range(nocc) if k != i and abs(f_occ[i, k]) > f_thresh]
        for i in range(nocc)
    ]
    energy, it = 0.0, 0
    for it in range(1, max_iter + 1):
        new = []
        for (i, j), p in strong.items():
            r = k_s[p] + den_s[p] * t_s[p]
            for k in neigh[i]:
                tkj = amp(k, j)
                if tkj is not None:
                    r = r - f_occ[i, k] * tkj
            for k in neigh[j]:
                tik = amp(i, k)
                if tik is not None:
                    r = r - tik * f_occ[k, j]
            new.append(t_s[p] - r / den_s[p])
        t_s = new
        e_new = sum(
            (2.0 - (i == j)) * float(np.sum(k_s[p] * (2.0 * t_s[p] - t_s[p].T)))
            for (i, j), p in strong.items()
        )
        done = abs(e_new - energy) < conv
        energy = e_new
        if done:
            break
    return Lmp2Result(
        energy + e_weak,
        len(strong),
        n_weak,
        n_drop,
        it,
        e_weak,
        time.perf_counter() - t0,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default="cc-pvdz-rifit")
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--rcut", type=float, nargs="+", default=[4.0, 6.0, 8.0, 1e9])
    ap.add_argument("--tau", type=float, nargs="+", default=[0.0, 1e-6, 1e-5])
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--canonical-max-n", type=int, default=16)
    args = ap.parse_args()
    basis = ferric.BasisSet.bundled(args.basis)
    jk = ferric.BasisSet.bundled(args.jk_aux)
    ri = ferric.BasisSet.bundled(args.ri_aux)
    omega = args.omega / ANGSTROM_TO_BOHR
    print(
        f"{'n':>3} {'N':>5} {'nocc':>4} {'rcut/A':>6} {'tau':>7} {'strong':>6} "
        f"{'weak':>5} {'drop':>5} {'it':>3} {'E_corr':>14} {'err uEh':>9} "
        f"{'LMP2 s':>7} {'canon s':>7}"
    )
    for n in args.sizes:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz"))
        sys = System(mol, basis, jk)
        ref = ferric.run_rhf(
            mol, basis, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux, energy_conv=1e-10
        )
        c, e = np.asarray(ref.mo_coefficients()), np.asarray(ref.orbital_energies())
        nocc = sys.nocc
        cv, ev = c[:, nocc:], e[nocc:]
        e_canon, t_canon = None, float("nan")
        if n <= args.canonical_max_n:
            t = time.perf_counter()
            e_canon = att_mp2_correlation(sys.ints, ri, c, e, nocc, args.omega)
            t_canon = time.perf_counter() - t
        t = time.perf_counter()
        c_loc = pipek_mezey(c[:, :nocc], sys.s, sys.blocks)
        u = c[:, :nocc].T @ sys.s @ c_loc
        f_occ = u.T @ np.diag(e[:nocc]) @ u
        cen = centroids(c_loc, sys)
        b = sys.ints.df_mo(ri, c_loc, cv, operator="erfc", omega=omega)
        t_setup = time.perf_counter() - t
        for r in args.rcut:
            for tau in args.tau:
                res = lmp2(b, f_occ, ev, cen, r * ANGSTROM_TO_BOHR, tau)
                err = (res.energy - e_canon) * 1e6 if e_canon is not None else float("nan")
                rl = "inf" if r > 1e6 else f"{r:.1f}"
                print(
                    f"{n:>3} {c.shape[0]:>5} {nocc:>4} {rl:>6} {tau:>7.0e} {res.strong:>6} "
                    f"{res.weak:>5} {res.dropped:>5} {res.iterations:>3} "
                    f"{res.energy:>14.8f} {err:>9.2f} {res.seconds:>7.1f} {t_canon:>7.1f}",
                    flush=True,
                )
        print(f"    setup (PM + erfc DF transform): {t_setup:.1f} s", flush=True)


if __name__ == "__main__":
    main()
