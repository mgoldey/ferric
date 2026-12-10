"""Attenuated MP2 in Head-Gordon's local models: DIM and TRIM.

Maslen and Head-Gordon (CPL 283, 102 (1998)); Lee, Maslen and Head-Gordon
(JCP 112, 3592 (2000)); DiStasio, Jung and Head-Gordon (JCTC 1, 862 (2005)).

Every orbital carries an atom label:

* occupied functions: minimal-basis-size PAOs projected onto the occupied
  space, X_o = C_o C_o^T S A (redundant: M functions spanning nocc);
* virtual functions: every AO projected onto the virtual space,
  X_v = C_v C_v^T S (redundant: N functions spanning nvir).

Amplitudes tau[(i,a),(j,b)] in that basis are kept only on a pattern:

* DIM:  atom(a) == atom(i) and atom(b) == atom(j) (two on-atom excitations);
* TRIM: atom(a) == atom(i) or atom(b) == atom(j) (one on-atom excitation, the
  other free, so at most three atoms);
* full: everything (the canonical limit; a test pins it).

Optionally a distance threshold drops (i,j) pairs whose atoms are farther apart
than ``r_pair``. The truncated Hylleraas functional is minimized by conjugate
gradients on tau; t (canonical) = Z + Z^T, Z = W_p^T tau W_q, so the functional
itself is evaluated in canonical orbitals where the Fock part is diagonal.

This is a model-accuracy prototype: t is held dense (nocc nvir)^2, so it measures
the error of each model under erfc attenuation, not its cost. Amplitude counts
are reported as the cost proxy.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import ferric
import numpy as np

from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System, att_mp2_correlation


@dataclass
class TrimResult:
    energy: float
    n_amp: int
    iterations: int
    seconds: float


class LocalMp2:
    """Head-Gordon local MP2 on one set of canonical orbitals."""

    def __init__(
        self,
        sys: System,
        c: np.ndarray,
        e: np.ndarray,
        a_occ: np.ndarray,
        occ_atoms: np.ndarray,
        ri: ferric.BasisSet,
        omega_per_angstrom: float = 0.42,
    ):
        nocc = sys.nocc
        co, cv = c[:, :nocc], c[:, nocc:]
        self.no, self.nv = nocc, cv.shape[1]
        self.u = co.T @ sys.s @ a_occ  # (nocc, M): X_o = C_o U
        self.v = cv.T @ sys.s  # (nvir, N): X_v = C_v V
        self.occ_atoms = occ_atoms
        self.vir_atoms = np.empty(c.shape[0], dtype=int)
        for at, idx in enumerate(sys.blocks):
            self.vir_atoms[idx] = at
        self.xyz = np.asarray(sys.mol.coords_bohr())
        b = sys.ints.df_mo(ri, co, cv, operator="erfc", omega=omega_per_angstrom / ANGSTROM_TO_BOHR)
        bf = b.reshape(b.shape[0], -1)
        self.k = bf.T @ bf  # (IA|JB), (nocc nvir)^2
        eo, ev = e[:nocc], e[nocc:]
        dia = (ev[None, :] - eo[:, None]).ravel()
        self.d = dia[:, None] + dia[None, :]
        self.k_tilde = 2.0 * self.k - self._swap(self.k)

    def _swap(self, x: np.ndarray) -> np.ndarray:
        """x[(I,A),(J,B)] -> x[(I,B),(J,A)]."""
        o, v = self.no, self.nv
        return x.reshape(o, v, o, v).transpose(0, 3, 2, 1).reshape(o * v, o * v)

    def canonical(self) -> float:
        t = -self.k / self.d
        return float(np.sum((2.0 * t - self._swap(t)) * self.k))

    def solve(
        self, model: str, r_pair: float | None = None, conv: float = 1e-9, max_iter: int = 500
    ) -> TrimResult:
        t0 = time.perf_counter()
        m, n = self.u.shape[1], self.v.shape[1]
        # rows: (i, a) with atom(a) == atom(i), or all of them for "full"
        ii, aa = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
        ii, aa = ii.ravel(), aa.ravel()
        on = self.occ_atoms[ii] == self.vir_atoms[aa]
        rows = np.flatnonzero(np.ones_like(on) if model == "full" else on)
        cols = np.flatnonzero(on) if model == "dim" else np.arange(ii.size)
        if model not in ("dim", "trim", "full"):
            raise ValueError(model)
        mask = np.ones((rows.size, cols.size), dtype=bool)
        if r_pair is not None:
            ai, aj = self.occ_atoms[ii[rows]], self.occ_atoms[ii[cols]]
            dist = np.linalg.norm(self.xyz[ai][:, None, :] - self.xyz[aj][None, :, :], axis=-1)
            mask &= dist <= r_pair
        # W[p, (I,A)] = U[I, i] V[A, a]
        wp = (self.u[:, ii[rows]].T[:, :, None] * self.v[:, aa[rows]].T[:, None, :]).reshape(
            rows.size, -1
        )
        wq = (self.u[:, ii[cols]].T[:, :, None] * self.v[:, aa[cols]].T[:, None, :]).reshape(
            cols.size, -1
        )

        def amplitudes(tau: np.ndarray) -> np.ndarray:
            z = wp.T @ tau @ wq
            return z + z.T

        def hylleraas(t: np.ndarray) -> float:
            tt = 2.0 * t - self._swap(t)
            return float(np.sum(tt * (2.0 * self.k + self.d * t)))

        def grad(tau: np.ndarray) -> np.ndarray:
            t = amplitudes(tau)
            g = 2.0 * self.k_tilde + 2.0 * self.d * (2.0 * t - self._swap(t))
            return mask * (2.0 * (wp @ g @ wq.T))

        tau = np.zeros(mask.shape)
        g0 = grad(tau)
        r = -g0
        p = r.copy()
        rr = float(np.sum(r * r))
        energy, it = 0.0, 0
        for it in range(1, max_iter + 1):
            ap = grad(p) - g0
            alpha = rr / float(np.sum(p * ap))
            tau += alpha * p
            r -= alpha * ap
            rr_new = float(np.sum(r * r))
            e_new = hylleraas(amplitudes(tau))
            if abs(e_new - energy) < conv and it > 2:
                energy = e_new
                break
            energy = e_new
            p = r + (rr_new / rr) * p
            rr = rr_new
        return TrimResult(energy, int(mask.sum()), it, time.perf_counter() - t0)


def occupied_functions(sys: System) -> tuple[np.ndarray, np.ndarray]:
    """Projected minimal-basis PAOs (Head-Gordon's occupied functions) and their atoms."""
    counts = sys.counts()
    return sys.paos("projected"), np.repeat(np.arange(len(counts)), counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--ri-aux", default="cc-pvdz-rifit")
    ap.add_argument("--molecules", nargs="+", default=["water.xyz", "alkane_2.xyz"])
    ap.add_argument("--models", nargs="+", default=["dim", "trim"])
    ap.add_argument("--rpair", type=float, nargs="+", default=[0.0], help="Angstrom; 0 = none")
    ap.add_argument("--omega", type=float, default=0.42)
    args = ap.parse_args()
    basis = ferric.BasisSet.bundled(args.basis)
    jk = ferric.BasisSet.bundled(args.jk_aux)
    ri = ferric.BasisSet.bundled(args.ri_aux)
    print(
        f"{'molecule':>14} {'N':>4} {'model':>5} {'rpair':>5} {'amps':>9} {'it':>4} "
        f"{'E_corr':>13} {'% canon':>8} {'err mEh':>8} {'s':>6}"
    )
    for name in args.molecules:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / name))
        sys = System(mol, basis, jk)
        ref = ferric.run_rhf(
            mol, basis, df_j_aux=args.jk_aux, df_k_aux=args.jk_aux, energy_conv=1e-10
        )
        c, e = np.asarray(ref.mo_coefficients()), np.asarray(ref.orbital_energies())
        a_occ, occ_atoms = occupied_functions(sys)
        lm = LocalMp2(sys, c, e, a_occ, occ_atoms, ri, args.omega)
        e_can = lm.canonical()
        print(f"{name:>14} {c.shape[0]:>4} {'canon':>5} {'':>5} {'':>9} {'':>4} {e_can:>13.8f}")
        for model in args.models:
            for r in args.rpair:
                res = lm.solve(model, r * ANGSTROM_TO_BOHR if r > 0 else None)
                rl = f"{r:.1f}" if r > 0 else "-"
                print(
                    f"{name:>14} {c.shape[0]:>4} {model:>5} {rl:>5} {res.n_amp:>9} "
                    f"{res.iterations:>4} {res.energy:>13.8f} {100 * res.energy / e_can:>8.3f} "
                    f"{(res.energy - e_can) * 1e3:>8.3f} {res.seconds:>6.1f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
