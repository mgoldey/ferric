"""Direct RPA with the response built in imaginary time from localized orbitals.

The numpy form of the route of the book section "The long-range rings in
imaginary time" (book/src/26-rs-mp2-rpa/10-imaginary-time.md), with the full
Coulomb interaction and a global fit, so that the only approximations are the
time grid and the fade of the occupied propagator. With fitted B^P_ia,

    chi(tau)  = 4 sum_ia B^P_ia B^Q_ia exp(-(e_a - e_i) tau),
    Pi(i u)  ~= sum_k g_k(u) chi(tau_k),

and in localized occupied orbitals, with the half propagator
O = exp((F_oo - mu) tau / 2),

    Y_i = sum_j O_ij f(R_ij) B_j exp(-(e_a - mu) tau / 2),
    chi(tau) = 4 sum_i Y_i Y_i^T.

f is 1 up to an inner distance of the two orbital centres and 0 from an outer
one on. The energy is the frequency integral of ``drpa_from_blocks``.

Run as a script (all electrons of water, then octane with its carbon 1s
frozen, 6-31G / cc-pVDZ-RI): checks the sum of squares against the canonical
chi, the time grid against ``ferric.run_rpa``, and prints the error of the
octane energy for a series of fade windows. Hartree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import ferric

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drpa_from_blocks import legendre_frequencies  # noqa: E402
from rhf_from_blocks import WATER  # noqa: E402

BOHR = 0.52917721067


def time_grid(n_times: int, lo: float, hi: float):
    """Geometric times for gaps in [lo, hi] and the function u -> g_k(u),
    a least-squares fit of Delta / (Delta^2 + u^2) by sum_k g_k exp(-Delta tau_k)."""
    x = np.geomspace(lo, hi, 200)
    tau = np.geomspace(0.05 / hi, 6.0 / lo, n_times)
    design = np.exp(-np.outer(x, tau)) * x[:, None]

    def weights(u: float) -> np.ndarray:
        return np.linalg.lstsq(design, x**2 / (x**2 + u**2), rcond=1e-13)[0]

    return tau, weights


def energy(pi_of_u, n_freq: int = 40) -> float:
    """(1 / 2 pi) int_0^inf [ln det(1 + Pi) - tr Pi] du."""
    total = 0.0
    for u, w in zip(*legendre_frequencies(n_freq)):
        pi = pi_of_u(u)
        total += w * (np.linalg.slogdet(np.eye(len(pi)) + pi)[1] - np.trace(pi))
    return float(total / (2.0 * np.pi))


def fade(r: np.ndarray, inner: float, outer: float) -> np.ndarray:
    """1 up to ``inner``, 0 from ``outer`` on, with two continuous derivatives."""
    x = np.clip((r - inner) / (outer - inner), 0.0, 1.0)
    return 1.0 - x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


class Localized:
    """A closed-shell reference with Boys-localized active occupied orbitals."""

    def __init__(self, mol, basis: str = "6-31g", frozen: int = 0):
        bs = ferric.BasisSet.bundled(basis)
        aux = ferric.BasisSet.bundled("cc-pvdz-ri")
        rhf = ferric.run_rhf(mol, bs, energy_conv=1e-10, density_conv=1e-8)
        assert rhf.converged
        eps = np.asarray(rhf.orbital_energies())
        c = np.asarray(rhf.mo_coefficients())
        nocc = sum(mol.atomic_numbers()) // 2
        c_occ = c[:, frozen:nocc]
        self.eps_occ, self.eps_vir = eps[frozen:nocc], eps[nocc:]
        self.mu = 0.5 * (eps[nocc - 1] + eps[nocc])
        boys = ferric.boys_localize(mol, bs, c_occ)
        rot = np.linalg.lstsq(c_occ, np.asarray(boys.c_loc()), rcond=None)[0]
        assert np.allclose(rot.T @ rot, np.eye(len(rot)), atol=1e-8)
        centres = np.asarray(boys.centers()) * BOHR
        self.distance = np.linalg.norm(centres[:, None] - centres[None], axis=2)
        self.f_oo = rot.T @ (self.eps_occ[:, None] * rot)
        self.b_can = ferric.AoIntegrals(mol, bs).df_mo(aux, c_occ, c[:, nocc:])
        self.b_loc = np.einsum("Pia,ij->Pja", self.b_can, rot, optimize=True)
        self.mol, self.bs, self.aux = mol, bs, aux

    def propagator(self, tau: float) -> np.ndarray:
        """exp((F_oo - mu) tau / 2)."""
        e, z = np.linalg.eigh(self.f_oo)
        return (z * np.exp((e - self.mu) * tau / 2)) @ z.T

    def chi(self, tau: float, keep: np.ndarray | float = 1.0) -> np.ndarray:
        """chi(tau) as a sum of squares; ``keep`` multiplies O elementwise."""
        o = self.propagator(tau) * keep
        decay = np.exp(-(self.eps_vir - self.mu) * tau / 2)
        y = np.einsum("ij,Pja,a->Pia", o, self.b_loc, decay, optimize=True)
        y = y.reshape(len(y), -1)
        return 4.0 * y @ y.T

    def chi_canonical(self, tau: float) -> np.ndarray:
        gap = self.eps_vir[None, :] - self.eps_occ[:, None]
        b = self.b_can * np.exp(-gap * tau / 2)
        b = b.reshape(len(b), -1)
        return 4.0 * b @ b.T

    def energy(self, n_times: int = 12, keep: np.ndarray | float = 1.0) -> float:
        lo = self.eps_vir[0] - self.eps_occ[-1]
        tau, weights = time_grid(n_times, lo, self.eps_vir[-1] - self.eps_occ[0])
        chi = np.array([self.chi(t, keep) for t in tau])
        return energy(lambda u: np.tensordot(weights(u), chi, axes=1))


def alkane(n: int) -> ferric.Molecule:
    """A straight CnH(2n+2) chain, bond lengths 1.53 and 1.09 Angstrom."""
    dx, dy, hy, hz = 1.253, 0.439, 0.629, 0.890
    carbon = np.array([[k * dx, dy * (-1) ** k, 0.0] for k in range(n)])
    atoms = [("C", c) for c in carbon]
    for k, c in enumerate(carbon):
        atoms += [("H", c + [0, hy * (-1) ** k, z]) for z in (hz, -hz)]
    for c, x, k in ((carbon[0], -1, 0), (carbon[-1], 1, n - 1)):
        atoms.append(("H", c + [x * 0.893, -0.625 * (-1) ** k, 0]))
    lines = [f"{el} {x:.6f} {y:.6f} {z:.6f}" for el, (x, y, z) in atoms]
    xyz = "\n".join([str(len(atoms)), "", *lines])
    return ferric.Molecule.from_xyz_string(xyz, 0, 1)


def main() -> None:
    water = Localized(ferric.Molecule.from_xyz(str(WATER)))
    for tau in (0.1, 1.0, 5.0):
        diff = np.abs(water.chi(tau) - water.chi_canonical(tau)).max()
        print(f"water, tau = {tau}: sum of squares - canonical chi {diff:.1e}")
        assert diff < 1e-9
    ref = ferric.run_rpa(water.mol, water.bs, water.aux).e_rpa
    for n in (6, 10, 14):
        print(f"water, {n:2d} times: error {water.energy(n) - ref:+.1e} Ha")
    assert abs(water.energy(14) - ref) < 1e-6

    octane = Localized(alkane(8), frozen=8)
    for tau in (1.0, 3.0, 8.0):
        o = np.abs(octane.propagator(tau))
        rel = o / np.sqrt(np.outer(np.diag(o), np.diag(o)))
        far = rel[octane.distance > 6.0].max()
        print(f"octane, tau = {tau:.0f}: largest relative |O_ij| beyond 6 A {far:.1e}")
    whole = octane.energy()
    ref = ferric.run_rpa(octane.mol, octane.bs, octane.aux, frozen_core=8).e_rpa
    print(f"octane, no fade: error of the time grid {whole - ref:+.1e} Ha")
    assert abs(whole - ref) < 1e-5
    errors = []
    for inner, outer in ((2, 4), (4, 6), (6, 8), (8, 10)):
        keep = fade(octane.distance, inner, outer)
        errors.append(octane.energy(keep=keep) - whole)
        near = np.mean(np.sum(keep > 0, axis=1))
        print(
            f"octane, fade {inner} to {outer:2d} A: {near:4.1f} of {len(keep)} "
            f"neighbours, error {1e6 * errors[-1]:+10.3f} microhartree"
        )
    assert abs(errors[-1]) < 1e-6 < abs(errors[0])


if __name__ == "__main__":
    main()
