"""RPA with exchange (RPAx): the TDHF-kernel plasmon energy from fitted integrals.

The equations of the book section "RPA with exchange"
(book/src/18-rpa/07-rpax-plasmon.md) on ``AoIntegrals.df_mo`` factors of a
closed-shell RHF reference. With J = (ia|jb), J' = (ij|ab), X' = (ib|ja),

    singlet  A+B = De + 4J - J' - X'    A-B = De - J' + X'
    triplet  A+B = De - J' - X'         A-B = De - J' + X'
    E_pl = (sum_n Omega_n - tr A) / 2
    E_RPAx = (E_pl(singlet) + 3 E_pl(triplet)) / 2.

Run as a script: water/6-31G with cc-pVDZ-RI and a frozen oxygen 1s. The
energy equals ``ferric.run_rpax`` and the second-order term of the two
channels equals MP2. Hartree.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import ferric

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhf_from_blocks import WATER  # noqa: E402


def channel(plus, minus, delta):
    """(plasmon energy, second-order energy) of one channel from A+B and A-B."""
    w, z = np.linalg.eigh(minus)
    assert w.min() > 0.0, "instability: A-B is not positive definite"
    half = (z * np.sqrt(w)) @ z.T
    omega2 = np.linalg.eigvalsh(half @ plus @ half)
    assert omega2.min() > 0.0, "instability: Omega^2 < 0"
    b = 0.5 * (plus - minus)
    e_pl = 0.5 * (np.sqrt(omega2).sum() - 0.5 * np.trace(plus + minus))
    e_2 = -0.5 * np.sum(b**2 / (delta[:, None] + delta[None, :]))
    return float(e_pl), float(e_2)


def rpax(ints, aux, eps, c, nocc, frozen=0):
    """(E_RPAx, its second-order term)."""
    co, cv = c[:, frozen:nocc], c[:, nocc:]
    b_oo, b_ov, b_vv = (
        ints.df_mo(aux, co, co),
        ints.df_mo(aux, co, cv),
        ints.df_mo(aux, cv, cv),
    )
    delta = (eps[None, nocc:] - eps[frozen:nocc, None]).ravel()
    n = len(delta)
    j = np.einsum("Pia,Pjb->iajb", b_ov, b_ov, optimize=True).reshape(n, n)
    jp = np.einsum("Pij,Pab->iajb", b_oo, b_vv, optimize=True).reshape(n, n)
    xp = np.einsum("Pib,Pja->iajb", b_ov, b_ov, optimize=True).reshape(n, n)
    d = np.diag(delta)
    e_s, e2_s = channel(d + 4 * j - jp - xp, d - jp + xp, delta)
    e_t, e2_t = channel(d - jp - xp, d - jp + xp, delta)
    return 0.5 * (e_s + 3 * e_t), 0.5 * (e2_s + 3 * e2_t)


def main() -> None:
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("6-31g")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    rhf = ferric.run_rhf(mol, bs, energy_conv=1e-11, density_conv=1e-9)
    e, e_2 = rpax(
        ferric.AoIntegrals(mol, bs),
        aux,
        np.asarray(rhf.orbital_energies()),
        np.asarray(rhf.mo_coefficients()),
        sum(mol.atomic_numbers()) // 2,
        frozen=1,
    )
    ref = ferric.run_rpax(mol, bs, aux, rhf, frozen_core=1)["e_corr"]
    mp2 = ferric.run_scs_mp2(mol, bs, aux, c_os=1.0, c_ss=1.0, frozen_core=1)
    print(f"numpy RPAx            {e:.10f}")
    print(f"run_rpax              {ref:.10f}   diff {e - ref:.1e}")
    print(f"second order of RPAx  {e_2:.10f}")
    print(f"MP2                   {mp2.e_os + mp2.e_ss:.10f}")
    assert abs(e - ref) < 1e-6
    assert abs(e_2 - (mp2.e_os + mp2.e_ss)) < 1e-6


if __name__ == "__main__":
    main()
