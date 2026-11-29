"""Closed-shell DF-CCD, LCCD (CEPA(0)), LinLCCD and MP3 on ferric's blocks.

One amplitude equation, three truncations. For closed-shell doubles t[i,j,a,b]
in canonical RHF orbitals, the CCD residual (Hirata et al., J. Chem. Phys.
120, 2581 (2004); PySCF's ``rccsd.update_amps`` with t1 = 0) is

    D_ijab t_ijab = (ia|jb) + L(t)_ijab + Q(t)_ijab,
    D_ijab = e_i + e_j - e_a - e_b,

with L linear in t (the hole-hole and particle-particle ladders and the
four ring / crossed-ring terms) and Q quadratic (the dressed Fock blocks and
the t-dependent parts of the W intermediates). The energy is
E = sum_ijab [2 (ia|jb) - (ib|ja)] t_ijab.

* ``ccd``: L + Q, solved by Jacobi iteration with ``ferric.solvers.Diis``.
* ``lccd``: L only, linearized CCD (CEPA(0)); ferric has no driver for it.
* ``rings=False``: L without its ring terms, the LinLCCD of Carter-Fenk
  (J. Phys. Chem. A 129, 7251 (2025)), ``run_linlccd(variant="full")``.
* ``mp3``: the first iterate of the linear equation from t = 0. The
  second-order amplitudes are D^-1 L(t1), t1 = (ia|jb) / D, so
  E3 = E[D^-1 L(t1)] (the Fock terms of Q vanish in canonical orbitals).

The integrals enter only as a three-index factor (pq|rs) = sum_P B_pq^P B_rs^P,
split into oo, ov and vv blocks. ``df_factor`` builds it from
``AoIntegrals.df_mo`` (density fitting, the drivers' RI integrals);
``exact_factor`` builds it from the exact ``ao2mo`` tensor by an eigenvalue
factorization of the (pq, rs) matrix, so the same code also runs on exact
integrals. Every contraction is a ``ferric.tensor.contract`` call, which picks
the pairwise order (``contract_path`` shows it) and runs each step on ferric's
GEMM engine. For the particle-particle ladder it decides whether to form
(ac|bd) (cheapest for small virtual spaces) or to contract one B factor into
the amplitudes first.

Run as a script: water/cc-pVDZ with cc-pVDZ-RI, comparing each energy with
its ferric driver and, when the PySCF reference exists, the exact-integral
CCD with PySCF's ``pyscf.cc.ccd.CCD``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import ferric
from ferric.solvers import Diis
from ferric.tensor import contract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhf_from_blocks import ROOT, WATER  # noqa: E402

PYSCF_REF = ROOT / "testdata" / "reference" / "ccd_from_blocks_pyscf.json"

EXACT_JK = {"df_j_aux": "exact", "df_k_aux": "exact"}
TIGHT = {"energy_conv": 1e-11, "density_conv": 1e-9}


@dataclass
class Factor:
    """(pq|rs) = sum_P B[P,p,q] B[P,r,s], by orbital block."""

    oo: np.ndarray
    ov: np.ndarray
    vv: np.ndarray


def df_factor(ints, aux, c_occ, c_vir) -> Factor:
    """The density-fitted factor from ``df_mo``."""
    return Factor(
        ints.df_mo(aux, c_occ, c_occ),
        ints.df_mo(aux, c_occ, c_vir),
        ints.df_mo(aux, c_vir, c_vir),
    )


def exact_factor(ints, c, nocc: int, cutoff: float = 1e-13) -> Factor:
    """An exact factor of the MO ``ao2mo`` tensor (small bases only).

    The (pq, rs) supermatrix is symmetric positive semidefinite; its
    eigenvectors with eigenvalue above ``cutoff`` times the largest give
    B = sqrt(w) V^T, reproducing (pq|rs) to round-off.
    """
    n = c.shape[1]
    g = ints.ao2mo(c, c, c, c).reshape(n * n, n * n)
    w, v = np.linalg.eigh(0.5 * (g + g.T))
    keep = w > cutoff * w[-1]
    b = (v[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)
    o, vv = slice(0, nocc), slice(nocc, n)
    return Factor(b[:, o, o].copy(), b[:, o, vv].copy(), b[:, vv, vv].copy())


def ovov(f: Factor) -> np.ndarray:
    """(ia|jb) as g[i, a, j, b]."""
    return contract("Pia,Pjb->iajb", f.ov, f.ov)


def pair(x: np.ndarray) -> np.ndarray:
    """x_ijab + x_jiba: the P(ia, jb) symmetrizer of the residual."""
    return x + x.transpose(1, 0, 3, 2)


def linear(f: Factor, t: np.ndarray, rings: bool = True) -> np.ndarray:
    """L(t): ladders and, with ``rings``, the ring and crossed-ring terms."""
    r = contract("Pki,Plj,klab->ijab", f.oo, f.oo, t)  # (ki|lj) t_klab
    r += contract("Pac,Pbd,ijcd->ijab", f.vv, f.vv, t)  # (ac|bd) t_ijcd
    if rings:
        ring = 2.0 * contract("Pkc,Pia,kjcb->ijab", f.ov, f.ov, t)  # (kc|ai)
        ring -= contract("Pki,Pac,kjcb->ijab", f.oo, f.vv, t)  # (ki|ac)
        ring -= contract("Pkc,Pia,kjbc->ijab", f.ov, f.ov, t)
        ring -= contract("Pki,Pbc,kjac->ijab", f.oo, f.vv, t)
        r += pair(ring)
    return r


def quadratic(g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Q(t), the terms of the CCD residual quadratic in t; g = (kc|ld) as kcld."""
    foo = 2.0 * contract("kcld,ilcd->ki", g, t) - contract("kdlc,ilcd->ki", g, t)
    fvv = contract("kdlc,klad->ac", g, t) - 2.0 * contract("kcld,klad->ac", g, t)
    w_oooo = contract("kcld,ijcd->klij", g, t)
    w_voov = contract("ldkc,ilad->akic", g, t)
    w_voov -= 0.5 * contract("ldkc,ilda->akic", g, t)
    w_voov -= 0.5 * contract("lckd,ilad->akic", g, t)
    w_vovo = -0.5 * contract("lckd,ilda->akci", g, t)
    r = contract("klij,klab->ijab", w_oooo, t)
    ring = contract("ac,ijcb->ijab", fvv, t) - contract("ki,kjab->ijab", foo, t)
    ring += 2.0 * contract("akic,kjcb->ijab", w_voov, t)
    ring -= contract("akci,kjcb->ijab", w_vovo, t)
    ring -= contract("akic,kjbc->ijab", w_voov, t)
    ring -= contract("bkci,kjac->ijab", w_vovo, t)
    return r + pair(ring)


def energy(g: np.ndarray, t: np.ndarray) -> float:
    """sum_ijab [2 (ia|jb) - (ib|ja)] t_ijab, with g[i,a,j,b] = (ia|jb)."""
    return float(contract("iajb,ijab->", 2.0 * g - g.transpose(0, 3, 2, 1), t))


def denominators(e_occ: np.ndarray, e_vir: np.ndarray) -> np.ndarray:
    eia = e_occ[:, None] - e_vir[None, :]
    return eia[:, None, :, None] + eia[None, :, None, :]


def mp3(f: Factor, e_occ, e_vir) -> tuple[float, float]:
    """(E2, E3): MP2 and the third-order correction."""
    g, d = ovov(f), denominators(e_occ, e_vir)
    gt = g.transpose(0, 2, 1, 3)
    t1 = gt / d
    return energy(g, t1), energy(g, linear(f, t1) / d)


def doubles(
    f: Factor,
    e_occ,
    e_vir,
    method: str = "ccd",
    rings: bool = True,
    tol: float = 1e-10,
    max_iter: int = 200,
):
    """(E_corr, t, iterations) for method "ccd" or "lccd" (DIIS-accelerated)."""
    if method not in ("ccd", "lccd"):
        raise ValueError(f"method must be 'ccd' or 'lccd', not {method!r}")
    g, d = ovov(f), denominators(e_occ, e_vir)
    gt = g.transpose(0, 2, 1, 3)
    t = gt / d
    diis, e_old = Diis(max_vecs=8), energy(g, t)
    for it in range(1, max_iter + 1):
        r = gt + linear(f, t, rings)
        if method == "ccd":
            r += quadratic(g, t)
        t_new = r / d
        t = diis.update(t_new, t_new - t)
        e = energy(g, t)
        if abs(e - e_old) < tol and np.abs(r - d * t).max() < 10 * tol:
            return e, t, it
        e_old = e
    raise ferric.ConvergenceError(f"{method} did not converge in {max_iter} iterations")


def reference(mol, bs):
    """Tight exact-J/K RHF: (C, e, nocc)."""
    scf = ferric.run_rhf(mol, bs, **EXACT_JK, **TIGHT)
    return scf.mo_coefficients(), scf.orbital_energies(), mol.nelec() // 2


def main() -> None:
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    c, e, nocc = reference(mol, bs)
    eo, ev = e[:nocc], e[nocc:]
    f = df_factor(ints, aux, c[:, :nocc], c[:, nocc:])
    print(contract_path_report(f, nocc, len(ev)))

    drv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
    e2, e3 = mp3(f, eo, ev)
    ref = ferric.run_mp3(mol, bs, aux, frozen_core=0, **drv)
    print(f"MP3     E3 {e3:.12f}  run_mp3 diff {e3 - ref.e_mp3:.1e}")
    e_ccd, _, n = doubles(f, eo, ev, "ccd")
    ref = ferric.run_ccd(mol, bs, aux, frozen_core=0, **drv)
    print(
        f"CCD     {e_ccd:.12f}  ({n} it)  run_ccd diff {e_ccd - ref.correlation_energy:.1e}"
    )
    e_lad, _, n = doubles(f, eo, ev, "lccd", rings=False)
    ref = ferric.run_linlccd(mol, bs, aux, variant="full", frozen_core=0, **drv)
    print(
        f"LinLCCD {e_lad:.12f}  ({n} it)  run_linlccd diff {e_lad - ref['e_corr']:.1e}"
    )
    e_lccd, _, n = doubles(f, eo, ev, "lccd")
    print(f"LCCD    {e_lccd:.12f}  ({n} it)  (no ferric driver)")
    if PYSCF_REF.exists():
        pyscf_ref = json.loads(PYSCF_REF.read_text())["water"]
        mol_s = ferric.Molecule.from_xyz(str(WATER))
        bs_s = ferric.BasisSet.bundled(pyscf_ref["basis"])
        ints_s = ferric.AoIntegrals(mol_s, bs_s)
        c, e, nocc = reference(mol_s, bs_s)
        fx = exact_factor(ints_s, c, nocc)
        e_x, _, _ = doubles(fx, e[:nocc], e[nocc:], "ccd")
        print(
            f"exact CCD ({pyscf_ref['basis']}) PySCF diff {e_x - pyscf_ref['e_ccd']:.1e}"
        )


def contract_path_report(f: Factor, nocc: int, nvir: int) -> str:
    """What the path search does for the particle-particle ladder."""
    from ferric.tensor import contract_path

    shapes = (f.vv.shape, f.vv.shape, (nocc, nocc, nvir, nvir))
    p = contract_path("Pac,Pbd,ijcd->ijab", *shapes)
    return f"pp ladder: {p.speedup:.1f}x fewer FLOPs than written order"


if __name__ == "__main__":
    main()
