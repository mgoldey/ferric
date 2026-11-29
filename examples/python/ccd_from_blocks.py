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

The integrals enter only as a ``ferric.mo.ThreeIndex`` factor
(pq|rs) = sum_P B_pq^P B_rs^P in oo, ov and vv blocks:
``ThreeIndex.density_fitted`` (``AoIntegrals.df_mo``, the drivers' RI
integrals) or ``ThreeIndex.exact`` (an eigenvalue factorization of the exact
``ao2mo`` tensor), so the same code runs on either. The orbitals are a
``ferric.mo.Reference``. Every contraction is a ``contract`` call, which picks
the pairwise order (``contract_path`` shows it) and runs each step on ferric's
GEMM engine. ``contract`` here is ``ferric.tensor_program.contract``: on arrays
it is ``ferric.tensor.contract``, and ``linear``/``quadratic``/``energy`` are
plain functions of arrays. ``doubles`` records the whole residual and the energy
once with ``Program.trace`` and replays it every iteration as ONE Rust call
(independent contractions in parallel, intermediates in buffers reused across
iterations), instead of about twenty ``contract`` calls and as many numpy
passes. For the particle-particle ladder it decides whether to form
(ac|bd) (cheapest for small virtual spaces) or to contract one B factor into
the amplitudes first.

Run as a script: water/cc-pVDZ with cc-pVDZ-RI, comparing each energy with
its ferric driver and, when the PySCF reference exists, the exact-integral
CCD with PySCF's ``pyscf.cc.ccd.CCD``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import ferric
from ferric.mo import Reference, ThreeIndex
from ferric.solvers import Diis
from ferric.tensor_program import Program, Sym, contract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhf_from_blocks import ROOT, WATER  # noqa: E402

PYSCF_REF = ROOT / "testdata" / "reference" / "ccd_from_blocks_pyscf.json"

EXACT_JK = {"df_j_aux": "exact", "df_k_aux": "exact"}
TIGHT = {"energy_conv": 1e-11, "density_conv": 1e-9}


def pair(x: np.ndarray) -> np.ndarray:
    """x_ijab + x_jiba: the P(ia, jb) symmetrizer of the residual."""
    return x + x.transpose(1, 0, 3, 2)


def _linear(oo, vv, ov, t, rings: bool = True):
    """L(t) on the three factor blocks; arrays, or ``Program.trace`` placeholders."""
    r = contract("Pki,Plj,klab->ijab", oo, oo, t)  # (ki|lj) t_klab
    r = r + contract("Pac,Pbd,ijcd->ijab", vv, vv, t)  # (ac|bd) t_ijcd
    if rings:
        ring = 2.0 * contract("Pkc,Pia,kjcb->ijab", ov, ov, t)  # (kc|ai)
        ring = ring - contract("Pki,Pac,kjcb->ijab", oo, vv, t)  # (ki|ac)
        ring = ring - contract("Pkc,Pia,kjbc->ijab", ov, ov, t)
        ring = ring - contract("Pki,Pbc,kjac->ijab", oo, vv, t)
        r = r + pair(ring)
    return r


def linear(f: ThreeIndex, t: np.ndarray, rings: bool = True) -> np.ndarray:
    """L(t): ladders and, with ``rings``, the ring and crossed-ring terms."""
    return _linear(f.oo, f.vv, f.ov, t, rings)


def quadratic(g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Q(t), the terms of the CCD residual quadratic in t; g = (kc|ld) as kcld."""
    foo = 2.0 * contract("kcld,ilcd->ki", g, t) - contract("kdlc,ilcd->ki", g, t)
    fvv = contract("kdlc,klad->ac", g, t) - 2.0 * contract("kcld,klad->ac", g, t)
    w_oooo = contract("kcld,ijcd->klij", g, t)
    w_voov = contract("ldkc,ilad->akic", g, t)
    w_voov = w_voov - 0.5 * contract("ldkc,ilda->akic", g, t)
    w_voov = w_voov - 0.5 * contract("lckd,ilad->akic", g, t)
    w_vovo = -0.5 * contract("lckd,ilda->akci", g, t)
    r = contract("klij,klab->ijab", w_oooo, t)
    ring = contract("ac,ijcb->ijab", fvv, t) - contract("ki,kjab->ijab", foo, t)
    ring = ring + 2.0 * contract("akic,kjcb->ijab", w_voov, t)
    ring = ring - contract("akci,kjcb->ijab", w_vovo, t)
    ring = ring - contract("akic,kjbc->ijab", w_voov, t)
    ring = ring - contract("bkci,kjac->ijab", w_vovo, t)
    return r + pair(ring)


def energy(g: np.ndarray, t: np.ndarray) -> float:
    """sum_ijab [2 (ia|jb) - (ib|ja)] t_ijab, with g[i,a,j,b] = (ia|jb)."""
    e = contract("iajb,ijab->", 2.0 * g - g.transpose(0, 3, 2, 1), t)
    return e if isinstance(e, Sym) else float(e)


def _residual(oo, vv, ov, g, gt, t, rings: bool, quadratic_terms: bool):
    """(gt + L(t) [+ Q(t)], energy(g, t)): the iteration's two outputs.

    Written once for arrays and for ``Program.trace``'s placeholders.
    """
    r = gt + _linear(oo, vv, ov, t, rings)
    if quadratic_terms:
        r = r + quadratic(g, t)
    return r, energy(g, t)


def mp3(f: ThreeIndex, ref: Reference) -> tuple[float, float]:
    """(E2, E3): MP2 and the third-order correction."""
    g, d = f.ovov(), ref.denominators()
    gt = g.transpose(0, 2, 1, 3)
    t1 = gt / d
    return energy(g, t1), energy(g, linear(f, t1) / d)


def doubles(
    f: ThreeIndex,
    ref: Reference,
    method: str = "ccd",
    rings: bool = True,
    tol: float = 1e-10,
    max_iter: int = 200,
):
    """(E_corr, t, iterations) for method "ccd" or "lccd" (DIIS-accelerated).

    Converged when, at the amplitudes returned, the energy moved less than
    ``tol`` since the previous iterate and the equation residual
    max |(ia|jb) + L(t) [+ Q(t)] - D t| is below ``10 * tol``. The residual is
    evaluated at those same amplitudes, never at the pre-DIIS ones (whose
    Jacobi step makes it vanish by construction).
    """
    if method not in ("ccd", "lccd"):
        raise ValueError(f"method must be 'ccd' or 'lccd', not {method!r}")
    g, d = f.ovov(), ref.denominators()
    gt = g.transpose(0, 2, 1, 3)
    t = gt / d
    shapes = (f.oo.shape, f.vv.shape, f.ov.shape, g.shape, gt.shape, t.shape)
    step = Program.trace(
        lambda oo, vv, ov, g_, gt_, t_: _residual(
            oo, vv, ov, g_, gt_, t_, rings, method == "ccd"
        ),
        *shapes,
        name="ccd_residual",
    )
    diis, e_old = Diis(max_vecs=8), None
    try:
        for it in range(1, max_iter + 1):
            r, e = step(f.oo, f.vv, f.ov, g, gt, t)
            converged = np.abs(r - d * t).max() < 10 * tol
            if converged and e_old is not None and abs(e - e_old) < tol:
                return e, t, it
            e_old = e
            t_new = r / d
            t = diis.update(t_new, t_new - t)
    finally:
        step.release()  # the program keeps its intermediates between iterations
    raise ferric.ConvergenceError(f"{method} did not converge in {max_iter} iterations")


def reference(mol, bs) -> Reference:
    """The orbitals of a tight exact-J/K RHF."""
    scf = ferric.run_rhf(mol, bs, **EXACT_JK, **TIGHT)
    return Reference.from_result(scf, ferric.AoIntegrals(mol, bs))


def main() -> None:
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    ref0 = reference(mol, bs)
    f = ThreeIndex.density_fitted(ints, aux, ref0)
    print(contract_path_report(f, ref0.nocc, ref0.nvir))

    drv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}
    _, e3 = mp3(f, ref0)
    ref = ferric.run_mp3(mol, bs, aux, frozen_core=0, **drv)
    print(f"MP3     E3 {e3:.12f}  run_mp3 diff {e3 - ref.e_mp3:.1e}")
    e_ccd, _, n = doubles(f, ref0, "ccd")
    ref = ferric.run_ccd(mol, bs, aux, frozen_core=0, **drv)
    print(
        f"CCD     {e_ccd:.12f}  ({n} it)  run_ccd diff {e_ccd - ref.correlation_energy:.1e}"
    )
    e_lad, _, n = doubles(f, ref0, "lccd", rings=False)
    ref = ferric.run_linlccd(mol, bs, aux, variant="full", frozen_core=0, **drv)
    print(
        f"LinLCCD {e_lad:.12f}  ({n} it)  run_linlccd diff {e_lad - ref['e_corr']:.1e}"
    )
    e_lccd, _, n = doubles(f, ref0, "lccd")
    print(f"LCCD    {e_lccd:.12f}  ({n} it)  (no ferric driver)")
    if PYSCF_REF.exists():
        pyscf_ref = json.loads(PYSCF_REF.read_text())["water"]
        mol_s = ferric.Molecule.from_xyz(str(WATER))
        bs_s = ferric.BasisSet.bundled(pyscf_ref["basis"])
        ints_s = ferric.AoIntegrals(mol_s, bs_s)
        ref_s = reference(mol_s, bs_s)
        e_x, _, _ = doubles(ThreeIndex.exact(ints_s, ref_s), ref_s, "ccd")
        print(
            f"exact CCD ({pyscf_ref['basis']}) PySCF diff {e_x - pyscf_ref['e_ccd']:.1e}"
        )


def contract_path_report(f: ThreeIndex, nocc: int, nvir: int) -> str:
    """What the path search does for the particle-particle ladder."""
    from ferric.tensor import contract_path

    shapes = (f.vv.shape, f.vv.shape, (nocc, nocc, nvir, nvir))
    p = contract_path("Pac,Pbd,ijcd->ijab", *shapes)
    return f"pp ladder: {p.speedup:.1f}x fewer FLOPs than written order"


if __name__ == "__main__":
    main()
