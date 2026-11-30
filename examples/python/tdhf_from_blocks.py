"""Full TDHF (RPA) singlet and triplet excitations by Davidson, on ferric's blocks.

Linear response of a closed-shell RHF reference without the Tamm-Dancoff
approximation (McLachlan, Ball, Rev. Mod. Phys. 36, 844 (1964)): the lowest
roots w of (A B; B A)(X; Y) = w (1 0; 0 -1)(X; Y), found matrix-free by
``ferric.solvers.davidson_rpa`` from the two symmetric products

    singlet  (A+B) x = De x + 4 (ia|jb) x_jb - (ij|ab) x_jb - (ib|ja) x_jb
             (A-B) x = De x - (ij|ab) x_jb + (ib|ja) x_jb
    triplet  (A+B) x = De x - (ij|ab) x_jb - (ib|ja) x_jb
             (A-B) x = De x - (ij|ab) x_jb + (ib|ja) x_jb

with De_ia = e_a - e_i. Neither A nor B is ever formed, and every product is
a block of vectors at once. Two routes supply the integral terms:

* ``factor_terms``: one ``ferric.tensor.contract`` per term on a
  ``ferric.mo.ThreeIndex`` factor (density-fitted from ``df_mo``, the
  drivers' RI integrals, or exact from ``ao2mo``);
* ``direct_terms``: integral-direct, from ONE ``AoIntegrals.jk(D, hermi=0)``
  call per Davidson block on the stack of transition densities
  D_k = C_v X_k^T C_o^T (``Reference.transition_densities``; non-symmetric,
  so ``hermi=0``). With J and K of D, (ia|jb) x_jb = ``ov_part(J)``,
  (ib|ja) x_jb = ``ov_part(K)`` and (ij|ab) x_jb = ``vo_part(K)``. Nothing
  beyond (k, nao, nao) is held, and A+B and A-B of the same block share the
  one build.

Each route only supplies the three integral terms of a block; ``products``
turns any such source into A+B and A-B for either spin.

Run as a script: water/cc-pVDZ with cc-pVDZ-RI, comparing the singlet and
triplet roots with ``run_tddft(method="rpa")``, and the exact-integral roots
of both routes with PySCF's TDHF when the reference exists.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import ferric
import ferric.parallel
from ferric.mo import Reference, ThreeIndex, reduce, replicate
from ferric.solvers import davidson_rpa
from ferric.tensor_program import (
    contract,
)  # ferric.tensor.contract on arrays; traceable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ccd_from_blocks import reference  # noqa: E402
from rhf_from_blocks import ROOT, WATER  # noqa: E402

PYSCF_REF = ROOT / "testdata" / "reference" / "tdhf_from_blocks_pyscf.json"
SPINS = ("singlet", "triplet")


def factor_contractions(f, xs):
    """((ia|jb) x_jb, (ij|ab) x_jb, (ib|ja) x_jb) for a block xs[i, a, k]."""
    coul = contract("Pia,Pjb,jbk->iak", f.ov, f.ov, xs)
    direct = contract("Pij,Pab,jbk->iak", f.oo, f.vv, xs)
    cross = contract("Pib,Pja,jbk->iak", f.ov, f.ov, xs)
    return coul, direct, cross


def factor_terms(f: ThreeIndex, ref: Reference, world=None):
    """x -> ((ia|jb) x_jb, (ij|ab) x_jb, (ib|ja) x_jb) on a three-index factor.

    With a banded ``f`` each term is this rank's partial over P; ``world`` sums
    the three together in ONE all-reduce of 3 (o v, k) per product. The last
    block is cached as in ``direct_terms``: ``davidson_rpa`` applies A+B and
    A-B to the same vectors, so they share one set of contractions.
    """
    no, nv = ref.nocc, ref.nvir
    last: dict = {}

    def terms(x):
        if last.get("x") is None or not np.array_equal(last["x"], x):
            coul, direct, cross = factor_contractions(f, x.reshape(no, nv, -1))
            if world is not None and world.size > 1:
                coul, direct, cross = reduce(world, np.stack([coul, direct, cross]))
            computed = tuple(t.reshape(no * nv, -1) for t in (coul, direct, cross))
            last.update(x=x.copy(), terms=computed)
        return last["terms"]

    return terms


def direct_terms(ints, ref: Reference, world=None):
    """The same three terms from one ``jk(hermi=0)`` of the block's transition
    densities. The last block is cached: ``davidson_rpa`` applies A+B and A-B
    to the same vectors, so they share one J/K build.

    Under MPI ``jk`` is a collective: every rank passes the same block and
    ferric stripes the exact quartets over the ranks and sums them inside
    (the DirectJK reduction), so each rank gets the whole J/K. The terms are
    then replaced by rank 0's, so the Davidson state is bit-identical.
    """
    last: dict = {}

    def terms(x):
        if last.get("x") is None or not np.array_equal(last["x"], x):
            j, k = ints.jk(ref.transition_densities(x), hermi=0)
            computed = tuple(
                replicate(world, np.ascontiguousarray(m))
                for m in (ref.ov_part(j), ref.vo_part(k), ref.ov_part(k))
            )
            # Publish key and terms together, only once all three exist: a
            # failure above leaves the previous complete entry in place.
            last.update(x=x.copy(), terms=computed)
        return last["terms"]

    return terms


def products(terms, ref: Reference, spin: str = "singlet"):
    """(apb, amb, diag) for ``spin`` from a source of the three integral terms."""
    if spin not in SPINS:
        raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
    de = ref.excitation_gaps()

    def apb(x):
        coul, direct, cross = terms(x)
        out = de[:, None] * x - direct - cross
        return out + 4.0 * coul if spin == "singlet" else out

    def amb(x):
        _, direct, cross = terms(x)
        return de[:, None] * x - direct + cross

    return apb, amb, de


def tdhf(f: ThreeIndex, ref: Reference, nroots=5, spin="singlet", tol=1e-9, world=None):
    """The Davidson result for the lowest ``nroots`` TDHF roots (Hartree).

    ``world``: ``f`` banded over the ranks; the Davidson subspace, the roots
    and the vectors are replicated, the products are the distributed part.
    """
    terms = factor_terms(f, ref, world)
    return davidson_rpa(*products(terms, ref, spin), nroots, tol=tol)


def tdhf_direct(ints, ref: Reference, nroots=5, spin="singlet", tol=1e-9, world=None):
    """The same roots, integral-direct through ``jk(hermi=0)``."""
    terms = direct_terms(ints, ref, world)
    return davidson_rpa(*products(terms, ref, spin), nroots, tol=tol)


def main() -> None:
    world = ferric.parallel.world()
    say = print if world.is_root else (lambda *a, **k: None)
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    ref0 = reference(mol, bs, world)
    f = ThreeIndex.density_fitted(ints, aux, ref0, world)
    drv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9, "solver": "dense"}
    for spin in SPINS:
        res = tdhf(f, ref0, 5, spin, world=world)
        drv_ref = ferric.run_tddft(
            mol, bs, aux, n_roots=5, method="rpa", spin=spin, **drv
        )
        diff = np.abs(res.eigenvalues - np.asarray(drv_ref.excitation_energies)).max()
        say(
            f"{spin:8s} {np.array2string(res.eigenvalues, precision=6)}  "
            f"({res.n_iter} it, {res.n_matvec} products)  run_tddft max diff {diff:.1e}"
        )
    if PYSCF_REF.exists():
        pyscf_ref = json.loads(PYSCF_REF.read_text())["water"]
        bs_s = ferric.BasisSet.bundled(pyscf_ref["basis"])
        ref_s = reference(mol, bs_s, world)
        ints_s = ferric.AoIntegrals(mol, bs_s)
        fx = ThreeIndex.exact(ints_s, ref_s, world=world)
        for spin in SPINS:
            w = tdhf(fx, ref_s, 5, spin, world=world).eigenvalues
            wd = tdhf_direct(ints_s, ref_s, 5, spin, world=world).eigenvalues
            d = np.abs(w - np.asarray(pyscf_ref[spin])).max()
            dd = np.abs(wd - np.asarray(pyscf_ref[spin])).max()
            say(
                f"exact {spin} ({pyscf_ref['basis']}) PySCF TDHF max diff: "
                f"factor {d:.1e}, jk direct {dd:.1e}"
            )


if __name__ == "__main__":
    main()
