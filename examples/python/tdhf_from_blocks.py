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

* ``products``: one ``ferric.tensor.contract`` per term on a three-index
  factor, ``ccd_from_blocks.df_factor`` (``df_mo``, the drivers' RI
  integrals) or ``exact_factor`` (exact ``ao2mo``);
* ``direct_products``: integral-direct, from ONE ``AoIntegrals.jk(D,
  hermi=0)`` call per Davidson block on the stack of transition densities
  D_k = C_v X_k^T C_o^T (non-symmetric, so ``hermi=0``). With J and K of D,
  (ia|jb) x_jb = (C_o^T J C_v)_ia, (ib|ja) x_jb = (C_o^T K C_v)_ia and
  (ij|ab) x_jb = (C_v^T K C_o)_ai. Nothing beyond (k, nao, nao) is held, and
  A+B and A-B of the same block share the one build.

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
from ferric.solvers import davidson_rpa
from ferric.tensor import contract

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ccd_from_blocks import df_factor, exact_factor, reference  # noqa: E402
from rhf_from_blocks import ROOT, WATER  # noqa: E402

PYSCF_REF = ROOT / "testdata" / "reference" / "tdhf_from_blocks_pyscf.json"


def products(f, e_occ, e_vir, spin: str = "singlet"):
    """(apb, amb, diag): block products on (nocc*nvir, k) arrays."""
    if spin not in ("singlet", "triplet"):
        raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
    no, nv = len(e_occ), len(e_vir)
    de = (e_vir[None, :] - e_occ[:, None]).reshape(-1)

    def parts(x):
        xs = x.reshape(no, nv, -1)
        direct = contract("Pij,Pab,jbk->iak", f.oo, f.vv, xs)  # (ij|ab) x_jb
        cross = contract("Pib,Pja,jbk->iak", f.ov, f.ov, xs)  # (ib|ja) x_jb
        return xs, direct.reshape(no * nv, -1), cross.reshape(no * nv, -1)

    def apb(x):
        xs, direct, cross = parts(x)
        out = de[:, None] * x - direct - cross
        if spin == "singlet":
            out += 4.0 * contract("Pia,Pjb,jbk->iak", f.ov, f.ov, xs).reshape(
                no * nv, -1
            )
        return out

    def amb(x):
        _, direct, cross = parts(x)
        return de[:, None] * x - direct + cross

    return apb, amb, de


def direct_products(ints, c_occ, c_vir, e_occ, e_vir, spin: str = "singlet"):
    """(apb, amb, diag) from exact four-centre J/K of transition densities."""
    if spin not in ("singlet", "triplet"):
        raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
    no, nv = len(e_occ), len(e_vir)
    de = (e_vir[None, :] - e_occ[:, None]).reshape(-1)
    last: dict = {}

    def parts(x):
        # davidson_rpa applies A+B and A-B to the same block: build J/K once.
        if last.get("x") is None or not np.array_equal(last["x"], x):
            xs = x.reshape(no, nv, -1)
            d = contract("va,iak,ui->kvu", c_vir, xs, c_occ)  # D_k = C_v X_k^T C_o^T
            j, k = ints.jk(d, hermi=0)
            last["x"] = x.copy()
            last["coul"] = contract("ui,kuv,va->iak", c_occ, j, c_vir).reshape(
                no * nv, -1
            )
            last["cross"] = contract("ui,kuv,va->iak", c_occ, k, c_vir).reshape(
                no * nv, -1
            )
            last["direct"] = contract("va,kvu,ui->iak", c_vir, k, c_occ).reshape(
                no * nv, -1
            )
        return last["coul"], last["direct"], last["cross"]

    def apb(x):
        coul, direct, cross = parts(x)
        out = de[:, None] * x - direct - cross
        return out + 4.0 * coul if spin == "singlet" else out

    def amb(x):
        _, direct, cross = parts(x)
        return de[:, None] * x - direct + cross

    return apb, amb, de


def tdhf(f, e_occ, e_vir, nroots: int = 5, spin: str = "singlet", tol: float = 1e-9):
    """The Davidson result for the lowest ``nroots`` TDHF roots (Hartree)."""
    apb, amb, de = products(f, e_occ, e_vir, spin)
    return davidson_rpa(apb, amb, de, nroots, tol=tol)


def tdhf_direct(
    ints, c, e, nocc: int, nroots: int = 5, spin: str = "singlet", tol=1e-9
):
    """The same roots, integral-direct through ``jk(hermi=0)``."""
    apb, amb, de = direct_products(
        ints, c[:, :nocc], c[:, nocc:], e[:nocc], e[nocc:], spin
    )
    return davidson_rpa(apb, amb, de, nroots, tol=tol)


def main() -> None:
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    c, e, nocc = reference(mol, bs)
    f = df_factor(ints, aux, c[:, :nocc], c[:, nocc:])
    drv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9, "solver": "dense"}
    for spin in ("singlet", "triplet"):
        res = tdhf(f, e[:nocc], e[nocc:], 5, spin)
        ref = ferric.run_tddft(mol, bs, aux, n_roots=5, method="rpa", spin=spin, **drv)
        diff = np.abs(res.eigenvalues - np.asarray(ref.excitation_energies)).max()
        print(
            f"{spin:8s} {np.array2string(res.eigenvalues, precision=6)}  "
            f"({res.n_iter} it, {res.n_matvec} products)  run_tddft max diff {diff:.1e}"
        )
    if PYSCF_REF.exists():
        pyscf_ref = json.loads(PYSCF_REF.read_text())["water"]
        bs_s = ferric.BasisSet.bundled(pyscf_ref["basis"])
        c, e, nocc = reference(mol, bs_s)
        ints_s = ferric.AoIntegrals(mol, bs_s)
        fx = exact_factor(ints_s, c, nocc)
        for spin in ("singlet", "triplet"):
            w = tdhf(fx, e[:nocc], e[nocc:], 5, spin).eigenvalues
            wd = tdhf_direct(ints_s, c, e, nocc, 5, spin).eigenvalues
            d = np.abs(w - np.asarray(pyscf_ref[spin])).max()
            dd = np.abs(wd - np.asarray(pyscf_ref[spin])).max()
            print(
                f"exact {spin} ({pyscf_ref['basis']}) PySCF TDHF max diff: "
                f"factor {d:.1e}, jk direct {dd:.1e}"
            )


if __name__ == "__main__":
    main()
