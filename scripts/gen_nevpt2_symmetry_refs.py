#!/usr/bin/env python
"""SC-NEVPT2 references on symmetry-adapted orbitals, for
crates/ferric-ci/tests/nevpt2.rs::degenerate_orbitals_match_pyscf_with_symmetry.

SC-NEVPT2 depends on how degenerate core or virtual orbitals are oriented
inside their group. With ``symmetry=True`` PySCF works in the molecule's largest
Abelian subgroup, which fixes the orientation; without it, LAPACK chooses. Both
are written, per class, for a CAS-CI on tightly converged RHF orbitals (no
orbital optimization, so no CASSCF convergence error) in ferric's own basis
data (6-31G). The ``symmetry`` rows are the reference and the difference to
``no_symmetry`` (the same molecule turned in space) shows the ambiguity.

Usage (needs PySCF; a few seconds):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/gen_nevpt2_symmetry_refs.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import ferric
import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "prototypes"))
import nevpt2_proto as nv
from gen_casscf_ri_refs import ferric_basis

BASIS = "6-31g"


def nh3() -> str:
    """C3v ammonia, one mirror plane at y = 0."""
    rows = ["N 0 0 0"]
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        rows.append(f"H {0.94 * math.cos(a):.15f} {0.94 * math.sin(a):.15f} -0.38")
    return f"{len(rows)}\n\n" + "\n".join(rows) + "\n"


# (label, xyz in Angstrom, active orbitals, electrons per spin)
SYSTEMS = [
    ("n2", "2\n\nN 0 0 0\nN 0 0 1.0977\n", 6, 3),
    ("nh3", nh3(), 2, 1),
]


def turn() -> np.ndarray:
    """A fixed rotation about two axes."""
    (s1, c1), (s2, c2) = ((math.sin(t), math.cos(t)) for t in (0.7, 1.1))
    rz = np.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]])
    return rz @ rx


def run(xyz: str, na: int, ne: int, symmetry: bool) -> dict:
    fmol = ferric.Molecule.from_xyz_string(xyz)
    coords = np.asarray(fmol.coords_bohr())
    if not symmetry:
        # Off the Cartesian axes, where the orbitals LAPACK returns would
        # otherwise tend to lie along them by chance.
        coords = coords @ turn()
    atoms = list(zip(fmol.symbols(), coords))
    basis = ferric_basis(
        ferric.BasisSet.bundled(BASIS), [gto.charge(s) for s in fmol.symbols()]
    )
    mol = gto.M(atom=atoms, unit="Bohr", basis=basis, symmetry=symmetry, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1e-14, 1e-10
    mf.kernel()
    grad = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)))
    if grad > 1e-9:
        raise RuntimeError(f"PySCF RHF stopped at |g| = {grad:.1e}")
    mc = mcscf.CASCI(mf, na, (ne, ne))
    # One CI solver for both runs, with every determinant in the
    # preconditioner's space. The symmetry-adapted solver PySCF would pick stops
    # at a residual that moves every class by up to 1e-9 Ha; the orientation
    # under test is that of the orbitals.
    mc.fcisolver = fci.direct_spin1.FCISolver(mol)
    mc.fcisolver.conv_tol, mc.fcisolver.pspace_size = 1e-15, 1000
    mc.kernel()
    classes, _, _ = nv.pyscf_nevpt_classes(mc)
    return {
        "group": mol.groupname if symmetry else None,
        "e_casci": float(mc.e_tot),
        "grad_norm": grad,
        "n_core": int(mc.ncore),
        "classes": {nv.PYSCF_NAME[k]: float(v) for k, v in classes.items()},
    }


def main() -> int:
    out = {
        "generator": "scripts/gen_nevpt2_symmetry_refs.py",
        "pyscf_version": pyscf.__version__,
        "basis": BASIS,
        "systems": [
            {
                "system": label,
                "xyz": xyz,
                "n_active": na,
                "n_elec_per_spin": ne,
                "symmetry": run(xyz, na, ne, True),
                "no_symmetry": run(xyz, na, ne, False),
            }
            for label, xyz, na, ne in SYSTEMS
        ],
    }
    path = ROOT / "testdata" / "reference" / "nevpt2_symmetry_pyscf.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
