"""Geometry-only: aux functions per AO-pair domain (pari_R) for alkanes of growing length."""
import sys
import numpy as np, ferric
from lr_basis import omega_basis
for n in [4, 10, 20, 40, 80]:
    try:
        mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
    except Exception:
        continue
    aux = omega_basis(mol.atomic_numbers())
    at = np.array(ferric.AoIntegrals(mol, aux).ao_atoms()); nat = len(mol.atomic_numbers())
    cnt = np.bincount(at, minlength=nat); xyz = np.array(mol.coords_bohr())
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    out = [f"C{n}: naux={len(at)}"]
    for R in (4, 6, 8):
        near = d <= R
        # only pairs within 6 bohr of each other (pairs that carry density)
        s = [cnt[near[A] | near[B]].sum() for A in range(nat) for B in range(nat) if d[A, B] < 6]
        out.append(f"R{R}: mean {np.mean(s):.0f} max {np.max(s)}")
    print("  ".join(out))
