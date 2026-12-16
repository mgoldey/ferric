"""Test systems and fixed RHF/def2-SVP densities for the HPX prototype.

Reuses the cached densities of earlier prototypes where they exist:
  C8   lr_local_k/.cache/D_C8.npy        (RHF/def2-SVP)
  C20  lr_family/.cache/D_alkane_20.npy  (RHF/def2-SVP)
  W16, W32  lr_local_k/.cache/Dwater_{n}_svp.npy (RHF/def2-SVP, water.py clusters)
and computes the rest here (C32, W8) into hpx/.cache with the same recipe
(run_rhf, eri=direct, k_builder=link). Water clusters are the first n molecules
of lr_local_k's nested lattice cluster (water_128.xyz, cluster order).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import ferric

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CACHE = HERE / ".cache"
LK = ROOT / "prototypes/lr_local_k/.cache"
FAM = ROOT / "prototypes/lr_family/.cache"


def water_xyz(n: int, shift=(0.0, 0.0, 0.0)) -> str:
    lines = (LK / "water_128.xyz").read_text().splitlines()[2:]
    atoms = lines[: 3 * n]
    out = [str(3 * n), f"water cluster n={n} (lr_local_k lattice)"]
    for ln in atoms:
        s, x, y, z = ln.split()
        out.append(f"{s} {float(x)+shift[0]:.8f} {float(y)+shift[1]:.8f} {float(z)+shift[2]:.8f}")
    return "\n".join(out) + "\n"


def molecule(name: str, shift=(0.0, 0.0, 0.0)) -> ferric.Molecule:
    """name: C<n> (alkane_n.xyz) or W<n> (water cluster). shift in Angstrom."""
    if name.startswith("W"):
        return ferric.Molecule.from_xyz_string(water_xyz(int(name[1:]), shift))
    txt = (ROOT / f"testdata/molecules/alkane_{name[1:]}.xyz").read_text().splitlines()
    if any(shift):
        out = txt[:2]
        for ln in txt[2:]:
            if not ln.strip():
                continue
            s, x, y, z = ln.split()[:4]
            out.append(f"{s} {float(x)+shift[0]:.8f} {float(y)+shift[1]:.8f} "
                       f"{float(z)+shift[2]:.8f}")
        return ferric.Molecule.from_xyz_string("\n".join(out) + "\n")
    return ferric.Molecule.from_xyz_string("\n".join(txt) + "\n")


def basis() -> ferric.BasisSet:
    return ferric.BasisSet.bundled("def2-svp")


def density(name: str) -> np.ndarray:
    cands = {
        "C8": LK / "D_C8.npy",
        "C20": FAM / "D_alkane_20.npy",
        "W16": LK / "Dwater_16_svp.npy",
        "W32": LK / "Dwater_32_svp.npy",
    }
    p = cands.get(name, CACHE / f"D_{name}.npy")
    if p.exists():
        return np.load(p)
    CACHE.mkdir(exist_ok=True)
    mol = molecule(name)
    t = time.perf_counter()
    r = ferric.run_rhf(mol, basis(), density_conv=1e-7, energy_conv=1e-8, eri="direct",
                       k_builder="link")
    nocc = sum(mol.atomic_numbers()) // 2
    C = np.asarray(r.mo_coefficients())[:, :nocc]
    D = 2 * C @ C.T
    eps = np.asarray(r.orbital_energies())
    print(f"{name}: RHF E={r.energy:.8f} conv={r.converged} gap={eps[nocc]-eps[nocc-1]:.3f} "
          f"{time.perf_counter()-t:.0f}s", flush=True)
    np.save(p, D)
    return D


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:]:
        print(n, density(n).shape, flush=True)
