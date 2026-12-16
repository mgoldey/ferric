"""Water clusters for the 3D domain-size study.

Geometry: a simple-cubic lattice of water molecules at liquid density (spacing
3.104 A = (18.015 g/mol / N_A / 1 g cm^-3)^(1/3)), each molecule rigid (O-H
0.9572 A, HOH 104.52 deg) with a random orientation (seed 0), re-drawn until
every intermolecular O...H >= 1.65 A and H...H >= 1.9 A. A cluster of n waters is
the n molecules whose O is nearest the centre of an 8x8x8 box (ties by index), so
the clusters are nested, roughly spherical cuts of one lattice. Not a real liquid
(O-O first shell at 3.10 A with 6 neighbours, no H-bond network), but the right
number density, which is what sets the domain sizes.

  water.py geom N            -> .cache/water_N.xyz
  water.py dens N [--svp]    -> .cache/Dw{N}_proj.npy (STO-3G RHF projected into def2-SVP,
                                as projected_density.py) or Dw{N}_svp.npy (RHF/def2-SVP)
  water.py dimer R           -> .cache/water2_R.xyz (two of the 8-cluster's molecules... see below)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
A = 3.104
ROH, THETA = 0.9572, np.deg2rad(104.52)


def rand_rot(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def lattice(m=8, seed=0):
    rng = np.random.default_rng(seed)
    local = np.array([[0, 0, 0], [ROH * np.sin(THETA / 2), 0, ROH * np.cos(THETA / 2)],
                      [-ROH * np.sin(THETA / 2), 0, ROH * np.cos(THETA / 2)]])
    local -= local.mean(0) * 0  # O at the lattice point
    mols = []
    for idx in np.ndindex(m, m, m):
        o = A * np.array(idx, float)
        for _ in range(10000):
            x = o + local @ rand_rot(rng).T
            ok = True
            for y in mols:
                if np.linalg.norm(y[0] - o) > 4.0:
                    continue
                dOH = min(np.linalg.norm(x[0] - y[1:], axis=1).min(),
                          np.linalg.norm(y[0] - x[1:], axis=1).min())
                dHH = np.linalg.norm(x[1:, None] - y[None, 1:], axis=-1).min()
                if dOH < 1.65 or dHH < 1.9:
                    ok = False
                    break
            if ok:
                break
        else:
            raise RuntimeError("no orientation")
        mols.append(x)
    mols = np.array(mols)
    c = mols[:, 0].mean(0)
    order = np.lexsort((np.arange(len(mols)), np.round(np.linalg.norm(mols[:, 0] - c, axis=1), 6)))
    return mols[order]


def xyz(mols, comment=""):
    lines = [str(3 * len(mols)), comment]
    for m in mols:
        for s, p in zip("OHH", m):
            lines.append(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    return "\n".join(lines) + "\n"


def geom_path(n):
    p = CACHE / f"water_{n}.xyz"
    if not p.exists():
        CACHE.mkdir(exist_ok=True)
        p.write_text(xyz(lattice()[:n], f"water cluster n={n}, cubic lattice a={A} A, seed 0"))
    return p


def dimer_path(r_ang):
    """Two waters from the lattice (the first two of the cluster order), the second moved
    so the O...O distance is r_ang along their original O-O direction."""
    p = CACHE / f"water2_{r_ang:g}.xyz"
    if not p.exists():
        m = lattice()[:2].copy()
        v = m[1, 0] - m[0, 0]
        m[1] += v / np.linalg.norm(v) * (r_ang - np.linalg.norm(v))
        p.write_text(xyz(m, f"two waters, O..O {r_ang} A"))
    return p


def density(n, svp=False, path=None):
    import ferric
    path = path or geom_path(n)
    tag = Path(path).stem
    out = CACHE / f"D{tag}_{'svp' if svp else 'proj'}.npy"
    if out.exists():
        return np.load(out)
    mol = ferric.Molecule.from_xyz(str(path))
    svpb = ferric.BasisSet.bundled("def2-svp")
    t = time.perf_counter()
    if svp:
        r = ferric.run_rhf(mol, svpb, density_conv=1e-7, energy_conv=1e-8, eri="direct",
                           k_builder="link")
        nocc = sum(mol.atomic_numbers()) // 2
        C = np.asarray(r.mo_coefficients())[:, :nocc]
        D = 2 * C @ C.T
    else:
        sto = ferric.BasisSet.bundled("sto-3g")
        r = ferric.run_rhf(mol, sto, density_conv=1e-6, energy_conv=1e-7, eri="direct",
                           k_builder="link", df_guess=False)
        nocc = sum(mol.atomic_numbers()) // 2
        c_sto = np.asarray(r.mo_coefficients())[:, :nocc]
        ints = ferric.AoIntegrals(mol, svpb)
        S = np.asarray(ints.overlap())
        C = sl.solve(S, np.asarray(ints.overlap_with(sto)) @ c_sto, assume_a="pos")
        w, U = np.linalg.eigh(C.T @ S @ C)
        C = C @ (U / np.sqrt(w)) @ U.T
        D = 2 * C @ C.T
    np.save(out, D)
    eps = np.asarray(r.orbital_energies())
    print(f"{tag} {'svp' if svp else 'proj'}: RHF E={r.energy:.6f} conv={r.converged} "
          f"gap={eps[nocc] - eps[nocc - 1]:.3f} Eh {time.perf_counter() - t:.0f}s -> {out}",
          flush=True)
    return D


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "geom":
        print(geom_path(int(sys.argv[2])))
    elif cmd == "dens":
        density(int(sys.argv[2]), svp="--svp" in sys.argv)
    elif cmd == "dimer":
        print(dimer_path(float(sys.argv[2])))
