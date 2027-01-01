#!/usr/bin/env python3
"""Write all-trans polyenes and water clusters for the local-correlation scaling study.

Idealized geometries (Angstrom), not optimized:

  polyene_N.xyz (C_N H_{N+2}, N even): planar all-trans chain, C=C 1.34,
  C-C 1.45, C-C-C 124 degrees, C-H 1.085.

  water_cluster_N.xyz ((H2O)_N): monomers (O-H 0.9572, H-O-H 104.52 degrees)
  on a cubic lattice of spacing 2.9 filled in order of distance from the
  origin, each with a random orientation from seed 20261231, redrawn until no atom
  is within 1.7 of another molecule.
"""

import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent


def write(name, atoms, comment):
    body = "".join(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n" for s, (x, y, z) in atoms)
    (HERE / name).write_text(f"{len(atoms)}\n{comment}\n{body}")


def polyene(n):
    half = np.radians((180.0 - 124.0) / 2.0)
    pos = [np.zeros(3)]
    for k in range(1, n):
        length = 1.34 if k % 2 == 1 else 1.45
        sign = 1.0 if k % 2 == 1 else -1.0
        pos.append(
            pos[-1] + length * np.array([np.cos(half), sign * np.sin(half), 0.0])
        )

    def unit(v):
        return v / np.linalg.norm(v)

    atoms = [("C", p) for p in pos]
    for k, p in enumerate(pos):
        nbrs = [pos[m] for m in (k - 1, k + 1) if 0 <= m < n]
        if len(nbrs) == 2:
            atoms.append(("H", p - 1.085 * unit(sum(unit(q - p) for q in nbrs))))
        else:
            # terminal CH2: two H at 120 degrees to the double bond
            d = unit(nbrs[0] - p)
            perp = np.array([-d[1], d[0], 0.0])
            for s in (1.0, -1.0):
                atoms.append(("H", p + 1.085 * (-0.5 * d + s * np.sqrt(0.75) * perp)))
    write(f"polyene_{n}.xyz", atoms, f"all-trans polyene C{n}H{n + 2}, idealized")


def water_cluster(n):
    rng = np.random.default_rng(20261231)
    grid = [
        np.array([i, j, k])
        for i in range(-3, 4)
        for j in range(-3, 4)
        for k in range(-3, 4)
    ]
    grid.sort(key=lambda g: (np.dot(g, g), tuple(g)))
    t = np.radians(104.52) / 2.0
    mono = [
        ("O", np.zeros(3)),
        ("H", 0.9572 * np.array([np.sin(t), np.cos(t), 0.0])),
        ("H", 0.9572 * np.array([-np.sin(t), np.cos(t), 0.0])),
    ]
    atoms = []
    for g in grid[:n]:
        while True:  # redraw until no atom is within 1.7 A of another molecule
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            q = q * np.sign(np.linalg.det(q))
            new = [(s, 2.9 * g + q @ x) for s, x in mono]
            if all(np.linalg.norm(x - y) > 1.7 for _, x in new for _, y in atoms):
                break
        atoms += new
    write(
        f"water_cluster_{n}.xyz", atoms, f"(H2O){n}, lattice 2.9 A, random orientations"
    )


if __name__ == "__main__":
    for n in (4, 6, 8, 12, 16, 24, 32):
        polyene(n)
    for n in (2, 4, 8, 16, 32):
        water_cluster(n)
