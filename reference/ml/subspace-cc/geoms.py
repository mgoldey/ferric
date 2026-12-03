import numpy as np
from ferric import Molecule

D2R = np.pi / 180.0


def h2o(r, ang):
    t = ang * D2R / 2
    xyz = [
        [0, 0, 0],
        [r * np.sin(t), 0, r * np.cos(t)],
        [-r * np.sin(t), 0, r * np.cos(t)],
    ]
    return Molecule.from_arrays(
        ["O", "H", "H"], np.asarray(xyz, float), units="angstrom"
    )


def n2(r):
    return Molecule.from_arrays(
        ["N", "N"], np.array([[0, 0, 0], [0, 0, r]], float), units="angstrom"
    )


def co(r):
    return Molecule.from_arrays(
        ["C", "O"], np.array([[0, 0, 0], [0, 0, r]], float), units="angstrom"
    )
