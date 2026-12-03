"""Geometry sets: water, methanol, ethane, (H2O)2 for training; propane, (H2O)3 out of distribution."""

from pathlib import Path

import numpy as np

MOL = Path(__file__).resolve().parents[3] / "testdata" / "molecules"


def read_xyz(path):
    lines = Path(path).read_text().split("\n")
    n = int(lines[0])
    el, xyz = [], []
    for ln in lines[2 : 2 + n]:
        p = ln.split()
        el.append(p[0])
        xyz.append([float(x) for x in p[1:4]])
    return el, np.array(xyz)


def water_trimer():
    """Cyclic (H2O)3, hand-built (not optimised): O..O 2.8 A, one donor OH per monomer, free H up."""
    r_oo = 2.8
    rad = r_oo / np.sqrt(3.0)
    el, xyz = [], []
    ang = np.deg2rad([0.0, 120.0, 240.0])
    ops = [np.array([rad * np.cos(a), rad * np.sin(a), 0.0]) for a in ang]
    for k in range(3):
        o, nxt = ops[k], ops[(k + 1) % 3]
        u = (nxt - o) / np.linalg.norm(nxt - o)
        zhat = np.array([0.0, 0.0, 1.0])
        v = zhat - zhat.dot(u) * u
        v /= np.linalg.norm(v)
        th = np.deg2rad(104.5)
        h1 = o + 0.97 * u
        h2 = o + 0.97 * (np.cos(th) * u + np.sin(th) * v)
        el += ["O", "H", "H"]
        xyz += [o, h1, h2]
    return el, np.array(xyz)


def base(name):
    if name == "water":
        return read_xyz(MOL / "water.xyz")
    if name == "methanol":
        return read_xyz(MOL / "ch3oh.xyz")
    if name == "ethane":
        return read_xyz(MOL / "c2h6.xyz")
    if name == "water2":
        return read_xyz(MOL / "s22" / "water_dimer.xyz")
    if name == "propane":
        return read_xyz(MOL / "alkane_3.xyz")
    if name == "water3":
        return water_trimer()
    raise KeyError(name)


def distort(name, seed):
    """Gaussian Cartesian displacement, sigma ~ U(0.03,0.06) A per coordinate (rms/atom 0.05-0.10 A)."""
    el, xyz = base(name)
    rng = np.random.default_rng(seed)
    sig = rng.uniform(0.03, 0.06)
    return el, xyz + rng.normal(0.0, sig, xyz.shape)


TRAIN = ["water", "methanol", "ethane", "water2"]
OOD = ["propane", "water3"]
