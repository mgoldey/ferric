"""Benchmark set: geometries, frozen-core/active spaces, cached FCI + integrals (6-31G).

Every system is a frozen-core 6-31G calculation, optionally with the highest virtuals dropped so
that the determinant FCI (ferric run_casci on canonical RHF orbitals) stays <= ~16M determinants.
FCI, CCSD, weighted CC and CCSD(T) all see the SAME active space, so the comparison is exact.
"""

import os, json, time
import numpy as np
from ferric import Molecule
import systems

CACHE = os.environ.get("LCC_CACHE", "/home/user/ferric-ml/ms-learned-cc/cache")
os.makedirs(CACHE, exist_ok=True)
D2R = np.pi / 180.0


def _mol(elems, xyz):
    return Molecule.from_arrays(elems, np.asarray(xyz, float), units="angstrom")


def diatomic(a, b, r):
    return _mol([a, b], [[0, 0, 0], [0, 0, r]])


def triatomic_bent(a, r, ang):  # AH2, C2v
    t = ang * D2R / 2
    return _mol(
        [a, "H", "H"],
        [
            [0, 0, 0],
            [r * np.sin(t), 0, r * np.cos(t)],
            [-r * np.sin(t), 0, r * np.cos(t)],
        ],
    )


def nh3(r, ang=106.7):
    c2 = (2 * np.cos(ang * D2R) + 1) / 3
    phi = np.arccos(np.sqrt(c2))
    xyz = [[0, 0, 0]] + [
        [
            r * np.sin(phi) * np.cos(k * 2 * np.pi / 3),
            r * np.sin(phi) * np.sin(k * 2 * np.pi / 3),
            r * np.cos(phi),
        ]
        for k in range(3)
    ]
    return _mol(["N", "H", "H", "H"], xyz)


def hchain(n, r):
    return _mol(["H"] * n, [[0, 0, i * r] for i in range(n)])


# name: (builder(f), nfc, nact, Re label)
SPECS = {
    "H2O": (lambda f: triatomic_bent("O", 0.9572 * f, 104.52), 1, 12),
    "HF": (lambda f: diatomic("H", "F", 0.9168 * f), 1, 10),
    "BH": (lambda f: diatomic("B", "H", 1.2324 * f), 1, 10),
    "N2": (lambda f: diatomic("N", "N", 1.0977 * f), 2, 14),
    "H4": (lambda f: hchain(4, 0.95 * f), 0, 8),
    "H6": (lambda f: hchain(6, 0.95 * f), 0, 12),
    "H8": (lambda f: hchain(8, 0.95 * f), 0, 16),
    "CH2": (lambda f: triatomic_bent("C", 1.107 * f, 102.4), 1, 12),
    "NH3": (lambda f: nh3(1.012 * f), 1, 14),
    "C2": (lambda f: diatomic("C", "C", 1.2425 * f), 2, 16),
    "F2": (lambda f: diatomic("F", "F", 1.412 * f), 2, 12),
}
TRAIN_F = (1.0, 1.5, 2.0)
TRAIN = {m: TRAIN_F for m in ("H2O", "HF", "BH", "N2", "H4", "H6")}
TEST = {
    "H2O": (1.25, 1.75, 2.25, 2.5),  # never-seen points of the stretch curve
    "N2": (1.25, 1.75),  # never-seen points of the N2 curve
    "CH2": (1.0, 1.5, 2.0),
    "NH3": (1.0, 1.5, 2.0),
    "C2": (1.0, 1.5, 2.0),
    "F2": (1.0, 1.25, 1.5, 2.0),
    "H8": (1.0, 1.5, 2.0),
}


def key(name, f):
    return f"{name}_{f:.3f}"


def load(name, f, verbose=True):
    """Return dict(h, eri, nocc, nact, fci, eps, ehf) for a point, computing + caching FCI."""
    path = os.path.join(CACHE, key(name, f) + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    builder, nfc, nact = SPECS[name]
    mol = builder(f)
    s = systems.build(mol, "6-31g", nfc=nfc, nact=nact)
    t = time.time()
    ef, rc = systems.fci_corr(mol, "6-31g", nfc, nact)
    if verbose:
        print(
            f"  FCI {key(name, f)} ndet={rc.n_determinants} {time.time() - t:.1f}s corr={ef:.6f}",
            flush=True,
        )
    out = dict(
        h=s["h"],
        eri=s["eri"],
        nocc=s["nocc"],
        nact=s["nact"],
        fci=ef,
        eps=s["eps"],
        ehf=s["ehf"],
    )
    np.savez(path, **out)
    return out


def points(split):
    tab = TRAIN if split == "train" else TEST
    return [(m, f) for m, fs in tab.items() for f in fs]
