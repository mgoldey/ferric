"""Benchmark set: geometries (equilibrium and stretched), frozen-core active spaces, cached MP series."""

import os
import numpy as np
from ferric import Molecule

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("MPR_CACHE", os.path.join(HERE, "cache"))
os.makedirs(CACHE, exist_ok=True)
D2R = np.pi / 180.0
NMAX = 20


def _mol(el, xyz, charge=0):
    return Molecule.from_arrays(
        el, np.asarray(xyz, float), units="angstrom", charge=charge
    )


def diatomic(a, b, r):
    return _mol([a, b], [[0, 0, 0], [0, 0, r]])


def ah2(a, r, ang):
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


def ch4(r):
    d = r / np.sqrt(3)
    return _mol(
        ["C", "H", "H", "H", "H"],
        [[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]],
    )


def bh3(r):
    return _mol(
        ["B", "H", "H", "H"],
        [[0, 0, 0]]
        + [
            [r * np.cos(k * 2 * np.pi / 3), r * np.sin(k * 2 * np.pi / 3), 0]
            for k in range(3)
        ],
    )


def chain(n, r):
    return _mol(["H"] * n, [[0, 0, i * r] for i in range(n)])


# label: (builder(f), basis, n_frozen_core, n_active or None, stretch factors)
STRETCH = (1.0, 1.5, 2.0)
SPECS = {
    "H2O/sto3g": (
        lambda f: ah2("O", 0.9572 * f, 104.52),
        "sto-3g",
        1,
        None,
        (1.0, 1.25, 1.5, 1.75, 2.0),
    ),
    "NH3/sto3g": (lambda f: nh3(1.012 * f), "sto-3g", 1, None, STRETCH),
    "CH4/sto3g": (lambda f: ch4(1.087 * f), "sto-3g", 1, None, STRETCH),
    "HF/sto3g": (
        lambda f: diatomic("H", "F", 0.9168 * f),
        "sto-3g",
        1,
        None,
        (1.0, 1.5, 2.0, 2.5),
    ),
    "N2/sto3g": (
        lambda f: diatomic("N", "N", 1.0977 * f),
        "sto-3g",
        2,
        None,
        (1.0, 1.25, 1.5, 1.75, 2.0),
    ),
    "CO/sto3g": (
        lambda f: diatomic("C", "O", 1.1283 * f),
        "sto-3g",
        2,
        None,
        (1.0, 1.5, 2.0),
    ),
    "LiH/sto3g": (
        lambda f: diatomic("Li", "H", 1.5949 * f),
        "sto-3g",
        1,
        None,
        (1.0, 1.5, 2.0, 3.0),
    ),
    "BH3/sto3g": (lambda f: bh3(1.19 * f), "sto-3g", 1, None, STRETCH),
    "BH/sto3g": (
        lambda f: diatomic("B", "H", 1.2324 * f),
        "sto-3g",
        1,
        None,
        (1.0, 1.5, 2.0),
    ),
    "F2/sto3g": (
        lambda f: diatomic("F", "F", 1.412 * f),
        "sto-3g",
        2,
        None,
        (1.0, 1.25, 1.5, 2.0),
    ),
    "C2/sto3g": (
        lambda f: diatomic("C", "C", 1.2425 * f),
        "sto-3g",
        2,
        None,
        (1.0, 1.5, 2.0),
    ),
    "H4/sto3g": (lambda f: chain(4, 0.9 * f), "sto-3g", 0, None, (1.0, 1.5, 2.0, 2.5)),
    "H6/sto3g": (lambda f: chain(6, 0.9 * f), "sto-3g", 0, None, (1.0, 1.5, 2.0)),
    "H8/sto3g": (lambda f: chain(8, 0.9 * f), "sto-3g", 0, None, (1.0, 1.5, 2.0)),
    "BeH2/sto3g": (
        lambda f: _mol(
            ["Be", "H", "H"], [[0, 0, 0], [0, 0, 1.334 * f], [0, 0, -1.334 * f]]
        ),
        "sto-3g",
        1,
        None,
        STRETCH,
    ),
    "HCl/sto3g": (
        lambda f: diatomic("H", "Cl", 1.2746 * f),
        "sto-3g",
        5,
        None,
        (1.0, 1.5, 2.0),
    ),
    "LiF/sto3g": (
        lambda f: diatomic("Li", "F", 1.5639 * f),
        "sto-3g",
        2,
        None,
        (1.0, 1.5, 2.0),
    ),
    "HCN/sto3g": (
        lambda f: _mol(
            ["H", "C", "N"],
            [[0, 0, 0], [0, 0, 1.0655 * f], [0, 0, (1.0655 + 1.1532) * f]],
        ),
        "sto-3g",
        2,
        None,
        (1.0, 1.5, 2.0),
    ),
    "CH2/sto3g": (lambda f: ah2("C", 1.107 * f, 102.4), "sto-3g", 1, None, STRETCH),
    "Ne/6-31g": (lambda f: _mol(["Ne"], [[0, 0, 0]]), "6-31g", 1, None, (1.0,)),
    "HF/6-31g": (
        lambda f: diatomic("H", "F", 0.9168 * f),
        "6-31g",
        1,
        None,
        (1.0, 1.5, 2.0),
    ),
    "LiH/6-31g": (
        lambda f: diatomic("Li", "H", 1.5949 * f),
        "6-31g",
        1,
        None,
        (1.0, 1.5, 2.0, 3.0),
    ),
    "BH/6-31g": (
        lambda f: diatomic("B", "H", 1.2324 * f),
        "6-31g",
        1,
        None,
        (1.0, 1.5, 2.0),
    ),
    "H2/6-31g": (lambda f: chain(2, 0.74 * f), "6-31g", 0, None, (1.0, 1.5, 2.0, 3.0)),
    "H4/6-31g": (lambda f: chain(4, 0.9 * f), "6-31g", 0, None, (1.0, 1.5, 2.0)),
    "H6/6-31g": (lambda f: chain(6, 0.9 * f), "6-31g", 0, None, (1.0, 1.5, 2.0)),
    "H2O/6-31g*": (
        lambda f: ah2("O", 0.9572 * f, 104.52),
        "6-31g",
        1,
        10,
        (1.0, 1.5, 2.0),
    ),  # 2 top virtuals dropped
}
ORDER = list(SPECS)  # small -> large is handled by the driver


def key(label, f):
    return f"{label.replace('/', '_')}_{f:.3f}"


def molecule_of(label):
    return label.split("/")[0].rstrip("*")


def load(label, f, nmax=NMAX, verbose=True):
    import time
    import mpseries as M

    path = os.path.join(CACHE, key(label, f) + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    builder, bs, nfc, nact, _ = SPECS[label]
    mol = builder(f)
    s = M.build_ints(mol, bs, nfc, nact)
    t = time.time()
    r = M.mp_series(s, nmax=nmax)
    n, no, e = s["nact"], s["nocc"], s["eps"]
    g = s["eri"]
    # first-order doubles amplitudes (spatial, closed shell): t_ij^ab = (ia|jb)/(e_i+e_j-e_a-e_b)
    gi = g[:no, no:, :no, no:]
    den = (
        e[:no, None, None, None]
        + e[None, None, :no, None]
        - e[None, no:, None, None]
        - e[None, None, None, no:]
    )
    t2 = gi / den
    out = dict(
        E=r["E"],
        fci_corr=r["fci_corr"],
        fci_overlap0=r["fci_overlap0"],
        ehf_act=r["ehf_act"],
        ecore=s["ecore"],
        ehf=s["ehf"],
        eps=e,
        nocc=no,
        nact=n,
        ndet=r["ndet"],
        t2max=float(np.abs(t2).max()),
        t2norm=float(np.sqrt((t2**2).sum())),
        psi1_norm2=r["psi1_norm2"],
        scf_ok=s["scf_ok"],
        f=f,
    )
    np.savez(path, **out)
    if verbose:
        print(
            f"{key(label, f)} ndet={r['ndet']} {time.time() - t:.1f}s fci_corr={r['fci_corr']:.6f} "
            f"E2={r['E'][2]:.6f} E3={r['E'][3]:.6f} ovl={r['fci_overlap0']:.3f}",
            flush=True,
        )
    return out


def all_points():
    return [(lab, f) for lab in ORDER for f in SPECS[lab][4]]


def load_aux(label, f):
    """Closed-shell MP2 numerators/denominators (for kappa-MP2) and descriptors; cached separately."""
    import mpseries as M

    path = os.path.join(CACHE, "aux_" + key(label, f) + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    builder, bs, nfc, nact, _ = SPECS[label]
    s = M.build_ints(builder(f), bs, nfc, nact)
    n, no, e, g = s["nact"], s["nocc"], s["eps"], s["eri"]
    iajb = g[:no, no:, :no, no:]
    ibja = np.transpose(iajb, (0, 3, 2, 1))
    num = iajb * (2 * iajb - ibja)
    den = (e[no:, None] + e[None, no:])[None, :, None, :] - (
        e[:no, None] + e[None, :no]
    )[:, None, :, None]
    out = dict(num=num.ravel(), den=den.ravel(), homo=e[no - 1], lumo=e[no], eps=e)
    np.savez(path, **out)
    return out
