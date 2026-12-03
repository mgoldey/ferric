import numpy as np

W0 = [
    ("O", (0.0, 0.0, 0.117790)),
    ("H", (0.0, 0.755453, -0.471161)),
    ("H", (0.0, -0.755453, -0.471161)),
]


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array(
        [
            [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
        ]
    )


def water_cluster(n, seed=0):
    """n water monomers, random orientations, O-O in [2.7,3.1]A chain/cluster growth, no clashes (<1.6A between atoms of different molecules)."""
    rng = np.random.default_rng(seed)
    mono = np.array([p for _, p in W0])
    mols = []
    while len(mols) < n:
        R = rand_rot(rng)
        if not mols:
            c = np.zeros(3)
        else:
            base = mols[rng.integers(len(mols))][0]
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            c = base + u * rng.uniform(2.7, 3.0)
        X = mono @ R.T + c
        if all(
            np.linalg.norm(X[:, None] - m[None], axis=2).min() > 1.7 for m in mols
        ) and all(np.linalg.norm(c - m[0]) > 2.6 for m in mols):
            mols.append(X)
    els = []
    xyz = []
    for X in mols:
        for (e, _), p in zip(W0, X):
            els.append(e)
            xyz.append(p)
    return els, np.array(xyz)


def to_mol(els, xyz):
    import ferric

    return ferric.Molecule.from_arrays(els, xyz)
