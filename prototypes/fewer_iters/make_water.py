"""Water clusters at liquid density: the n lattice sites of a simple cubic lattice
(a = 3.104 A, 1 molecule per 29.9 A^3, i.e. 1.00 g/cm3) nearest the centre of a 4x4x4
block, each water randomly oriented (seed 0), orientations redrawn until no
intermolecular O..H < 1.6 A or H..H < 1.7 A."""
import sys
import numpy as np

A, ROH, THETA = 3.104, 0.9572, np.deg2rad(104.52)
MONO = np.array([[0, 0, 0],
                 [ROH * np.sin(THETA / 2), 0, ROH * np.cos(THETA / 2)],
                 [-ROH * np.sin(THETA / 2), 0, ROH * np.cos(THETA / 2)]])
MONO -= MONO.mean(0) * 0  # O at origin


def rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cluster(n, seed=0):
    sites = np.array([(i, j, k) for i in range(4) for j in range(4) for k in range(4)], float)
    d = np.linalg.norm(sites - 1.5, axis=1)
    order = np.lexsort((sites[:, 2], sites[:, 1], sites[:, 0], np.round(d, 6)))
    sites = sites[order[:n]] * A
    rng = np.random.default_rng(seed)
    mols = []
    for s in sites:
        for _ in range(10000):
            m = MONO @ rot(rng).T + s
            ok = all(np.min(np.linalg.norm(m[1:, None] - o[None, 1:], axis=2)) >= 1.7
                     and np.min(np.linalg.norm(m[[0]][:, None] - o[None, 1:], axis=2)) >= 1.6
                     and np.min(np.linalg.norm(m[1:, None] - o[None, [0]], axis=2)) >= 1.6
                     for o in mols)
            if ok:
                mols.append(m)
                break
        else:
            raise RuntimeError("no orientation")
    return mols


if __name__ == "__main__":
    n = int(sys.argv[1])
    mols = cluster(n)
    lines = [str(3 * n), f"water cluster n={n}, cubic lattice a={A} A (liquid density), seed 0"]
    for m in mols:
        for el, p in zip("OHH", m):
            lines.append(f"{el} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    open(f"geom/water_{n}.xyz", "w").write("\n".join(lines) + "\n")
    print(f"water_{n}: done")
