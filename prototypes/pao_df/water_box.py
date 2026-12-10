"""Water clusters at liquid density: n^3 molecules on a 3.10 A cubic lattice,
random orientations (fixed seed). Usage: water_box.py N OUT.xyz"""

import sys

import numpy as np

R_OH, ANG_HOH = 0.9572, np.deg2rad(104.52)


def rot(rng):
    q = rng.normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([
        [a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
        [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
        [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    rng = np.random.default_rng(0)
    h1 = R_OH * np.array([np.sin(ANG_HOH / 2), 0, np.cos(ANG_HOH / 2)])
    h2 = R_OH * np.array([-np.sin(ANG_HOH / 2), 0, np.cos(ANG_HOH / 2)])
    lines, placed = [], np.zeros((0, 3))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                o = 3.10 * np.array([i, j, k], float)
                best, best_d = None, -1.0
                for _ in range(200):  # rejection: keep intermolecular contacts >= 1.75 A
                    r = rot(rng)
                    mol = np.array([o, o + r @ h1, o + r @ h2])
                    dmin = np.linalg.norm(mol[:, None] - placed[None], axis=-1).min() if len(placed) else 9.0
                    if dmin > best_d:
                        best, best_d = mol, dmin
                    if dmin >= 1.75:
                        break
                placed = np.vstack([placed, best])
                for s, p in zip(("O", "H", "H"), best):
                    lines.append(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    with open(out, "w") as f:
        f.write(f"{len(lines)}\nwater cluster {n}^3 at liquid density\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
