"""Is the divergence from LMO tails or from the basis' diffuse primitives?

For one valence LMO (and one core LMO) of C4: Taylor partial sums of (jj|erf|jj) up to
r12^(2N), for the full Boys LMO and for the LMO truncated to the AOs of its 1-2 bond atoms
(renormalized). Exact reference by ao2mo on the same coefficients.
"""
import math, sys
import numpy as np
from mpole import OMEGA, Moments, kernel_W_orders, load

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
mol, bs, ints, D, C, R = load(4)
S = ints.overlap()
M = Moments(mol, bs, 2 * N)
Ws = kernel_W_orders(N, OMEGA, M.mons)
PRE = 2 * OMEGA / math.sqrt(math.pi)
atoms = np.array(mol.coords_bohr())
nm = lambda d: (d + 1) * (d + 2) * (d + 3) // 6

def series(c, Rc):
    c = c[:, None] / math.sqrt(c @ S @ c)
    G = M.contract(c)
    a = M.shifted(G, 0, Rc, M.mons) @ c
    ex = float(np.asarray(ints.ao2mo(c, c, c, c, operator="erf", omega=OMEGA)).ravel()[0])
    terms = [PRE * float(a[: nm(2 * n), 0] @ W[: nm(2 * n), : nm(2 * n)] @ a[: nm(2 * n), 0])
             for n, W in enumerate(Ws)]
    return ex, terms

aoat = np.array(ints.ao_atoms())
for j, label in ((4, "valence C-C/C-H LMO"), (0, "core LMO")):
    d = np.linalg.norm(atoms - R[j], axis=1)
    for name, keep in (("full LMO", None), ("truncated to atoms <2.2 bohr", d < 2.2)):
        c = C[:, j].copy()
        if keep is not None:
            c[~keep[aoat]] = 0
        ex, t = series(c, R[j])
        ps = np.cumsum(t)
        print(f"{label}, {name}: exact {ex:.8f}")
        print("   n  term          partial-exact (uEh)")
        for n in range(N + 1):
            print(f"  {n:2d} {t[n]: .3e}  {(ps[n]-ex)*1e6: .3e}")
