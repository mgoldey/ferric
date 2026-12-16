"""Error vs exact erf K along candidate one-parameter families (tri rule: h_n = h1 * n^-p, L = 2 lmax - 2 + n)."""
import argparse

import family
from family import Case, make_basis

ap = argparse.ArgumentParser()
ap.add_argument("--mols", nargs="+", default=["water", "hcl", "ch3br", "alkane_4"])
ap.add_argument("--h1", type=float, nargs="+", default=[0.18])
ap.add_argument("--p", type=float, nargs="+", default=[0.5])
ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--m", default="0", help="M_RULE (0 = the first version scanned here)")
a = ap.parse_args()
family.DEPTH = "tri"
family.M_RULE = a.m
cases = [Case(m) for m in a.mols]
for h1 in a.h1:
    for p in a.p:
        for n in a.n:
            row = []
            for c in cases:
                de, nf, t = c.err(make_basis(c.mol.atomic_numbers(), h1 * n ** -p, 0, n - 2))
                row.append(f"{c.name}={de:9.4f}@{nf / c.njk:.2f}")
            print(f"h1={h1:<5} p={p:<4} n={n} " + " ".join(row), flush=True)
