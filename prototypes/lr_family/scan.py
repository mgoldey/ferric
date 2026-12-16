"""Scan the three knobs (h, c_U, dL) of the family at fixed density, error vs exact erf K."""
import argparse

from family import Case, make_basis

ap = argparse.ArgumentParser()
ap.add_argument("--mols", nargs="+", default=["water", "hcl", "ch3br", "alkane_4"])
ap.add_argument("--h", type=float, nargs="+", default=[0.18])
ap.add_argument("--cu", type=float, nargs="+", default=[1.0])
ap.add_argument("--top", default="half")
ap.add_argument("--depth", default="omega")
ap.add_argument("--dl", type=int, nargs="+", default=[-1])
a = ap.parse_args()
import family
family.DEPTH = a.depth
family.M_RULE = "0"
cases = [Case(m) for m in a.mols]
for h in a.h:
    for cu in a.cu:
        for dl in a.dl:
            row = []
            for c in cases:
                de, n, t = c.err(make_basis(c.mol.atomic_numbers(), h, cu, dl, top=a.top))
                row.append(f"{c.name}={de:9.4f}@{n / c.njk:.2f}")
            print(f"{a.depth} h={h:<6} cu={cu:<5} dl={dl:<3} " + " ".join(row), flush=True)
