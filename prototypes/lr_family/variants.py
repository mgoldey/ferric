"""Compare depth rules (extra shells per channel m = 0, 1, n) along levels: error vs exact, naux."""
import sys

import family
from family import Case, family_basis

mols = ["water", "hcl", "ch3br", "alkane_4", "alkane_8", "alkane_12"]
cases = [Case(m, jkfit=False) for m in mols]
for rule in sys.argv[1:]:
    family.M_RULE = rule
    for n in (1, 2, 3):
        row = []
        for c in cases:
            de, nf, _ = c.err(family_basis(c.mol.atomic_numbers(), n))
            row.append(f"{c.name}={de:8.4f}@{nf}")
        print(f"m={rule} n={n} " + " ".join(row), flush=True)
