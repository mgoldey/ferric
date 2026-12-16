"""Breadth: levels 1-2 of the family (and the lr_grid recipe) on more molecules, vs exact erf K."""
import sys

from family import ROOT, Case, family_basis

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

for name in sys.argv[1:]:
    c = Case(name)
    zs = c.mol.atomic_numbers()
    row = [f"jkfit {(c.e_jk - c.e_exact) * 1e6:.4f}"]
    for lev in ["recipe", 1, 2]:
        de, nf, _ = c.err(omega_basis(zs) if lev == "recipe" else family_basis(zs, lev))
        row.append(f"{lev}: {de:.4f}@{nf / c.njk:.2f}")
    print(f"{name:>17}  " + "  ".join(row), flush=True)
