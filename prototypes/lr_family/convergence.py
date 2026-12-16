"""Goal 1: error vs EXACT erf exchange along the family's levels, with the jkfit and the
lr_grid recipe for comparison (fixed converged density)."""
import sys

import family
from family import JKFIT, ROOT, Case, family_basis

sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
from lr_basis import omega_basis  # noqa: E402

family.M_RULE = sys.argv[1]
print(f"M_RULE={family.M_RULE}")
for name in sys.argv[2:] or ["water", "hcl", "ch3br", "alkane_4"]:
    c = Case(name)
    zs = c.mol.atomic_numbers()
    print(f"{name}: jkfit ({c.njk}) {(c.e_jk - c.e_exact) * 1e6:.5f} uEh", flush=True)
    for lev in ["recipe", 1, 2, 3, 4]:
        aux = omega_basis(zs) if lev == "recipe" else family_basis(zs, lev)
        de, nf, t = c.err(aux)
        print(f"  {str(lev):>6}: {de:10.5f} uEh  naux {nf:5d}  frac {nf / c.njk:.2f}", flush=True)
