"""Build and cache the reference densities, exact erf energies (and jkfit where it fits)."""
import sys
import time

from family import Case

for name in sys.argv[1:]:
    t = time.perf_counter()
    jk = not name.startswith("alkane") or name in ("alkane_4", "alkane_8")
    c = Case(name, jkfit=jk)
    ejk = "" if c.e_jk is None else f" jkfit-exact {(c.e_jk - c.e_exact) * 1e6:.4f} uEh"
    print(f"{name}: E_exact={c.e_exact:.10f} (link_k {c.t_exact:.1f}s){ejk} [{time.perf_counter()-t:.0f}s]", flush=True)
