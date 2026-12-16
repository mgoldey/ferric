"""Per-component cost of one Fock build at a converged-like density (MINAO guess D)."""
import sys, time, json, resource
import numpy as np
from fi import Sys, minao_guess

name = sys.argv[1]
s = Sys(name)
d = minao_guess(s)
print(name, "nao", s.nao, "naux", s.ints.n_aux(s.aux), "naux_lr", s.ints.n_aux(s.lr_aux), flush=True)
for f in (s.j, s.k_lr, s.k_sr_exact, s.k_sr_fit, lambda d: s.vxc(d), lambda d: s.vxc(d, True)):
    f(d)
for k, v in s.t.items():
    print(f"  {k:12s} {v:7.2f} s", flush=True)
print("  peak RSS GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
