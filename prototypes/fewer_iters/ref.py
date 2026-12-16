"""Tight reference (rms(dD) < 1e-9) from ferric's MINAO guess with the exact loop; the
iteration where ferric's gate (1e-6) first passed is the default-guess baseline."""
import json, sys, time, resource
import numpy as np
from fi import Sys, minao_guess, HERE
from scf2 import run

name = sys.argv[1]
s = Sys(name)
d0 = minao_guess(s)
r = run(s, d0, mode="exact", tight=1e-9, max_iter=80, verbose=True)
d = r["d"]
f, e = s.fock_exact(d)
(HERE / ".cache").mkdir(exist_ok=True)
np.savez(HERE / f".cache/ref_{name}.npz", d=d, f=f, e=e, d0=d0)
row = dict(name=name, nao=s.nao, natoms=s.mol.natoms(), e_ref=e, gate_iters=r["first_pass"],
           tight_iters=r["iters"], times=r["times"], n_exact=s.n["exact"],
           e_minao_guess=None, peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
json.dump(row, open(HERE / f"ref_{name}.json", "w"), indent=1)
print(json.dumps(row))
