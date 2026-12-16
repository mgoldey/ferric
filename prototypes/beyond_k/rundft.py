"""One ferric.run_dft with FERRIC_TIMING=1 (phase table on stderr) and peak RSS.
usage: rundft.py N FUNCTIONAL BUDGET_GB [extra k=v ...]"""
import resource, sys, time
from pathlib import Path
import ferric
n, xc, budget = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
kw = dict(a.split("=", 1) for a in sys.argv[4:])
mol = ferric.Molecule.from_xyz(str(Path("/home/user/ferric/testdata/molecules") / f"alkane_{n}.xyz"))
bs = ferric.BasisSet.bundled("def2-svp")
t = time.perf_counter()
r = ferric.run_dft(mol, bs, xc, memory_budget_gb=budget, **kw)
print(f"RESULT C{n} {xc} {kw} nbf={bs.n_functions(mol)} iters={r.iterations} E={r.energy:.10f} "
      f"wall={time.perf_counter()-t:.2f}s peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB", flush=True)
import numpy as np
np.save(f"/home/user/ferric/prototypes/beyond_k/.cache/D_{xc}_c{n}.npy", np.asarray(r.density()))
