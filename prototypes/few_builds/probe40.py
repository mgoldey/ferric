"""Peak memory and per-piece time of one C40 Fock build in the fb.System harness
(trimmed LR fit, no stored tensors) -- decides whether a C40 SCF fits 3 GB."""
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/home/user/ferric/prototypes/pao_df")
import ferric  # noqa: E402
from lr_aux import trimmed  # noqa: E402

from fb import System, minao_guess  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
t = time.perf_counter()
s = System(n, lr_aux=trimmed(mol, 1.0, 9)[0], stored=False)
print(f"C{n} nao {s.nao} setup {time.perf_counter()-t:.1f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)
d = minao_guess(s)
print(f"guess rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)
f, e = s.fock(d, np.zeros_like(d))
print(f"fock: J {s.stats['t_j']:.1f}s LR {s.stats['t_lr']:.1f}s XC {s.stats['t_xc']:.1f}s "
      f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)
np.save(f"/home/user/ferric/prototypes/few_builds/.cache/C{n}_minao.npy", d)
