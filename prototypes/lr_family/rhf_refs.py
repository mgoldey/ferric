"""RHF/def2-SVP densities (exact LinK J/K, no DF) for the density-type calibration of the C40 point."""
import sys
import time

import numpy as np

import ferric
from family import AO, CACHE, molecule

for name in sys.argv[1:]:
    f = CACHE / f"Drhf_{name}.npy"
    if f.exists():
        continue
    t = time.perf_counter()
    r = ferric.run_rhf(molecule(name), ferric.BasisSet.bundled(AO), k_builder="link", df_j_aux="",
                       df_k_aux="", memory_budget_gb=3.0)
    np.save(f, np.asarray(r.density()))
    print(f"RHF {name}: E={r.energy:.10f} {time.perf_counter() - t:.0f}s", flush=True)
