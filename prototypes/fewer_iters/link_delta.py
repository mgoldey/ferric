"""Is LinK on the density CHANGE a cheap SR response? K_erfc(delta) by LinK + CSB with its
density-weighted screen at a loose absolute threshold; delta = 1e-3 x unit-rms
(D_minao - D_ref) (the first outer step's size) and 1e-5 x (a late step). Error relative
to the total exact Fock response (as resp.py); time vs one full exact LinK build."""
import sys, time
import numpy as np
from fi import Sys, HERE, minao_guess

name = sys.argv[1]
s = Sys(name)
d = np.load(HERE / f".cache/ref_{name}.npz")["d"]
g = minao_guess(s) - d
g /= np.sqrt(np.mean(g ** 2))
t = time.perf_counter(); s.k_sr_exact(d); tfull = time.perf_counter() - t
for scale in (1e-3, 1e-5):
    delta = scale * g
    tot = (s.j(d + delta) - s.j(d)) - 0.5 * s.c_lr * s.k_lr(delta) \
          - 0.5 * s.c_sr * s.k_sr_exact(delta) + (s.vxc(d + delta)[1] - s.vxc(d)[1])
    ref = -0.5 * s.c_sr * s.k_sr_exact(delta)
    nt = np.linalg.norm(tot)
    for th in (1e-7, 1e-8, 1e-9, 1e-10):
        t = time.perf_counter()
        k, st = s.ints.link_k(delta, operator="erfc", omega=s.omega, thresh=th, screening="csb")
        dt = time.perf_counter() - t
        r = -0.5 * s.c_sr * np.asarray(k)
        print(f"{name} |delta| rms {scale:.0e} max {np.abs(delta).max():.1e} thresh {th:.0e}: "
              f"{dt / tfull:.3f} of a full build, quartets {st['quartets']:.2e}, rel err "
              f"{np.linalg.norm(r - ref) / nt:.2e}", flush=True)
