"""Lever 1 in ferric's OWN solver: run_dft(wB97X, link SR + CSB) iterations from
its default MINAO guess vs from the stitched guesses (dm0=). No custom loop."""
import sys as _s

import numpy as np

import ferric
from experiment import converged
from fb import XC, System
from stitch import natural_density, stitch

n, m = int(_s.argv[1]), int(_s.argv[2])
sys, tsys = System(n), System(m)
td, _, tf, _ = converged(tsys, f"C{m}")
guesses = {
    "default (MINAO)": None,
    f"stitchD from C{m}": natural_density(sys, stitch(tsys.ints, td, sys.ints, tsys.mol, sys.mol)[0]),
    f"stitchF from C{m}": sys.aufbau(stitch(tsys.ints, tf, sys.ints, tsys.mol, sys.mol)[0])[0],
}
ref = None
for name, d0 in guesses.items():
    kw = {} if d0 is None else {"dm0": d0}
    r = ferric.run_dft(sys.mol, sys.bs, XC, rsh_sr_exchange="link", screening="csb", **kw)
    ref = r.energy if ref is None else ref
    print(f"C{n} {name:>18}: {r.iterations:2d} iterations, E {r.energy:.10f}, "
          f"dE {(r.energy - ref) * 1e6:+.3f} uEh", flush=True)
