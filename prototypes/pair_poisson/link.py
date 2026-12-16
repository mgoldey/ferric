"""Exact erf LinK reference (time and energy) at the full density, 2 threads.

`link_k(D, "erf", 0.3, 1e-11, screening="csb")`, the setting hpx timed (agrees with
`jk(thresh=1e-13)` to 1e-9 Eh). Writes .cache/link_<name>.json.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import common
import ferric
import systems


def main(name):
    mol, bs = systems.molecule(name), systems.basis()
    ints = ferric.AoIntegrals(mol, bs)
    D = common.density(name)
    t = time.perf_counter()
    K, st = ints.link_k(D, "erf", common.OMEGA, 1e-11, screening="csb")
    dt = time.perf_counter() - t
    E = -0.25 * float(np.sum(D * np.asarray(K)))
    out = dict(name=name, E=E, t_link=dt, quartets=int(st["quartets"]), threads=2,
               nao=int(ints.nao), rss_gb=common.rss())
    (common.CACHE / f"link_{name}.json").write_text(json.dumps(out))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
