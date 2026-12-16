"""few_builds' best schedule (L4>V: fitted K_erfc until rms dD<1e-4, one exact anchor
there, anchored dual level K_x(D_ref)+K_fit(D-D_ref), exact verification) on systems
few_builds did not run, using few_builds' scf.run unchanged.  python fb_best.py SYSTEM"""
import json
import sys as _s
import time

from fb import minao_guess
from scf import CheapK, run

import run as R

name = _s.argv[1]
lr_trim = "--lr-trim" in _s.argv
sysm = R.make(name, lr_trim)
tag = name + ("_lrtrim" if lr_trim else "")
d0 = minao_guess(sysm)
d_ref, e_ref, _ = R.reference(sysm, tag, d0, False)
t = time.perf_counter()
r = run(sysm, d0, cheap=CheapK(sysm, "fit"), loose=1e-4)
row = dict(system=tag, nao=sysm.nao, config="fb:L4>V(fit)", exact_sr=r["exact"],
           fock=r["fock"], iters=r["iters"], log=r["log"], verified=r["verified"],
           de_uEh=(r["energy"] - e_ref) * 1e6, wall=time.perf_counter() - t)
print(row, flush=True)
out = R.HERE / f"results_{tag}_fb.json"
out.write_text(json.dumps([row], indent=1))
