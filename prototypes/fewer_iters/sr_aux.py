"""How crude can the cheap SR-exchange fit be? Response error of fitted K_erfc with
reduced auxiliary sets, relative to the TOTAL exact Fock response (as resp.py), and cost."""
import json, sys, time, tempfile
import numpy as np
import ferric
from fi import Sys, HERE, minao_guess

def sub(base, mol, lmax, cut=1e9):
    full = ferric.BasisSet.bundled(base)
    el = {}
    for z in sorted(set(mol.atomic_numbers())):
        sh = []
        for l, pure, ex, co in full.shells(z):
            keep = [(e, c) for e, c in zip(ex, co) if e <= cut]
            if l > lmax or not keep:
                continue
            sh.append({"function_type": "gto_spherical" if pure or l < 2 else "gto_cartesian",
                       "angular_momentum": [l], "exponents": [repr(e) for e, _ in keep],
                       "coefficients": [[repr(c) for _, c in keep]]})
        el[str(z)] = {"electron_shells": sh}
    fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"name": f"{base}-l{lmax}", "elements": el}, fh); fh.close()
    bs = ferric.BasisSet.from_bse_json(fh.name)
    import os; os.unlink(fh.name)
    return bs

name = sys.argv[1]
s = Sys(name)
d = np.load(HERE / f".cache/ref_{name}.npz")["d"]
g = minao_guess(s) - d
delta = 1e-3 * g / np.sqrt(np.mean(g ** 2))
tot = (s.j(d + delta) - s.j(d)) - 0.5 * s.c_lr * (s.k_lr(d + delta) - s.k_lr(d)) \
      - 0.5 * s.c_sr * (s.k_sr_exact(d + delta) - s.k_sr_exact(d)) + (s.vxc(d + delta)[1] - s.vxc(d)[1])
ref = -0.5 * s.c_sr * (s.k_sr_exact(d + delta) - s.k_sr_exact(d))
nt = np.linalg.norm(tot)
for base, lmax in [("def2-svp-rifit", 9), ("def2-svp-rifit", 1), ("def2-svp-rifit", 0)]:
    aux = sub(base, s.mol, lmax)
    t = time.perf_counter()
    r = -0.5 * s.c_sr * (s.k_fit(d + delta, "erfc", aux) - s.k_fit(d, "erfc", aux))
    dt = (time.perf_counter() - t) / 2
    print(f"{name} {base} l<={lmax} naux {s.ints.n_aux(aux)}: t {dt:.2f}s  rel err "
          f"{np.linalg.norm(r - ref) / nt:.2e}  (frozen {np.linalg.norm(ref) / nt:.2e})", flush=True)
