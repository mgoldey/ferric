"""Which part of the dressing carries the energy? e0' only / +f' / +v' (full), and stretched geometries.
usage: exp_ablate.py MOL BASIS k1,k2"""

import sys, json, numpy as np
import lib, downfold as df
from exp_gate1 import system, mp2
from geoms import GEOMS

mol, basis, ks = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
S = system(GEOMS[mol], basis)
e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
try:
    Ef = lib.ccsd_so(f, v, no)
except RuntimeError:
    print("full CCSD did not converge")
    sys.exit()
print(
    f"{mol}/{basis} E_HF={e0:.6f} full CCSD corr={Ef:.6f} MP2={mp2(f, v, no):.6f} eps_homo/lumo={S['eps'][no // 2 - 1]:.3f}/{S['eps'][no // 2]:.3f}",
    flush=True,
)
rows = []
for k in ks:
    nP = 2 * k
    n = no + nP
    Ep = lib.ccsd_so(f[:n, :n], v[:n, :n, :n, :n], no)
    base = Ep + mp2(f, v, no) - mp2(f, v, no, n)
    H = df.heff(e0, f, v, no, nP, nested=4)
    e0p, fp, vp = df.p_block(H, no, nP)
    fb, vb = f[:n, :n], v[:n, :n, :n, :n]
    out = dict(k=k, gap=Ef - Ep, dMP2_err=base - Ef)
    for name, (ff, vv) in dict(e0_only=(fb, vb), e0_f=(fp, vb), full=(fp, vp)).items():
        try:
            E = lib.ccsd_so(ff, vv, no) + e0p - e0
        except RuntimeError:
            E = np.nan
        out[name] = E - Ef
    print(
        f" k={k}: gap={1e3 * out['gap']:.1f} | err mEh: dMP2 {1e3 * out['dMP2_err']:+.2f} | H_eff e0 only {1e3 * out['e0_only']:+.2f} | e0+f {1e3 * out['e0_f']:+.2f} | e0+f+v {1e3 * out['full']:+.2f} | |df|={np.abs(fp - fb).max():.4f} |dv|={np.abs(vp - vb).max():.4f}",
        flush=True,
    )
    rows.append(out)
json.dump(rows, open(f"results_ablate_{mol}_{basis}.json", "w"), indent=1)
