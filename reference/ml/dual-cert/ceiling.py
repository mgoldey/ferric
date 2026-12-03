"""The DQG ceiling: E_FCI - E_DQG per system / geometry from the cached reference labels (+ N2 own-optimiser)."""

import glob, numpy as np
from gen_labels import OUT

rows = {}
for f in sorted(glob.glob(f"{OUT}/*_lowdin_*.npz")):
    n = f.split("/")[-1].split("_")[0]
    d = np.load(f)
    rows.setdefault(n, []).append(
        (
            float(d["x"]),
            float(d["e_fci"]),
            float(d["e_dqg"]),
            float(d["e_dual"]),
            float(d["e_p"]),
        )
    )
print(
    "system  x(A)    E_FCI          E_DQG(SDP)     gap(mEh)  P-only gap (mEh)   [dual at solver Y*: E_DQG - dual (mEh)]"
)
for n, r in rows.items():
    r.sort()
    for x, ef, ed, du, ep in r:
        print(
            f"{n:5s} {x:6.3f} {ef:14.8f} {ed:14.8f} {1e3 * (ef - ed):9.3f} {1e3 * (ef - ep):14.1f}   {1e3 * (ed - du):8.4f}"
        )
for f in sorted(glob.glob(f"{OUT}/bigopt_*.npz")):
    d = np.load(f)
    print(
        f"{f.split('/')[-1]}: E_FCI {float(d['e_fci']):.8f}  own-optimiser bound {float(d['bound']):.8f}  E_FCI - bound = {1e3 * (float(d['e_fci']) - float(d['bound'])):.3f} mEh (upper limit on the DQG gap)"
    )
