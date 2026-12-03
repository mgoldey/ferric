"""Number of static dielectric modes with x_k = lambda_k - 1 >= tau, versus basis (does the count saturate while naux grows?)"""

import json
from lib import *
from exp1_mp2 import SYS

rows = []
for name, basis in (
    ("h2o", "cc-pvdz"),
    ("h2o", "cc-pvtz"),
    ("h2o", "cc-pvqz"),
    ("nh3", "cc-pvdz"),
    ("nh3", "cc-pvtz"),
    ("water2", "cc-pvdz"),
    ("water2", "cc-pvtz"),
):
    d = prepare(SYS[name], basis, tag=f"{name}_{basis}")
    b = blocks(d)
    w = leading_eigvecs(weighted_gram(b["Bov"], b["eo"], b["ev"], 1))[0] * 4.0
    rows.append(
        dict(
            system=name,
            basis=basis,
            naux=int(b["Bov"].shape[0]),
            **{f"n(x>={t:.0e})": int(np.sum(w >= t)) for t in (1e-2, 1e-3, 1e-4, 1e-5)},
            x_max=float(w[0]),
        )
    )
json.dump(rows, open("results/spectrum.json", "w"))
ks = [k for k in rows[0] if k.startswith("n(")]
print("| system | basis | naux | x_max | " + " | ".join(ks) + " |")
print("|---|---|---|---|" + "---|" * len(ks))
for r in rows:
    print(
        f"| {r['system']} | {r['basis']} | {r['naux']} | {r['x_max']:.2f} | "
        + " | ".join(str(r[k]) for k in ks)
        + " |"
    )
