import numpy as np, lib, local

d = np.load("/home/user/ferric-ml/ms-downfold/data_k2/tr0.npz")
from geoms import h2o
from exp_gate1 import system

S = system(h2o(0.88, 100), "cc-pvdz")
Ef = lib.ccsd_so(S["f"], S["v"], S["no"]) + S["e0"]
for tag in ["bare", "eff"]:
    hs, v = local.spin_expand(d[f"h_{tag}"], d[f"G_{tag}"])
    C0 = np.hstack([d["Cocc"], np.zeros((14, 0))])
    # guess: occupied from canonical HF in local basis, complete with eig of h
    E, e0 = local.solve_plain(float(d[f"c_{tag}"]), hs, v, 10, C0=None)
    print(tag, "E=", E, "E-Efull(mEh)=", 1e3 * (E - Ef), "reference e0", e0)
