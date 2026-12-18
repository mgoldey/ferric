"""Reference methods on the SAME active-space integrals the Jastrow ansatz sees:
CISD in the determinant space of the MO basis (CCSD comes from ferric.run_ccsd, see hsj_systems)."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from hsj_core import FCISpace


def cisd(s, level=2):
    n, na = s["n"], s["na"]
    sp = FCISpace(n, na, na)
    h, eri = s["h_mo"], s["eri_mo"]
    hf = (1 << na) - 1
    ea = np.array([na - bin(int(x) & hf).count("1") for x in sp.sa])
    mask = ((ea[:, None] + ea[None, :]) <= level).astype(float)
    sh = mask.shape
    op = LinearOperator(
        (mask.size,) * 2,
        dtype=float,
        matvec=lambda v: (mask * sp.sigma(h, eri, mask * v.reshape(sh))).reshape(-1),
    )
    v0 = np.zeros(sh)
    v0[0, 0] = 1
    w, v = eigsh(op, k=1, which="SA", v0=v0.reshape(-1), tol=1e-10)
    return float(w[0]) + s["ec"]
