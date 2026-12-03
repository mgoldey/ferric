"""Numerical checks of the identities used in the write-up (H2O cc-pVDZ and (H2O)2):
(1) ring2: -(1/4pi) int Tr X(iw)^2 dw  == MP2 direct (Coulomb) energy, also for projected B;
(2) int_0^inf X(iw) dw == 2 pi sum_ia B_ia B_ia^T  (the NAF matrix): NAF = frequency-integrated PDEP operator;
(3) PDEP at w=0: x_k are the dielectric eigenvalues minus one; modes of run_pdep_rpa/response_modes."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

for name, atoms in (("h2o", WATER), ("water2", WATER_DIMER)):
    d = prepare(atoms, "cc-pvdz", tag=f"{name}_cc-pvdz")
    b = blocks(d)
    Bov, eo, ev = b["Bov"], b["eo"], b["ev"]
    naux = Bov.shape[0]
    c = RpaCache(Bov, eo, ev, n=64)
    U = leading_eigvecs(weighted_gram(Bov, eo, ev, 1))[1][:, : int(0.6 * naux)]
    Bp = np.tensordot(U.T, Bov.reshape(naux, -1), axes=1).reshape(
        U.shape[1], *Bov.shape[1:]
    )
    ed = mp2_parts(Bp, eo, ev)[0]
    print(
        name,
        "(1) ring2(P) - direct(P) =",
        c.ring2(U) - ed,
        " full:",
        c.ring2() - mp2_parts(Bov, eo, ev)[0],
    )
    S = sum(w * X for w, X in zip(c.wt, c.X))
    N = 2 * np.pi * weighted_gram(Bov, eo, ev, 0)
    print(
        name,
        "(2) |int X dw - 2pi*NAF|_max / |NAF|_max =",
        np.abs(S - N).max() / np.abs(N).max(),
    )
    wS, US = leading_eigvecs(S)
    wN, UN = leading_eigvecs(N)
    k = int(0.6 * naux)
    print(
        name,
        "    subspace overlap of leading",
        k,
        "vectors (min singular value):",
        np.linalg.svd(US[:, :k].T @ UN[:, :k], compute_uv=False).min(),
    )
