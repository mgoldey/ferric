"""Fitted LR exchange energy without the AO 3-index tensor: E = -sum_P sum_ij (B^P_ij)^2,
B from ints.df_mo_batches (erf metric, streamed over occupied rows). Same fit as df_jk's K
up to the metric factorization (regularized eigh here); checked against df_jk at C20.
Used where the packed (P|mn) tensor does not fit the 3 GB budget (C40)."""
import time

import numpy as np

from family import OMEGA


def occ_coeffs(ints, d: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """C_occ with D = 2 C C^T (closed shell; D must be idempotent in the S metric)."""
    s = np.asarray(ints.overlap())
    w, v = np.linalg.eigh(s)
    sh, sih = (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T
    o, u = np.linalg.eigh(sh @ d @ sh / 2)
    occ = o > 0.5
    assert np.all(np.abs(o[occ] - 1) < tol) and np.all(np.abs(o[~occ]) < tol), "D not idempotent"
    return sih @ u[:, occ]


def e_lr_dfmo(ints, aux, c: np.ndarray, max_gb: float = 2.5) -> tuple[float, float]:
    t = time.perf_counter()
    e = 0.0
    it = ints.df_mo_batches(aux, c, c, max_gb=max_gb, operator="erf", omega=OMEGA)
    for _, _, b in it:
        e -= float(np.einsum("pij,pij->", b, b))
    return e, time.perf_counter() - t
