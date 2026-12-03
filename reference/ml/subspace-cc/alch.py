"""Alchemical N2 -> CO: nuclear charges (7-l, 7+l) on the N2 centres, N 6-31G basis on BOTH centres,
fixed geometry, 14 electrons, own RHF + frozen core.  Only the nuclear-attraction operator changes
with l (h(l) = T - (7-l)/7 V_A - (7+l)/7 V_B  [nuclear() is already negative: h = T + ...]), so integrals are affine in l.
"""

import numpy as np
from ferric import Molecule, BasisSet, AoIntegrals
from lcc import Ham, spin_orbital


def nuc_parts(r):
    """V_A, V_B (per N nucleus, Z=7) via ghost atoms, T, S, AO eri."""
    xyz = np.array([[0, 0, 0], [0, 0, r]], float)
    bs = BasisSet.bundled("6-31g")
    mk = lambda ghost: Molecule.from_arrays(
        ["N", "N"], xyz, units="angstrom", ghost=ghost, charge=(1 if any(ghost) else 0)
    )
    iA = AoIntegrals(mk([False, True]), bs)
    iB = AoIntegrals(mk([True, False]), bs)
    i0 = AoIntegrals(mk([False, False]), bs)
    VA, VB = np.asarray(iA.nuclear()), np.asarray(iB.nuclear())
    V0 = np.asarray(i0.nuclear())
    assert np.abs(VA + VB - V0).max() < 1e-10
    return dict(
        VA=VA,
        VB=VB,
        T=np.asarray(i0.kinetic()),
        S=np.asarray(i0.overlap()),
        eri=np.asarray(i0.eri()),
        r=r,
    )


def rhf(h, S, eri, nocc, maxit=200):
    n = h.shape[0]
    s, U = np.linalg.eigh(S)
    X = U @ np.diag(s**-0.5) @ U.T
    e, C = np.linalg.eigh(X.T @ h @ X)
    C = X @ C
    Pm = None
    errs, fs = [], []
    for it in range(maxit):
        D = C[:, :nocc] @ C[:, :nocc].T
        J = np.einsum("pqrs,rs->pq", eri, D)
        K = np.einsum("prqs,rs->pq", eri, D)
        F = h + 2 * J - K
        E = np.sum(D * (h + F))
        err = X.T @ (F @ D @ S - S @ D @ F) @ X
        errs.append(err.ravel())
        fs.append(F.copy())
        if len(fs) > 8:
            errs.pop(0)
            fs.pop(0)
        if np.abs(err).max() < 1e-10:
            break
        m = len(fs)
        B = -np.ones((m + 1, m + 1))
        B[m, m] = 0
        for i in range(m):
            for j in range(m):
                B[i, j] = errs[i] @ errs[j]
        rhs = np.zeros(m + 1)
        rhs[m] = -1
        try:
            c = np.linalg.solve(B, rhs)[:m]
            Fd = sum(ci * fi for ci, fi in zip(c, fs))
        except np.linalg.LinAlgError:
            Fd = F
        e, C = np.linalg.eigh(X.T @ Fd @ X)
        C = X @ C
    return E, e, C, it


class AlchProblem:
    def __init__(self, parts, lam, nfc=2, nocc_tot=7):
        h = parts["T"] + (7 - lam) / 7 * parts["VA"] + (7 + lam) / 7 * parts["VB"]
        S, eri = parts["S"], parts["eri"]
        E, eps, C, it = rhf(h, S, eri, nocc_tot)
        Cc = C[:, :nfc]
        Dc = Cc @ Cc.T
        J = np.einsum("pqrs,rs->pq", eri, Dc)
        K = np.einsum("prqs,rs->pq", eri, Dc)
        heff = h + 2 * J - K
        Ca = C[:, nfc:]
        self.C, self.S = Ca, S
        self.h = Ca.T @ heff @ Ca
        self.eri = np.einsum(
            "pqrs,pi,qj,rk,sl->ijkl", eri, Ca, Ca, Ca, Ca, optimize=True
        )
        self.nocc, self.nact = nocc_tot - nfc, Ca.shape[1]
        self.eps = eps[nfc:]
        self.ehf_elec = E
        hso, d, no = spin_orbital(self.h, self.eri, self.nocc)
        self.H = Ham(hso, d, no)
        self.no, self.nv = no, self.H.nv
        self.scf_iters = it
