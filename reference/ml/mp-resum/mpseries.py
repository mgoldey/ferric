"""Exact Moller-Plesset series from the determinant (FCI) space.

H(lam) = H0 + lam V with H0 = sum_p eps_p n_p (canonical RHF orbital energies, active space,
frozen core folded into the one-electron part) and V = H - H0.  Recursion (intermediate
normalisation, psi_0 = |HF>):
    E_n = <0|V|psi_{n-1}>,   (E0^(0) - H0) psi_n = V psi_{n-1} - sum_{k=1..n} E_k psi_{n-k}   (excited part)
Everything runs on Ms=0 strings with sparse single-excitation operators; no frozen-determinant
truncation, so E_n is the exact n-th order MPn energy (checked against the closed-form MP2).
"""

import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import ferric
from ferric import Molecule, BasisSet, AoIntegrals, run_rhf


def build_ints(mol, bs_name, nfc, nact=None):
    """Frozen-core RHF active-space integrals (h with core Fock folded in, (pq|rs)), eps, E_HF."""
    bs = BasisSet.bundled(bs_name)
    rh = run_rhf(mol, bs)
    C = np.asarray(rh.mo_coefficients())
    ints = AoIntegrals(mol, bs)
    nocc = ints.nelec // 2
    nmo = C.shape[1]
    nact = nmo - nfc if nact is None else nact
    hc = ints.hcore()
    Cc = C[:, :nfc]
    if nfc:
        J, K = ints.jk(Cc @ Cc.T)
        heff = hc + 2 * J - K
        ecore = ints.nuclear_repulsion() + np.einsum("pq,pq->", Cc @ Cc.T, hc + heff)
    else:
        heff, ecore = hc, ints.nuclear_repulsion()
    Ca = C[:, nfc : nfc + nact]
    h = Ca.T @ heff @ Ca
    eri = np.asarray(ints.ao2mo(Ca, Ca, Ca, Ca))
    eps = np.asarray(rh.orbital_energies())[nfc : nfc + nact]
    return dict(
        h=h,
        eri=eri,
        eps=eps,
        nocc=nocc - nfc,
        nact=nact,
        ecore=ecore,
        ehf=float(rh.total_energy),
        scf_ok=bool(rh.converged),
    )


class FCISpace:
    def __init__(self, h, eri, nocc):
        n = h.shape[0]
        self.n, self.nocc = n, nocc
        self.strings = [
            sum(1 << i for i in c) for c in itertools.combinations(range(n), nocc)
        ]
        self.idx = {s: i for i, s in enumerate(self.strings)}
        ns = len(self.strings)
        self.ns = ns
        rows = {}
        for p, q in itertools.product(range(n), repeat=2):
            rows[(p, q)] = ([], [], [])
        for s in self.strings:
            I = self.idx[s]
            for q in range(n):
                if not (s >> q) & 1:
                    continue
                s1 = s ^ (1 << q)
                sgn_q = -1 if bin(s & ((1 << q) - 1)).count("1") & 1 else 1
                for p in range(n):
                    if (s1 >> p) & 1:
                        continue
                    s2 = s1 | (1 << p)
                    sgn_p = -1 if bin(s1 & ((1 << p) - 1)).count("1") & 1 else 1
                    r = rows[(p, q)]
                    r[0].append(self.idx[s2])
                    r[1].append(I)
                    r[2].append(sgn_p * sgn_q)
        self.E = {
            pq: sp.csr_matrix((v[2], (v[0], v[1])), shape=(ns, ns), dtype=float)
            for pq, v in rows.items()
        }  # E_pq |I> = sum_J E[J,I] |J>
        self.ET = {pq: m.T.tocsr() for pq, m in self.E.items()}
        k = h - 0.5 * np.einsum("prrq->pq", eri)
        self.k = k
        self.g = eri
        self.pairs = list(itertools.product(range(n), repeat=2))
        occ = np.array([[(s >> p) & 1 for p in range(n)] for s in self.strings], float)
        self.occ = occ

    def shape(self):
        return (self.ns, self.ns)

    def hmul(self, C):
        n = self.n
        X = np.empty((n, n) + C.shape)
        for r, s in self.pairs:
            X[r, s] = self.E[(r, s)] @ C + (self.E[(r, s)] @ C.T).T
        Y = np.tensordot(
            self.g, X, axes=([2, 3], [0, 1])
        )  # Y[p,q] = sum_rs g_pqrs X_rs
        Y *= 0.5
        Y += self.k[:, :, None, None] * C[None, None]
        out = np.zeros_like(C)
        for p, q in self.pairs:
            out += self.E[(p, q)] @ Y[p, q] + (self.E[(p, q)] @ Y[p, q].T).T
        return out


def mp_series(sysd, nmax=20, fci=True):
    """Return dict(E=[E0..Enmax], efci_corr, psi1_t2max, ...) in the active space."""
    sp_ = FCISpace(sysd["h"], sysd["eri"], sysd["nocc"])
    n, no = sp_.n, sysd["nocc"]
    eps = sysd["eps"]
    h0 = sp_.occ @ eps  # alpha-string orbital-energy sum
    H0 = h0[:, None] + h0[None, :]
    i0 = sp_.idx[sum(1 << i for i in range(no))]
    E0 = H0[i0, i0]
    D = E0 - H0
    D[i0, i0] = 1.0
    hv = lambda C: sp_.hmul(C) - H0 * C
    psi = [np.zeros(sp_.shape())]
    psi[0][i0, i0] = 1.0
    Vpsi = []
    E = [E0]
    ehf_act = None
    for m in range(1, nmax + 1):
        Vp = hv(psi[m - 1])
        Vpsi.append(Vp)
        E.append(Vp[i0, i0])  # E_m = <0|V|psi_{m-1}>
        if m == 1:
            ehf_act = E0 + E[1]
        if m == nmax:
            break
        rhs = Vp.copy()
        for k in range(1, m + 1):
            rhs -= E[k] * psi[m - k]
        rhs[i0, i0] = 0.0
        p = rhs / D  # (E0 - H0) psi_m = rhs  -> psi_m = rhs / D  [sign: see below]
        psi.append(p)
    E = np.array(E)
    out = dict(E=E, ehf_act=ehf_act, i0=i0)
    # t2 amplitudes: first-order wavefunction coefficients of double excitations
    p1 = psi[1]
    out["psi1_norm2"] = float((p1**2).sum())
    out["psi1_max"] = float(np.abs(p1).max())
    if fci:
        Hop = spla.LinearOperator(
            (sp_.ns**2,) * 2,
            matvec=lambda v: sp_.hmul(v.reshape(sp_.shape())).ravel(),
            dtype=float,
        )
        v0 = np.zeros(sp_.shape())
        v0[i0, i0] = 1.0
        w, vec = spla.eigsh(
            Hop, k=1, which="SA", v0=v0.ravel(), tol=1e-11, ncv=min(40, sp_.ns**2 - 1)
        )
        out["efci_act"] = float(w[0])
        out["fci_overlap0"] = float(abs(vec[i0 * sp_.ns + i0, 0]))
        out["fci_corr"] = float(w[0] - ehf_act)
    out["ndet"] = sp_.ns**2
    return out
