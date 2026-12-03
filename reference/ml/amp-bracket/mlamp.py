"""Pair-local ridge model for MP2 amplitudes in localized-occupied / canonical-virtual orbitals.

Prediction  t_ij = sum_m s_m(ij) B_m,ij,  s_m(ij) = 1 + phi_ij . theta_m,
B_m = Jacobi series of the semicanonical first-order guess (B_0 = t1 = -g/P, B_m = P^-1 couple(B_{m-1})).
`nb` = number of basis amplitudes: nb=1 is the pure "correction factor on t1" model (pair descriptors only);
nb=3 lets the model also weight the first two Jacobi corrections.  Training minimises the P-weighted
M-norm of the amplitude error, which is the diagonal part of the exact functional error <d,F d>_M.
"""

from __future__ import annotations

import numpy as np

from ampbracket import System, foff_couple, mdot, pdiag


class Geo:
    """Light container built from a cached npz (no ferric needed)."""

    def __init__(self, d):
        self.g = d["g"]
        self.foo = d["foo"]
        self.ev = d["ev"]
        self.e_occ = d["e_occ"]
        self.centers = d["centers"]
        self.e_rimp2 = float(d["e_rimp2"])
        self.dmin = float(d["dmin"])
        self.mol = str(d["mol"])
        self.split = str(d["split"])
        self.no, self.nv = self.g.shape[0], self.g.shape[2]
        self.xyz = d["xyz"]

    exact_amplitudes = System.exact_amplitudes
    pdiag = System.pdiag
    t1 = System.t1
    jacobi_basis = System.jacobi_basis
    jr = System.jr
    bracket = System.bracket


def mop(x):
    return 2.0 * x - x.transpose(0, 1, 3, 2)


def descriptors(S, bas, with_b1=True):
    """Pair descriptors d[i,j,:], all symmetric in i<->j, O(1) scale, no orbital-label dependence."""
    o = S.no
    foo = S.foo
    c = S.centers
    r = np.linalg.norm(c[:, None] - c[None], axis=-1)
    fd = np.diag(foo)
    foff = np.abs(foo - np.diag(fd))
    load = foff.sum(1)
    eye = np.eye(o)
    p = pdiag(foo, S.ev)
    pm = p.mean(axis=(2, 3))
    cols = [
        r / 4.0,
        np.exp(-r / 2.0),
        foff / 0.2,
        (fd[:, None] + fd[None, :]) / -1.5,
        eye,
        (load[:, None] + load[None, :]) / 1.0,
        pm / 2.0,
    ]
    if with_b1:
        b0, b1 = bas[0], bas[1]
        n0 = np.einsum("ijab,ijab->ij", b0, b0) + 1e-30
        n1 = np.einsum("ijab,ijab->ij", b1, b1)
        cols.append(np.sqrt(n1 / n0) * 5.0)
        cols.append(np.log(np.sqrt(n0) + 1e-12) / 5.0 + 1.0)
    return np.stack(cols, -1)


def features(d):
    """Quadratic feature map of the descriptors (plus constant), symmetric in i<->j."""
    n = d.shape[-1]
    out = [np.ones(d.shape[:-1] + (1,)), d]
    iu = np.triu_indices(n)
    out.append(d[..., iu[0]] * d[..., iu[1]])
    return np.concatenate(out, -1)


def prep(S, nb):
    bas = S.jacobi_basis(max(nb, 2))
    d = descriptors(S, bas, with_b1=(nb > 1))
    return bas[:nb], features(d)


def accumulate(S, nb, A, b):
    """Add one geometry's normal-equation contributions (A, b) to the running sums."""
    bas, phi = prep(S, nb)
    te = S.exact_amplitudes()
    p = S.pdiag()
    r = te - sum(bas)
    nf = phi.shape[-1]
    Mb = [mop(x) * p for x in bas]
    Q = np.empty((nb, nb) + phi.shape[:2])
    for m in range(nb):
        for k in range(m, nb):
            Q[m, k] = Q[k, m] = np.einsum("ijab,ijab->ij", bas[m], Mb[k])
    h = np.stack(
        [np.einsum("ijab,ijab->ij", Mb[m], r) for m in range(nb)]
    )  # <B_m,P M r>
    for m in range(nb):
        for k in range(nb):
            A[m * nf : (m + 1) * nf, k * nf : (k + 1) * nf] += np.einsum(
                "ijf,ijg,ij->fg", phi, phi, Q[m, k]
            )
        b[m * nf : (m + 1) * nf] += np.einsum("ijf,ij->f", phi, h[m])


def solve(A, b, lam):
    sc = np.sqrt(np.diag(A)) + 1e-12
    As = A / sc[:, None] / sc[None]
    th = np.linalg.solve(As + lam * np.eye(len(b)) * np.trace(As) / len(b), b / sc) / sc
    return th


def predict(S, nb, theta):
    bas, phi = prep(S, nb)
    nf = phi.shape[-1]
    t = np.zeros_like(bas[0])
    for m in range(nb):
        s = 1.0 + phi @ theta[m * nf : (m + 1) * nf]
        t += s[:, :, None, None] * bas[m]
    return t
