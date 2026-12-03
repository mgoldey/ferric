"""Shared helpers for the PDEP-truncation study (numpy over ferric SCF + DF integrals).

All aux-space objects live in the Coulomb-orthonormalised auxiliary basis
B^P_pq = sum_Q V^{-1/2}_PQ (Q|pq) (symmetric orthogonalisation), so a projector on the
fluctuation index is an ordinary orthogonal projector and PDEP mode u = V^{1/2} c.
"""

import os, hashlib, json
import numpy as np
import ferric
from ferric import Molecule, BasisSet, AoIntegrals, run_rhf

CACHE = os.environ.get("PDEP_CACHE", "/home/user/ferric-ml/pdep-trunc/cache")
os.makedirs(CACHE, exist_ok=True)
ANG = 1.0

# ----------------------------------------------------------------- geometries
WATER = [
    ("O", 0.0, 0.0, 0.1173),
    ("H", 0.0, 0.7572, -0.4692),
    ("H", 0.0, -0.7572, -0.4692),
]
# water dimer (S22 #2 geometry, Angstrom)
WATER_DIMER = [
    ("O", -1.551007, -0.114520, 0.0),
    ("H", -1.934259, 0.762503, 0.0),
    ("H", -0.599677, 0.040712, 0.0),
    ("O", 1.350625, 0.111469, 0.0),
    ("H", 1.680398, -0.373741, -0.758561),
    ("H", 1.680398, -0.373741, 0.758561),
]
NH3 = [
    ("N", 0.0, 0.0, 0.1128),
    ("H", 0.0, 0.9377, -0.2632),
    ("H", 0.8121, -0.4689, -0.2632),
    ("H", -0.8121, -0.4689, -0.2632),
]
HF = [("F", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.917)]
# HF dimer, linear-ish hydrogen-bonded (F-F 2.74 A, bent 120 deg at the acceptor), model geometry
HF_DIMER = [
    ("F", 0.0, 0.0, 0.0),
    ("H", 0.0, 0.0, 0.917),
    ("F", 0.0, 0.0, 2.74),
    ("H", 0.7940, 0.0, 3.1970),
]


def shift(atoms, d):
    return [(s, x + d[0], y + d[1], z + d[2]) for s, x, y, z in atoms]


def water_stack(n, dz=3.4):
    """n waters: dimer units (S22 geometry) stacked dz apart along z; odd n adds one monomer
    (the donor-side water of the dimer unit)."""
    atoms, k = [], 0
    while n >= 2:
        atoms += shift(WATER_DIMER, (0, 0, k * dz))
        n -= 2
        k += 1
    if n == 1:
        atoms += shift(WATER_DIMER[:3], (0, 0, k * dz))
    return atoms


def alkane(n):
    """all-trans CnH(2n+2), C-C 1.53, CCC 112 deg, C-H 1.09, idealised."""
    th = np.deg2rad(112.0)
    cc = 1.53
    ch = 1.09
    if n == 1:
        a = ch / np.sqrt(3)
        return [
            ("C", 0, 0, 0),
            ("H", a, a, a),
            ("H", a, -a, -a),
            ("H", -a, a, -a),
            ("H", -a, -a, a),
        ]
    C = []
    for i in range(n):
        x = i * cc * np.sin(th / 2)
        y = (cc * np.cos(th / 2) / 2) * (1 if i % 2 == 0 else -1)
        C.append(np.array([x, y, 0.0]))
    atoms = [("C",) + tuple(c) for c in C]
    for i, c in enumerate(C):
        sgn = (
            1 if i % 2 == 0 else -1
        )  # this carbon sits up (+y) -> H's point +y... mirror
        nb = [C[j] for j in (i - 1, i + 1) if 0 <= j < n]
        # two H out of plane: bisector pointing away from neighbours, +-z
        v = sum((c - b) / np.linalg.norm(c - b) for b in nb)
        if len(nb) == 1:  # terminal: add a third, in-plane-ish direction
            v = c - nb[0]
            v = v / np.linalg.norm(v)
        v = v / np.linalg.norm(v)
        perp = np.array([0.0, 0.0, 1.0])
        nH = 3 if len(nb) == 1 else 2
        half = np.deg2rad(109.5 / 2)
        if nH == 2:
            for s in (1, -1):
                d = v * np.cos(half) + s * perp * np.sin(half)
                atoms.append(("H",) + tuple(c + ch * d))
        else:
            # terminal CH3: v is C-C extension; build tetrahedral cone around v
            axis = v
            a = np.cross(axis, perp)
            a /= np.linalg.norm(a)
            b = np.cross(axis, a)
            cone = np.deg2rad(180 - 109.5)
            for k in range(3):
                phi = 2 * np.pi * k / 3 + np.pi / 2
                d = axis * np.cos(cone) + np.sin(cone) * (
                    np.cos(phi) * a + np.sin(phi) * b
                )
                atoms.append(("H",) + tuple(c + ch * d))
    return atoms


def xyz(atoms):
    return (
        f"{len(atoms)}\n\n"
        + "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in atoms)
        + "\n"
    )


# --------------------------------------------------------------------- SCF/DF
def prepare(atoms, basis="cc-pvdz", auxname=None, tag=None, need_mo_full=True):
    """RHF (all electrons) + orthonormalised DF tensor in the MO basis. Cached to npz."""
    auxname = auxname or (basis + "-ri")
    key = hashlib.md5(
        (xyz(atoms) + basis + auxname).encode(), usedforsecurity=False
    ).hexdigest()[:12]
    path = f"{CACHE}/{tag or 'sys'}_{key}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return {k: (z[k] if z[k].ndim else z[k].item()) for k in z.files}
    mol = Molecule.from_xyz_string(xyz(atoms))
    bs = BasisSet.bundled(basis)
    aux = BasisSet.bundled(auxname)
    r = run_rhf(mol, bs)
    C = r.mo_coefficients()
    e = r.orbital_energies()
    no = mol.nelec() // 2
    ao = AoIntegrals(mol, bs)
    E3 = ao.eri3(aux)
    V = ao.eri2(aux)
    w, U = np.linalg.eigh(V)
    Vmh = (U / np.sqrt(w)) @ U.T
    naux, nao = E3.shape[0], E3.shape[1]
    Bq = np.einsum("PQ,Qmn->Pmn", Vmh, E3, optimize=True)
    Bmo = (
        np.einsum("Pmn,mp,nq->Ppq", Bq, C, C, optimize=True)
        if False
        else np.tensordot(
            np.tensordot(Bq, C, axes=([2], [0])), C, axes=([1], [0])
        ).transpose(0, 2, 1)
    )
    d = dict(
        e=e,
        no=np.int64(no),
        Bmo=Bmo,
        Vh=(U * np.sqrt(w)) @ U.T,
        Vmh=Vmh,
        e_scf=r.energy,
        e_nuc=mol.nuclear_repulsion() if hasattr(mol, "nuclear_repulsion") else 0.0,
    )
    np.savez(path, **d)
    d["no"] = int(no)
    return d


def blocks(sysd):
    no = int(sysd["no"])
    B = sysd["Bmo"]
    e = sysd["e"]
    return dict(
        Bov=B[:, :no, no:], Boo=B[:, :no, :no], Bvv=B[:, no:, no:], eo=e[:no], ev=e[no:]
    )


# ---------------------------------------------------------------- bases (aux)
def eps_ia(eo, ev):
    return ev[None, :] - eo[:, None]


def weighted_gram(Bov, eo, ev, p):
    """sum_ia eps_ia^-p B_ia B_ia^T (naux x naux). p=0 -> NAF matrix; p=1 -> static PDEP
    dielectric operator X(0)/4; frequency integral of X(w) is proportional to p=0."""
    naux = Bov.shape[0]
    eps = eps_ia(eo, ev).ravel()
    B = Bov.reshape(naux, -1)
    return (B * eps ** (-float(p))) @ B.T


def X_omega(Bov, eo, ev, omega):
    """-v^1/2 chi0(i omega) v^1/2 in the orthonormal aux basis (closed shell, spin summed)."""
    naux = Bov.shape[0]
    eps = eps_ia(eo, ev).ravel()
    B = Bov.reshape(naux, -1)
    return (B * (4 * eps / (eps**2 + omega**2))) @ B.T


def leading_eigvecs(G):
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1]
    return w[o], U[:, o]


def frobenius_basis(Bmo):
    naux = Bmo.shape[0]
    Bf = Bmo.reshape(naux, -1)
    return leading_eigvecs(Bf @ Bf.T)


def union_basis(vec_list, m_each):
    """Union of the leading m_each[k] vectors of each basis, orthonormalised by SVD (rank-revealing,
    ordered by the singular value of the stacked columns)."""
    cols = np.hstack([v[:, :m] for v, m in zip(vec_list, m_each)])
    U, s, _ = np.linalg.svd(cols, full_matrices=False)
    return U[:, s > 1e-8], s[s > 1e-8]


# ------------------------------------------------------------------- energies
def mp2_parts(Bp, eo, ev):
    """(E_direct, E_exchange, E_total) of closed-shell MP2 from B'(M, o, v) (any aux basis)."""
    M, o, v = Bp.shape
    I = (Bp.reshape(M, o * v).T @ Bp.reshape(M, o * v)).reshape(o, v, o, v)  # (ia|jb)
    eps = eps_ia(eo, ev)
    den = eps[:, :, None, None] + eps[None, None, :, :]
    ed = -2.0 * np.sum(I * I / den)
    ex = np.sum(I * I.transpose(0, 3, 2, 1) / den)
    return ed, ex, ed + ex


def quadrature(n=48, scale=1.0):
    t, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (t + 1)
    w = 0.5 * w
    om = scale * t / (1 - t)
    wt = w * scale / (1 - t) ** 2
    return om, wt


class RpaCache:
    """X(i w_k) for a quadrature, so dRPA / ring-series energies of any projector are cheap."""

    def __init__(self, Bov, eo, ev, n=48, scale=1.0):
        self.om, self.wt = quadrature(n, scale)
        self.X = np.array([X_omega(Bov, eo, ev, w) for w in self.om])

    def rpa(self, U=None):
        tot = 0.0
        for X, w in zip(self.X, self.wt):
            Xm = X if U is None else U.T @ X @ U
            s, ld = np.linalg.slogdet(np.eye(len(Xm)) + Xm)
            tot += w * (ld - np.trace(Xm))
        return tot / (2 * np.pi)

    def ring2(self, U=None):
        """second-order ring term -(1/4 pi) int Tr X^2 (equals MP2 direct)."""
        tot = 0.0
        for X, w in zip(self.X, self.wt):
            Xm = X if U is None else U.T @ X @ U
            tot += w * np.sum(Xm * Xm)
        return -tot / (4 * np.pi)

    def rpa_scan(self, U, Ms):
        """RPA energy for each leading-M truncation of the orthonormal columns U."""
        out = np.zeros(len(Ms))
        Y = [U.T @ X @ U for X in self.X]
        for j, m in enumerate(Ms):
            tot = 0.0
            for Ym, w in zip(Y, self.wt):
                Xm = Ym[:m, :m]
                s, ld = np.linalg.slogdet(np.eye(m) + Xm)
                tot += w * (ld - np.trace(Xm))
            out[j] = tot / (2 * np.pi)
        return out
