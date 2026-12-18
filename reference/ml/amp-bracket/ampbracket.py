"""Hylleraas readout and two-sided bracket for closed-shell MP2 doubles amplitudes.

Amplitudes t[i,j,a,b] (spatial, pair-symmetric), occupied orbitals LOCALIZED
(Boys), virtuals canonical.  Conventions (all derived in README.md):

    F t   = ev_a t + ev_b t - foo_ki t_kjab - foo_kj t_ikab      (SPD, spectrum = canonical gaps)
    <x,y> = sum x_ijab (2 y_ijab - y_ijba)                        (M-metric, SPD, commutes with F)
    R[t]  = g + F t           g_ijab = (ia|jb)
    J[t]  = <t,F t> + 2 <g,t>     (Hylleraas; min = E2 at F t = -g)
    J - E2 = <R, F^-1 R>      =>   J - <R,R>/Dmin <= E2 <= J
"""

from __future__ import annotations

import numpy as np

import ferric
from ferric.mo import Reference, ThreeIndex

EXACT_JK = {"df_j_aux": "exact", "df_k_aux": "exact"}
TIGHT = {"energy_conv": 1e-11, "density_conv": 1e-9}
BASIS, AUX = "cc-pvdz", "cc-pvdz-ri"
CORE_CUT = (
    -5.0
)  # Eh: separates 1s cores (C -11, O -20) from valence in cc-pVDZ organics


def mdot(x, y):
    """M-metric inner product <x,y> = sum x (2y - y^T_ab); symmetric, positive definite."""
    return float(np.einsum("ijab,ijab->", x, 2.0 * y - y.transpose(0, 1, 3, 2)))


def fop(t, foo, ev):
    """F t (positive-definite zeroth-order operator, -D in canonical orbitals)."""
    r = t * (ev[:, None] + ev[None, :])[None, None]
    r -= np.einsum("ki,kjab->ijab", foo, t, optimize=True)
    r -= np.einsum("kj,ikab->ijab", foo, t, optimize=True)
    return r


def foff_couple(t, foo):
    """sum_{k!=i} f_ki t_kjab + sum_{k!=j} f_kj t_ikab  (so F t = P t - couple(t))."""
    fo = foo - np.diag(np.diag(foo))
    return np.einsum("ki,kjab->ijab", fo, t, optimize=True) + np.einsum(
        "kj,ikab->ijab", fo, t, optimize=True
    )


def pdiag(foo, ev):
    """Diagonal of F in the localized basis: ev_a + ev_b - f_ii - f_jj (>0)."""
    d = np.diag(foo)
    return (ev[:, None] + ev[None, :])[None, None] - (d[:, None] + d[None, :])[
        :, :, None, None
    ]


def hylleraas(t, g, foo, ev):
    """Return J, R, <R,R>_M for amplitudes t."""
    ft = fop(t, foo, ev)
    r = g + ft
    return mdot(t, ft) + 2.0 * mdot(g, t), r


def energy(g, t):
    return mdot(g, t)


class System:
    """All quantities of one geometry needed by the readout (localized occ, canonical virt)."""

    def __init__(self, elems, coords_ang, with_rimp2=True):
        mol = ferric.Molecule.from_arrays(elems, coords_ang)
        bs = ferric.BasisSet.bundled(BASIS)
        aux = ferric.BasisSet.bundled(AUX)
        ints = ferric.AoIntegrals(mol, bs)
        scf = ferric.run_rhf(mol, bs, **EXACT_JK, **TIGHT)
        ref = Reference.from_result(scf, ints)
        o = ref.nocc
        # core and valence occupied are localized separately (core-valence Fock coupling ~1 Eh
        # would otherwise be created by mixing a 1s into the valence set)
        core = ref.e_occ < CORE_CUT
        parts, cens, ok = [], [], True
        for sel in (core, ~core):
            if sel.any():
                lc = ferric.boys_localize(mol, bs, ref.c_occ[:, sel], 500)
                parts.append(lc.c_loc())
                cens.append(np.asarray(lc.centers()))
                ok &= bool(lc.converged)
        cl = np.hstack(parts)
        centers = np.vstack(cens)
        self.n_core = int(core.sum())
        s = ints.overlap()
        u = ref.c_occ.T @ s @ cl  # (can, loc)
        self.localized_converged = ok
        self.u_orth = float(np.abs(u.T @ u - np.eye(o)).max())
        self.foo = u.T @ np.diag(ref.e_occ) @ u
        self.ev = ref.e_vir.copy()
        self.e_occ = ref.e_occ.copy()
        refl = Reference(np.hstack([cl, ref.c_vir]), ref.mo_energy, o)
        f3 = ThreeIndex.density_fitted(ints, aux, refl)
        self.g = np.ascontiguousarray(
            f3.ovov().transpose(0, 2, 1, 3)
        )  # (ia|jb)->[i,j,a,b]
        self.centers = centers
        self.no, self.nv = o, ref.nvir
        self.dmin = 2.0 * (self.ev.min() - self.e_occ.max())  # smallest eigenvalue of F
        self.e_scf = scf.energy
        self.e_rimp2 = None
        if with_rimp2:
            r = ferric.run_rimp2(
                mol,
                bs,
                aux,
                frozen_core=0,
                scf_energy_conv=1e-11,
                scf_density_conv=1e-9,
            )
            self.e_rimp2 = r.mp2_corr

    # exact amplitudes: rotate to the semicanonical basis, divide, rotate back (O(o^3 v^2) extra)
    def exact_amplitudes(self):
        w, v = np.linalg.eigh(self.foo)  # foo = v diag(w) v^T ; w = canonical e_occ
        gt = np.einsum("ip,jq,ijab->pqab", v, v, self.g, optimize=True)
        d = (w[:, None] + w[None, :])[:, :, None, None] - (
            self.ev[:, None] + self.ev[None, :]
        )[None, None]
        tt = gt / d
        return np.einsum("ip,jq,pqab->ijab", v, v, tt, optimize=True)

    def pdiag(self):
        return pdiag(self.foo, self.ev)

    def t1(self):
        return -self.g / self.pdiag()

    def jacobi_basis(self, k=3):
        """B0 = t1; B_m = P^-1 couple(B_{m-1})  (Jacobi series: t = sum_m B_m)."""
        p = self.pdiag()
        b = [-self.g / p]
        for _ in range(k - 1):
            b.append(foff_couple(b[-1], self.foo) / p)
        return b

    def jr(self, t):
        return hylleraas(t, self.g, self.foo, self.ev)

    def bracket(self, t):
        j, r = self.jr(t)
        rr = mdot(r, r)
        return j, j - rr / self.dmin, r
