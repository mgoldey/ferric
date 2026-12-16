"""Analytic plane-wave AO matrices M_k,μν = ⟨μ|e^{-ik·r}|ν⟩ for ferric's contracted basis.

Every AO is written as a combination of unnormalized primitive Cartesian Gaussians
    g_q(r) = (x-A_x)^i (y-A_y)^j (z-A_z)^k exp(-α|r-A|²),   χ_μ = Σ_q B[q,μ] g_q,
with B fitted per shell against `ferric.eval_ao_on_points` (so ferric's ordering, pure/Cartesian
choice and normalization are taken from ferric, not assumed); the fit residual is reported.

⟨g_q|e^{-ik·r}|g_q'⟩ factorizes per Cartesian direction. In 1D, completing the square moves
the Gaussian product centre to the complex point P' = P - ik/(2p):
    ∫ (x-A)^i (x-B)^j e^{-a(x-A)²-b(x-B)²} e^{-ikx} dx
        = e^{-μ(A-B)²} √(π/p) e^{-ikP - k²/4p} E_ij(P'-A, P'-B, p)
with E_ij the polynomial moments of the Gaussian (Obara–Saika with P → P').
M_0 = S is checked against `AoIntegrals.overlap()`.
"""

from __future__ import annotations

import numpy as np

import ferric


def _cart_powers(l):
    return [(l - a, a - b, b) for a in range(l + 1) for b in range(a + 1)]


def _dfact(n):
    return 1.0 if n <= 0 else n * _dfact(n - 2)


def prim_norm(alpha, l):
    """Normalization of x^l exp(-α r²)."""
    return np.sqrt((4 * alpha) ** l * (2 * alpha / np.pi) ** 1.5 / _dfact(2 * l - 1))


class PlaneWaveAO:
    def __init__(self, mol: ferric.Molecule, bs: ferric.BasisSet, fit_points: int = 600,
                 seed: int = 0):
        xyz = np.asarray(mol.coords_bohr())
        zs = list(mol.atomic_numbers())
        _, offs, nfun = ferric.shell_info(mol, bs)
        offs, nfun = np.asarray(offs), np.asarray(nfun)
        self.nao = int(offs[-1])  # offsets carry a terminal entry (= nao)
        rng = np.random.default_rng(seed)
        tcache: dict = {}
        ps_center, ps_alpha, ps_l = [], [], []  # primitive shells
        q_ps, q_pow, q_coef_rows = [], [], []   # primitive cartesians
        Brows = []
        ish = 0
        self.fit_resid = 0.0
        for ia, z in enumerate(zs):
            for js, (l, pure, exps, coefs) in enumerate(bs.shells(z)):
                off, nf = int(offs[ish]), int(nfun[ish])
                ish += 1
                exps, coefs = np.asarray(exps), np.asarray(coefs)
                cn = coefs * prim_norm(exps, l)
                pows = _cart_powers(l)
                key = (z, js)
                if key not in tcache:
                    # fit T (ncart x nf) on this atom: AO = Σ_c T[c,f] x^c R(r)
                    rad = 3.0 / np.sqrt(exps.min())
                    d = rng.normal(size=(fit_points, 3))
                    d *= (rng.uniform(0.05, 1, fit_points) * rad / np.linalg.norm(d, axis=1))[:, None]
                    pts = xyz[ia] + d
                    ao = np.asarray(ferric.eval_ao_on_points(mol, bs, pts))[:, off:off + nf]
                    r2 = (d**2).sum(1)
                    R = np.exp(-np.outer(r2, exps)) @ cn
                    X = np.stack([d[:, 0]**a * d[:, 1]**b * d[:, 2]**c * R for a, b, c in pows], 1)
                    T, *_ = np.linalg.lstsq(X, ao, rcond=None)
                    T[np.abs(T) < 1e-12] = 0.0
                    res = np.abs(X @ T - ao).max() / np.abs(ao).max()
                    self.fit_resid = max(self.fit_resid, res)
                    tcache[key] = T
                T = tcache[key]
                for a_, c_ in zip(exps, cn):
                    ips = len(ps_alpha)
                    ps_center.append(xyz[ia]); ps_alpha.append(a_); ps_l.append(l)
                    for ic, pw in enumerate(pows):
                        if not np.any(T[ic]):
                            continue
                        row = np.zeros(self.nao)
                        row[off:off + nf] = c_ * T[ic]
                        Brows.append(row)
                        q_ps.append(ips); q_pow.append(pw)
        self.B = np.array(Brows)                  # (nq, nao)
        self.ps_center = np.array(ps_center)
        self.ps_alpha = np.array(ps_alpha)
        self.q_ps = np.array(q_ps)
        self.q_pow = np.array(q_pow)              # (nq, 3)
        self.nq, self.nps = len(q_ps), len(ps_alpha)
        a, b = np.meshgrid(self.ps_alpha, self.ps_alpha, indexing="ij")
        p = (a + b).ravel()
        self.p = p
        self.inv2p = 1.0 / (2 * p)
        self.m4 = 3.0 / (4 * p * p)
        self.dims = []
        for d in range(3):
            A, Bc = np.meshgrid(self.ps_center[:, d], self.ps_center[:, d], indexing="ij")
            A, Bc = A.ravel(), Bc.ravel()
            P = (a.ravel() * A + b.ravel() * Bc) / p
            pre = np.exp(-a.ravel() * b.ravel() / p * (A - Bc) ** 2) * np.sqrt(np.pi / p)
            self.dims.append((P, P - A, P - Bc, pre))
        pair = self.q_ps[:, None] * self.nps + self.q_ps[None, :]
        self.gidx = [(pair * 9 + self.q_pow[:, None, d] * 3 + self.q_pow[None, :, d]).ravel()
                     for d in range(3)]
        self.lmax = int(self.q_pow.max())

    def _table(self, d, k):
        P, PA, PB, pre = self.dims[d]
        s = -0.5j * k / self.p
        a, b = PA + s, PB + s
        m2 = self.inv2p
        n = len(P)
        E = np.empty((n, 3, 3), complex)
        E[:, 0, 0] = 1
        E[:, 1, 0] = a
        E[:, 0, 1] = b
        if self.lmax >= 1:
            E[:, 1, 1] = a * b + m2
        if self.lmax >= 2:
            E[:, 2, 0] = a * a + m2
            E[:, 0, 2] = b * b + m2
            E[:, 2, 1] = a * a * b + (2 * a + b) * m2
            E[:, 1, 2] = a * b * b + (a + 2 * b) * m2
            E[:, 2, 2] = a * a * b * b + (a * a + 4 * a * b + b * b) * m2 + self.m4
        if self.lmax > 2:
            raise NotImplementedError("l > 2 per direction")
        if k == 0.0:
            ph = pre
        else:
            ph = pre * np.exp(-1j * k * P - k * k / (4 * self.p))
        E *= ph[:, None, None]
        return E.reshape(-1)

    def G(self, kvec) -> np.ndarray:
        """⟨g_q|e^{-ik·r}|g_q'⟩, (nq, nq) complex."""
        out = None
        for d in range(3):
            t = self._table(d, float(kvec[d]))[self.gidx[d]]
            out = t if out is None else out * t
        return out.reshape(self.nq, self.nq)

    def M(self, kvec) -> np.ndarray:
        g = self.G(kvec)
        return self.B.T @ g.real @ self.B + 1j * (self.B.T @ g.imag @ self.B)

    def _gathered(self, d, k):
        t = self._table(d, k)[self.gidx[d]]
        return np.ascontiguousarray(t.real), np.ascontiguousarray(t.imag)

    def zz_lattice(self, n: np.ndarray, Pc: float, Cq: np.ndarray, log=None) -> np.ndarray:
        """‖Cqᵀ G_G Cq‖² on lattice vectors G = 2πn/Pc. The 1D factors take only 2·nmax+1
        values per direction, so they are tabulated once (n >= 0; F(-n) = conj F(n))."""
        nmax = int(np.abs(n).max())
        dk = 2 * np.pi / Pc
        Fy = [self._gathered(1, dk * j) for j in range(nmax + 1)]
        Fz = [self._gathered(2, dk * j) for j in range(nmax + 1)]
        out = np.empty(len(n))
        nq = self.nq
        Gr, Gi = np.empty(nq * nq), np.empty(nq * nq)
        t1, t2 = np.empty(nq * nq), np.empty(nq * nq)
        order = np.lexsort((n[:, 2], n[:, 1], n[:, 0]))
        cur_x = cur_xy = None
        for cnt, idx in enumerate(order):
            nx, ny, nz = n[idx]
            if nx != cur_x:
                xr, xi = self._gathered(0, dk * nx)
                cur_x, cur_xy = nx, None
            if (nx, ny) != cur_xy:
                yr, yi = Fy[abs(ny)]
                yi = yi if ny >= 0 else -yi
                xyr = xr * yr - xi * yi
                xyi = xr * yi + xi * yr
                cur_xy = (nx, ny)
            zr, zi = Fz[abs(nz)]
            sgn = 1.0 if nz >= 0 else -1.0  # nz < 0: multiply by conj(F_z(|nz|))
            np.multiply(xyr, zr, out=Gr)
            np.multiply(xyi, zi, out=t1)
            if sgn > 0:
                Gr -= t1
            else:
                Gr += t1
            np.multiply(xyr, zi, out=Gi)
            np.multiply(xyi, zr, out=t2)
            if sgn > 0:
                Gi += t2
            else:
                Gi *= -1.0
                Gi += t2
            a = Gr.reshape(nq, nq) @ Cq
            b = Gi.reshape(nq, nq) @ Cq
            zr_ = Cq.T @ a
            zi_ = Cq.T @ b
            out[idx] = (zr_ * zr_).sum() + (zi_ * zi_).sum()
            if log and cnt % 1000 == 0:
                log(cnt)
        return out

    def zz(self, kvecs, Cq: np.ndarray, Cq_left: np.ndarray | None = None) -> np.ndarray:
        """‖Cqᵀ G_k Cq‖²_F for each k (Cq = B C', D = C' C'ᵀ)."""
        out = np.empty(len(kvecs))
        L = Cq if Cq_left is None else Cq_left
        for n, kv in enumerate(kvecs):
            g = self.G(kv)
            zr = L.T @ (g.real @ Cq)
            zi = L.T @ (g.imag @ Cq)
            out[n] = (zr * zr).sum() + (zi * zi).sum()
        return out


def factor_density(D: np.ndarray, nocc: int) -> np.ndarray:
    """C' with D = C' C'ᵀ (top nocc eigenpairs of the PSD, rank-nocc D)."""
    w, U = np.linalg.eigh(D)
    w, U = w[-nocc:], U[:, -nocc:]
    return U * np.sqrt(np.clip(w, 0, None))
