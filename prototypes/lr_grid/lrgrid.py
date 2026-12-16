"""Long-range (erf) exchange on a coarse uniform grid.

The erf kernel factorizes in k-space:
    4 pi e^{-k^2/4w^2} / k^2 = [e^{-k^2/4b}]^2 * 4 pi e^{-k^2/4wr^2} / k^2,
    with 2/b + 1/wr^2 = 1/w^2.
So (ij|erf_w|ij) = (rho~_ij | erf_wr | rho~_ij), where rho~ = rho convolved with a
normalized Gaussian of exponent b. Smoothing a Gaussian product of exponent p
gives exponent q = p b / (p + b) <= b, so EVERY smoothed AO product (core ones
included) is band-limited by e^{-k^2/4b}; it is collocated ANALYTICALLY
(McMurchie-Davidson Hermite expansion; the smoothed Hermite Gaussian is a
Hermite Gaussian of exponent q) on a separable tensor grid, never sampled from
the raw product. The residual kernel erf(wr r)/r is smooth and is applied by a
Hockney zero-padded FFT convolution (isolated boundary conditions, exact for
the discrete sum). b = inf gives the PLAIN route: raw AO products sampled on the
grid with the full erf kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

import ferric


def cart_list(l):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def prim_norm(a, l):
    # normalization of x^l e^{-a r^2} (axis-type); the per-shell fit absorbs the rest
    return (2 * a / math.pi) ** 0.75 * (4 * a) ** (l / 2) / math.sqrt(
        float(np.prod(np.arange(2 * l - 1, 0, -2))) if l > 0 else 1.0
    )


@dataclass
class Shell:
    center: np.ndarray
    l: int
    exps: np.ndarray
    coefs: np.ndarray  # includes primitive normalization
    off: int
    nf: int
    S: np.ndarray  # (ncart, nf): AO = sum_c S[c,f] f_c


def cart_contracted(sh_l, exps, coefs, pts):
    """f_c(r) for each cartesian component, contracted (npts, ncart); pts relative."""
    r2 = (pts**2).sum(1)
    rad = (np.exp(-np.outer(r2, exps)) * coefs).sum(1)
    out = []
    for lx, ly, lz in cart_list(sh_l):
        out.append(pts[:, 0] ** lx * pts[:, 1] ** ly * pts[:, 2] ** lz * rad)
    return np.array(out).T


def build_shells(mol, bs):
    centers, offs, dims = ferric.shell_info(mol, bs)
    zs = mol.atomic_numbers()
    coords = np.array(mol.coords_bohr())
    shells = []
    # per (element, shell index in element) fit
    fits = {}
    si = 0
    rng = np.random.default_rng(0)
    for ia, z in enumerate(zs):
        for k, (l, pure, exps, coefs) in enumerate(bs.shells(z)):
            exps = np.array(exps)
            c = np.array(coefs) * np.array([prim_norm(a, l) for a in exps])
            c0 = np.array(centers[si])
            assert np.allclose(c0, coords[ia]), (c0, coords[ia])
            if (z, k) not in fits:
                pts = c0 + rng.normal(scale=0.7, size=(400, 3))
                ao = ferric.eval_ao_on_points(mol, bs, pts)[:, offs[si] : offs[si] + dims[si]]
                fc = cart_contracted(l, exps, c, pts - c0)
                S, *_ = np.linalg.lstsq(fc, ao, rcond=None)
                res = np.abs(fc @ S - ao).max() / np.abs(ao).max()
                assert res < 1e-10, (z, k, res)
                fits[(z, k)] = S
            shells.append(Shell(c0, l, exps, c, int(offs[si]), int(dims[si]), fits[(z, k)]))
            si += 1
    return shells


def hermite_E(la, lb, a, b, xa, xb):
    """E[i][j][t] 1D McMurchie-Davidson coefficients."""
    p = a + b
    mu = a * b / p
    xab = xa - xb
    xpa = -b / p * xab
    xpb = a / p * xab
    E = np.zeros((la + 1, lb + 1, la + lb + 2))
    E[0, 0, 0] = math.exp(-mu * xab * xab)
    for i in range(la + 1):
        for j in range(lb + 1):
            if i == 0 and j == 0:
                continue
            for t in range(i + j + 1):
                if i > 0:
                    v = xpa * E[i - 1, j, t] + (t + 1) * E[i - 1, j, t + 1]
                    if t > 0:
                        v += E[i - 1, j, t - 1] / (2 * p)
                else:
                    v = xpb * E[i, j - 1, t] + (t + 1) * E[i, j - 1, t + 1]
                    if t > 0:
                        v += E[i, j - 1, t - 1] / (2 * p)
                E[i, j, t] = v
    return E[:, :, : la + lb + 1]


def hermite_gauss(tmax, q, s, u):
    """s * q^{t/2} H_t(sqrt(q) u) e^{-q u^2}, t=0..tmax, shape (tmax+1, len(u))."""
    y = math.sqrt(q) * u
    g = s * np.exp(-q * u * u)
    H = [np.ones_like(u), 2 * y]
    for n in range(1, tmax):
        H.append(2 * y * H[n] - 2 * n * H[n - 1])
    return np.array([q ** (t / 2) * H[t] * g for t in range(tmax + 1)])


@dataclass
class Grid:
    origin: np.ndarray
    h: float
    n: tuple

    def axis(self, d, lo, hi):
        return self.origin[d] + self.h * np.arange(lo, hi)


def make_grid(coords, h, margin):
    lo = coords.min(0) - margin
    hi = coords.max(0) + margin
    n = tuple(int(math.ceil((hi[d] - lo[d]) / h)) + 1 for d in range(3))
    # centre the molecule
    origin = (lo + hi) / 2 - h * (np.array(n) - 1) / 2
    return Grid(origin, h, n)


def smoothed_params(p, beta):
    if math.isinf(beta):
        return p, 1.0
    return p * beta / (p + beta), math.sqrt(beta / (p + beta))


def collocate_pair(sa, sb, grid, beta, eps=1e-11):
    """Smoothed AO-pair block (nfa, nfb, nx, ny, nz) on a local box, or None."""
    ca, cb = cart_list(sa.l), cart_list(sb.l)
    R = sa.center - sb.center
    R2 = R @ R
    prims = []
    for a, da in zip(sa.exps, sa.coefs):
        for b, db in zip(sb.exps, sb.coefs):
            p = a + b
            pref = abs(da * db) * math.exp(-a * b / p * R2) * (math.pi / p) ** 1.5
            if pref < eps * 1e-2:
                continue
            q, s = smoothed_params(p, beta)
            rad = math.sqrt(max(math.log(pref / eps), 0.0) / q) + 1.5 * (sa.l + sb.l) / math.sqrt(q) * 0.5
            P = (a * sa.center + b * sb.center) / p
            prims.append((a, b, da * db, p, q, s, P, rad))
    if not prims:
        return None
    lo = np.full(3, 10**9)
    hi = np.full(3, -(10**9))
    for *_, P, rad in prims:
        lo = np.minimum(lo, np.ceil((P - rad - grid.origin) / grid.h).astype(int))
        hi = np.maximum(hi, np.floor((P + rad - grid.origin) / grid.h).astype(int) + 1)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(grid.n))
    if np.any(hi <= lo):
        return None
    axes = [grid.axis(d, lo[d], hi[d]) for d in range(3)]
    blk = np.zeros((len(ca), len(cb), hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
    L = sa.l + sb.l
    for a, b, dd, p, q, s, P, rad in prims:
        F = []
        for d in range(3):
            E = hermite_E(sa.l, sb.l, a, b, sa.center[d], sb.center[d])
            Lam = hermite_gauss(L, q, s, axes[d] - P[d])  # (L+1, n)
            F.append(np.einsum("ijt,tx->ijx", E, Lam))
        Fx = np.array([[F[0][i[0], j[0]] for j in cb] for i in ca])
        Fy = np.array([[F[1][i[1], j[1]] for j in cb] for i in ca])
        Fz = np.array([[F[2][i[2], j[2]] for j in cb] for i in ca])
        blk += dd * np.einsum("abx,aby,abz->abxyz", Fx, Fy, Fz, optimize=True)
    blk = np.einsum("cf,cdxyz,dg->fgxyz", sa.S, blk, sb.S, optimize=True)
    return (tuple(lo), tuple(hi), blk)


def collocate_all(shells, grid, beta, eps=1e-11):
    blocks = []
    for A in range(len(shells)):
        for B in range(A + 1):
            r = collocate_pair(shells[A], shells[B], grid, beta, eps)
            if r is not None:
                blocks.append((A, B) + r)
    return blocks


class Hockney:
    """Isolated convolution with erf(wr r)/r on a grid via 2x zero padding."""

    def __init__(self, grid, wr):
        self.n = grid.n
        self.h = grid.h
        N = [2 * n for n in grid.n]
        ax = [self.h * np.minimum(np.arange(m), m - np.arange(m)) for m in N]
        X, Y, Z = np.meshgrid(*ax, indexing="ij", sparse=True)
        r = np.sqrt(X**2 + Y**2 + Z**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(r > 0, erf(wr * r) / r, 2 * wr / math.sqrt(math.pi))
        self.N = N
        self.kh = np.fft.rfftn(k) * self.h**3

    def potential(self, rho):
        """rho (..., nx, ny, nz) -> V = sum_g' K(g-g') rho(g') h^3, same shape."""
        f = np.fft.rfftn(rho, s=self.N, axes=(-3, -2, -1))
        v = np.fft.irfftn(f * self.kh, s=self.N, axes=(-3, -2, -1))
        nx, ny, nz = self.n
        return v[..., :nx, :ny, :nz]


def half_transformed(blocks, shells, C, grid, nao):
    """R[i, mu, g] = sum_nu C[nu,i] rho~_{mu nu}(g)."""
    nocc = C.shape[1]
    R = np.zeros((nocc, nao) + tuple(grid.n))
    for A, B, lo, hi, blk in blocks:
        sa, sb = shells[A], shells[B]
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        Ca = C[sa.off : sa.off + sa.nf]
        Cb = C[sb.off : sb.off + sb.nf]
        R[(slice(None), slice(sa.off, sa.off + sa.nf)) + sl] += np.einsum(
            "abxyz,bi->iaxyz", blk, Cb, optimize=True
        )
        if A != B:
            R[(slice(None), slice(sb.off, sb.off + sb.nf)) + sl] += np.einsum(
                "abxyz,ai->ibxyz", blk, Ca, optimize=True
            )
    return R


def kernel_split(omega, beta):
    """Residual kernel exponent wr for smoothing exponent beta (inf = no smoothing)."""
    if math.isinf(beta):
        return omega
    inv = 1 / omega**2 - 2 / beta
    assert inv > 0, "beta must exceed 2 omega^2"
    return 1 / math.sqrt(inv)


def optimal_beta(omega):
    """Minimize beta + wr^2 (the bandwidth of the trapezoid integrand)."""
    c = 1 / omega**2
    a = (1 + math.sqrt(2)) / c
    return math.sqrt(2) * a


def occupied_from_density(D, S, nocc):
    w, U = np.linalg.eigh(S)
    Sh = U @ np.diag(np.sqrt(w)) @ U.T
    Sih = U @ np.diag(1 / np.sqrt(w)) @ U.T
    e, V = np.linalg.eigh(Sh @ D @ Sh / 2)
    idx = np.argsort(-e)[:nocc]
    return Sih @ V[:, idx], e[idx]
