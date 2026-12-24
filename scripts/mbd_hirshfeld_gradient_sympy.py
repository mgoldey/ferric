#!/usr/bin/env python3
"""Sympy/numpy checks of the Hirshfeld-volume part of the MBD nuclear gradient.

Theory: `book/src/25-dispersion/03-mbd.md#mbd-gradient-hirshfeld-volumes`.
Code: crates/ferric-scf/src/properties/hirshfeld_grid.rs
(hirshfeld_volume_gradient, hirshfeld_volume_density_derivative),
crates/ferric-dft/src/becke.rs (home_weight_grad), grid.rs (weight1_row) and crates/ferric-rpa/src/dispersion/mbd_scf.rs
(mbd_rsscs_impl, orthonormality_term, mbd_rsscs_for_scf).
The energy of the volume ratios is a pair model here: the rsSCS energy and its
backward pass are proved in scripts/mbd_coupled_dipole_sympy.py, and only
dE/dr_A and dE/dR_B|_r enter this part. Every check prints "FAIL [<name>]" when
it fails, and the script exits nonzero if any did.

Notation (atomic units). v_A = sum_g W_g w_A rho l_A^3, d_A = r_g - R_A,
l_A = |d_A|, w_A = p_A / sum_C p_C, p_A(l) the proatom; W_g is the radial and
angular weight times the Becke weight of the point's home atom, and the point
rides on that atom. c_A = (dE/dr_A)/v_A^free, phi = sum_A c_A w_A l_A^3.

  1  volume-point-terms (sympy): for three atoms with undefined proatoms p_C(l)
     and undefined basis functions chi_mu(x, y, z), and a NON-symmetric D, the
     derivative of phi rho at a fixed point with respect to R_B is the coded
     sum of the density, weight and radial terms, in every direction.
  2  density-derivative (sympy): d(sum_A c_A v_A)/dD_mn = sum_g W_g phi chi_m chi_n.
  3  nucleus-guard (numpy): on a point at a nucleus the Slater proatom has a
     cusp; the coded guard (zero weight term) equals the central difference.
  4  volume-gradient-vs-fd (numpy): the transcribed loop (the three terms, the
     ride of the point on its home atom, the Becke-weight derivative) equals a
     Richardson difference of the transcribed volumes with the grid rebuilt at
     every geometry, and its sum over atoms is zero.
  5  pipeline-rks, pipeline-uks (numpy, independent route): the sum of the
     terms equals a Richardson difference of a full SCF (exact s-Gaussian
     integrals, a hybrid with half of the exact exchange) + volumes on the
     atom-centred grid + energy, for a closed shell and for a doublet.
  6  terms-nonzero (numpy): each of the five terms (the volume gradient split
     into its fixed-grid part and the grid response) is larger than 1e-4 of the
     gradient, far above the 1e-7 bar, so no check passes because a term is
     absent.

Mutations (each turns the named check red):
  - the weight term without -phi                      [volume-point-terms]
  - the radial term's 3 as 2                          [volume-gradient-vs-fd]
  - the density term from D instead of (D + D^T)/2    [volume-gradient-vs-fd]
  - the UKS right-hand side -2 Q_vo as -4 Q_vo        [pipeline-uks]
  - the Becke-weight derivative dropped               [volume-gradient-vs-fd]
  - the ride of the points on their atoms dropped     [pipeline-rks]

Run: python3 scripts/mbd_hirshfeld_gradient_sympy.py  (needs sympy, numpy, scipy)
"""

import sys

import numpy as np
import sympy as sp
from scipy.special import erf

FAILED = []
rng = np.random.default_rng(20261224)


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILED.append(name)


def richardson(f, h):
    """Central difference with the h^2 and h^4 errors removed."""
    d = [(f(s) - f(-s)) / (2.0 * s) for s in (h, h / 2, h / 4)]
    e = [(4.0 * d[1] - d[0]) / 3.0, (4.0 * d[2] - d[1]) / 3.0]
    return (16.0 * e[1] - e[0]) / 15.0


# ---- the pointwise identity, with undefined functions ---------------------


def point_terms_symbolic():
    n = 3
    r = sp.symbols("x y z", real=True)
    pos = [sp.symbols(f"X{a} Y{a} Z{a}", real=True) for a in range(n)]
    cc = sp.symbols(f"c0:{n}", real=True)
    dm = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"D{i}{j}", real=True))
    s = sp.Symbol("s", real=True)
    pro = [sp.Function(f"p{a}") for a in range(n)]
    basis = [sp.Function(f"chi{a}") for a in range(n)]  # one function per atom
    u = sp.symbols("u0:3", real=True)

    d = [[r[k] - pos[a][k] for k in range(3)] for a in range(n)]
    ell = [sp.sqrt(sum(q**2 for q in d[a])) for a in range(n)]
    p = [pro[a](ell[a]) for a in range(n)]
    den = sum(p)
    phi = sum(cc[a] * p[a] / den * ell[a] ** 3 for a in range(n))
    chi = [basis[a](*d[a]) for a in range(n)]
    rho = sum(dm[i, j] * chi[i] * chi[j] for i in range(n) for j in range(n))
    ds = (dm + dm.T) / 2

    exact = True
    # The difference is a Laurent polynomial in l_A, p_A, p_A', the basis
    # functions, their derivatives and T = sum_C p_C: expand() decides it.
    big_l, big_p = sp.symbols("L0:3", positive=True), sp.symbols("P0:2", positive=True)
    big_t = sp.Symbol("T", positive=True)
    names = [(ell[a], big_l[a]) for a in range(n)]
    names += [(ell[a] ** 2, big_l[a] ** 2) for a in range(n)]
    names += [(pro[a](big_l[a]), big_p[a]) for a in range(2)]
    names += [(pro[2](big_l[2]), big_t - big_p[0] - big_p[1])]
    for b in range(n):
        dp = sp.diff(pro[b](s), s).subs(s, ell[b]).doit()
        for k in range(3):
            grad_chi = sp.diff(basis[b](*u), u[k]).subs(list(zip(u, d[b]))).doit()
            dchi_b = sum(ds[b, j] * chi[j] for j in range(n))
            term_i = -2 * phi * grad_chi * dchi_b
            g_b = -dp * d[b][k] / ell[b]
            term_ii = rho * (cc[b] * ell[b] ** 3 - phi) / den * g_b
            term_iii = -3 * rho * cc[b] * p[b] / den * ell[b] * d[b][k]
            total = sp.diff(phi * rho, pos[b][k])
            diff = total - (term_i + term_ii + term_iii)
            exact = exact and sp.expand(diff.doit().subs(names)) == 0
    check("volume-point-terms", exact, "zero for all nine directions")

    same = all(
        sp.expand(sp.diff(phi * rho, dm[i, j]) - phi * chi[i] * chi[j]) == 0
        for i in range(n)
        for j in range(n)
    )
    check("density-derivative", same)


# ---- the transcribed quadrature -------------------------------------------


class Mol:
    """Three atoms, two s Gaussians on each, Slater proatoms."""

    z = np.array([2.0, 1.0, 1.0])
    pos0 = np.array([[0.0, 0.0, 0.0], [1.7, 0.2, -0.3], [-0.5, 1.6, 0.4]])
    expo = np.array([1.9, 0.45, 1.1, 0.25, 0.9, 0.3])
    at = np.array([0, 0, 1, 1, 2, 2])
    xi = np.array([1.69, 1.0, 1.0])
    v_free = np.array([5.0, 9.0, 9.0])

    norm = (2.0 * expo / np.pi) ** 0.75

    @staticmethod
    def shells():
        """The un-partitioned points of one atom, (offsets, weights): 14 radial
        shells of the 26-point octahedral rule. Coarse on purpose: the
        gradient must be the derivative of the sum, converged or not."""
        x = np.array(list(np.ndindex(3, 3, 3))) - 1.0
        n2 = np.sum(x**2, -1)
        x, n2 = x[n2 > 0], n2[n2 > 0]
        w = np.array([0.0, 1 / 21, 4 / 105, 27 / 840])[n2.astype(int)]
        t = np.arange(1, 15) / 15.0
        r = 1.5 * t / (1.0 - t)
        wr = 4.0 * np.pi * r**2 * 1.5 / (1.0 - t) ** 2 / 15.0
        pts = r[:, None, None] * (x / np.sqrt(n2)[:, None])[None]
        return pts.reshape(-1, 3), (wr[:, None] * w[None]).ravel()

    @classmethod
    def grid(cls, pos):
        """Points, weights, home atoms and radial-angular factors."""
        off, w = cls.shells()
        pts = (pos[:, None] + off[None]).reshape(-1, 3)
        home = np.repeat(np.arange(len(pos)), len(off))
        scale = np.tile(w, len(pos))
        cell = becke_cells(pos, pts)[0]
        frac = cell[np.arange(len(pts)), home] / cell.sum(axis=1)
        return pts, scale * frac, home, scale


def step(mu):
    """Becke's cell function 1/2 (1 - f(f(f(mu)))) and its derivative."""
    f, df = mu, np.ones_like(mu)
    for _ in range(3):
        f, df = 1.5 * f - 0.5 * f**3, df * 1.5 * (1.0 - f**2)
    return 0.5 * (1.0 - f), -0.5 * df


def becke_cells(pos, pts):
    """P_A(r) and dP_A/dR_C at a fixed point."""
    n = len(pos)
    d = pts[:, None, :] - pos[None]
    ell = np.sqrt(np.sum(d**2, -1))
    unit = d / np.maximum(ell, 1e-300)[:, :, None]
    cell = np.ones((len(pts), n))
    dcell = np.zeros((len(pts), n, n, 3))
    for a in range(n):
        s, ds = {}, {}
        for b in range(n):
            if a != b:
                rab = pos[a] - pos[b]
                dist = np.linalg.norm(rab)
                mu = (ell[:, a] - ell[:, b]) / dist
                s[b], slope = step(mu)
                pair = mu[:, None] * rab / dist**2
                ds[b] = (
                    slope[:, None] * (-unit[:, a] / dist - pair),
                    slope[:, None] * (unit[:, b] / dist + pair),
                )
        for b, sb in s.items():
            rest = np.prod([sc for c, sc in s.items() if c != b], axis=0)
            cell[:, a] = sb * rest
            dcell[:, a, a] += rest[:, None] * ds[b][0]
            dcell[:, a, b] += rest[:, None] * ds[b][1]
    return cell, dcell


def weight_response(pos, pts, home, scale):
    """dW_g/dR_C with the point riding on its home atom (weight1_row)."""
    cell, dcell = becke_cells(pos, pts)
    g = np.arange(len(pts))
    tot = cell.sum(axis=1)
    out = dcell[g, home] / tot[:, None, None]
    out -= (cell[g, home] / tot**2)[:, None, None] * dcell.sum(axis=1)
    out[g, home] -= out.sum(axis=1)  # the weight depends on r - R_C only
    return scale[:, None, None] * out


def proatom(ell, xi, z):
    v = z * xi**3 / np.pi * np.exp(-2.0 * xi * ell)
    return v, -2.0 * xi * v


def point_data(pos, pts):
    d = pts[:, None, :] - pos[None, :, :]
    ell = np.sqrt(np.sum(d**2, -1))
    p, dp = proatom(ell, Mol.xi, Mol.z)
    chi = Mol.norm * np.exp(-Mol.expo * ell[:, Mol.at] ** 2)
    dchi = -2.0 * Mol.expo[None, :, None] * d[:, Mol.at, :] * chi[:, :, None]
    return d, ell, p, dp, chi, dchi


def volumes(pos, dens, grid):
    """atomic_effective_volumes_hirshfeld."""
    pts, wg = grid[:2]
    _, ell, p, _, chi, _ = point_data(pos, pts)
    rho = np.einsum("gm,mn,gn->g", chi, dens, chi)
    w = p / p.sum(axis=1, keepdims=True)
    return np.einsum("g,ga,g,ga->a", wg, w, rho, ell**3)


def volume_gradient(pos, dens, grid, cvec):
    """hirshfeld_volume_gradient: (part at fixed grid, response of the grid)."""
    pts, wg, home, scale = grid
    d, ell, p, dp, chi, dchi = point_data(pos, pts)
    d_sym = 0.5 * (dens + dens.T)
    d_chi = chi @ d_sym
    rho = np.sum(chi * d_chi, axis=1)
    den = p.sum(axis=1)
    phi = np.sum(cvec * p / den[:, None] * ell**3, axis=1)
    t = np.zeros((len(pts), *pos.shape))  # t[g, B] = W_g d(phi rho)/dR_B
    for b in range(len(pos)):
        away = ell[:, b] > 1e-9
        g_b = np.zeros_like(d[:, b])
        g_b[away] = -(dp[away, b] / ell[away, b])[:, None] * d[away, b]
        weight = wg * rho * (cvec[b] * ell[:, b] ** 3 - phi) / den
        radial = -3.0 * wg * rho * cvec[b] * (p[:, b] / den) * ell[:, b]
        t[:, b] = weight[:, None] * g_b + radial[:, None] * d[:, b]
    for mu, b in enumerate(Mol.at):
        t[:, b] += (-2.0 * wg * phi * d_chi[:, mu])[:, None] * dchi[:, mu]
    fixed = t.sum(axis=0)
    # The point rides on its home atom: -sum_C t_C there.
    ride = np.zeros_like(pos)
    np.add.at(ride, home, -t.sum(axis=1))
    dw = weight_response(pos, pts, home, scale)
    ride += np.einsum("gbk,g->bk", dw, phi * rho)
    return fixed, ride


def density_derivative(pos, grid, cvec):
    """hirshfeld_volume_density_derivative."""
    pts, wg = grid[:2]
    _, ell, p, _, chi, _ = point_data(pos, pts)
    q = wg * ((p * ell**3) @ cvec) / p.sum(axis=1)
    return (chi * q[:, None]).T @ chi


def quadrature_checks():
    pos = Mol.pos0
    a = rng.standard_normal((6, 6))
    dens = a @ a.T / 6.0 + 0.1 * rng.standard_normal((6, 6))  # not symmetric
    cvec = np.array([0.7, -0.4, 1.3])

    def fd(grid_of, h=2e-3, rich=True):
        out = np.zeros_like(pos)
        for b, k in np.ndindex(3, 3):

            def f(t, b=b, k=k):
                q = pos.copy()
                q[b, k] += t
                return cvec @ volumes(q, dens, grid_of(q))

            out[b, k] = richardson(f, h) if rich else (f(h) - f(-h)) / (2.0 * h)
        return out

    an = sum(volume_gradient(pos, dens, Mol.grid(pos), cvec))
    err = np.max(np.abs(an - fd(Mol.grid))) / np.max(np.abs(an))
    shift = np.max(np.abs(an.sum(axis=0))) / np.max(np.abs(an))
    check(
        "volume-gradient-vs-fd",
        err < 1e-9 and shift < 1e-12,
        f"rel {err:.1e}, sum over atoms {shift:.0e}",
    )

    # One fixed point on a nucleus: the part at fixed grid alone.
    one = (pos[1:2].copy(), np.ones(1), np.array([1]), np.ones(1))
    an = volume_gradient(pos, dens, one, cvec)[0]
    err = np.max(np.abs(an - fd(lambda q: one, 1e-5, False))) / np.max(np.abs(an))
    check("nucleus-guard", err < 1e-7, f"rel {err:.1e}")


# ---- a full SCF with exact integrals --------------------------------------


def boys0(t):
    t = np.maximum(t, 1e-14)
    return np.where(
        t < 1e-10, 1.0 - t / 3.0, 0.5 * np.sqrt(np.pi / t) * erf(np.sqrt(t))
    )


def integrals(pos):
    a, r, nrm = Mol.expo, pos[Mol.at], Mol.norm
    ps = a[:, None] + a[None, :]
    red = a[:, None] * a[None, :] / ps
    r2 = np.sum((r[:, None] - r[None, :]) ** 2, -1)
    nn = nrm[:, None] * nrm[None, :]
    k = nn * np.exp(-red * r2)
    cen = (a[:, None, None] * r[:, None] + a[None, :, None] * r[None, :]) / ps[
        :, :, None
    ]
    s = k * (np.pi / ps) ** 1.5
    t = red * (3.0 - 2.0 * red * r2) * s
    v = np.zeros_like(s)
    for z, c in zip(Mol.z, pos):
        v -= z * k * 2.0 * np.pi / ps * boys0(ps * np.sum((cen - c) ** 2, -1))
    pq = ps[:, :, None, None] + ps[None, None]
    pp = ps[:, :, None, None] * ps[None, None]
    dist = np.sum((cen[:, :, None, None] - cen[None, None]) ** 2, -1)
    eri = 2.0 * np.pi**2.5 / (pp * np.sqrt(pq)) * boys0(pp / pq * dist)
    return s, t + v, eri * k[:, :, None, None] * k[None, None]


CX = 0.5  # fraction of exact exchange


def fock(h, eri, ds):
    """Spin Fock matrices of the spin densities ds."""
    j = np.einsum("mnls,ls->mn", eri, ds[0] + ds[1])
    return [h + j - CX * np.einsum("mlns,ls->mn", eri, d) for d in ds]


def lowdin(c, s):
    w, q = np.linalg.eigh(c.T @ s @ c)
    return c @ (q / np.sqrt(w)) @ q.T


def scf(pos, nocc, guess=None):
    """UKS/RKS by DIIS to a commutator of 1e-12; returns the spin orbitals."""
    s, h, eri = integrals(pos)
    w, q = np.linalg.eigh(s)
    x = (q / np.sqrt(w)) @ q.T
    if guess is None:
        cs = [x @ np.linalg.eigh(x @ h @ x)[1]] * 2
    else:
        cs = [lowdin(c, s) for c in guess]
    fs, es = [], []
    for _ in range(200):
        ds = [c[:, :n] @ c[:, :n].T for c, n in zip(cs, nocc)]
        f = np.array(fock(h, eri, ds))
        e = np.array([x @ (fi @ d @ s - s @ d @ fi) @ x for fi, d in zip(f, ds)])
        if np.max(np.abs(e)) < 1e-13:
            break
        fs, es = (fs + [f])[-8:], (es + [e])[-8:]
        n = len(fs)
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        b[:n, :n] = [[np.sum(p * q) for q in es] for p in es]
        scale = max(np.max(np.abs(b[:n, :n])), 1e-300)
        b[:n, :n] /= scale
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        coef = np.linalg.lstsq(b, rhs, rcond=1e-15)[0][:n]
        f = sum(ci * fi for ci, fi in zip(coef, fs))
        cs = [x @ np.linalg.eigh(x @ fi @ x)[1] for fi in f]
    if np.max(np.abs(e)) > 1e-10:
        raise RuntimeError("SCF not converged")
    return cs


def pair_energy(pos, ratio):
    """A smooth stand-in for E_MBD(R, ratios)."""
    e = 0.0
    for a in range(3):
        for b in range(a):
            r2 = np.sum((pos[a] - pos[b]) ** 2)
            c6 = Mol.z[a] * ratio[a] * Mol.z[b] * ratio[b]
            e -= c6 / (r2**3 + 20.0 * (ratio[a] * ratio[b]) ** 2)
    return e


def pipeline(name, nocc, closed):
    pos = Mol.pos0
    cs = scf(pos, nocc)
    n = 6

    def total_density(c):
        return sum(ci[:, :k] @ ci[:, :k].T for ci, k in zip(c, nocc))

    def e_full(p):
        dens = total_density(scf(p, nocc, cs))
        return pair_energy(p, volumes(p, dens, Mol.grid(p)) / Mol.v_free)

    def displaced(b, k, t):
        p = pos.copy()
        p[b, k] += t
        return p

    dens = total_density(cs)
    grid = Mol.grid(pos)
    ratio = volumes(pos, dens, grid) / Mol.v_free
    de_dr = np.array(
        [
            richardson(lambda t, a=a: pair_energy(pos, ratio + t * np.eye(3)[a]), 1e-2)
            for a in range(3)
        ]
    )
    cvec = de_dr / Mol.v_free  # c_A = (dE/dr_A) / v_A^free
    q_ao = density_derivative(pos, grid, cvec)

    # The Z-vector: H from the integrals, right-hand side from Q.
    _, h, eri = integrals(pos)
    fmo = [
        c.T @ f @ c
        for c, f in zip(
            cs, fock(h, eri, [c[:, :k] @ c[:, :k].T for c, k in zip(cs, nocc)])
        )
    ]

    def d_fock(x):
        """(H x)_ai per spin for rotations x_ai."""
        dd = []
        for c, xs, k in zip(cs, x, nocc):
            t = c[:, k:] @ xs @ c[:, :k].T
            dd.append(t + t.T)
        df = fock(0.0 * h, eri, dd)
        return [
            fm[k:, k:] @ xs - xs @ fm[:k, :k] + c[:, k:].T @ g @ c[:, :k]
            for fm, xs, c, g, k in zip(fmo, x, cs, df, nocc)
        ]

    sizes = [(n - k) * k for k in nocc]

    def unpack(vec):
        parts = np.split(vec, [sizes[0]])
        return [q.reshape(n - k, k) for q, k in zip(parts, nocc)]

    if closed:
        # One rotation for both spins: H Z = -4 Q_vo.
        nv = sizes[0]
        hess = np.array(
            [d_fock([u.reshape(n - nocc[0], -1)] * 2)[0].ravel() for u in np.eye(nv)]
        ).T
        rhs = -4.0 * (cs[0][:, nocc[0] :].T @ q_ao @ cs[0][:, : nocc[0]])
        z = np.linalg.solve(hess, rhs.ravel())
    else:
        # Both spins see the same Q: H Z = -2 Q_vo in each spin block.
        hess = np.array(
            [
                np.concatenate([q.ravel() for q in d_fock(unpack(u))])
                for u in np.eye(sum(sizes))
            ]
        ).T
        rhs = [-2.0 * c[:, k:].T @ q_ao @ c[:, :k] for c, k in zip(cs, nocc)]
        z = np.linalg.solve(hess, np.concatenate([q.ravel() for q in rhs]))
    sym = np.max(np.abs(hess - hess.T))

    def brillouin_block(p):
        """F_ai of both spins with the occupied orbitals carried along and
        Lowdin-orthonormalised, the virtuals projected out of them."""
        s1, h1, eri1 = integrals(p)
        occ = [lowdin(c[:, :k], s1) for c, k in zip(cs, nocc)]
        fs1 = fock(h1, eri1, [o @ o.T for o in occ])
        res = []
        for c, o, f, k in zip(cs, occ, fs1, nocc):
            v = c[:, k:] - o @ (o.T @ s1 @ c[:, k:])
            res.append((lowdin(v, s1).T @ f @ o).ravel())
        return np.concatenate(res)

    terms = {
        k: np.zeros((3, 3)) for k in ("explicit", "volume", "grid", "ortho", "relax")
    }
    terms["volume"], terms["grid"] = volume_gradient(pos, dens, grid, cvec)
    fd = np.zeros((3, 3))

    def slope(f, b, k, step=1e-2):
        """d f(positions) / d R_bk."""
        return richardson(lambda t: f(displaced(b, k, t)), step)

    for b, k in np.ndindex(3, 3):
        terms["explicit"][b, k] = slope(lambda p: pair_energy(p, ratio), b, k)
        sx = slope(lambda p: integrals(p)[0], b, k)
        if closed:
            terms["ortho"][b, k] = -0.5 * np.trace(q_ao @ dens @ sx @ dens)
        else:
            for c, nk in zip(cs, nocc):
                d_s = c[:, :nk] @ c[:, :nk].T
                terms["ortho"][b, k] -= np.trace(q_ao @ d_s @ sx @ d_s)
        fx = slope(brillouin_block, b, k)  # both spins, concatenated
        terms["relax"][b, k] = z @ fx[: len(z)]
        fd[b, k] = slope(e_full, b, k, 2e-2)
    total = sum(terms.values())
    top = np.max(np.abs(fd))
    err = np.max(np.abs(total - fd)) / top
    share = {k: np.max(np.abs(v)) / top for k, v in terms.items()}
    check(f"pipeline-{name}", err < 1e-7, f"rel {err:.1e}; |H - H^T| {sym:.0e}")
    check(
        "terms-nonzero",
        min(share.values()) > 1e-4,
        f"{name}: " + ", ".join(f"{k} {v:.2g}" for k, v in share.items()),
    )


if __name__ == "__main__":
    point_terms_symbolic()
    quadrature_checks()
    pipeline("rks", (2, 2), True)
    pipeline("uks", (2, 1), False)
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("\nthe Hirshfeld-volume gradient holds term by term")
