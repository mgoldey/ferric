#!/usr/bin/env python3
"""Which real-axis continuation of the G0W0 Sigma_c should ferric-gw use?

Prototype and recommendation only; nothing here is called by ferric. Theory and
the recommended method: book/src/20-gw-bse/05-continuation-and-qp-equation.md
(section "Contour deformation"), identities checked by
scripts/gw_contour_deformation_sympy.py.

The question (2026-11-29). `sigma.rs::solve_qp_for_mo_with` gets the real-axis
Sigma_c from an 18-node Thiele fraction through Sigma_c(eps_F + i w). For
states ~1 Ha or more from eps_F a 1e-13 relative change of the node values
moves the QP energy by 1e-6 .. 1e-4 Ha (amplification A = 1e7 .. 1e9), so any
last-bit change (BLAS kernel, rank count) moves far-virtual QP energies by up
to ~1e-6 Ha. This script measures, for EVERY state of OH (both spins), CH3
(both spins) and H2O, cc-pVDZ / cc-pvdz-ri, G0W0@(RO)HF:

  conditioning  A_node  : rms |dQP| / 1e-13 under a random 1e-13 relative
                          (complex) perturbation of the data the method
                          consumes (node values; for CD the screened elements
                          W_pn(i w_k) and the real-frequency W_pn(Omega));
                A_input : rms |dQP| / 1e-13 under a random 1e-13 relative
                          perturbation of the INPUTS (RI factors L_pq and MO
                          energies), everything recomputed: the one measure
                          every candidate shares, CD included;
                d_pair  : |dQP| between two algebraically identical builds of
                          the inputs (different contraction order for L_pq and
                          for the semicanonical Fock): a real last-bit change,
                          the stand-in for the test's direct-vs-semi pair.
  accuracy      err     : QP(candidate) - QP(exact), the exact QP being the
                          largest-weight root of the EXACT real-axis G0W0
                          Sigma_c, i.e. the Casida pole sum on the same L_pq
                          (gen_gw.exact_u_drpa / exact_r_drpa, no frequency
                          grid, no continuation). It is the definition of RI
                          G0W0, so it is trustworthy: each term is a closed
                          form, and the CD candidate fed with exact data
                          reproduces it to rounding (self-check `cd_exact`).
  cost          counts of imaginary-axis Sigma_c evaluations (each one is
                n_act Cauchy sums of length n_quad on the product rule) and of
                real-frequency W evaluations (each one is, in a port, a
                Pi(Omega) build O(N_ov M^2) + an M x M solve).

Data the candidates consume, `--data`:
  exact  Sigma_c(eps_F + i w) from the exact pole sum: isolates the
         continuation from the W quadrature.
  pr20 / pr100  Sigma_c(eps_F + i w) by ferric's product rule
         (sigma.rs::sigma_c_at_z_product, ported below) on W_pn(i w_k) at the
         GL(n_quad, u0 = 0.5) nodes: what ferric actually continues (pr20 is
         rohf_semicanonical_reference.rs, pr100 the validation_gw.rs tables).
         The emulation is checked against ferric's own QP energies
         (`--ferric`), so "shift of a golden value" is measured, not modelled.

Candidates:
  thiele18      (a) current: 18 nodes, _get_ac_idx on {0} U GL(100, 0.5).
  thiele{24,32} (b) the same rule with more nodes.
  gl{18,32}     (b) Thiele on a different grid: the scaled GL(n, u0=0.5)
                    frequencies themselves.
  schott        (c) average over 72 Thiele fits (N = 14..28 nodes, three step
                    ratios, three start indices, all from the 101-point grid),
                    fits whose Im C(x + 0.02i) > 0 anywhere on eps_F +/- 4 Ha
                    (causality: the exact -Sigma_c is Nevanlinna) discarded.
                    Schott, Linner, Pal, PRB 93, 075104 (2016).
  aaa           (d) AAA rational least squares (Nakatsukasa, Sete, Trefethen,
                    SISC 40, A1494 (2018)) on the 101-point grid and its
                    complex conjugate (Sigma_c(z*) = Sigma_c(z)*), tol 1e-13,
                    Froissart doublets (|residue| < 1e-13 max|f|) removed and
                    the weights refit.
  cd            (e) contour deformation: the imaginary-axis integral of the
                    product rule evaluated AT the real energy, plus the
                    residues of G: + W_pa(x - e_a) for virtuals e_F < e_a < x,
                    - W_pi(e_i - x) for occupieds x < e_i < e_F. No
                    continuation of Sigma.
  cdwac         (f) CD with the residue W_pn(Omega) continued from its own
                    imaginary-axis values (Thiele in Omega^2 through the
                    n_quad quadrature nodes): Panades-Barrueta & Golze, JCTC
                    19, 5450 (2023). No real-frequency dielectric solve.

Usage (one heavy op at a time on the box):
  scripts/box-lease run --label gwcont --wait-secs 7200 -- env \\
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=<private ferric copy> \\
    .venv/bin/python scripts/prototypes/gw_continuation_proto.py \\
    --systems oh,ch3,h2o --data exact,pr20,pr100 --ferric \\
    --out scripts/queue/out/gwcont/results.json
  ... --selfcheck   (fast: identities on OH, no tables)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "validation"))

import common  # noqa: E402
import gen_drpa_amplitude as gda  # noqa: E402
import gen_gw  # noqa: E402

BASIS, AUX = "cc-pvdz", "cc-pvdz-ri"
U0 = 0.5
NW_EVAL = 100  # the {0} U GL(100) evaluation grid of sigma.rs::pade_support_omegas
WINDOW_HA = 0.6  # rohf_semicanonical_reference.rs AC_CONDITIONED_HA
PERT = 1e-13
N_DRAWS = 24
# sigma.rs::PRODUCT_RULE_MAX_LN_GROWTH
LN_GROWTH = 13.815_510_557_964_274
RNG_SEED = 20261129
# CD gate: tau / u, tau = 1e-9 Ha QP noise, u = 1e-15 relative node floor.
A_MAX = 1e6

SYSTEMS = {"oh": 2, "ch3": 2, "h2o": 1}  # label -> multiplicity


# --------------------------------------------------------------------------- inputs


@dataclass
class Channel:
    """One spin channel: MO energies, occupation, RI factors in that MO basis."""

    e: np.ndarray
    nocc: int
    L: np.ndarray  # (naux, nmo, nmo)

    @property
    def ef(self) -> float:  # sigma.rs::fermi_level
        return 0.5 * (self.e[self.nocc - 1] + self.e[self.nocc])


@dataclass
class System:
    label: str
    closed: bool
    chans: list
    mol: object = None
    e_scf: float = 0.0


def _semicanonical_channels(mf, Lao, alt):
    """ROHF -> per-spin semicanonical orbitals (diagonalize F_sigma in the occ
    and vir blocks of that spin, ferric_scf::semicanonical). `alt` builds the
    same quantities by a different contraction order (the last-bit pair)."""
    from pyscf import scf

    C = mf.mo_coeff
    na, nb = mf.nelec
    if alt:
        dm_a = np.einsum("pi,qi->pq", C[:, :na], C[:, :na])
        dm_b = np.einsum("pi,qi->pq", C[:, :nb], C[:, :nb])
        dm = np.array([dm_a, dm_b])
    else:
        dm = mf.make_rdm1()
        dm = np.array([dm[0], dm[1]])
    uhf = scf.UHF(mf.mol)
    fock = uhf.get_fock(dm=dm)
    out = []
    for s, no in enumerate((na, nb)):
        fmo = C.T @ fock[s] @ C
        u_o, e_o, _ = gda.semicanonical(fmo, 0, no)
        u_v, e_v, _ = gda.semicanonical(fmo, no, C.shape[1])
        Cs = C.copy()
        Cs[:, :no] = C[:, :no] @ u_o
        Cs[:, no:] = C[:, no:] @ u_v
        out.append((np.concatenate([e_o, e_v]), no, Cs))
    return out


def _mo_L(Lao, C, alt):
    if alt:
        return np.einsum("Pmn,mp,nq->Pqp", Lao, C, C, optimize=True).transpose(0, 2, 1)
    return np.einsum("mp,Pmn,nq->Ppq", C, Lao, C, optimize=True)


def build_system(label: str, alt: bool = False) -> System:
    from pyscf import scf

    mult = SYSTEMS[label]
    xyz = REPO / "testdata" / "molecules" / "validation" / f"{label}.xyz"
    mol = common.build_pyscf_mol(xyz, BASIS, 0, mult)
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    Lao, _, _ = gda.df_factors(mol, AUX, symbols)
    if mult == 1:
        mf = scf.RHF(mol)
    else:
        mf = scf.ROHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 400
    mf.kernel()
    assert mf.converged, f"{label}: SCF did not converge"
    if mult == 1:
        nocc = mol.nelectron // 2
        chans = [Channel(mf.mo_energy.copy(), nocc, _mo_L(Lao, mf.mo_coeff, alt))]
    else:
        chans = [
            Channel(e, no, _mo_L(Lao, Cs, alt))
            for e, no, Cs in _semicanonical_channels(mf, Lao, alt)
        ]
    return System(label, mult == 1, chans, mol, float(mf.e_tot))


def rpa(sysm: System, chans=None):
    """Exact RI dRPA (Casida) of the spin-summed response: (Omega, rho)."""
    chans = chans or sysm.chans
    if sysm.closed:
        c = chans[0]
        return gen_gw.exact_r_drpa(c.L, c.e, c.nocc)
    return gen_gw.exact_u_drpa(
        [c.L for c in chans], [c.e for c in chans], [c.nocc for c in chans]
    )


def perturbed_channels(sysm: System, rng, rel=PERT):
    """Inputs with a random relative perturbation (L symmetric in pq)."""
    out = []
    for c in sysm.chans:
        dL = rng.standard_normal(c.L.shape)
        dL = 0.5 * (dL + dL.transpose(0, 2, 1))
        de = rng.standard_normal(c.e.shape)
        out.append(Channel(c.e * (1 + rel * de), c.nocc, c.L * (1 + rel * dL)))
    return out


# --------------------------------------------------------------------------- one state


@dataclass
class State:
    """Everything Sigma_c,pp needs: residues w[n, s] = (L_pn . rho_s)^2."""

    p: int
    e: np.ndarray
    nocc: int
    ef: float
    om: np.ndarray
    w: np.ndarray  # (n_act, n_s)

    @classmethod
    def of(cls, chan: Channel, om, rho, p):
        w = (chan.L[:, p, :].T @ rho) ** 2
        return cls(p, chan.e, chan.nocc, chan.ef, om, w)

    def poles(self):
        occ = (np.arange(len(self.e)) < self.nocc)[:, None]
        return np.where(occ, self.e[:, None] - self.om, self.e[:, None] + self.om)

    def sigma_exact(self, z):
        """Exact G0W0 Sigma_c,pp(z) (pole sum), any complex z array."""
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        P = self.poles()
        return np.array([np.sum(self.w / (zz - P)) for zz in z])

    def w_imag(self, freqs):
        """W_pn(i w') = -sum_s w[n,s] 2 Om_s / (w'^2 + Om_s^2): (n_act, len)."""
        k = (
            2
            * self.om[None, :]
            / (np.asarray(freqs)[:, None] ** 2 + self.om[None, :] ** 2)
        )
        return -(self.w @ k.T)

    def w_real(self, n, Om):
        """W_pn(Omega) on the real axis (eta -> 0)."""
        return float(np.sum(self.w[n] * 2 * self.om / (Om * Om - self.om**2)))


def w_real_by_ri_solve(chans, closed, v, Om):
    """The port's route to W_pn(Omega): Pi(Omega) in the RI basis and a solve,
    W = v^T [(1 - Pi)^-1 - 1] v, v = L_pn of the state's spin. Must equal
    State.w_real (self-check)."""
    naux = chans[0].L.shape[0]
    pref = 4.0 if closed else 2.0
    Pi = np.zeros((naux, naux))
    for c in chans:
        lia = c.L[:, : c.nocc, c.nocc :].reshape(naux, -1)
        d = (c.e[c.nocc :][None, :] - c.e[: c.nocc][:, None]).ravel()
        Pi -= pref * (lia * (d / (d * d - Om * Om))) @ lia.T
    return float(v @ (np.linalg.solve(np.eye(naux) - Pi, v) - v))


# --------------------------------------------------------------------------- product rule


class ProductRule:
    """Port of sigma.rs::ProductQuadrature (x, wx, barycentric lam, u0) and
    ::cauchy, vectorized over rows. Frequencies w = u0 (1+x)/(1-x)."""

    def __init__(self, n, u0=U0):
        x, wx = np.polynomial.legendre.leggauss(n)
        self.x, self.wx, self.u0, self.n = x, wx, u0, n
        self.freqs = u0 * (1 + x) / (1 - x)
        d = x[:, None] - x[None, :]
        np.fill_diagonal(d, 1.0)
        lw = -np.sum(np.log(np.abs(d)), axis=1)
        sg = np.prod(np.sign(d), axis=1)
        self.lam = sg * np.exp(lw - lw.max())

    def cauchy(self, P, x0):
        """int_-1^1 P(x)/(x - x0) dx for the interpolant of each row of P."""
        x0 = np.asarray(x0, dtype=complex)
        r = np.abs(x0 + np.sqrt(x0 * x0 - 1))
        rho = np.maximum(r, 1 / np.maximum(r, np.finfo(float).tiny))
        dx = self.x[None, :] - x0[:, None]
        plain = np.sum(self.wx * P / dx, axis=1)
        t = self.lam / (-dx)
        with np.errstate(all="ignore"):
            p0 = np.sum(t * P, axis=1) / np.sum(t, axis=1)
            s = p0 * np.log((1 - x0) / (-1 - x0)) + np.sum(
                (self.wx * P - self.wx * p0[:, None]) / dx, axis=1
            )
        use_plain = (self.n * np.log(rho) > LN_GROWTH) | ~np.isfinite(p0)
        return np.where(use_plain, plain, s)

    def sigma(self, st: State, Wk, z):
        """sigma.rs::sigma_c_at_z_product for state `st`, W_pn(i w_k) = Wk,
        at every z (complex array)."""
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        nz, na = len(z), len(st.e)
        a = (z[:, None] - st.e[None, :]).ravel()
        iu0 = 1j * self.u0
        x1 = (a - iu0) / (a + iu0)
        P = np.tile(Wk, (nz, 1))
        s = 0.5j * (self.cauchy(P, x1) - self.cauchy(P, 1 / x1))
        return -s.reshape(nz, na).sum(axis=1) / np.pi


# --------------------------------------------------------------------------- continuations


def ac_grid():
    """{0} U GL(100, u0) (sigma.rs::pade_support_omegas's evaluation grid)."""
    from pyscf.gw.utils.ac_grid import _get_scaled_legendre_roots

    f, _ = _get_scaled_legendre_roots(NW_EVAL, U0)
    return np.concatenate([[0.0], f])


def ac_idx(npts, step_ratio=2 / 3, idx_start=1):
    from pyscf.gw.utils.ac_grid import _get_ac_idx

    idx = _get_ac_idx(NW_EVAL + 1, npts, step_ratio, idx_start)
    return np.unique(np.minimum(idx, NW_EVAL))


def thiele(zn, fn):
    a = gen_gw.thiele_coeffs(np.asarray(fn)[:, None], zn)[:, 0]
    return lambda x: gen_gw.thiele_eval(np.asarray(x, dtype=complex), zn, a)


def aaa(Z, F, tol=1e-13, mmax=80, cleanup=True):
    """AAA rational approximant (barycentric), with Froissart cleanup.
    Returns r(x)."""
    Z, F = np.asarray(Z, complex), np.asarray(F, complex)
    M = len(Z)
    J = np.ones(M, bool)
    zs, fs, C = [], [], np.zeros((M, 0), complex)
    R = np.full(M, F.mean())
    fmax = np.max(np.abs(F))
    w = None
    for _ in range(min(mmax, M // 2)):
        j = int(np.argmax(np.where(J, np.abs(F - R), -1)))
        zs.append(Z[j])
        fs.append(F[j])
        same = Z == Z[j]
        J[same] = False
        with np.errstate(divide="ignore", invalid="ignore"):
            col = 1.0 / (Z - Z[j])
        col[same] = 0
        C = np.column_stack([C, col])
        A = F[:, None] * C - C * np.array(fs)[None, :]
        _, _, Vh = np.linalg.svd(A[J], full_matrices=False)
        w = Vh[-1].conj()
        N, D = C @ (w * np.array(fs)), C @ w
        R = F.copy()
        R[J] = N[J] / D[J]
        if np.max(np.abs(F - R)) <= tol * fmax:
            break
    zs, fs = np.array(zs), np.array(fs)
    if cleanup:
        zs, fs, w = _aaa_cleanup(Z, F, zs, fs, w, 1e-13 * fmax)

    def r(x):
        x = np.atleast_1d(np.asarray(x, complex))
        k = w[None, :] / (x[:, None] - zs[None, :])
        return (k @ fs) / k.sum(axis=1)

    return r


def _aaa_poles_res(zs, fs, w):
    m = len(zs)
    B = np.eye(m + 1, dtype=complex)
    B[0, 0] = 0
    E = np.zeros((m + 1, m + 1), complex)
    E[0, 1:], E[1:, 0], E[1:, 1:] = w, 1, np.diag(zs)
    import scipy.linalg as sl

    pol = sl.eigvals(E, B)
    pol = pol[np.isfinite(pol)]
    k = w[None, :] / (pol[:, None] - zs[None, :])
    dD = -(w[None, :] / (pol[:, None] - zs[None, :]) ** 2).sum(axis=1)
    res = (k @ fs) / dD
    return pol, res


def _aaa_cleanup(Z, F, zs, fs, w, rtol):
    """Chebfun aaa cleanup: drop the support point nearest each spurious pole
    (|residue| < rtol), then refit the weights by least squares."""
    pol, res = _aaa_poles_res(zs, fs, w)
    bad = pol[np.abs(res) < rtol]
    if len(bad) == 0:
        return zs, fs, w
    drop = {int(np.argmin(np.abs(zs - b))) for b in bad}
    keep = np.array([i for i in range(len(zs)) if i not in drop])
    zs, fs = zs[keep], fs[keep]
    J = ~np.isin(Z, zs)
    if J.sum() < len(zs):
        return zs, fs, w[keep]
    C = 1.0 / (Z[J][:, None] - zs[None, :])
    A = F[J][:, None] * C - C * fs[None, :]
    _, _, Vh = np.linalg.svd(A, full_matrices=False)
    return zs, fs, Vh[-1].conj()


SCHOTT_FITS = [
    (n, r, s) for n in range(14, 29, 2) for r in (1.0, 2 / 3, 1 / 2) for s in (0, 1, 2)
]


def schott(ef, grid, fgrid, xwin):
    """Average of the causal Thiele fits (SCHOTT_FITS) through subsets of the
    grid. Causal: Im C(x + 0.02 i) <= 0 on xwin (the exact Sigma_c has
    Im Sigma_c(x + i eta) < 0 for eta > 0)."""
    fits = []
    for n, r, s in SCHOTT_FITS:
        idx = ac_idx(n, r, s)
        zn = ef + 1j * grid[idx]
        with np.errstate(all="ignore"):
            c = thiele(zn, fgrid[idx])
            im = c(xwin + 0.02j).imag
        if np.all(np.isfinite(im)) and np.all(im <= 1e-12):
            fits.append(c)
    if not fits:
        return None, 0
    return (lambda x: np.mean([c(x) for c in fits])), len(fits)


# --------------------------------------------------------------------------- CD


def cd_sigma(st: State, pr: ProductRule | None, Wk, w_real, x):
    """Contour deformation at real x: imaginary-axis integral at z = x (the
    product rule, or the exact pole sum's integral part when pr is None) plus
    the residues of G between eps_F and x. `w_real(n, Omega)` is the
    real-frequency screened element.

    At x = e_n exactly (the linearized start x = e_p is one) the product
    rule's Cauchy integral is singular (x1 = -1) although I + R is continuous
    there (claim CD3 of gw_contour_deformation_sympy.py); the prototype then
    evaluates at x + 2e-10 (|dSigma| < 1e-11 Ha). A port should take the
    one-sided limit of that term instead: +W_pn(0)/2 for a virtual n,
    -W_pn(0)/2 for an occupied one."""
    if np.min(np.abs(x - st.e)) < 1e-10:
        x = x + 2e-10
    if pr is None:
        integral = _exact_integral_part(st, x)
    else:
        integral = pr.sigma(st, Wk, x + 0j)[0].real
    res = 0.0
    if x > st.ef:
        for n in range(st.nocc, len(st.e)):
            if st.e[n] < x:
                res += w_real(n, x - st.e[n])
    else:
        for n in range(st.nocc):
            if st.e[n] > x:
                res -= w_real(n, st.e[n] - x)
    return integral + res


def _exact_integral_part(st, x):
    """-(1/pi) sum_n int_0^inf W_pn(iw') a/(a^2 + w'^2) dw', a = x - e_n, in
    closed form for the pole-sum W: sum_s w sgn(a)/(|a| + Om_s)."""
    a = x - st.e
    return float(np.sum(st.w * (np.sign(a)[:, None] / (np.abs(a)[:, None] + st.om))))


def thiele_w_real(freqs, Wk_row):
    """W_pn(Omega) continued from W_pn(i w_k), Thiele in zeta = (i w)^2."""
    zeta = -(freqs**2) + 0j
    a = gen_gw.thiele_coeffs(Wk_row[:, None] + 0j, zeta)[:, 0]
    return lambda Om: gen_gw.thiele_eval(Om * Om + 0j, zeta, a).real


# --------------------------------------------------------------------------- QP


def qp_newton(sc, e0, h=1e-6, tol=1e-9):
    """Root of x - e0 - sc(x) by Newton from the linearized start, with a
    central-difference slope (the CD Sigma_c has the real poles of the exact
    one, so the wide h = 0.05 stencil of PadeCF::deriv_real does not apply).
    Returns (x, Z, converged, iterations)."""

    def d(x):
        return (sc(x + h) - sc(x - h)) / (2 * h)

    x = e0 + min(max(1.0 / (1.0 - d(e0)), 0.0), 1.5) * sc(e0)
    for it in range(1, 31):
        step = -(x - e0 - sc(x)) / (1.0 - d(x))
        x += step
        if abs(step) < tol:
            return x, 1.0 / (1.0 - d(x)), True, it
    return x, 1.0 / (1.0 - d(x)), False, 30


# Below this Z the Newton root may be a satellite (split spectral weight):
# scan for the largest-weight root, the rule sigma.rs::qp_root_by_weight and
# gen_gw.exact_real_axis_roots apply.
Z_SCAN = 0.8


def qp_max_weight(sc, e0, half=1.0, n=1001, h=1e-6):
    """Every root of x - e0 - sc(x) on e0 +/- half (sign change with |f| < 0.5
    on both sides, bisection), the one of largest Z in (0, 1]."""

    def f(x):
        return x - e0 - sc(x)

    xs = np.linspace(e0 - half, e0 + half, n)
    fv = np.array([f(x) for x in xs])
    best = None
    for i in range(n - 1):
        a, b, fa, fb = xs[i], xs[i + 1], fv[i], fv[i + 1]
        if np.sign(fa) != np.sign(fb) and abs(fa) < 0.5 and abs(fb) < 0.5:
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = f(m)
                if np.sign(fm) == np.sign(fa):
                    a, fa = m, fm
                else:
                    b = m
                if b - a < 1e-13:
                    break
            r = 0.5 * (a + b)
            if abs(f(r)) > 1e-8:  # a pole of Sigma_c inside the bracket, not a root
                continue
            z = 1.0 / (1.0 - (sc(r + h) - sc(r - h)) / (2 * h))
            if 0 < z <= 1 and (best is None or z > best[1]):
                best = (r, z)
    return best


def exact_qp(st: State):
    """Largest-weight root of the exact real-axis QP equation (gen_gw)."""
    P, W = st.poles().ravel(), st.w.ravel()
    roots = gen_gw.exact_real_axis_roots(
        lambda z: st.sigma_exact(z), P, W, float(st.e[st.p]), 0.0, half=1.5
    )
    return roots[0] if roots else (float("nan"), float("nan"))


# --------------------------------------------------------------------------- candidates


@dataclass
class Ctx:
    """Data for one state under one data setting."""

    st: State
    data: str  # exact | pr20 | pr100
    pr: ProductRule | None
    Wk: np.ndarray | None
    counts: dict = field(default_factory=dict)

    def sampler(self, z):
        self.counts["sigma_imag"] = self.counts.get("sigma_imag", 0) + len(
            np.atleast_1d(z)
        )
        if self.pr is None:
            return self.st.sigma_exact(z)
        return self.pr.sigma(self.st, self.Wk, z)


def make_ctx(st, data, prs):
    if data == "exact":
        return Ctx(st, data, None, None)
    pr = prs[int(data[2:])]
    return Ctx(st, data, pr, st.w_imag(pr.freqs))


GRID = None


def continuation(name, ctx: Ctx, node_noise=None):
    """Real-axis Sigma_c estimate S(x) of candidate `name`. `node_noise(f)`
    perturbs the data the candidate consumes."""
    global GRID
    if GRID is None:
        GRID = ac_grid()
    st = ctx.st
    noise = node_noise or (lambda f: f)
    if name.startswith("thiele"):
        idx = ac_idx(int(name[6:]))
        zn = st.ef + 1j * GRID[idx]
        c = thiele(zn, noise(ctx.sampler(zn)))
        return lambda x: c(x).real
    if name.startswith("gl"):
        n = int(name[2:])
        zn = st.ef + 1j * ProductRule(n).freqs
        c = thiele(zn, noise(ctx.sampler(zn)))
        return lambda x: c(x).real
    if name == "schott":
        zg = st.ef + 1j * GRID
        f, nfit = schott(
            st.ef, GRID, noise(ctx.sampler(zg)), np.linspace(st.ef - 4, st.ef + 4, 161)
        )
        ctx.counts["schott_fits"] = nfit
        return None if f is None else (lambda x: f(x).real)
    if name == "aaa":
        zg = st.ef + 1j * GRID
        fg = noise(ctx.sampler(zg))
        # Sigma_c(z*) = Sigma_c(z)*; the w = 0 node is its own mirror image.
        r = aaa(
            np.concatenate([zg, zg[1:].conj()]), np.concatenate([fg, fg[1:].conj()])
        )
        return lambda x: r(x)[0].real
    if name in ("cd", "cdwac"):
        Wk = None if ctx.pr is None else noise(ctx.Wk + 0j).real
        if name == "cd":

            def wr(n, Om):
                ctx.counts["w_real"] = ctx.counts.get("w_real", 0) + 1
                return noise(np.array([st.w_real(n, Om) + 0j]))[0].real
        else:
            if ctx.pr is None:
                return None
            cache = {}

            def wr(n, Om):
                if n not in cache:
                    cache[n] = thiele_w_real(ctx.pr.freqs, Wk[n])
                return cache[n](Om)

        return lambda x: cd_sigma(st, ctx.pr, Wk, wr, x)
    raise ValueError(name)


CANDIDATES = [
    "thiele18",
    "thiele24",
    "thiele32",
    "gl18",
    "gl32",
    "schott",
    "aaa",
    "cd",
    "cdwac",
]


def solve(name, S, e0, x_ref, counts=None):
    """QP root of candidate `name`. AC candidates: ferric's rule
    (gen_gw.ferric_qp_rule). CD: Newton, then the largest-weight root if
    Newton failed or landed at Z < Z_SCAN. `x_ref` is not used to solve."""
    del x_ref
    if S is None:
        return float("nan"), "n/a"
    if name.startswith("cd"):
        x, z, ok, it = qp_newton(S, e0)
        if counts is not None:
            counts["newton_iter"] = it
        if ok and z >= Z_SCAN:
            return x, "newton"
        best = qp_max_weight(S, e0)
        if best is None:
            return (x, "newton") if ok else (float("nan"), "fail")
        return best[0], "max_weight"
    with np.errstate(all="ignore"):
        return gen_gw.ferric_qp_rule(S, e0, 0.0)


# --------------------------------------------------------------------------- driver


def complex_noise(rng, rel):
    def f(v):
        v = np.asarray(v, complex)
        return v * (
            1
            + rel
            * (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape))
            / np.sqrt(2)
        )

    return f


def run_system(label, datas, cands, n_draws, log):
    t0 = time.time()
    sysm = build_system(label)
    alt = build_system(label, alt=True)
    om, rho = rpa(sysm)
    om_alt, rho_alt = rpa(alt)
    prs = {20: ProductRule(20), 100: ProductRule(100)}
    rng = np.random.default_rng(RNG_SEED)
    pert_inputs = []
    for _ in range(n_draws):
        ch = perturbed_channels(sysm, rng)
        pert_inputs.append((ch, rpa(sysm, ch)))
    rows = []
    spins = ["a", "b"] if not sysm.closed else ["r"]
    for si, chan in enumerate(sysm.chans):
        for p in range(len(chan.e)):
            st = State.of(chan, om, rho, p)
            st_alt = State.of(alt.chans[si], om_alt, rho_alt, p)
            x_ex, z_ex = exact_qp(st)
            e0 = float(st.e[p])
            row = {
                "system": label,
                "spin": spins[si],
                "mo": p,
                "eps": e0,
                "dist": abs(e0 - st.ef),
                "qp_exact": x_ex,
                "z_exact": z_ex,
                "res": {},
            }
            for data in datas:
                for name in cands:
                    if name == "cdwac" and data == "exact":
                        continue
                    ctx = make_ctx(st, data, prs)
                    S = continuation(name, ctx)
                    x, rule = solve(name, S, e0, x_ex, ctx.counts)
                    rec = {
                        "qp": x,
                        "err": x - x_ex,
                        "rule": rule,
                        "counts": dict(ctx.counts),
                    }
                    if name.startswith("cd") and np.isfinite(x):
                        rec["n_cross"] = int(
                            np.sum((st.e > st.ef) & (st.e < x))
                            if x > st.ef
                            else np.sum((st.e < st.ef) & (st.e > x))
                        )
                    if S is not None and np.isfinite(x):
                        # Z of the candidate at its root (for the linear response)
                        h = 1e-6
                        zf = 1.0 / (1.0 - (S(x + h) - S(x - h)) / (2 * h))
                        rec["z"] = zf
                        # node-data conditioning at fixed x: dQP = Z dS(x)
                        ds = []
                        for _ in range(n_draws):
                            Sp = continuation(
                                name, make_ctx(st, data, prs), complex_noise(rng, PERT)
                            )
                            ds.append(zf * (Sp(x) - S(x)) if Sp is not None else np.nan)
                        rec["A_node"] = float(np.sqrt(np.nanmean(np.square(ds))) / PERT)
                        # input conditioning: everything recomputed
                        di = []
                        for ch, (omp, rhop) in pert_inputs:
                            stp = State.of(ch[si], omp, rhop, p)
                            Sp = continuation(name, make_ctx(stp, data, prs))
                            if Sp is None:
                                continue
                            di.append(zf * ((stp.e[p] - e0) + Sp(x) - S(x)))
                        rec["A_input"] = float(np.sqrt(np.mean(np.square(di))) / PERT)
                        # the last-bit pair
                        Sa = continuation(name, make_ctx(st_alt, data, prs))
                        rec["d_pair"] = (
                            float(zf * ((st_alt.e[p] - e0) + Sa(x) - S(x)))
                            if Sa is not None
                            else float("nan")
                        )
                    row["res"][f"{name}@{data}"] = rec
            rows.append(row)
            log(
                f"{label} {spins[si]} mo{p:2d} d={row['dist']:.3f} qp_ex={x_ex:+.8f} "
                + " ".join(
                    f"{k}:{v['err']:+.1e}/A{v.get('A_node', np.nan):.0e}"
                    for k, v in row["res"].items()
                    if k.endswith(datas[-1])
                )
            )
    log(f"{label}: {time.time() - t0:.0f} s")
    return sysm, rows


def ferric_qp(label, sysm, n_quad):
    """ferric's own QP energies (all MOs) at the matched settings, for the
    emulation check. Needs an importable ferric."""
    import ferric

    xyz = str(REPO / "testdata" / "molecules" / "validation" / f"{label}.xyz")
    mult = SYSTEMS[label]
    mol = ferric.Molecule.from_xyz(xyz, charge=0, multiplicity=mult)
    bs, aux = ferric.BasisSet.bundled(BASIS), ferric.BasisSet.bundled(AUX)
    nmo = len(sysm.chans[0].e)
    kw = dict(
        method="g0w0",
        qp_continuation="pade",  # Thiele emulation: pin Pade, not the contour default
        qp_mos=(0, nmo),
        n_quad=n_quad,
        quadrature="gauss-legendre",
        u0=U0,
        trunc_thresh=0.0,
        scf_energy_conv=1e-11,
        scf_density_conv=1e-9,
        scf_max_iter=400,
    )
    if mult == 1:
        r = ferric.run_gw(mol, bs, aux, **kw)
        return {"r": list(map(float, r.eps_qp))}
    r = ferric.run_u_gw(mol, bs, aux, reference="rohf", **kw)
    return {"a": list(map(float, r.eps_qp_a)), "b": list(map(float, r.eps_qp_b))}


def mp_check(st: State, zn_omegas, x, n_draws=8, dps=60):
    """60-digit Thiele through the exact node values, perturbed by 1e-13:
    the amplification without f64 rounding in the fit or the evaluation."""
    import mpmath as mp

    mp.mp.dps = dps
    zn = [mp.mpc(st.ef, w) for w in zn_omegas]
    P, W = st.poles().ravel(), st.w.ravel()

    def sig(z):
        return mp.fsum(mp.mpf(float(w)) / (z - mp.mpf(float(p))) for w, p in zip(W, P))

    f = [sig(z) for z in zn]

    def fit_eval(fv):
        g, a = list(fv), [fv[0]]
        for k in range(1, len(zn)):
            g = [None] * k + [
                (g[k - 1] - g[j]) / ((zn[j] - zn[k - 1]) * g[j])
                for j in range(k, len(zn))
            ]
            a.append(g[k])
        acc = mp.mpc(1)
        for k in range(len(a) - 1, 0, -1):
            acc = 1 + a[k] * (x - zn[k - 1]) / acc
        return (a[0] / acc).real

    base = fit_eval(f)
    rng = np.random.default_rng(7)
    ds = []
    for _ in range(n_draws):
        fp = [
            v * (1 + mp.mpf(PERT) * mp.mpc(*rng.standard_normal(2)) / mp.sqrt(2))
            for v in f
        ]
        ds.append(float(fit_eval(fp) - base))
    return float(base), float(np.sqrt(np.mean(np.square(ds))) / PERT)


def selfcheck():
    """Identities the tables rely on (OH): CD on exact data == exact; the RI
    solve for W(Omega) == the pole form; product rule node error; the
    product-rule emulation of the 18 node values vs the exact ones."""
    sysm = build_system("oh")
    om, rho = rpa(sysm)
    ok = True
    worst_cd = 0.0
    for chan in sysm.chans:
        for p in range(len(chan.e)):
            st = State.of(chan, om, rho, p)
            for x in np.linspace(chan.e.min() - 0.5, chan.e.max() + 0.5, 37):
                if (
                    np.min(np.abs(st.poles() - x)) < 1e-3
                    or np.min(np.abs(chan.e - x)) < 1e-6
                ):
                    continue
                v = cd_sigma(st, None, None, st.w_real, x)
                worst_cd = max(
                    worst_cd, abs(v - st.sigma_exact(x)[0].real) / max(1.0, abs(v))
                )
    print(f"cd_exact: max rel |CD(exact data) - pole sum| = {worst_cd:.1e}")
    ok &= worst_cd < 1e-12
    # W(Omega) by RI solve vs pole form, both channels' L for spin a state
    chan = sysm.chans[0]
    st = State.of(chan, om, rho, 6)
    w_ri = w_real_by_ri_solve(sysm.chans, False, chan.L[:, 6, 7], 0.21)
    w_pole = st.w_real(7, 0.21)
    print(
        f"w_real: RI solve {w_ri:.15e} pole form {w_pole:.15e} diff {w_ri - w_pole:.1e}"
    )
    ok &= abs(w_ri - w_pole) < 1e-12 * max(1, abs(w_pole))
    # product-rule node error at the 18 nodes
    grid = ac_grid()
    zn = chan.ef + 1j * grid[ac_idx(18)]
    for n in (20, 100):
        pr = ProductRule(n)
        e = max(
            np.max(
                np.abs(
                    pr.sigma(
                        State.of(c, om, rho, p),
                        State.of(c, om, rho, p).w_imag(pr.freqs),
                        zn,
                    )
                    - State.of(c, om, rho, p).sigma_exact(zn)
                )
            )
            for c in sysm.chans
            for p in range(len(c.e))
        )
        print(f"product rule n_quad={n}: max |node - exact| = {e:.1e}")
    print("ac_idx(18) =", list(ac_idx(18)))
    ok &= list(ac_idx(18)) == [
        1,
        8,
        14,
        20,
        27,
        33,
        39,
        44,
        50,
        56,
        61,
        66,
        72,
        77,
        81,
        86,
        91,
        95,
    ]
    print("SELFCHECK", "PASS" if ok else "FAIL")
    return ok


def thiele_sensitivity(zn, fn, x):
    """g_k = dC_N(x)/df_k for the Thiele fraction through (zn, fn), by
    forward-mode differentiation of the recursion of pade.rs::fit and the
    bottom-up evaluation of pade.rs::eval (C is holomorphic in each f_k).
    O(N^3) for all k. Returns g (N,)."""
    zn, fn = np.asarray(zn, complex), np.asarray(fn, complex)
    n = len(zn)
    g = fn.copy()
    dg = np.eye(n, dtype=complex)  # dg[k, j] = d g[j] / d f_k
    a, da = [g[0]], [dg[:, 0].copy()]
    for p in range(1, n):
        num = g[p - 1] - g[p:]
        dnum = dg[:, p - 1 : p] - dg[:, p:]
        den = (zn[p:] - zn[p - 1]) * g[p:]
        dden = (zn[p:] - zn[p - 1])[None, :] * dg[:, p:]
        gnew = num / den
        dgnew = (dnum * den - num * dden) / den**2
        g = np.concatenate([g[:p], gnew])
        dg = np.concatenate([dg[:, :p], dgnew], axis=1)
        a.append(g[p])
        da.append(dg[:, p].copy())
    acc, dacc = 1.0 + 0j, np.zeros(n, complex)
    for p in range(n - 1, 0, -1):
        t = x - zn[p - 1]
        dacc = t * (da[p] * acc - a[p] * dacc) / acc**2
        acc = 1.0 + a[p] * t / acc
    return (da[0] * acc - a[0] * dacc) / acc**2


def amplification_estimate(zn, fn, x, z=1.0):
    """The A the port can compute for its own fit: the rms response of the QP
    energy, Z Re dC(x), to a circular complex relative perturbation of unit
    size of every node value, sqrt(sum_k |g_k f_k|^2 / 2) Z."""
    g = thiele_sensitivity(zn, fn, x)
    return z * float(np.sqrt(np.sum(np.abs(g * np.asarray(fn)) ** 2) / 2))


def gate_check(results, systems):
    """A_est (amplification_estimate, no random draws) vs the measured A_node
    of thiele18 for every state, and the CD gate A_est > A_MAX against the
    distance window."""
    d = json.loads(Path(results).read_text())
    prs = {20: ProductRule(20), 100: ProductRule(100)}
    grid = ac_grid()
    ratios, disagree = [], []
    for label in systems:
        sysm = build_system(label)
        om, rho = rpa(sysm)
        spins = ["r"] if sysm.closed else ["a", "b"]
        for si, chan in enumerate(sysm.chans):
            for p in range(len(chan.e)):
                st = State.of(chan, om, rho, p)
                row = next(
                    r
                    for r in d["rows"]
                    if r["system"] == label and r["spin"] == spins[si] and r["mo"] == p
                )
                for data in ("pr20", "pr100"):
                    rec = row["res"][f"thiele18@{data}"]
                    ctx = make_ctx(st, data, prs)
                    zn = st.ef + 1j * grid[ac_idx(18)]
                    fn = ctx.sampler(zn)
                    A = amplification_estimate(zn, fn, rec["qp"], rec.get("z", 1.0))
                    ratios.append(A / rec["A_node"])
                    gate = A > A_MAX
                    if gate != (row["dist"] > WINDOW_HA):
                        disagree.append((label, spins[si], p, data, row["dist"], A))
    r = np.array(ratios)
    print(
        f"A_est / A_node over {len(r)} (state, data): median {np.median(r):.2f}, "
        f"min {r.min():.2f}, max {r.max():.2f}"
    )
    print(
        f"states where the gate A_est > {A_MAX:.0e} and the {WINDOW_HA} Ha window disagree:"
    )
    for t in disagree:
        print(f"  {t[0]} {t[1]} mo{t[2]} {t[3]} dist {t[4]:.3f} A_est {t[5]:.1e}")


BANDS = (("in", 0.0, WINDOW_HA), ("mid", WINDOW_HA, 1.5), ("far", 1.5, 1e9))


def report(path):
    """Tables from a results JSON: per candidate@data, worst-case over states in
    each distance band (|eps_p - eps_F| < 0.6, 0.6..1.5, > 1.5 Ha) of A_node,
    A_input, |d_pair| and |err|, the cost counts, the golden shifts against
    thiele18 on the same data, the emulation check against ferric, and X."""
    files = [json.loads(Path(p).read_text()) for p in path.split(",")]
    d = files[0]
    rows = d["rows"]
    index = {(r["system"], r["spin"], r["mo"]): r for r in rows}
    for extra in files[1:]:  # later files override candidate@data entries
        for r in extra["rows"]:
            index[(r["system"], r["spin"], r["mo"])]["res"].update(r["res"])
    keys = sorted(
        {k for r in rows for k in r["res"]},
        key=lambda k: (k.split("@")[1], CANDIDATES.index(k.split("@")[0])),
    )

    def worst(k, f, lo, hi):
        v = [f(r["res"][k]) for r in rows if k in r["res"] and lo <= r["dist"] < hi]
        v = [abs(x) for x in v if x is not None and np.isfinite(x)]
        return max(v) if v else float("nan")

    def med(k, c):
        v = [r["res"][k]["counts"].get(c, 0) for r in rows if k in r["res"]]
        return (float(np.median(v)), max(v)) if v else (0, 0)

    print(
        "candidate@data      | A_node in/mid/far      | A_input in/mid/far     |"
        " d_pair in/mid/far        | err in/mid/far           | Sigma(iw) evals, W(Om) med/max"
    )
    for k in keys:
        cols = []
        for f in (
            lambda q: q.get("A_node"),
            lambda q: q.get("A_input"),
            lambda q: q.get("d_pair"),
            lambda q: q["err"],
        ):
            cols.append("/".join(f"{worst(k, f, lo, hi):.0e}" for _, lo, hi in BANDS))
        si, wr = med(k, "sigma_imag"), med(k, "w_real")
        print(
            f"{k:19s} | {cols[0]:22s} | {cols[1]:22s} | {cols[2]:24s} | {cols[3]:24s} |"
            f" {si[0]:.0f}, {wr[0]:.0f}/{wr[1]:.0f}"
        )
    print("\nworst |err| per system inside the window (golden-relevant):")
    for k in keys:
        per = {}
        for r in rows:
            if k in r["res"] and r["dist"] < WINDOW_HA:
                per[r["system"]] = max(per.get(r["system"], 0), abs(r["res"][k]["err"]))
        print(f"  {k:19s} " + "  ".join(f"{s}:{v:.1e}" for s, v in per.items()))
    print("\ngolden shift QP(candidate) - QP(thiele18), same data, inside the window:")
    for data in ("pr20", "pr100"):
        for name in CANDIDATES[1:]:
            per = {}
            for r in rows:
                a, b = r["res"].get(f"{name}@{data}"), r["res"].get(f"thiele18@{data}")
                if a and b and r["dist"] < WINDOW_HA:
                    per[r["system"]] = max(
                        per.get(r["system"], 0), abs(a["qp"] - b["qp"])
                    )
            if per:
                print(
                    f"  {name}@{data:6s} "
                    + "  ".join(f"{s}:{v:.1e}" for s, v in per.items())
                )
    for key, fr in d.get("ferric", {}).items():
        label, data = key.split("@")
        dev = {"in": 0.0, "out": 0.0}
        for spin, qps in fr.items():
            for r in rows:
                if r["system"] == label and r["spin"] == spin:
                    rec = r["res"].get(f"thiele18@{data}")
                    if rec:
                        b = "in" if r["dist"] < WINDOW_HA else "out"
                        dev[b] = max(dev[b], abs(rec["qp"] - qps[r["mo"]]))
        print(
            f"emulation vs ferric {key}: max |thiele18 - ferric| in {dev['in']:.1e}"
            f" out {dev['out']:.1e}"
        )
    for m in d.get("mp", []):
        print(
            f"mp OH {m['spin']} mo{m['mo']} dist {m['dist']:.2f}: A_mp {m['A_mp']:.1e}"
            f" A_f64 {m['A_f64']:.1e}"
        )
    # X: log10 A_node of thiele18 vs distance, valence states (dist < 5 Ha)
    for data in ("pr20", "pr100", "exact"):
        pts = [
            (r["dist"], r["res"][f"thiele18@{data}"].get("A_node"))
            for r in rows
            if f"thiele18@{data}" in r["res"] and r["dist"] < 5
        ]
        pts = [(x, np.log10(a)) for x, a in pts if a and np.isfinite(a)]
        if len(pts) < 3:
            continue
        x, y = np.array(pts).T
        k, c = np.polyfit(x, y, 1)
        print(
            f"thiele18@{data}: log10 A = {c:.2f} + {k:.2f} dist (fit over {len(x)} states);"
            f" max A at dist < 0.6: {10 ** y[x < 0.6].max():.1e}; min A at dist > 0.6:"
            f" {10 ** y[x > 0.6].min():.1e}"
        )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="oh,ch3,h2o")
    ap.add_argument("--data", default="exact,pr20,pr100")
    ap.add_argument("--cands", default=",".join(CANDIDATES))
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--ferric", action="store_true")
    ap.add_argument("--mp", action="store_true", help="60-digit A check, OH")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument(
        "--report", metavar="JSON", help="print the tables of a results file"
    )
    ap.add_argument(
        "--gate", metavar="JSON", help="A_est vs measured A, and the CD gate"
    )
    ap.add_argument(
        "--out", default=str(REPO / "scripts/queue/out/gwcont/results.json")
    )
    a = ap.parse_args(argv)
    if a.selfcheck:
        return 0 if selfcheck() else 1
    if a.report:
        report(a.report)
        return 0
    if a.gate:
        gate_check(a.gate, a.systems.split(","))
        return 0
    out = {
        "meta": {
            "basis": BASIS,
            "aux": AUX,
            "pert": PERT,
            "draws": a.draws,
            "window_ha": WINDOW_HA,
        },
        "rows": [],
        "ferric": {},
        "mp": [],
    }
    logf = open(Path(a.out).with_suffix(".log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    datas, cands = a.data.split(","), a.cands.split(",")
    for label in a.systems.split(","):
        sysm, rows = run_system(label, datas, cands, a.draws, log)
        out["rows"] += rows
        out["meta"][f"e_scf_{label}"] = sysm.e_scf
        if a.ferric:
            for nq in (20, 100):
                out["ferric"][f"{label}@pr{nq}"] = ferric_qp(label, sysm, nq)
        if a.mp and label == "oh":
            om, rho = rpa(sysm)
            for si, chan in enumerate(sysm.chans):
                for p in range(len(chan.e)):
                    st = State.of(chan, om, rho, p)
                    row = next(
                        r for r in rows if r["spin"] == "ab"[si] and r["mo"] == p
                    )
                    x = row["res"]["thiele18@exact"]["qp"]
                    if not np.isfinite(x):
                        continue
                    v, A = mp_check(st, ac_grid()[ac_idx(18)], x)
                    out["mp"].append(
                        {
                            "spin": "ab"[si],
                            "mo": p,
                            "dist": row["dist"],
                            "A_mp": A,
                            "A_f64": row["res"]["thiele18@exact"].get("A_node"),
                        }
                    )
                    log(
                        f"mp oh {'ab'[si]} mo{p}: A_mp {A:.2e} A_f64 "
                        f"{row['res']['thiele18@exact'].get('A_node'):.2e}"
                    )
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
