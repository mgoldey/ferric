"""Response pieces: `XcFunctional.response`, `AoIntegrals.cphf` / `ucphf`.

Anchors are independent constructions:

* the RHF orbital-Hessian action equals the dense (A + B) assembled from
  `ao2mo` integrals, 4(ai|bj) - (ab|ij) - (aj|bi) + (e_a - e_i);
* the f_xc kernel equals a finite difference of V_xc (closed and polarized),
  including the tau-only meta-GGAs, and its quadratic form equals a second
  finite difference of E_xc;
* static polarizabilities from `solve` equal finite-field second derivatives
  of `run_rhf` / `run_dft` / `run_uhf` energies (field H' = +F.r);
* the open-shell solver at U_a = U_b on a closed shell equals the closed one.
"""

from __future__ import annotations

import numpy as np
import pytest

import ferric

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
NH2_ASYM = "3\n\nN 0 0 0\nH 0.12 0.80 0.60\nH -0.05 -0.74 0.52\n"
# Range-separated: erfc AND erf exact exchange, mix (0.158, 1.0, 0.3).
WB97X = "HYB_GGA_XC_WB97X"
# RI-J pinned to the f64 tensor: these compare against finite differences or
# f64 references at bars below an f32 tensor's effect
# (site/src/reference/scf-options.md, "RI-J tensor precision").
TIGHT = {"energy_conv": 1e-11, "density_conv": 1e-10, "ri_j_precision": "f64"}
EXACT_JK = {"df_j_aux": "none", "df_k_aux": "none"}
_RNG = np.random.default_rng(3)


def _ints(xyz, basis, multiplicity=1):
    mol = ferric.Molecule.from_xyz_string(xyz, multiplicity=multiplicity)
    bs = ferric.BasisSet.bundled(basis)
    return mol, bs, ferric.AoIntegrals(mol, bs)


def _canonical(ints, f):
    w, v = np.linalg.eigh(ints.overlap())
    x = v / np.sqrt(w)
    e, c = np.linalg.eigh(x.T @ f @ x)
    return e, x @ c


def _rhf_mos(mol, bs, ints):
    d = ferric.run_rhf(mol, bs, **TIGHT).density()
    j, k = ints.jk(d)
    return _canonical(ints, ints.hcore() + j - 0.5 * k)


def _rks_mos(mol, bs, ints, xc):
    d = ferric.run_dft(mol, bs, functional=xc.name, **EXACT_JK, **TIGHT).density()
    c_sr, c_lr, omega = xc.exchange_mix
    j, k = ints.jk(d)
    f = ints.hcore() + j - 0.5 * c_sr * k + xc.eval(d)[1]
    return _canonical(ints, f)


def test_rhf_matvec_equals_the_dense_orbital_hessian():
    mol, bs, ints = _ints(WATER, "sto-3g")
    e, c = _rhf_mos(mol, bs, ints)
    no = ints.nelec // 2
    co, cv = c[:, :no], c[:, no:]
    aibj = ints.ao2mo(cv, co, cv, co)
    abij = ints.ao2mo(cv, cv, co, co)
    ab = 4 * aibj - abij.transpose(0, 2, 1, 3) - aibj.transpose(0, 3, 2, 1)
    nv = cv.shape[1]
    denom = e[no:, None] - e[None, :no]
    ab = ab.reshape(nv * no, nv * no) + np.diag(denom.ravel())
    cphf = ints.cphf(c, list(e), no)
    u = _RNG.standard_normal((nv, no))
    np.testing.assert_allclose(cphf.matvec(u).ravel(), ab @ u.ravel(), atol=1e-10)
    b = _RNG.standard_normal((nv, no))
    np.testing.assert_allclose(
        cphf.solve(b, tol=1e-11),
        np.linalg.solve(ab, b.ravel()).reshape(nv, no),
        atol=1e-9,
    )


def test_rhf_solve_converges_past_the_absolute_screen():
    """(A + B) U is linear down to the CG's shrinking directions.

    The exact J/K of the matvec screen quartets by bound * max|D| < 1e-14 on
    the response density normalized to max|D| in (1/2, 1], so A(sU) = s A(U)
    to round-off: |A U| is 42 here (max element) and the two differ by 4.5e-14
    (MEASURED 2026-11-13), a few hundred ulps of |A U|; bar 1e-12. A screen on the bare
    density drops the two-electron part as max|D| falls below 1e-14 / bound,
    a change of order |A U| itself. The solve at tol 1e-13 then reaches its
    tolerance instead of reading the sign of a round-off curvature; the true
    residual |A x - b| is the recurrence residual plus the drift of CG's
    updated residual, bar 1e-12. The screen also sets how symmetric (A + B)
    is, which bounds that drift: 1.1e-13 to 1.5e-13 on 1, 2 and 4 threads
    (MEASURED 2026-12-19); at the earlier 1e-12 screen, 4.6e-13 to 6.3e-12,
    depending on which quartets the SCF's thread count put on either side.
    """
    mol, bs, ints = _ints(WATER, "cc-pvdz")
    e, c = _rhf_mos(mol, bs, ints)
    no = ints.nelec // 2
    cphf = ints.cphf(c, list(e), no)
    u = _RNG.standard_normal((c.shape[1] - no, no))
    au = cphf.matvec(u)
    for s in (1e-8, 1e-13):
        np.testing.assert_allclose(cphf.matvec(s * u) / s, au, rtol=0, atol=1e-12)
    for r in ints.dipole():
        rhs = -c[:, no:].T @ r @ c[:, :no]
        x = cphf.solve(rhs, tol=1e-13, max_iter=200)
        assert np.abs(cphf.matvec(x) - rhs).max() < 1e-12
    # tol = 0 cannot be met: the residual underflows instead (MEASURED:
    # 1.9e-99 after 100 iterations, 0/0 in the CG coefficients at 167).
    with pytest.raises(ValueError, match="tol must be positive"):
        cphf.solve(rhs, tol=0.0)


@pytest.mark.parametrize(
    "functional", ["PBE", "B3LYP", WB97X, "r2SCAN", "SCAN", "TPSS", "wB97X-V"]
)
def test_xc_kernel_is_the_derivative_of_vxc(functional):
    mol, bs, ints = _ints(NH2_ASYM, "6-31g", multiplicity=2)
    xc = ints.xc_functional(functional)
    r = ferric.run_uhf(mol, bs, **TIGHT)
    da, db = r.density_alpha(), r.density_beta()
    n, h = ints.nao, 1e-4
    x = 1e-2 * _RNG.standard_normal((n, n))
    x = x + x.T
    y = 1e-2 * _RNG.standard_normal((n, n))
    y = y + y.T
    v1 = xc.response(da + db, x)
    fd = (xc.eval(da + db + h * x)[1] - xc.eval(da + db - h * x)[1]) / (2 * h)
    np.testing.assert_allclose(v1, fd, atol=1e-7)
    va, vb = xc.response_polarized(da, db, x, y)
    p = xc.eval_polarized(da + h * x, db + h * y)
    m = xc.eval_polarized(da - h * x, db - h * y)
    np.testing.assert_allclose(va, (p[1] - m[1]) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(vb, (p[2] - m[2]) / (2 * h), atol=1e-7)


@pytest.mark.parametrize("functional", ["PBE", "r2SCAN"])
def test_xc_kernel_quadratic_form_is_the_second_derivative_of_exc(functional):
    # Independent of V_xc's assembly: only E_xc enters the finite difference,
    # so a tau factor shared by V_xc and the kernel would show up here.
    rng = np.random.default_rng(11)
    mol, bs, ints = _ints(NH2_ASYM, "6-31g", multiplicity=2)
    xc = ints.xc_functional(functional)
    r = ferric.run_uhf(mol, bs, **TIGHT)
    da, db = r.density_alpha(), r.density_beta()
    # The error of this second difference is the rounding noise of E_xc divided
    # by h**2, not the truncation: r2SCAN gave 4.4e-6 (PBE 7.2e-6) relative at
    # h = 1e-3, 1.1e-5 on a CI runner, and 3e-7 (2e-8) at h = 4e-3, where the
    # truncation (h**2) is still far below the bar.
    n, h = ints.nao, 4e-3
    x = 1e-2 * rng.standard_normal((n, n))
    x = x + x.T
    y = 1e-2 * rng.standard_normal((n, n))
    y = y + y.T
    d = da + db
    e = [xc.eval(d + k * h * x)[0] for k in (-1, 0, 1)]
    fd = (e[2] - 2 * e[1] + e[0]) / h**2
    q = np.sum(x * xc.response(d, x))
    assert abs(fd - q) < 1e-5 * abs(q)
    ep = [xc.eval_polarized(da + k * h * x, db + k * h * y)[0] for k in (-1, 0, 1)]
    fd = (ep[2] - 2 * ep[1] + ep[0]) / h**2
    va, vb = xc.response_polarized(da, db, x, y)
    q = np.sum(x * va) + np.sum(y * vb)
    assert abs(fd - q) < 1e-5 * abs(q)


def _alpha_closed(ints, cphf, c, no):
    dip = ints.dipole()
    co, cv = c[:, :no], c[:, no:]
    alpha = np.zeros((3, 3))
    for y in range(3):
        d1 = cphf.density(cphf.solve(-(cv.T @ dip[y] @ co), tol=1e-11))
        for x in range(3):
            alpha[x, y] = -np.sum(d1 * dip[x])
    return alpha


def _alpha_zz_finite_field(run):
    """-d2E/dF_z2, Richardson-extrapolated over F and 2F."""

    def second(f):
        return (run((0, 0, f)) - 2 * run(None) + run((0, 0, -f))) / f**2

    f = 2e-3
    return -(4 * second(f) - second(2 * f)) / 3


def test_rhf_polarizability_matches_finite_field():
    mol, bs, ints = _ints(WATER, "6-31g")
    e, c = _rhf_mos(mol, bs, ints)
    no = ints.nelec // 2
    alpha = _alpha_closed(ints, ints.cphf(c, list(e), no), c, no)
    np.testing.assert_allclose(alpha, alpha.T, atol=1e-8)

    def run(field):
        kw = {"external_field": field} if field else {}
        return ferric.run_rhf(mol, bs, **kw, **TIGHT).energy

    assert abs(alpha[2, 2] - _alpha_zz_finite_field(run)) < 1e-5 * abs(alpha[2, 2])


@pytest.mark.parametrize("functional", ["PBE", "B3LYP", "r2SCAN"])
def test_rks_polarizability_matches_finite_field(functional):
    mol, bs, ints = _ints(WATER, "6-31g")
    xc = ints.xc_functional(functional)
    e, c = _rks_mos(mol, bs, ints, xc)
    no = ints.nelec // 2
    alpha = _alpha_closed(ints, ints.cphf(c, list(e), no, xc=xc), c, no)

    def run(field):
        kw = {"external_field": field} if field else {}
        return ferric.run_dft(
            mol, bs, functional=functional, **kw, **EXACT_JK, **TIGHT
        ).total_energy

    assert abs(alpha[2, 2] - _alpha_zz_finite_field(run)) < 1e-4 * abs(alpha[2, 2])


def test_uhf_polarizability_matches_finite_field():
    mol, bs, ints = _ints(NH2_ASYM, "6-31g", multiplicity=2)
    r = ferric.run_uhf(mol, bs, **TIGHT)
    da, db = r.density_alpha(), r.density_beta()
    h = ints.hcore()
    j, _ = ints.jk(da + db)
    frames = []
    for dsig, nsig in ((da, 5), (db, 4)):
        e, c = _canonical(ints, h + j - ints.jk(dsig)[1])
        frames.append((e, c, nsig))
    (ea, ca, na), (eb, cb, nb) = frames
    ucphf = ints.ucphf(ca, cb, list(ea), list(eb), na, nb)
    dz = ints.dipole()[2]
    rhs = [-(c[:, n:].T @ dz @ c[:, :n]) for _, c, n in frames]
    d1a, d1b = ucphf.density(*ucphf.solve(*rhs, tol=1e-11))
    alpha_zz = -np.sum((d1a + d1b) * dz)

    def run(field):
        kw = {"external_field": field} if field else {}
        return ferric.run_uhf(mol, bs, **kw, **TIGHT).energy

    assert abs(alpha_zz - _alpha_zz_finite_field(run)) < 1e-5 * abs(alpha_zz)


def _numpy_uks(ints, xc, h, guess, nocc):
    """UKS on `h + veff_polarized` with DIIS, from `guess` densities.

    Returns (energy, [(e, c, n) per spin]) at the converged densities."""
    s = ints.overlap()
    w, u = np.linalg.eigh(s)
    x = u / np.sqrt(w)
    ds = list(guess)
    focks, errs = [], []
    e_old = None
    for _ in range(200):
        e2, va, vb = ints.veff_polarized(*ds, xc=xc)
        e = np.sum((ds[0] + ds[1]) * h) + e2
        fs = [h + va, h + vb]
        err = np.concatenate(
            [(x.T @ (f @ d @ s - s @ d @ f) @ x).ravel() for f, d in zip(fs, ds)]
        )
        if e_old is not None and abs(e - e_old) < 1e-12 and np.abs(err).max() < 1e-8:
            break
        e_old = e
        focks.append(fs)
        errs.append(err)
        focks, errs = focks[-8:], errs[-8:]
        m = len(errs)
        b = -np.ones((m + 1, m + 1))
        b[m, m] = 0.0
        b[:m, :m] = [[ei @ ej for ej in errs] for ei in errs]
        rhs = np.zeros(m + 1)
        rhs[m] = -1.0
        coef = np.linalg.lstsq(b, rhs, rcond=None)[0][:m]
        fs = [sum(cf * fk[i] for cf, fk in zip(coef, focks)) for i in range(2)]
        ds = []
        for f, n in zip(fs, nocc):
            _, c = np.linalg.eigh(x.T @ f @ x)
            c = x @ c
            ds.append(c[:, :n] @ c[:, :n].T)
    else:
        pytest.fail("numpy UKS did not converge")
    frames = []
    for f, n in zip(fs, nocc):
        ev, c = np.linalg.eigh(x.T @ f @ x)
        frames.append((ev, x @ c, n))
    return e, frames


def test_uks_meta_gga_polarizability_matches_finite_field():
    # Open-shell end to end for the tau kernel: ucphf(xc="r2SCAN") against
    # -d2E/dF2 of a numpy UKS on hcore + F z + veff_polarized (exact J).
    mol, bs, ints = _ints(NH2_ASYM, "6-31g", multiplicity=2)
    xc = ints.xc_functional("r2SCAN")
    dz = ints.dipole()[2]
    r = ferric.run_uhf(mol, bs, **TIGHT)
    guess = (r.density_alpha(), r.density_beta())
    nocc = (5, 4)

    def energy(field):
        f = 0.0 if field is None else field[2]
        return _numpy_uks(ints, xc, ints.hcore() + f * dz, guess, nocc)[0]

    _, frames = _numpy_uks(ints, xc, ints.hcore(), guess, nocc)
    (ea, ca, na), (eb, cb, nb) = frames
    ucphf = ints.ucphf(ca, cb, list(ea), list(eb), na, nb, xc=xc)
    rhs = [-(c[:, n:].T @ dz @ c[:, :n]) for _, c, n in frames]
    d1a, d1b = ucphf.density(*ucphf.solve(*rhs, tol=1e-11))
    alpha_zz = -np.sum((d1a + d1b) * dz)
    assert abs(alpha_zz - _alpha_zz_finite_field(energy)) < 1e-4 * abs(alpha_zz)


@pytest.mark.parametrize("functional", [None, "PBE", "r2SCAN"])
def test_open_shell_response_at_equal_spins_equals_closed(functional):
    mol, bs, ints = _ints(WATER, "6-31g")
    xc = ints.xc_functional(functional) if functional else None
    e, c = _rks_mos(mol, bs, ints, xc) if xc else _rhf_mos(mol, bs, ints)
    no = ints.nelec // 2
    cphf = ints.cphf(c, list(e), no, xc=xc)
    ucphf = ints.ucphf(c, c, list(e), list(e), no, no, xc=xc)
    u = _RNG.standard_normal((c.shape[1] - no, no))
    ra, rb = ucphf.matvec(u, u)
    np.testing.assert_allclose(ra, cphf.matvec(u), atol=1e-9)
    np.testing.assert_allclose(rb, ra, atol=1e-12)
    da, db = ucphf.density(u, u)
    np.testing.assert_allclose(da + db, cphf.density(u), atol=1e-12)


def test_response_refusals():
    mol, bs, ints = _ints(WATER, "sto-3g")
    e, c = _rhf_mos(mol, bs, ints)
    no = ints.nelec // 2
    # The tau-only meta-GGAs and VV10 now have a kernel.
    ints.cphf(c, list(e), no, xc=ints.xc_functional("SCAN"))
    ints.cphf(c, list(e), no, xc=ints.xc_functional("wB97X-V"))
    with pytest.raises(ValueError, match="nocc"):
        ints.cphf(c, list(e), c.shape[1])
    cphf = ints.cphf(c, list(e), no)
    with pytest.raises(ValueError, match=r"\(nvir, nocc\)"):
        cphf.matvec(np.zeros((no, c.shape[1] - no)))
    with pytest.raises(ValueError, match="positive"):
        ints.cphf(c, list(e[::-1]), no)


# ── density-fitted response (cphf/ucphf aux=) ──

AUX = "cc-pvdz-ri"
DF = {"df_j_aux": AUX, "df_k_aux": AUX}


def _df_ks_fock(ints, aux, xc, d):
    """h + J_fit - 0.5 * mix K_fit (+ V_xc): the Fock of an aux-fitted SCF."""
    c_sr, c_lr, omega = xc.exchange_mix if xc else (1.0, 1.0, 0.0)
    f = ints.hcore() + ints.df_jk(aux).j(d)
    if omega > 0:
        k = c_sr * ints.df_jk(aux, "erfc", omega=omega).k(d) + c_lr * ints.df_jk(
            aux, "erf", omega=omega
        ).k(d)
    else:
        k = c_sr * ints.df_jk(aux).k(d)
    f = f - 0.5 * k
    if xc:
        f = f + xc.eval(d)[1]
    return f


def test_df_rhf_matvec_equals_the_df_jk_assembly():
    mol, bs, ints = _ints(WATER, "6-31g")
    aux = ferric.BasisSet.bundled(AUX)
    d = ferric.run_rhf(mol, bs, **DF, **TIGHT).density()
    e, c = _canonical(ints, _df_ks_fock(ints, aux, None, d))
    no = ints.nelec // 2
    cphf = ints.cphf(c, list(e), no, aux=aux)
    u = _RNG.standard_normal((c.shape[1] - no, no))
    d1 = cphf.density(u)
    j, k = ints.df_jk(aux).jk(d1)
    ref = (e[no:, None] - e[None, :no]) * u + c[:, no:].T @ (j - 0.5 * k) @ c[:, :no]
    np.testing.assert_allclose(cphf.matvec(u), ref, atol=1e-10)
    # The fit is in use: the exact response differs.
    assert np.abs(ints.cphf(c, list(e), no).matvec(u) - ref).max() > 1e-6


@pytest.mark.parametrize("functional", [None, "B3LYP", WB97X])
def test_df_closed_polarizability_matches_finite_field(functional):
    mol, bs, ints = _ints(WATER, "6-31g")
    aux = ferric.BasisSet.bundled(AUX)
    xc = ints.xc_functional(functional) if functional else None

    def scf(field=None):
        kw = {"external_field": field} if field else {}
        if functional:
            return ferric.run_dft(mol, bs, functional=functional, **kw, **DF, **TIGHT)
        return ferric.run_rhf(mol, bs, **kw, **DF, **TIGHT)

    e, c = _canonical(ints, _df_ks_fock(ints, aux, xc, scf().density()))
    no = ints.nelec // 2
    alpha = _alpha_closed(ints, ints.cphf(c, list(e), no, xc=xc, aux=aux), c, no)

    def energy(field):
        r = scf(field)
        return r.total_energy if functional else r.energy

    assert abs(alpha[2, 2] - _alpha_zz_finite_field(energy)) < 1e-4 * abs(alpha[2, 2])


def test_df_uhf_polarizability_matches_finite_field():
    mol, bs, ints = _ints(NH2_ASYM, "6-31g", multiplicity=2)
    aux = ferric.BasisSet.bundled(AUX)
    df = ints.df_jk(aux)
    r = ferric.run_uhf(mol, bs, **DF, **TIGHT)
    da, db = r.density_alpha(), r.density_beta()
    h, j = ints.hcore(), df.j(da + db)
    frames = []
    for dsig, nsig in ((da, 5), (db, 4)):
        e, c = _canonical(ints, h + j - df.k(dsig))
        frames.append((e, c, nsig))
    (ea, ca, na), (eb, cb, nb) = frames
    ucphf = ints.ucphf(ca, cb, list(ea), list(eb), na, nb, aux=aux)
    dz = ints.dipole()[2]
    rhs = [-(c[:, n:].T @ dz @ c[:, :n]) for _, c, n in frames]
    d1a, d1b = ucphf.density(*ucphf.solve(*rhs, tol=1e-11))
    alpha_zz = -np.sum((d1a + d1b) * dz)

    def run(field):
        kw = {"external_field": field} if field else {}
        return ferric.run_uhf(mol, bs, **kw, **DF, **TIGHT).energy

    assert abs(alpha_zz - _alpha_zz_finite_field(run)) < 1e-5 * abs(alpha_zz)


def test_vv10_polarizability_matches_the_finite_field_dipole():
    # wB97X-V: range-separated exchange + VV10. CPKS gives the response of
    # the SCF density under the Fock map the SCF uses, so the anchor is the
    # finite-field derivative of the SCF dipole, alpha_zz = -d Tr[D z]/dF_z
    # (H' = +F.r). V_nl is exactly dE_nl/dD (test_xc_blocks.py), so the energy
    # route -d2E/dF2 equals it too; both are checked.
    # ferric builds RSH exchange only via RI-K, so everything is RI-JK.
    mol, bs, ints = _ints(WATER, "6-31g")
    aux = ferric.BasisSet.bundled(AUX)
    xc = ints.xc_functional("wB97X-V")
    d0 = ferric.run_dft(mol, bs, functional="wB97X-V", **DF, **TIGHT).density()
    e, c = _canonical(ints, ints.hcore() + ints.veff(d0, xc=xc, aux=aux)[1])
    no = ints.nelec // 2
    alpha = _alpha_closed(ints, ints.cphf(c, list(e), no, xc=xc, aux=aux), c, no)
    np.testing.assert_allclose(alpha, alpha.T, atol=1e-7)
    z = ints.dipole()[2]

    def run(field):
        kw = {"external_field": field} if field else {}
        return ferric.run_dft(mol, bs, functional="wB97X-V", **kw, **DF, **TIGHT)

    def dip_slope(f):
        lo, hi = run((0, 0, -f)).density(), run((0, 0, f)).density()
        return -np.sum((hi - lo) * z) / (2 * f)

    ff = (4 * dip_slope(1e-3) - dip_slope(2e-3)) / 3
    assert abs(alpha[2, 2] - ff) < 1e-8 * abs(alpha[2, 2]), (alpha[2, 2], ff)
    # The kernel without its VV10 part would miss this by far more.
    no_vv10 = ints.xc_functional(WB97X)
    alpha_wo = _alpha_closed(
        ints, ints.cphf(c, list(e), no, xc=no_vv10, aux=aux), c, no
    )
    assert abs(alpha_wo[2, 2] - ff) > 10 * abs(alpha[2, 2] - ff)
    energy = _alpha_zz_finite_field(lambda f: run(f).total_energy)
    # Bar 2e-8 relative: the Richardson pair (F, 2F) = (2e-3, 4e-3) a.u. is
    # noise-limited, not truncation-limited. The same estimate at F = 1e-3
    # misses by 1.2e-7 absolute and the noise scales as 1/F^2, so 3e-8 absolute
    # (6.5e-9 relative) at F = 2e-3; the bar is 3x that. Measured 8.7e-10.
    # With the sigma < 1e-8 gate on d(omega_0)/d(sigma) restored in vv10.rs the
    # energy route misses by 5.1e-5 and the dipole route by 1.3e-5.
    assert abs(alpha[2, 2] - energy) < 2e-8 * abs(alpha[2, 2])
