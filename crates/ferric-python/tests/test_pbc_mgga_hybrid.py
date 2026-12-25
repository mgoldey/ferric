"""Periodic global hybrid meta-GGAs SCAN0 and TPSSh through the bindings (#492).

The library gates (`resolve_periodic_functional_mgga`, `check_deriv_functional`,
`check_gamma_rks_request`) were the only refusal, so lifting them there flips
the bindings with no binding change; this file checks the BINDING:

* ENERGY pins: the binding reaches the library energy of the CLI anchors
  (crates/ferric-cli/tests/periodic_mgga_hybrid_energy.rs and
  periodic_mgga_hybrid_open_energy.rs, which assert CLI == library bit for
  bit; H2 for the closed shell, the H3 doublet for UKS / ROKS, a 4 Bohr cube,
  STO-3G, omega 0.8 Bohr^-1, XC grid 20x50 with a 14 Bohr cutoff, the Gamma
  point or a Gamma-centred 1x1x2 mesh). The binding builds its geometry from
  Bohr * 0.529..., the CLI test from 12-decimal Angstrom, so the bar is
  LIB_BAR = 5e-13; every sibling (the pure parent SCAN / TPSS, CAM-B3LYP for LC-TMLYP) is >= 3e-3 away.
* FORCE / STRESS (closed shell, dense J/K): the analytic force of the k-point
  and Gamma routes against a central FD of the binding's OWN energy
  (the oracle the pins above cannot be), and the 1x1x1 mesh against the Gamma
  route.
* The refusals that stay: the other hybrid meta-GGAs, a split with an
  open-shell hybrid meta-GGA, open-shell LC-TMLYP at the Gamma point on RS-GDF
  (the closed-shell RS-GDF derivatives are test_pbc_mgga_hybrid_rsgdf_derivs.py,
  the open-shell ones test_pbc_open_mgga_hybrid_derivs.py, #731).
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import (  # noqa: E402,F401  (fixtures re-exported)
    BOHR_IN_ANGSTROM,
    OMEGA,
    _fd,
    _lat,
    _mol,
)


LC_NAME = "HYB_MGGA_XC_LC_TMLYP"
CAM_NAME = "HYB_GGA_XC_CAM_B3LYP"


@pytest.fixture(scope="module")
def basis():
    # The bundled STO-3G the CLI anchors read (not PySCF's digits).
    return ferric.BasisSet.bundled("sto-3g")


H2 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5)]
H3 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5), (0.3, 1.9, 0.4)]
GRID = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
KSCF = dict(energy_conv=1e-12, grad_conv=1e-9, max_iter=200)
GSCF = dict(density_conv=1e-10)
LIB_BAR = 5e-13

# Library energies of the CLI anchors (measured 2026-11-30; CLI == library bit
# for bit in periodic_mgga_hybrid_energy.rs / periodic_mgga_hybrid_open_energy.rs).
LIB = {
    "krks-scan0": -1.361495381351234,
    "krks-tpssh": -1.3566369613725953,
    "grks-scan0": -1.5951679355133377,
    "grks-tpssh": -1.5763675860390762,
    "kuks-scan0": -1.6400906317314186,
    "kroks-scan0": -1.6391518780541203,
    "guks-scan0": -1.5783330213721003,
    "groks-scan0": -1.576581727341162,
    # Open-shell TPSSh and LC-TMLYP (#492): CLI == library bit for bit in
    # periodic_mgga_hybrid_open_energy.rs.
    "kuks-tpssh": -1.6316870248462028,
    "kroks-tpssh": -1.6308309156765062,
    "guks-tpssh": -1.5539255183286722,
    "groks-tpssh": -1.5524639423038635,
    "kuks-lctmlyp": -1.6231893437796487,
    "kroks-lctmlyp": -1.6225409313040937,
    "guks-lctmlyp": -1.5573791320843304,
    "groks-lctmlyp": -1.5561958191606364,
    # HYB_MGGA_XC_LC_TMLYP, the range-separated meta-GGA (energy only).
    "krks-lctmlyp": -1.3537761421451653,
    "grks-lctmlyp": -1.5826612677995917,
    # M06-2X and r2SCAN0 (#731, closed-shell energies, PySCF-pinned in
    # pbc_mgga_hybrid_more.rs; CLI == library bit for bit in
    # periodic_mgga_hybrid_energy.rs). The H2 cube has alpha = 0 everywhere, so
    # r2SCAN0 equals SCAN0 here (the triclinic PySCF rows separate them).
    "krks-m062x": -1.359449189315567,
    "krks-r2scan0": -1.361101153553595,
    "grks-m062x": -1.6013311518473048,
    "grks-r2scan0": -1.5951679355133377,
}
# The pure parents on the same inputs (siblings that must differ).
SIB = {
    "krks-scan0": -1.348885177084525,
    "krks-tpssh": -1.3505906123093259,
    "grks-scan0": -1.5604555476784934,
    "grks-tpssh": -1.5604979122405709,
    # CAM-B3LYP on the same inputs (the range-separated sibling).
    "krks-lctmlyp": -1.3571073223562133,
    "grks-lctmlyp": -1.5933761057195712,
    # M06-2X: SCAN0 (another hybrid meta-GGA); r2SCAN0: the pure parent r2SCAN.
    "krks-m062x": -1.361495381351234,
    "krks-r2scan0": -1.3483381646072052,
    "grks-m062x": -1.5951679355133377,
    "grks-r2scan0": -1.5604555476784934,
}


def _check(tag, r):
    d = r.energy - LIB[tag]
    print(f"{tag}: binding - library {d:.2e} ({r.energy!r})")
    assert r.converged
    assert abs(d) < LIB_BAR
    if tag in SIB:
        assert abs(r.energy - SIB[tag]) > 1e-3, f"{tag}: sibling too close"


def _rks_k(basis, f, atoms=H2, **kw):
    return ferric.run_rks_kpts(
        _mol(atoms),
        _lat(4.0),
        basis,
        f,
        (1, 1, 2),
        omega_ang=OMEGA,
        **GRID,
        **KSCF,
        **kw,
    )


def _rks_g(basis, f, atoms=H2, **kw):
    return ferric.run_rks_gamma(
        _mol(atoms), _lat(4.0), basis, f, omega_ang=OMEGA, **GRID, **GSCF, **kw
    )


def _open(fn, basis, f, k):
    args = (_mol(H3, 2), _lat(4.0), basis, f) + (((1, 1, 2),) if k else ())
    return fn(*args, omega=OMEGA, **GRID, **(KSCF if k else GSCF))


@pytest.mark.parametrize("f, tag", [("SCAN0", "krks-scan0"), ("TPSSh", "krks-tpssh")])
def test_kpoint_rks_energy_reaches_the_library(basis, f, tag):
    _check(tag, _rks_k(basis, f))


@pytest.mark.parametrize("f, tag", [("SCAN0", "grks-scan0"), ("TPSSh", "grks-tpssh")])
def test_gamma_rks_energy_reaches_the_library(basis, f, tag):
    _check(tag, _rks_g(basis, f))


@pytest.mark.parametrize(
    "f, tag", [("M06-2X", "krks-m062x"), ("r2SCAN0", "krks-r2scan0")]
)
def test_other_hybrid_meta_gga_kpoint_energy_reaches_the_library(basis, f, tag):
    _check(tag, _rks_k(basis, f))


@pytest.mark.parametrize(
    "f, tag", [("M06-2X", "grks-m062x"), ("r2SCAN0", "grks-r2scan0")]
)
def test_other_hybrid_meta_gga_gamma_energy_reaches_the_library(basis, f, tag):
    _check(tag, _rks_g(basis, f))


@pytest.mark.parametrize(
    "name, fn, k",
    [
        ("kuks-scan0", "run_uks_kpts", True),
        ("kroks-scan0", "run_roks_kpts", True),
        ("guks-scan0", "run_uks_gamma", False),
        ("groks-scan0", "run_roks_gamma", False),
    ],
)
def test_open_shell_scan0_energy_reaches_the_library(basis, name, fn, k):
    _check(name, _open(getattr(ferric, fn), basis, "SCAN0", k))


@pytest.mark.parametrize(
    "f, parent, stem", [("TPSSh", "TPSS", "tpssh"), (LC_NAME, CAM_NAME, "lctmlyp")]
)
@pytest.mark.parametrize(
    "prefix, fn, k",
    [
        ("kuks", "run_uks_kpts", True),
        ("kroks", "run_roks_kpts", True),
        ("guks", "run_uks_gamma", False),
        ("groks", "run_roks_gamma", False),
    ],
)
def test_open_shell_tpssh_and_lc_tmlyp_energy_reaches_the_library(
    basis, f, parent, stem, prefix, fn, k
):
    # TPSSh and LC-TMLYP open-shell ENERGIES (#492): the binding reaches the CLI
    # == library numbers, and the pure parent / CAM-B3LYP is another energy.
    r = _open(getattr(ferric, fn), basis, f, k)
    _check(f"{prefix}-{stem}", r)
    sib = _open(getattr(ferric, fn), basis, parent, k)
    assert abs(r.energy - sib.energy) > 1e-3, f"{prefix} {f}: sibling too close"


def test_rsgdf_fit_error_of_scan0_transfers_from_pbe0(basis):
    # SCAN0 on the RS-GDF J/K runs (closed shell, k-point UKS) with no change;
    # its anchor is the transfer one: the RS-GDF - dense-AFT gap is the J/K fit
    # error, nearly the same for SCAN0 as for PBE0 on the same cell and aux
    # (measured: k-point RKS 4e-16, Gamma RKS 2e-13, k-point UKS 5e-7 apart).
    kw = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")

    def gap(run, f):
        return run(basis, f, **kw).energy - run(basis, f).energy

    for run in (_rks_k, _rks_g):
        g0, g1 = gap(run, "PBE0"), gap(run, "SCAN0")
        print(f"{run.__name__}: PBE0 {g0:.3e} SCAN0 {g1:.3e}")
        assert abs(g0) > 1e-6 and abs(g0 - g1) < 1e-8
        # ... and the pure SCAN gap is a different number (the sibling).
        assert abs(gap(run, "SCAN") - g1) > 1e-7

    def uks(basis, f, **kw):
        return ferric.run_uks_kpts(
            _mol(H3, 2),
            _lat(4.0),
            basis,
            f,
            (1, 1, 2),
            omega_ang=OMEGA,
            **GRID,
            **KSCF,
            **kw,
        )

    g0, g1 = gap(uks, "PBE0"), gap(uks, "SCAN0")
    print(f"UKS: PBE0 {g0:.3e} SCAN0 {g1:.3e}")
    assert abs(g0) > 1e-6 and abs(g0 - g1) < 1e-6


LC = "HYB_MGGA_XC_LC_TMLYP"


def test_range_separated_meta_gga_energy_reaches_the_library(basis):
    _check("krks-lctmlyp", _rks_k(basis, LC))
    _check("grks-lctmlyp", _rks_g(basis, LC))


def test_range_separated_meta_gga_derivatives_run_and_wb97mv_refuses(basis):
    # The closed-shell LC-TMLYP force and stress run since #731 (anchored in
    # test_pbc_mgga_hybrid_rsgdf_derivs.py).
    for d in ("with_gradient", "with_stress"):
        assert _rks_g(basis, LC, **{d: True}).converged
        assert _rks_k(basis, LC, **{d: True}).converged
    # wB97M-V and GAS22 carry VV10 (no periodic NLC grid); another
    # range-separated meta-GGA (M11 exchange) is refused by name.
    for f, why in (
        ("wB97M-V", "no periodic NLC grid"),
        ("HYB_MGGA_XC_GAS22", "no periodic NLC grid"),
        ("HYB_MGGA_X_M11", "meta-GGA"),
    ):
        with pytest.raises(ValueError, match=why):
            _rks_k(basis, f)
    # Open shell: the LC-TMLYP energy, force and stress run since #731
    # (test_pbc_open_mgga_hybrid_derivs.py).


# -------------------------------------------------- force / stress vs FD

FD_H = 1e-4
FORCE_BAR = 2e-8
FD_GRID = dict(n_radial=40, n_angular=110, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
FD_KSCF = dict(energy_conv=1e-13, grad_conv=1e-10, max_iter=400)


def _krks(atoms, basis, f, **kw):
    return ferric.run_rks_kpts(
        _mol(atoms),
        _lat(4.0),
        basis,
        f,
        (1, 1, 3),
        omega_ang=OMEGA,
        **FD_GRID,
        **FD_KSCF,
        **kw,
    )


@pytest.mark.parametrize("f", ["SCAN0", "TPSSh"])
def test_kpoint_force_matches_fd_of_the_binding_energy(basis, f):
    r = _krks(H2, basis, f, with_gradient=True)
    assert r.converged
    g = r.gradient()
    assert g.shape == (2, 3) and np.abs(g).max() > 1e-3
    comps = ((0, 0), (0, 2), (1, 1), (1, 2))
    fd = _fd(lambda at: _krks(at, basis, f).energy, H2, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{f}: k-point force vs FD of the binding energy {worst:.2e}")
    assert worst < FORCE_BAR
    # The pure parent's force on its own SCF is far from this FD.
    parent = {"SCAN0": "SCAN", "TPSSh": "TPSS"}[f]
    gp = _krks(H2, basis, parent, with_gradient=True).gradient()
    assert max(abs(gp[i, x] - v) for (i, x), v in fd.items()) > 1e-4


@pytest.mark.parametrize("f", ["SCAN0", "TPSSh"])
def test_gamma_force_matches_fd_of_the_binding_energy(basis, f):
    def run(atoms, **kw):
        return ferric.run_rks_gamma(
            _mol(atoms),
            _lat(4.0),
            basis,
            f,
            omega_ang=OMEGA,
            density_conv=1e-12,
            **FD_GRID,
            **kw,
        )

    r = run(H2, with_gradient=True)
    assert r.converged
    g = r.gradient()
    assert np.abs(g).max() > 1e-3
    comps = ((0, 0), (0, 2), (1, 1))
    fd = _fd(lambda at: run(at).energy, H2, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{f}: Gamma force vs FD of the binding energy {worst:.2e}")
    assert worst < FORCE_BAR


@pytest.mark.parametrize("f", ["SCAN0", "TPSSh"])
def test_one_point_mesh_equals_the_gamma_binding_force_and_stress(basis, f):
    kw = dict(with_gradient=True, with_stress=True)
    k = ferric.run_rks_kpts(
        _mol(H2),
        _lat(4.0),
        basis,
        f,
        (1, 1, 1),
        omega_ang=OMEGA,
        **FD_GRID,
        **FD_KSCF,
        **kw,
    )
    g = ferric.run_rks_gamma(
        _mol(H2),
        _lat(4.0),
        basis,
        f,
        omega_ang=OMEGA,
        density_conv=1e-12,
        **FD_GRID,
        **kw,
    )
    dg = np.abs(k.gradient() - g.gradient()).max()
    ds = np.abs(k.stress() - g.stress()).max()
    print(f"{f} 1x1x1 vs Gamma: force {dg:.2e} stress {ds:.2e}")
    assert dg < 1e-9 and ds < 1e-9


def test_stress_trace_matches_isotropic_strain(basis):
    # Omega tr(sigma) vs dE/dstrain of the isotropic strain (SCAN0, k-point).
    f = "SCAN0"
    sigma = _krks(H2, basis, f, with_stress=True).stress()
    assert sigma.shape == (3, 3) and np.isfinite(sigma).all()

    def e_scaled(s):
        atoms = [tuple((1.0 + s) * c for c in p) for p in H2]
        return ferric.run_rks_kpts(
            _mol(atoms),
            _lat(4.0 * (1.0 + s)),
            basis,
            f,
            (1, 1, 3),
            omega_ang=OMEGA,
            **FD_GRID,
            **FD_KSCF,
        ).energy

    de = (e_scaled(FD_H) - e_scaled(-FD_H)) / (2.0 * FD_H)
    analytic = 4.0**3 * np.trace(sigma)
    print(f"{f}: Omega tr(sigma) {analytic!r} vs FD {de!r}")
    assert abs(analytic) > 1e-3
    assert abs(analytic - de) < 5e-7


# ------------------------------------------------------------ refusals


def test_open_shell_hybrid_meta_gga_derivatives_that_stay_refused(basis):
    # The open-shell SCAN0 / TPSSh / LC-TMLYP force and stress run since #731
    # (test_pbc_open_mgga_hybrid_derivs.py); what stays refused: LC-TMLYP at the
    # Gamma point on the RS-GDF J/K (its energy is dense-AFT only) and any
    # open-shell hybrid meta-GGA with a range split (no split anchor).
    for fn in (ferric.run_uks_gamma, ferric.run_roks_gamma):
        with pytest.raises(ValueError, match="validated on the dense-AFT J/K only"):
            fn(
                _mol(H3, 2),
                _lat(4.0),
                basis,
                LC_NAME,
                omega=OMEGA,
                **GRID,
                **GSCF,
                jk="rsgdf",
                auxbasis="cc-pvdz-ri",
                with_gradient=True,
            )
    for fn in (ferric.run_uks_kpts, ferric.run_roks_kpts):
        for f in ("SCAN0", "TPSSh", LC_NAME):
            with pytest.raises(
                ValueError,
                match="a hybrid or other meta-GGA with a split has no anchor",
            ):
                fn(
                    _mol(H3, 2),
                    _lat(4.0),
                    basis,
                    f,
                    (1, 1, 2),
                    omega=OMEGA,
                    **GRID,
                    **KSCF,
                    jk="rsgdf",
                    auxbasis="cc-pvdz-ri",
                    range_split=True,
                    with_gradient=True,
                )


def test_other_hybrid_meta_ggas_are_closed_shell_energies_only(basis):
    # SCAN0 / TPSSh force and stress on RS-GDF run since #731
    # (test_pbc_mgga_hybrid_rsgdf_derivs.py). M06-2X and r2SCAN0 are
    # closed-shell ENERGIES (PySCF-pinned, #731) with no derivative anchor.
    kw = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")
    for f in ("M06-2X", "r2SCAN0"):
        for d in ("with_gradient", "with_stress"):
            with pytest.raises(
                ValueError, match=rf"{f}: the Gamma-point meta-GGA gradient and stress"
            ):
                _rks_g(basis, f, **{d: True})
            with pytest.raises(ValueError, match=rf"{f}: .*force and stress cover"):
                _rks_k(basis, f, **{d: True})
            with pytest.raises(ValueError, match=rf"{f}: .*force and stress cover"):
                _rks_k(basis, f, **kw, **{d: True})
        # ... and the open-shell energies stay refused by name.
        with pytest.raises(
            ValueError, match=rf"{f}: unsupported at the Gamma-point UKS"
        ):
            _open(ferric.run_uks_gamma, basis, f, False)
        with pytest.raises(ValueError, match="meta-GGA is not supported"):
            _open(ferric.run_uks_kpts, basis, f, True)
