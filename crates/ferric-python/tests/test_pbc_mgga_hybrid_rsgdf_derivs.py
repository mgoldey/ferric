"""#731: closed-shell hybrid meta-GGA and range-separated meta-GGA derivatives
through the bindings.

* SCAN0 / TPSSh force and stress on the RS-GDF J/K (`run_rks_kpts` /
  `run_rks_gamma` with `jk="rsgdf"`, `with_gradient` / `with_stress`): the
  library gate (`check_deriv_functional`, `check_gamma_rks_request`) refused it
  by name until #731, so lifting it there flips the bindings with no binding
  change. This file checks the BINDING.
* The range-separated meta-GGA `HYB_MGGA_XC_LC_TMLYP` force and stress, closed
  shell, k-point and Gamma, `jk="dense"` and `jk="rsgdf"` (the 1x1x1 k-point
  derivative on the Gamma SCF's own attenuated exchange).
* The energies of M06-2X and r2SCAN0 (closed shell; no derivatives).

Anchors:

* Binding vs CLI (= library bit for bit,
  `crates/ferric-cli/tests/periodic_gamma_mgga_derivs.rs`,
  `periodic_rsh_mgga_derivs.rs`, `periodic_mgga_hybrid_energy.rs`): the pins
  below are the CLI's `run_end` values on the same cell (bundled STO-3G, cubic
  a = 4 Bohr, omega 0.8 Bohr^-1, XC grid 20x50 with a 14 Bohr cutoff, exxdiv
  ewald, `jk="rsgdf"` takes cc-pVDZ-RI), with the sibling every pin also
  asserts. The binding builds its cell from Angstrom = Bohr * 0.529..., so the
  measured binding - library difference is recorded at each bar.
* Independent constructions inside the binding: a central FD of the binding's
  own energy (forces) and of the isotropic strain (the stress trace), and the
  binding's own (1, 1, 1) k-point derivative of the same SCF against the Gamma
  one.
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import (  # noqa: E402
    BOHR_IN_ANGSTROM,
    OMEGA,
    _fd,
    _lat,
    _mol,
)

LC = "HYB_MGGA_XC_LC_TMLYP"
CAM = "HYB_GGA_XC_CAM_B3LYP"
RSGDF = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")
DENSE = dict(jk="dense")
H2 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5)]
GRID = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
KSCF = dict(energy_conv=1e-12, grad_conv=1e-9, max_iter=200)
GSCF = dict(density_conv=1e-10)
FD_H = 1e-4
FD_GRID = dict(n_radial=40, n_angular=110, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
FD_KSCF = dict(energy_conv=1e-13, grad_conv=1e-10, max_iter=400)
FORCE_BAR = 2e-8


@pytest.fixture(scope="module")
def basis():
    return ferric.BasisSet.bundled("sto-3g")


def _k(basis, f, atoms=H2, n=(1, 1, 2), grid=None, scf=None, **kw):
    return ferric.run_rks_kpts(
        _mol(atoms),
        _lat(4.0),
        basis,
        f,
        n,
        omega_ang=OMEGA,
        **(grid or FD_GRID),
        **(scf or FD_KSCF),
        **kw,
    )


def _g(basis, f, atoms=H2, grid=None, **kw):
    return ferric.run_rks_gamma(
        _mol(atoms),
        _lat(4.0),
        basis,
        f,
        omega_ang=OMEGA,
        density_conv=1e-12,
        **(grid or FD_GRID),
        **kw,
    )


# ------------------------------------------------ binding vs the CLI pins
#
# The CLI's `run_end` values (energy, force at the input geometry with
# `max_steps = 0`, `[cell] stress = true` sigma) of the same cell, full
# precision (CLI == library bit for bit on the p-shell and STO-3G anchors of
# `periodic_mgga_hybrid_rsgdf_derivs.rs`, `periodic_gamma_mgga_derivs.rs`,
# `periodic_rsh_mgga_derivs.rs`). GRID / KSCF / GSCF below are the CLI's.
PGRID = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
PKSCF = dict(energy_conv=1e-12, grad_conv=1e-9, max_iter=200)
PGSCF = dict(density_conv=1e-10)

# (route, functional, jk) -> (E, force (2x3 flat, row-major), sigma (3x3))
PINS = {
    ("k", "SCAN0", "rsgdf"): (
        -1.3616986132820825,
        [
            0.003846791691394142,
            -0.006242302644152769,
            -0.020527788066024732,
            -0.003846791691394091,
            0.00624230264415291,
            0.02052778806602329,
        ],
        [
            [0.006526545005392335, 5.117394125779049e-06, 1.2475864003396733e-06],
            [5.28236724380392e-06, 0.006519525191870107, 6.257210835842835e-07],
            [-4.7886782667760593e-05, 7.665104109579187e-05, -0.0043815468371616656],
        ],
    ),
    ("g", "SCAN0", "rsgdf"): (
        -1.5951713603583193,
        [
            0.007545023126225909,
            -0.012150893671713313,
            0.1720730483873344,
            -0.007545023126226012,
            0.012150893671713197,
            -0.17207304838733467,
        ],
        [
            [0.006744569311160206, 1.0001861444125913e-05, -3.846636311694268e-05],
            [1.0229680775125459e-05, 0.006731924312225751, 6.439468210929363e-05],
            [-0.00012210572699192555, 0.00019576338141674552, 0.0032323243264404103],
        ],
    ),
    ("g", "TPSSh", "rsgdf"): (
        -1.5763713044421992,
        [
            0.007798998049000987,
            -0.012573621496685098,
            0.1719001710929776,
            -0.0077989980490010625,
            0.012573621496685117,
            -0.17190017109297862,
        ],
        None,
    ),
    ("k", LC, "dense"): (
        -1.3537761421451653,
        [
            0.003722977207463278,
            -0.006000996914054106,
            -0.0170726934321227,
            -0.0037229772074632494,
            0.0060009969140540475,
            0.017072693432122005,
        ],
        [
            [0.005808667718529738, 5.052848577346506e-06, -2.8992773549599277e-05],
            [5.132267340151642e-06, 0.005803487739957954, 4.764704870544122e-05],
            [-5.114495037434068e-05, 8.178388340931197e-05, -0.0038477652897624974],
        ],
    ),
    ("k", LC, "rsgdf"): (
        -1.354008693551857,
        [
            0.003699245626650461,
            -0.005963290242738682,
            -0.017006897045914016,
            -0.003699245626650428,
            0.005963290242738669,
            0.017006897045913738,
        ],
        None,
    ),
    ("g", LC, "dense"): (
        -1.5826612677995917,
        [
            0.006906886825151947,
            -0.011091136545919277,
            0.172863412677061,
            -0.006906886825151927,
            0.011091136545919235,
            -0.1728634126770615,
        ],
        [
            [0.005998272271222259, 9.153979926445383e-06, -8.603430774051324e-05],
            [9.27003723259811e-06, 0.005988552646579959, 0.00013911969195414263],
            [-0.00012985470110245245, 0.00020792727997007287, 0.0025574528009744387],
        ],
    ),
    ("g", LC, "rsgdf"): (
        -1.582665181908142,
        [
            0.006906542493553775,
            -0.011090568481889804,
            0.1728565861907596,
            -0.006906542493553749,
            0.011090568481889777,
            -0.17285658619076016,
        ],
        [
            [0.005998146937401595, 9.151686457924296e-06, -8.60337520689887e-05],
            [9.267743764077097e-06, 0.0059884251355210635, 0.00013911862921594804],
            [-0.00012985414543093058, 0.00020792621723187614, 0.00255738286962426],
        ],
    ),
}
PIN_BAR_E = 5e-12
PIN_BAR_G = 5e-9


def _pin_run(basis, route, f, jk, **kw):
    kj = RSGDF if jk == "rsgdf" else DENSE
    if route == "k":
        return ferric.run_rks_kpts(
            _mol(H2),
            _lat(4.0),
            basis,
            f,
            (1, 1, 2),
            omega_ang=OMEGA,
            **PGRID,
            **PKSCF,
            **kj,
            **kw,
        )
    return ferric.run_rks_gamma(
        _mol(H2), _lat(4.0), basis, f, omega_ang=OMEGA, **PGRID, **PGSCF, **kj, **kw
    )


@pytest.mark.parametrize(
    "key", list(PINS), ids=lambda k: "-".join(k).replace("HYB_MGGA_XC_", "")
)
def test_binding_reaches_the_cli_pins(basis, key):
    route, f, jk = key
    e_ref, g_ref, s_ref = PINS[key]
    r = _pin_run(basis, route, f, jk, with_gradient=True, with_stress=s_ref is not None)
    assert r.converged
    dg = np.abs(r.gradient().reshape(-1) - np.array(g_ref)).max()
    print(f"{key}: E diff {r.energy - e_ref:.2e}, force diff {dg:.2e}")
    assert abs(r.energy - e_ref) < PIN_BAR_E
    assert np.abs(r.gradient()).max() > 1e-3 and dg < PIN_BAR_G
    if s_ref is not None:
        ds = np.abs(r.stress() - np.array(s_ref)).max()
        print(f"{key}: sigma diff {ds:.2e}")
        assert ds < PIN_BAR_G
    # The sibling the pin also asserts: the other J/K differs by far more.
    other = "dense" if jk == "rsgdf" else "rsgdf"
    o = _pin_run(basis, route, f, other, with_gradient=True)
    assert np.abs(o.gradient() - r.gradient()).max() > 1e-6


# ------------------------------------------------ force / stress vs FD


@pytest.mark.parametrize("f, parent", [("SCAN0", "SCAN"), ("TPSSh", "TPSS")])
def test_kpoint_rsgdf_hybrid_force_matches_fd_of_the_binding_energy(basis, f, parent):
    r = _k(basis, f, with_gradient=True, **RSGDF)
    assert r.converged
    g = r.gradient()
    assert g.shape == (2, 3) and np.abs(g).max() > 1e-3
    comps = ((0, 0), (0, 2), (1, 1))
    fd = _fd(lambda at: _k(basis, f, at, **RSGDF).energy, H2, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{f} RS-GDF: k-point force vs FD of the binding energy {worst:.2e}")
    assert worst < FORCE_BAR
    # Siblings: the pure parent's RS-GDF force and the dense-J hybrid force.
    gp = _k(basis, parent, with_gradient=True, **RSGDF).gradient()
    assert max(abs(gp[i, x] - v) for (i, x), v in fd.items()) > 1e-4
    gd = _k(basis, f, with_gradient=True, **DENSE).gradient()
    assert np.abs(gd - g).max() > 1e-7


def test_kpoint_rsgdf_hybrid_stress_trace_matches_isotropic_strain(basis):
    # Omega tr(sigma) vs dE/dstrain of the isotropic strain (SCAN0, RS-GDF).
    f = "SCAN0"
    sigma = _k(basis, f, with_stress=True, **RSGDF).stress()
    assert sigma.shape == (3, 3) and np.isfinite(sigma).all()

    def e_scaled(s):
        atoms = [tuple((1.0 + s) * c for c in p) for p in H2]
        return ferric.run_rks_kpts(
            _mol(atoms),
            _lat(4.0 * (1.0 + s)),
            basis,
            f,
            (1, 1, 2),
            omega_ang=OMEGA,
            **FD_GRID,
            **FD_KSCF,
            **RSGDF,
        ).energy

    de = (e_scaled(FD_H) - e_scaled(-FD_H)) / (2.0 * FD_H)
    analytic = 4.0**3 * np.trace(sigma)
    print(f"{f} RS-GDF: Omega tr(sigma) {analytic!r} vs FD {de!r}")
    assert abs(analytic) > 1e-3
    assert abs(analytic - de) < 5e-7


@pytest.mark.parametrize("f", ["SCAN0", "TPSSh"])
def test_gamma_rsgdf_hybrid_force_matches_fd_of_the_binding_energy(basis, f):
    r = _g(basis, f, with_gradient=True, **RSGDF)
    assert r.converged
    g = r.gradient()
    assert np.abs(g).max() > 1e-3
    comps = ((0, 0), (0, 2), (1, 1))
    fd = _fd(lambda at: _g(basis, f, at, **RSGDF).energy, H2, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{f} RS-GDF: Gamma force vs FD of the binding energy {worst:.2e}")
    assert worst < FORCE_BAR


@pytest.mark.parametrize(
    "f, jk", [("SCAN0", RSGDF), ("TPSSh", RSGDF), (LC, DENSE), (LC, RSGDF)]
)
def test_one_point_mesh_equals_the_gamma_binding_force_and_stress(basis, f, jk):
    kw = dict(with_gradient=True, with_stress=True, **jk)
    k = _k(basis, f, n=(1, 1, 1), **kw)
    g = _g(basis, f, **kw)
    dg = np.abs(k.gradient() - g.gradient()).max()
    ds = np.abs(k.stress() - g.stress()).max()
    print(f"{f} {jk['jk']} 1x1x1 vs Gamma: force {dg:.2e} stress {ds:.2e}")
    assert np.abs(g.gradient()).max() > 1e-3
    assert dg < 1e-9 and ds < 1e-9


@pytest.mark.parametrize("jk", [DENSE, RSGDF], ids=["dense", "rsgdf"])
def test_lc_tmlyp_force_matches_fd_and_differs_from_cam_b3lyp(basis, jk):
    for run, kw in ((_k, dict(n=(1, 1, 2))), (_g, {})):
        r = run(basis, LC, with_gradient=True, **kw, **jk)
        assert r.converged
        g = r.gradient()
        assert np.abs(g).max() > 1e-3
        comps = ((0, 0), (0, 2), (1, 1))
        fd = _fd(lambda at: run(basis, LC, at, **kw, **jk).energy, H2, comps, FD_H)
        worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
        print(f"LC-TMLYP {jk['jk']} {run.__name__}: force vs FD {worst:.2e}")
        assert worst < FORCE_BAR
        gc = run(basis, CAM, with_gradient=True, **kw, **jk).gradient()
        assert np.abs(gc - g).max() > 1e-4


@pytest.mark.parametrize("jk", [DENSE, RSGDF], ids=["dense", "rsgdf"])
def test_lc_tmlyp_stress_trace_matches_isotropic_strain(basis, jk):
    for run, kw in ((_k, dict(n=(1, 1, 2))), (_g, {})):
        sigma = run(basis, LC, with_stress=True, **kw, **jk).stress()
        assert sigma.shape == (3, 3) and np.isfinite(sigma).all()

        def e_scaled(s):
            atoms = [tuple((1.0 + s) * c for c in p) for p in H2]
            if run is _k:
                return ferric.run_rks_kpts(
                    _mol(atoms),
                    _lat(4.0 * (1.0 + s)),
                    basis,
                    LC,
                    (1, 1, 2),
                    omega_ang=OMEGA,
                    **FD_GRID,
                    **FD_KSCF,
                    **jk,
                ).energy
            return ferric.run_rks_gamma(
                _mol(atoms),
                _lat(4.0 * (1.0 + s)),
                basis,
                LC,
                omega_ang=OMEGA,
                density_conv=1e-12,
                **FD_GRID,
                **jk,
            ).energy

        de = (e_scaled(FD_H) - e_scaled(-FD_H)) / (2.0 * FD_H)
        analytic = 4.0**3 * np.trace(sigma)
        print(
            f"LC-TMLYP {jk['jk']} {run.__name__}: Omega tr(sigma) {analytic!r} vs {de!r}"
        )
        assert abs(analytic) > 1e-3
        assert abs(analytic - de) < 5e-7
