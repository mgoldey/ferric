"""Issue #492: the Gamma-point meta-GGA derivatives wired to the Python bindings.

* Open-shell Gamma SCAN / r2SCAN / TPSS force and stress, UKS and ROKS
  (`run_uks_gamma` / `run_roks_gamma` `with_gradient` / `with_stress`,
  `jk="dense"`): the library routes
  `gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}`, the 1x1x1 k-point
  UKS / ROKS derivative on the Gamma SCF.
* Closed-shell Gamma SCAN / r2SCAN / TPSS force and stress on the RS-GDF J
  (`run_rks_gamma(jk="rsgdf", with_gradient / with_stress)`,
  `gamma_mgga::gamma_rks_mgga_{gradient,stress}_jk` with `GammaMggaJk::RsGdf`:
  the `k = 0` fit is rebuilt from the Gamma J's aux basis and config).
* Open-shell Gamma SCAN / r2SCAN / TPSS energy, force and stress on the RS-GDF J
  (`run_uks_gamma` / `run_roks_gamma(jk="rsgdf")`,
  `gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}_jk` with
  `GammaMggaJk::RsGdf`).
* The Gamma ROKS range-separated stress (`run_roks_gamma(HSE06,
  with_stress=True)`, `gamma_rsh::gamma_roks_rsh_stress`), dense AFT and
  RS-GDF.
* What stays refused, by name: a raw meta-GGA component (MGGA_X_TPSS), the
  open-shell SCAN0 hybrid on RS-GDF (its energy is dense-AFT only).

Anchors:

* Binding vs library: the numbers below are the CLI's `run_end` values for
  the same cell (bundled STO-3G, cubic a = 4 Bohr, omega 0.8 Bohr^-1, XC grid
  20x50 with a 14 Bohr cutoff, exxdiv ewald; `jk="rsgdf"` takes cc-pVDZ-RI),
  which crates/ferric-cli/tests/periodic_gamma_mgga_derivs.rs and
  periodic_gamma_stress.rs prove equal to the library BIT FOR BIT. The force
  pins are at the geometry the CLI logged (zero optimizer steps: the input to
  1e-12 Bohr). The binding builds its cell from Angstrom = Bohr * 0.529..., so
  the measured binding - library difference is recorded at each bar; it sits
  far below the sibling gap every pin also asserts.
* Independent constructions inside the binding: a central FD of the binding's
  own Gamma energy (force components and the strain `eps_zz` of the lattice
  with the atoms scaled with it), and the binding's own (1, 1, 1) k-point
  derivative of the same SCF (`run_*_kpts`).
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import (  # noqa: E402
    BOHR_IN_ANGSTROM,
    _fd,
    _lat,
    _mol,
)

A = 4.0
OMEGA = 0.8 / BOHR_IN_ANGSTROM
GRID = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
RSGDF = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")
H2 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5)]
H3 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5), (0.3, 1.9, 0.4)]

# Library (= CLI run_end) values, see the module doc.
# g-uks-scan-f
GUKS_SCAN_E = -1.537983051420686
GUKS_SCAN_X = [
    0.3,
    0.19999999999999998,
    0.09999999999999999,
    0.35,
    0.1199999999992441,
    1.4999999999999998,
    0.3,
    1.9,
    0.39999999999999997,
]
GUKS_SCAN_G = [
    -6.190325875788261e-05,
    0.0665596713240926,
    0.1284420076125686,
    -0.011313608683467435,
    0.10315795592822884,
    -0.30444472993533656,
    0.011375511942225813,
    -0.1697176272523205,
    0.1760027223227524,
]
# g-roks-scan-f
GROKS_SCAN_E = -1.5362195254893267
GROKS_SCAN_X = [
    0.3,
    0.19999999999999998,
    0.09999999999999999,
    0.35,
    0.1199999999992441,
    1.4999999999999998,
    0.3,
    1.9,
    0.39999999999999997,
]
GROKS_SCAN_G = [
    -0.0002235837790589136,
    0.0681623236154014,
    0.1263557520150134,
    -0.01107464111373441,
    0.10236988844797965,
    -0.3002392994987903,
    0.011298224892793567,
    -0.1705322120633861,
    0.17388354748376325,
]
# g-scan-gdf-f
GRKS_SCAN_GDF_E = -1.5604594617870435
GRKS_SCAN_GDF_X = [
    0.3,
    0.19999999999999998,
    0.09999999999999999,
    0.35,
    0.1199999999992441,
    1.4999999999999998,
]
GRKS_SCAN_GDF_G = [
    0.007811692928180329,
    -0.012600693948726956,
    0.16922211613467952,
    -0.007811692928180245,
    0.012600693948726979,
    -0.16922211613468022,
]
# g-uks-scan-s
GUKS_SCAN_S_E = -1.537983051420686
GUKS_SCAN_S = [
    0.009812861891740712,
    -6.883936750334981e-05,
    -7.787080593382682e-05,
    2.074959421704826e-05,
    -0.0188495376707034,
    0.0008668885507065315,
    -0.00017127118215741455,
    0.0005280796088043642,
    -0.0016751052778740064,
]
# g-roks-scan-s
GROKS_SCAN_S_E = -1.5362195254893267
GROKS_SCAN_S = [
    0.009814315361594165,
    -7.280799360128264e-05,
    -7.510916161361915e-05,
    1.9735342254331782e-05,
    -0.019106009851457953,
    0.0008515550770696596,
    -0.00016892757655074384,
    0.0005158756735225483,
    -0.0013808405550686104,
]
# g-scan-gdf-s
GRKS_SCAN_GDF_S_E = -1.5604594617870435
GRKS_SCAN_GDF_S = [
    0.0065368519239663095,
    1.0318337113475935e-05,
    -6.393191871741305e-06,
    1.0613538984079009e-05,
    0.006522032329561958,
    1.3922299417123182e-05,
    -0.00011468101080495552,
    0.0001840009521452938,
    0.0029282562232401943,
]
# g-uks-tpss-f
GUKS_TPSS_E = -1.5369659783373968
GUKS_TPSS_G = [
    -8.321199585960629e-05,
    0.0656943202111665,
    0.12897363949025714,
    -0.011004604204432819,
    0.10567579826587035,
    -0.30480938998504703,
    0.01108781620029232,
    -0.17137011847703842,
    0.17583575049477518,
]
# g-roks-tpss-f
GROKS_TPSS_E = -1.535524102912906
GROKS_TPSS_G = [
    -0.00022260559870607285,
    0.06718252200449124,
    0.12777850321076625,
    -0.010840912890383437,
    0.10514805023807641,
    -0.30220842491625366,
    0.011063518489089666,
    -0.1723305722425696,
    0.1744299217054579,
]
# g-uks-tpss-s
GUKS_TPSS_S_E = -1.5369659783373968
GUKS_TPSS_S = [
    0.009869212960857512,
    -7.644992088675457e-05,
    -7.495288823138979e-05,
    3.5895083334933546e-05,
    -0.01858316895658522,
    0.0009330503152559106,
    -0.00017455810868112368,
    0.000583844666648352,
    -0.0017021273151675807,
]
# g-roks-tpss-s
GROKS_TPSS_S_E = -1.535524102912906
GROKS_TPSS_S = [
    0.009870292145257012,
    -7.672764302066552e-05,
    -7.36820767750738e-05,
    3.561418359913011e-05,
    -0.01875098692602937,
    0.000923057955896246,
    -0.00017321658093081036,
    0.0005754325317751485,
    -0.0015056753779147114,
]
# g-tpss-gdf-f (the CLI geometry is the SCAN one)
GRKS_TPSS_GDF_X = GRKS_SCAN_GDF_X
GRKS_TPSS_GDF_E = -1.5605018263491213
GRKS_TPSS_GDF_G = [
    0.007904443781654814,
    -0.012751296274917855,
    0.17081479900694346,
    -0.007904443781654898,
    0.012751296274917749,
    -0.17081479900694393,
]
# g-tpss-gdf-s
GRKS_TPSS_GDF_S_E = -1.5605018263491213
GRKS_TPSS_GDF_S = [
    0.006643781085260822,
    1.0432817976190709e-05,
    -6.062292913498765e-06,
    1.0732057330566936e-05,
    0.006628865353017245,
    1.3452002800352567e-05,
    -0.00011577221673003305,
    0.0001857543470541952,
    0.0029619794320460864,
]
# g-roks-hse-s
GROKS_HSE_S_E = -1.5499131063596898
GROKS_HSE_S = [
    0.009847007015671604,
    -5.497900500297933e-05,
    -9.535648358340162e-05,
    3.823311730664588e-05,
    -0.019029874411188127,
    0.0008648373734226284,
    -0.00017511560410076065,
    0.0005963756141832893,
    -0.001306383667428343,
]
# g-roks-hse-gdf-s
GROKS_HSE_GDF_S_E = -1.549968560707436
GROKS_HSE_GDF_S = [
    0.00984780555678644,
    -5.4974569225261333e-05,
    -9.529977691363e-05,
    3.823693268208699e-05,
    -0.01902640262723524,
    0.0008653834694471778,
    -0.0001750591309980502,
    0.0005969221199774874,
    -0.0013076620066300925,
]

# Open-shell on the RS-GDF J (cc-pVDZ-RI), the CLI's `run_end` values of
# periodic_gamma_mgga_derivs.rs (`g-*-gdf-*`; the force geometry is GUKS_SCAN_X).
# g-uks-scan-gdf-f
GUKS_SCAN_GDF_E = -1.5380635655771324
GUKS_SCAN_GDF_G = [
    -6.272204965960702e-05,
    0.0665623469556272,
    0.12839745197314545,
    -0.011308295987388481,
    0.10315792476868643,
    -0.3044538721302671,
    0.011371018037047606,
    -0.16972027172431392,
    0.17605642015713396,
]
# g-roks-scan-gdf-f
GROKS_SCAN_GDF_E = -1.5362999064603153
GROKS_SCAN_GDF_G = [
    -0.00022437792037061956,
    0.06816411116428629,
    0.12631079035105175,
    -0.011069397029297948,
    0.10237031504914508,
    -0.3002486567242455,
    0.01129377494966741,
    -0.1705344262134433,
    0.17393786637321101,
]
# g-uks-scan-gdf-s
GUKS_SCAN_GDF_S_E = -1.5380635655771324
GUKS_SCAN_GDF_S = [
    0.00981360923004146,
    -6.883403277381934e-05,
    -7.778611067950857e-05,
    2.0750611673281307e-05,
    -0.01884497884230551,
    0.0008676687264502028,
    -0.00017118405231051235,
    0.0005288638782888575,
    -0.001677273405876676,
]
# g-roks-scan-gdf-s
GROKS_SCAN_GDF_S_E = -1.5362999064603153
GROKS_SCAN_GDF_S = [
    0.009815062522810308,
    -7.28024234013722e-05,
    -7.502505356178418e-05,
    1.973696260441444e-05,
    -0.01910135209070267,
    0.0008523300389466739,
    -0.000168841316724497,
    0.0005166557708021066,
    -0.001383059579961158,
]
# g-roks-tpss-gdf-f
GROKS_TPSS_GDF_E = -1.5356044905164878
GROKS_TPSS_GDF_G = [
    -0.00022337851720038169,
    0.06718488189536201,
    0.12773373922001668,
    -0.010835542157585358,
    0.10514827993481854,
    -0.30221765469297035,
    0.011058920674785085,
    -0.17233316183018293,
    0.1744839154729312,
]
# g-uks-tpss-gdf-s
GUKS_TPSS_GDF_S_E = -1.5370464532603998
GUKS_TPSS_GDF_S = [
    0.009869960126373794,
    -7.644876845548743e-05,
    -7.486598808904978e-05,
    3.589555892002395e-05,
    -0.018578607990334933,
    0.0009338328058569235,
    -0.00017447156024261713,
    0.0005846295159157974,
    -0.0017042845879189396,
]

E_BAR = 1e-12
G_BAR = 1e-12
GAMMA_BAR = 1e-10
FD_H = 1e-4
FD_BAR = 2e-8
STRESS_FD_BAR = 5e-7
VOLUME = A**3


@pytest.fixture(scope="module")
def sto3g():
    return ferric.BasisSet.bundled("sto-3g")


def _rows(flat):
    return [tuple(flat[3 * i : 3 * i + 3]) for i in range(len(flat) // 3)]


def _kw(**kw):
    return dict(omega=OMEGA, **GRID, **kw)


def _run(fn, atoms, mult, basis, functional, **kw):
    return fn(_mol(atoms, mult), _lat(A), basis, functional, **_kw(**kw))


OPEN = {
    "uks": (ferric.run_uks_gamma, ferric.run_uks_kpts),
    "roks": (ferric.run_roks_gamma, ferric.run_roks_kpts),
}
PINS = {
    "uks": (GUKS_SCAN_E, GUKS_SCAN_X, GUKS_SCAN_G, GUKS_SCAN_S_E, GUKS_SCAN_S),
    "roks": (GROKS_SCAN_E, GROKS_SCAN_X, GROKS_SCAN_G, GROKS_SCAN_S_E, GROKS_SCAN_S),
}
# TPSS: the CLI geometry is the SCAN one (the same fixture, GUKS_SCAN_X).
TPSS_PINS = {
    "uks": (GUKS_TPSS_E, GUKS_SCAN_X, GUKS_TPSS_G, GUKS_TPSS_S_E, GUKS_TPSS_S),
    "roks": (GROKS_TPSS_E, GROKS_SCAN_X, GROKS_TPSS_G, GROKS_TPSS_S_E, GROKS_TPSS_S),
}


@pytest.mark.parametrize("functional", ["SCAN", "TPSS"])
@pytest.mark.parametrize("route", ["uks", "roks"])
def test_gamma_open_shell_derivatives_equal_the_library(sto3g, route, functional):
    gamma_fn, _ = OPEN[route]
    e_f, x, g_lib, e_s, s_lib = (PINS if functional == "SCAN" else TPSS_PINS)[route]
    f = _run(gamma_fn, _rows(x), 2, sto3g, functional, with_gradient=True)
    s = _run(gamma_fn, H3, 2, sto3g, functional, with_stress=True)
    assert f.converged and s.converged
    de = max(abs(f.energy - e_f), abs(s.energy - e_s))
    dg = float(np.abs(f.gradient().ravel() - np.array(g_lib)).max())
    ds = float(np.abs(s.stress().ravel() - np.array(s_lib)).max())
    print(
        f"{route} {functional}: binding - library energy {de:.2e}, force {dg:.2e}, "
        f"stress {ds:.2e}"
    )
    assert np.abs(f.gradient()).max() > 1e-2 and np.abs(s.stress()).max() > 1e-3
    assert de < E_BAR and dg < G_BAR and ds < G_BAR
    # Another route is another force and stress: the pins tell routes apart
    # (the native PBE route; for TPSS also SCAN, the sibling functional).
    sibs = ["PBE"] if functional == "SCAN" else ["PBE", "SCAN"]
    for sib in sibs:
        p = _run(
            gamma_fn, _rows(x), 2, sto3g, sib, with_gradient=True, with_stress=True
        )
        assert np.abs(p.gradient() - f.gradient()).max() > 5e-4
        assert np.abs(p.stress() - s.stress()).max() > 1e-5


@pytest.mark.parametrize("route", ["uks", "roks"])
def test_gamma_open_shell_scan_derivatives_are_the_one_point_mesh_ones(sto3g, route):
    # An independent construction inside the binding: the (1, 1, 1) k-point
    # UKS / ROKS SCF and derivative (complex Bloch AOs, its own hcore / grid).
    gamma_fn, kpts_fn = OPEN[route]
    for functional in ("SCAN", "r2SCAN", "TPSS"):
        g = _run(
            gamma_fn,
            H3,
            2,
            sto3g,
            functional,
            with_gradient=True,
            with_stress=True,
            density_conv=1e-12,
        )
        k = kpts_fn(
            _mol(H3, 2),
            _lat(A),
            sto3g,
            functional,
            (1, 1, 1),
            **_kw(with_gradient=True, with_stress=True, grad_conv=1e-11),
        )
        dg = float(np.abs(g.gradient() - k.gradient()).max())
        ds = float(np.abs(g.stress() - k.stress()).max())
        print(f"{route} {functional}: Gamma vs 1x1x1 force {dg:.2e}, stress {ds:.2e}")
        assert np.abs(g.gradient()).max() > 1e-2 and np.abs(g.stress()).max() > 1e-3
        assert dg < GAMMA_BAR and ds < GAMMA_BAR
    # SCAN and r2SCAN differ on this cell (three orbitals): the route is not
    # a functional-blind one.
    scan = _run(gamma_fn, H3, 2, sto3g, "SCAN", with_gradient=True).gradient()
    r2 = _run(gamma_fn, H3, 2, sto3g, "r2SCAN", with_gradient=True).gradient()
    assert np.abs(scan - r2).max() > 1e-4


@pytest.mark.parametrize("functional", ["SCAN", "TPSS"])
@pytest.mark.parametrize("route", ["uks", "roks"])
def test_gamma_open_shell_derivatives_match_fd_of_the_binding_energy(
    sto3g, route, functional
):
    gamma_fn, _ = OPEN[route]
    r = _run(gamma_fn, H3, 2, sto3g, functional, with_gradient=True, with_stress=True)
    comps = [(0, 2), (2, 1)]
    fd = _fd(
        lambda at: _run(gamma_fn, at, 2, sto3g, functional).energy, H3, comps, FD_H
    )
    worst = max(abs(r.gradient()[i, x] - v) for (i, x), v in fd.items())
    print(f"{route} {functional} force vs FD of the binding energy {worst:.2e}")
    assert worst < FD_BAR

    def strained(h):
        atoms = [(x, y, z * (1.0 + h)) for x, y, z in H3]
        mol = _mol(atoms, 2)
        lat = _lat(A, A * (1.0 + h))
        return gamma_fn(mol, lat, sto3g, functional, **_kw()).energy

    de = (strained(FD_H) - strained(-FD_H)) / (2.0 * FD_H)
    analytic = r.stress()[2, 2] * VOLUME
    print(f"{route} {functional} dE/deps_zz: analytic {analytic:.10e} FD {de:.10e}")
    assert abs(analytic) > 1e-2 and abs(analytic - de) < STRESS_FD_BAR


def test_gamma_rks_scan_rsgdf_derivatives_equal_the_library(sto3g):
    f = _run(
        ferric.run_rks_gamma,
        _rows(GRKS_SCAN_GDF_X),
        1,
        sto3g,
        "SCAN",
        with_gradient=True,
        **RSGDF,
    )
    s = _run(ferric.run_rks_gamma, H2, 1, sto3g, "SCAN", with_stress=True, **RSGDF)
    assert f.converged and s.converged
    de = max(abs(f.energy - GRKS_SCAN_GDF_E), abs(s.energy - GRKS_SCAN_GDF_S_E))
    dg = float(np.abs(f.gradient().ravel() - np.array(GRKS_SCAN_GDF_G)).max())
    ds = float(np.abs(s.stress().ravel() - np.array(GRKS_SCAN_GDF_S)).max())
    print(
        f"RKS SCAN RS-GDF: binding - library energy {de:.2e}, force {dg:.2e}, stress {ds:.2e}"
    )
    assert np.abs(f.gradient()).max() > 1e-2 and np.abs(s.stress()).max() > 1e-3
    assert de < E_BAR and dg < G_BAR and ds < G_BAR
    # The dense-AFT J is another force: the route follows the SCF's own J.
    d = _run(
        ferric.run_rks_gamma,
        _rows(GRKS_SCAN_GDF_X),
        1,
        sto3g,
        "SCAN",
        with_gradient=True,
    )
    assert np.abs(d.gradient() - f.gradient()).max() > 1e-6


def test_gamma_rks_tpss_rsgdf_derivatives_equal_the_library(sto3g):
    f = _run(
        ferric.run_rks_gamma,
        _rows(GRKS_TPSS_GDF_X),
        1,
        sto3g,
        "TPSS",
        with_gradient=True,
        **RSGDF,
    )
    s = _run(ferric.run_rks_gamma, H2, 1, sto3g, "TPSS", with_stress=True, **RSGDF)
    assert f.converged and s.converged
    de = max(abs(f.energy - GRKS_TPSS_GDF_E), abs(s.energy - GRKS_TPSS_GDF_S_E))
    dg = float(np.abs(f.gradient().ravel() - np.array(GRKS_TPSS_GDF_G)).max())
    ds = float(np.abs(s.stress().ravel() - np.array(GRKS_TPSS_GDF_S)).max())
    print(
        f"RKS TPSS RS-GDF: binding - library energy {de:.2e}, force {dg:.2e}, stress {ds:.2e}"
    )
    assert np.abs(f.gradient()).max() > 1e-2 and np.abs(s.stress()).max() > 1e-3
    assert de < E_BAR and dg < G_BAR and ds < G_BAR
    # The dense-AFT J is another force: the route follows the SCF's own J.
    d = _run(
        ferric.run_rks_gamma,
        _rows(GRKS_TPSS_GDF_X),
        1,
        sto3g,
        "TPSS",
        with_gradient=True,
    )
    assert np.abs(d.gradient() - f.gradient()).max() > 1e-6


def test_gamma_rks_scan_rsgdf_derivatives_are_independent_of_the_route(sto3g):
    # Gamma vs the binding's own (1, 1, 1) RS-GDF k-point derivative, and FD
    # of the binding's own Gamma RS-GDF energy.
    for functional in ("SCAN", "r2SCAN", "TPSS"):
        g = _run(
            ferric.run_rks_gamma,
            H2,
            1,
            sto3g,
            functional,
            with_gradient=True,
            with_stress=True,
            **RSGDF,
        )
        k = ferric.run_rks_kpts(
            _mol(H2, 1),
            _lat(A),
            sto3g,
            functional,
            (1, 1, 1),
            **_kw(with_gradient=True, with_stress=True, **RSGDF),
        )
        dg = float(np.abs(g.gradient() - k.gradient()).max())
        ds = float(np.abs(g.stress() - k.stress()).max())
        print(
            f"RKS {functional} RS-GDF: Gamma vs 1x1x1 force {dg:.2e}, stress {ds:.2e}"
        )
        assert dg < 1e-8 and ds < 1e-8
    for functional in ("SCAN", "TPSS"):
        g = _run(
            ferric.run_rks_gamma, H2, 1, sto3g, functional, with_gradient=True, **RSGDF
        )
        comps = [(0, 2), (1, 0)]
        fd = _fd(
            lambda at: (
                _run(ferric.run_rks_gamma, at, 1, sto3g, functional, **RSGDF).energy
            ),
            H2,
            comps,
            FD_H,
        )
        worst = max(abs(g.gradient()[i, x] - v) for (i, x), v in fd.items())
        print(f"RKS {functional} RS-GDF force vs FD of the binding energy {worst:.2e}")
        assert worst < FD_BAR


@pytest.mark.parametrize("gdf", [False, True], ids=["dense", "rsgdf"])
def test_gamma_roks_rsh_stress_equals_the_library(sto3g, gdf):
    e_lib, s_lib = (
        (GROKS_HSE_GDF_S_E, GROKS_HSE_GDF_S) if gdf else (GROKS_HSE_S_E, GROKS_HSE_S)
    )
    r = _run(
        ferric.run_roks_gamma,
        H3,
        2,
        sto3g,
        "HSE06",
        with_stress=True,
        **(RSGDF if gdf else {}),
    )
    assert r.converged
    de = abs(r.energy - e_lib)
    ds = float(np.abs(r.stress().ravel() - np.array(s_lib)).max())
    print(
        f"ROKS HSE06 {'RS-GDF' if gdf else 'dense'}: binding - library energy "
        f"{de:.2e}, stress {ds:.2e}"
    )
    assert np.abs(r.stress()).max() > 1e-3
    assert de < E_BAR and ds < G_BAR
    # The dense and RS-GDF tensors differ (the fit error), as the CLI pins do.
    other = np.array(GROKS_HSE_S if gdf else GROKS_HSE_GDF_S)
    assert np.abs(np.array(s_lib) - other).max() > 1e-7


def test_gamma_roks_rsh_stress_matches_fd_of_the_binding_energy(sto3g):
    r = _run(ferric.run_roks_gamma, H3, 2, sto3g, "HSE06", with_stress=True)

    def strained(h):
        atoms = [(x, y, z * (1.0 + h)) for x, y, z in H3]
        return ferric.run_roks_gamma(
            _mol(atoms, 2), _lat(A, A * (1.0 + h)), sto3g, "HSE06", **_kw()
        ).energy

    # h = 1e-4: at 2e-4 and above the cubic cell's strain moves a periodic image
    # across the 14 Bohr XC-grid cutoff (the hard cutoff of issue #495 makes the
    # energy jump by ~1e-7 Ha), which is not a stress defect.
    h = 1e-4
    de = (strained(h) - strained(-h)) / (2.0 * h)
    analytic = r.stress()[2, 2] * VOLUME
    print(f"ROKS HSE06 dE/deps_zz: analytic {analytic:.10e} FD {de:.10e}")
    assert abs(analytic) > 1e-2 and abs(analytic - de) < 2e-7


def test_gamma_meta_gga_derivatives_that_stay_refused(sto3g):
    mol3 = _mol(H3, 2)
    for fn, route in ((ferric.run_uks_gamma, "UKS"), (ferric.run_roks_gamma, "ROKS")):
        for kw in ("with_gradient", "with_stress"):
            with pytest.raises(
                ValueError,
                match=rf"MGGA_X_TPSS: unsupported at the Gamma-point {route}",
            ):
                fn(mol3, _lat(A), sto3g, "MGGA_X_TPSS", **_kw(**{kw: True}))
            # The range-separated LC-TMLYP hybrid has an open-shell energy and
            # force / stress on the dense-AFT J/K only (#731); the SCAN0 / TPSSh
            # hybrids run on either J/K (test_pbc_open_mgga_hybrid_derivs.py).
            with pytest.raises(
                ValueError, match=r"validated on the dense-AFT J/K only"
            ):
                fn(
                    mol3,
                    _lat(A),
                    sto3g,
                    "HYB_MGGA_XC_LC_TMLYP",
                    **_kw(**{kw: True}, **RSGDF),
                )
        # ... and the RS-GDF LC-TMLYP energy is refused by name.
        with pytest.raises(ValueError, match=r"validated on the dense-AFT J/K only"):
            fn(mol3, _lat(A), sto3g, "HYB_MGGA_XC_LC_TMLYP", **_kw(**RSGDF))
    for kw in ("with_gradient", "with_stress"):
        with pytest.raises(ValueError, match=r"MGGA_X_TPSS"):
            ferric.run_rks_gamma(
                _mol(H2, 1),
                _lat(A),
                sto3g,
                "MGGA_X_TPSS",
                **_kw(**{kw: True}, **RSGDF),
            )


# ── open-shell Gamma SCAN / TPSS on the RS-GDF J (#492) ──

# (route, functional) -> force pin (E, g) and stress pin (E, sigma); a missing
# half is anchored by the independent tests below only.
GDF_PINS = {
    ("uks", "SCAN"): (
        (GUKS_SCAN_GDF_E, GUKS_SCAN_GDF_G),
        (GUKS_SCAN_GDF_S_E, GUKS_SCAN_GDF_S),
    ),
    ("roks", "SCAN"): (
        (GROKS_SCAN_GDF_E, GROKS_SCAN_GDF_G),
        (GROKS_SCAN_GDF_S_E, GROKS_SCAN_GDF_S),
    ),
    ("roks", "TPSS"): ((GROKS_TPSS_GDF_E, GROKS_TPSS_GDF_G), None),
    ("uks", "TPSS"): (None, (GUKS_TPSS_GDF_S_E, GUKS_TPSS_GDF_S)),
}


@pytest.mark.parametrize("route,functional", list(GDF_PINS))
def test_gamma_open_shell_rsgdf_derivatives_equal_the_library(sto3g, route, functional):
    gamma_fn, _ = OPEN[route]
    fpin, spin = GDF_PINS[(route, functional)]
    worst = 0.0
    if fpin is not None:
        e_f, g_lib = fpin
        f = _run(
            gamma_fn,
            _rows(GUKS_SCAN_X),
            2,
            sto3g,
            functional,
            with_gradient=True,
            **RSGDF,
        )
        assert f.converged and f.jk == "rsgdf"
        de = abs(f.energy - e_f)
        dg = float(np.abs(f.gradient().ravel() - np.array(g_lib)).max())
        print(
            f"{route} {functional} RS-GDF: binding - library energy {de:.2e}, force {dg:.2e}"
        )
        assert np.abs(f.gradient()).max() > 1e-2
        assert de < E_BAR and dg < G_BAR
        # The dense-AFT J is another force: the route follows the SCF's own J.
        d = _run(
            gamma_fn,
            _rows(GUKS_SCAN_X),
            2,
            sto3g,
            functional,
            with_gradient=True,
        )
        worst = float(np.abs(d.gradient() - f.gradient()).max())
        assert worst > 1e-6
    if spin is not None:
        e_s, s_lib = spin
        s = _run(gamma_fn, H3, 2, sto3g, functional, with_stress=True, **RSGDF)
        assert s.converged
        de = abs(s.energy - e_s)
        ds = float(np.abs(s.stress().ravel() - np.array(s_lib)).max())
        print(
            f"{route} {functional} RS-GDF: binding - library energy {de:.2e}, stress {ds:.2e}"
        )
        assert np.abs(s.stress()).max() > 1e-3
        assert de < E_BAR and ds < G_BAR
        d = _run(gamma_fn, H3, 2, sto3g, functional, with_stress=True)
        assert np.abs(d.stress() - s.stress()).max() > 1e-8


@pytest.mark.parametrize("functional", ["SCAN", "TPSS"])
@pytest.mark.parametrize("route", ["uks", "roks"])
def test_gamma_open_shell_rsgdf_derivatives_are_independent_of_the_route(
    sto3g, route, functional
):
    # Gamma vs the binding's own (1, 1, 1) RS-GDF k-point derivative (complex
    # Bloch AOs, its own hcore / fit / grid), and FD of the binding's own Gamma
    # RS-GDF energy (a fresh fit and SCF per displaced atom / strained cell).
    gamma_fn, kpts_fn = OPEN[route]
    g = _run(
        gamma_fn,
        H3,
        2,
        sto3g,
        functional,
        with_gradient=True,
        with_stress=True,
        density_conv=1e-12,
        **RSGDF,
    )
    k = kpts_fn(
        _mol(H3, 2),
        _lat(A),
        sto3g,
        functional,
        (1, 1, 1),
        **_kw(with_gradient=True, with_stress=True, grad_conv=1e-11, **RSGDF),
    )
    dg = float(np.abs(g.gradient() - k.gradient()).max())
    ds = float(np.abs(g.stress() - k.stress()).max())
    print(
        f"{route} {functional} RS-GDF: Gamma vs 1x1x1 force {dg:.2e}, stress {ds:.2e}"
    )
    assert np.abs(g.gradient()).max() > 1e-2 and np.abs(g.stress()).max() > 1e-3
    assert dg < GAMMA_BAR and ds < GAMMA_BAR
    comps = [(0, 2), (2, 1)]
    fd = _fd(
        lambda at: _run(gamma_fn, at, 2, sto3g, functional, **RSGDF).energy,
        H3,
        comps,
        FD_H,
    )
    worst = max(abs(g.gradient()[i, x] - v) for (i, x), v in fd.items())
    print(f"{route} {functional} RS-GDF force vs FD of the binding energy {worst:.2e}")
    assert worst < FD_BAR

    def strained(h):
        atoms = [(x, y, z * (1.0 + h)) for x, y, z in H3]
        return gamma_fn(
            _mol(atoms, 2), _lat(A, A * (1.0 + h)), sto3g, functional, **_kw(**RSGDF)
        ).energy

    de = (strained(FD_H) - strained(-FD_H)) / (2.0 * FD_H)
    analytic = g.stress()[2, 2] * VOLUME
    print(
        f"{route} {functional} RS-GDF dE/deps_zz: analytic {analytic:.10e} FD {de:.10e}"
    )
    assert abs(analytic) > 1e-2 and abs(analytic - de) < STRESS_FD_BAR
