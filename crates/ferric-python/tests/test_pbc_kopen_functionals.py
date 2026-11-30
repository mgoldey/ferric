"""Issue #492: the k-point functional-coverage lifts through the bindings.

* Open-shell TPSS (`run_uks_kpts`, `run_roks_kpts`: energy, `with_gradient`,
  `with_stress`, dense-AFT and RS-GDF J/K).
* `run_roks_kpts` SCAN / r2SCAN on `jk="rsgdf"`.
* wB97X (`HYB_GGA_XC_WB97X`, with it every libxc range-separated GGA hybrid)
  force and stress on UKS and ROKS, dense-AFT and RS-GDF J/K (the RKS rows are
  `test_pbc_kpoint_ks_gradients.py` and `test_pbc_krks.py`).

Anchors:

* Binding vs library: the pins below are the CLI `run_end` values of
  crates/ferric-cli/tests/periodic_kopen_functionals.rs (H3 doublet at the
  parsed-xyz Bohr positions X_H3, cubic a = 4 Bohr, bundled STO-3G, omega
  0.8 Bohr^-1, XC grid 20x50 with a 14 Bohr cutoff, exxdiv ewald,
  Gamma-centred 1x1x2, RS-GDF cc-pVDZ-RI), which that file proves equal to the
  library BIT FOR BIT (and, for the dense routes, equal to a central FD of the
  CLI's own energies). Bars E_BAR / G_BAR = 1e-11: the binding builds its cell
  from repr-Angstrom, the CLI from 12-decimal xyz; the measured difference is
  printed. Every pin also differs from its sibling (SCAN, HSE06, the other J/K)
  by far more, asserted in the CLI file.
* Independent construction inside the binding: one force component or
  sigma_zz against a central FD of the binding's own energies (h = 1e-4;
  uniaxial strain of the lattice c and every atom z for the stress).
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import _fd, _lat, _mol  # noqa: E402
from test_pbc_rsh_open_mgga_derivs import A, H3, RSGDF, X_H3, _kw, _rows  # noqa: E402

MESH = (1, 1, 2)
E_BAR = 1e-11
G_BAR = 1e-11
# The wB97X RS-GDF rows carry the attenuated fit at the CLI's default metric
# cut (1e-10): the binding builds its cell from repr-Angstrom and the CLI from
# 12-decimal xyz, and that ~1e-13 Bohr difference reaches the forces and stress
# at 4e-10 .. 5e-9 (measured; the same noise makes a finite difference of the
# CLI energies there ~1e-6). The bar stays below the sibling gaps the
# CLI file asserts (1.2e-5 Ha/Bohr, 5.5e-7 Ha/Bohr^3): >= 11x below them.
G_BAR_ATT = 5e-8
FD_H = 1e-4
FD_FORCE_BAR = 1e-7
FD_STRESS_BAR = 1e-8
WB97X = "HYB_GGA_XC_WB97X"

UKS_TPSS_DENSE_G_E = -1.6244938172126138
UKS_TPSS_DENSE_G = [
    0.000296819253655242,
    0.042354548971495966,
    0.2137450042625381,
    -0.005625401513944237,
    0.06059096059766632,
    -0.3570616091494251,
    0.005328582260289179,
    -0.10294550956917861,
    0.14331660488688164,
]
UKS_TPSS_GDF_SIGMA_E = -1.6245570751479979
UKS_TPSS_GDF_SIGMA = [
    0.010422011440003019,
    -7.967345582837558e-05,
    -5.062590689770289e-05,
    2.0299633731055033e-05,
    -0.0032025192561042862,
    0.0006606605183008221,
    -0.0001544102545147455,
    0.0004051657510972573,
    -0.010372431169679756,
]
ROKS_TPSS_DENSE_SIGMA_E = -1.6237153246336011
ROKS_TPSS_DENSE_SIGMA = [
    0.010419453713665884,
    -7.972325621164e-05,
    -5.036998902576938e-05,
    2.01906715000894e-05,
    -0.0031832701273328146,
    0.0006558452012330939,
    -0.00015404775307413225,
    0.0004035901451109963,
    -0.010368884335961056,
]
ROKS_TPSS_GDF_G_E = -1.6237787579184195
ROKS_TPSS_GDF_G = [
    0.00030368476256824057,
    0.04241551101176041,
    0.21480958408187475,
    -0.005600015593632328,
    0.06049714598944708,
    -0.3560242635031728,
    0.005296330831064547,
    -0.10291265700122862,
    0.14121467942129765,
]
ROKS_SCAN_GDF_G_E = -1.622085114484873
ROKS_SCAN_GDF_G = [
    0.0001330254426921535,
    0.042018162137582984,
    0.21335892566031414,
    -0.005639817899824847,
    0.06093553469895569,
    -0.35580367415170355,
    0.005506792457132747,
    -0.10295369683653925,
    0.14244474849137959,
]
ROKS_R2SCAN_GDF_SIGMA_E = -1.6200364903809306
ROKS_R2SCAN_GDF_SIGMA = [
    0.01052314932283157,
    -7.632210119636875e-05,
    -5.1782256928426776e-05,
    2.0411064800741397e-05,
    -0.0032178247125754355,
    0.0006519921291590076,
    -0.0001548599772234687,
    0.0004284359205187503,
    -0.010425386348309786,
]
UKS_WB97X_GDF_G_E = -1.6376698540366685
UKS_WB97X_GDF_G = [
    0.002463524287545073,
    0.03447547870323929,
    0.2069297084333443,
    -0.009042119590821166,
    0.0598188159617337,
    -0.36775703603795695,
    0.006578595303275639,
    -0.09429429466496829,
    0.160827327604587,
]
ROKS_WB97X_DENSE_G_E = -1.6371487530794968
ROKS_WB97X_DENSE_G = [
    0.0024637649073963965,
    0.034295665877260864,
    0.2079179472085982,
    -0.009044311228238327,
    0.05979741865237348,
    -0.367373155071605,
    0.006580546320840918,
    -0.09409308452962271,
    0.1594552078630018,
]
UKS_WB97X_DENSE_SIGMA_E = -1.6376292144518714
UKS_WB97X_DENSE_SIGMA = [
    0.009100178197813079,
    -7.254980057729093e-06,
    -0.00012691364266002408,
    3.0501837350720285e-05,
    -0.0034114321726129463,
    0.0006232646794368557,
    -0.00016945686353890896,
    0.0005245785653965113,
    -0.009655697010549857,
]
ROKS_WB97X_GDF_SIGMA_E = -1.637189417018694
ROKS_WB97X_GDF_SIGMA = [
    0.009099958575764643,
    -7.346062753340329e-06,
    -0.00012676648232906764,
    3.047952168910894e-05,
    -0.0033844799422730366,
    0.0006220441708770957,
    -0.00016921660144574895,
    0.000522798286979623,
    -0.00965858606586101,
]

CASES = [
    pytest.param(
        "uks",
        "TPSS",
        False,
        "force",
        UKS_TPSS_DENSE_G_E,
        UKS_TPSS_DENSE_G,
        id="kuks_tpss_force",
    ),
    pytest.param(
        "uks",
        "TPSS",
        True,
        "stress",
        UKS_TPSS_GDF_SIGMA_E,
        UKS_TPSS_GDF_SIGMA,
        id="kuks_tpss_rsgdf_stress",
    ),
    pytest.param(
        "roks",
        "TPSS",
        False,
        "stress",
        ROKS_TPSS_DENSE_SIGMA_E,
        ROKS_TPSS_DENSE_SIGMA,
        id="kroks_tpss_stress",
    ),
    pytest.param(
        "roks",
        "TPSS",
        True,
        "force",
        ROKS_TPSS_GDF_G_E,
        ROKS_TPSS_GDF_G,
        id="kroks_tpss_rsgdf_force",
    ),
    pytest.param(
        "roks",
        "SCAN",
        True,
        "force",
        ROKS_SCAN_GDF_G_E,
        ROKS_SCAN_GDF_G,
        id="kroks_scan_rsgdf_force",
    ),
    pytest.param(
        "roks",
        "r2SCAN",
        True,
        "stress",
        ROKS_R2SCAN_GDF_SIGMA_E,
        ROKS_R2SCAN_GDF_SIGMA,
        id="kroks_r2scan_rsgdf_stress",
    ),
    pytest.param(
        "uks",
        WB97X,
        True,
        "force",
        UKS_WB97X_GDF_G_E,
        UKS_WB97X_GDF_G,
        id="kuks_wb97x_rsgdf_force",
    ),
    pytest.param(
        "roks",
        WB97X,
        False,
        "force",
        ROKS_WB97X_DENSE_G_E,
        ROKS_WB97X_DENSE_G,
        id="kroks_wb97x_force",
    ),
    pytest.param(
        "uks",
        WB97X,
        False,
        "stress",
        UKS_WB97X_DENSE_SIGMA_E,
        UKS_WB97X_DENSE_SIGMA,
        id="kuks_wb97x_stress",
    ),
    pytest.param(
        "roks",
        WB97X,
        True,
        "stress",
        ROKS_WB97X_GDF_SIGMA_E,
        ROKS_WB97X_GDF_SIGMA,
        id="kroks_wb97x_rsgdf_stress",
    ),
]


@pytest.fixture(scope="module")
def sto3g():
    return ferric.BasisSet.bundled("sto-3g")


def _run(spin, atoms, basis, functional, gdf, lat=None, **kw):
    fn = {"uks": ferric.run_uks_kpts, "roks": ferric.run_roks_kpts}[spin]
    extra = RSGDF if gdf else {}
    return fn(
        _mol(atoms, 2), lat or _lat(A), basis, functional, MESH, **_kw(**extra, **kw)
    )


@pytest.mark.parametrize("spin,functional,gdf,task,e_pin,pin", CASES)
def test_binding_equals_the_cli_pin_and_matches_fd(
    sto3g, spin, functional, gdf, task, e_pin, pin
):
    deriv = {"with_gradient": True} if task == "force" else {"with_stress": True}
    r = _run(spin, _rows(X_H3), sto3g, functional, gdf, **deriv)
    assert r.converged and r.method == spin and r.functional == functional
    if gdf:
        assert r.jk == "rsgdf"
    got = (r.gradient() if task == "force" else r.stress()).ravel()
    de = abs(r.energy - e_pin)
    dd = float(np.abs(got - np.array(pin)).max())
    print(
        f"{spin} {functional} gdf={gdf} {task}: binding - CLI energy {de:.2e}, {dd:.2e}"
    )
    bar = G_BAR_ATT if (functional == WB97X and gdf) else G_BAR
    assert np.abs(got).max() > 1e-4 and de < E_BAR and dd < bar
    if task == "force":
        fd = _fd(
            lambda at: _run(spin, at, sto3g, functional, gdf).energy,
            H3,
            ((1, 2),),
            FD_H,
        )
        miss = abs(r.gradient()[1, 2] - fd[1, 2])
        print(f"{spin} {functional} gdf={gdf} force vs FD: {miss:.2e}")
        assert miss < FD_FORCE_BAR
    else:

        def energy(eps):
            at = [(x, y, z * (1.0 + eps)) for x, y, z in H3]
            return _run(
                spin, at, sto3g, functional, gdf, lat=_lat(A, A * (1.0 + eps))
            ).energy

        s = _run(spin, H3, sto3g, functional, gdf, with_stress=True).stress()
        fd = (energy(FD_H) - energy(-FD_H)) / (2.0 * FD_H) / A**3
        miss = abs(fd - s[2, 2])
        print(f"{spin} {functional} gdf={gdf} sigma_zz vs FD: {miss:.2e}")
        assert abs(s[2, 2]) > 1e-4 and miss < FD_STRESS_BAR


def test_open_shell_tpss_and_roks_rsgdf_energies_run(sto3g):
    """The energies themselves (the derivative rows above carry them too):
    open-shell TPSS at the Gamma point and on a k-mesh, ROKS SCAN on RS-GDF."""
    h3 = _rows(X_H3)
    for fn in (ferric.run_uks_gamma, ferric.run_roks_gamma):
        r = fn(_mol(h3, 2), _lat(A), sto3g, "TPSS", **_kw())
        assert r.converged and np.isfinite(r.energy)
    k = ferric.run_uks_kpts(_mol(h3, 2), _lat(A), sto3g, "TPSS", (1, 1, 1), **_kw())
    g = ferric.run_uks_gamma(_mol(h3, 2), _lat(A), sto3g, "TPSS", **_kw())
    print(f"UKS TPSS 1x1x1 - Gamma: {k.energy - g.energy:.2e}")
    assert abs(k.energy - g.energy) < 1e-9
    # The Gamma open-shell TPSS force runs (#492, anchored in
    # test_pbc_gamma_mgga_derivs.py); a raw component stays refused by name.
    with pytest.raises(
        ValueError, match="MGGA_X_TPSS: unsupported at the Gamma-point UKS"
    ):
        ferric.run_uks_gamma(
            _mol(h3, 2), _lat(A), sto3g, "MGGA_X_TPSS", **_kw(with_gradient=True)
        )
