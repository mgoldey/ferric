"""Issue #731: the open-shell (UKS, ROKS) force and stress of the global hybrid
meta-GGAs SCAN0 and TPSSh and the range-separated LC-TMLYP through the bindings,
at a k-mesh and at the Gamma point (the library gates
`check_deriv_functional` / `check_gamma_{uks,roks}_request` were the only
refusal, so lifting them flips the bindings with no binding change; this file
checks the BINDING).

Anchors:

* Binding vs library: the numbers below are the CLI's `run_end` values for the
  same cell (bundled STO-3G, cubic a = 4 Bohr, omega 0.8 Bohr^-1, XC grid 20x50
  with a 14 Bohr cutoff, exxdiv ewald, the Gamma-centred 1x1x2 mesh or the Gamma
  point), which crates/ferric-cli/tests/periodic_open_mgga_hybrid_derivs.rs and
  periodic_gamma_mgga_derivs.rs prove equal to the library BIT FOR BIT. The force
  pins are at the geometry the CLI logged (zero optimizer steps). The binding
  builds its cell from Angstrom = Bohr * 0.529..., so the binding - library gap is
  recorded at the bar; every pin also asserts the pure parent (SCAN / TPSS) is
  far away.
* Independent construction inside the binding: a central FD of the binding's OWN
  energy (force component, and the strain eps_zz of the lattice with the atoms
  scaled with it).
* The refusals that remain are in test_pbc_mgga_hybrid.py.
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
KSCF = dict(energy_conv=1e-12, grad_conv=1e-9, max_iter=200)
GSCF = dict(density_conv=1e-10)
H3 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5), (0.3, 1.9, 0.4)]
MESH = (1, 1, 2)
LC = "HYB_MGGA_XC_LC_TMLYP"

# CLI == library `run_end` values (k-uks-scan0-f, k-roks-scan0-s, g-uks-scan0-f,
# g-roks-scan0-s of the CLI tests named above).
X = [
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
KUKS_SCAN0_E = -1.6400906317314186
KUKS_SCAN0_G = [
    0.001269148912568725,
    0.0359779231923956,
    0.20842380861259335,
    -0.007365705239288007,
    0.06234010984032606,
    -0.3693744220455555,
    0.006096556326719197,
    -0.09831803303271403,
    0.16095061343296324,
]
KROKS_SCAN0_E = -1.6391518780541203
KROKS_SCAN0_S = [
    0.010493875039394224,
    -5.088507831380699e-05,
    -7.84151495335384e-05,
    2.314819176329624e-05,
    -0.0025088150701646997,
    0.0006471406151067259,
    -0.0001589603833660444,
    0.00048562338558295686,
    -0.010555814197903517,
]
GUKS_SCAN0_E = -1.5783330213721003
GUKS_SCAN0_G = [
    0.0003439807237096502,
    0.06672876838703223,
    0.1273634200190584,
    -0.012349646760159668,
    0.10251040205997998,
    -0.3051385453105807,
    0.012005666036450008,
    -0.16923917044701453,
    0.1777751252915051,
]
GROKS_SCAN0_E = -1.5765817273411615
GROKS_SCAN0_S = [
    0.010125686816249063,
    -4.505477997780176e-05,
    -0.00010044546024085605,
    2.789161117216585e-05,
    -0.018989978180065006,
    0.0008366149316206563,
    -0.00017477528883904186,
    0.0005711681632871385,
    -0.000982441776471968,
]

PIN_BAR = 1e-12
SIBLING_GAP = 1e-4


@pytest.fixture(scope="module")
def basis():
    return ferric.BasisSet.bundled("sto-3g")


def _rows(flat):
    return [tuple(flat[3 * i : 3 * i + 3]) for i in range(len(flat) // 3)]


def _k(fn, atoms, basis, f, **kw):
    return fn(
        _mol(atoms, 2), _lat(A), basis, f, MESH, omega=OMEGA, **GRID, **KSCF, **kw
    )


def _g(fn, atoms, basis, f, **kw):
    return fn(_mol(atoms, 2), _lat(A), basis, f, omega=OMEGA, **GRID, **GSCF, **kw)


# --------------------------------------------------- binding == library pins


def test_kpoint_uks_scan0_force_equals_the_library_and_not_scan(basis):
    r = _k(ferric.run_uks_kpts, _rows(X), basis, "SCAN0", with_gradient=True)
    assert r.converged
    d = float(np.abs(r.gradient().ravel() - np.array(KUKS_SCAN0_G)).max())
    de = abs(r.energy - KUKS_SCAN0_E)
    print(f"k UKS SCAN0 force: binding - library {d:.2e} (E {de:.2e})")
    assert d < PIN_BAR and de < 1e-12
    gp = _k(ferric.run_uks_kpts, _rows(X), basis, "SCAN", with_gradient=True)
    assert np.abs(gp.gradient().ravel() - np.array(KUKS_SCAN0_G)).max() > SIBLING_GAP


def test_kpoint_roks_scan0_stress_equals_the_library_and_not_scan(basis):
    r = _k(ferric.run_roks_kpts, H3, basis, "SCAN0", with_stress=True)
    assert r.converged
    d = float(np.abs(r.stress().ravel() - np.array(KROKS_SCAN0_S)).max())
    de = abs(r.energy - KROKS_SCAN0_E)
    print(f"k ROKS SCAN0 stress: binding - library {d:.2e} (E {de:.2e})")
    assert d < PIN_BAR and de < 1e-12
    sp = _k(ferric.run_roks_kpts, H3, basis, "SCAN", with_stress=True)
    assert np.abs(sp.stress().ravel() - np.array(KROKS_SCAN0_S)).max() > 1e-5


def test_gamma_uks_scan0_force_equals_the_library_and_not_scan(basis):
    r = _g(ferric.run_uks_gamma, _rows(X), basis, "SCAN0", with_gradient=True)
    assert r.converged
    d = float(np.abs(r.gradient().ravel() - np.array(GUKS_SCAN0_G)).max())
    de = abs(r.energy - GUKS_SCAN0_E)
    print(f"Gamma UKS SCAN0 force: binding - library {d:.2e} (E {de:.2e})")
    assert d < PIN_BAR and de < 1e-12
    gp = _g(ferric.run_uks_gamma, _rows(X), basis, "SCAN", with_gradient=True)
    assert np.abs(gp.gradient().ravel() - np.array(GUKS_SCAN0_G)).max() > SIBLING_GAP


def test_gamma_roks_scan0_stress_equals_the_library_and_not_scan(basis):
    r = _g(ferric.run_roks_gamma, H3, basis, "SCAN0", with_stress=True)
    assert r.converged
    d = float(np.abs(r.stress().ravel() - np.array(GROKS_SCAN0_S)).max())
    de = abs(r.energy - GROKS_SCAN0_E)
    print(f"Gamma ROKS SCAN0 stress: binding - library {d:.2e} (E {de:.2e})")
    assert d < PIN_BAR and de < 1e-12
    sp = _g(ferric.run_roks_gamma, H3, basis, "SCAN", with_stress=True)
    assert np.abs(sp.stress().ravel() - np.array(GROKS_SCAN0_S)).max() > 1e-5


# ------------------------------------------- force / stress vs FD of the binding

FD_H = 1e-4
FORCE_BAR = 2e-8
STRESS_BAR = 5e-7


def _force_fd_case(run, f, comps=((1, 2), (2, 1))):
    r = run(H3, f, with_gradient=True)
    assert r.converged
    g = r.gradient()
    assert np.abs(g).max() > 1e-3
    fd = _fd(lambda at: run(at, f).energy, H3, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{f}: force vs FD of the binding energy {worst:.2e}")
    assert worst < FORCE_BAR


def _stress_fd_case(run_scaled, f):
    """dE/d(eps_zz) of the binding energy against sigma_zz (Omega sigma = dE/deps)."""
    sigma = run_scaled(0.0, f, with_stress=True).stress()
    assert sigma.shape == (3, 3) and abs(sigma[2, 2]) > 1e-4

    de = (run_scaled(FD_H, f).energy - run_scaled(-FD_H, f).energy) / (2.0 * FD_H)
    analytic = A**3 * sigma[2, 2]
    print(f"{f}: Omega sigma_zz {analytic!r} vs FD {de!r}")
    assert abs(analytic - de) < STRESS_BAR


def _scaled_k(fn, basis):
    def run(s, f, **kw):
        atoms = [(x, y, z * (1.0 + s)) for x, y, z in H3]
        return fn(
            _mol(atoms, 2),
            _lat(A, A * (1.0 + s)),
            basis,
            f,
            MESH,
            omega=OMEGA,
            **GRID,
            **KSCF,
            **kw,
        )

    return run


def _scaled_g(fn, basis):
    def run(s, f, **kw):
        atoms = [(x, y, z * (1.0 + s)) for x, y, z in H3]
        return fn(
            _mol(atoms, 2),
            _lat(A, A * (1.0 + s)),
            basis,
            f,
            omega=OMEGA,
            **GRID,
            **GSCF,
            **kw,
        )

    return run


@pytest.mark.parametrize("f", ["SCAN0", "TPSSh", LC])
def test_kpoint_uks_force_matches_fd_of_the_binding_energy(basis, f):
    _force_fd_case(lambda at, fn, **kw: _k(ferric.run_uks_kpts, at, basis, fn, **kw), f)


@pytest.mark.parametrize("f", ["SCAN0", LC])
def test_kpoint_roks_force_matches_fd_of_the_binding_energy(basis, f):
    _force_fd_case(
        lambda at, fn, **kw: _k(ferric.run_roks_kpts, at, basis, fn, **kw), f
    )


@pytest.mark.parametrize("f", ["TPSSh", LC])
def test_gamma_uks_force_matches_fd_of_the_binding_energy(basis, f):
    _force_fd_case(
        lambda at, fn, **kw: _g(ferric.run_uks_gamma, at, basis, fn, **kw), f
    )


@pytest.mark.parametrize("f", ["SCAN0", LC])
def test_gamma_roks_force_matches_fd_of_the_binding_energy(basis, f):
    _force_fd_case(
        lambda at, fn, **kw: _g(ferric.run_roks_gamma, at, basis, fn, **kw), f
    )


@pytest.mark.parametrize("f", ["SCAN0", LC])
def test_kpoint_uks_stress_matches_fd_of_the_binding_energy(basis, f):
    _stress_fd_case(_scaled_k(ferric.run_uks_kpts, basis), f)


@pytest.mark.parametrize("f", ["TPSSh", LC])
def test_kpoint_roks_stress_matches_fd_of_the_binding_energy(basis, f):
    _stress_fd_case(_scaled_k(ferric.run_roks_kpts, basis), f)


@pytest.mark.parametrize("f", ["SCAN0", LC])
def test_gamma_uks_stress_matches_fd_of_the_binding_energy(basis, f):
    _stress_fd_case(_scaled_g(ferric.run_uks_gamma, basis), f)


@pytest.mark.parametrize("f", ["TPSSh", LC])
def test_gamma_roks_stress_matches_fd_of_the_binding_energy(basis, f):
    _stress_fd_case(_scaled_g(ferric.run_roks_gamma, basis), f)


# ------------------------------------------------------- RS-GDF J/K reachable


@pytest.mark.parametrize(
    "fn, gamma",
    [
        (ferric.run_uks_kpts, False),
        (ferric.run_roks_gamma, True),
    ],
)
def test_scan0_force_runs_on_rsgdf_and_differs_from_dense(basis, fn, gamma):
    rs = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")
    run = _g if gamma else _k
    a = run(fn, _rows(X), basis, "SCAN0", with_gradient=True, **rs)
    b = run(fn, _rows(X), basis, "SCAN0", with_gradient=True)
    assert a.converged and a.jk == "rsgdf"
    d = float(np.abs(a.gradient() - b.gradient()).max())
    print(f"SCAN0 RS-GDF vs dense force: {d:.2e}")
    assert d > 1e-6
