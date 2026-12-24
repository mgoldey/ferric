"""Issue #492: the Gamma-point STRESS of plain ROHF and of non-range-separated,
non-meta-GGA ROKS (LDA / GGA / global hybrid) on the RS-GDF J/K through
`run_rohf_gamma` / `run_roks_gamma(jk="rsgdf", with_stress=True)`.

It used to be a ValueError ("no RS-GDF ROHF/ROKS stress entry point exists",
`ferric_pbc::stress::RO_RSGDF_STRESS_MSG`); it is now the routed 1x1x1 k-point
stress on the SCF's own fit (`ferric_pbc::gamma_mgga::gamma_{rohf,roks}_stress_jk`),
the same route the range-separated and meta-GGA ROKS stress already took.

Anchors:

* Binding vs CLI: the pins are the CLI's `run_end` values for the same cell
  (bundled STO-3G, cubic a = 4 Bohr H3 doublet, omega 0.8 Bohr^-1, XC grid 20x50
  with a 14 Bohr cutoff, exxdiv ewald, cc-pVDZ-RI), which
  crates/ferric-cli/tests/periodic_gamma_ro_rsgdf_stress.rs proves equal to the
  library BIT FOR BIT; the binding builds its cell from Angstrom = Bohr * 0.529...,
  so the bars are those of the sibling Gamma files (E_BAR, G_BAR).
* Independent constructions inside the binding: a central FD of the binding's
  own Gamma RS-GDF energy under the strain eps_zz (the lattice and the atoms
  scaled together), and the binding's own (1, 1, 1) RS-GDF k-point stress of the
  same SCF (`run_rohf_kpts` / `run_roks_kpts`).
* The dense-AFT J is another tensor: the route follows the SCF's own J.
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import (  # noqa: E402
    BOHR_IN_ANGSTROM,
    _lat,
    _mol,
)

A = 4.0
OMEGA = 0.8 / BOHR_IN_ANGSTROM
GRID = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)
RSGDF = dict(jk="rsgdf", auxbasis="cc-pvdz-ri")
H3 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5), (0.3, 1.9, 0.4)]
VOLUME = A**3
E_BAR = 1e-12
G_BAR = 1e-12

# CLI run_end values (== the library bit for bit), see the module doc:
# tag -> (energy, sigma row-major).
PINS: dict[str, tuple[float, list[float]]] = {
    "rohf": (
        -1.6188992543275842,
        [
            0.01068100640381949,
            5.687471062109873e-5,
            -0.0001909398837677215,
            5.6874710621096985e-5,
            -0.019466117693748668,
            0.0007146599635793122,
            -0.00019093988376772694,
            0.0007146599635793145,
            0.00037688251371543286,
        ],
    ),
    "PBE": (
        -1.4986939118763793,
        [
            0.009310236786839707,
            -7.288049838606052e-5,
            -7.768375862611582e-5,
            3.532615583867905e-5,
            -0.018982989300434218,
            0.0008974580867415541,
            -0.0001720929351319932,
            0.0005864041532950166,
            -0.0020123062759231022,
        ],
    ),
    "PBE0": (
        -1.550338630542628,
        [
            0.009848119151610775,
            -4.612598001208304e-5,
            -0.00010189900217227654,
            3.9849589552805816e-5,
            -0.019004357671641277,
            0.0008616951855596175,
            -0.00017667240895453149,
            0.0006110503375577623,
            -0.0013191351655784216,
        ],
    ),
}


@pytest.fixture(scope="module")
def sto3g():
    return ferric.BasisSet.bundled("sto-3g")


def _run(basis, f, lat=None, atoms=H3, **kw):
    lat = _lat(A) if lat is None else lat
    if f is None:
        return ferric.run_rohf_gamma(
            _mol(atoms, 2), lat, basis, omega_ang=OMEGA, density_conv=1e-12, **kw
        )
    return ferric.run_roks_gamma(
        _mol(atoms, 2), lat, basis, f, omega_ang=OMEGA, density_conv=1e-12, **GRID, **kw
    )


def _k1(basis, f, **kw):
    mesh = (1, 1, 1)
    if f is None:
        return ferric.run_rohf_kpts(
            _mol(H3, 2), _lat(A), basis, mesh, omega_ang=OMEGA, **kw
        )
    return ferric.run_roks_kpts(
        _mol(H3, 2), _lat(A), basis, f, mesh, omega_ang=OMEGA, **GRID, **kw
    )


@pytest.mark.parametrize("f", [None, "PBE", "PBE0"])
def test_gamma_rsgdf_stress_equals_the_cli_pins(sto3g, f):
    tag = f or "rohf"
    r = _run(sto3g, f, with_stress=True, **RSGDF)
    assert r.converged and r.jk == "rsgdf"
    e_cli, s_cli = PINS[tag]
    de = abs(r.energy - e_cli)
    ds = float(np.abs(r.stress().ravel() - np.array(s_cli)).max())
    print(f"{tag} RS-GDF: binding - CLI energy {de:.2e}, stress {ds:.2e}")
    assert np.abs(r.stress()).max() > 1e-3
    assert de < E_BAR and ds < G_BAR
    # Sibling: the dense-AFT J (the native entry) is another tensor.
    d = _run(sto3g, f, with_stress=True)
    assert np.abs(d.stress() - r.stress()).max() > 1e-7


@pytest.mark.parametrize("f", [None, "PBE", "PBE0"])
def test_gamma_rsgdf_stress_is_the_one_point_k_stress_and_matches_fd(sto3g, f):
    g = _run(sto3g, f, with_stress=True, **RSGDF)
    k = _k1(sto3g, f, with_stress=True, **RSGDF)
    dk = float(np.abs(g.stress() - k.stress()).max())
    print(f"{f}: Gamma vs the binding's (1, 1, 1) k-point stress {dk:.2e}")
    assert dk < 1e-9

    def strained(h):
        atoms = [(x, y, z * (1.0 + h)) for x, y, z in H3]
        return _run(sto3g, f, lat=_lat(A, A * (1.0 + h)), atoms=atoms, **RSGDF).energy

    # h = 1e-4 (a cubic-cell strain of 2e-4 moves a periodic image across the
    # 14 Bohr XC-grid cutoff, issue #495: not a stress defect).
    h = 1e-4
    fd = (strained(h) - strained(-h)) / (2.0 * h)
    analytic = g.stress()[2, 2] * VOLUME
    print(f"{f}: dE/deps_zz analytic {analytic:.10e} FD {fd:.10e}")
    assert abs(analytic) > 1e-2 and abs(analytic - fd) < 5e-7


def test_the_rsgdf_stress_of_other_functionals_keeps_its_own_gates(sto3g):
    # A HYBRID meta-GGA with a range split has no anchor (mgoldey/ferric#731);
    # on the open-shell RS-GDF route the functional gate refuses it by name before
    # the split gate (the pure SCAN / r2SCAN / TPSS split is anchored).
    with pytest.raises(ValueError, match="SCAN0"):
        _run(sto3g, "SCAN0", with_stress=True, range_split=True, **RSGDF)
