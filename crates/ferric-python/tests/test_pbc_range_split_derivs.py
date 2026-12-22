"""Issue #498: forces and stress of the RANGE-SPLIT RS-GDF build through the
bindings (`range_split=` together with `with_gradient` / `with_stress`).

The library (`ferric_pbc::rsgdf::split_gate`) differentiates the split along
its partition and owns the physics (crates/ferric-pbc/tests/
pbc_grad_rsgdf_split.rs, pbc_krsgdf_split.rs, pbc_kstress.rs,
pbc_kuxcstress_ro_rsgdf.rs, pbc_kxcgrad_hybrid.rs). The gate lists the routes
with an anchor there: every SCF route, at the Gamma point (RHF, UHF, RKS, UKS:
force and stress; ROHF, ROKS: force, the Gamma RS-GDF ROHF / ROKS stress has no
entry, split or not) and at a k-point mesh, for LDA, GGA and global-hybrid
functionals and the pure SCAN / r2SCAN / TPSS at any lambda; a hybrid meta-GGA
with a split is refused with the library's wording. This file checks the BINDING:

* PHYSICS: the analytic force and the full stress tensor against a central
  finite difference of the binding's OWN split energy (so a derivative of the
  unsplit build, or a split that was silently dropped on the derivative path,
  cannot pass: the split counters prove the split ran, and the split force is
  asserted to be NOT bit-equal to the unsplit one yet within the split's
  truncation of it);
* GLUE: the binding equals the CLI's `run_end` numbers on the same cell
  (constants measured from crates/ferric-cli/tests/periodic_range_split_derivs.rs,
  which holds the CLI == library bit-for-bit anchors), so binding == library;
* REFUSALS with the library's exact wording.

MEASURED (2026-11-30, release build, OPENBLAS_NUM_THREADS=1; see each test).
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

from test_pbc_kpoint_gradients import (  # noqa: E402,F401  (fixtures re-exported)
    BOHR_IN_ANGSTROM,
    H2_A,
    H2_ATOMS,
    H3_A,
    H3_ATOMS,
    OMEGA,
    SCF,
    _fd,
    _lat,
    _mol,
    basis,
)
from test_pbc_kpoint_open_shell_and_stress import (  # noqa: E402
    _full_stress_vs_fd,
)

AUX = "cc-pvdz-ri"
OFF = dict(jk="rsgdf", auxbasis=AUX)
SPLIT = dict(jk="rsgdf", auxbasis=AUX, range_split=True)
FD_H = 1e-4
# Measured force misses are ~1e-9 (the h^2 floor of these cells); 1e-7 leaves
# two decades while the split mutants of the Rust suites miss by >= 2.8e-4.
FORCE_BAR = 1e-7
# The split is an exact decomposition of the same fitted energy: its force
# and stress equal the unsplit ones to the split's truncation (1e-9..1e-7).
UNSPLIT_BAR = 1e-6
CLI_BAR = 1e-12
# The binding's k-point RS-GDF differs from the CLI's by kernel drift (the
# k-point column rotation is `Auto` in the binding, `on` in the CLI).
K_FORCE_CLI_BAR = 1e-7
CLI_BAR_G = 1e-8
K_STRESS_CLI_BAR = 1e-8
KSCF = dict(SCF)
GAMMA_SCF = dict(density_conv=1e-12, max_iter=400)
KMESH = (1, 1, 2)
COUNTERS = ("rsgdf split orbital prims smooth", "rsgdf split aux prims smooth")


def _gamma(fn, atoms, basis, *args, a=H2_A, mult=1, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult), _lat(a), basis, *args, omega=OMEGA, **GAMMA_SCF, **kw
    )


def _gamma_lat(fn, atoms, lat, basis, *args, mult=1, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult), lat, basis, *args, omega=OMEGA, **GAMMA_SCF, **kw
    )


def _k(fn, atoms, basis, *args, a=H2_A, mesh=KMESH, mult=1, lat=None, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult),
        lat if lat is not None else _lat(a),
        basis,
        *args,
        mesh,
        omega=OMEGA,
        **KSCF,
        **kw,
    )


def _split_ran(r):
    c = r.timings["counters"]
    assert all(c.get(n, 0) > 0 for n in COUNTERS), c


def _force_vs_fd(g, atoms, energy, tag, comps):
    assert g.shape == (len(atoms), 3) and np.isfinite(g).all()
    assert np.abs(g).max() > 1e-3, f"{tag}: trivial gradient, FD check is vacuous"
    fd = _fd(energy, atoms, comps, FD_H)
    worst = max(abs(g[i, x] - v) for (i, x), v in fd.items())
    print(f"{tag}: force vs FD {worst:.2e}")
    assert worst < FORCE_BAR, f"{tag}: analytic vs FD max miss {worst:.3e}"


def _not_the_unsplit_one(tag, split, off, kind, tol=UNSPLIT_BAR):
    """The split derivative is another set of bits than the unsplit one
    (so the split reached the derivative) within the split's truncation."""
    s, o = getattr(split, kind)(), getattr(off, kind)()
    d = float(np.abs(s - o).max())
    print(f"{tag}: split vs unsplit {kind} differs by {d:.2e}")
    assert not np.array_equal(s, o), f"{tag}: the split changed no {kind} bit"
    assert d < tol, f"{tag}: split {kind} is not the unsplit one: {d:e}"


# ─────────────────────────────────────────────────────── Gamma point ──


def test_gamma_rhf_split_force_and_stress_match_fd_of_own_energy(basis):
    r = _gamma(
        "run_rhf_gamma", H2_ATOMS, basis, with_gradient=True, with_stress=True, **SPLIT
    )
    assert r.converged
    _split_ran(r)
    off = _gamma(
        "run_rhf_gamma", H2_ATOMS, basis, with_gradient=True, with_stress=True, **OFF
    )
    _not_the_unsplit_one("Gamma RHF", r, off, "gradient")
    _not_the_unsplit_one("Gamma RHF", r, off, "stress")
    assert np.abs(r.gradient().sum(axis=0)).max() < 1e-8
    _force_vs_fd(
        r.gradient(),
        H2_ATOMS,
        lambda at: _gamma("run_rhf_gamma", at, basis, **SPLIT).energy,
        "Gamma RHF split",
        [(0, 0), (0, 2), (1, 1), (1, 2)],
    )

    def energy(atoms, lat):
        return _gamma_lat("run_rhf_gamma", atoms, lat, basis, **SPLIT).energy

    miss = _full_stress_vs_fd(r.stress(), H2_A**3, energy, H2_ATOMS, H2_A, "Gamma RHF")
    print(f"Gamma RHF split stress vs FD (six components): {miss:.2e}")


def test_gamma_uhf_split_force_matches_fd_of_own_energy(basis):
    kw = dict(mult=2, a=H3_A)
    r = _gamma(
        "run_uhf_gamma",
        H3_ATOMS,
        basis,
        with_gradient=True,
        with_stress=True,
        **kw,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    off = _gamma("run_uhf_gamma", H3_ATOMS, basis, with_gradient=True, **kw, **OFF)
    _not_the_unsplit_one("Gamma UHF", r, off, "gradient")
    assert r.stress().shape == (3, 3)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: _gamma("run_uhf_gamma", at, basis, **kw, **SPLIT).energy,
        "Gamma UHF split",
        [(0, 0), (2, 1), (1, 2)],
    )


# ───────────────────────────────────────────────────────── k-point mesh ──


def test_kpoint_rhf_split_force_and_stress_match_fd_of_own_energy(basis):
    r = _k(
        "run_rhf_kpts", H2_ATOMS, basis, with_gradient=True, with_stress=True, **SPLIT
    )
    assert r.converged
    _split_ran(r)
    off = _k(
        "run_rhf_kpts", H2_ATOMS, basis, with_gradient=True, with_stress=True, **OFF
    )
    _not_the_unsplit_one("k RHF", r, off, "gradient")
    _not_the_unsplit_one("k RHF", r, off, "stress")
    _force_vs_fd(
        r.gradient(),
        H2_ATOMS,
        lambda at: _k("run_rhf_kpts", at, basis, **SPLIT).energy,
        "k RHF split",
        [(0, 0), (0, 2), (1, 1), (1, 2)],
    )

    def energy(atoms, lat):
        return _k("run_rhf_kpts", atoms, basis, lat=lat, **SPLIT).energy

    miss = _full_stress_vs_fd(r.stress(), H2_A**3, energy, H2_ATOMS, H2_A, "k RHF")
    print(f"k RHF split stress vs FD (six components): {miss:.2e}")


def test_kpoint_uhf_split_force_matches_fd_of_own_energy(basis):
    kw = dict(mult=2, a=H3_A)
    r = _k(
        "run_uhf_kpts",
        H3_ATOMS,
        basis,
        with_gradient=True,
        with_stress=True,
        **kw,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    assert r.stress().shape == (3, 3)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: _k("run_uhf_kpts", at, basis, **kw, **SPLIT).energy,
        "k UHF split",
        [(0, 0), (2, 1), (1, 2)],
    )


def test_kpoint_rohf_split_force_matches_fd_of_own_energy(basis):
    kw = dict(mult=2, a=H3_A)
    r = _k("run_rohf_kpts", H3_ATOMS, basis, with_gradient=True, **kw, **SPLIT)
    assert r.converged
    _split_ran(r)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: _k("run_rohf_kpts", at, basis, **kw, **SPLIT).energy,
        "k ROHF split",
        [(0, 0), (2, 1), (1, 2)],
    )


# ───────────────────────────────── Kohn-Sham and open-shell routes (new) ──
# The XC grid and neighbour cutoff are fixed so every finite difference sees
# one energy surface (a cutoff of 8 Bohr leaves a hard-mask step of 4e-7 in
# the zz strain FD of the H2 RKS energy; 14 Bohr removes it).
KS = dict(n_radial=20, n_angular=50, neighbour_cutoff=14.0 * BOHR_IN_ANGSTROM)


def test_gamma_rks_b3lyp_split_force_and_stress_match_fd_of_own_energy(basis):
    r = _gamma(
        "run_rks_gamma",
        H2_ATOMS,
        basis,
        "B3LYP",
        with_gradient=True,
        with_stress=True,
        **KS,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    off = _gamma(
        "run_rks_gamma",
        H2_ATOMS,
        basis,
        "B3LYP",
        with_gradient=True,
        with_stress=True,
        **KS,
        **OFF,
    )
    _not_the_unsplit_one("Gamma RKS B3LYP", r, off, "gradient")
    _not_the_unsplit_one("Gamma RKS B3LYP", r, off, "stress")
    _force_vs_fd(
        r.gradient(),
        H2_ATOMS,
        lambda at: _gamma("run_rks_gamma", at, basis, "B3LYP", **KS, **SPLIT).energy,
        "Gamma RKS B3LYP split",
        [(0, 0), (0, 2), (1, 1)],
    )

    def energy(atoms, lat):
        return _gamma_lat(
            "run_rks_gamma", atoms, lat, basis, "B3LYP", **KS, **SPLIT
        ).energy

    miss = _full_stress_vs_fd(
        r.stress(), H2_A**3, energy, H2_ATOMS, H2_A, "Gamma RKS B3LYP"
    )
    print(f"Gamma RKS B3LYP split stress vs FD (six components): {miss:.2e}")


@pytest.mark.parametrize("functional", ["PBE0", "PBE", "SCAN"])
def test_gamma_uks_split_force_and_stress_match_fd_of_own_energy(basis, functional):
    kw = dict(mult=2, a=H3_A)
    r = _gamma(
        "run_uks_gamma",
        H3_ATOMS,
        basis,
        functional,
        with_gradient=True,
        with_stress=True,
        **kw,
        **KS,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    off = _gamma(
        "run_uks_gamma",
        H3_ATOMS,
        basis,
        functional,
        with_gradient=True,
        with_stress=True,
        **kw,
        **KS,
        **OFF,
    )
    _not_the_unsplit_one(f"Gamma UKS {functional}", r, off, "gradient")
    _not_the_unsplit_one(f"Gamma UKS {functional}", r, off, "stress")
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: (
            _gamma("run_uks_gamma", at, basis, functional, **kw, **KS, **SPLIT).energy
        ),
        f"Gamma UKS {functional} split",
        [(0, 0), (2, 1), (1, 2)],
    )

    def energy(atoms, lat):
        return _gamma_lat(
            "run_uks_gamma", atoms, lat, basis, functional, mult=2, **KS, **SPLIT
        ).energy

    miss = _full_stress_vs_fd(
        r.stress(), H3_A**3, energy, H3_ATOMS, H3_A, f"Gamma UKS {functional}"
    )
    print(f"Gamma UKS {functional} split stress vs FD (six components): {miss:.2e}")


def test_gamma_rohf_and_roks_split_forces_match_fd_of_own_energy(basis):
    kw = dict(mult=2, a=H3_A)
    r = _gamma("run_rohf_gamma", H3_ATOMS, basis, with_gradient=True, **kw, **SPLIT)
    assert r.converged
    _split_ran(r)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: _gamma("run_rohf_gamma", at, basis, **kw, **SPLIT).energy,
        "Gamma ROHF split",
        [(0, 0), (2, 1), (1, 2)],
    )
    r = _gamma(
        "run_roks_gamma",
        H3_ATOMS,
        basis,
        "PBE",
        with_gradient=True,
        **kw,
        **KS,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: (
            _gamma("run_roks_gamma", at, basis, "PBE", **kw, **KS, **SPLIT).energy
        ),
        "Gamma ROKS PBE split",
        [(0, 0), (2, 1), (1, 2)],
    )


@pytest.mark.parametrize("functional", ["PBE0", "LDA", "SCAN"])
def test_kpoint_uks_split_force_and_stress_match_fd_of_own_energy(basis, functional):
    kw = dict(mult=2, a=H3_A)
    r = _k(
        "run_uks_kpts",
        H3_ATOMS,
        basis,
        functional,
        with_gradient=True,
        with_stress=True,
        **kw,
        **KS,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    off = _k(
        "run_uks_kpts",
        H3_ATOMS,
        basis,
        functional,
        with_gradient=True,
        with_stress=True,
        **kw,
        **KS,
        **OFF,
    )
    _not_the_unsplit_one(f"k UKS {functional}", r, off, "gradient")
    _not_the_unsplit_one(f"k UKS {functional}", r, off, "stress")
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: (
            _k("run_uks_kpts", at, basis, functional, **kw, **KS, **SPLIT).energy
        ),
        f"k UKS {functional} split",
        [(0, 2), (2, 1)],
    )

    def energy(atoms, lat):
        return _k(
            "run_uks_kpts", atoms, basis, functional, lat=lat, mult=2, **KS, **SPLIT
        ).energy

    miss = _full_stress_vs_fd(
        r.stress(), H3_A**3, energy, H3_ATOMS, H3_A, f"k UKS {functional}"
    )
    print(f"k UKS {functional} split stress vs FD (six components): {miss:.2e}")


def test_kpoint_rks_pbe_and_roks_b3lyp_split_forces_match_fd_of_own_energy(basis):
    r = _k("run_rks_kpts", H2_ATOMS, basis, "PBE", with_gradient=True, **KS, **SPLIT)
    assert r.converged
    _split_ran(r)
    _force_vs_fd(
        r.gradient(),
        H2_ATOMS,
        lambda at: _k("run_rks_kpts", at, basis, "PBE", **KS, **SPLIT).energy,
        "k RKS PBE split",
        [(0, 2), (1, 1)],
    )
    kw = dict(mult=2, a=H3_A)
    r = _k(
        "run_roks_kpts",
        H3_ATOMS,
        basis,
        "B3LYP",
        with_gradient=True,
        with_stress=True,
        **kw,
        **KS,
        **SPLIT,
    )
    assert r.converged
    _split_ran(r)
    assert r.stress().shape == (3, 3)
    _force_vs_fd(
        r.gradient(),
        H3_ATOMS,
        lambda at: _k("run_roks_kpts", at, basis, "B3LYP", **kw, **KS, **SPLIT).energy,
        "k ROKS B3LYP split",
        [(0, 2), (2, 1)],
    )


@pytest.mark.parametrize("lam", [2.0, 5.0])
def test_a_split_above_one_is_differentiated_exactly(basis, lam):
    """lambda > 1 is no longer refused: the force and stress are the exact
    derivatives of the split energy (FD of the binding's own split energy),
    while the split energy itself drifts from the unsplit one."""
    split = dict(jk="rsgdf", auxbasis=AUX, range_split=lam)
    r = _k(
        "run_rhf_kpts", H2_ATOMS, basis, with_gradient=True, with_stress=True, **split
    )
    assert r.converged
    _force_vs_fd(
        r.gradient(),
        H2_ATOMS,
        lambda at: _k("run_rhf_kpts", at, basis, **split).energy,
        f"k RHF split lambda {lam}",
        [(0, 2), (1, 1)],
    )

    def energy(atoms, lat):
        return _k("run_rhf_kpts", atoms, basis, lat=lat, **split).energy

    miss = _full_stress_vs_fd(
        r.stress(), H2_A**3, energy, H2_ATOMS, H2_A, f"k RHF lambda {lam}"
    )
    print(f"k RHF split lambda {lam} stress vs FD (six components): {miss:.2e}")
    g = _gamma(
        "run_rhf_gamma", H2_ATOMS, basis, with_gradient=True, with_stress=True, **split
    )
    _force_vs_fd(
        g.gradient(),
        H2_ATOMS,
        lambda at: _gamma("run_rhf_gamma", at, basis, **split).energy,
        f"Gamma RHF split lambda {lam}",
        [(0, 2), (1, 1)],
    )


# ─────────────────────────────────────────────── glue: the CLI's numbers ──
# H2 (STO-3G, cc-pVDZ-RI, lambda 1, a = 4 Bohr, omega 0.8 Bohr^-1, ewald),
# `max_steps = 0` force / `[cell] stress = true` of the CLI on the SAME input
# (crates/ferric-cli/tests/periodic_range_split_derivs.rs prints them; the CLI
# equals the library bit for bit there).
CLI_RUN_END = {
    # (energy, force row-major (2, 3), stress row-major (3, 3))
    "gamma": (
        -1.6589192490156577,
        [
            0.006593156086850253,
            -0.010549955715892817,
            0.1808334184553913,
            -0.006593156086850185,
            0.010549955715892704,
            -0.18083341845539178,
        ],
        [
            0.007252641640219599,
            8.859452388018535e-6,
            -0.0001463476212886222,
            8.859452388018433e-6,
            0.007247376639691454,
            0.00023415295735874483,
            -0.00014634762128862275,
            0.00023415295735874542,
            0.004072397952344361,
        ],
    ),
    "k": (
        -1.354633063814239,
        [
            0.004157013551740183,
            -0.0066532042864373775,
            -0.03431139159930269,
            -0.004157013551740176,
            0.006653204286437404,
            0.034311391599301994,
        ],
        [
            0.006126352282232904,
            6.063933646173725e-6,
            -5.9842191413329584e-5,
            6.063933646174659e-6,
            0.006124898727215347,
            9.582476995417145e-5,
            -5.984219141332825e-5,
            9.582476995416973e-5,
            -0.0031256023476115475,
        ],
    ),
}


@pytest.mark.parametrize("route", ["gamma", "k"])
def test_split_force_and_stress_equal_the_cli(basis, route):
    e, g, sg = CLI_RUN_END[route]
    if route == "gamma":
        run = lambda **kw: _gamma("run_rhf_gamma", H2_ATOMS, basis, **kw)  # noqa: E731
        bar_g, bar_s = CLI_BAR_G, CLI_BAR_G
    else:
        run = lambda **kw: _k("run_rhf_kpts", H2_ATOMS, basis, **kw)  # noqa: E731
        bar_g, bar_s = K_FORCE_CLI_BAR, K_STRESS_CLI_BAR
    r = run(with_gradient=True, with_stress=True, **SPLIT)
    de = abs(r.energy - e)
    dg = float(np.abs(r.gradient().ravel() - np.array(g)).max())
    ds = float(np.abs(r.stress().ravel() - np.array(sg)).max())
    print(f"{route}: binding - CLI energy {de:.2e}, force {dg:.2e}, stress {ds:.2e}")
    assert de < 1e-8 and dg < bar_g and ds < bar_s


# ───────────────────────── glue: the CLI's numbers for the new routes ──
# `max_steps = 0` force / `[cell] stress = true` of the CLI on the SAME input
# (STO-3G, cc-pVDZ-RI, range_split = true, a = 4 Bohr, omega 0.8 Bohr^-1,
# ewald, XC grid (20, 50), neighbour cutoff 14 Bohr; the harness of
# crates/ferric-cli/tests/periodic_range_split_derivs.rs, where the CLI equals
# the library bit for bit). The geometries are the CLI harness's (H2, and its H3
# with the third atom at (0.3, 1.9, 0.4)), not this file's H3_ATOMS.
CLI_H3 = [(0.3, 0.2, 0.1), (0.35, 0.12, 1.5), (0.3, 1.9, 0.4)]
CLI_KS = {
    "g-rks-b3lyp": (
        -1.5671310105093883,
        [
            0.007393047410358803,
            -0.011908160267402228,
            0.16899023949227726,
            -0.007393047410358577,
            0.011908160267402029,
            -0.16899023949227743,
        ],
        [
            0.0061845694781001775,
            9.804035835652184e-06,
            -3.9654562355447924e-05,
            1.0030701073289935e-05,
            0.00617268779840358,
            6.626996562946265e-05,
            -0.00011976390425043191,
            0.00019205087220019575,
            0.0027781077882865325,
        ],
    ),
    "g-uks-pbe0": (
        -1.5516668712879724,
        [
            0.00033597119301974256,
            0.06592238091643238,
            0.125886751911866,
            -0.012187073057270537,
            0.10326451248548399,
            -0.3034938149352422,
            0.011851101864252991,
            -0.1691868934019174,
            0.17760706302336376,
        ],
        [
            0.00984579633685596,
            -4.5723463234953186e-05,
            -0.0001035456113682812,
            4.009571894546868e-05,
            -0.018829209868580138,
            0.0008687980820708401,
            -0.00017822630465298372,
            0.0006196509577228042,
            -0.0015276003606218315,
        ],
    ),
    "k-uks-pbe0": (
        -1.6227171037077555,
        [
            0.0013193087352163383,
            0.03676045078242095,
            0.21140834252764193,
            -0.007233748101948282,
            0.06114435244766841,
            -0.3695538153377689,
            0.005914439366731744,
            -0.09790480323008938,
            0.15814547281012492,
        ],
        [
            0.010198882095785936,
            -5.2904266358545185e-05,
            -8.168518114319725e-05,
            2.3211879754413713e-05,
            -0.002798273703671845,
            0.0006569045569508509,
            -0.00016006287086742184,
            0.00046210804291317006,
            -0.010428826188419435,
        ],
    ),
    "g-uks-scan": (
        -1.5380635655771058,
        [
            -6.272204965900204e-05,
            0.06656234695561909,
            0.12839745197315972,
            -0.011308295987378477,
            0.10315792476866029,
            -0.3044538721302352,
            0.011371018037037417,
            -0.16972027172427712,
            0.1760564201570635,
        ],
        [
            0.009813609230065506,
            -6.883403277571136e-05,
            -7.778611067892348e-05,
            2.075061167138824e-05,
            -0.018844978842294552,
            0.0008676687264518254,
            -0.00017118405230992924,
            0.0005288638782905313,
            -0.001677273405860014,
        ],
    ),
    "k-uks-scan": (
        -1.6228455326685056,
        [
            0.00019046888556434024,
            0.0423812045018502,
            0.21171544918136423,
            -0.005770800287806456,
            0.06086454118488903,
            -0.35622986147637026,
            0.005580331402241725,
            -0.10324574568674509,
            0.14451441229500947,
        ],
        [
            0.01052167132927453,
            -7.612096334744321e-05,
            -5.396271465639535e-05,
            1.7952319717886897e-05,
            -0.0032395346098778744,
            0.0006231292337342794,
            -0.00015033480510843686,
            0.0004347079054100601,
            -0.010367133427286311,
        ],
    ),
}


@pytest.mark.parametrize(
    "route", ["g-rks-b3lyp", "g-uks-pbe0", "g-uks-scan", "k-uks-pbe0", "k-uks-scan"]
)
def test_ks_split_force_and_stress_equal_the_cli(basis, route):
    e, g, sg = CLI_KS[route]
    kw = dict(with_gradient=True, with_stress=True, **KS, **SPLIT)
    if route == "g-rks-b3lyp":
        r = _gamma("run_rks_gamma", H2_ATOMS, basis, "B3LYP", a=4.0, **kw)
    elif route in ("g-uks-pbe0", "g-uks-scan"):
        f = "SCAN" if route == "g-uks-scan" else "PBE0"
        r = _gamma("run_uks_gamma", CLI_H3, basis, f, a=4.0, mult=2, **kw)
    else:
        f = "SCAN" if route == "k-uks-scan" else "PBE0"
        r = _k("run_uks_kpts", CLI_H3, basis, f, a=4.0, mult=2, **kw)
    de = abs(r.energy - e)
    dg = float(np.abs(r.gradient().ravel() - np.array(g)).max())
    ds = float(np.abs(r.stress().ravel() - np.array(sg)).max())
    print(f"{route}: binding - CLI energy {de:.2e}, force {dg:.2e}, stress {ds:.2e}")
    assert de < 1e-8 and dg < K_FORCE_CLI_BAR and ds < K_FORCE_CLI_BAR


# ─────────────────────────────────────────────────────────── refusals ──


def _refusal(fn, tail, *args, **kw):
    """The ValueError text of a refused derivative request."""
    with pytest.raises(ValueError) as e:
        getattr(ferric, fn)(*args, **kw)
    msg = str(e.value)
    assert msg.startswith(f"{fn}: ")
    assert "range_split with a force or stress is not supported" in msg, msg
    assert tail in msg, msg
    return msg


@pytest.mark.parametrize("kw", [{"with_gradient": True}, {"with_stress": True}])
def test_a_hybrid_meta_gga_with_a_split_is_refused(basis, kw):
    """The pure SCAN / r2SCAN / TPSS and the closed-shell SCAN0 / TPSSh are
    anchored with a split (#731); M06-2X (a closed-shell energy only) never reaches
    the split gate through a binding (the functional gate answers first), and the
    open-shell SCAN0 reaches the split gate and has no anchor there: still a
    ValueError naming the functional. The split gate's own wording is pinned on
    the library entries (`pbc_split_meta_gga_refusal.rs`)."""
    lat = _lat(H2_A)
    gdf = dict(jk="rsgdf", auxbasis=AUX, range_split=True)
    for fn, mol, f, pat in (
        (
            "run_rks_kpts",
            _mol(H2_ATOMS),
            "M06-2X",
            r"M06-2X: the k-point RKS force and stress cover",
        ),
        (
            "run_uks_kpts",
            _mol(H3_ATOMS, 2),
            "SCAN0",
            r"SCAN0.*a hybrid or other meta-GGA with a split has no anchor",
        ),
    ):
        with pytest.raises(ValueError, match=pat) as e:
            getattr(ferric, fn)(mol, lat, basis, f, KMESH, **gdf, **kw)
        assert str(e.value).startswith(f"{fn}: ")


def test_the_gamma_rohf_stress_on_a_split_rs_gdf_is_the_one_point_k_stress(basis):
    """The Gamma ROHF stress on RS-GDF has no native entry; it is the routed
    1x1x1 k-point stress on the SCF's own (split) fit, so with the split on it
    equals the binding's own (1, 1, 1) split k-point ROHF stress, and it is the
    split gate (not a missing entry) that admits it."""
    g = _gamma(
        "run_rohf_gamma", H3_ATOMS, basis, mult=2, a=H3_A, with_stress=True, **SPLIT
    )
    k = _k(
        "run_rohf_kpts",
        H3_ATOMS,
        basis,
        mult=2,
        a=H3_A,
        mesh=(1, 1, 1),
        with_stress=True,
        **SPLIT,
    )
    d = float(np.abs(g.stress() - k.stress()).max())
    print(f"split Gamma ROHF vs (1, 1, 1) k-point stress: {d:.2e}")
    assert np.abs(g.stress()).max() > 1e-3
    assert d < 1e-7


def test_a_split_with_no_derivative_request_is_unchanged(basis):
    """Energy runs keep accepting every split (the gate fires on a derivative
    request only), so lambda above 1 still runs as an energy."""
    r = _gamma(
        "run_rhf_gamma", H2_ATOMS, basis, jk="rsgdf", auxbasis=AUX, range_split=1.5
    )
    assert r.converged and r.gradient() is None and r.stress() is None
