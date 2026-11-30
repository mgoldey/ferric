"""Issue #498: forces and stress of the RANGE-SPLIT RS-GDF build through the
bindings (`range_split=` together with `with_gradient` / `with_stress`).

The library (`ferric_pbc::rsgdf::split_gate`) differentiates the split along
its partition and owns the physics (crates/ferric-pbc/tests/
pbc_grad_rsgdf_split.rs, pbc_krsgdf_split.rs, pbc_kstress.rs,
pbc_kuxcstress_ro_rsgdf.rs, pbc_kxcgrad_hybrid.rs). The gate lists the routes
with an anchor there: the Gamma-point RHF / UHF, and at a k-point mesh RHF,
UHF, ROHF and RKS / ROKS PBE0, lambda <= 1; every other route is refused with
the library's wording. This file checks the BINDING:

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


def _gamma(fn, atoms, basis, a=H2_A, mult=1, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult), _lat(a), basis, omega=OMEGA, **GAMMA_SCF, **kw
    )


def _gamma_lat(fn, atoms, lat, basis, mult=1, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult), lat, basis, omega=OMEGA, **GAMMA_SCF, **kw
    )


def _k(fn, atoms, basis, a=H2_A, mesh=KMESH, mult=1, lat=None, **kw):
    return getattr(ferric, fn)(
        _mol(atoms, mult),
        lat if lat is not None else _lat(a),
        basis,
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
def test_unanchored_routes_are_refused_with_the_library_wording(basis, kw):
    lat = _lat(H2_A)
    gdf = dict(jk="rsgdf", auxbasis=AUX, range_split=True)
    gamma_tail = "validated for RHF and UHF only; use a k-point mesh"
    _refusal(
        "run_rohf_gamma",
        f"on the Gamma-point ROHF: the Gamma-point range-split RS-GDF force and "
        f"stress are {gamma_tail}",
        _mol(H3_ATOMS, 2),
        lat,
        basis,
        **gdf,
        **kw,
    )
    _refusal(
        "run_rks_gamma",
        "on the Gamma-point RKS: the Gamma-point range-split RS-GDF force and "
        "stress are validated for RHF and UHF only (no Kohn-Sham split anchor); "
        "use a k-point mesh",
        _mol(H2_ATOMS),
        lat,
        basis,
        "PBE0",
        **gdf,
        **kw,
    )
    _refusal(
        "run_uks_gamma",
        "on the Gamma-point UKS",
        _mol(H3_ATOMS, 2),
        lat,
        basis,
        "PBE0",
        **gdf,
        **kw,
    )
    _refusal(
        "run_uks_kpts",
        "on the k-point UKS: the range-split RS-GDF force and stress are validated "
        "for RHF, UHF, ROHF, and the RKS / ROKS PBE0 (k-point) routes; UKS has no "
        "split anchor",
        _mol(H3_ATOMS, 2),
        lat,
        basis,
        "PBE0",
        KMESH,
        **gdf,
        **kw,
    )
    for fn, atoms, mult in [
        ("run_rks_kpts", H2_ATOMS, 1),
        ("run_roks_kpts", H3_ATOMS, 2),
    ]:
        _refusal(
            fn,
            "B3LYP: the k-point range-split RS-GDF "
            f"{'RKS' if mult == 1 else 'ROKS'} force and stress are validated for PBE0 only",
            _mol(atoms, mult),
            lat,
            basis,
            "B3LYP",
            KMESH,
            **gdf,
            **kw,
        )


@pytest.mark.parametrize("kw", [{"with_gradient": True}, {"with_stress": True}])
def test_a_split_above_one_is_refused_for_every_derivative(basis, kw):
    tail = "the split derivatives are validated for lambda <= 1 (got 1.5)"
    _refusal(
        "run_rhf_gamma",
        tail,
        _mol(H2_ATOMS),
        _lat(H2_A),
        basis,
        jk="rsgdf",
        auxbasis=AUX,
        range_split=1.5,
        **kw,
    )
    _refusal(
        "run_rhf_kpts",
        tail,
        _mol(H2_ATOMS),
        _lat(H2_A),
        basis,
        KMESH,
        jk="rsgdf",
        auxbasis=AUX,
        range_split=1.5,
        **kw,
    )


def test_a_split_with_no_derivative_request_is_unchanged(basis):
    """Energy runs keep accepting every split (the gate fires on a derivative
    request only), so lambda above 1 still runs as an energy."""
    r = _gamma(
        "run_rhf_gamma", H2_ATOMS, basis, jk="rsgdf", auxbasis=AUX, range_split=1.5
    )
    assert r.converged and r.gradient() is None and r.stress() is None
