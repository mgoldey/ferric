"""`run_dft(rsh_sr_ace=k)`: the exact short-range exchange of a range-separated
hybrid by adaptively compressed exchange (ACE) between exact LinK builds.

HOW THESE FAIL IF BROKEN:
* a verification that is skipped or accepts a frozen Fock matrix moves the
  C8H18 energy off the exact-every-iteration one by far more than 1e-8 Ha;
* a schedule that refreshes every iteration (or never) changes the exact and
  frozen build counts the tests pin;
* an energy that is the plain trace of the frozen operator rather than the
  corrected one changes how often the verification passes;
* a build count that grows with system size fails the dimer test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

MOLECULES = Path(__file__).resolve().parents[3] / "testdata" / "molecules"
XC = "HYB_GGA_XC_WB97X"
K = 3


@pytest.fixture(scope="module")
def water():
    return ferric.Molecule.from_xyz(
        str(MOLECULES / "water.xyz")
    ), ferric.BasisSet.bundled("def2-svp")


@pytest.fixture(scope="module")
def c8():
    return ferric.Molecule.from_xyz(
        str(MOLECULES / "alkane_8.xyz")
    ), ferric.BasisSet.bundled("def2-svp")


@pytest.fixture(scope="module")
def c8_exact(c8):
    """Exact short range every iteration, fitted long range."""
    mol, bs = c8
    return ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link")


@pytest.fixture(scope="module")
def c8_exact_both(c8):
    """Exact short and long range every iteration."""
    mol, bs = c8
    return ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", rsh_lr_exchange="link")


def test_default_is_unchanged(water):
    mol, bs = water
    base = ferric.run_dft(mol, bs, XC)
    assert base.rsh_lr is None
    same = ferric.run_dft(mol, bs, XC, rsh_sr_ace=None)
    assert same.total_energy == base.total_energy
    assert same.iterations == base.iterations


def test_c8_matches_exact_every_iteration(c8, c8_exact):
    mol, bs = c8
    res = ferric.run_dft(mol, bs, XC, rsh_sr_ace=K)
    assert res.converged and c8_exact.converged
    assert abs(res.total_energy - c8_exact.total_energy) < 1e-8
    rec = res.rsh_lr
    assert rec["sr_ace"] == K
    # Fewer exact builds than exact every iteration, the rest frozen.
    assert rec["sr_exact_builds"] < c8_exact.iterations
    assert rec["sr_frozen_builds"] > 0
    assert rec["failed_verifications"] <= 1
    # The default long range is the erf fitter: no exact erf builds.
    assert rec["exact_builds"] == 0 and not rec["anchored"]


def test_c8_with_the_long_range_anchor_matches_exact_both(c8, c8_exact_both):
    mol, bs = c8
    res = ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, rsh_lr_anchor="link")
    assert res.converged and c8_exact_both.converged
    assert abs(res.total_energy - c8_exact_both.total_energy) < 1e-8
    rec = res.rsh_lr
    assert rec["anchored"] and rec["sr_ace"] == K
    assert rec["exact_builds"] == 2
    assert rec["sr_exact_builds"] < c8_exact_both.iterations
    assert rec["sr_frozen_builds"] > 0


def test_energy_is_the_exact_operator_one_not_the_frozen_trace(water):
    # The verification re-checks the energy against the exact build at the
    # same density; a frozen trace energy would fail it every time.
    mol, bs = water
    exact = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link")
    res = ferric.run_dft(mol, bs, XC, rsh_sr_ace=2)
    assert abs(res.total_energy - exact.total_energy) < 1e-8
    assert res.rsh_lr["failed_verifications"] == 0


def test_sr_exchange_link_is_implied_and_fitted_is_refused(water):
    mol, bs = water
    ok = ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, rsh_sr_exchange="link")
    implied = ferric.run_dft(mol, bs, XC, rsh_sr_ace=K)
    assert ok.total_energy == implied.total_energy
    with pytest.raises(ValueError, match="rsh_sr_exchange"):
        ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, rsh_sr_exchange="fitted")


def _dimer(tmp_path, separation):
    """Two waters `separation` Angstrom apart along z, and one."""
    lines = (MOLECULES / "water.xyz").read_text().splitlines()[2:5]
    atoms = [ln.split() for ln in lines]
    out = []
    for shift in (0.0, separation):
        for el, x, y, z in atoms:
            out.append(f"{el} {float(x):.6f} {float(y):.6f} {float(z) + shift:.6f}")
    path = tmp_path / "dimer.xyz"
    path.write_text(f"{len(out)}\nfar-separated water dimer\n" + "\n".join(out) + "\n")
    return ferric.Molecule.from_xyz(str(path))


def test_far_separated_dimer_has_the_monomer_build_counts(water, tmp_path):
    mol, bs = water
    mono = ferric.run_dft(mol, bs, XC, rsh_sr_ace=K)
    far = _dimer(tmp_path, 40.0)
    dimer = ferric.run_dft(far, bs, XC, rsh_sr_ace=K)
    assert mono.converged and dimer.converged
    for key in ("sr_exact_builds", "sr_frozen_builds", "failed_verifications"):
        assert dimer.rsh_lr[key] == mono.rsh_lr[key], key
    assert dimer.iterations == mono.iterations
    # The compression changes nothing about the answer (the dimer's own
    # dipole-dipole energy, ~3e-6 Ha, is in both).
    exact = ferric.run_dft(far, bs, XC, rsh_sr_exchange="link")
    assert abs(dimer.total_energy - exact.total_energy) < 1e-8


@pytest.mark.parametrize("bad", [0, 1])
def test_refresh_interval_must_be_at_least_two(water, bad):
    mol, bs = water
    with pytest.raises(ValueError, match="rsh_sr_ace"):
        ferric.run_dft(mol, bs, XC, rsh_sr_ace=bad)


def test_refused_without_a_range_separated_functional(water):
    mol, bs = water
    with pytest.raises(ValueError, match="not range-separated"):
        ferric.run_dft(mol, bs, "PBE0", rsh_sr_ace=K)


def test_unsupported_combinations_raise(water):
    mol, bs = water
    with pytest.raises(ValueError, match="with_gradient"):
        ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, with_gradient=True)
    with pytest.raises(ValueError, match="rsh_sr_ace"):
        ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, symmetry=True)
    with pytest.raises(ValueError, match="rsh_sr_ace"):
        ferric.run_dft(mol, bs, XC, rsh_sr_ace=K, stability_descent=True)


def test_open_shell_entry_points_do_not_offer_it(water):
    # The refusal table (`ScfEntryPoint::refused`) keeps it off run_uks /
    # run_roks and the Hartree-Fock entry points.
    mol, bs = water
    for fn in ("run_uks", "run_roks"):
        with pytest.raises(TypeError, match="rsh_sr_ace"):
            getattr(ferric, fn)(mol, bs, XC, rsh_sr_ace=K)
    for fn in ("run_rhf", "run_uhf", "run_rohf"):
        with pytest.raises(TypeError, match="rsh_sr_ace"):
            getattr(ferric, fn)(mol, bs, rsh_sr_ace=K)
