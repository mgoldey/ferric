"""Main XC grid kwargs on `run_dft` / `run_ksdft`: size and NWChem-style pruning.

`PruneScheme::NwchemLike` existed in ferric-dft (and the CLI's `[dft]
grid_prune`) but no Python caller could reach it. These pin:

  1. The trivial limit: spelling out the default grid (75, 302,
     "nwchem-radial", weight cutoff 1e-14) is BYTE-identical to passing nothing.
  2. Pruning really reaches the grid (fewer points) and the SCF (a different,
     but close, energy).
  3. Every unsupported value raises ValueError instead of being defaulted.
"""

from pathlib import Path

import pytest

ferric = pytest.importorskip(
    "ferric",
    reason="the compiled ferric extension is not importable; build it with "
    "`cargo build --release -p ferric-python` and make sure the .so is on the "
    "site-packages path (see CLAUDE.md).",
)

REPO = Path(__file__).resolve().parents[3]
WATER = REPO / "testdata" / "molecules" / "water.xyz"

# Pruned-minus-flat total energy, MEASURED with PySCF on this water geometry,
# (75, 110) Treutler/Becke grid, with ferric's snapped region table
# [26, 110, 110, 110, 110] supplied as a custom `grids.prune` (conv_tol 1e-11,
# RI-JK def2-universal-jkfit): PBE/STO-3G 1.1e-10, PBE/6-31G 2.3e-10,
# B3LYP/STO-3G 2.2e-10, B3LYP/6-31G 4.9e-10 Ha. A BROKEN table measured
# 7e-6 Ha on H2O E_xc and 4.7e-5 Ha on CH4/PBE (outermost region snapped down,
# see ferric-dft/src/prune.rs). 1e-7 sits ~200x above the measured delta and
# ~70x below the smallest broken-table value.
PRUNE_TOL = 1e-7

# RI-J pinned to the f64 tensor: these compare against finite differences or
# f64 references at bars below an f32 tensor's effect
# (site/src/reference/scf-options.md, "RI-J tensor precision").
SCF = dict(energy_conv=1e-10, density_conv=1e-8, ri_j_precision="f64")

# The flat 75 x 110 grid: no pruning and no weight cutoff. 110, not the 302
# default, because PRUNE_TOL above was measured at 110.
FLAT = dict(grid_angular=110, grid_prune="none", grid_weight_cut=0.0)


@pytest.fixture(scope="module")
def water():
    return ferric.Molecule.from_xyz(str(WATER))


@pytest.fixture(scope="module")
def sto3g():
    return ferric.BasisSet.bundled("sto-3g")


def test_explicit_default_grid_is_byte_identical_to_no_kwargs(water, sto3g):
    """Exactness anchor. Fails if the explicit-config path differs from the
    implicit default in anything (sizes, prune, or a grid rebuilt differently)."""
    e_none = ferric.run_dft(water, sto3g, "PBE", **SCF).total_energy
    e_explicit = ferric.run_dft(
        water,
        sto3g,
        "PBE",
        grid_radial=75,
        grid_angular=302,
        grid_prune="nwchem-radial",
        grid_weight_cut=1e-14,
        **SCF,
    ).total_energy
    assert e_none == e_explicit, f"{e_none!r} != {e_explicit!r}"


def test_pruned_grid_has_fewer_points(water):
    """Measured 23.4% fewer on H2O at 75x110 (ferric-dft/tests/grid_prune.rs).
    Fails if `grid_prune` is parsed but never reaches the grid builder."""
    flat = ferric.dft_grid_point_count(water, **FLAT)
    assert flat == 3 * 75 * 110  # no weight screening between build and use
    pruned = ferric.dft_grid_point_count(
        water, grid_angular=110, grid_prune="nwchem", grid_weight_cut=0.0
    )
    saved = 1.0 - pruned / flat
    assert saved > 0.15, f"pruning removed only {100 * saved:.1f}% of {flat} points"
    # The default also thins the hydrogens' radial shells, so it is smaller than
    # angular-only pruning at the default size.
    default = ferric.dft_grid_point_count(water)
    pruned_default_size = ferric.dft_grid_point_count(
        water, grid_prune="nwchem", grid_weight_cut=0.0
    )
    assert default < pruned_default_size, (default, pruned_default_size)


@pytest.mark.parametrize("run", ["run_dft", "run_ksdft"])
def test_pruned_energy_is_close_but_really_pruned(water, sto3g, run):
    """Fails on the `!=` if run_dft drops the kwarg (the SCF is deterministic,
    so the same grid gives the same bits), and on the tolerance if the pruned
    table is wrong."""
    fn = getattr(ferric, run)
    e_flat = fn(water, sto3g, "PBE", **FLAT, **SCF).total_energy
    e_pruned = fn(
        water,
        sto3g,
        "PBE",
        grid_angular=110,
        grid_prune="nwchem",
        grid_weight_cut=0.0,
        **SCF,
    ).total_energy
    d = abs(e_pruned - e_flat)
    assert e_pruned != e_flat, "grid_prune='nwchem' did not change the SCF grid"
    assert d < PRUNE_TOL, f"pruned vs flat |dE| = {d:.3e} Ha > {PRUNE_TOL:.0e}"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_prune": "sg1"},  # unknown scheme
        {"grid_prune": ""},  # empty is not "none"
        {"grid_angular": 100},  # not a Lebedev order (lebedev() would panic)
        {"grid_radial": 0},
        {"grid_angular": 50, "grid_prune": "nwchem"},  # no pruned table at 50
    ],
)
def test_bad_grid_kwargs_raise_value_error(water, sto3g, kwargs):
    with pytest.raises(ValueError):
        ferric.run_dft(water, sto3g, "PBE", **kwargs)
    with pytest.raises(ValueError):
        ferric.dft_grid_point_count(water, **kwargs)


def test_grid_kwargs_gradient_is_that_of_the_grid(water, sto3g, tmp_path):
    """The analytic KS gradient differentiates the grid the SCF ran on (#428).

    On a non-default grid (30x194) the analytic gradient must equal the central
    finite difference of the energy on that SAME grid. Measured: 1.5e-7 Ha/Bohr
    with the fix, 3.3e-4 for the default-grid gradient paired with this SCF, so
    the 1e-6 bar separates them by more than 300x."""
    import numpy as np

    kw = dict(grid_radial=30, grid_angular=194, **SCF)
    g = np.asarray(
        ferric.run_dft(water, sto3g, "PBE", with_gradient=True, **kw).gradient()
    )
    assert np.all(np.isfinite(g))

    bohr = 0.529177210903  # Angstrom per Bohr
    h = 1e-3  # Bohr
    lines = WATER.read_text().splitlines()
    for atom in (0, 1):
        energies = []
        for sign in (+1.0, -1.0):
            parts = lines[2 + atom].split()
            parts[3] = repr(float(parts[3]) + sign * h * bohr)
            new = list(lines)
            new[2 + atom] = " ".join(parts)
            f = tmp_path / f"w_{atom}_{int(sign)}.xyz"
            f.write_text("\n".join(new) + "\n")
            mol = ferric.Molecule.from_xyz(str(f))
            energies.append(ferric.run_dft(mol, sto3g, "PBE", **kw).total_energy)
        fd = (energies[0] - energies[1]) / (2 * h)
        assert abs(g[atom, 2] - fd) < 1e-6, (atom, g[atom, 2], fd)


def test_grid_partition_default_is_ssf_and_becke_is_selectable(water, sto3g):
    """`grid_partition`: the default is SSF (spelling it out is bit-identical),
    "becke" is the partition of earlier releases (a different, close energy:
    the two differ by the grid's quadrature error, measured 1.0e-6 Ha here),
    and the SSF grid drops more points under the default weight cut (29,768
    against 32,808), because its cells are exactly zero away from their atom."""
    e_none = ferric.run_dft(water, sto3g, "PBE", **SCF).total_energy
    e_ssf = ferric.run_dft(
        water, sto3g, "PBE", grid_partition="ssf", **SCF
    ).total_energy
    e_becke = ferric.run_dft(
        water, sto3g, "PBE", grid_partition="becke", **SCF
    ).total_energy
    assert e_none == e_ssf, f"{e_none!r} != {e_ssf!r}"
    assert e_becke != e_ssf, "grid_partition='becke' did not change the SCF grid"
    assert abs(e_becke - e_ssf) < 1e-5, (e_becke, e_ssf)
    n_ssf = ferric.dft_grid_point_count(water, grid_partition="ssf")
    n_becke = ferric.dft_grid_point_count(water, grid_partition="becke")
    assert n_ssf < n_becke, (n_ssf, n_becke)


@pytest.mark.parametrize("bad", ["hirshfeld", "", "voronoi"])
def test_bad_grid_partition_raises_value_error(water, sto3g, bad):
    with pytest.raises(ValueError):
        ferric.run_dft(water, sto3g, "PBE", grid_partition=bad)
    with pytest.raises(ValueError):
        ferric.dft_grid_point_count(water, grid_partition=bad)
