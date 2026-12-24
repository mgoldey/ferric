"""`run_dft(rsh_sr_exchange=)`: LinK short-range exchange, fitted long range."""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

WATER = str(
    Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
)
XC = "HYB_GGA_XC_WB97X"


@pytest.fixture(scope="module")
def setup():
    return ferric.Molecule.from_xyz(WATER), ferric.BasisSet.bundled("6-31g")


def test_link_moves_the_energy_by_the_short_range_fit_error(setup):
    mol, bs = setup
    fitted = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="fitted").total_energy
    link = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link").total_energy
    csb = ferric.run_dft(
        mol, bs, XC, rsh_sr_exchange="link", screening="csb"
    ).total_energy
    # The route changed (a silently ignored kwarg would give 0) ...
    assert 1e-9 < abs(link - fitted) < 1e-4
    # ... and CSB is a rigorous bound: it only drops quartets below threshold.
    assert abs(csb - link) < 1e-8


def test_csam_runs_short_range_on_csb(setup):
    # CSAM refuses erfc; the exact SR bounds fall back to CSB (rigorous),
    # so the SR exchange matches the CSB run and only the Coulomb-side
    # estimate differs.
    mol, bs = setup
    csb = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb")
    csam = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csam")
    assert csam.converged
    assert abs(csam.total_energy - csb.total_energy) < 1e-7


def test_fitted_names_ri_k(setup):
    mol, bs = setup
    assert (
        ferric.run_dft(mol, bs, XC, df_k_aux="def2-universal-jkfit").total_energy
        == ferric.run_dft(mol, bs, XC, rsh_sr_exchange="fitted").total_energy
    )


def test_bad_spellings_raise(setup):
    mol, bs = setup
    with pytest.raises(ValueError, match="rsh_sr_exchange"):
        ferric.run_dft(mol, bs, XC, rsh_sr_exchange="exact")
    with pytest.raises(ValueError, match="screening"):
        ferric.run_dft(mol, bs, XC, screening="qq")


def test_mbd_free_atom_references_run_on_link(setup):
    # The open-shell free-atom references (O) are UKS, which refuses the
    # exact route; they must be solved fitted rather than fail the energy.
    # (That the free VOLUMES stay on the functional rather than an HF retry
    # is checked in ferric-rpa's free_atom_volume_environment test: the
    # dispersion energy moves by only ~5e-8 Eh here either way.)
    mol, bs = setup
    res = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", dispersion="mbd(PBE0)")
    assert res.converged
