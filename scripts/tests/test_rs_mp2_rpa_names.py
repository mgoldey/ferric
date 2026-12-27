"""Saved rs-mp2-rpa inputs and outputs load under both sets of names."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(BENCHMARKS / "grid"))
import collect  # noqa: E402
import mae_spline  # noqa: E402
import rs_mp2_rpa_names as names  # noqa: E402

PIECES = """\
  E(MP2, Coulomb)      =    -0.2000000000 Hartree
"""
EARLIER_LR = (
    PIECES
    + """\
  E_corr naive (A)     =    -0.1000000000 Hartree   [diagnostic]
  E_corr Δ-form (B)    =    -0.2100000000 Hartree
  Total energy         =   -76.2100000000 Hartree
"""
)
CURRENT_LR = (
    PIECES
    + """\
  E_corr (split)       =    -0.1000000000 Hartree   [diagnostic]
  E_corr (lr-rings)    =    -0.2100000000 Hartree
  Total energy         =   -76.2100000000 Hartree
"""
)
EARLIER_MIXED = "  E_corr coupled (T)   =    -0.2200000000 Hartree\n"
CURRENT_MIXED = "  E_corr (mixed-rings) =    -0.2200000000 Hartree\n"


@pytest.mark.parametrize("text", [EARLIER_LR, CURRENT_LR])
def test_an_lr_rings_output_is_read(text, tmp_path, monkeypatch):
    (tmp_path / "x_dlr042.out").write_text(text)
    monkeypatch.setattr(collect, "OUT", tmp_path)
    got = collect.parse_out("x_dlr042")
    assert (got["a"], got["b"], got["mp2"]) == (-0.1, -0.21, -0.2)
    assert got["rhf"] == pytest.approx(-76.0)
    assert names.corr_energy(text, "mixed-rings") is None


@pytest.mark.parametrize("text", [EARLIER_MIXED, CURRENT_MIXED])
def test_a_mixed_rings_output_is_read(text):
    assert names.corr_energy(text, "mixed-rings") == -0.22
    assert names.corr_energy(text, "lr-rings") is None


@pytest.mark.parametrize("value", ["delta-lr", "lr-rings", "coupled-rings"])
def test_a_sweep_is_sorted_by_the_formulation_of_its_input(
    value, tmp_path, monkeypatch
):
    (tmp_path / "out").mkdir()
    (tmp_path / "toml").mkdir()
    stem = "a24-12_dimer_aqz_scan_1"
    (tmp_path / "out" / f"{stem}.out").write_text(
        "RS-MP2-RPA (r0 = 0.7000 Å\n" + CURRENT_LR
    )
    (tmp_path / "toml" / f"{stem}.toml").write_text(
        f'# formulation = "other"\nformulation = "{value}"\n'
    )
    monkeypatch.setattr(mae_spline, "ROOT", tmp_path)
    monkeypatch.setattr(mae_spline, "OUT", tmp_path / "out")
    form = {"coupled-rings": "T"}.get(value, "B")
    other = {"T": "B", "B": "T"}[form]
    assert mae_spline.collect("aqz", form)[0.7][12] == {"dimer": -76.21}
    assert not mae_spline.collect("aqz", other)


def test_an_input_without_a_formulation_names_none():
    assert names.input_formulation('formulations = ["lr-rings"]\n') is None
