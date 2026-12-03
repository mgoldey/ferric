"""`run_ccsd(..., fno_threshold=/fno_retained=)` and `run_ccsd_t(...)`: frozen natural
orbitals with the second-order (DeltaMP2) correction.

The exact limit (every natural virtual kept) must reproduce the canonical energies
and report DeltaMP2 = 0. A truncation must drop virtuals, report them on
``CcResult.fno`` and fold DeltaMP2 into ``correlation_energy``. Bad arguments are
ValueErrors before any SCF runs. The Rust anchors (MP2 equals RI-MP2, mutation tests)
are in ``crates/ferric-cc/src/fno.rs``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

WATER = Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz(str(WATER))
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def test_exact_limit_reproduces_canonical(water):
    mol, obs, aux = water
    full = ferric.run_ccsd_t(mol, obs, aux, frozen_core=1)
    assert full.fno is None
    for kw in ({"fno_retained": 1.0}, {"fno_threshold": 0.0}):
        r = ferric.run_ccsd_t(mol, obs, aux, frozen_core=1, **kw)
        assert r.fno["nv_kept"] == r.fno["nv_full"]
        assert abs(r.fno["delta_mp2"]) < 1e-11
        assert abs(r.correlation_energy - full.correlation_energy) < 1e-9
        assert abs(r.t_correction - full.t_correction) < 1e-9


def test_truncation_is_reported_and_folded_in(water):
    mol, obs, aux = water
    full = ferric.run_ccsd(mol, obs, aux, frozen_core=1)
    r = ferric.run_ccsd(mol, obs, aux, frozen_core=1, fno_retained=0.995)
    f = r.fno
    assert f["nv_kept"] < f["nv_full"]
    assert 0.995 <= f["retained_fraction"] < 1.0
    assert f["delta_mp2"] < 0.0
    assert abs(f["delta_mp2"] - (f["e_mp2_full"] - f["e_mp2_kept"])) < 1e-12
    # ΔMP2 is included: the corrected energy is closer to canonical than the
    # truncated energy alone (r.correlation_energy - delta_mp2).
    raw = abs(r.correlation_energy - f["delta_mp2"] - full.correlation_energy)
    corrected = abs(r.correlation_energy - full.correlation_energy)
    assert corrected < raw
    assert corrected < 3e-3
    assert "fno" in "".join(a["name"] for a in r.certificate["approximations"])
    # Serialized results keep the FNO block (and None for a canonical result).
    from ferric import serialize

    for arrays in (False, True):
        assert serialize.to_dict(r, arrays=arrays)["fno"] == f
        assert serialize.to_dict(full, arrays=arrays)["fno"] is None


def test_bad_arguments_are_value_errors(water):
    mol, obs, aux = water
    for kw in (
        {"fno_threshold": 1e-4, "fno_retained": 0.99},
        {"fno_threshold": -1.0},
        {"fno_retained": 0.0},
        {"fno_retained": 1.5},
    ):
        with pytest.raises(ValueError):
            ferric.run_ccsd(mol, obs, aux, **kw)
    ohm = ferric.Molecule.from_xyz(str(WATER.parent / "oh.xyz"), multiplicity=2)
    with pytest.raises(ValueError):
        ferric.run_ccsd(ohm, obs, aux, fno_retained=0.99)
