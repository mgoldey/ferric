"""`ferric.set_storage` / `storage_policy` / `scratch_dir`: the Python form of
`[memory] storage` and `[memory] scratch_dir`."""

import warnings

import pytest

import ferric


@pytest.fixture(autouse=True)
def _reset():
    yield
    ferric.set_storage(None, None)


def test_policy_round_trips_and_none_restores_the_default(monkeypatch):
    monkeypatch.delenv("FERRIC_STORAGE", raising=False)
    for value in ("auto", "memory", "disk", "recompute"):
        ferric.set_storage(value)
        assert ferric.storage_policy() == value
    ferric.set_storage(None)
    assert ferric.storage_policy() == "auto"


def test_explicit_policy_beats_the_environment(monkeypatch):
    monkeypatch.setenv("FERRIC_STORAGE", "disk")
    ferric.set_storage(None)
    assert ferric.storage_policy() == "disk"
    ferric.set_storage("memory")
    assert ferric.storage_policy() == "memory"


def test_unknown_policy_names_the_allowed_values():
    with pytest.raises(ValueError, match="auto.*memory.*disk.*recompute"):
        ferric.set_storage("tape")


def test_scratch_dir_must_exist_and_be_a_directory(tmp_path):
    ferric.set_storage(None, str(tmp_path))
    assert ferric.scratch_dir() == str(tmp_path)
    with pytest.raises(ValueError, match="scratch_dir"):
        ferric.set_storage(None, str(tmp_path / "missing"))
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(ValueError, match="not a directory"):
        ferric.set_storage(None, str(f))


def _periodic_h2():
    a = 4.0 * 0.529177210903
    mol = ferric.Molecule.from_xyz_string("2\nh2\nH 0 0 0\nH 0 0 0.74\n")
    lattice = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
    basis = ferric.BasisSet.bundled("sto-3g")
    return ferric.run_rhf_gamma(
        mol, lattice, basis, jk="rsgdf", auxbasis="cc-pvdz-ri"
    ).energy


def test_a_periodic_run_has_the_same_energy_on_every_tier(monkeypatch, tmp_path):
    monkeypatch.delenv("FERRIC_STORAGE", raising=False)
    monkeypatch.delenv("FERRIC_SCRATCH_DIR", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ferric.set_storage("memory")
        plain = _periodic_h2()
        for storage in ("disk", "recompute"):
            ferric.set_storage(storage, str(tmp_path))
            assert _periodic_h2() == plain, storage
