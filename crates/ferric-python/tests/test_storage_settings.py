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
    return ferric.run_rhf_gamma(mol, lattice, ferric.BasisSet.bundled("sto-3g")).energy


def test_a_periodic_run_warns_that_storage_does_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("FERRIC_STORAGE", raising=False)
    monkeypatch.delenv("FERRIC_SCRATCH_DIR", raising=False)
    ferric.set_storage()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = _periodic_h2()
    ferric.set_storage("disk", str(tmp_path))
    with pytest.warns(RuntimeWarning, match="no effect on a periodic run") as seen:
        assert _periodic_h2() == pytest.approx(plain, abs=1e-12)
    text = " ".join(str(w.message) for w in seen)
    # The message quotes the path as TOML does, with backslashes doubled.
    assert 'storage = "disk"' in text and str(tmp_path).replace("\\", "\\\\") in text
