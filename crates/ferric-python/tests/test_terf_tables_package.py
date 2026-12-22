"""The terf/terfc table package (terf-tables/) and how `import ferric` finds it.

The package tests and the registration tests need no compiled extension: the
latter run the real `ferric/__init__.py` against a stand-in extension module.
The lookup itself is Rust (`ferric-integrals/src/terf_tables.rs`, tested there);
the last tests check it through the bindings.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
TABLES = REPO / "terf-tables"
INIT = REPO / "crates/ferric-python/python/ferric/__init__.py"
FILES = {"16_4_2.bin", "8_10_5.bin", "4_20_20.bin", "2_20_80.bin"}


def _load(name: str, init: Path) -> types.ModuleType:
    """The package at `init` as a fresh module called `name`."""
    spec = importlib.util.spec_from_file_location(
        name, init, submodule_search_locations=[str(init.parent)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package(monkeypatch):
    monkeypatch.delitem(sys.modules, "ferric_terf_tables", raising=False)
    module = _load("ferric_terf_tables", TABLES / "ferric_terf_tables/__init__.py")
    yield module
    sys.modules.pop("ferric_terf_tables", None)


# ---- the package


def test_the_manifest_matches_the_committed_tables(package):
    manifest = package.manifest()
    assert set(manifest) == FILES == {p.name for p in TABLES.glob("*.bin")}
    for name, digest in manifest.items():
        data = (TABLES / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, (
            f"{name} changed: raise the version in terf-tables/pyproject.toml and "
            "rewrite SHA256SUMS (terf-tables/README.md)"
        )


def test_verify_names_a_missing_and_a_changed_table(package, monkeypatch, tmp_path):
    for name in FILES:
        (tmp_path / name).write_bytes(name.encode())
    sums = [f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in sorted(FILES)]
    (tmp_path / "SHA256SUMS").write_text("".join(sums), encoding="ascii")
    monkeypatch.setattr(package, "table_dir", lambda: str(tmp_path))
    package.verify()
    (tmp_path / "8_10_5.bin").write_bytes(b"other")
    with pytest.raises(RuntimeError, match=r"8_10_5\.bin does not match"):
        package.verify()
    (tmp_path / "8_10_5.bin").unlink()
    with pytest.raises(RuntimeError, match=r"8_10_5\.bin is missing"):
        package.verify()


def test_the_wheel_and_the_sdist_list_every_table():
    text = (TABLES / "pyproject.toml").read_text(encoding="utf-8")
    for name in FILES:
        assert f'"{name}" = "ferric_terf_tables/{name}"' in text
        assert f'    "{name}",\n' in text


def test_the_extra_accepts_the_package_version():
    text = (TABLES / "pyproject.toml").read_text(encoding="utf-8")
    major, minor = map(int, re.search(r'^version = "(\d+)\.(\d+)', text, re.M).groups())
    root = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    low = re.search(r'"ferric-terf-tables>=(\d+)\.(\d+),<(\d+)"', root)
    assert low, "the terf extra must state a table version range"
    lo_major, lo_minor, hi_major = map(int, low.groups())
    assert (lo_major, lo_minor) <= (major, minor) < (hi_major, 0)


def test_the_licence_copies_are_ferrics():
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        assert (TABLES / name).read_bytes() == (REPO / name).read_bytes()


# ---- registration at import, against a stand-in extension


@pytest.fixture
def import_ferric(monkeypatch):
    """Run ferric/__init__.py; returns the directories it registered."""

    def run() -> list:
        calls: list = []
        ext = types.ModuleType("_ferric_under_test.ferric")
        ext.set_default_terf_table_dir = calls.append
        ext.__all__ = []
        monkeypatch.setitem(sys.modules, "_ferric_under_test.ferric", ext)
        monkeypatch.setitem(sys.modules, "_ferric_under_test", None)
        _load("_ferric_under_test", INIT)
        return calls

    return run


def test_import_registers_the_installed_package(
    package, import_ferric, monkeypatch, capfd
):
    monkeypatch.delenv("FERRIC_TERF_TABLE_DIR", raising=False)
    monkeypatch.setattr(package, "verify", lambda: pytest.fail("hashed at import"))
    assert import_ferric() == [package.table_dir()]
    assert "FERRIC_TERF_TABLE_DIR" not in os.environ
    assert capfd.readouterr() == ("", "")


def test_import_is_silent_without_the_package(import_ferric, monkeypatch, capfd):
    monkeypatch.setitem(sys.modules, "ferric_terf_tables", None)
    assert import_ferric() == []
    assert capfd.readouterr() == ("", "")


# ---- through the compiled extension


@pytest.fixture
def ferric(monkeypatch):
    module = pytest.importorskip("ferric", reason="needs the compiled extension")
    monkeypatch.delenv("FERRIC_TERF_TABLE_DIR", raising=False)
    before = module.terf_table_dir()
    yield module
    monkeypatch.undo()
    module.set_default_terf_table_dir(before)


def test_the_environment_variable_wins_over_the_default(ferric, monkeypatch, tmp_path):
    ferric.set_default_terf_table_dir(TABLES)
    assert ferric.terf_table_dir() == str(TABLES)
    monkeypatch.setenv("FERRIC_TERF_TABLE_DIR", str(tmp_path))
    assert ferric.terf_table_dir() == str(tmp_path)
    monkeypatch.delenv("FERRIC_TERF_TABLE_DIR")
    ferric.set_default_terf_table_dir(None)
    assert ferric.terf_table_dir() is None


def _terfc_energy(ferric) -> float:
    h2 = ferric.Molecule.from_xyz_string("2\nh2\nH 0 0 0\nH 0 0 0.74\n")
    bases = [ferric.BasisSet.bundled(b) for b in ("sto-3g", "cc-pvdz-ri")]
    return ferric.run_terfc_rimp2(h2, *bases, r0=1.05).total_energy


def test_the_default_directory_runs_a_terfc_method(ferric, monkeypatch):
    ferric.set_default_terf_table_dir(TABLES)
    by_default = _terfc_energy(ferric)
    ferric.set_default_terf_table_dir(None)
    monkeypatch.setenv("FERRIC_TERF_TABLE_DIR", str(TABLES))
    assert by_default == pytest.approx(_terfc_energy(ferric), abs=1e-12)


def test_the_two_errors(ferric, tmp_path):
    ferric.set_default_terf_table_dir(None)
    with pytest.raises(ferric.FerricError, match="no table directory was found") as e:
        _terfc_energy(ferric)
    assert 'pip install "ferric[terf]"' in str(e.value)
    assert "FERRIC_TERF_TABLE_DIR" in str(e.value)
    ferric.set_default_terf_table_dir(tmp_path)
    with pytest.raises(ferric.FerricError, match=r"16_4_2\.bin is missing") as e:
        _terfc_energy(ferric)
    assert str(tmp_path) in str(e.value)
    assert 'pip install "ferric[terf]"' in str(e.value)
