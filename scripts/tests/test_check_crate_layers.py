"""check_crate_layers.py refuses a dependency on a crate that is not below."""

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_crate_layers as layers  # noqa: E402


@pytest.fixture
def tree(tmp_path):
    """The manifests of this repository, and the facade's source."""
    for pattern in ("crates/*/Cargo.toml", "benchmarks/*/Cargo.toml"):
        for m in ROOT.glob(pattern):
            to = tmp_path / m.relative_to(ROOT)
            to.parent.mkdir(parents=True)
            shutil.copy(m, to)
    src = tmp_path / "crates/ferric/src"
    src.mkdir()
    shutil.copy(ROOT / "crates/ferric/src/lib.rs", src)
    return tmp_path


def add(tree, crate, text):
    m = tree / "crates" / crate / "Cargo.toml"
    m.write_text(m.read_text() + "\n" + text + "\n")


def run(tree, capsys):
    code = layers.main(["--root", str(tree)])
    return code, capsys.readouterr().out


def test_this_repository_passes(tree, capsys):
    assert run(tree, capsys)[0] == 0


@pytest.mark.parametrize(
    "crate, text, says",
    [
        (
            "ferric-scf",
            '[target."cfg(unix)".dependencies]\nferric-mp2 = { path = "../ferric-mp2" }',
            "ferric-scf (mean field) depends on ferric-mp2 (on the mean field): an upward",
        ),
        (
            "ferric-cc",
            '[dependencies.gw]\npackage = "ferric-gw"\npath = "../ferric-gw"',
            "ferric-cc (methods) depends on ferric-gw (methods): an edge inside",
        ),
        (
            "ferric-d3",
            '[build-dependencies]\nferric-testkit = { path = "../ferric-testkit" }',
            "ferric-testkit (tests and benchmarks): an upward",
        ),
    ],
)
def test_a_new_edge_fails(tree, capsys, crate, text, says):
    add(tree, crate, text)
    code, out = run(tree, capsys)
    assert code == 1 and says in out


def test_a_dev_dependency_upward_is_allowed(tree, capsys):
    add(
        tree,
        "ferric-d3",
        '[target."cfg(unix)".dev-dependencies]\nferric-scf = { path = "../ferric-scf" }',
    )
    assert run(tree, capsys)[0] == 0


def test_a_new_crate_needs_a_layer_and_a_place_in_the_facade(tree, capsys):
    new = tree / "crates/ferric-new"
    new.mkdir()
    (new / "Cargo.toml").write_text('[package]\nname = "ferric-new"\n')
    code, out = run(tree, capsys)
    assert code == 1
    assert "ferric-new: not in LAYERS" in out
    assert "ferric: does not re-export ferric-new" in out


def test_a_stale_exception_fails(tree, capsys):
    m = tree / "crates/ferric-mm/Cargo.toml"
    m.write_text(m.read_text().replace("ferric-md = ", "# "))
    code, out = run(tree, capsys)
    assert code == 1 and "SAME_LAYER lists ferric-mm -> ferric-md" in out
