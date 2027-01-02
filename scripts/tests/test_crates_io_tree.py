"""scripts/crates_io_tree.py, and what cargo needs before a crate can be published."""

import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import crates_io_tree as tree  # noqa: E402


def load(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def dependency_tables(manifest, kinds=("dependencies", "build-dependencies")):
    for scope in (manifest, *manifest.get("target", {}).values()):
        for kind in kinds:
            yield scope.get(kind, {})


def test_published_crates_depend_only_on_versioned_published_crates():
    workspace = load(ROOT / "Cargo.toml")["workspace"]["dependencies"]
    crates = tree.published_crates(ROOT)
    for name, path in crates.items():
        manifest = load(path)
        for table in dependency_tables(manifest):
            for dep, spec in table.items():
                if not dep.startswith("ferric"):
                    continue
                assert dep in crates, f"{name} depends on the unpublished {dep}"
                assert spec.get("workspace"), f"{name}: {dep} has no version"
                assert (
                    workspace[dep]["version"] == load(crates[dep])["package"]["version"]
                )
        # A versioned dev-dependency would have to be on crates.io first.
        for table in dependency_tables(manifest, ("dev-dependencies",)):
            for dep, spec in table.items():
                if dep.startswith("ferric"):
                    assert set(spec) <= {"path", "features"}, f"{name}: {dep}"


def licence_expression(package):
    """The SPDX expression, resolving `license.workspace = true`."""
    if isinstance(package["license"], str):
        return package["license"]
    return load(ROOT / "Cargo.toml")["workspace"]["package"]["license"]


def test_published_crates_have_the_metadata_and_licence_files():
    keys = ["description", "license", "repository", "homepage", "documentation"]
    keys += ["readme", "rust-version", "keywords", "categories"]
    for name, path in tree.published_crates(ROOT).items():
        package = load(path)["package"]
        assert not [k for k in keys if k not in package], name
        # Each crate ships the text of every licence its expression names.
        for spdx, licence in (("Apache-2.0", "LICENSE-APACHE"), ("MIT", "LICENSE-MIT")):
            named = spdx in licence_expression(package)
            assert (path.parent / licence).exists() == named, f"{name}: {licence}"
            if not named:
                continue
            assert (path.parent / licence).read_text(encoding="utf-8") == (
                ROOT / licence
            ).read_text(encoding="utf-8"), f"{name}: {licence}"


def test_the_written_tree_has_the_published_names(tmp_path):
    out = tmp_path / "tree"
    assert tree.main([str(out), "--version", "9.8.7-rc.1", "--no-lock"]) == 0
    workspace = load(out / "Cargo.toml")["workspace"]["dependencies"]
    published = tree.published_crates(out)
    assert "ferric-qc" in published
    for name, path in published.items():
        assert name == "ferric-qc" or name.startswith("ferric-qc-")
        manifest = load(path)
        old = name.replace("-qc", "", 1)
        assert manifest["lib"]["name"] == old.replace("-", "_")
        assert manifest["package"]["version"] == "9.8.7-rc.1"
        assert workspace[old]["package"] == name
        assert workspace[old]["version"] == "9.8.7-rc.1"
    for path in tree.manifests(out):
        for table in dependency_tables(
            load(path), ("dependencies", "dev-dependencies", "build-dependencies")
        ):
            for dep, spec in table.items():
                if (
                    "path" in spec
                    and f"ferric-qc{dep.removeprefix('ferric')}" in published
                ):
                    assert spec["package"] in published, f"{path}: {dep}"
    # The checkout keeps its own names.
    assert "ferric-scf" in tree.published_crates(ROOT)


def test_the_integrals_crate_leaves_out_the_unread_ecp_files():
    """libecpint's own ECP library is vendored but never read (build.rs turns
    file reading off), so it is not published."""
    package = load(ROOT / "crates/ferric-integrals/Cargo.toml")["package"]
    assert "/shim/libecpint/share" in package["exclude"]
