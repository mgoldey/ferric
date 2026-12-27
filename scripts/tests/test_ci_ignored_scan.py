"""The scanner of ignored tests (ci_test_tiers.py, ci_ignored_weekly.py) names a
test by its place in the module tree."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import ci_ignored_weekly as weekly  # noqa: E402
import ci_test_tiers as tiers  # noqa: E402

IGNORED = '#[test]\n#[ignore = "slow: a check"]\nfn {name}() {{}}\n'
TIERED = (
    '#[test]\n#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes '
    '(scripts/ci_test_tiers.py)"]\nfn {name}() {{}}\n'
)


@pytest.fixture
def crate(tmp_path, monkeypatch):
    """Writes the files of a crate `c`; returns a scan of it by both scripts."""
    src = tmp_path / "crates/c/src"

    def write(files):
        for name, text in files.items():
            path = src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "crates"], cwd=tmp_path, check=True)
        canaries = tmp_path / "scripts/ci-malloc-perturb-canaries.sh"
        canaries.parent.mkdir(exist_ok=True)
        canaries.write_text("#!/bin/sh\necho some::canary\n")
        canaries.chmod(0o755)
        lib = str((src / "lib.rs").resolve())
        roots = {lib: "c"}
        gated = src.parent / "tests/gated.rs"
        if gated.exists():
            roots[str(gated.resolve())] = "c::gated"
        found = roots, {str(src.resolve()): ("c", lib)}, {"c::gated"}
        for script in (weekly, tiers):
            monkeypatch.setattr(script, "targets", lambda root: found)
        ignored, counts = weekly.scan(tmp_path)
        assert counts["feature"] == len(roots) - 1
        return ignored["weekly"], tiers.scan(tmp_path)

    return write


def test_a_file_mounted_by_path_has_the_module_name_of_its_mount(crate):
    ignored, tiered = crate(
        {
            "lib.rs": "mod a;\nmod b;\n",
            "b/mod.rs": IGNORED.format(name="plain"),
            "a.rs": '#[cfg(test)]\n#[path = "a_checks.rs"]\n// why\n#[rustfmt::skip]\n'
            "pub(crate) mod checks;\n",
            "a_checks.rs": IGNORED.format(name="slow")
            + TIERED.format(name="tiered")
            + '#[path = "deep/x.rs"]\nmod inner;\n',
            "deep/x.rs": IGNORED.format(name="nested"),
        }
    )
    assert set(ignored["c"]) == {
        ("b::", "plain"),
        ("a::checks::", "slow"),
        ("a::checks::inner::", "nested"),
    }
    assert tiered["c"] == {("a::checks::", "tiered")}


def test_a_target_behind_a_feature_is_not_in_the_weekly_filter(crate):
    check = IGNORED.format(name="slow")
    ignored, _ = crate({"lib.rs": check, "../tests/gated.rs": check})
    assert set(ignored) == {"c"}


@pytest.mark.parametrize(
    "lib",
    [
        '#[path = "x.rs"]\nmod one;\n#[path = "x.rs"]\nmod two;\n',
        'mod tests {\n    #[path = "x.rs"]\n    mod one;\n}\n',
    ],
)
def test_a_mount_with_no_single_name_is_an_error(crate, lib):
    with pytest.raises(SystemExit):
        crate({"lib.rs": lib, "x.rs": IGNORED.format(name="t")})
