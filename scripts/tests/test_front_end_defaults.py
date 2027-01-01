"""The front ends take their defaults from the method crates.

A default written a second time in the CLI or the Python bindings can drift
from the method crate's. Two scans of the Rust source:

* no non-zero number may stand in ``unwrap_or(...)`` or ``map_or(...)``, the
  spelling of "the key was not named" (zero means "off" or "none", so it is
  allowed);
* a number in a ``#[pyo3(signature = ...)]``, which Python's ``help()`` prints
  and which therefore cannot be a Rust constant, equals the method crate's.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT_ENDS = ("crates/ferric-cli/src", "crates/ferric-python/src")

LITERAL = re.compile(r"(?:unwrap_or|map_or)\(\s*(-?\d[\d_.]*(?:e-?\d+)?)")

# Numbers that are not a setting's default: (file, the text after the bracket).
NOT_A_DEFAULT = {
    # the batch driver's own time limit; no library has one
    ("crates/ferric-cli/src/bin/ferric-batch.rs", "4"),
    # 1/(r0 sqrt 2), from the point's own r0
    ("crates/ferric-cli/src/rs_mp2_rpa.rs", "1.0"),
    # the largest shell of an empty set, and one row to a panel
    ("crates/ferric-python/src/blocks/df_batches.rs", "1"),
    ("crates/ferric-python/src/blocks/store.rs", "1"),
    # a unit factor
    ("crates/ferric-python/src/rpa.rs", "1.0"),
}


INLINE_TESTS = re.compile(r"(?:pub\(crate\) )?mod \w+ \{$")
TEST_FILE = re.compile(r"^#\[cfg\(test\)\]\n(?:pub\(crate\) )?mod (\w+);", re.MULTILINE)


def files_of_test_modules(path: Path) -> set[Path]:
    """The files of the test modules that ``path`` declares with ``mod x;``."""
    top = path.name in ("lib.rs", "main.rs", "mod.rs")
    home = path.parent if top else path.with_suffix("")
    return {home / f"{m}.rs" for m in TEST_FILE.findall(path.read_text("utf-8"))}


def without_tests(text: str) -> str:
    """The source up to its test modules, comment lines blanked."""
    out, skipping = [], False
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line == "#[cfg(test)]" and INLINE_TESTS.match(lines[i + 1]):
            skipping = True
        out.append("" if skipping or line.lstrip().startswith("//") else line)
        if skipping and line == "}":
            skipping = False
    return "\n".join(out)


def literal_defaults(name: str, text: str) -> list[str]:
    found = []
    text = without_tests(text)
    for m in LITERAL.finditer(text):
        value = m.group(1)
        if float(value.replace("_", "")) == 0.0 or (name, value) in NOT_A_DEFAULT:
            continue
        found.append(f"{name}:{text.count(chr(10), 0, m.start()) + 1}: {m.group(0)}")
    return found


def test_front_ends_write_no_default_of_their_own():
    found = []
    for tree in FRONT_ENDS:
        paths = set((ROOT / tree).rglob("*.rs"))
        for path in sorted(paths - set().union(*map(files_of_test_modules, paths))):
            found += literal_defaults(
                str(path.relative_to(ROOT)), path.read_text(encoding="utf-8")
            )
    assert not found, (
        "take these from the method crate's Default or constant:\n" + "\n".join(found)
    )


def test_a_literal_default_is_found():
    src = "fn f() {\n    a.b.unwrap_or(1e-4);\n    c.unwrap_or(0.0);\n}\n"
    assert literal_defaults("x.rs", src) == ["x.rs:2: unwrap_or(1e-4"]
    assert literal_defaults("x.rs", src.replace("1e-4", "\n  7")) != []
    assert literal_defaults("x.rs", "#[cfg(test)]\nmod t {\n" + src + "}\n") == []


def constant(path: str, name: str) -> float:
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(rf"pub const {name}: \w+ = ([\d_.e-]+);", text)
    assert m, f"{path} has no constant {name}"
    return float(m.group(1).replace("_", ""))


def default_field(path: str, config: str, field: str) -> float:
    text = (ROOT / path).read_text(encoding="utf-8")
    start = text.index(f"impl Default for {config} {{")
    body = text[start : text.index("\n}\n", start)]
    m = re.search(rf"\b{field}: ([\w:.-]+),", body)
    assert m, f"{config} in {path} has no default {field}"
    value = m.group(1)
    if value.startswith("crate::"):
        crate = "/".join(path.split("/")[:3])
        return constant(f"{crate}/lib.rs", value.removeprefix("crate::"))
    return float(value)


PBC = "crates/ferric-pbc/src"
PERIODIC = {
    "max_iter": lambda: constant(f"{PBC}/lib.rs", "DEFAULT_PERIODIC_SCF_MAX_ITER"),
    "density_conv": lambda: constant(
        f"{PBC}/lib.rs", "DEFAULT_PERIODIC_SCF_DENSITY_CONV"
    ),
    "energy_conv": lambda: default_field(f"{PBC}/kscf.rs", "KScfConfig", "energy_conv"),
    "grad_conv": lambda: default_field(f"{PBC}/kscf.rs", "KScfConfig", "grad_conv"),
    "n_radial": lambda: constant(f"{PBC}/dft.rs", "DEFAULT_PERIODIC_N_RADIAL"),
    "n_angular": lambda: constant(f"{PBC}/dft.rs", "DEFAULT_PERIODIC_N_ANGULAR"),
}


def fields(path: str, config: str, names: dict[str, str]):
    return {
        kw: (lambda field=field: default_field(path, config, field))
        for kw, field in names.items()
    }


CASSCF = fields(
    "crates/ferric-ci/src/casscf.rs",
    "CasScfConfig",
    {
        "casscf_grad_tol": "grad_tol",
        "casscf_energy_tol": "energy_tol",
        "casscf_max_iter": "max_iter",
        "casscf_max_step": "max_step",
        "ci_conv_thresh": "ci_conv_thresh",
        "ci_max_subspace": "ci_max_subspace",
        "ci_max_iter": "ci_max_iter",
    },
)
CASCI = fields(
    "crates/ferric-ci/src/lib.rs",
    "CasCiConfig",
    {k: k for k in ("conv_thresh", "max_subspace", "max_iter")},
)
EOM = fields(
    "crates/ferric-cc/src/eom_ccsd.rs",
    "EomCcsdConfig",
    {k: k for k in ("n_roots", "conv_tol", "max_iter")},
)

# bindings file -> (which functions, by a keyword they take; keyword -> default)
SIGNATURES = {
    "pbc.rs": [(None, PERIODIC)],
    "gamma.rs": [("lattice", PERIODIC)],
    "ci.rs": [("casscf_grad_tol", CASSCF), ("conv_thresh", CASCI)],
    "cc.rs": [("n_roots", EOM)],
}


def signatures(text: str):
    """``(function name, its signature)`` of every ``#[pyo3(signature)]``."""
    pattern = r"#\[pyo3\(signature = \((.*?)\)\)\].*?\bfn (\w+)"
    for m in re.finditer(pattern, text, flags=re.S):
        yield m.group(2), m.group(1)


def signature_mismatches(name: str, text: str) -> tuple[int, list[str]]:
    checked, wrong = 0, []
    for fn, args in signatures(text):
        for keyword, table in SIGNATURES[name]:
            if keyword and not re.search(rf"\b{keyword}\b", args):
                continue
            for kw, source in table.items():
                m = re.search(rf"(?<!\w){kw}=(\d[\d.e-]*)", args)
                if m is None:
                    continue
                checked += 1
                if float(m.group(1)) != source():
                    wrong.append(f"{name} {fn}: {m.group(0)}, library {source()}")
    return checked, wrong


def test_python_signatures_print_the_library_defaults():
    for name in SIGNATURES:
        text = (ROOT / "crates/ferric-python/src" / name).read_text(encoding="utf-8")
        checked, wrong = signature_mismatches(name, text)
        assert checked, f"no default of {name} was compared"
        assert not wrong, "\n".join(wrong)


def test_a_signature_that_differs_is_found():
    src = "#[pyo3(signature = (cell, max_iter=100, grad_conv=1e-9))]\npub fn run_x("
    assert signature_mismatches("pbc.rs", src) == (
        2,
        ["pbc.rs run_x: max_iter=100, library 200.0"],
    )


def test_a_test_module_in_its_own_file_hides_no_production_code(tmp_path):
    src = "#[cfg(test)]\nmod t;\n\nfn f() {\n    a.unwrap_or(7);\n}\n"
    assert literal_defaults("x.rs", src) == ["x.rs:5: unwrap_or(7"]
    for name, file in (("lib.rs", "t.rs"), ("x.rs", "x/t.rs")):
        (tmp_path / name).write_text(src)
        assert files_of_test_modules(tmp_path / name) == {tmp_path / file}
