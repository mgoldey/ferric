#!/usr/bin/env python3
"""Fail if a total energy stored in a test cannot belong to the test's molecule.

A molecule's all-electron total energy is close to the sum of its atoms'
Hartree-Fock energies: binding, correlation and the choice of functional or
basis move it by little. A stored reference far from that sum is a mistyped
number, another molecule, or the wrong state of a failed SCF.

For every Rust test function and Python test function the script collects

* the molecules: inline xyz strings and `*.xyz` files named in it, or, when the
  function names none, those of the whole file (unless the file builds geometries
  from a template with a variable element);
* the energy literals: negative decimals in code (not in strings or comments).

A literal counts as a total energy when it lies between LOW and HIGH times the
atomic sum E0 of the largest molecule. It passes when it is within
REL * |E0| + PER_ATOM * natoms of E0 for at least one of them, or of the sum for
two copies (dimers). STO-3G totals lie about 1.3 percent above E0, which sets
REL. Molecules with an element beyond Kr, and functions that use effective core
potentials, are skipped: their totals leave the core out.

Every object of a `testdata/reference/**/*.json` file that stores a total energy
next to a geometry is checked the same way.

Usage: python3 scripts/check_reference_energies.py [--root DIR]
Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Hartree-Fock energies (Ha) of the neutral ground-state atoms H to Kr, from
# numerical Hartree-Fock (Bunge, Barrientos, Bunge, At. Data Nucl. Data Tables
# 53, 113 (1993)), rounded to what a 2 percent test needs.
ATOMS = {
    "H": -0.500, "He": -2.862, "Li": -7.433, "Be": -14.573, "B": -24.529,
    "C": -37.689, "N": -54.401, "O": -74.809, "F": -99.409, "Ne": -128.547,
    "Na": -161.859, "Mg": -199.615, "Al": -241.877, "Si": -288.854,
    "P": -340.719, "S": -397.505, "Cl": -459.482, "Ar": -526.818,
    "K": -599.165, "Ca": -676.758, "Sc": -759.736, "Ti": -848.406,
    "V": -942.884, "Cr": -1043.356, "Mn": -1149.866, "Fe": -1262.444,
    "Co": -1381.415, "Ni": -1506.871, "Cu": -1638.964, "Zn": -1777.848,
    "Ga": -1923.261, "Ge": -2075.360, "As": -2234.239, "Se": -2399.868,
    "Br": -2572.441, "Kr": -2752.055,
}  # fmt: skip

REL = 0.02
PER_ATOM = 0.25
LOW, HIGH = 0.6, 3.0
TOTALS = (
    "e_tot",
    "e_total",
    "energy",
    "total_energy",
    "e_scf",
    "scf_energy",
    "e_hf",
    "e_rhf",
)

# `El x y z`; a coordinate may be a format placeholder such as `{r:.4}`, and so
# may the element of a template that builds several molecules.
ATOM_LINE = re.compile(
    r"^\s*([A-Z][a-z]?|\{\w*\})"
    r"(?:\s+(?:-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|-?\{[^{}]*\})){3}\s*$"
)
LITERAL = re.compile(r"(?<![\w.])-\s*(\d[\d_]*\.\d[\d_]{2,})(?![\w.])")
SKIP = re.compile(r"\becp\b|lanl|_ecp|ecp_|gth|pseudo", re.IGNORECASE)


@dataclass(frozen=True)
class Molecule:
    e0: float
    natoms: int

    def holds(self, e: float) -> bool:
        return any(
            abs(e - k * self.e0) <= k * (REL * abs(self.e0) + PER_ATOM * self.natoms)
            for k in (1, 2)
        )


def molecule(symbols: list[str]) -> Molecule | None:
    if not symbols or any(s not in ATOMS for s in symbols):
        return None
    return Molecule(sum(ATOMS[s] for s in symbols), len(symbols))


def geometry(text: str) -> list[str]:
    """Element symbols of the atom lines (`El x y z`) of one string."""
    lines = re.split(r"[\n;]", text)
    return [m.group(1) for m in map(ATOM_LINE.match, lines) if m]


def split_strings(src: str, rust: bool) -> tuple[str, list[tuple[int, str]]]:
    """`src` with strings and comments blanked, and its strings by offset."""
    pat = (  # the raw and plain string bodies are the named groups
        r'//[^\n]*|/\*.*?\*/|r(#*)"(?P<raw>.*?)"\1|"(?P<s>(?:\\.|[^"\\])*)"'
        if rust
        else r"#[^\n]*|(\"\"\"|''')(?P<raw>.*?)\1|\"(?P<s>(?:\\.|[^\"\\\n])*)\"|'(?P<q>(?:\\.|[^'\\\n])*)'"
    )
    strings: list[tuple[int, str]] = []

    def blank(m: re.Match) -> str:
        groups = m.groupdict()
        body = next((g for g in groups.values() if g is not None), None)
        if body is not None:
            if groups.get("raw") is None:
                body = re.sub(r"\\\n\s*", "", body)
                body = body.replace("\\n", "\n").replace("\\t", " ")
            strings.append((m.start(), body))
        return re.sub(r"[^\n]", " ", m.group(0))

    return re.sub(pat, blank, src, flags=re.DOTALL), strings


def functions(code: str, rust: bool) -> list[tuple[int, int, str]]:
    """(start, end, name) of every function; `code` has no strings or comments."""
    out = []
    if rust:
        for m in re.finditer(r"\bfn\s+(\w+)", code):
            depth = 0
            for brace in re.compile(r"[{}]").finditer(code, m.end()):
                depth += 1 if brace.group(0) == "{" else -1
                if depth == 0:
                    out.append((m.start(), brace.start(), m.group(1)))
                    break
        return out
    defs = list(re.finditer(r"^( *)def\s+(\w+)", code, re.MULTILINE))
    for m in defs:
        indent = len(m.group(1))
        end = re.compile(rf"^ {{0,{indent}}}\S", re.MULTILINE).search(
            code, code.find(":", m.end())
        )
        out.append((m.start(), end.start() if end else len(code), m.group(2)))
    return out


def file_molecules(
    strings: list[tuple[int, str]], xyz: dict
) -> list[tuple[int, Molecule]]:
    out = []
    for at, s in strings:
        name = s.rsplit("/", 1)[-1]
        mol = xyz.get(name) if name.endswith(".xyz") else molecule(geometry(s))
        if mol:
            out.append((at, mol))
    return out


def check_source(path: Path, rel: str, xyz: dict) -> list[tuple[int, str, str]]:
    """(line, function, literal) of every literal that fits no molecule."""
    src = path.read_text()
    rust = path.suffix == ".rs"
    if rust and "/src/" in rel:
        cut = src.find("#[cfg(test)]")
        if cut < 0:
            return []
        src = re.sub(r"[^\n]", " ", src[:cut]) + src[cut:]
    if not LITERAL.search(src):
        return []
    code, strings = split_strings(src, rust)
    mols = file_molecules(strings, xyz)
    templates = any("{" in sym for _, s in strings for sym in geometry(s))
    if not mols:
        return []
    funcs = functions(code, rust)
    bad = []
    for m in LITERAL.finditer(code):
        e = -float(m.group(1).replace("_", ""))
        inside = [f for f in funcs if f[0] <= m.start() <= f[1]]
        a, b, name = max(inside, default=(0, 0, "module level"))
        if SKIP.search(src[a:b]) or SKIP.search(rel):
            continue
        near = [mol for at, mol in mols if a <= at <= b]
        if not near and not templates:
            near = [mol for _, mol in mols]
        if any(mol.holds(e) for mol in near):
            continue
        largest = max((abs(mol.e0) for mol in near), default=0.0)
        if LOW * largest < abs(e) < HIGH * largest:
            bad.append((src.count("\n", 0, m.start()) + 1, name, m.group(0)))
    return bad


def json_geometry(node: dict) -> list[str]:
    for key in ("atom", "atoms", "xyz", "geometry", "geometry_angstrom"):
        value = node.get(key)
        if isinstance(value, str):
            return geometry(value)
        if isinstance(value, list) and value:
            rows = [
                r for r in value if isinstance(r, list) and r and isinstance(r[0], str)
            ]
            if len(rows) == len(value):
                return [r[0] for r in rows]
    return []


def check_json(node, where: str = "") -> list[tuple[str, float]]:
    """(key path, energy) of every stored total that does not fit its geometry."""
    if isinstance(node, list):
        return [b for i, v in enumerate(node) for b in check_json(v, f"{where}/{i}")]
    if not isinstance(node, dict):
        return []
    bad = [b for k, v in node.items() for b in check_json(v, f"{where}/{k}")]
    mol = molecule(json_geometry(node))
    if mol and not SKIP.search(json.dumps([*node, node.get("basis")])):
        bad += [
            (f"{where}/{k}", node[k])
            for k in TOTALS
            if isinstance(node.get(k), float) and not mol.holds(node[k])
        ]
    return bad


def xyz_files(root: Path) -> dict[str, Molecule | None]:
    return {
        p.name: molecule(geometry(p.read_text()))
        for p in sorted((root / "testdata").rglob("*.xyz"))
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    root = ap.parse_args(argv).root
    xyz = xyz_files(root)
    files = [
        *sorted(root.glob("crates/*/src/**/*.rs")),
        *sorted(root.glob("crates/*/tests/**/*.rs")),
        *sorted(root.glob("crates/ferric-python/tests/**/*.py")),
    ]
    bad = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        for line, name, literal in check_source(path, rel, xyz):
            bad.append(f"{rel}:{line}: {name}: {literal}")
    for path in sorted((root / "testdata/reference").rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        for where, e in check_json(json.loads(path.read_text())):
            bad.append(f"{rel}: {where}: {e}")
    for b in bad:
        print("FAIL:", b)
    if not bad:
        print("reference energies fit their molecules: OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
