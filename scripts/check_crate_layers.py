#!/usr/bin/env python3
"""Fail if a crate depends on one that is not below it.

Cargo refuses a circle of dependencies but accepts any other new edge, for
example ferric-cc on ferric-gw. LAYERS below is the order of the crates, bottom
first. A crate may depend on any crate of a lower layer. An edge inside one
layer needs a line in SAME_LAYER, with its reason; an upward edge always fails.
A new crate must be given a layer. Dev-dependencies are not checked: tests may
compare with a crate above.

It also checks that the `ferric` facade depends on and re-exports every library
crate, except those in NOT_IN_FACADE.

Usage: python3 scripts/check_crate_layers.py [--root DIR]
Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

LAYERS = [
    ("base", ["ferric-core", "ferric-build-info", "ferric-einsum-spec"]),
    # Numerics that know nothing of integrals; the integrals use them.
    ("numerics", ["ferric-tensors", "ferric-tensor-macro", "ferric-quadrature"]),
    ("pieces", ["ferric-solve", "ferric-integrals"]),
    (
        "models",
        [
            "ferric-dft",
            "ferric-pcm",
            "ferric-md",
            "ferric-mm",
            "ferric-d3",
            "ferric-cuest",
        ],
    ),
    ("mean field", ["ferric-scf"]),
    ("orbitals", ["ferric-mo"]),
    ("on the mean field", ["ferric-mp2", "ferric-export", "ferric-xtb"]),
    (
        "methods",
        [
            "ferric-rpa",
            "ferric-cc",
            "ferric-ci",
            "ferric-tddft",
            "ferric-rt",
            "ferric-gw",
            "ferric-pbc",
        ],
    ),
    ("front ends", ["ferric-cli", "ferric-python", "ferric"]),
    # On top, so that a shipped crate depending on either is an upward edge.
    ("tests and benchmarks", ["ferric-testkit", "ferric-benchmarks"]),
]

# (crate, dependency): why the edge inside a layer is right. An entry whose
# edge is gone fails, so the list only holds what exists.
SAME_LAYER = {
    ("ferric-tensors", "ferric-tensor-macro"): "a procedural macro needs its own crate",
    ("ferric-mm", "ferric-md"): "force-field dynamics uses the shared integrators",
    ("ferric-gw", "ferric-rpa"): "GW builds on the RPA screened interaction",
    ("ferric-pbc", "ferric-rpa"): "periodic RPA uses the molecular frequency integral",
    ("ferric-python", "ferric-cli"): "the wheel carries the `ferric` command",
}

NOT_IN_FACADE = {
    "ferric-build-info": "build state of the front ends",
    "ferric-einsum-spec": "reached through ferric-tensors",
    "ferric-tensor-macro": "reached through ferric-tensors",
    "ferric-cuest": "optional, needs an external library",
    "ferric-xtb": "optional, needs an external library",
}

FACADE = "ferric"


def dependency_tables(manifest: dict):
    """The normal and build dependency tables, per target too."""
    for scope in (manifest, *manifest.get("target", {}).values()):
        for kind in ("dependencies", "build-dependencies"):
            yield scope.get(kind, {})


def read_crates(root: Path) -> dict[str, tuple[Path, set[str]]]:
    """name -> (manifest, names of the workspace crates it depends on)."""
    manifests = [
        *root.glob("crates/*/Cargo.toml"),
        *root.glob("benchmarks/*/Cargo.toml"),
    ]
    parsed = {
        m: tomllib.loads(m.read_text(encoding="utf-8")) for m in sorted(manifests)
    }
    names = {p["package"]["name"] for p in parsed.values()}
    crates = {}
    for path, manifest in parsed.items():
        deps = set()
        for table in dependency_tables(manifest):
            for key, spec in table.items():
                renamed = spec.get("package") if isinstance(spec, dict) else None
                deps.add(renamed or key)
        crates[manifest["package"]["name"]] = (path, deps & names)
    return crates


def layer_errors(crates, layers=None, same_layer=None) -> list[str]:
    layers = LAYERS if layers is None else layers
    same_layer = SAME_LAYER if same_layer is None else same_layer
    level = {c: i for i, (_, members) in enumerate(layers) for c in members}
    title = [name for name, _ in layers]
    errors = []
    for crate in sorted(crates.keys() - level.keys()):
        errors.append(f"{crate}: not in LAYERS; give it a layer")
    for crate in sorted(level.keys() - crates.keys()):
        errors.append(f"{crate}: in LAYERS but not in the workspace; remove it")
    for crate, (_, deps) in sorted(crates.items()):
        for dep in sorted(deps):
            if crate not in level or dep not in level or level[dep] < level[crate]:
                continue
            where = f"{crate} ({title[level[crate]]}) depends on {dep} ({title[level[dep]]})"
            if level[dep] > level[crate]:
                errors.append(f"{where}: an upward edge")
            elif (crate, dep) not in same_layer:
                errors.append(
                    f"{where}: an edge inside a layer that SAME_LAYER does not list"
                )
    for crate, dep in sorted(same_layer):
        if dep not in crates.get(crate, (None, set()))[1]:
            errors.append(
                f"SAME_LAYER lists {crate} -> {dep}, which no longer exists; remove it"
            )
    return errors


def facade_errors(crates) -> list[str]:
    manifest, deps = crates[FACADE]
    source = (manifest.parent / "src" / "lib.rs").read_text(encoding="utf-8")
    exported = {
        "ferric-" + n.replace("_", "-")
        for n in re.findall(r"^pub use ferric_(\w+) as \w+;", source, re.M)
    }
    above = {c for _, members in LAYERS[-2:] for c in members}
    want = crates.keys() - above - NOT_IN_FACADE.keys()
    return [
        f"{FACADE}: does not {verb} {crate}"
        for crate in sorted(want)
        for verb, have in (("depend on", deps), ("re-export", exported))
        if crate not in have
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    crates = read_crates(ap.parse_args(argv).root)
    errors = layer_errors(crates) + facade_errors(crates)
    for e in errors:
        print("FAIL:", e)
    if not errors:
        print(f"{len(crates)} crates depend only on crates below them: OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
