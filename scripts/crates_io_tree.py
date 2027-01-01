#!/usr/bin/env python3
"""Write a copy of the workspace with the names it is published under.

In the repository the packages are called `ferric-*`, which is what CI, the
scripts and `cargo test -p ferric-scf` use. On crates.io they are `ferric-qc`
and `ferric-qc-*`, because `ferric` and `ferric-core` there belong to other
projects. This script copies the tracked files to a new directory and renames
the published packages in the copy. Library names and dependency keys stay, so
no Rust source changes. The checkout is not touched.

It publishes nothing. See site/src/contributing/releasing.md.

Usage: python3 scripts/crates_io_tree.py OUT [--version X.Y.Z] [--no-lock]
Exit status: 0 written, 1 failed.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PREFIX = "ferric-qc"
ROOT = Path(__file__).resolve().parent.parent


def published_name(name: str) -> str:
    return PREFIX + name.removeprefix("ferric")


def manifests(root: Path) -> list[Path]:
    return sorted(
        [*root.glob("crates/*/Cargo.toml"), *root.glob("benchmarks/*/Cargo.toml")]
    )


def published_crates(root: Path) -> dict[str, Path]:
    """name -> manifest, for the packages that do not say `publish = false`."""
    out = {}
    for path in manifests(root):
        package = tomllib.loads(path.read_text(encoding="utf-8"))["package"]
        if package.get("publish") is not False:
            out[package["name"]] = path
    return out


def copy_tracked(root: Path, out: Path) -> None:
    listing = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for rel in filter(None, listing.split("\0")):
        src, dst = root / rel, out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst, follow_symlinks=False)


def rename_dependencies(text: str, names: set[str]) -> str:
    """Add `package = ".."` to each dependency on a published crate that is
    written with a `path` (the workspace table and the dev-dependencies)."""

    def add(match: re.Match) -> str:
        name = match.group(1)
        if name not in names:
            return match.group(0)
        return f'{name} = {{ package = "{published_name(name)}", path = '

    return re.sub(r"(?m)^([a-z0-9-]+) = \{ path = ", add, text)


def set_lib_name(text: str, lib: str) -> str:
    section = re.search(r"(?ms)^\[lib\]\n(.*?)(?=^\[|\Z)", text)
    if section is None:
        return f'{text.rstrip()}\n\n[lib]\nname = "{lib}"\n'
    if re.search(r"(?m)^name\s*=", section.group(1)):
        return text
    return text.replace("[lib]\n", f'[lib]\nname = "{lib}"\n', 1)


def set_version(text: str, old: str, version: str, path: Path) -> str:
    text, n = re.subn(
        rf'(?m)^version = "{re.escape(old)}"', f'version = "{version}"', text, count=1
    )
    if n != 1:
        raise SystemExit(f'{path}: no `version = "{old}"` line')
    return text


def rewrite(out: Path, version: str | None) -> list[str]:
    crates = published_crates(out)
    names = set(crates)
    for path in manifests(out):
        text = rename_dependencies(path.read_text(encoding="utf-8"), names)
        package = tomllib.loads(path.read_text(encoding="utf-8"))["package"]
        name = package["name"]
        if name in names:
            text, n = re.subn(
                rf'(?m)^name = "{name}"$',
                f'name = "{published_name(name)}"',
                text,
                count=1,
            )
            if n != 1:
                raise SystemExit(f'{path}: no `name = "{name}"` line')
            text = set_lib_name(text, name.replace("-", "_"))
            if version:
                text = set_version(text, package["version"], version, path)
        path.write_text(text, encoding="utf-8")

    root = out / "Cargo.toml"
    text = rename_dependencies(root.read_text(encoding="utf-8"), names)
    for name in sorted(names):
        text = text.replace(
            f"[profile.wheel.package.{name}]\n",
            f"[profile.wheel.package.{published_name(name)}]\n",
        )
        if version:
            text, n = re.subn(
                rf'(?m)^({name} = \{{.*version = )"[^"]*"',
                rf'\g<1>"{version}"',
                text,
            )
            if n != 1:
                raise SystemExit(f"{root}: no versioned entry for {name}")
    root.write_text(text, encoding="utf-8")
    return sorted(published_name(n) for n in names)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, help="directory to create")
    ap.add_argument("--version", help="version of the published crates")
    ap.add_argument(
        "--no-lock", action="store_true", help="do not bring Cargo.lock up to date"
    )
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        print(f"FAIL: {out} must be a new or empty directory outside {ROOT}")
        return 1
    copy_tracked(ROOT, out)
    names = rewrite(out, args.version)
    if not args.no_lock:
        # Renames the workspace packages in Cargo.lock; locked versions of
        # third-party crates are kept.
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1"],
            cwd=out,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print(f"{out}: {len(names)} packages to publish")
    for name in names:
        print(" ", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
