#!/usr/bin/env python3
"""Check a ferric release's files before they are uploaded anywhere.

Standard library only. Run by the ``release-check`` job of
.github/workflows/wheels.yml on every run: with the tag's version on a tag
(``publish`` and ``github-release`` need that job), and with the
pyproject.toml placeholder version on nightly/dispatch runs, so the checks
pass on real files before a tag ever depends on them.

Usage:

    release-check.py check --version 0.1.0rc8 --pypi-dir dist/pypi \\
        [--largeam-dir dist/largeam --licenses-dir dist/licenses \\
         --build-tag 1largeam] \\
        [--platform-dir macosx_11_0_arm64=dist/macos-arm64 \\
         --platform-dir win_amd64=dist/windows-x86_64] \\
        [--sha256sums SHA256SUMS] [--summary FILE]
    release-check.py notes --version 0.1.0rc8 --build-tag 1largeam
    release-check.py pyproject-version pyproject.toml

``check`` exits 1 with one ``::error::`` line per problem, after checking
everything (so one run reports every problem, not the first). ``--summary``
appends a size table in Markdown (pass ``$GITHUB_STEP_SUMMARY``).

What ``check`` asserts, for every file:

- PyPI set: exactly one stable-ABI wheel (``WHEEL_TAGS``: built once with
  ``--features abi3``, installable on every CPython >= 3.10), named
  ``ferric-<version>-cp310-abi3-<platform>.whl`` with NO build tag and a
  ``manylinux_2_28_x86_64`` platform; its METADATA says ``Name: ferric`` and
  ``Version: <version>``; its WHEEL file has no ``Build:`` line; it bundles no
  libint2 shared library (the small libint2 is static); its extension module
  has no ``.symtab`` section (built with ``maturin build --strip``), nor does
  any ELF it vendors in ``ferric.libs/`` (stripped before the repair); it is
  under PyPI's 100 MiB per-file limit. Exactly one sdist, ``ferric-<version>.tar.gz``,
  whose PKG-INFO says the same version, also under 100 MiB. No file name
  contains ``mpi``.
- Large-libint set (when ``--largeam-dir`` is given): the same
  ``WHEEL_TAGS``, named ``ferric-<version>-<build-tag>-cp310-abi3-...``, whose WHEEL
  says ``Build: <build-tag>``, whose METADATA has the same name and version,
  which bundles exactly one ``ferric.libs/libint2*`` shared library, and which
  is under GitHub's 2 GiB per-asset limit.
- Other-platform PyPI sets (``--platform-dir PLATFORM=DIR``, repeatable; the
  macOS arm64 and Windows x86_64 wheels): in DIR, exactly the
  ``WHEEL_TAGS`` wheel(s) whose platform tag is PLATFORM, with the PyPI set's name,
  METADATA and WHEEL rules, no bundled libint2 shared library (``.dylib`` /
  ``.dll`` / ``.so`` named ``libint2*`` or ``int2*``), under 100 MiB.
- Licence texts (``--licenses-dir``, required with ``--largeam-dir``):
  exactly ``libint2-LICENSE.txt`` and ``libint2-COPYING.LESSER.txt`` (libint2
  is LGPL-3.0-only), each containing its expected phrases.
- Every directory holds only those files: wheels and the sdist (pypi), wheels
  (largeam), ``.txt`` (licences). A subdirectory or any other file is an error.
- ``--sha256sums``: the file lists exactly the release files, each once, with
  its current sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import sys
import tarfile
import zipfile
from pathlib import Path

PYPI_LIMIT = 100 * 1024 * 1024  # warehouse MAX_FILESIZE without an increase
GITHUB_ASSET_LIMIT = 2 * 1024 * 1024 * 1024  # GitHub release asset limit
# (python tag, abi tag) of the wheels expected per platform and variant: ONE
# stable-ABI wheel (pyo3 `abi3-py310`, ferric-python's `abi3` feature), which
# the workflows' smoke tests install on every CPython 3.10-3.13. To go back to
# one wheel per interpreter, this was
#   tuple((t, t) for t in ("cp310", "cp311", "cp312", "cp313")).
WHEEL_TAGS = (("cp310", "abi3"),)
PLATFORM = "manylinux_2_28_x86_64"
NAME = "ferric"
LIBINT_SOURCE_TARBALL = "https://github.com/loriab/libint/releases/tag/v0.1"
LIBINT_FEEDSTOCK = "https://github.com/conda-forge/libint-feedstock"
# From the conda package's info/recipe/meta.yaml; re-hashed from the download.
LIBINT_SOURCE_SHA256 = "324b578f795d1f406f37a1d936f04ea51a85eae1b2ea37b5cf773afb4e25ab14"  # pragma: allowlist secret
# The two licence texts, each with phrases it must contain.
LICENSE_FILES = {
    "libint2-LICENSE.txt": ("Libint", "GNU Lesser General Public License"),
    "libint2-COPYING.LESSER.txt": ("GNU LESSER GENERAL PUBLIC LICENSE", "Version 3"),
}
LIBINT_CONDA_PACKAGE = (
    "https://conda.anaconda.org/conda-forge/linux-64/libint-2.13.1-h83f5b4b_0.conda"
)


class Report:
    """Collects problems so one run lists all of them."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.rows: list[tuple[str, str, int, int]] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def size(self, path: Path, variant: str, limit: int) -> None:
        size = path.stat().st_size
        self.rows.append((path.name, variant, size, limit))
        if size >= limit:
            self.error(f"{path.name} is {size} bytes, not under the {limit}-byte limit")


def parse_wheel_name(name: str) -> dict[str, str] | None:
    """Split a wheel file name (PEP 427) into its fields, or None."""
    if not name.endswith(".whl"):
        return None
    parts = name[: -len(".whl")].split("-")
    if len(parts) == 5:
        dist, version, py, abi, plat = parts
        build = ""
    elif len(parts) == 6:
        dist, version, build, py, abi, plat = parts
    else:
        return None
    return {
        "dist": dist,
        "version": version,
        "build": build,
        "py": py,
        "abi": abi,
        "plat": plat,
    }


def dist_info_file(zf: zipfile.ZipFile, version: str, leaf: str) -> str | None:
    """Text of ``ferric-<version>.dist-info/<leaf>`` inside a wheel, or None."""
    member = f"{NAME}-{version}.dist-info/{leaf}"
    try:
        return zf.read(member).decode("utf-8")
    except KeyError:
        return None


def header_values(text: str, key: str) -> list[str]:
    """Values of an RFC 822 style ``Key: value`` header (METADATA, WHEEL)."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            break  # headers end at the first blank line (METADATA body follows)
        k, sep, v = line.partition(":")
        if sep and k.strip() == key:
            out.append(v.strip())
    return out


def elf_section_names(fh) -> list[str] | None:
    """Section names of a little-endian ELF64 file object, or None if it is not one.

    Reads only the ELF header, the section header table and ``.shstrtab``, so
    it works on a seekable zip member without extracting the extension.
    """
    head = fh.read(64)
    if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
        return None
    (shoff,) = struct.unpack_from("<Q", head, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", head, 0x3A)
    if shoff == 0 or shnum == 0:
        return []
    fh.seek(shoff)
    table = fh.read(shentsize * shnum)
    if len(table) != shentsize * shnum:
        return None
    # Elf64_Shdr: name u32 @0, type u32 @4, flags u64 @8, addr u64 @16,
    # offset u64 @24, size u64 @32.
    entries = [
        struct.unpack_from("<IIQQQQ", table, i * shentsize) for i in range(shnum)
    ]
    _, _, _, _, stroff, strsize = entries[shstrndx]
    fh.seek(stroff)
    strtab = fh.read(strsize)
    return [
        strtab[e[0] : strtab.index(b"\0", e[0])].decode("ascii", "replace")
        for e in entries
    ]


def check_extension_stripped(rep: Report, path: Path) -> None:
    """A Linux wheel's extension module and vendored libraries must not carry ``.symtab``.

    The symbol table is 13 MB of the unpacked extension (about 3 MB of the zipped
    wheel) and nothing at run time reads it; the PyPI wheel sits close to the
    100 MiB limit. The shared libraries the repair vendors into
    ``ferric.libs/`` (OpenBLAS, libgfortran, libquadmath) are stripped with
    ``strip --strip-unneeded`` before the repair copies them (wheels.yml,
    ``before-script-linux``); checking them here proves the copies in the
    wheel are the stripped ones. A wheel with no ``ferric.libs/`` passes.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            members = [
                n
                for n in zf.namelist()
                if re.fullmatch(rf"{NAME}/{NAME}\.[^/]*\.so", n)
            ]
            if len(members) != 1:
                rep.error(
                    f"{path.name}: expected one {NAME}/{NAME}.*.so extension, "
                    f"found {members}"
                )
                return
            with zf.open(members[0]) as fh:
                names = elf_section_names(fh)
            libs = {}
            for n in zf.namelist():
                if re.fullmatch(rf"{NAME}\.libs/[^/]+", n):
                    with zf.open(n) as fh:
                        libs[n] = elf_section_names(fh)
    except zipfile.BadZipFile:
        return  # already reported by check_wheel
    if names is None:
        rep.error(f"{path.name}: {members[0]} is not an ELF64 little-endian file")
    elif ".symtab" in names:
        rep.error(
            f"{path.name}: {members[0]} still has a .symtab section; "
            "build the wheel with `maturin build --strip`"
        )
    for lib, lib_names in sorted(libs.items()):
        # A non-ELF member is not this check's business (none is expected).
        if lib_names is not None and ".symtab" in lib_names:
            rep.error(
                f"{path.name}: vendored {lib} still has a .symtab section; "
                "strip --strip-unneeded it before the repair copies it "
                "(wheels.yml before-script-linux)"
            )


def check_wheel(
    rep: Report,
    path: Path,
    version: str,
    variant: str,
    build_tag: str,
    platform: str = PLATFORM,
) -> str | None:
    """Check one wheel; return its ``py-abi`` tag pair when the name parses."""
    fields = parse_wheel_name(path.name)
    if fields is None:
        rep.error(f"{path.name}: not a wheel file name")
        return None
    if fields["dist"] != NAME:
        rep.error(f"{path.name}: distribution {fields['dist']!r} is not {NAME!r}")
    if fields["version"] != version:
        rep.error(f"{path.name}: version {fields['version']!r} is not {version!r}")
    if (fields["py"], fields["abi"]) not in WHEEL_TAGS:
        rep.error(
            f"{path.name}: unexpected python/abi tags {fields['py']}-{fields['abi']}"
        )
    if platform not in fields["plat"].split("."):
        rep.error(
            f"{path.name}: platform {fields['plat']!r} does not include {platform}"
        )
    want_build = build_tag if variant == "largeam" else ""
    if fields["build"] != want_build:
        rep.error(
            f"{path.name}: build tag {fields['build']!r}, expected "
            f"{want_build!r} for the {variant} set"
        )

    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            metadata = dist_info_file(zf, version, "METADATA")
            wheel = dist_info_file(zf, version, "WHEEL")
    except zipfile.BadZipFile as exc:
        rep.error(f"{path.name}: not a zip archive ({exc})")
        return f"{fields['py']}-{fields['abi']}"

    if metadata is None:
        rep.error(f"{path.name}: no {NAME}-{version}.dist-info/METADATA")
    else:
        if header_values(metadata, "Name") != [NAME]:
            rep.error(
                f"{path.name}: METADATA Name is {header_values(metadata, 'Name')}"
            )
        if header_values(metadata, "Version") != [version]:
            rep.error(
                f"{path.name}: METADATA Version is "
                f"{header_values(metadata, 'Version')}, not [{version!r}]"
            )
    if wheel is None:
        rep.error(f"{path.name}: no {NAME}-{version}.dist-info/WHEEL")
    else:
        build_lines = header_values(wheel, "Build")
        want = [build_tag] if variant == "largeam" else []
        if build_lines != want:
            rep.error(f"{path.name}: WHEEL Build lines {build_lines}, expected {want}")

    libint = [
        n for n in names if re.fullmatch(r"ferric\.libs/libint2[^/]*\.so[^/]*", n)
    ]
    if variant == "largeam" and len(libint) != 1:
        rep.error(
            f"{path.name}: expected one bundled ferric.libs/libint2*.so, found {libint}"
        )
    if variant == "pypi" and libint:
        rep.error(
            f"{path.name}: bundles {libint}; the PyPI wheel links the small "
            "libint2 statically"
        )
    if variant == "pypi" and platform != PLATFORM:
        # delocate puts libraries in ferric/.dylibs/, delvewheel in
        # ferric.libs/ with a hash suffix.
        shared = [
            n
            for n in names
            if re.fullmatch(
                r"(lib)?int2[^/]*\.(so|dylib|dll)[^/]*", n.rsplit("/", 1)[-1]
            )
        ]
        if shared:
            rep.error(
                f"{path.name}: bundles {shared}; the PyPI wheel links the small "
                "libint2 statically"
            )

    if variant == "pypi" and platform == PLATFORM:
        check_extension_stripped(rep, path)

    rep.size(path, variant, GITHUB_ASSET_LIMIT if variant == "largeam" else PYPI_LIMIT)
    return f"{fields['py']}-{fields['abi']}"


def check_wheel_set(
    rep: Report,
    wheels: list[Path],
    version: str,
    variant: str,
    build_tag: str,
    platform: str = PLATFORM,
) -> None:
    tags = [check_wheel(rep, w, version, variant, build_tag, platform) for w in wheels]
    want = sorted(f"{py}-{abi}" for py, abi in WHEEL_TAGS)
    if sorted(t for t in tags if t) != want or len(wheels) != len(WHEEL_TAGS):
        rep.error(
            f"{variant} {platform} set: expected one wheel each for {', '.join(want)}; "
            f"found {sorted(w.name for w in wheels)}"
        )


def check_sdist(rep: Report, sdists: list[Path], version: str) -> None:
    want = f"{NAME}-{version}.tar.gz"
    if [p.name for p in sdists] != [want]:
        rep.error(
            f"expected exactly one sdist {want}, found {[p.name for p in sdists]}"
        )
        return
    path = sdists[0]
    try:
        with tarfile.open(path, "r:gz") as tf:
            member = tf.extractfile(f"{NAME}-{version}/PKG-INFO")
            pkg_info = member.read().decode("utf-8") if member else ""
    except (tarfile.TarError, KeyError, OSError) as exc:
        rep.error(f"{path.name}: cannot read {NAME}-{version}/PKG-INFO ({exc})")
        pkg_info = None
    if pkg_info is not None and header_values(pkg_info, "Version") != [version]:
        rep.error(
            f"{path.name}: PKG-INFO Version is {header_values(pkg_info, 'Version')}"
        )
    rep.size(path, "sdist", PYPI_LIMIT)


def write_summary(rep: Report, summary: Path) -> None:
    lines = [
        "### Release files",
        "",
        "| File | Set | Bytes | MiB | % of limit | Limit |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, variant, size, limit in rep.rows:
        label = "GitHub 2 GiB" if limit == GITHUB_ASSET_LIMIT else "PyPI 100 MiB"
        lines.append(
            f"| `{name}` | {variant} | {size:,} | {size / 2**20:.1f} | "
            f"{100 * size / limit:.1f}% | {label} |"
        )
    lines.append("")
    if rep.errors:
        lines.append(f"**{len(rep.errors)} problem(s)** -- see the job log.")
    else:
        lines.append("All release checks passed.")
    with summary.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def list_dir(rep: Report, d: Path, allowed: tuple[str, ...]) -> list[Path]:
    """Files directly in ``d``; anything else, or a name ending in none of
    ``allowed``, is an error (a release directory holds only release files)."""
    if not d.is_dir():
        rep.error(f"{d}: not a directory")
        return []
    out = []
    for p in sorted(d.iterdir()):
        if not p.is_file():
            rep.error(
                f"{d}/{p.name}: not a regular file (directories are not released)"
            )
        elif not p.name.endswith(allowed):
            rep.error(f"{d}/{p.name}: unexpected file; allowed: {', '.join(allowed)}")
        else:
            out.append(p)
    return out


def check_licenses(rep: Report, d: Path) -> list[Path]:
    """The libint2 licence texts the large-libint wheels must ship with."""
    files = list_dir(rep, d, (".txt",))
    names = sorted(p.name for p in files)
    if names != sorted(LICENSE_FILES):
        rep.error(f"{d}: expected exactly {sorted(LICENSE_FILES)}, found {names}")
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        for needle in LICENSE_FILES.get(p.name, ()):
            if needle not in text:
                rep.error(f"{p.name}: does not contain {needle!r}")
    return files


def check_sha256sums(rep: Report, sums: Path, files: list[Path]) -> None:
    """``sums`` (sha256sum format) lists exactly ``files``, by name, with
    their current hashes."""
    listed: dict[str, str] = {}
    for n, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        m = re.fullmatch(r"([0-9a-f]{64})  ([^/]+)", line)
        if not m:
            rep.error(f"{sums.name}:{n}: not a `<sha256>  <file name>` line: {line!r}")
            continue
        if m.group(2) in listed:
            rep.error(f"{sums.name}: {m.group(2)} listed twice")
        listed[m.group(2)] = m.group(1)
    actual = {p.name: p for p in files}
    if sorted(listed) != sorted(actual):
        rep.error(
            f"{sums.name} lists {sorted(listed)}, but the release files are "
            f"{sorted(actual)}"
        )
    for name, digest in listed.items():
        if name in actual and sha256(actual[name]) != digest:
            rep.error(f"{sums.name}: hash of {name} does not match the file")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_check(args: argparse.Namespace) -> int:
    rep = Report()
    version = args.version
    if args.build_tag and not re.fullmatch(r"[0-9][A-Za-z0-9_]*", args.build_tag):
        rep.error(f"build tag {args.build_tag!r} must start with a digit (PEP 427)")
    pypi_dir = Path(args.pypi_dir)
    pypi_files = list_dir(rep, pypi_dir, (".whl", ".tar.gz"))
    large_files: list[Path] = []
    if args.largeam_dir:
        large_files = list_dir(rep, Path(args.largeam_dir), (".whl",))
    license_files: list[Path] = []
    if args.licenses_dir:
        if not args.largeam_dir:
            rep.error("--licenses-dir belongs with --largeam-dir (they ship together)")
        license_files = check_licenses(rep, Path(args.licenses_dir))
    elif args.largeam_dir:
        rep.error("--largeam-dir needs --licenses-dir: the wheel bundles LGPL libint2")
    platform_files: list[Path] = []
    platform_sets: list[tuple[str, list[Path]]] = []
    for spec in args.platform_dir or []:
        plat, sep, d = spec.partition("=")
        if not sep or not plat or not d:
            rep.error(f"--platform-dir {spec!r} is not PLATFORM=DIR")
            continue
        if plat == PLATFORM:
            rep.error(f"--platform-dir {plat}: the Linux set is --pypi-dir")
            continue
        files = list_dir(rep, Path(d), (".whl",))
        platform_sets.append((plat, files))
        platform_files += files
    for p in pypi_files + large_files + platform_files:
        if "mpi" in p.name.lower():
            rep.error(
                f"{p.name}: an MPI-variant file is never released from this workflow"
            )

    check_wheel_set(
        rep,
        [p for p in pypi_files if p.name.endswith(".whl")],
        version,
        "pypi",
        args.build_tag,
    )
    check_sdist(rep, [p for p in pypi_files if p.name.endswith(".tar.gz")], version)
    for plat, files in platform_sets:
        check_wheel_set(rep, files, version, "pypi", args.build_tag, plat)
    if args.largeam_dir:
        if not args.build_tag:
            rep.error("--largeam-dir needs --build-tag")
        else:
            check_wheel_set(rep, large_files, version, "largeam", args.build_tag)
    if args.sha256sums:
        check_sha256sums(
            rep,
            Path(args.sha256sums),
            pypi_files + large_files + platform_files + license_files,
        )

    if args.summary:
        write_summary(rep, Path(args.summary))
    for name, variant, size, limit in rep.rows:
        print(f"{variant:8s} {size:>12,d} bytes {100 * size / limit:5.1f}%  {name}")
    for msg in rep.errors:
        print(f"::error::{msg}")
    if rep.errors:
        return 1
    print(f"release check OK: version {version}, {len(rep.rows)} files")
    return 0


def cmd_notes(args: argparse.Namespace) -> int:
    v = args.version
    tag = args.build_tag
    # The tag's CHANGELOG.md section (scripts/release_notes.py), when given:
    # a nightly or manual run has no tag, so no section.
    changes = ""
    if args.changes:
        body = Path(args.changes).read_text(encoding="utf-8").strip()
        if not body:
            print(f"error: --changes {args.changes} is empty", file=sys.stderr)
            return 1
        changes = f"## Changes\n\n{body}\n\n"
    print(
        f"""ferric {v}.

{changes}## Files

- **PyPI wheels and sdist** (`ferric-{v}-cp310-abi3-...whl`, one per
  platform for every CPython >= 3.10, and `ferric-{v}.tar.gz`):
  the same files `pip install ferric=={v}` downloads. Their libint2 is
  ferric's small 2.7.2 export, linked statically.
- **Large-libint wheel** (`ferric-{v}-{tag}-cp310-abi3-...whl`): the same version
  and commit, built against conda-forge's libint2 2.13.1, which is bundled in
  the wheel as a shared library. It adds l = 7 shells, analytic 3- and
  2-centre second derivatives, multipoles above order 2 and G12 (F12)
  integrals. It is not a strict superset: its one-electron integrals go to
  l = 7 / 6 / 3 (energy / 1st / 2nd derivative) where the PyPI wheel's go to
  6 / 6 / 6. Analytic 4-centre Hessians stay limited to f functions in both
  wheels, and RI Hessians already work with the PyPI wheel. Install it with
  `pip install --force-reinstall --no-deps <asset URL>`; `pip install -U
  ferric` later replaces it with the PyPI wheel. Check which one is loaded
  with `python -c "import ferric; print(ferric.build_info()['libint_max_am'])"`
  (`eri3` is `[7, 7, 4]` for this wheel, `[6, 6]` for the PyPI one).
- `libint2-LICENSE.txt`, `libint2-COPYING.LESSER.txt`: the licence texts of
  the libint2 the large-libint wheels bundle, from its conda-forge package.
- `SHA256SUMS`: `sha256sum -c SHA256SUMS` checks every file above.

## libint2 source (LGPL-3.0-only)

The large-libint wheels contain a libint2 binary built by conda-forge. Its
source and build recipe:

- generated library source: {LIBINT_SOURCE_TARBALL}
  (`libint-2.13.1-7-6-3-7-7-4_mm10f12ob2_0.tgz`, sha256
  `{LIBINT_SOURCE_SHA256}`)
- conda-forge recipe: {LIBINT_FEEDSTOCK}
- the exact package bundled: {LIBINT_CONDA_PACKAGE}
  (sha256 `d5219aae3bdd9629c6cff471f129f3aebbaddb058d0d19fbbab12c28924a0535`)

The PyPI wheels' libint2 export is regenerated by
`scripts/generate-libint-small.sh`; its source tarball is the
`libint-2.7.2-ferric-small-1` release of this repository.
"""
    )
    return 0


def read_pyproject_version(path: Path) -> str:
    """The first ``version = "..."`` line, as the workflow's stamp edits it."""
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r'version = "([^"]+)"', line)
        if m:
            return m.group(1)
    raise SystemExit(f'::error::no `version = "..."` line in {path}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="check release files")
    p.add_argument("--version", required=True)
    p.add_argument("--pypi-dir", required=True)
    p.add_argument("--largeam-dir")
    p.add_argument("--build-tag", default="")
    p.add_argument("--licenses-dir", help="the libint2 licence texts")
    p.add_argument(
        "--platform-dir",
        action="append",
        metavar="PLATFORM=DIR",
        help="a non-Linux PyPI wheel set (repeatable), e.g. win_amd64=dist/win",
    )
    p.add_argument("--sha256sums", help="a SHA256SUMS file that must cover every file")
    p.add_argument("--summary")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("notes", help="print the GitHub release notes")
    p.add_argument("--version", required=True)
    p.add_argument("--build-tag", required=True)
    p.add_argument(
        "--changes",
        help="a file holding the tag's CHANGELOG.md section (scripts/release_notes.py)",
    )
    p.set_defaults(func=cmd_notes)

    p = sub.add_parser("pyproject-version", help="print pyproject.toml's version")
    p.add_argument("path")
    p.set_defaults(func=lambda a: print(read_pyproject_version(Path(a.path))) or 0)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
