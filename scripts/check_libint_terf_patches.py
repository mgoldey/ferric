#!/usr/bin/env python3
"""Check ferric's four libint 2.7.2 terf patches against a libint source tree.

    python3 scripts/check_libint_terf_patches.py <libint-2.7.2 tree or install prefix>

The argument is a directory that holds `include/libint2/{boys,boys_fwd,engine,engine.impl}.h`
(a stock libint 2.7.2 source tree or an unpatched install prefix). Nothing in it is modified:
the script checks the sha256 of each committed patch, the sha256 of each stock header,
runs `patch --dry-run`, then applies each patch to a copy in a temporary directory and
checks the sha256 of the result. Exit status 0 only if every check passes.
Order of application does not matter (each patch touches its own file).
See crates/ferric-integrals/shim/libint2_overrides/2.7.2/TERF_PATCHES.md.
"""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PATCH_DIR = (
    Path(__file__).resolve().parent.parent
    / "crates/ferric-integrals/shim/libint2_overrides/2.7.2"
)

# header, patch sha256, stock header sha256, patched header sha256
ENTRIES = [
    (
        "boys_fwd.h",
        "edd0891d88927640781d8f20f7a45adb58c5f06fc6e42cc78509905302df655d",  # pragma: allowlist secret
        "0e5b0efff5886de9d3a335094449f2be07900e78b9c6808161b8097593bc9ac3",  # pragma: allowlist secret
        "3038faa49cbfbd8989da854d292000623c0cb75cdce3d1be7746e0280b6ab71e",  # pragma: allowlist secret
    ),
    (
        "boys.h",
        "551cbf66892cacdea0ad22a0e3f15e447a5bccca521885af413eb6d7790caabf",  # pragma: allowlist secret
        "880592b9026352c871c96877a43788edd22edb0b1057ab5a73657c40b3a61505",  # pragma: allowlist secret
        "fd1748b349c1d3b41924d11f5c85cdcf6c6bba2c004881645bb138a463e0dafd",  # pragma: allowlist secret
    ),
    (
        "engine.h",
        "7ac857d926386d64dc5434e2a2a83452c01edb283b0c8428c145c3ff7a631e35",  # pragma: allowlist secret
        "ea8739246b35bedf1aea4f8856f4b3fa83565e5726bd1ed5a21ae7603309299d",  # pragma: allowlist secret
        "9b5ef194a4a0ac4bc3ab4f657787eede3ac72f2828fad84804d9182ffb61b52b",  # pragma: allowlist secret
    ),
    (
        "engine.impl.h",
        "26b6211949bcdc7541c81ccc6e26b8b4a081b980a795b4cb8556689242647007",  # pragma: allowlist secret
        "00a6a4646fd7faf32e49dfad6b9f0020b26d6ca4fd1468db592f440e66ab7fff",  # pragma: allowlist secret
        "d5b11e8f93490ab5661acb72ba9822d7e0bfdf76bf3f3cf8da0069cc1549c1cc",  # pragma: allowlist secret
    ),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 2 or shutil.which("patch") is None:
        sys.exit(__doc__ + "\n(needs GNU patch on PATH)")
    root = Path(sys.argv[1]) / "include" / "libint2"
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, want_patch, want_stock, want_out in ENTRIES:
            patch = PATCH_DIR / f"libint2-terf-{name}.patch"
            src = root / name
            steps = []
            steps.append(("patch sha256", sha(patch) == want_patch))
            if not src.is_file():
                steps.append(("stock header present", False))
            else:
                steps.append(("stock header sha256", sha(src) == want_stock))
                dry = subprocess.run(
                    ["patch", "--dry-run", "-s", str(src), str(patch)],
                    capture_output=True,
                    text=True,
                )
                steps.append(("patch --dry-run", dry.returncode == 0))
                out = Path(tmp) / name
                run = subprocess.run(
                    ["patch", "-s", "-o", str(out), str(src), str(patch)],
                    capture_output=True,
                    text=True,
                )
                steps.append(
                    ("patched sha256", run.returncode == 0 and sha(out) == want_out)
                )
            for what, ok in steps:
                print(f"{'ok  ' if ok else 'FAIL'} {name}: {what}")
                bad += not ok
    print("all terf patches verified" if not bad else f"{bad} check(s) failed")
    sys.exit(1 if bad else 0)


main()
