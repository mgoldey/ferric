#!/usr/bin/env bash
# Type-check the workspace for macOS arm64 and Windows x86_64, on Linux.
#
#   scripts/check-other-platforms.sh [extra cargo arguments]
#
# Catches Rust that compiles only on Linux: std::os::unix, a unix-only crate
# such as libc, a missing cfg branch, in tests and examples too. `cargo check`
# never links, so it needs no cross compiler, no Windows SDK and no libint2:
# FERRIC_CHECK_WITHOUT_CXX makes ferric-integrals' build script skip its C++.
#
# NOT covered: the C++ shims and libecpint under clang-cl or Apple's libc++,
# linking, run-time behaviour, and ferric-xtb (links a system library).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export FERRIC_CHECK_WITHOUT_CXX=1
# ferric-python: pyo3 cannot ask a foreign Python for its ABI; with abi3 it
# need not.
export PYO3_NO_PYTHON=1
for target in x86_64-pc-windows-msvc aarch64-apple-darwin; do
  echo "--- $target"
  cargo check --workspace --exclude ferric-xtb --all-targets --locked \
    --features ferric-python/abi3 --target "$target" "$@"
done
