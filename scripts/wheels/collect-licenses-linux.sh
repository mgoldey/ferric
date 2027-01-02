#!/usr/bin/env bash
# Collect the licence texts of the libraries the Linux wheels compile in or
# bundle, for scripts/wheels/add_licenses.py (wheels.yml, build-wheels).
#
#   collect-licenses-linux.sh <out-dir> <variant> [<libint-licenses-dir>]
#
# variant pypi:    libint2 texts from ferric's small 2.7.2 export (the
#                  tarball the static libint2 was built from).
# variant largeam: libint2-LICENSE.txt and libint2-COPYING.LESSER.txt from
#                  <libint-licenses-dir> (conda-forge's 2.13.1 package, the
#                  fetch-libint-large job's artifact); the GPL text that the
#                  LGPL refers to (libint2-COPYING.txt) still comes from the
#                  export, which ships it and conda's package does not.
#
# Every source is the one the native deps were built from, at the same pin
# (wheels.yml env: LIBINT_URL, LIBINT_SHA256, LIBINT_VERSION, LIBXC_VERSION,
# LIBXC_SHA256, OPENBLAS_VERSION, EIGEN_VERSION). libecpint and Faddeeva come
# from this repository, as in wheels-macwin.yml. auditwheel also bundles
# libgfortran and libquadmath into the Linux wheels, so the GCC runtime texts
# (GPL-3.0 with the GCC Runtime Library Exception; libquadmath LGPL-2.1) are
# added too, from the GCC sources.
#
# Writes only into <out-dir>; downloads go to a temporary directory that is
# removed on exit.
set -euo pipefail

OUT="$1"
VARIANT="$2"
LIBINT_LIC_DIR="${3:-}"
: "${LIBINT_URL:?}" "${LIBINT_SHA256:?}" "${LIBINT_VERSION:?}"
: "${LIBXC_VERSION:?}" "${LIBXC_SHA256:?}" "${OPENBLAS_VERSION:?}" "${EIGEN_VERSION:?}"
GCC_LICENSE_REF="${GCC_LICENSE_REF:-releases/gcc-12.2.0}"

case "$VARIANT" in
  pypi) ;;
  largeam) [ -n "$LIBINT_LIC_DIR" ] || { echo "largeam needs <libint-licenses-dir>" >&2; exit 2; } ;;
  *) echo "unknown variant: $VARIANT" >&2; exit 2 ;;
esac

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"

fetch() { curl -sSfL --retry 3 -o "$1" "$2"; }

# --- libint2 ---
fetch "$WORK/libint.tgz" "$LIBINT_URL"
echo "$LIBINT_SHA256  $WORK/libint.tgz" | sha256sum -c - >/dev/null
for f in LICENSE COPYING COPYING.LESSER; do
  tar -xzf "$WORK/libint.tgz" -C "$WORK" "libint-${LIBINT_VERSION}/$f"
done
rm -f "$WORK/libint.tgz"
cp "$WORK/libint-${LIBINT_VERSION}/COPYING" "$OUT/libint2-COPYING.txt"
if [ "$VARIANT" = pypi ]; then
  cp "$WORK/libint-${LIBINT_VERSION}/LICENSE" "$OUT/libint2-LICENSE.txt"
  cp "$WORK/libint-${LIBINT_VERSION}/COPYING.LESSER" "$OUT/libint2-COPYING.LESSER.txt"
else
  cp "$LIBINT_LIC_DIR/libint2-LICENSE.txt" "$LIBINT_LIC_DIR/libint2-COPYING.LESSER.txt" "$OUT/"
fi

# --- libxc ---
fetch "$WORK/libxc.tgz" "https://gitlab.com/libxc/libxc/-/archive/${LIBXC_VERSION}/libxc-${LIBXC_VERSION}.tar.gz"
echo "$LIBXC_SHA256  $WORK/libxc.tgz" | sha256sum -c - >/dev/null
tar -xzf "$WORK/libxc.tgz" -C "$WORK" "libxc-${LIBXC_VERSION}/COPYING"
cp "$WORK/libxc-${LIBXC_VERSION}/COPYING" "$OUT/libxc-COPYING.txt"

# --- OpenBLAS ---
fetch "$WORK/openblas.tgz" "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/OpenBLAS-${OPENBLAS_VERSION}.tar.gz"
tar -xzf "$WORK/openblas.tgz" -C "$WORK" "OpenBLAS-${OPENBLAS_VERSION}/LICENSE"
cp "$WORK/OpenBLAS-${OPENBLAS_VERSION}/LICENSE" "$OUT/OpenBLAS-LICENSE.txt"

# --- Eigen (headers compiled into the shim) ---
fetch "$OUT/eigen-COPYING.MPL2.txt" "https://gitlab.com/libeigen/eigen/-/raw/${EIGEN_VERSION}/COPYING.MPL2"

# --- libecpint and Faddeeva (vendored) ---
cp "$REPO/crates/ferric-integrals/shim/libecpint/LICENSE" "$OUT/libecpint-LICENSE.txt"
head -23 "$REPO/crates/ferric-integrals/shim/libecpint/external/Faddeeva/Faddeeva.cpp" \
  > "$OUT/Faddeeva-LICENSE.txt"

# --- Basis Set Exchange (bundled basis set data) ---
cp "$REPO/crates/ferric-core/basis-set-exchange-LICENSE.txt" "$OUT/"

# --- GCC runtime (libgfortran, libquadmath, bundled by auditwheel) ---
gcc_raw="https://raw.githubusercontent.com/gcc-mirror/gcc/${GCC_LICENSE_REF}"
fetch "$OUT/gcc-COPYING3.txt" "$gcc_raw/COPYING3"
fetch "$OUT/gcc-COPYING.RUNTIME.txt" "$gcc_raw/COPYING.RUNTIME"
fetch "$OUT/libquadmath-COPYING.LIB.txt" "$gcc_raw/libquadmath/COPYING.LIB"

# Each text must be the licence it claims to be.
check() { grep -q "$2" "$OUT/$1" || { echo "::error::$1 does not contain: $2" >&2; exit 1; }; }
check libint2-LICENSE.txt "Libint"
check libint2-COPYING.txt "GNU GENERAL PUBLIC LICENSE"
check libint2-COPYING.LESSER.txt "GNU LESSER GENERAL PUBLIC LICENSE"
check libxc-COPYING.txt "Mozilla Public License"
check OpenBLAS-LICENSE.txt "Redistribution and use in source and binary forms"
check eigen-COPYING.MPL2.txt "Mozilla Public License"
check libecpint-LICENSE.txt "Permission is hereby granted"
check Faddeeva-LICENSE.txt "Permission is hereby granted"
check basis-set-exchange-LICENSE.txt "Redistribution and use in source and binary forms"
check gcc-COPYING3.txt "GNU GENERAL PUBLIC LICENSE"
check gcc-COPYING.RUNTIME.txt "GCC RUNTIME LIBRARY EXCEPTION"
check libquadmath-COPYING.LIB.txt "GNU LESSER GENERAL PUBLIC LICENSE"
ls -l "$OUT"
