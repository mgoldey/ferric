#!/usr/bin/env bash
# Install the apt packages a Linux CI job needs, on a GitHub ubuntu runner.
#
#   scripts/ci-apt-install.sh [extra-package...]
#
# Every ci.yml job builds or links the same native stack, so the common list
# lives here; a job names only what it needs beyond it.
#
# WHY THE RETRIES. The runner's default mirror (azure.archive.ubuntu.com)
# sometimes serves at 10-100 kB/s: run 51093406809's shard 5 took 33 min to
# fetch 29 MB at 17 kB/s, against ~2 s when healthy (14 of 169 steps took over
# 3 min). Data keeps arriving, so apt's own timeout never fires. Each attempt
# therefore has a wall-clock limit, and the later ones use archive.ubuntu.com.
# apt keeps partial files, so an attempt resumes the one before. Only the
# DOWNLOAD is ever killed: unpacking runs once, from the cache, with no limit.
#
# Env: CI_APT_LIMITS_S  seconds allowed per attempt (default "120 120 900").
#      CI_APT_ETC       apt configuration directory (default /etc/apt; the tests set it).
set -euo pipefail

PACKAGES=(
  build-essential cmake g++ gfortran
  libeigen3-dev libopenblas-dev liblapack-dev pkg-config
  libboost-dev patchelf zstd
  "$@"
)
# libboost-dev: libint2's engine.impl.h includes <boost/preprocessor.hpp>, and
# some jobs delete the image's own copy (/usr/local/share/boost). It owns
# /usr/include/boost, which the compiler searches by default.
read -r -a LIMITS <<<"${CI_APT_LIMITS_S:-120 120 900}"

# Every job that builds or tests runs this script, so all of them say which CPU
# their times were measured on.
bash "$(dirname "${BASH_SOURCE[0]}")/ci-cpu-model.sh"

ETC="${CI_APT_ETC:-/etc/apt}"
SOURCES=()
for p in "$ETC/sources.list" "$ETC/sources.list.d"; do
  if [ -e "$p" ]; then SOURCES+=("$p"); fi
done

# The files under the given paths that contain a string. None is not an error
# (grep's status 1, which would end the script under pipefail); an unreadable
# file still is.
files_with() {
  local rc=0
  sudo grep -rlF -- "$@" || rc=$?
  [ "$rc" -le 1 ]
}

# The runner image ships third-party apt sources that ferric does not need.
# When one serves a stale index, `apt-get update` exits 100 (runs 34384861042,
# 34385792258: dl.google.com/linux/chrome-stable, Hash Sum mismatch). Match on
# CONTENT, not filename: the image defines that repo in more than one file.
files_with 'dl.google.com' "${SOURCES[@]}" | xargs -r sudo rm -fv
echo "--- remaining apt sources ---"
grep -rhE '^[^#]' "${SOURCES[@]}" 2>/dev/null || true

APT=(apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30)

# `timeout` runs under sudo so that it can signal apt, which runs as root.
fetch() {
  sudo timeout --kill-after=10 "$1" "${APT[@]}" update \
    && sudo timeout --kill-after=10 "$1" "${APT[@]}" install -y --no-install-recommends \
      --download-only "${PACKAGES[@]}"
}

fetched=0
for i in "${!LIMITS[@]}"; do
  if fetch "${LIMITS[$i]}"; then
    fetched=1
    break
  fi
  echo "::warning::apt attempt $((i + 1)) of ${#LIMITS[@]} failed or passed its ${LIMITS[$i]} s limit"
  files_with 'azure.archive.ubuntu.com' "$ETC" \
    | xargs -r sudo sed -i 's|azure\.archive\.ubuntu\.com|archive.ubuntu.com|g'
done
if [ "$fetched" -ne 1 ]; then
  echo "::error::apt could not fetch the packages in ${#LIMITS[@]} attempts"
  exit 1
fi

sudo "${APT[@]}" install -y --no-install-recommends "${PACKAGES[@]}"
