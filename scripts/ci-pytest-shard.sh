#!/usr/bin/env bash
# Run one shard of the Python binding suite against an installed wheel.
#
#   VPY=/path/to/venv/python scripts/ci-pytest-shard.sh SHARD OF LABEL
#
# ci.yml (Linux) and platform-tests.yml (macOS, Windows) both run the suite
# through this file, so no system can drift to another selection of tests.
# Leaves shard-files.txt, pytest.log and pytest-junit.xml in the current
# directory. bash 3.2 (macOS) must be able to run it.
set -uo pipefail
SHARD=(--shard "$1" --of "$2")
LABEL=$3

"$VPY" scripts/ci_pytest_shards.py files "${SHARD[@]}" --out shard-files.txt || exit 1
# Tests that shell out to the `ferric` console script find the venv's.
PATH="$(dirname "$VPY"):$PATH"
export PATH
# The checkout holds the terfc tables: a test that misses them must not skip.
export FERRIC_REQUIRE_TERF_TABLES=1
# shellcheck source=scripts/ci-blas-coretype.sh
source "$(dirname "${BASH_SOURCE[0]}")/ci-blas-coretype.sh" "$VPY" || exit 1

# A crash or a changed result has to be traced to package versions.
"$VPY" -V
"$VPY" -m pip freeze
"$VPY" -c "import numpy; numpy.show_config()"
# conftest.py keeps the name of the running test here. pytest itself prints the
# Python stack of every thread when a signal kills it, but not the parameters.
export FERRIC_LAST_TEST_FILE="$PWD/last-test.txt"
rm -f pytest-junit.xml "$FERRIC_LAST_TEST_FILE"
ulimit -c unlimited 2>/dev/null || true

"$VPY" -m pytest @shard-files.txt -q -rfEs -p no:cacheprovider --durations=25 \
  --junitxml=pytest-junit.xml 2>&1 | tee pytest.log
rc=${PIPESTATUS[0]}
died=""
if [ ! -f pytest-junit.xml ]; then
  died="pytest died (exit $rc) in $(cat "$FERRIC_LAST_TEST_FILE" 2>/dev/null || echo "no test")"
  echo "$died"
  # The C stack of every thread, where the job set kernel.core_pattern to put
  # the core here. The newest: tests that kill a child leave cores too. GitHub's
  # Ubuntu image has no gdb, and only a crash is worth its installation.
  # shellcheck disable=SC2012  # core.PID needs no find
  core=$(ls -t core.* 2>/dev/null | head -1)
  if [ -n "$core" ] && [ -n "${GITHUB_ACTIONS:-}" ] && ! command -v gdb >/dev/null; then
    { sudo apt-get update -qq && sudo apt-get install -y -qq gdb; } >/dev/null
  fi
  if [ -n "$core" ] && command -v gdb >/dev/null; then
    # gdb needs the real executable to unwind. faulthandler raises the signal
    # again from its handler: the code that faulted is the handler's caller.
    faulted='f = gdb.newest_frame()
while f.type() != gdb.SIGTRAMP_FRAME: f = f.older()
f.older().select()'
    gdb -batch -ex "info sharedlibrary" -ex "thread apply all backtrace 40" \
      -ex "python $faulted" -ex "frame" -ex "x/i \$pc" -ex "info registers" \
      "$("$VPY" -c "import os, sys; print(os.path.realpath(sys.executable))")" \
      "$core" 2>&1 | tee gdb.log
  else
    echo "no C backtrace: core '${core:-none}', gdb '$(command -v gdb || echo none)'"
  fi
fi
{
  echo "### pytest ($LABEL, shard $1/$2)"
  echo "$died"
  grep -aE "^(SKIPPED|FAILED|ERROR)|passed|failed" pytest.log | tail -80
} >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
"$VPY" scripts/ci_pytest_shards.py verify pytest-junit.xml "${SHARD[@]}" || exit 1
exit "$rc"
