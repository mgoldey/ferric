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
"$VPY" -m pytest @shard-files.txt -q -rfEs -p no:cacheprovider --durations=25 \
  --junitxml=pytest-junit.xml 2>&1 | tee pytest.log
rc=${PIPESTATUS[0]}
{
  echo "### pytest ($LABEL, shard $1/$2)"
  grep -aE "^(SKIPPED|FAILED|ERROR)|passed|failed" pytest.log | tail -80
} >> "${GITHUB_STEP_SUMMARY:-/dev/null}"
"$VPY" scripts/ci_pytest_shards.py verify pytest-junit.xml "${SHARD[@]}" || exit 1
exit "$rc"
