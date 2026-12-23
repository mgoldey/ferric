#!/usr/bin/env bash
# Regenerate scripts/ci-shard-weights.tsv from the test-shard logs of one or
# more GREEN ci.yml runs (#525).
#
#   scripts/ci-shard-weights.sh <run-id>... [out.tsv]
#   scripts/ci-shard-weights.sh --logs <dir> [out.tsv]
#
# Give it three or more recent runs: one test's time varies 1.5-1.8x between
# runs. `--logs` reads saved logs named `<run-id>.<job-id>.log` instead of
# fetching them.
#
# The weights come from nextest's per-test durations, read from lines such as
#
#   PASS [  12.345s] (  17/1160) ferric-scf::dft_pbe pbe_water_energy
#
# (every status word is counted -- a retried test's attempts all cost shard
# time). A test's time is its mean over the runs that RAN it, and a binary's
# weight is the sum over its tests. Averaging whole binaries instead would
# halve the weight of one whose tiered tests ran in half the runs, because the
# tiered set depends on the change. Output: one `binary_id<TAB>seconds` line
# per binary, sorted by binary id, seconds to 0.001 s.
#
# scripts/ci-shard-plan.sh `assign` uses these to balance the per-shard
# archives, and warns when many binaries have no weight: regenerate then. Stale
# weights only worsen the balance; they never lose a test,
# because a binary missing from the file is still assigned (at a default
# weight) and build-tests' exactly-once guard checks the union.
#
# Needs: gh (authenticated, actions:read on the repo; not for --logs), python3.
set -euo pipefail

usage() {
  echo "usage: $0 <run-id>... [out.tsv] | --logs <dir> [out.tsv]" >&2
  exit 2
}

OUT=$(dirname "$0")/ci-shard-weights.tsv
REPO=${GITHUB_REPOSITORY:-mgoldey/ferric}

if [ "${1:-}" = --logs ]; then
  [ "$#" -ge 2 ] && [ "$#" -le 3 ] || usage
  LOGS=$2
  OUT=${3:-$OUT}
else
  RUNS=()
  while [ "$#" -gt 0 ] && [[ $1 =~ ^[0-9]+$ ]]; do
    RUNS+=("$1")
    shift
  done
  [ "${#RUNS[@]}" -gt 0 ] && [ "$#" -le 1 ] || usage
  OUT=${1:-$OUT}
  LOGS=$(mktemp -d)
  trap 'rm -rf "$LOGS"' EXIT
  for run in "${RUNS[@]}"; do
    # Assigned on its own line so a failing gh (unknown run, no auth) trips set -e.
    JOB_LINES=$(gh api --paginate "repos/$REPO/actions/runs/$run/jobs?per_page=100" \
      --jq '.jobs[] | select(.name | startswith("test-shard (")) | "\(.id) \(.conclusion)"')
    mapfile -t JOBS < <(printf '%s\n' "$JOB_LINES" | sed '/^$/d')
    if [ "${#JOBS[@]}" -eq 0 ]; then
      echo "run $run has no test-shard jobs" >&2
      exit 1
    fi
    for j in "${JOBS[@]}"; do
      read -r id conclusion <<<"$j"
      if [ "$conclusion" != success ]; then
        echo "test-shard job $id of run $run concluded '$conclusion': use a green run" >&2
        exit 1
      fi
      gh api --allow-escape-sequences "repos/$REPO/actions/jobs/$id/logs" >"$LOGS/$run.$id.log"
    done
    echo "read ${#JOBS[@]} test-shard logs from run $run" >&2
  done
fi

python3 - "$OUT" "$LOGS"/*.log <<'PY'
import os
import re
import sys
from collections import defaultdict

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# `<STATUS> [ 1.234s] (  n/N) <binary_id> <test name>`. The parenthesised
# counter is absent in some nextest output modes, and is NOT always `n/N`: a
# failed retry attempt prints `TRY 1 FAIL [ 0.306s] (───) <id> <test>`. So
# the counter is any `(...)`, and the id may not start with `(`, so an
# unforeseen counter form can never be booked as a binary id.
LINE = re.compile(
    r"\b[A-Z][A-Z0-9 /]*\[\s*([0-9]+(?:\.[0-9]+)?)s\]\s+(?:\([^)]*\)\s+)?([^\s(]\S*)\s+(\S+)"
)

# nextest's closing summary (after `Summary [...]`) REPEATS result lines it
# already printed during the run -- `FLAKY 2/2 [ 1.234s] <id> <test>` for a
# pass-on-retry, FAIL lines for failures -- so counting them would add those
# tests twice. Lines are read only between `Starting N tests` and `Summary [`.
STARTING = re.compile(r"\bStarting \d+ tests? across ")
SUMMARY = re.compile(r"\bSummary \[")

out, logs = sys.argv[1], sys.argv[2:]
# {(binary id, test): {run id: seconds}}
times = defaultdict(lambda: defaultdict(float))
lines = 0
for path in logs:
    run = os.path.basename(path).split(".")[0]
    in_run = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            text = ANSI.sub("", raw)
            if STARTING.search(text):
                in_run = True
                continue
            if SUMMARY.search(text):
                in_run = False
                continue
            if not in_run:
                continue
            m = LINE.search(text)
            if m:
                times[m.group(2), m.group(3)][run] += float(m.group(1))
                lines += 1
if not times:
    sys.exit("no nextest result lines found in the logs")
weights = defaultdict(float)
for (binary_id, _), by_run in times.items():
    weights[binary_id] += sum(by_run.values()) / len(by_run)
with open(out, "w", encoding="utf-8") as fh:
    for binary_id in sorted(weights):
        fh.write(f"{binary_id}\t{weights[binary_id]:.3f}\n")
total = sum(weights.values())
print(
    f"{lines} result lines, {len(weights)} binaries, {total:.0f} s total, "
    f"{len({os.path.basename(p).split('.')[0] for p in logs})} run(s) -> {out}",
    file=sys.stderr,
)
PY
