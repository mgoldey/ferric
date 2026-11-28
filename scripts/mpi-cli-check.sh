#!/usr/bin/env bash
# mpi-cli-check.sh: the `ferric` CLI under mpirun, end to end.
#
#   scripts/mpi-cli-check.sh FERRIC_BIN OUT_DIR [NP ...]
#
# FERRIC_BIN is a `ferric` binary built with MPI (`cargo build --workspace
# --features mpi`, or `-p ferric-cli --features ferric-gw/mpi`). OUT_DIR is
# created and holds the inputs, logs and run logs, so a failure can be read
# afterwards. NP defaults to `1 2 3`.
#
# For each rank count it runs a water/STO-3G RHF energy and requires:
#   1. mpirun exits 0;
#   2. the combined stdout of all ranks holds exactly one result block
#      (one `certificate` line);
#   3. the JSON run log is valid JSONL written once: exactly one `run_start`
#      and one `run_end` record, and `seq` runs 0, 1, 2, ... with no gap or
#      repeat (two ranks writing one file break both).
# Then an input with an unknown basis name, at 2 ranks, must exit non-zero
# within FAIL_SECS seconds (default 60) and not by being killed at that
# timeout: an error must end the whole job, not leave a rank waiting.
#
# Env: MPIRUN (default `mpirun`), MPIRUN_ARGS (default `--oversubscribe`),
# RUN_SECS (default 300, the bound on one successful run), FAIL_SECS.
# Exit status: 0 when every check passes, 1 at the first failure (its logs are
# printed), 2 on a usage error.
set -uo pipefail

usage() { sed -n '2,24p' "$0" >&2; exit 2; }
[ $# -ge 2 ] || usage
BIN=$1
OUT=$2
shift 2
NPS=("$@")
[ ${#NPS[@]} -gt 0 ] || NPS=(1 2 3)
[ -x "$BIN" ] || { echo "mpi-cli-check: $BIN is not an executable" >&2; exit 2; }

MPIRUN=${MPIRUN:-mpirun}
read -r -a MPI_ARGS <<< "${MPIRUN_ARGS:---oversubscribe}"
RUN_SECS=${RUN_SECS:-300}
FAIL_SECS=${FAIL_SECS:-60}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WATER=$ROOT/testdata/molecules/water.xyz

SHOW=()
mkdir -p "$OUT" || exit 2
OUT=$(cd "$OUT" && pwd)

fail() {
  echo "::error::mpi-cli-check: $*"
  for f in "${SHOW[@]}"; do
    [ -f "$f" ] && { echo "----- $f"; sed -n '1,80p' "$f"; }
  done
  exit 1
}

write_input() { # $1 = path, $2 = basis name
  cat > "$1" <<EOF
[molecule]
xyz = "$WATER"

[basis]
name = "$2"

[method]
kind = "rhf"

[scf]
energy_conv = 1e-8
density_conv = 1e-7
EOF
}

# The run log: valid JSONL, one run_start, one run_end, seq exactly 0..n-1.
check_runlog() { # $1 = path; prints a one-line verdict, exit 0 when sound
  python3 - "$1" <<'EOF'
import json, sys
path = sys.argv[1]
recs = []
with open(path, encoding="utf-8") as fh:
    for n, line in enumerate(fh, 1):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"line {n} is not JSON ({e}): {line[:120]!r}")
            sys.exit(1)
kinds = [r.get("record") for r in recs]
seqs = [r.get("seq") for r in recs]
starts, ends = kinds.count("run_start"), kinds.count("run_end")
if (starts, ends) != (1, 1):
    print(f"{starts} run_start and {ends} run_end records (want 1 and 1)")
    sys.exit(1)
if seqs != list(range(len(recs))):
    print(f"seq is not 0..{len(recs) - 1}: {seqs[:20]}")
    sys.exit(1)
print(f"{len(recs)} records, seq 0..{len(recs) - 1}, one run_start, one run_end")
EOF
}

for np in "${NPS[@]}"; do
  d=$OUT/np$np
  rm -rf "$d"
  mkdir -p "$d"
  write_input "$d/water.toml" sto-3g
  SHOW=("$d/stdout" "$d/stderr")
  echo "=== np $np: water/STO-3G RHF"
  t0=$(date +%s.%N)
  timeout "$RUN_SECS" "$MPIRUN" -np "$np" "${MPI_ARGS[@]}" "$BIN" "$d/water.toml" \
    > "$d/stdout" 2> "$d/stderr"
  rc=$?
  t1=$(date +%s.%N)
  wall=$(python3 -c "print(f'{$t1 - $t0:.1f}')")
  blocks=$(grep -c '^certificate$' "$d/stdout")
  echo "-- exit $rc, ${wall} s, $blocks result block(s) on stdout"
  [ "$rc" -eq 0 ] || fail "np $np: mpirun exited $rc for a successful run (want 0)"
  [ "$blocks" -eq 1 ] || fail "np $np: $blocks result blocks on stdout (want exactly 1)"
  log=$d/water.ferric.jsonl
  [ -s "$log" ] || fail "np $np: no run log at $log"
  SHOW+=("$log")
  verdict=$(check_runlog "$log") || fail "np $np: run log $log: $verdict"
  echo "-- run log: $verdict"
done

d=$OUT/fail
rm -rf "$d"
mkdir -p "$d"
write_input "$d/bad.toml" no-such-basis
SHOW=("$d/stdout" "$d/stderr")
echo "=== np 2: unknown basis name (must fail, promptly)"
t0=$(date +%s.%N)
timeout "$FAIL_SECS" "$MPIRUN" -np 2 "${MPI_ARGS[@]}" "$BIN" "$d/bad.toml" \
  > "$d/stdout" 2> "$d/stderr"
rc=$?
t1=$(date +%s.%N)
wall=$(python3 -c "print(f'{$t1 - $t0:.1f}')")
echo "-- exit $rc, ${wall} s"
[ "$rc" -ne 124 ] || fail "np 2: the failing run was still alive after ${FAIL_SECS} s"
[ "$rc" -ne 0 ] || fail "np 2: a failing input exited 0"
grep -q 'no-such-basis' "$d/stderr" || fail "np 2: the error does not name the bad basis on stderr"

echo "mpi-cli-check: OK (np ${NPS[*]}; failing input exit $rc in ${wall} s)"
