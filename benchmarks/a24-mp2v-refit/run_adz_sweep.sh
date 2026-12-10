#!/usr/bin/env bash
# Finish the Addendum F aDZ sweep (A24, then S22) on any Linux x86_64 box.
#
# Splits the systems still missing from results/<set>_adz.json over parallel
# workers (one harness.py process per shard), then merges the shards back into
# results/<set>_adz.json. Safe to interrupt and rerun: every shard resumes, and
# fragments already in the main file are never recomputed.
#
# Usage (from anywhere inside a checkout of this branch):
#   benchmarks/a24-mp2v-refit/run_adz_sweep.sh [options]
#
# Options:
#   --sets "a24 s22"     sets to run, in order (default: a24 s22)
#   --threads-per N      BLAS/rayon threads per worker (default 4)
#   --workers N          parallel workers (default: nproc / threads-per)
#   --commit             git add/commit/push the merged results after each set
#   --ferric VERSION     ferric wheel to pin (default 0.1.0rc13); results go to
#                        results/<set>_adz_<rcN>.json so versions never mix
#   --arms FILE          arms JSON (default arms_primary.json)
#   --tag NAME           suffix for the results name, e.g. "sharp" ->
#                        results/<set>_adz_<rcN>_sharp.json (needed whenever
#                        --arms is not the primary set, so files never mix)
#   --dry-run            print the plan (remaining systems, shards) and exit
#
# Needs: uv or CPython 3.10-3.13, an AVX2+FMA CPU, network access to PyPI once.
# Outside a checkout: copy harness.py, sets.json, arms_primary.json, bgrid.json
# next to this script and set FERRIC_TERF_TABLE_DIR to a terf-tables directory.
# S22 stays sealed (Addendum F): this script never computes or prints an
# interaction energy, only raw fragment energies and timings.
set -euo pipefail

SETS="a24 s22"; TPER=4; WORKERS=""; COMMIT=0; DRY=0; FERRIC="0.1.0rc13"
ARMS="arms_primary.json"; TAG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sets) SETS="$2"; shift 2 ;;
    --threads-per) TPER="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --commit) COMMIT=1; shift ;;
    --ferric) FERRIC="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --tag) TAG="_$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n 2,24p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
[[ -n "$WORKERS" ]] || WORKERS=$(( $(nproc) / TPER )); (( WORKERS >= 1 )) || WORKERS=1

# --- environment: one pinned wheel per results file ------------------------
VTAG="rc${FERRIC##*rc}"   # 0.1.0rc13 -> rc13 (venv name)
[[ "$ARMS" == "arms_primary.json" || -n "$TAG" ]] || { echo "--arms other than arms_primary.json needs --tag" >&2; exit 2; }
RTAG="${VTAG}${TAG}"      # results name
VENV="$HERE/.venv-sweep-$VTAG"
if [[ ! -x "$VENV/bin/python" ]]; then
  # The wheel exists for CPython 3.10-3.13 only; a newer default python3 would
  # fall back to the sdist, which needs libint2/libxc. Prefer uv with 3.13.
  if command -v uv >/dev/null; then
    uv venv -q --python 3.13 "$VENV"
    uv pip install -q --python "$VENV/bin/python" "ferric==$FERRIC" numpy
  else
    python3 -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 10) <= v <= (3, 13) else "need CPython 3.10-3.13 (or uv) for the ferric wheel")'
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q "ferric==$FERRIC" numpy
  fi
fi
PY="$VENV/bin/python"
"$PY" -c "import ferric, sys; v = ferric.__version__; sys.exit(0 if v == sys.argv[1] else f'ferric {v} != {sys.argv[1]}')" "$FERRIC"
export FERRIC_TERF_TABLE_DIR="${FERRIC_TERF_TABLE_DIR:-$REPO/terf-tables}"
export OPENBLAS_NUM_THREADS="$TPER" RAYON_NUM_THREADS="$TPER" OMP_NUM_THREADS="$TPER"
ARGS=(--basis adz --arms "$ARMS" --bs bgrid.json)
FRAGS=(dimer mA_cp mB_cp mA mB)

mkdir -p results/shards
for SET in $SETS; do
  MAIN="results/${SET}_adz_${RTAG}.json"

  # Systems with any fragment missing from the main file.
  mapfile -t TODO < <("$PY" - "$SET" "$MAIN" <<'EOF'
import json, sys, os
s, main = sys.argv[1], sys.argv[2]
ids = sorted(map(int, json.load(open("sets.json"))[s]["systems"]))
done = json.load(open(main))["fragments"] if os.path.exists(main) else {}
for i in ids:
    if any(f"{s}-{i:02d}|{t}" not in done for t in ("dimer","mA_cp","mB_cp","mA","mB")):
        print(i)
EOF
)
  if (( ${#TODO[@]} == 0 )); then echo "[$SET] complete, nothing to run"; continue; fi

  # Deal systems round-robin so big and small systems spread across shards.
  declare -a SHARD=()
  for k in "${!TODO[@]}"; do
    w=$(( k % WORKERS ))
    SHARD[$w]="${SHARD[$w]:+${SHARD[$w]},}${TODO[$k]}"
  done
  echo "[$SET] ${#TODO[@]} systems left, $WORKERS workers x $TPER threads"
  for w in "${!SHARD[@]}"; do echo "  shard $w: ${SHARD[$w]}"; done
  if (( DRY )); then unset SHARD; continue; fi

  # Run shards in parallel; each writes its own resumable file.
  pids=()
  for w in "${!SHARD[@]}"; do
    "$PY" harness.py --set "$SET" "${ARGS[@]}" --systems "${SHARD[$w]}" \
      --out "results/shards/${SET}_adz_${RTAG}.shard${w}.json" \
      > "results/shards/${SET}_adz_${RTAG}.shard${w}.log" 2>&1 &
    pids+=($!)
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  unset SHARD

  # Merge every shard file for this set into the main file (meta must match).
  "$PY" - "$SET" "$MAIN" "$RTAG" <<'EOF'
import glob, json, os, sys
s, main, vtag = sys.argv[1], sys.argv[2], sys.argv[3]
db = json.load(open(main)) if os.path.exists(main) else None
for f in sorted(glob.glob(f"results/shards/{s}_adz_{vtag}.shard*.json")):
    sh = json.load(open(f))
    if db is None:
        db = {"meta": sh["meta"], "fragments": {}}
    for k in ("set", "basis", "arms", "bs", "nlc", "coulomb_mp2"):
        if sh["meta"][k] != db["meta"][k]:
            sys.exit(f"{f}: meta[{k}] differs from {main}; not merging")
    new = {k: v for k, v in sh["fragments"].items() if k not in db["fragments"]}
    db["fragments"].update(new)
    print(f"merged {len(new)} fragments from {f}")
tmp = main + ".tmp"
json.dump(db, open(tmp, "w"))
os.replace(tmp, main)
print(f"{main}: {len(db['fragments'])} fragments")
EOF

  if (( COMMIT )); then
    git -C "$REPO" add "benchmarks/a24-mp2v-refit/$MAIN"
    git -C "$REPO" diff --cached --quiet || {
      git -C "$REPO" commit -q -m "bench(a24-mp2v-refit): ${SET} aDZ sweep results, ferric ${FERRIC} (raw fragment energies)"
      git -C "$REPO" push -q || echo "push failed; commit is local" >&2
    }
  fi
  if (( fail )); then
    echo "[$SET] a worker failed; see results/shards/${SET}_adz_${RTAG}.shard*.log. Rerun to resume." >&2
    exit 1
  fi
done
echo "SWEEP_DONE"
