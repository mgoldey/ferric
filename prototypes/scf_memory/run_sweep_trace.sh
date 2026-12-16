#!/usr/bin/env bash
# usage: run_sweep.sh VARIANT "N..." "BUDGET..."   (BUDGET 'auto' = no memory_budget_gb)
# Appends SUMMARY lines to sweep.jsonl, traces to traces/.
set -u
cd "$(dirname "$0")"
export FERRIC_OOC_TRACE=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/fer_aux
PY=/home/user/ferric/.venv/bin/python
v=$1
for n in $2; do
  for b in $3; do
    tag="c${n}_${v}_${b}"
    barg=(); [ "$b" != auto ] && barg=(--budget "$b")
    $PY memprobe.py "$n" --variant "$v" "${barg[@]}" --out "traces/$tag.json" \
      > "logs/$tag.log" 2>&1
    grep '^SUMMARY' "logs/$tag.log" | sed 's/^SUMMARY //' >> sweep.jsonl
  done
done
