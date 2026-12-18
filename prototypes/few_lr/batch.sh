#!/bin/bash
# usage: batch.sh MOL OUT  -- the standard set of schedules, one process at a time
. ./${ENVSH:-env.sh}
M=$1; O=$2; shift 2
CFGS=("--tight 1e-9" "--lr anch --cheap dfk:-1" "--lr anch --cheap dfk:-2" "--sr ace --lr exact"
      "--sr ace --lr anch --cheap dfk:-1" "--sr ace --lr anch --cheap dfk:-2" "--lr ace --k-lr 3")
[ $# -gt 0 ] && CFGS=("$@")
for cfg in "${CFGS[@]}"; do
  echo "=== $cfg"; $PY few_lr.py $M $cfg --out $O 2>&1 | grep --line-buffered -v '^{'
done
echo DONE $M
