#!/bin/bash
. ./env.sh
M=${1:-alkane_8}; O=${2:-results_C8.jsonl}
for cfg in "--lr ace --k-lr 3" "--lr ace --k-lr 50" "--lr anch --cheap dfk:0" "--lr anch --cheap dfk:-1" \
  "--lr anch --cheap dfk:1" "--lr anch --cheap dfk:-2" "--lr anch --cheap dfk:0 --L 1e-3" "--lr anch --cheap dfk:0 --L 1e-2" \
  "--sr ace --lr exact" "--sr ace --lr anch --cheap dfk:0" "--sr ace --lr ace" "--lr anch --cheap dfmo:-1"; do
  echo "=== $cfg"; $PY few_lr.py $M $cfg --out $O 2>&1 | grep -v '^{'
done
echo DONE
