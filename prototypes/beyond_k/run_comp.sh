#!/bin/bash
# Fixed-density component sweep; XC AO blocks forced to the recompute tier (budget 0.6 GB)
# so every size runs the same code path (C40+ could not cache them inside 3 GB anyway).
. /home/user/ferric/prototypes/beyond_k/env.sh
cd /home/user/ferric/prototypes/beyond_k
for spec in "$@"; do
  n=${spec%%:*}; d=${spec#*:}
  FERRIC_MEM_BUDGET_GB=0.6 $PY comp.py $n $d 2>>logs/comp.err >> comp.jsonl
done
