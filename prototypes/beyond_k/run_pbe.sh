#!/bin/bash
# PBE = the SCF with exchange removed: RI-J + XC + diag + DIIS + guess, ferric's own phase table.
. /home/user/ferric/prototypes/beyond_k/env.sh
cd /home/user/ferric/prototypes/beyond_k
for n in "$@"; do
  FERRIC_TIMING=1 FERRIC_OOC_TRACE=1 $PY rundft.py $n PBE ${BUDGET:-2.5} > logs/pbe_c$n.log 2>&1
done
