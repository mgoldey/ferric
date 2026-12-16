#!/bin/bash
# Final timing pass, one thread, run back to back (see README "Timing").
cd "$(dirname "$0")" && source env.sh
for n in 8 12 20; do
  $PY local_k.py $n --exact --global --eig --tc 1e-6 --tm 1e-5 1e-4 --fit pair lmo --repeat 2 \
    --json time_C$n.json > time_C$n.log 2>&1
done
$PY local_k.py 40 --exact --eig --tc 1e-6 --tm 1e-5 1e-4 --fit pair lmo --repeat 2 \
  --json time_C40.json > time_C40.log 2>&1
for n in 40 64; do
  $PY local_k.py $n --proj --exact --tc 1e-6 --tm 1e-4 --fit pair lmo --repeat 2 \
    --json time_proj_C$n.json > time_proj_C$n.log 2>&1
done
