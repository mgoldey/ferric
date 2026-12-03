#!/bin/bash
cd "$(dirname "$0")"
source /home/user/ferric-ml/env.sh
until [ -f cache/oracle_n2_2.20.npz ]; do sleep 5; done
sleep 3
kill $(pgrep -f "python3 run_study.py n2_2.20" | head -n1) 2>/dev/null
sleep 2
exec $PY run_study.py n2_2.20 > logs/n2_2.20b.log 2>&1
