#!/bin/bash
# second half of the C20 chain (after the minao "C noverify" run finishes)
cd /home/user/ferric/prototypes/few_builds
. ./env.sh
while pgrep -f "tag _minaoC" > /dev/null; do sleep 20; done
$PY experiment.py 20 8 --lr-trim --no-diag --guesses stitchF --schedules "C noverify" --tag _stFC > log_C20_stFC.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --guesses stitchD --schedules X --tag _stDX > log_C20_stDX.txt 2>&1
echo CHAIN DONE > log_C20_done.txt
