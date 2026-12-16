#!/bin/bash
# COSX-erfc cheap builder: the C8 coarse-grid run, then the C20 chain, one
# process at a time (C20 ~2.3 GB peak). Waits for the earlier C8 jobs.
cd /home/user/ferric/prototypes/few_builds
. ./env_cosx.sh
while pgrep -f "experiment.py 8 6" > /dev/null; do sleep 20; done
$PY experiment.py 8 6 --cheap cosx:20,50,none --guesses minao stitchF --schedules "L4>V" "C>V" "C noverify" --tag _g0 > log_C8_cosx_g0.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:25,110,none --guesses minao stitchF --schedules "L4>V" "C>V" --tag _g1 > log_C20_cosx_g1.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:35,194,sgx --guesses minao --schedules "L4>V" --tag _g2 > log_C20_cosx_g2.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:20,50,none --guesses minao --schedules "L4>V" --tag _g0 > log_C20_cosx_g0.txt 2>&1
echo CHAIN DONE > log_cosx_chain_done.txt
