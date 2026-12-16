#!/bin/bash
# Trimmed C20 chain (the minao L4>V g1 row is in log_C20_cosx_g1.txt; C>V
# dropped at C20 -- C8 shows its pattern). One process at a time (~2.1 GB).
cd /home/user/ferric/prototypes/few_builds
. ./env_cosx.sh
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:25,110,none --guesses stitchF --schedules "L4>V" --tag _g1st > log_C20_cosx_g1st.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:35,194,sgx --guesses minao --schedules "L4>V" --tag _g2 > log_C20_cosx_g2.txt 2>&1
$PY experiment.py 20 8 --lr-trim --no-diag --cheap cosx:20,50,none --guesses minao --schedules "L4>V" --tag _g0 > log_C20_cosx_g0.txt 2>&1
echo CHAIN DONE > log_cosx_chain_done.txt
