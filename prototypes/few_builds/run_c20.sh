#!/bin/bash
# C20 chain, sequential (memory), template C8, LR fit trimmed (exponent<=1) in EVERY run.
cd /home/user/ferric/prototypes/few_builds
. ./env.sh
C="--lr-trim"
$PY experiment.py 20 8 $C --start /home/user/ferric/prototypes/pao_df/.lr_aux_cache/D_C20.npy --schedules --tag _diag > log_C20_diag.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses minao --schedules X --tag _minaoX > log_C20_minaoX.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses minao --schedules "L4>V" --tag _minaoL4 > log_C20_minaoL4.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses stitchF --schedules X --tag _stFX > log_C20_stFX.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses stitchF --schedules "L4>V" --tag _stFL4 > log_C20_stFL4.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses minao --schedules "C noverify" --tag _minaoC > log_C20_minaoC.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses stitchD --schedules X --tag _stDX > log_C20_stDX.txt 2>&1
$PY experiment.py 20 8 $C --no-diag --guesses minao --schedules "A>V" --tag _minaoA > log_C20_minaoA.txt 2>&1
echo CHAIN DONE > log_C20_done.txt
