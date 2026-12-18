#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
export ENVSH=env_main.sh
./batch.sh alkane_8 results_C8_cosx.jsonl "--lr anch --cheap cosx:10:26:d" "--sr ace --lr anch --cheap cosx:10:26:d" > log_C8_cosx3.txt 2>&1
./batch.sh dimer:alkane_8:50 results_dimerC8_cosx.jsonl "--lr anch --cheap cosx:10:26:d" "--lr anch --cheap cosx:10:14:d" "--sr ace --lr anch --cheap cosx:10:26:d" > log_dimerC8_cosx.txt 2>&1
./batch.sh alkane_64 results_C64_cosx.jsonl "--lr anch --cheap cosx:10:14:d" > log_C64_cosx2.txt 2>&1
