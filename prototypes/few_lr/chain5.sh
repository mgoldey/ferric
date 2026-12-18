#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
export ENVSH=env_main.sh
./batch.sh alkane_32 results_C32_cosx.jsonl "--lr anch --cheap cosx:10:14:d" "--sr ace --lr anch --cheap cosx:10:26:d" > log_C32_cosx4.txt 2>&1
./batch.sh alkane_64 results_C64_cosx.jsonl "--lr anch --cheap cosx:10:26:d" "--sr ace --lr anch --cheap cosx:10:26:d" "--lr anch --cheap cosx:10:14:d" > log_C64_cosx.txt 2>&1
