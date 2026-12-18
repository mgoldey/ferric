#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
export ENVSH=env_main.sh
./batch.sh alkane_32 results_C32_cosx.jsonl "--lr anch --cheap cosx:10:14" "--lr anch --cheap cosx:10:26" "--sr ace --lr anch --cheap cosx:10:14" > log_C32_cosx.txt 2>&1
./batch.sh alkane_64 results_C64_cosx.jsonl "--lr anch --cheap cosx:10:14" "--sr ace --lr anch --cheap cosx:10:14" > log_C64_cosx.txt 2>&1
