#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
./batch.sh alkane_64 results_C64.jsonl "--tight 1e-9" "--lr anch --cheap dfmo:-2" "--sr ace --lr anch --cheap dfmo:-2" "--sr ace --lr exact" > log_C64.txt 2>&1
