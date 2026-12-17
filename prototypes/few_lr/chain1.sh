#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
./batch.sh dimer:alkane_8:50 results_dimerC8.jsonl > log_dimerC8.txt 2>&1
./batch.sh alkane_32 results_C32.jsonl > log_C32.txt 2>&1
./batch.sh water_32 results_W32.jsonl > log_W32.txt 2>&1
