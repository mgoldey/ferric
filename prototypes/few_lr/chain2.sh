#!/bin/bash
cd /home/user/ferric/prototypes/few_lr
. ./env.sh
$PY bench.py alkane_64 --cheap dfmo:-2,dfk:-2 --reps 1 > log_bench_C64.txt 2>&1
