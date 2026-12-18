#!/bin/bash
# The rundft_bench.py runs after the look-ahead verification (feature commit ad2b32fd),
# one at a time; C64 is left out (it does not fit beside another agent's SCFs).
cd "$(dirname "$0")"
./rundft_batch.sh alkane_8 cosx link anchor1e-3 anchor1e-4 >> rundft_log_C8.txt 2>&1
./rundft_batch.sh alkane_32 anchor1e-3 cosx link anchor1e-4 >> rundft_log_C32.txt 2>&1
