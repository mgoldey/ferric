#!/bin/bash
# The rundft_bench.py runs after the direct-form anchor, in order, one at a time.
cd "$(dirname "$0")"
./rundft_batch.sh alkane_32 anchor1e-3 >> rundft_log_C32.txt 2>&1
./rundft_batch.sh alkane_8 anchor1e-3 anchor1e-4 anchorfit link >> rundft_log_C8.txt 2>&1
./rundft_batch.sh alkane_64 anchor1e-3 link cosx >> rundft_log_C64.txt 2>&1
