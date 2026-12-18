#!/bin/bash
# The rundft_bench.py runs after the look-ahead verification (feature branch feat/rsh-lr-cosx,
# after ad2b32fd: a failed gate after the check iterates on), one at a time. C64 runs only if
# memory allows (it was OOM-killed beside another agent's SCFs).
cd "$(dirname "$0")"
./rundft_batch.sh alkane_8 anchor1e-3 anchor1e-4 >> rundft_log_C8.txt 2>&1
./rundft_batch.sh alkane_32 anchor1e-3 anchor1e-4 >> rundft_log_C32.txt 2>&1
