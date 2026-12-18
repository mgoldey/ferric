#!/bin/bash
# C64 on an idle box (nothing else resident), one SCF at a time.
cd "$(dirname "$0")"
./rundft_batch.sh alkane_64 anchor1e-3 link cosx >> rundft_log_C64.txt 2>&1
