#!/bin/bash
# After rundft_chain3.sh: the C64 tight reference (density_conv 1e-9), alone on the box.
cd "$(dirname "$0")"
while pgrep -f rundft_chain3.sh > /dev/null; do sleep 15; done
./rundft_batch.sh alkane_64 link_tight >> rundft_log_C64.txt 2>&1
