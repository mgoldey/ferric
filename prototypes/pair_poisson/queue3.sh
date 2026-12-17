#!/bin/bash
# After the 2026-12-17 reboot: W64 density (two stages), LinK reference, sampled pairs, boxes.
cd "$(dirname "$0")"; source env.sh; ulimit -v 14000000
$PY dens.py W64 >> dens.log 2>&1 || exit 1
$PY link.py W64
$PY pairs.py W64 1e-11 96
$PY boxes.py W64
