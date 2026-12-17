#!/bin/bash
# W64 on dens.py's stage-1 density (exact stage stopped for time): LinK, sampled pairs, boxes.
cd "$(dirname "$0")"; source env.sh; ulimit -v 14000000
$PY link.py W64
$PY pairs.py W64 1e-11 96
$PY boxes.py W64
