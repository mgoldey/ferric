#!/bin/bash
# After queue.sh: box statistics for the finished systems, then W64 once its density exists.
cd "$(dirname "$0")"; source env.sh; ulimit -v 8000000
while pgrep -f "queue.sh" >/dev/null; do sleep 60; done
$PY boxes.py W32
$PY boxes.py C32
while [ ! -f .cache/D_W64.npy ]; do sleep 60; done
$PY link.py W64
$PY pairs.py W64 1e-11 96
$PY boxes.py W64
