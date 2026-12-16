#!/bin/bash
# Exact pair energies; run order. 6 GB virtual cap so a runaway fails here, not elsewhere.
cd "$(dirname "$0")"; source env.sh; ulimit -v 8000000
$PY pairs.py W16 1e-11
$PY pairs.py W16 1e-12
$PY pairs.py W32 1e-11
$PY pairs.py C32 1e-11
