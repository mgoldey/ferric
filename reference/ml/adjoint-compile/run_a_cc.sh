#!/bin/bash
cd "$(dirname "$0")"
source /home/user/ferric-ml/ms-adjoint-compile/env.sh
$PY exp_a.py H2O lccd 150
$PY exp_a.py H2O ccd 150
$PY exp_a.py NH3 ccd 100
$PY exp_b.py C2H4 mp3 8
