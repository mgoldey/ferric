#!/bin/sh
# (a) predicted-vs-actual trials. Needs: source /home/user/ferric-ml/ms-adjoint-compile/env.sh; export PY
cd "$(dirname "$0")"
PY=${PY:-python3}
for m in H2O NH3; do for me in mp2 mp3; do $PY exp_a.py $m $me 400; done; done
$PY exp_a.py C2H4 mp2 400
$PY exp_a.py H2O lccd 150
$PY exp_a.py H2O ccd 150
$PY exp_a.py NH3 ccd 100
