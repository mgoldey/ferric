#!/bin/sh
# (b) aux-compression scans. Needs: source /home/user/ferric-ml/ms-adjoint-compile/env.sh
cd "$(dirname "$0")"
PY=${PY:-python3}
for m in H2O NH3 C2H4; do
  $PY exp_b.py $m mp2 2
done
for m in H2O NH3; do
  $PY exp_b.py $m mp3 2
  $PY exp_b.py $m ccd 4
done
$PY exp_b.py C2H4 mp3 8
