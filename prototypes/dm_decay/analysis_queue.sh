#!/bin/bash
# Run the decay analysis for every density that exists (one job at a time).
cd "$(dirname "$0")"
PYB=$PWD/../../.venv/bin/python
M=../../testdata/molecules
run() { # name xyz [extra args]
  n=$1; x=$2; shift 2
  [ -f .cache/D_${n}_def2-svp.npy ] || return
  [ -f results/${n}_def2-svp.json ] && return
  RT=${RT:-1} ./run.sh $PYB dm_decay.py $n $x --errors "$@" >> logs/$n.log 2>&1
}
mkdir -p logs results
run alkane_16 $M/alkane_16.xyz --check --reps ao lowdin chol chol-input lmo lmo_orth
run water_16 geom/water_16.xyz --order morton --reps ao lowdin chol chol-axis lmo lmo_orth
run alkane_32 $M/alkane_32.xyz --reps ao lowdin chol lmo lmo_orth
run water_32 geom/water_32.xyz --order morton --reps ao lowdin chol lmo lmo_orth
run alkane_64 $M/alkane_64.xyz --spacing 0.9 --build 1e-4 1e-5 --reps ao lowdin chol lmo lmo_orth
