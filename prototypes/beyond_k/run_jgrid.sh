#!/bin/bash
. /home/user/ferric/prototypes/beyond_k/env.sh
cd /home/user/ferric/prototypes/beyond_k
for n in 8 12 20; do
  $PY jgrid.py $n .cache/D_PBE_c$n.npy --h 1.2 1.0 --ref >> jgrid.jsonl 2>>logs/jgrid.err
  $PY jgrid.py $n .cache/D_PBE_c$n.npy --h 1.2 1.0 0.7 --neutral >> jgrid_neutral.jsonl 2>>logs/jgrid.err
done
$PY jgrid.py 40 .cache/D_PBE_c40.npy --h 1.0 >> jgrid.jsonl 2>>logs/jgrid.err
$PY jgrid.py 40 .cache/D_PBE_c40.npy --h 1.2 1.0 0.7 --neutral >> jgrid_neutral.jsonl 2>>logs/jgrid.err
