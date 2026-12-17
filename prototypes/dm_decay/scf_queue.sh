#!/bin/bash
# Converge RHF densities one at a time (4 cores shared).
cd "$(dirname "$0")"
PYB=$PWD/../../.venv/bin/python
for job in "alkane_16 ../../testdata/molecules/alkane_16.xyz def2-svp" \
           "alkane_32 ../../testdata/molecules/alkane_32.xyz def2-svp" \
           "water_16 geom/water_16.xyz def2-svp" \
           "water_32 geom/water_32.xyz def2-svp" \
           "alkane_64 ../../testdata/molecules/alkane_64.xyz def2-svp"; do
  set -- $job
  [ -f .cache/D_$1_$3.npy ] && continue
  ./run.sh $PYB dump_density.py $2 .cache/D_$1_$3.npy $3 >> .cache/scf.log 2>&1
done
