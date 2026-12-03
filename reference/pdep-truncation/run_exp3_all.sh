#!/bin/bash
cd "$(dirname "$0")"
for s in h2o nh3 water2 water3 alk2 water4 alk4; do python3 exp3_mp2_compare.py $s cc-pvdz; done
python3 exp3_mp2_compare.py h2o cc-pvtz
