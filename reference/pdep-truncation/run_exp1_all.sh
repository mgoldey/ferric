#!/bin/bash
# reproduce: bash run_exp1_all.sh   (source /home/user/ferric-ml/env.sh first)
cd "$(dirname "$0")"
for s in h2o nh3 hf water2 water3 water4 alk1 alk2 alk3 alk4 alk6; do python3 exp1_mp2.py $s cc-pvdz; done
for s in h2o nh3 water2; do python3 exp1_mp2.py $s cc-pvtz; done
