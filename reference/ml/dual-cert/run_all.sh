#!/bin/bash
# Reproduce everything.  Needs: /home/user/ferric-ml/env.sh (shared ferric build), cvxpy+clarabel in $DEPS.
# Heavy steps (reference SDP labels) are cached in $LABELS; H2O labels take ~5 min each on a loaded box.
set -e
export LABELS=${LABELS:-/home/user/ferric-ml/ms-dual-cert/labels}
PY=/home/user/ferric-ml/ms-dual-cert/run.sh      # sources env.sh, puts this dir + cvxpy on PYTHONPATH
mkdir -p results
$PY verify_maps.py                      | tee results/verify_maps.txt          # formulas vs Fock-space brute force
$PY test_fci_independent.py             | tee results/fci_independent.txt      # dense JW FCI == ferric CASCI; exact D in cones; frame invariance
$PY test_validity.py H4 3000            | tee results/validity_random_H4.txt   # thousands of random PSD Y
for a in "H4 0.7" "H4 1.0" "H4 1.6" "H6 1.0" "LiH 1.6" "H2O 1.0" "N2 1.1"; do
  $PY test_validity2.py $a 3000 | tee -a results/validity_near_optimum.txt     # N2 needs big_opt.py first
done
$PY gen_labels.py H4 0.7 1.7 0.05; $PY gen_labels.py H6 0.8 1.8 0.1; $PY gen_labels.py LiH 1.2 2.6 0.1; $PY gen_labels.py H2O 0.8 1.3 0.1
for s in H4 H6 LiH H2O; do $PY gen_canon.py $s 1e-5; done
$PY big_opt.py N2 1.1 2500 | tee results/N2_big_opt.txt
$PY ceiling.py | tee results/ceiling.txt
$PY timing.py  | tee results/timing.txt
for s in H4 H6 LiH H2O; do
  $PY transfer.py $s | tee results/transfer_$s.txt
  $PY predict.py  $s | tee results/predict_$s.txt
  $PY warmstart.py $s 4 | tee results/warmstart_$s.txt
done
# small-dR check (separate label dir so the main grids are untouched)
export LABELS=/home/user/ferric-ml/ms-dual-cert/labels_fine; mkdir -p $LABELS
cp /home/user/ferric-ml/ms-dual-cert/labels/{H4,H2O}_lowdin_1.000.npz /home/user/ferric-ml/ms-dual-cert/labels/canon_{H4,H2O}_1.000.npz $LABELS/
$PY gen_labels.py H4 1.01 1.02 0.01; $PY gen_canon.py H4 1e-5; $PY fine.py H4 1.0 1.01 1.02 | tee results/fine_H4.txt
$PY gen_labels.py H2O 1.01 1.02 0.01; $PY gen_canon.py H2O 1e-5; $PY fine.py H2O 1.0 1.01 1.02 | tee results/fine_H2O.txt
$PY test_mutation.py | tee results/mutation.txt; $PY frame_ablation.py | tee results/frame_ablation.txt
