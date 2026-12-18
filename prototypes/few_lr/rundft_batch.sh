#!/bin/bash
# Part of rundft_bench.py: every route at one size, one SCF at a time.
# usage: rundft_batch.sh alkane_8 [routes...]
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1
export PYTHONPATH=/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/fer_rshcosx
PY=/home/user/ferric/.venv/bin/python
ulimit -v 12000000
MOL=$1; shift
ROUTES=${@:-"fitted cosx link link_tight anchor1e-3 anchor1e-4 anchorfit"}
for r in $ROUTES; do
  free -g | sed -n 2p
  case $r in
    fitted) args="--route fitted";;
    cosx) args="--route cosx --grid 10:14";;
    link) args="--route link";;
    link_tight) args="--route link --tight";;
    anchor1e-3) args="--route anchor --cheap cosx --grid 10:14 --L 1e-3";;
    anchor1e-4) args="--route anchor --cheap cosx --grid 10:14 --L 1e-4";;
    anchorfit) args="--route anchor --cheap fitted --L 1e-3";;
    fitted_tight) args="--route fitted --tight";;
    allfit) args="--route fitted --sr fitted";;
  esac
  echo "=== $MOL $r $(date +%T)"
  $PY rundft_bench.py $MOL $args 2>&1 | grep -v "^\[scf-ladder\] rung 0/" 
done
