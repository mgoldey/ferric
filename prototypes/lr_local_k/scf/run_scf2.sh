#!/bin/bash
# Follow-up C20 runs: coarser domains, a cold-Boys run, and the gradient/smoothness probe.
cd "$(dirname "$0")/.." && source env.sh
while [ ! -f scf/C20_exact.json ]; do sleep 30; done
$PY scf_local.py 20 --lr local --purify --warm --tm 1e-4 --at .cache/Dscf_C20_exact.npy --json scf/C20_local_warm_tm1e-4.json > scf/C20_local_warm_tm1e-4.log 2>&1
$PY scf_local.py 20 --lr local --purify --tm 1e-5 --json scf/C20_local_cold.json > scf/C20_local_cold.log 2>&1
$PY scf_local.py 20 --lr local --tm 1e-5 --probe-at .cache/Dscf_C20_local_warm.npy --json scf/C20_probe_tm1e-5.json > scf/C20_probe_tm1e-5.log 2>&1
$PY scf_local.py 20 --lr local --tm 1e-4 --probe-at .cache/Dscf_C20_local_warm.npy --json scf/C20_probe_tm1e-4.json > scf/C20_probe_tm1e-4.log 2>&1
$PY scf_local.py 20 --lr local --tm 1e-5 --eval-at .cache/Dscf_C20_exact.npy --json scf/C20_eval_local_tm1e-5_at_exact.json > scf/C20_eval_local_tm1e-5_at_exact.log 2>&1
$PY scf_local.py 20 --lr global --eval-at .cache/Dscf_C20_exact.npy --json scf/C20_eval_global_at_exact.json > scf/C20_eval_global_at_exact.log 2>&1
$PY scf_local.py 20 --lr exact --eval-at .cache/Dscf_C20_local_warm.npy --json scf/C20_eval_exact_at_local.json > scf/C20_eval_exact_at_local.log 2>&1
