#!/bin/bash
# The SCF runs of the README's SCF section, two lanes (1 thread each).
cd "$(dirname "$0")/.." && source env.sh
r() { $PY scf_local.py "$@"; }
lane1() {
  r 8 --lr exact --purify --save-d .cache/Dscf_C8_exact.npy --json scf/C8_exact.json > scf/C8_exact.log 2>&1
  r 8 --lr local --purify --warm --at .cache/Dscf_C8_exact.npy --json scf/C8_local_warm.json > scf/C8_local_warm.log 2>&1
  r 20 --lr exact --purify --save-d .cache/Dscf_C20_exact.npy --json scf/C20_exact.json > scf/C20_exact.log 2>&1
}
lane2() {
  r 8 --lr global --purify --at .cache/Dscf_C8_exact.npy --json scf/C8_global.json > scf/C8_global.log 2>&1
  r 8 --lr local --purify --at .cache/Dscf_C8_exact.npy --json scf/C8_local.json > scf/C8_local.log 2>&1
  r 20 --lr local --purify --warm --json scf/C20_local_warm.json --save-d .cache/Dscf_C20_local_warm.npy > scf/C20_local_warm.log 2>&1
  r 20 --lr global --purify --json scf/C20_global.json > scf/C20_global.log 2>&1
}
lane1 & lane2 & wait
