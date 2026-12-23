# shellcheck shell=bash
# Sourced (not executed) by every CI step that runs NumPy or SciPy, before
# Python starts. With a Python command it also checks and prints the kernels:
#
#   source scripts/ci-blas-coretype.sh [PYTHON...]
#
# ci.yml sets OPENBLAS_CORETYPE=Haswell because Ubuntu 22.04's OpenBLAS 0.3.20
# is wrong with the Cooperlake kernels it picks on Intel CPUs (see there). The
# variable also reaches the OpenBLAS inside the NumPy and SciPy wheels, whose
# Haswell DGEMM crashes on AMD CPUs with AVX-512 (Zen 4 and later). There it is
# unset (not emptied: OpenBLAS would read "" as the name of a core), and
# ci-blas/sitecustomize.py gives it to Ubuntu's library alone, in Python and in
# the programs that Python starts (ferric-cli). Without that, 0.3.20 runs its
# Barcelona (SSE) kernels on Zen 5, a family it does not know. A ferric program
# started by the step's own shell does not get it.
#
# Changes nothing where the variable is not set (macOS, Windows).
# CPUINFO: another file in place of /proc/cpuinfo, for the test.

_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_info="$(cat "${CPUINFO:-/proc/cpuinfo}" 2>/dev/null || true)"
if [[ -n "${OPENBLAS_CORETYPE:-}" && "$_info" == *AuthenticAMD* && "$_info" == *avx512f* ]]; then
  export FERRIC_CI_SYSTEM_CORETYPE="$OPENBLAS_CORETYPE"
  export PYTHONPATH="$_dir/ci-blas${PYTHONPATH:+:$PYTHONPATH}"
  unset OPENBLAS_CORETYPE
fi
_info="${_info#*model name*: }"
echo "CPU: ${_info%%$'\n'*}; OPENBLAS_CORETYPE=${OPENBLAS_CORETYPE:-unset}," \
  "for the system's OpenBLAS ${FERRIC_CI_SYSTEM_CORETYPE:-the same}"
if [[ $# -gt 0 ]]; then
  "$@" "$_dir/ci-blas/cores.py" || return 1
fi
unset _dir _info
