#!/usr/bin/env bash
# The integration tier: fast cross-cutting tests that every lane runs before it
# reports done, and the integrator runs after every cherry-pick.
# The list is scripts/integration-tier.txt; the runner is
# scripts/integration_tier.py (see its doc for what PASS and FAIL mean).
#
#   scripts/integration-tier.sh               build + run everything
#   scripts/integration-tier.sh --list        print the plan, check names, run nothing
#   scripts/integration-tier.sh --filter pbc  a subset
#   scripts/integration-tier.sh --root DIR    test another checkout
#
# On the dev box the run takes the box lease (box-lease run) unless it is
# already inside one; where box-lease is absent (CI) it runs directly.
# Env: INTEGRATION_TIER_LABEL (lease label, default integration-tier),
# INTEGRATION_TIER_WAIT_SECS (default 28800), INTEGRATION_TIER_MAX_HOLD
# (default 900), INTEGRATION_TIER_JOBS (cargo -j, default 6).
# INTEGRATION_TIER_SHARED=1 runs it as a shared correctness job instead: no
# lease, 3 threads; the whole run holds one of the cargo shim's two heavy
# slots (scripts/with-heavy-slot.sh), taken after any timing lease. The tier asserts no wall times, so
# sharing the box cannot change its result.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1

for a in "$@"; do
    case "$a" in
    --list | -h | --help) exec python3 "$HERE/integration_tier.py" "$@" ;;
    esac
done

if [[ ${INTEGRATION_TIER_SHARED:-} == 1 ]]; then
    export INTEGRATION_TIER_THREADS=3 INTEGRATION_TIER_JOBS=3
    exec "$HERE/with-heavy-slot.sh" python3 "$HERE/integration_tier.py" "$@"
fi
if [[ -z ${FERRIC_BOX_LEASE_PID:-} ]] && command -v box-lease >/dev/null 2>&1; then
    exec box-lease run --label "${INTEGRATION_TIER_LABEL:-integration-tier}" \
        --wait-secs "${INTEGRATION_TIER_WAIT_SECS:-28800}" \
        --max-hold "${INTEGRATION_TIER_MAX_HOLD:-900}" -- "$0" "$@"
fi
exec python3 "$HERE/integration_tier.py" "$@"
