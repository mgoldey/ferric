#!/usr/bin/env bash
# Run CMD holding ONE of the cargo shim's two heavy slots for its whole duration.
#
#   scripts/with-heavy-slot.sh CMD...
#
# For a correctness job (checks, clippy, test anchors, mutations, the integration
# tier) on the shared dev box: it waits for any pending or held timing lease
# (`box-lease wait`), takes whichever slot is free, and runs CMD at 3 threads.
# cargo inside CMD passes straight through the shim, because an ancestor holds a
# slot. Without this, each cargo call queues for a slot on its own and the wait
# counts against whatever timeout CMD applies to that call.
# Not for timing: a timing job takes `box-lease run`.
# Exit status is CMD's; 75 if no slot came free within WITH_HEAVY_SLOT_WAIT_SECS
# (default 28800). Where box-lease is absent (CI) CMD runs directly.
set -uo pipefail
(($#)) || { echo "usage: with-heavy-slot.sh CMD..." >&2; exit 2; }
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-3} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-3} \
    RUST_TEST_THREADS=${RUST_TEST_THREADS:-3} OPENBLAS_NUM_THREADS=1
if [[ -n ${FERRIC_HEAVY_SLOT_HELD:-} ]] || ! command -v box-lease >/dev/null 2>&1; then
    exec "$@"
fi
export FERRIC_HEAVY_SLOT_HELD=1
LOCK_DIR=${FERRIC_LOCK_DIR:-/tmp}
deadline=$(($(date +%s) + ${WITH_HEAVY_SLOT_WAIT_SECS:-28800}))
# flock's "busy" 75 and CMD's own exit 75 look alike, so CMD marks that it ran.
ran=$(mktemp "$LOCK_DIR/.with-heavy-slot-ran.XXXXXX") && rm -f "$ran" || exit 2
while :; do
    box-lease wait --wait-secs 28800 || exit 75
    for slot in "$LOCK_DIR/ferric-compile.lock" "$LOCK_DIR/ferric-compile.2.lock"; do
        # shellcheck disable=SC2016  # expanded by the inner bash
        flock -n -o -E 75 "$slot" bash -c ': >"$1"; shift; exec "$@"' _ "$ran" "$@"
        rc=$?
        if [[ $rc -ne 75 || -e $ran ]]; then
            rm -f "$ran"
            exit "$rc"
        fi
    done
    (($(date +%s) < deadline)) || { echo "with-heavy-slot: no heavy slot free" >&2; exit 75; }
    sleep 0.5
done
