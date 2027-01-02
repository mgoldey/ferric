#!/usr/bin/env bash
# Run one MPI rank's command, then keep the rank's process alive until every
# rank's command has finished.
#
# Usage: mpirun -np N scripts/mpi-hold-exit.sh MARKER_DIR COMMAND [ARG...]
#
# For test binaries that initialize MPI and never call MPI_Finalize (the libtest
# harness owns `main`). mpirun treats the first such exit as an abnormal
# termination and kills the other ranks, which can cut a slower rank off before
# it prints its test summary. MARKER_DIR must be empty or absent at launch.
#
# The wait is bounded, so a rank stuck in a collective that a failed peer will
# never join is still torn down.
set -uo pipefail

markers=$1
shift
mkdir -p "$markers"

"$@"
status=$?

: > "$markers/done.${OMPI_COMM_WORLD_RANK:?not launched by Open MPI}"
for _ in $(seq $((${MPI_HOLD_EXIT_SECONDS:-60} * 10))); do
  finished=("$markers"/done.*)
  [ "${#finished[@]}" -ge "${OMPI_COMM_WORLD_SIZE:?}" ] && break
  sleep 0.1
done
exit "$status"
