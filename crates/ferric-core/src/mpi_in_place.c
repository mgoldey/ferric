/* MPI_IN_PLACE for Rust (built by build.rs with the `mpi` feature only).
 *
 * rsmpi 0.7 does not expose MPI_IN_PLACE, and bindgen cannot translate it:
 * it is a cast macro whose value is implementation-defined (Open MPI
 * `((void *) 1)`, MPICH and its derivatives `(void *) -1`). Compiling this
 * one function against the same mpi.h that mpi-sys builds against returns the
 * right sentinel for whichever MPI library is linked. */
#include <mpi.h>

void *ferric_mpi_in_place(void) { return MPI_IN_PLACE; }
