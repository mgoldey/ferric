#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Shared test helpers for the ferric workspace.
//!
//! This crate is `publish = false` and a **dev-dependency only**: it must
//! appear under `[dev-dependencies]` in other crates' manifests, never under
//! `[dependencies]` (`scripts/check_testkit_dev_only.py` fails CI otherwise).
//!
//! # Dependency direction
//!
//! `ferric-testkit` depends on `ferric-core` and `ferric-tensors` only. So
//! those two, and any crate they depend on, cannot use it: a dev-dependency
//! back onto a crate's own dependency would give the unit tests two copies of
//! the crate (the one under test and the one the testkit links). Every other
//! crate above `ferric-core` can. Helpers that need a higher crate
//! (`ferric-integrals`, `ferric-scf`) do not belong here for that reason;
//! keep those next to the tests that use them.
//!
//! # What lives here
//!
//! Only helpers that were copied byte for byte into three or more test files.
//! Tolerances are never baked in: every comparison helper returns a number
//! and the call site asserts against its own bound.
//!
//! * [`pool`]: the process-global memory-pool test slot (`CleanSlot`).
//! * [`compare`]: max-abs norms and differences of `Array2<f64>`.
//! * [`matrices`]: seeded symmetric matrices of a known spectrum.
//! * [`mod@reference`]: typed accessors for the JSON reference files under
//!   `testdata/reference`.
//! * [`rounding`]: how far two evaluations of one summed energy may differ by
//!   rounding alone, from the energy and the number of terms.
//! * [`paths`]: the workspace root and `testdata` locations.
//! * [`molecules`]: the standard molecules loaded from `testdata/molecules`.
//! * [`lindep`]: exactly linearly dependent basis sets and the molecules they
//!   are used on.
//! * [`near`]: the cutoff gate shared by virtuals close in energy, written out.
//! * [`mpi_budget`]: the budgets the MPI ranks of a node plan with add up to
//!   the node's.
//! * [`scan`]: fine distance scans that show whether an energy steps.
//! * [`tiers`]: a result is bitwise the same with its tensors in memory, on
//!   scratch disk and recomputed, and the stores really moved.

pub mod compare;
pub mod heap;
pub mod lindep;
pub mod matrices;
pub mod molecules;
pub mod mpi_budget;
pub mod near;
pub mod paths;
pub mod pool;
pub mod reference;
pub mod rounding;
pub mod scan;
pub mod tiers;
