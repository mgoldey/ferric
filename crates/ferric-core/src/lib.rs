#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Core types for the ferric quantum chemistry engine.
//!
//! This crate provides foundational data structures shared across all ferric crates:
//!
//! - [`mol::Molecule`] and [`mol::Atom`] -- molecular geometry (XYZ parser, nuclear repulsion)
//! - [`basis::BasisSet`] and [`basis::Shell`] -- Gaussian basis sets (BSE-JSON, G94, bundled)
//! - [`elements`] -- element symbol/atomic-number lookup tables
//! - [`orbitals::OrbitalSpace`] -- active occupied/virtual partition for post-HF methods
//! - [`conformers::ConformerEnsemble`] -- multi-geometry ensembles and Boltzmann-weighted
//!   property averaging (conformer *generation* is out of scope; RDKit does that)
//! - [`FerricError`] -- unified error type for the workspace

/// Crash-safe file replacement (temp file, sync, rename, directory sync),
/// shared by the SCF checkpoint and the NPZ / cube exports.
pub mod atomic_write;
/// Gaussian basis sets: [`BasisSet`](basis::BasisSet), [`Shell`](basis::Shell), BSE-JSON/G94 parsers, and the bundled-set registry (64 sets plus the def2 ECP file, packed into one compressed blob).
pub mod basis;
mod basis_util;
/// Raw Fortran BLAS bindings (`dgemm_`, `dgemv_`, `dsymm_`, `dsyrk_`, `dtrmm_`)
/// shared by the direct-BLAS call sites.
pub mod blas_ffi;
/// OpenBLAS thread counts (parallel-region baseline, serial sections) and
/// thread stack sizes.
pub mod blas_threads;
// Documented by its inner module doc (the route capability table the CLI and
// the Python bindings read); an outer doc here would move its intra-doc links
// into this file's scope.
pub mod capability;
pub mod certificate;
/// Typed configuration descriptors (`ConfigVar`).
pub mod config;
/// Multi-geometry conformer ensembles and Boltzmann-weighted property averaging.
pub mod conformers;
pub mod davidson;
pub mod double_double;
/// Effective core potentials (ECPs / pseudopotentials).
pub mod ecp;
/// Element symbol/atomic-number/mass lookup tables (Z = 1–118).
pub mod elements;
/// Unified error type ([`FerricError`]) for the workspace.
pub mod error;
pub mod exec;
/// Classical external potentials: fixed point charges and uniform electric fields.
pub mod external_potential;
/// Optional CUDA backend: device discovery, device-memory ledger, f64 GEMM
/// (`gpu` feature); always-compiled status surface.
pub mod gpu;
/// Redundant internal coordinates: bond perception, the Wilson B-matrix, and
/// the internal↔Cartesian step transformations used by the geometry optimizer.
pub mod internal_coords;
/// Index layout: [`Permutation`](layout::Permutation), the spatial curve
/// ([`CurveFrame`](layout::CurveFrame), [`spatial_order`](layout::spatial_order))
/// and run-stored index sets ([`IndexRuns`](layout::IndexRuns)).
pub mod layout;
/// Dense linear algebra helpers: divide-and-conquer symmetric eigensolvers
/// (`eigh_dc`, `eigvalsh_dc`), a threaded GEMM (`par_gemm`) and an LU log-determinant (`logdet_lu`).
pub mod linalg;
pub mod lowdin;
/// Memory budget discovery and enforcement.
pub mod memory;
/// Lindh (1995) model Hessian, the initial Hessian of the geometry optimizer.
pub mod model_hessian;
/// Molecular geometry: [`Atom`](mol::Atom), [`Molecule`](mol::Molecule), XYZ parser, nuclear repulsion.
pub mod mol;
/// The Cayley orbital rotation.
pub mod orbital_rotation;
/// Occupied/virtual orbital partitions for post-HF methods.
pub mod orbitals;
/// Parallelism context: thread pools, optional MPI world handle.
pub mod parallel;
/// The SCF precision ladder shared by the mixed-precision Fock-build kernels
/// (`xc-vxc`, `dfj-pack`, `dfk-occ`): mixed only while the density moves, f64 exit.
pub mod precision_ladder;
/// In-process progress callbacks for long solves
/// ([`ProgressScope`](progress::ProgressScope)): per-iteration SCF events for a
/// caller that runs the solve itself and wants a heartbeat before it returns.
pub mod progress;
// Documented by its inner module doc (agreeing rank-local outcomes across
// MPI ranks: votes, settled reductions); an outer doc here would move its
// intra-doc links into this file's scope.
pub mod rank_agree;
/// Special functions: [`special::erf`], [`special::erfc`].
pub mod special;
/// Abelian point-group detection (D2h and subgroups), AO representation, SO bases.
pub mod symmetry;
/// Opt-in stage/phase timing (`FERRIC_TIMING`): one-shot [`Stage`](timing::Stage)
/// timers and the SCF-loop [`PhaseAccumulator`](timing::PhaseAccumulator).
pub mod timing;
/// Length units: the one Ångström ↔ Bohr conversion ([`units::ANGSTROM_TO_BOHR`]).
pub mod units;
/// The path [`exec::width`] had before it joined [`exec`]; callers that have
/// not moved to [`exec::Exec`] still use it.
pub use exec::width as worker_width;

pub use error::{ErrorCategory, FerricError};
pub use orbitals::{OrbitalSpace, OrbitalSpaces};

use std::sync::atomic::AtomicBool;
/// Global interrupt flag — set by SIGINT handler, checked by SCF/optimization loops.
pub static INTERRUPT: AtomicBool = AtomicBool::new(false);
