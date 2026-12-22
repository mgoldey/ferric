//! Iterative solvers shared by the method crates.
//!
//! A solver takes an operator that applies to a block of vectors
//! ([`BlockOperator`]), a [`Preconditioner`], and keeps its subspace in a
//! [`VecHistory`](ferric_tensors::store::VecHistory), in memory or on scratch
//! disk with the same bits. It returns a typed outcome: an unconverged solve is
//! a different variant from a converged one, with its residuals and the reason
//! it stopped.
//!
//! So far: the symmetric block Davidson, [`davidson_symmetric`], and the same
//! with a second set of limits, [`davidson_symmetric_extended`]. Which settings
//! reproduce which method's former solver is listed on [`SymmetricOptions`].
//!
//! Beside it, on the same pieces:
//!
//! | solver | problem | used by |
//! |---|---|---|
//! | [`davidson_nonsymmetric`] | lowest right eigenpairs, real non-symmetric | EOM-CCSD |
//! | [`casida::davidson_casida`] | lowest roots of the Casida pair `A + B`, `A − B` | TDDFT, BSE |
//! | [`augmented_hessian_step`] | lowest eigenpair of a gradient-bordered Hessian | CASSCF |
//! | [`lanczos()`] | eigenpairs farthest from a reference value | prototypes |
//! | [`dense_symmetric`], [`dense_from_operator`] | the same from one dense `eigh` | RPA |
//! | [`rayleigh_ritz`] | an operator known only through `Vᵀ A V` | RPA |
//! | [`power_lower_bound`] | the largest eigenvalue, from below | LMP2 |
//!
//! [`davidson_symmetric`] and [`lanczos()`] do not iterate when every pair is
//! asked for: both then assemble the matrix and solve it densely.
//!
//! Widths and block sizes come from the caller's shape and budget. Inner
//! products are [`LaneDot`](ferric_tensors::store::LaneDot)s, or GEMMs over
//! fixed tiles in block Lanczos, so results do not depend on the thread count or
//! on the storage tier.

mod augmented;
mod basis;
pub mod casida;
pub mod davidson;
mod dense;
mod lanczos;
mod nonsymmetric;
pub mod operator;
mod power;
pub mod precond;
mod projected;
pub mod response;
mod selection;
mod subspace;
mod vecops;

pub use augmented::{augmented_hessian_step, AugmentedStep, StepEnd};
pub use davidson::{
    davidson_symmetric, davidson_symmetric_extended, ConvergedBy, Expand, Extension, NullDirection,
    Outcome, Restart, RitzPairs, Stall, SymmetricOptions, Unconverged,
};
pub use dense::{dense_from_operator, dense_symmetric, whole_space_peak_elems, DensePairs};
pub use lanczos::{lanczos, LanczosOptions, DEFAULT_PANEL_BYTES};
pub use nonsymmetric::{davidson_nonsymmetric, nonsymmetric_space};
pub use operator::{BlockOperator, FnOperator, MatrixOperator, SymmetricOperator};
pub use power::power_lower_bound;
pub use precond::{Jacobi, Olsen, Preconditioner};
pub use projected::{rayleigh_ritz, Projected};
pub use selection::Wanted;
