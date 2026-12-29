#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Iterative solvers shared by the method crates.
//!
//! A solver takes an operator that applies to a block of vectors
//! ([`BlockOperator`]), a [`Preconditioner`], and keeps its subspace in a
//! [`VecHistory`](ferric_tensors::store::VecHistory), in memory or on scratch
//! disk with the same bits. It returns a typed outcome: an unconverged solve is
//! a different variant from a converged one, with its residuals and the reason
//! it stopped.
//!
//! | solver | problem | used by |
//! |---|---|---|
//! | [`davidson_symmetric`], [`davidson_symmetric_extended`] | a few eigenpairs of a symmetric operator; the second with a second set of limits | CI, SCF stability, TDA, BSE, ADC(2) |
//! | [`davidson_nonsymmetric`] | lowest right eigenpairs, real non-symmetric | EOM-CCSD |
//! | [`casida::davidson_casida`] | lowest roots of the Casida pair `A + B`, `A − B` | TDDFT, BSE |
//! | [`augmented_hessian_step`] | lowest eigenpair of a gradient-bordered Hessian | CASSCF |
//! | [`lanczos()`] | eigenpairs farthest from a reference value | prototypes |
//! | [`dense_symmetric`], [`dense_from_operator`] | the same from one dense `eigh` | RPA |
//! | [`rayleigh_ritz`] | an operator known only through `Vᵀ A V` | RPA |
//! | [`power_lower_bound`] | the largest eigenvalue, from below | LMP2 |
//! | [`pcg()`], [`pcg_block`] | a symmetric linear system over any [`VectorSpace`], one or several at once | response, Newton steps, Boys |
//! | [`pcg_with`] | the same on vectors the caller stores ([`CgVectors`]) | local MP2 |
//! | [`gmres()`] | a non-symmetric linear system | LCCD, COSX gradients |
//! | [`Diis`] | extrapolation of a fixed-point iteration | SCF, CC, MP2 |
//!
//! Which settings of [`davidson_symmetric`] reproduce which method's former
//! solver is listed on [`SymmetricOptions`]. It and [`lanczos()`] do not iterate
//! when every pair is asked for: both then assemble the matrix and solve it
//! densely.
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
pub mod diis;
pub mod gmres;
mod lanczos;
pub mod linear;
mod nonsymmetric;
pub mod operator;
pub mod pcg;
mod power;
pub mod precond;
mod projected;
pub mod response;
mod selection;
pub mod space;
mod subspace;
mod vecops;

pub use augmented::{augmented_hessian_step, AugmentedStep, StepEnd};
pub use davidson::{
    davidson_symmetric, davidson_symmetric_extended, dense_start, ConvergedBy, Expand, Extension,
    NullDirection, Outcome, Restart, RitzPairs, Stall, SymmetricOptions, Unconverged,
};
pub use dense::{dense_from_operator, dense_symmetric, whole_space_peak_elems, DensePairs};
pub use diis::Diis;
pub use gmres::{gmres, GmresOptions};
pub use lanczos::{lanczos, LanczosOptions, DEFAULT_PANEL_BYTES};
pub use linear::{CgTrace, Halt, LinearOutcome, Solution};
pub use nonsymmetric::{
    davidson_nonsymmetric, davidson_nonsymmetric_from, nonsymmetric_space,
    nonsymmetric_space_floor, nonsymmetric_space_for, nonsymmetric_work_vectors,
    NonsymmetricOptions,
};
pub use operator::{BlockOperator, FnOperator, MatrixOperator, SymmetricOperator};
pub use pcg::{pcg, pcg_block, pcg_with, positive, CgVectors, Residual, Rules, System};
pub use power::power_lower_bound;
pub use precond::{Jacobi, Olsen, Preconditioner};
pub use projected::{rayleigh_ritz, Projected};
pub use selection::Wanted;
pub use space::{Blocks, Dense, VectorSpace};
