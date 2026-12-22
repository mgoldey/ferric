//! Iterative solvers shared by the method crates.
//!
//! A solver takes an operator that applies to a block of vectors
//! ([`BlockOperator`]), a [`Preconditioner`], and keeps its subspace in a
//! [`VecHistory`](ferric_tensors::store::VecHistory), in memory or on scratch
//! disk with the same bits. It returns a typed outcome: an unconverged solve is
//! a different variant from a converged one, with its residuals and the reason
//! it stopped.
//!
//! * [`davidson_symmetric`]: a few eigenpairs of a symmetric operator, and
//!   [`davidson_symmetric_extended`], the same with a second set of limits.
//!   Which settings reproduce which method's former solver is listed on
//!   [`SymmetricOptions`].
//! * [`pcg()`] and [`pcg_block`]: conjugate gradients for a symmetric linear
//!   system, over any [`VectorSpace`].
//! * [`gmres()`]: a non-symmetric linear system.
//! * [`Diis`]: extrapolation of a fixed-point iteration.
//!
//! Widths and block sizes come from the caller's shape and budget. Inner
//! products are [`LaneDot`](ferric_tensors::store::LaneDot)s, so results do not
//! depend on the thread count or on the storage tier.

pub mod davidson;
pub mod diis;
pub mod gmres;
pub mod linear;
pub mod operator;
pub mod pcg;
pub mod precond;
pub mod response;
pub mod space;
mod subspace;
mod vecops;

pub use davidson::{
    davidson_symmetric, davidson_symmetric_extended, ConvergedBy, Expand, Extension, NullDirection,
    Outcome, Restart, RitzPairs, Stall, SymmetricOptions, Unconverged,
};
pub use diis::Diis;
pub use gmres::{gmres, GmresOptions};
pub use linear::{CgTrace, Halt, LinearOutcome, Solution};
pub use operator::{BlockOperator, FnOperator, MatrixOperator, SymmetricOperator};
pub use pcg::{pcg, pcg_block, positive, Residual, Rules, System};
pub use precond::{Jacobi, Olsen, Preconditioner};
pub use space::{Blocks, Dense, VectorSpace};
