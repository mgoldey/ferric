//! Iterative solvers shared by the method crates.
//!
//! A solver takes an operator that applies to a block of vectors
//! ([`BlockOperator`]), a [`Preconditioner`], and keeps its subspace in a
//! [`VecHistory`](ferric_tensors::store::VecHistory), in memory or on scratch
//! disk with the same bits. It returns a typed outcome: an unconverged solve is
//! a different variant from a converged one, with its residuals and the reason
//! it stopped.
//!
//! So far: the symmetric block Davidson, [`davidson_symmetric`]. Which settings
//! reproduce which method's former solver is listed on [`SymmetricOptions`].
//!
//! Widths and block sizes come from the caller's shape and budget. Inner
//! products are [`LaneDot`](ferric_tensors::store::LaneDot)s, so results do not
//! depend on the thread count or on the storage tier.

pub mod davidson;
pub mod operator;
pub mod precond;
pub mod response;
mod subspace;
mod vecops;

pub use davidson::{
    davidson_symmetric, ConvergedBy, Expand, NullDirection, Outcome, Restart, RitzPairs, Stall,
    SymmetricOptions, Unconverged,
};
pub use operator::{BlockOperator, FnOperator, MatrixOperator, SymmetricOperator};
pub use precond::{Jacobi, Olsen, Preconditioner};
