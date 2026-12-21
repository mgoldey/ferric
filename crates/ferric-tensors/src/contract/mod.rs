//! Contraction kernels over tensors held by [`crate::store`].
//!
//! Every kernel takes arrays, stores and extents only: what the indices mean is
//! the caller's business.

pub mod pair_ladder;
pub mod pair_rows;
