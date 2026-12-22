//! Contractions on tensors held in panels ([`crate::store`]): what a method
//! computes with once its integrals are factors and its amplitudes are stores.
//!
//! Everything here takes panels, stores and plain matrices. What needs an
//! integral or an orbital coefficient belongs to the crate that has them.

pub mod execute;
pub mod ladder;
pub mod pair_ladder;
pub mod pair_rows;
pub mod panels;
pub mod plan;
pub mod rings;
pub mod spin_ladder;
