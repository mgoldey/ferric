//! Which rank owns which panel, and the operations that move panels between
//! ranks.
//!
//! * [`Distribution`]: panel -> rank, a pure function of the panels' costs and
//!   the number of ranks.
//! * [`Comm`]: the few collectives the operations need.
//!   [`ParallelContext`](ferric_core::parallel::ParallelContext) implements it
//!   (MPI, when the `mpi` feature of ferric-core is on), and so does
//!   [`fake::FakeComm`], several ranks on threads of one process.
//! * [`Driver`]: the right to issue collectives, held by one thread. It cannot
//!   be captured by a parallel closure, and taking one inside a rayon worker is
//!   an error.
//! * [`DistPanels`]: a matrix cut into one [`Section`] per rank. This rank's
//!   section is an ordinary [`Panels`](crate::store::Panels) (a
//!   [`PanelStore`](crate::store::PanelStore) in memory or on disk, or
//!   recomputed), so every rank keeps the three storage tiers.
//! * [`redistribute`]: move a matrix from one cut to another, in rounds that
//!   respect a size limit ([`ExchangePlan`]).
//! * [`ring`]: visit every rank's panels, one message at a time.
//! * [`Driver::settled_sum`]: a sum over ranks that also carries failures.
//!
//! # Failures
//!
//! A rank whose local step fails (a disk read, an allocation, a visitor) keeps
//! taking part with zeros or empty messages, and the ranks vote at the end:
//! every rank returns an error. Nothing here returns early between two
//! collectives unless every rank does.
//!
//! # What a reduction guarantees
//!
//! [`redistribute`] and [`ring`] copy values: the bits do not depend on the
//! number of ranks. A sum over ranks is added in the order the MPI library
//! picks, so where several ranks contribute to one element its last digits may
//! change with the number of ranks. An element with a single contributor and
//! zeros elsewhere comes back exactly (only `-0.0` becomes `+0.0`), which is
//! how RI-MP2 keeps its energy independent of the reduction order.

mod comm;
mod distribution;
mod driver;
mod exchange;
pub mod fake;
mod panels;
mod ring;

pub use comm::Comm;
pub use distribution::{contiguous_cost_split, Distribution};
pub use driver::Driver;
pub use exchange::{redistribute, ExchangePlan, MAX_MESSAGE_ELEMS};
pub use panels::{DistPanels, Layout, Section};
pub use ring::ring;

#[cfg(test)]
mod tests;
