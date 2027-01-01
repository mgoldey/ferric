//! Orbital transforms and dressed factors shared by the correlated methods:
//! the metric factors, the AO→MO passes over three-index integrals, where the
//! results live, and the localized orbitals, pair domains and pair natural
//! orbitals of the local methods.
//!
//! No energy is computed here. The orbital partition itself
//! ([`ferric_core::orbitals::OrbitalSpaces`]) is in ferric-core.

// The same idioms as ferric-mp2, where these modules come from.
#![allow(clippy::op_ref)]
#![allow(clippy::needless_range_loop)]

pub mod ao_eri;
/// Boys localization of occupied orbitals.
pub mod boys;
pub mod intermediates;
/// Pair natural orbital (PNO) construction and truncation.
pub mod local_pno;
/// Orbital localization: every scheme behind one entry point.
pub mod localize;
pub mod metric;
pub mod metric_factor;
pub mod minimal_basis;
/// One AO-to-MO pass for every dressed RI factor a method needs.
pub mod mo_factors;
pub mod mo_rows;
pub mod mo_stream;
/// AO-to-MO integral transformation utilities.
pub mod mo_transform;
pub mod omega_ri;
/// Cayley/exponential orbital rotation helpers for OO-MP2.
pub mod orbital_rotation;
/// Occupied-pair integral blocks `(ia|jb)` one pair at a time, from store panels.
pub mod ov_pairs;
pub mod ov_store;
pub mod pair_blocks;
/// Projected atomic orbital (PAO) domain construction for local correlation.
pub mod pair_domains;
/// Dressed RI factors as memory/disk/recompute panels, shared by the
/// amplitude methods.
pub mod panel_contract;
/// Spin-orbital integral/amplitude helpers for closed-shell references.
pub mod spinorbital;
