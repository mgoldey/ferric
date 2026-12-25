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

/// The exact AO integrals `(mn|ls)` as a tensor in memory, on disk or recomputed.
pub mod ao_eri;
/// Boys localization of occupied orbitals.
pub mod boys;
/// The dressed occupied-virtual factor of one set of orbitals.
pub mod intermediates;
/// Pair natural orbital (PNO) construction and truncation.
pub mod local_pno;
/// Factors of the two-centre metric.
pub mod metric;
/// The signed factor of an operator's metric.
pub mod metric_factor;
/// One AO-to-MO pass for every dressed RI factor a method needs.
pub mod mo_factors;
/// Per-row kernels of the AO→MO pass and the dressing of a chunk of rows.
pub mod mo_rows;
/// MO blocks streamed from a budgeted AO source.
pub mod mo_stream;
/// AO-to-MO integral transformation utilities.
pub mod mo_transform;
/// The fitting metric of a run: Coulomb, or omega-RI.
pub mod omega_ri;
/// Cayley/exponential orbital rotation helpers for OO-MP2.
pub mod orbital_rotation;
/// Occupied-pair integral blocks `(ia|jb)` one pair at a time, from store panels.
pub mod ov_pairs;
/// Placement and widths of occupied-panel factors.
pub mod ov_store;
/// Blocks of `(ia|jb)` from occupied-virtual factors.
pub mod pair_blocks;
/// Projected atomic orbital (PAO) domain construction for local correlation.
pub mod pair_domains;
/// Dressed RI factors as memory/disk/recompute panels, shared by the
/// amplitude methods.
pub mod panel_contract;
/// Spin-orbital integral/amplitude helpers for closed-shell references.
pub mod spinorbital;
