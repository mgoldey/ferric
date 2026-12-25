//! Second-order Moller-Plesset perturbation theory (MP2) implementations.
//!
//! - [`crate::rimp2`] -- Resolution-of-identity MP2 (density-fitted) using 3-center integrals
//! - [`crate::oo_rimp2`] -- Orbital-optimized RI-MP2 with analytic gradients and Cayley rotations
//! - [`crate::canonical`] -- Canonical MP2 via full 4-center AO-to-MO transformation (for validation)
//! - [`crate::gradient`] -- RI-MP2 nuclear gradient via finite differences
//! - [`crate::mo_transform`] -- AO-to-MO integral transformation utilities

// op_ref: ndarray expressions like `4.0 * &jz - &kz - &kz.t()` reference `kz`
// because it is reused (`.t()`) on the same line; dropping `&` would move it.
// needless_range_loop: primitive/MO-index loops read clearer with explicit indices.
#![allow(clippy::op_ref)]
#![allow(clippy::needless_range_loop)]

/// Boys localization of occupied orbitals.
pub mod boys;
/// Result certificates of the MP2-family methods.
pub mod certificate;
/// DLPNO-MP2 pair screening on localized occupieds (Fock-coupled amplitude solve).
pub mod dlpno_localized;
/// DLPNO-MP2 (domain-based local pair natural orbital MP2).
pub mod dlpno_mp2;
/// Direct RPA amplitude doubles (ring-CCD) from RI intermediates.
pub mod drpa_amplitude;
/// LCCD and CEPA(0) from RI intermediates.
pub mod lccd_cepa0;
/// Amplitude-threshold local MP2 (WSHG23 single-threshold scheme).
pub mod lmp2_amplitude;
/// Model certificate carried by every amplitude-threshold LMP2 result.
pub mod lmp2_certificate;
/// Hylleraas mask certificate: an interval on the amplitude-mask error.
pub mod lmp2_mask_certificate;
/// The one early memory check of every local (amplitude-threshold) method.
pub mod local_memory;
pub mod local_operators;
/// Amplitude-threshold local OP-MP3 (one pattern for both orders).
pub mod local_opmp3;
/// Pair patterns, stored pair values and the arbitrary-RHS solve on them.
pub mod local_pairs;
/// Ring-CCD family: rCCD, drCCD amplitude solvers.
pub mod rccd_family;

/// The exact AO integrals `(mn|ls)` as a tensor in memory, on disk or recomputed.
pub mod ao_eri;
/// Analytic nuclear gradient of attenuated (erfc) RI-MP2 on a Coulomb RHF.
pub mod att_rimp2_gradient;
/// Attenuated MP2 + VV10 nonlocal correlation combination.
pub mod att_vv10;
/// Attenuated MP2: erfc(ωr)/r screened correlation energy.
pub mod attenuated;
mod attenuated_timing;
/// Canonical MP2 via full 4-center AO-to-MO transformation (validation only).
pub mod canonical;
/// Coupled-perturbed KS (CPKS) polarizability via response equations.
pub mod cpks_polar;
/// Generic MP2-based double-hybrid DFT (B2PLYP, DSD-PBEP86).
pub mod double_hybrid;
/// F12 explicitly-correlated MP2 with CABS singles.
pub mod exact_mo;
pub mod f12;
pub mod f12_memory;
pub mod f12_mp2;
/// Finite-field static polarizability from MP2 energy derivatives.
pub mod ff_polar;
/// RI-MP2 nuclear gradient via Z-vector response.
pub mod gradient;
/// Memory pre-flight of the MP2 gradients on an RI-JK reference.
pub mod gradient_memory;
pub mod intermediates;
/// hh / pp ladder application on the ragged pair-block pattern (LinLCCD).
pub mod ladders;
/// Laplace-transform SOS-MP2 (MO, AO, and AO-sparse formulations).
pub mod laplace;
/// Laplace SOS-MP2 `local`: Boys LMOs x VV-HV localized virtuals with orbital domains.
pub mod laplace_local;
/// The Laplace opposite-spin kernel shared by closed and open shells: the
/// denominator range, `J_σ(t)` from occupied panels, the energy.
pub mod laplace_os;
pub mod lmp2_direct;
pub mod lmp2_pair_skip;
/// Pair natural orbital (PNO) construction and truncation.
pub mod local_pno;
pub mod metric;
pub mod metric_factor;
/// One AO-to-MO pass for every dressed RI factor a method needs.
pub mod mo_factors;
pub mod mo_rows;
pub mod mo_stream;
/// AO-to-MO integral transformation utilities.
pub mod mo_transform;
/// Third-order Moller-Plesset perturbation theory (MP3).
pub mod mp3;
/// MPI-distributed RI-MP2 (aux-band striping across ranks).
pub mod mpi_rimp2;
/// Orbital-optimized RI-MP2 with analytic gradients and Cayley rotations.
pub mod omega_ri;
pub mod omega_ri_cdd;
pub mod oo_rimp2;
/// OO-RI-MP2 analytical nuclear gradient.
pub mod oo_rimp2_gradient;
/// Orbital Padé MP3 (OP-MP3, SOP-MP3, SSD-OPMP3): W matrices, matrix Padé, models.
pub mod opmp3;
/// Closed-shell, spin-adapted RI OP-MP3 amplitudes and W matrices.
pub mod opmp3_closed_shell;
/// OP-MP3 runs shared by the CLI and Python: reference SCF through the models.
pub mod opmp3_driver;
/// The OP-MP3 reference: HF Fock of the reference density, semicanonical orbitals, E_NBS.
pub mod opmp3_reference;
/// Geometry optimization using MP2 gradients.
pub mod optimize;
/// GEMM building blocks of the OO-MP2 orbital gradients and the U-MP2 density.
pub(crate) mod orbital_gradient_gemm;
/// Cayley/exponential orbital rotation helpers for OO-MP2.
pub mod orbital_rotation;
/// Occupied-pair integral blocks `(ia|jb)` one pair at a time, from store panels.
pub mod ov_pairs;
pub mod ov_store;
pub mod pair_blocks;
/// Projected atomic orbital (PAO) domain construction for local correlation.
pub mod pair_domains;
/// Energy-based pair screening for local correlation methods.
pub mod pair_energy_screen;
/// Dressed RI factors as memory/disk/recompute panels, shared by the
/// amplitude methods.
pub mod panel_contract;
/// Where the attenuated methods' parameters were fitted, and the notices of a
/// run outside that setting.
pub mod parameter_fit;
/// Ragged per-pair domain-block storage for local correlation.
pub mod ragged;
mod ragged_transport;
/// Resolution-of-identity MP2 (density-fitted) using 3-center integrals.
pub mod rimp2;
#[cfg(feature = "gpu")]
pub mod rimp2_gpu;
/// Spin-component-scaled MP2 (SCS-MP2 and 2-terfc variants).
pub mod scs;
/// Analytic gradient of SCS-MP2(2terfc), closed and open shell.
pub mod scs_2terfc_gradient;
/// Spin-orbital integral/amplitude helpers for closed-shell references.
pub mod spinorbital;
/// Spin-orbital integral/amplitude helpers for unrestricted references.
pub mod spinorbital_u;
pub mod terfc_r0;
/// Widths and store decisions shared by the third-order doubles methods.
pub mod third_order;
/// Spin-blocked unrestricted MP2, MP3 and `W` matrices from tensor stores.
pub mod u_mp3;
/// MO integrals (RI factors or exact) of the third-order doubles methods.
pub mod u_mp3_eri;
/// Unrestricted orbital-optimized RI-MP2.
pub mod u_oo_rimp2;
/// Unrestricted RI-MP2 (α/β spin channels).
pub mod u_rimp2;
/// Analytic unrestricted RI-MP2 nuclear gradient (UHF reference).
pub mod u_rimp2_gradient;
/// Atom-group block-sparse matrices of the local VV-HV build.
pub(crate) mod vvhv_bsr;
/// Opt-in local (threshold-sparse) build of the VV-HV localized virtuals.
pub mod vvhv_local;
/// Z-vector response equations for MP2 relaxed density and gradients.
pub mod zvector;
