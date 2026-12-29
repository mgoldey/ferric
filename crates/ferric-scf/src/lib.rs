#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! Self-consistent field solvers: Hartree-Fock and Kohn-Sham, closed and open shell.
//!
//! - **SCF drivers**: [`rhf::solve_rhf`], [`uhf::solve_uhf`] and
//!   [`rohf::solve_rohf`]. Kohn-Sham runs through the same drivers with
//!   [`rhf::RhfConfig::xc`] set; `UhfConfig` and `RohfConfig` are aliases of
//!   `RhfConfig`. Every driver returns a [`result::ScfResult`].
//! - **J/K builders**: integral-direct ([`direct_j`], [`direct_k`],
//!   [`direct_jk`]), LinK ([`link_k`]), density fitting ([`df_j`], [`df_k`]),
//!   split-RI-J ([`split_rij`]) and COSX ([`cosx_k`]), behind the
//!   [`fock::JBuilder`] / [`fock::KBuilder`] traits.
//! - **Convergence**: DIIS ([`ferric_solve::diis::Diis`], [`diis`]), MOM ([`mom`]), level shifts,
//!   second-order Newton and TRAH solvers, and SCF stability analysis ([`stability`]).
//! - **Derivatives**: nuclear gradients ([`gradient::rhf_gradient`] and the
//!   open-shell/KS variants), analytic Hessians and harmonic frequencies
//!   ([`frequencies`]), geometry optimization ([`optimize`]), transition-state
//!   search ([`saddle`]) and IRC ([`irc`]).
//! - **Environment**: point charges and fields through
//!   `RhfConfig.external_potential`, COSMO ([`cosmo`]), IEF-PCM via
//!   `ferric-pcm`, QM/MM ([`qmmm`]) and Thole polarizable embedding ([`polarizable`]).
//! - **Screening and guesses**: Schwarz/CSAM/CSB bounds ([`screening`]) and the
//!   core-Hamiltonian guess ([`guess::hcore_guess`]).

// needless_range_loop: DIIS coefficient and MO-index loops read clearer with
// explicit indices than with iterator/enumerate chains.
#![allow(clippy::needless_range_loop)]
// Module docs link items by full `crate::` path so they resolve wherever the
// text is rendered; rustdoc 1.99 reports some of those paths as redundant in
// the module's own scope. The explicit path is the house convention.
#![allow(rustdoc::redundant_explicit_links)]

/// A test seam: a `pub static AtomicBool` plus its private getter. With the
/// `test-seams` feature off neither the static nor any load of it exists and the
/// getter is a constant `false`, so a shipped build carries no mutable global.
macro_rules! seam_flag {
    ($(#[$doc:meta])* $name:ident, $getter:ident) => {
        $(#[$doc])*
        #[cfg(feature = "test-seams")]
        #[doc(hidden)]
        pub static $name: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

        #[cfg(feature = "test-seams")]
        fn $getter() -> bool {
            $name.load(std::sync::atomic::Ordering::Relaxed)
        }

        #[cfg(not(feature = "test-seams"))]
        fn $getter() -> bool {
            false
        }
    };
}

// Compile-time guard against the one MPI feature combination that is silently
// WRONG rather than merely unsupported: `ferric-core/mpi` ON while this crate's
// own `mpi` is OFF.
//
// In that state `ParallelContext` reports a real multi-rank world, so `DfJ`/`DfK`
// stripe the aux band per rank (`new_banded(Some(ctx))`) — but the cross-rank
// Allreduce that sums the per-rank partial J/K back into the full matrix is
// gated on THIS crate's `mpi` feature and never compiles in. Each rank then
// converges "successfully" to a different, wrong energy built from only its own
// band (measured: -np 2 water RHF gave ~+108111 and ~+108176 Ha on two ranks).
//
// No crate's own `mpi` feature can reach this state — ferric-scf/mp2/rpa/gw all
// chain `ferric-scf/mpi` — so this only fires for a hand-rolled
// `--features ferric-core/mpi`. Failing at compile time turns a wrong number
// into a build error.
const _: () = assert!(
    !(ferric_core::parallel::MPI_ENABLED && !cfg!(feature = "mpi")),
    "ferric-core/mpi is enabled but ferric-scf/mpi is not. This combination \
     silently produces WRONG energies: ParallelContext reports a multi-rank \
     world so DF-J/DF-K stripe the aux band, but ferric-scf's cross-rank \
     Allreduce is cfg'd out, leaving each rank with only its own band. \
     Enable ferric-scf/mpi (or a downstream crate's mpi feature, which chains \
     it) instead of ferric-core/mpi alone."
);

/// The OpenBLAS thread count the SCF serial sections last ran at, for tests
/// that pin the serial-BLAS setting (`tests/serial_blas_threads.rs`).
#[doc(hidden)]
pub mod blas_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Thread count seen inside the last Fock diagonalization
    /// (`driver::diagonalize_rect_with`, RHF/RKS/UHF/UKS).
    pub static FOCK_DIAG: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last RHF/RKS DIIS commutator (always 1
    /// since 2026-12-05: fixed-tile rayon switch).
    pub static DIIS_COMMUTATOR: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last ROHF/ROKS Roothaan effective Fock.
    pub static ROOTHAAN_FOCK: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last ROHF/ROKS MO Focks and DIIS error.
    pub static ROHF_DIIS_ERROR: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last ROHF/ROKS overlap orthogonalizer.
    pub static ROHF_ORTHOGONALIZER: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last RHF/RKS virtual-block level shift.
    pub static RHF_LEVEL_SHIFT: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last UHF/UKS virtual-block level shift.
    pub static UHF_LEVEL_SHIFT: AtomicUsize = AtomicUsize::new(0);
    /// Thread count seen inside the last ROHF/ROKS virtual-block level shift.
    pub static ROHF_LEVEL_SHIFT: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn record(slot: &AtomicUsize) {
        slot.store(
            ferric_integrals::blas_threads::current_blas_threads(),
            Ordering::Relaxed,
        );
    }
}

/// Validation certificate of an SCF / KS-DFT result.
pub mod certificate;
pub mod checkpoint;
// Documented by the module's own `//!` docs.
pub mod lindep;
/// SCF convergence result types and spin-channel descriptor.
pub mod result;
pub use result::{DfJkRoute, ScfResult, Spin};

// Documented by the module's own `//!` docs.
pub mod fit_basis;
pub use fit_basis::FitBasis;

/// Frontend-neutral SCF options (`ScfOptions`) and their pure lowering to
/// `RhfConfig`, plus the named SCF defaults.
pub mod options;

// Documented by the module's own `//!` docs.
pub mod prepared;
pub use prepared::{EcpMolecule, PrepareOptions, PreparedAux, PreparedSystem};

/// Estimated noise floor of the SCF energy change and the advisory `energy_conv` warning (#410).
pub mod noise_floor;

/// Post-SCF one-electron property evaluation (dipole, charges, ESP).
pub mod properties;
// Documented by the module's own `//!` docs.
pub mod property_record;

/// COSMO conductor-like implicit solvation model.
pub mod cosmo;
pub mod cuest_route;
pub(crate) mod driver;
pub use driver::{closed_shell_level_shift_ramp, open_shell_level_shift_ramp};
/// J/K builder traits.
pub mod fock;
pub(crate) mod fock_assembly;
/// How a range-separated functional builds its short-range exchange.
pub use fock_assembly::RshSrExchange;
#[doc(hidden)]
pub use fock_assembly::{build_rsh_dfk_pair, RshKRequest};
#[doc(hidden)]
pub use fock_assembly::{dress_first_count_for_test, rsh_dress_first_count_for_test};
pub use fock_assembly::{resolve_jk_route, JkExchange, JkRoute};
#[cfg(test)]
mod ks_vxc_tests;
/// Which orbitals of an SCF result are occupied: the checks a correlated method
/// makes on its reference.
pub mod occupations;
/// Range-separated hybrid ω-tuning via the IP (ΔSCF Koopmans) condition.
pub mod omega_tuning;
/// Significant and density-screened shell-pair lists.
pub mod pairs;
/// QQR distance-dependent screening adapter for the SCF layer.
pub mod qqr;
/// Integral screening bounds: the [`screening::Bound`] trait and the Schwarz,
/// CSAM and CSB estimators.
pub mod screening;
/// Semi-canonical orbital transformation for frozen-core post-HF.
pub mod semicanonical;
/// The second-order singles energy of a ROHF reference.
pub mod singles;
pub use cosmo::{CosmoCavity, CosmoConfig, CosmoResult};
/// The density threshold the SCF exit gate applies, and its fallback.
pub mod density_target;
/// Integral-direct Coulomb (J) matrix builder.
pub mod direct_j;
/// Combined integral-direct J+K Fock builder.
pub mod direct_jk;
/// Integral-direct exchange (K) matrix builder.
pub mod direct_k;
/// Shell-quartet work distribution for integral-direct builds.
pub mod quartet_scatter;
/// MPI reduction helpers for distributed Fock matrix assembly.
pub mod reduce;
/// Re-export: [`EnginePool`](ferric_integrals::engine_pool::EnginePool) moved
/// down to `ferric-integrals` so integral-level code (schwarz, 3-index) can use
/// it too. Kept here so existing `ferric_scf::engine_pool::…` paths still work.
pub use ferric_integrals::engine_pool;
pub mod aurora;
pub mod basis2;
/// Analytic nuclear gradient of the COSX exchange energy (plain, and overlap-fitted via a Z-vector).
pub mod cosx_gradient;
/// COSX seminumerical exchange builder (grid-based K, overlap-fitted).
pub mod cosx_k;
/// Optional COSX SCF grid schedule (coarse grid early, production grid to convergence).
pub mod cosx_schedule;
/// The aux-major RI-JK tensors of several MPI ranks from one distributed fill.
pub mod df_aux_dist;
/// Cost estimate behind the DF-guess pre-stage decision.
/// Density-fitted Coulomb (J) matrix builder (RI-J).
pub mod df_j;
#[cfg(feature = "gpu")]
pub mod df_j_gpu;
/// Density-fitted exchange (K) matrix builder (RI-K).
pub mod df_k;
#[cfg(feature = "gpu")]
pub mod df_k_gpu;
pub mod df_k_nearby;
/// Pair-major, Schwarz-sparse dressed 3-index tensor shared by RI-J and DF-K.
pub mod df_pair;
/// DIIS convergence accelerator for SCF iterations.
pub mod diis;
/// Long-range (erf) electrostatics of the neutral molecule on one uniform grid.
pub mod grid_lr;
/// Initial guess generators: core Hamiltonian, SAD, read-in.
pub mod guess;
/// SCF precision ladder for the mixed J/K device kernels (`dfj-pack`,
/// `dfk-occ`): mixed only while the density moves, f64 exit.
pub mod jk_ladder;
/// LinK exchange builder: linear-scaling K via Schwarz-screened column lists.
pub mod link_k;
/// Agreeing a rank-local outcome over the ranks before a collective.
pub mod rank_agree;
pub mod split_rij;

/// In-core four-centre J/K: the AO ERIs of one geometry held in memory.
pub mod incore_jk;
pub mod rhf;
/// Newton-step RHF solver with exact orbital Hessian.
pub mod rhf_newton;
/// `scf_jk = "exact" | "rijk" | "rijcosx"`: one strict switch for how a
/// correlated method's reference SCF builds J and K.
pub mod scf_jk;
/// Fermi-smearing (fractional occupation) for metallic/near-degenerate systems.
pub mod smearing;
pub mod symmetric;
pub mod symmetric_open;
/// Unrestricted Hartree-Fock solver (α/β spin channels).
pub mod uhf;
pub use uhf::{solve_uhf, solve_uhf_fockmod, UhfConfig};
/// Constrained DFT solver: charge/spin constraints via Becke-weight operator.
pub mod cdft_driver;
pub use cdft_driver::{solve_cdft_uhf, solve_cdft_uhf_seeded, CdftResult, CdftSeed};
/// cDFT electronic coupling (H_ab) via the Wu–Van Voorhis scheme.
pub mod cdft_coupling;
pub use cdft_coupling::{coupling_hab, DiabaticState, HabResult};
/// Restricted open-shell Hartree-Fock solver (ROHF).
pub mod rohf;
pub use rohf::{solve_rohf, RohfConfig};
/// Rotation of MO coefficients by the shared Cayley transform.
pub(crate) mod cayley;
/// Nuclear gradients of density-fitted (RI-J / RI-K / RSH) two-electron
/// energies, routed by the builders the SCF recorded in `ScfResult::df_jk`.
pub mod df_gradient;
/// Analytical nuclear gradients for RHF, UHF, and ROHF.
pub mod gradient;
/// Maximum Overlap Method for tracking orbital character across SCF iterations.
pub mod mom;
mod newton_cg;
/// Augmented Hessian (AH) ROHF solver for difficult convergence cases.
pub mod rohf_ah;
/// Newton-step ROHF solver with f_xc kernel acceleration.
pub mod rohf_newton;
/// ROHF occupation guard: hole-swap lock, gradient guard, swap witness (F6).
pub(crate) mod rohf_occupation;
/// Second-order (trust-region AH) ROHF/ROKS on the exact orbital Hessian,
/// stepping from the current orbitals; the injected (periodic) path's
/// alternative to the DIIS loop.
pub mod rohf_trah;
/// Long-range exchange of a range-separated hybrid: COSX, and the anchored
/// exact correction.
pub mod rsh_lr;
/// Range-separated (SR/LR) exchange response for the orbital-Hessian matvecs.
pub mod rsh_response;
/// Short-range exchange of a range-separated hybrid by adaptively compressed
/// exchange between exact builds.
pub mod rsh_sr_ace;
pub use rsh_lr::{RshLrAnchor, RshLrExchange, RshLrRecord};
/// Internal stability analysis: is a converged SCF solution a minimum or a saddle?
pub mod stability;
/// Trust-region augmented-Hessian (TRAH) orbital optimization.
pub mod trah;
/// Newton-step UHF/UKS solver with coupled α/β orbital rotations.
pub mod uhf_newton;
pub use gradient::{rhf_gradient, rohf_gradient, uhf_gradient};
pub use stability::{
    rhf_external_stability, rhf_internal_stability, uhf_internal_stability, StabilityConfig,
    StabilityKind, StabilityResult, StabilitySkip, StabilityVerdict,
};
/// Closed-shell LDA XC on a grid fixed in space, with its nuclear gradient and
/// Hessian pieces (the opt-in fixed-grid KS Hessian of issue #407).
pub mod ks_fixed_grid;
/// Analytical nuclear gradients for Kohn-Sham DFT (XC + grid response).
pub mod ks_gradient;
/// Closed-shell KS Z-vector: orbital-relaxation term of a post-SCF quantity's
/// nuclear gradient.
pub mod zvector_ks;
pub use ks_gradient::ks_gradient_closed;
/// Harmonic vibrational frequencies from finite-difference Hessian.
pub mod frequencies;
/// Per-step records, last geometry, and resume files of the geometry drivers.
pub mod geom_restart;
/// Analytic RHF, UHF and ROHF second derivatives (Hessian); needs libint2 with
/// second derivatives (`LIBINT2_MAX_DERIV_ORDER >= 2`) for the four-centre terms.
pub mod hessian;
/// Analytic RHF Hessian for RI-J (derivation in the module doc); the RI-K
/// counterpart, which combines with it, is `hessian_df_k`.
#[doc(hidden)]
pub mod hessian_df;
/// Analytic RHF Hessian pieces for RI-K exchange (derivation in the module doc).
#[doc(hidden)]
pub mod hessian_df_k;
/// Fourth-order stencil of the first-derivative DF integral blocks: the
/// `(P|μν)` and `(P|Q)` second derivatives of the RI Hessian.
#[doc(hidden)]
pub mod hessian_df_stencil;
pub mod hessian_ecp;
mod hessian_field;
mod hessian_smeared;
/// Harmonic infrared intensities from dipole derivatives along the normal modes.
pub mod infrared;
pub mod irc;
pub mod md;
pub use md::{run_aimd, AimdConfig, AimdResult, ScfCorrection, ScfForceProvider};
/// Geometry optimization via L-BFGS with energy/gradient convergence.
pub mod optimize;
pub mod raw_handoff;
pub mod response_jk;
pub mod saddle;
/// Rigid-rotor / harmonic-oscillator thermochemistry from harmonic frequencies.
pub mod thermo;
pub mod warm_start;
pub use frequencies::{harmonic_frequencies, FrequencyConfig, FrequencyReference, FrequencyResult};
/// Continuous Fast Multipole Method (CFMM) for long-range Coulomb.
///
/// CORRECT BUT NOT PRODUCTION — still gated behind the off-by-default
/// `cfmm-incomplete` feature.
///
/// The integral kernels that used to be unimplemented stubs (returning an
/// identically-zero J) are now implemented and cross-checked against
/// independent constructions: in the trivial all-near-field limit `CfmmJ`
/// reproduces the direct/dense J to ~1e-14, and with the far field engaged
/// on alkane_10/STO-3G it agrees to 8.2e-5 against max|J| = 24.5.
///
/// The gate REMAINS because correctness is not the only bar for a public
/// `JBuilder`:
///
/// * it is currently far SLOWER than [`direct_j::DirectJ`] (the near field is
///   an unscreened, unsymmetrized ordered-pair loop) — there is no measured
///   scaling benefit, so nothing should select it for performance;
/// * the well-separatedness test, while now extent-aware, has only been
///   validated on compact bases (STO-3G / cc-pVDZ);
/// * the far field is flat (leaf-to-leaf M2L), with no hierarchical
///   M2M/L2L pass, so it does not yet have FMM's asymptotic behaviour.
///
/// See the `cfmm` module docs for the full status list.
#[cfg(feature = "cfmm-incomplete")]
pub mod cfmm;
pub mod polarizable;
// Documented by the module's own `//!` docs: an outer `///` here would make
// rustdoc resolve that file's intra-doc links in this (parent) scope.
pub mod qmmm;
pub use qmmm::{BoundaryChargeScheme, QmSelection, QmmmAtom, QmmmSystem};
/// Jacob's ladder solver: run a sequence of methods (HF→DFT→MP2→…) reusing orbitals.
pub mod ladder;
/// Machine-readable JSON Lines run logs, streamed per record.
pub mod runlog;
pub use ladder::{default_ladder, ksdft_ladder, solve_rhf_ladder, LadderResult, Rung, RungOutcome};

pub mod df_increments;
pub use df_increments::{solve_rhf_with_df_increments, DfIncrementsResult};

// Documented by the module's own `//!` docs.
pub mod x2c;
