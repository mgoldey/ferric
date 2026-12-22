//! Analytic RHF and UHF second derivatives (Hessian).
//!
//! The full (3N × 3N) Cartesian Hessian, Hartree/Bohr², row/column index
//! `3·atom + xyz`, is assembled from five terms, following PySCF
//! `hessian/rhf.py` term by term (ferric conventions: Bohr, closed-shell
//! `D = 2 C_occ C_occᵀ`, `W = 2 Σ_i ε_i C_i C_iᵀ`, `G(D) = J(D) − ½K(D)`):
//!
//! | term | formula | PySCF |
//! |---|---|---|
//! | 1 nuclear repulsion | `∂²V_nn/∂x∂y` | `hess_nuc` |
//! | 2 skeleton 1e | `Σ D_μν ∂²(T+V)_μν/∂x∂y`, V differentiated w.r.t. both basis centres AND every nucleus | `_partial_hess_ejk` (`hcore_deriv` part of `e1`) |
//! | 3 overlap | `−Σ W_μν ∂²S_μν/∂x∂y` | `_partial_hess_ejk` (`s1aa`/`s1ab` part of `e1`) |
//! | 4 skeleton 2e | `Σ Γ_μνλσ ∂²(μν\|λσ)/∂x∂y`, `Γ = ½D_μνD_λσ − ¼D_μλD_νσ` | `_partial_hess_ejk` (`ej − ek`) |
//! | 5 response | `4 Σ_pi F^x_pi U^y_pi − 4 Σ_pi S^x_pi ε_i U^y_pi − 2 Σ_ij S^x_ij ε^y_ij` | `hess_elec` |
//!
//! Terms 1–4 are the "skeleton": the second derivative at FIXED AO density
//! and energy-weighted density. Term 5 is the orbital relaxation, with MO-basis
//! first-order matrices `F^x = Cᵀ (∂h/∂x + G^x(D)) C_occ` (`make_h1`: the
//! first-derivative Fock matrix at fixed D, `G^x` from ERI first derivatives),
//! `S^x = Cᵀ ∂S/∂x C_occ`, and the coupled-perturbed HF solution (`solve_mo1`
//! → `cphf.solve_withs1`):
//!
//! ```text
//!   U^x_ij = −½ S^x_ij                                    (occupied block, fixed)
//!   (ε_a − ε_i) U^x_ai + G(D1(U^x))_ai = −(F^x_ai − ε_i S^x_ai + G(D_oo^x)_ai)
//!   D1(U) = 2 (C_v U_vo C_oᵀ + h.c.),   D_oo^x = −2 C_o S^x_oo C_oᵀ
//!   ε^x_ij = F^x_ij + G(D^x)_ij − ½ S^x_ij (ε_i + ε_j),  D^x = D_oo^x + D1(U^x_vo)
//! ```
//!
//! solved for each perturbation by preconditioned conjugate gradient on the
//! (symmetric positive definite at a stable RHF minimum) orbital Hessian. The
//! perturbations run in lockstep blocks, so each iteration builds `G` of every
//! still-running perturbation in one exact four-centre quartet pass
//! (`crate::rhf::build_multi_jk_with_pool_homogeneous`).
//!
//! # UHF
//!
//! [`uhf_hessian`](crate::hessian::uhf_hessian) is the same five terms with per-spin quantities, following
//! PySCF `hessian/uhf.py` (`_partial_hess_ejk`, `make_h1`, `solve_mo1` →
//! `ucphf.solve`, `hess_elec`). With `D = D_α + D_β`,
//! `W = Σ_σ Σ_i ε_σi C_σi C_σiᵀ` and unit occupations:
//!
//! ```text
//!   skeleton 1e / overlap: D and W as above (same contractions as RHF)
//!   skeleton 2e: Γ = ½ D_μν D_λσ − ½ (D^α_μλ D^α_νσ + D^β_μλ D^β_νσ)
//!   F^x_σ = Cσᵀ (∂h/∂x + J^x(D) − K^x(D_σ)) Cσ_occ
//!   v_σ(D1_α, D1_β) = J(D1_α + D1_β) − K(D1_σ),   D1_σ(U) = C_σv U_σ C_σoᵀ + h.c.
//!   (ε_σa − ε_σi) U^x_σai + v_σ(D1(U^x))_ai = −(F^x_σai − ε_σi S^x_σai + v_σ(D_oo^x)_ai)
//!   R[x, y] = Σ_σ [2 Σ_pi (F^x − S^x ε)_σpi U^y_σpi − Σ_ij S^x_σij ε^y_σij]
//! ```
//!
//! The α and β rotations are ONE coupled linear system (the Coulomb term of
//! `v_σ` carries both spins), solved together by the same conjugate gradient
//! on the stacked `(U_α, U_β)` vector. A closed-shell UHF reproduces the RHF
//! Hessian term by term (`D_α = D_β = D/2`, `U_α = U_β`), which is the
//! exactness anchor in `tests/uhf_hessian_fd.rs`.
//!
//! External point charges (QM/MM, fixed in space) are supported for the QM–QM
//! block: the charge–nucleus repulsion Hessian, the basis/nucleus second
//! derivatives of the charge attraction (the charge-centre blocks libint2
//! writes are discarded), and ∂V_ext/∂x in the CPHF Fock derivative.
//!
//! Gaussian-smeared external charges (QM/MM, `smeared_charges`) are supported
//! for the QM–QM block as well (see `crate::hessian_smeared`): the closed-form
//! smeared charge–nucleus Hessian, a stencil of the first-derivative
//! three-centre blocks for `Σ D ∂²V/∂x∂y`, and `∂V/∂x` in `F^x`.
//!
//! A uniform external field is supported too (see `crate::hessian_field`):
//! the field–nuclear energy is linear in the coordinates (zero Hessian) and
//! the electronic `E·r` dipole integrals are differentiated by a fourth-order
//! stencil on the integrals themselves (libint2 here has no `emultipole1`
//! derivatives), feeding both the skeleton 1e term and `F^x`.
//!
//! Effective core potentials are supported (see `crate::hessian_ecp`): the
//! skeleton `Σ D ∂²V_ECP` is a fourth-order stencil of the first-derivative
//! ECP blocks and `∂V_ECP/∂x` joins `F^x`. The availability probe accepts the
//! default quadrature backend only: on `FERRIC_ECP_BACKEND=libecpint` the
//! ECP skeleton is noise-dominated and carries a bias (2.76e-6 Ha/Bohr² on
//! Ag2/aug-cc-pVDZ-PP against a 5e-7 bar), so `Auto` frequencies fall back to
//! finite differences and `Analytic` is an error. `system_refusal` also runs
//! inside the Hessian entry points (`check_supported`), so
//! `rhf_hessian_parts` and `uhf_hessian_parts` refuse libecpint too; only
//! `ecp_skeleton_hessian` still runs on the active backend.
//!
//! # ROHF
//!
//! [`rohf_hessian`](crate::hessian::rohf_hessian) / [`rohf_hessian_parts`](crate::hessian::rohf_hessian_parts) (module `hessian::rohf`, which
//! carries the derivation) evaluate the full ROHF Hessian from a converged
//! [`crate::rohf::solve_rohf`] result: the skeleton terms 1-4 (the UHF
//! skeleton with the ROHF `D_α`, `D_β` and the ROHF energy-weighted density
//! `W = sym(D_α F_α D_α + D_α F_β D_β)` of [`crate::gradient::rohf_gradient`],
//! NOT the UHF eigenvalue `W`) plus the orbital response: one coupled rotation
//! in the closed-virtual, open-virtual and closed-open blocks per nuclear
//! coordinate (commutator-form orbital Hessian, spin Focks in the overlap
//! terms) and `W^y` built from the AO densities and Focks. A semicanonicalized
//! result (`Spin::Unrestricted` carrying `rohf_spin_focks`) is mapped back to
//! ROHF orbitals first; [`uhf_hessian`](crate::hessian::uhf_hessian) refuses it, because its orbitals are
//! not a UHF stationary point. [`analytic_rohf_hessian_available`](crate::hessian::analytic_rohf_hessian_available) is the
//! pre-SCF probe.
//!
//! # Density-fitted J and K (RHF and UHF)
//!
//! Closed-shell RHF and UHF with RI-J (`df_j_aux` named), RI-K (`df_k_aux`
//! named) or both are analytic too, in `crate::hessian_df` (RI-J) and
//! `crate::hessian_df_k` (RI-K; derivations in their module docs). The fitted
//! energies replace the Coulomb and exchange skeletons, `J^x` and `K^x` replace
//! the matching parts of `F^x`, and the CPHF uses the SCF's own `DfJ` / `DfK`
//! for the matching parts of `G`; every other term and the solver are the
//! exact-integral ones. With both fitted no four-centre integral is
//! differentiated at all, but the one-electron and overlap second derivatives
//! still need a libint2 with second derivatives (so the probe answer is the
//! same as for the exact path). Second derivatives of the three- and two-index
//! integrals come from a stencil of their first-derivative blocks, so no new
//! libint2 derivative order is needed beyond the four-centre one the remaining
//! exact skeleton already uses. A metric with an eigenvalue below the DF-K cut
//! is refused with a typed error naming the count (RI-K: those are the modes
//! `DfK` drops, whose truncated energy this does not differentiate).
//!
//! Closed shell, the CPHF exchange: every density the RHF/RKS solve hands
//! `G` is `X C_oᵀ + C_o Xᵀ` (the rotation response `X = 2 C_v U`, the
//! occupied block `X = −C_o S_oo`), so `DfK` builds `L_P = B_P C_occ` once per
//! solve and the fitted K of all densities of a lockstep block in one pass
//! (`crate::df_k::DfK::build_factored_many`, `4 naux n² nocc` flops per
//! density instead of the density path's `4 naux n³`). UHF, UKS and ROHF do
//! the same per spin: each spin response density is
//! `X_σ C_σ,oᵀ + C_σ,o X_σᵀ` (ROHF: `C_σ,o = C[:, ..n_σ]` of its single orbital
//! set, `X_σ = (C U)[:, ..n_σ]` for the generator `U` of the MO density
//! change `U n_σ + n_σ Uᵀ`), so `L_P^σ = B_P C_σ,o` is built once per spin per
//! solve and each spin's K comes from one factored pass (UHF/UKS: over the
//! lockstep block; ROHF solves one coordinate at a time, one density per
//! pass).
//!
//! ROHF with RI: the ROHF energy is the UHF functional of the constrained
//! `(D_α, D_β)` with `X_α = C[:, ..n_α]`, `X_β = C[:, ..n_β]` of its single
//! orbital set, so the skeleton, `J^x` and the per-spin `K^x` are the UHF ones
//! with those factors; the commutator-form response of `hessian::rohf` then
//! applies the SCF's own `DfJ` (total response density) and `DfK` (per spin
//! response density) in place of the exact `G`, and the Focks and `W` it uses
//! are rebuilt with the same fitted builders.
//!
//! UHF: the Coulomb energy `½ dᵀ M d` depends on the TOTAL density only, so the
//! RI-J terms are the closed-shell ones with `D = D_α + D_β`; the exchange
//! energy is a sum of one channel per spin, `Σ_σ −½ L^σ·M L^σ` with
//! `X_σ = C_σ,occ`, over the shared metric inverse, with no cross-spin term; the
//! coupled α/β CPHF replaces its Coulomb part by `DfJ` on the total response
//! density and its exchange part by `DfK` on each spin's own response density
//! (derivation and closed-shell limit in `crate::hessian_df_k`).
//!
//! Scope: closed-shell RHF and UHF (any multiplicity) with exact four-centre
//! J/K, RI-J, RI-K or both fitted with the Coulomb operator, no external
//! potential for the fitted routes (an ECP composes with them: it lives in the
//! core Hamiltonian, so its skeleton and `∂V_ECP/∂x` enter the fitted route
//! through the same shared code); ROHF with exact four-centre
//! Coulomb J/K, or RI-J / RI-K / both (same fitting restrictions, and no
//! external potential; an ECP is supported). Everything else — Kohn-Sham (ROKS
//! included; the one exception is the opt-in entry point described below),
//! range-separated RI-K, RI combined with an external potential, COSX, ghost
//! atoms, solvation, polarizable embedding, fractional occupations, cDFT,
//! non-Coulomb operators, and for ROHF also external potentials
//! (validated for RHF/UHF only) — is refused with a typed error naming the
//! feature (the FD Hessian in [`crate::frequencies::harmonic_frequencies`]
//! covers those).
//!
//! The refusal of Kohn-Sham above applies to [`crate::hessian::rhf_hessian`]
//! and `Analytic`. The analytic KS Hessians are explicit library entry
//! points for closed-shell LDA or GGA (pure or global hybrid), exact or RI-J
//! Coulomb with exact or RI-K exchange:
//! [`crate::hessian::rks_fixed_grid_hessian`], on a grid frozen in space (no
//! Becke weight response, so not the surface the production KS gradient
//! differentiates), and the moving-grid variant
//! [`crate::hessian::rks_moving_grid_hessian`], on the production grid with
//! the Becke weight response (the derivative of the production KS gradient).
//! The moving-grid one is what `harmonic_frequencies` runs for a closed-shell
//! KS reference under `Auto` (where
//! [`crate::hessian::rks_moving_grid_hessian_available`] accepts the system;
//! finite differences otherwise) and under the explicit
//! [`crate::frequencies::HessianMethod::AnalyticMovingGrid`] (CLI and Python
//! `"analytic-moving-grid"`). The fixed-grid one is library-only.
//!
//! Second-derivative integrals need libint2 generated with
//! `LIBINT2_MAX_DERIV_ORDER >= 2` (conda-forge 2.13.1: AM ≤ 3, i.e. up to f
//! functions). Against a first-derivative libint2 the engine constructors
//! return a typed error; nothing panics.

use crate::gradient::deriv_walk::{self, shell_block_max_into, symmetrize_max};
use crate::gradient::{
    build_energy_weighted_density, build_energy_weighted_density_uhf, Gamma, GammaScratch,
    QuartetBlock, QuartetWalk, Weight,
};
#[cfg(test)]
use crate::gradient::{gamma, gamma_uhf, screened_quartets_with, sum_equivalent_perms};
use crate::hessian_df::RijMutants;
use crate::hessian_df_k::{RikMutants, UhfDfMutants};
use crate::hessian_ecp::{
    ecp_first_derivative_matrices, ecp_inconsistent, ecp_skeleton_hessian, has_ecp,
    MAX_L as MAX_ECP_HESSIAN_L,
};
use crate::hessian_field::{
    field_first_derivative_matrices, field_skeleton_hessian, nonzero_field,
};
use crate::hessian_smeared::{smeared_first_derivative_matrices, smeared_skeleton_hessian};
use crate::ks_fixed_grid::MoRows;
use crate::options::AuxBasis;
use crate::result::{ScfResult, Spin};
use crate::rhf::RhfConfig;
use crate::screening::SchwarzBounds;
use ferric_core::external_potential::PointCharge;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::{deriv2_pair_index, Engine};
use ferric_integrals::engine_pool::EnginePool;
use ferric_integrals::engine_pool::DF_ERI_PRECISION;
use ferric_integrals::ffi;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_integrals::shell_pairs::Triangle;
use ndarray::{s, Array1, Array2, ArrayView2};

mod rohf;
pub use rohf::{rohf_hessian, rohf_hessian_parts};
mod ks;
/// The XC Hessian pieces (moving grid), next to [`blocks`].
pub use ks::xc_blocks;
#[doc(hidden)]
pub use ks::{
    rks_fixed_grid_fock_residual, rks_fixed_grid_hessian_parts_with,
    rks_fixed_grid_hessian_parts_with_aux, rks_moving_grid_hessian_parts_with, KsFit, KsFits,
    KsFixedGridMutants, KsJFit,
};
pub use ks::{
    rks_fixed_grid_hessian, rks_fixed_grid_hessian_parts, rks_moving_grid_hessian,
    rks_moving_grid_hessian_available, rks_moving_grid_hessian_check,
    rks_moving_grid_hessian_parts, rks_moving_grid_hessian_preflight,
};
mod uks;
pub use uks::{
    analytic_frequencies_uks_moving_grid, uks_moving_grid_hessian,
    uks_moving_grid_hessian_available, uks_moving_grid_hessian_check,
    uks_moving_grid_hessian_parts, uks_moving_grid_hessian_preflight,
};
#[doc(hidden)]
pub use uks::{uks_fock_residual, uks_hessian_parts_with, uks_response_operator};
#[cfg(test)]
mod cpks_block_tests;
#[cfg(test)]
mod open_shell_k_tests;
mod uhf_df;
use uhf_df::{
    open_shell_two_electron, rohf_occupied_factors, uhf_hessian_parts_with, OpenShellDensities,
};

/// Skeleton 2e screen: a canonical quartet is skipped when `Q12·Q34·w <
/// HESS_2E_SCREEN`, `w` the pairwise bound of Γ ([`Gamma::weight`], at most
/// `max|D|²`). Conservative on purpose: the Schwarz bound bounds the
/// integral, not its second derivative, which carries extra exponent
/// factors; and the pairwise weight drops more quartets than the former
/// single `max|D|²` at the same threshold. Measured on butane/cc-pVDZ RHF
/// against an unscreened walk (2026-12-05): the former `max|D|²` screen at
/// 1e-15 erred by 1.3e-12 Ha/Bohr², the pairwise one by 1.6e-12 at 1e-15
/// and 5.8e-14 at this 1e-16, at the same cost.
const HESS_2E_SCREEN: f64 = 1e-16;

/// First-derivative Fock screen: skip when `Q12·Q34·w < FOCK1_SCREEN`, `w`
/// the pairwise density bound [`Weight::Linear`] (at most the former single
/// `max(|D^J|, k|D^K|)`). Butane/cc-pVDZ RHF against an unscreened walk
/// (2026-12-05, max |ΔG^x|): former single-max screen at 1e-14 9.7e-14,
/// pairwise at 1e-14 4.8e-13, at this 1e-15 7.8e-15, at the same cost.
const FOCK1_SCREEN: f64 = 1e-15;

/// Memory-plane prefixes of the Hessian's four-centre walks (`deriv_walk`).
const SKELETON_PLANE: &str = "SCF Hessian 2e skeleton";
const FOCK1_PLANE: &str = "SCF Hessian first-order Fock";
/// Memory plane of the CPHF lockstep block ([`cphf_block`]).
const CPHF_BLOCK_PLANE: &str = "SCF Hessian CPHF lockstep block";

/// Ceiling on the skeleton's band of `(3N, 3N)` group partials when the run's
/// budget would allow more: 64 MiB, the size of the at most 96 partials the
/// skeleton held before the bra-pair walk (a 100-atom Hessian: 93 partials of
/// 720 KB, where the budget's 512 MiB band would hold 745). The band sets only
/// how many partials are formed at once, never the fold order or a bit; a
/// molecule small enough to hold every group in it is unaffected (butane:
/// 14 KB partials).
const SKELETON_BAND_BYTES: usize = 64 << 20;

/// Bytes of one band of reduction partials of this run's Hessian walks and
/// CPHF block: the run's memory budget (`config`, then env, then auto) through
/// [`crate::reduce::resolve_band_bytes`].
fn hessian_band_bytes(config: &RhfConfig) -> usize {
    crate::reduce::resolve_band_bytes(crate::rhf::resolve_three_index_budget(
        config.three_index_budget_bytes,
    ))
}

/// `step`, rank-local steps of an analytic Hessian that sit before one of
/// its collectives (the skeleton and first-order Fock walks and their pool
/// charges, the RI terms, engine pools, the XC pieces), agreed over `ctx` in
/// one vote ([`crate::rank_agree::stage::HESSIAN_LOCAL`]): every rank gets
/// the result when every rank's step succeeded, else every rank an error, so
/// a rank whose own pool refused a charge never leaves while the others wait
/// in the CPHF's collectives. Every rank runs the same steps in the same
/// order, so the votes pair. On one rank, or without `mpi`, `step()` itself.
fn rank_local<T>(
    ctx: &ParallelContext,
    step: impl FnOnce() -> Result<T, FerricError>,
) -> Result<T, FerricError> {
    crate::rank_agree::agree_ok(ctx, step(), crate::rank_agree::stage::HESSIAN_LOCAL)
}

/// The SCF's RI-J builder for the Coulomb part of the CPHF `G` when the SCF
/// fitted J ([`df_j_builder`]), else `None`. A collective (its f32 decision
/// is agreed over `ctx`), so it runs after the [`rank_local`] steps before it.
fn fitted_coulomb(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    res: &ScfResult,
) -> Result<Option<crate::df_j::DfJ<'static>>, FerricError> {
    crate::gradient::active_df_route(res)
        .filter(|r| r.j_aux.is_some())
        .map(|r| df_j_builder(ctx, mol, prep, r))
        .transpose()
}

/// How a first-order Fock walk ([`first_order_ao`], [`deriv1_g_matrices`]) is
/// budgeted.
#[derive(Clone, Copy, Debug)]
struct Fock1Budget {
    /// Band bytes of the walk's group partials ([`hessian_band_bytes`]).
    band_bytes: usize,
    /// Charge the walk's accumulator and the returned first-order matrices
    /// here; `false` when the caller has charged that phase already (the RI-K
    /// route's `reserve_cphf_phase`, which counts the `G^x` accumulators, the
    /// Fock sets, `∂S/∂x` and `h1`).
    charge_outputs: bool,
}

impl Fock1Budget {
    /// The run's band, charging the outputs unless `charged_by_caller`.
    fn for_run(config: &RhfConfig, charged_by_caller: bool) -> Self {
        Fock1Budget {
            band_bytes: hessian_band_bytes(config),
            charge_outputs: !charged_by_caller,
        }
    }

    /// No run in hand (piece tests): the env/auto budget, outputs charged.
    fn unconfigured() -> Self {
        Fock1Budget {
            band_bytes: crate::reduce::default_band_bytes(),
            charge_outputs: true,
        }
    }
}

/// Integral threshold handed to `build_jk_with_pool` for the CPHF `G(D)` builds.
const CPHF_JK_THRESH: f64 = 1e-14;

/// CPHF convergence: max-abs residual of `A·U + b` (Hartree/Bohr units of the
/// right-hand side). The response term is linear in `U`, so the Hessian error
/// it leaves is ~`CPHF_TOL · |F^x| / gap`.
pub const CPHF_TOL: f64 = 1e-10;

/// CPHF iteration cap per perturbation; exceeding it is a typed error.
pub const CPHF_MAX_ITER: usize = 200;

/// A UHF result whose density differs from its own first `nocc_σ` MOs by more
/// than this (max-abs, per spin) is refused: the response assumes aufbau
/// occupations, and a MOM/excited-state result violates that by O(1), while
/// SCF convergence noise is orders of magnitude below it.
const OCC_CONSISTENCY_TOL: f64 = 1e-4;

/// A UHF result whose MOs leave an occupied-virtual Fock element
/// `max|C_occᵀ F_σ C_vir|` above this (per spin) is refused as non-stationary.
///
/// An ordinary exit returns the eigenvectors of its own F, so that block is
/// rounding: MEASURED at most 6.0e-15 over every state `uhf_hessian_fd.rs`
/// and `df_hessian_uhf.rs` hand the Hessian, whatever `density_conv` (a
/// loosely converged state shows up instead as MOs that miss D, which
/// `OCC_CONSISTENCY_TOL` refuses). Only MOs that are NOT F's eigenvectors
/// leave it finite — the semicanonical orbitals a UHF exit returns when its D
/// is not the aufbau state of F[D] (`uhf::exit_mos_building_density`), which
/// build D, so the consistency check alone passes them. Their block is the
/// true orbital gradient (MEASURED 8.6e-4..1.1e-3 for UKS-LDA SH/HCl+). The
/// response equations assume a stationary point, so refuse it. 1e-5 sits
/// nine orders above the canonical rounding and under every such gradient.
const STATIONARITY_TOL: f64 = 1e-5;

/// Per-term breakdown of the analytic RHF (or UHF, see [`UhfHessianParts`])
/// Hessian. Every matrix is 3N × 3N, Hartree/Bohr², index `3·atom + xyz`.
#[derive(Debug, Clone)]
pub struct RhfHessianParts {
    /// Term 1, `∂²V_nn`.
    pub nuclear: Array2<f64>,
    /// Term 2, `Σ D·∂²(T + V)` including the nuclear-centre derivatives of V.
    pub one_electron: Array2<f64>,
    /// Term 3, `−Σ W·∂²S`.
    pub overlap: Array2<f64>,
    /// Term 4, `Σ Γ(D)·∂²(μν|λσ)`.
    pub two_electron: Array2<f64>,
    /// Term 5, the CPHF orbital response, symmetrized.
    pub response: Array2<f64>,
    /// `max |R − Rᵀ|` of the response term BEFORE symmetrization. Terms 1–4 are
    /// symmetric by construction; the response is not (PySCF assembles one
    /// triangle and mirrors it), so this is zero only in exact arithmetic with
    /// a converged CPHF and is the analytic Hessian's internal consistency probe.
    pub response_asymmetry: f64,
    /// CPHF iterations per perturbation (length 3N; for UHF, of the coupled
    /// α/β solve).
    pub cphf_iterations: Vec<usize>,
    /// Largest final CPHF residual over all perturbations.
    pub cphf_max_residual: f64,
}

impl RhfHessianParts {
    /// Terms 1–4: the second derivative at fixed D and W.
    pub fn skeleton(&self) -> Array2<f64> {
        &self.nuclear + &self.one_electron + &self.overlap + &self.two_electron
    }

    /// The full Hessian, terms 1–5.
    pub fn total(&self) -> Array2<f64> {
        self.skeleton() + &self.response
    }
}

/// Per-term breakdown of the analytic UHF Hessian: the same five terms and
/// diagnostics as [`RhfHessianParts`], with `D = D_α + D_β`, the UHF `W` and
/// `Γ`, and the coupled α/β CPHF response (see the module doc).
pub type UhfHessianParts = RhfHessianParts;

/// Compute the full analytic RHF Hessian, (3N, 3N) in Hartree/Bohr².
///
/// `bounds` must be the Schwarz table for `op` on `prep`; `config` is the
/// configuration the SCF `rhf` was converged with (it is read only to refuse
/// unsupported features). See the module doc for scope.
pub fn rhf_hessian(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RhfConfig,
) -> Result<Array2<f64>, FerricError> {
    Ok(rhf_hessian_parts(ctx, mol, prep, op, bounds, rhf, config)?.total())
}

/// [`rhf_hessian`] with the per-term breakdown and CPHF diagnostics.
pub fn rhf_hessian_parts(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RhfConfig,
) -> Result<RhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(rhf.relativistic, "analytic Hessian")?;
    crate::symmetric::require_symmetry_off(config, "rhf_hessian")?;
    rhf_hessian_parts_with(
        ctx,
        mol,
        prep,
        op,
        bounds,
        rhf,
        config,
        &RijMutants::default(),
        &RikMutants::default(),
    )
}

/// [`rhf_hessian_parts`] with deliberately broken RI-J constructions (mutation
/// tests); `RijMutants::default()` is the production path.
#[allow(clippy::too_many_arguments)]
fn rhf_hessian_parts_with(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RhfConfig,
    mutants: &RijMutants,
    rik_mutants: &RikMutants,
) -> Result<RhfHessianParts, FerricError> {
    // Opt-in stage timing (`FERRIC_TIMING=1`), whole calls only.
    let mut phases = PhaseAccumulator::new().report_on_drop("RHF Hessian");
    let nocc = (mol.nelec() / 2) as usize;
    let band_bytes = hessian_band_bytes(config);
    let nuclear = nuclear_term(mol, config);
    // Everything up to the CPHF's first collective is this rank's alone.
    let (one_electron, overlap, two_electron, first, _cphf_charge, df_k, g) =
        rank_local(ctx, || {
            rhf_skeleton_and_first_order(
                ctx,
                (mol, prep, op, bounds),
                rhf,
                config,
                (mutants, rik_mutants),
                &mut phases,
            )
        })?;
    let t = phases.begin("CPHF");
    let df_j = fitted_coulomb(ctx, mol, prep, rhf)?;
    let g = g
        .with_band_bytes(band_bytes)
        .fitted(df_j, df_k, rik_mutants.cphf_swap_jk);
    let resp = cpks_response_with(&g, rhf, nocc, &first)?;
    phases.stop(t);
    g.report_phases("RHF CPHF inner phases");
    report_cphf_iterations("RHF", &resp);
    Ok(parts_from_terms(
        [nuclear, one_electron, overlap, two_electron],
        resp,
    ))
}

/// The rank-local part of [`rhf_hessian_parts_with`] (no collective): terms
/// 2-4, the first-order Fock matrices, the RI-K phase charge, the CPHF's
/// `DfK` and its unfitted two-electron builder.
#[allow(clippy::type_complexity)]
fn rhf_skeleton_and_first_order<'a>(
    ctx: &'a ParallelContext,
    (mol, prep, op, bounds): (&Molecule, &'a PreparedBasis, Operator, &'a SchwarzBounds),
    rhf: &ScfResult,
    config: &RhfConfig,
    (mutants, rik_mutants): (&RijMutants, &RikMutants),
    phases: &mut PhaseAccumulator,
) -> Result<
    (
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        FirstOrderAo,
        Option<ferric_core::memory::pool::Reservation>,
        Option<crate::df_k::DfK<'static>>,
        TwoElectronBuilder<'a>,
    ),
    FerricError,
> {
    check_supported(Reference::Rhf, mol, prep, op, bounds, rhf, config)?;
    let natoms = mol.atoms.len();
    let nocc = (mol.nelec() / 2) as usize;
    let d = rhf.density_r();
    let w = build_energy_weighted_density(rhf, nocc);
    let route = crate::gradient::active_df_route(rhf);
    let route_j = route.filter(|r| r.j_aux.is_some());
    let route_k = route.filter(|r| r.k_aux.is_some());
    let band_bytes = hessian_band_bytes(config);

    let extra = extra_charges(config);
    let t = phases.begin("1e + overlap skeleton");
    let one_electron =
        skeleton_hess_1e(prep, natoms, extra, d)? + extra_skeleton(mol, prep, config, d)?;
    let overlap = skeleton_hess_overlap(prep, natoms, &w)?;
    phases.stop(t);
    let t = phases.begin("RI-J / RI-K terms");
    let rij = route_j
        .map(|r| crate::hessian_df::rij_terms(mol, prep, r, d, mutants))
        .transpose()?;
    let rik = route_k
        .map(|r| {
            // D = X Xᵀ with X = √2 C_occ (the RI-K fit is built from the factor).
            let x = rik_occupied_factor(rhf, nocc, d)?;
            crate::hessian_df_k::rik_terms(mol, prep, r, &x, rik_mutants)
        })
        .transpose()?;
    // Charge the first-order Fock / CPHF phase that follows the RI-K terms.
    let _cphf_charge = match route_k {
        Some(r) => {
            let aux = r.k_aux.as_ref().ok_or_else(|| {
                FerricError::General(
                    "analytic RI-K Hessian: the SCF route has no RI-K basis".into(),
                )
            })?;
            let naux = aux.prepare(mol)?.nbasis();
            Some(crate::hessian_df_k::reserve_cphf_phase(
                natoms,
                prep.nbasis(),
                &[nocc],
                naux,
            )?)
        }
        None => None,
    };
    phases.stop(t);
    // Four-centre skeleton: only the parts of Gamma that stayed exact. RI-J
    // keeps Gamma_K = -1/4 D_mula D_nusg, RI-K keeps Gamma_J = 1/2 D_munu D_lasg;
    // with both fitted there is no four-centre term at all.
    let t = phases.begin("2e skeleton (ERI 2nd derivatives)");
    let mut two_electron = match (&rij, &rik) {
        (None, None) => skeleton_hess_2e(prep, op, bounds, natoms, &Gamma::rhf(d), band_bytes)?,
        (Some(_), None) => {
            let gam_k = Gamma::new().exchange(-0.25, d, d);
            skeleton_hess_2e(prep, op, bounds, natoms, &gam_k, band_bytes)?
        }
        (None, Some(_)) => {
            let gam_j = Gamma::new().coulomb(0.5, d, d);
            skeleton_hess_2e(prep, op, bounds, natoms, &gam_j, band_bytes)?
        }
        (Some(_), Some(_)) => Array2::<f64>::zeros((3 * natoms, 3 * natoms)),
    };
    phases.stop(t);
    if let Some(rij) = &rij {
        two_electron += &rij.skeleton;
    }
    if let Some(rik) = &rik {
        two_electron += &rik.skeleton;
    }

    let no_density = Array2::<f64>::zeros(d.dim());
    let spec = FockSpec {
        coulomb: if rij.is_some() { &no_density } else { d },
        exchange: if rik.is_some() { &no_density } else { d },
        k_scale: 0.5,
    };
    let t = phases.begin("first-order Fock (1e + ERI 1st derivs)");
    let fock1 = Fock1Budget::for_run(config, _cphf_charge.is_some());
    let mut first = first_order_ao(prep, op, bounds, natoms, extra, &[spec], fock1)?;
    if let Some(rij) = &rij {
        for (f, j) in first.f1[0].iter_mut().zip(&rij.first_order_j) {
            *f += j;
        }
    }
    if let Some(rik) = &rik {
        for (f, k) in first.f1[0].iter_mut().zip(&rik.first_order_fock) {
            *f += k;
        }
    }
    add_extra_first_order(&mut first, mol, prep, config)?;
    phases.stop(t);
    let df_k = route_k
        .filter(|_| !rik_mutants.cphf_exact_k)
        .map(|r| df_k_builder(mol, prep, r))
        .transpose()?;
    let g = TwoElectronBuilder::new(ctx, prep, bounds)?;
    Ok((
        one_electron,
        overlap,
        two_electron,
        first,
        _cphf_charge,
        df_k,
        g,
    ))
}

/// The `DfJ` the SCF used (same auxiliary basis, operator and budget; the
/// Cholesky factor of the same metric), for the Coulomb part of the CPHF `G`.
///
/// The f32 decision is agreed over `ctx` ([`crate::df_j::DfJ::new_with_precision_on`]):
/// the budget is each rank's own, and a KS SCF's can differ between ranks
/// (its cgroup ceiling is taken less this rank's own XC plan).
fn df_j_builder(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    route: &crate::result::DfJkRoute,
) -> Result<crate::df_j::DfJ<'static>, FerricError> {
    let name = route.j_aux.as_ref().ok_or_else(|| {
        FerricError::General("analytic RI-J Hessian: the SCF route has no RI-J basis".into())
    })?;
    let dfbs = name.prepare(mol)?;
    // The CPHF response J reads the integrals at the SCF's RI-J precision.
    crate::df_j::DfJ::new_with_precision_on(
        Some(ctx),
        route.op,
        prep,
        &dfbs,
        route.budget_bytes,
        route.ri_j_precision,
    )
}

/// The `DfK` the SCF used (same auxiliary basis, operator and budget), for the
/// exchange part of the CPHF `G`. Its density path (`KBuilder::build`) takes any
/// symmetric matrix, as the response densities are not positive semidefinite.
/// Stored at the precision the SCF's DF-K was (`route.ri_k_precision`), so the
/// CPHF exchange response is the SCF's own exchange operator.
fn df_k_builder(
    mol: &Molecule,
    prep: &PreparedBasis,
    route: &crate::result::DfJkRoute,
) -> Result<crate::df_k::DfK<'static>, FerricError> {
    let name = route.k_aux.as_ref().ok_or_else(|| {
        FerricError::General("analytic RI-K Hessian: the SCF route has no RI-K basis".into())
    })?;
    let dfbs = name.prepare(mol)?;
    crate::df_k::DfK::new_with_precision(
        route.op,
        prep,
        &dfbs,
        route.budget_bytes,
        route.ri_k_precision,
    )
}

/// Compute the full analytic UHF Hessian, (3N, 3N) in Hartree/Bohr².
///
/// `uhf` is a converged [`crate::uhf::solve_uhf`] result for `mol` (any
/// multiplicity; α/β occupations from `mol.multiplicity`, aufbau). `bounds`
/// and `config` as for [`rhf_hessian`]. See the module doc for the equations
/// and scope.
pub fn uhf_hessian(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    uhf: &ScfResult,
    config: &RhfConfig,
) -> Result<Array2<f64>, FerricError> {
    Ok(uhf_hessian_parts(ctx, mol, prep, op, bounds, uhf, config)?.total())
}

/// [`uhf_hessian`] with the per-term breakdown and CPHF diagnostics.
pub fn uhf_hessian_parts(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    uhf: &ScfResult,
    config: &RhfConfig,
) -> Result<UhfHessianParts, FerricError> {
    crate::x2c::refuse_relativistic(uhf.relativistic, "analytic Hessian")?;
    uhf_hessian_parts_with(
        ctx,
        mol,
        prep,
        op,
        bounds,
        uhf,
        config,
        &RijMutants::default(),
        &RikMutants::default(),
        &UhfDfMutants::default(),
    )
}

/// Building blocks of the ROHF Hessian that the integration tests contract with
/// deliberately wrong inputs (mutation tests): the frozen-density skeleton
/// (terms 1-4) and the response with a deliberate defect. NOT public API:
/// hidden from the docs, no stability promise. [`rohf_hessian`] is the entry point.
#[doc(hidden)]
pub mod rohf_support {
    use super::*;

    pub use super::rohf::{
        rohf_hessian_parts_df_mutated, rohf_hessian_parts_mutated, RohfMutation,
    };

    /// The fixed-density inputs of the ROHF skeleton (terms 1-4): the total and
    /// per-spin densities and the energy-weighted density. Public (hidden) so the
    /// tests can hand the skeleton deliberately wrong inputs (mutation tests); the
    /// production path builds it from the SCF result in `rohf_skeleton_parts`.
    #[derive(Debug, Clone)]
    pub struct RohfSkeletonDensities {
        /// `D = D_α + D_β`, contracted with the one-electron second derivatives
        /// and the Coulomb half of Γ.
        pub d_total: Array2<f64>,
        /// `D_α = C_closed C_closedᵀ + C_open C_openᵀ`, the exchange half of Γ.
        pub d_alpha: Array2<f64>,
        /// `D_β = C_closed C_closedᵀ`, the exchange half of Γ.
        pub d_beta: Array2<f64>,
        /// `W = sym(D_α F_α D_α + D_α F_β D_β)`, contracted with `∂²S`.
        pub w: Array2<f64>,
    }

    /// Terms 1-4 of the ROHF Hessian (the second derivative at FIXED AO densities
    /// and fixed energy-weighted density), plus the inputs they were built from.
    /// The orbital response (term 5) is NOT part of this: it is added by
    /// `rohf_hessian_parts`.
    #[derive(Debug, Clone)]
    pub struct RohfSkeletonParts {
        /// Term 1, `∂²V_nn`.
        pub nuclear: Array2<f64>,
        /// Term 2, `Σ D·∂²(T + V)`.
        pub one_electron: Array2<f64>,
        /// Term 3, `−Σ W·∂²S`.
        pub overlap: Array2<f64>,
        /// Term 4, `Σ Γ_UHF(D, D_α, D_β)·∂²(μν|λσ)`.
        pub two_electron: Array2<f64>,
        /// The densities and `W` the terms were contracted with.
        pub densities: RohfSkeletonDensities,
    }

    impl RohfSkeletonParts {
        /// Terms 1-4.
        pub fn skeleton(&self) -> Array2<f64> {
            &self.nuclear + &self.one_electron + &self.overlap + &self.two_electron
        }
    }

    /// The ROHF skeleton (terms 1-4) from a converged [`crate::rohf::solve_rohf`]
    /// result. NOT a Hessian: the orbital response is missing here (it is added
    /// by `rohf_hessian_parts`).
    ///
    /// The ROHF densities are `D_β = C_c C_cᵀ`, `D_α = D_β + C_o C_oᵀ`, and the
    /// energy-weighted density is the one [`crate::gradient::rohf_gradient`] uses,
    /// `W = sym(D_α F_α D_α + D_α F_β D_β)` from the converged spin Focks. It is
    /// NOT the UHF eigenvalue form ([`build_energy_weighted_density_uhf`]), which
    /// has no meaning for a single orbital set with two Fock matrices.
    ///
    /// The two-electron skeleton reuses the UHF Γ with these densities: the ROHF
    /// energy is the UHF functional evaluated on a constrained `(D_α, D_β)`.
    pub fn rohf_skeleton_parts(
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        rohf: &ScfResult,
        config: &RhfConfig,
    ) -> Result<RohfSkeletonParts, FerricError> {
        check_supported(Reference::Rohf, mol, prep, op, bounds, rohf, config)?;
        let (da, db) = uhf_spin_densities_for(Reference::Rohf, rohf)?;
        let w = crate::gradient::rohf_energy_weighted_density(rohf)?;
        let densities = RohfSkeletonDensities {
            d_total: da + db,
            d_alpha: da.clone(),
            d_beta: db.clone(),
            w,
        };
        rohf_skeleton_from_densities(mol, prep, op, bounds, config, densities)
    }

    /// [`rohf_skeleton_parts`] for a density-fitted SCF: the four-centre
    /// two-electron skeleton is NOT built (it is replaced by the fitted terms of
    /// `hessian::rohf`, so the term is returned as zeros).
    pub(in crate::hessian) fn rohf_skeleton_without_two_electron(
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        rohf: &ScfResult,
        config: &RhfConfig,
    ) -> Result<RohfSkeletonParts, FerricError> {
        check_supported(Reference::Rohf, mol, prep, op, bounds, rohf, config)?;
        let (da, db) = uhf_spin_densities_for(Reference::Rohf, rohf)?;
        let w = crate::gradient::rohf_energy_weighted_density(rohf)?;
        let densities = RohfSkeletonDensities {
            d_total: da + db,
            d_alpha: da.clone(),
            d_beta: db.clone(),
            w,
        };
        rohf_skeleton_from_densities_with(mol, prep, op, bounds, config, densities, false)
    }

    /// `rohf_skeleton_parts` with caller-supplied densities and `W` (the
    /// support checks are the caller's). Exists so that tests can contract the
    /// same machinery with deliberately wrong inputs.
    pub fn rohf_skeleton_from_densities(
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        config: &RhfConfig,
        densities: RohfSkeletonDensities,
    ) -> Result<RohfSkeletonParts, FerricError> {
        rohf_skeleton_from_densities_with(mol, prep, op, bounds, config, densities, true)
    }

    fn rohf_skeleton_from_densities_with(
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        config: &RhfConfig,
        densities: RohfSkeletonDensities,
        with_two_electron: bool,
    ) -> Result<RohfSkeletonParts, FerricError> {
        let natoms = mol.atoms.len();
        let extra = extra_charges(config);
        let d = &densities.d_total;
        let nuclear = nuclear_term(mol, config);
        let one_electron =
            skeleton_hess_1e(prep, natoms, extra, d)? + extra_skeleton(mol, prep, config, d)?;
        let overlap = skeleton_hess_overlap(prep, natoms, &densities.w)?;
        let (da, db) = (&densities.d_alpha, &densities.d_beta);
        let two_electron = if with_two_electron {
            skeleton_hess_2e(
                prep,
                op,
                bounds,
                natoms,
                &Gamma::uhf(d, da, db),
                hessian_band_bytes(config),
            )?
        } else {
            Array2::zeros((3 * natoms, 3 * natoms))
        };
        Ok(RohfSkeletonParts {
            nuclear,
            one_electron,
            overlap,
            two_electron,
            densities,
        })
    }
}

/// RI-J Hessian building blocks that the integration tests drive with
/// deliberately broken constructions. NOT public API.
#[doc(hidden)]
pub mod rij_support {
    use super::*;
    pub use crate::hessian_df::{
        auto_conditioning_gate, exchange_metric_conditioning, exchange_spectrum_conditioning,
        probe_exchange_metric, probe_metric, rij_first, rij_terms, rij_terms_with_aux, RijFirst,
        RijMutants, RijTerms,
    };
    pub use crate::hessian_df_k::{
        rik_channel_terms, rik_channel_terms_with_aux, rik_first, rik_terms, rik_terms_with_aux,
        RikChannel, RikChannelFock, RikChannelTerms, RikFirst, RikMutants, RikTerms, UhfDfMutants,
        RIK_ALPHA_SPIN,
    };

    /// Run `f` with `∂V_ECP/∂x` left out of the first-order Fock matrices
    /// `F^x` of the CPHF response (the ECP skeleton term stays): the
    /// dropped-term negative control of the ECP Hessian suite. Thread-local,
    /// and restored on return.
    pub fn with_ecp_first_order_dropped<R>(f: impl FnOnce() -> R) -> R {
        let prev = ECP_FIRST_ORDER_DROPPED.with(|c| c.replace(true));
        let out = f();
        ECP_FIRST_ORDER_DROPPED.with(|c| c.set(prev));
        out
    }

    /// [`uhf_hessian_parts`] with the density-fitting constructions of the
    /// three mutant sets applied.
    #[allow(clippy::too_many_arguments)]
    pub fn uhf_hessian_parts_mutated(
        ctx: &ParallelContext,
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        uhf: &ScfResult,
        config: &RhfConfig,
        rij: &RijMutants,
        rik: &RikMutants,
        uhf_mutants: &UhfDfMutants,
    ) -> Result<UhfHessianParts, FerricError> {
        uhf_hessian_parts_with(
            ctx,
            mol,
            prep,
            op,
            bounds,
            uhf,
            config,
            rij,
            rik,
            uhf_mutants,
        )
    }

    /// Exact four-centre J skeleton `Σ ½ D_μν D_λσ ∂²(μν|λσ)` at fixed `d`
    /// (the term the RI-J skeleton replaces), for the exactness anchors.
    pub fn exact_j_skeleton(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        exact_j_skeleton_in_band(
            prep,
            op,
            bounds,
            natoms,
            d,
            crate::reduce::default_band_bytes(),
        )
    }

    /// [`exact_j_skeleton`] with the run's band bytes `band_bytes` (what the
    /// drivers pass from `hessian_band_bytes(config)`).
    pub fn exact_j_skeleton_in_band(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
        band_bytes: usize,
    ) -> Result<Array2<f64>, FerricError> {
        skeleton_hess_2e(
            prep,
            op,
            bounds,
            natoms,
            &Gamma::new().coulomb(0.5, d, d),
            band_bytes,
        )
    }

    /// The RHF first-order `∂S/∂x` and Fock matrices at fixed `d` (exact J and
    /// K), as the exact-route driver builds them: `charged_by_caller` = what
    /// the RI-K route passes (its `reserve_cphf_phase` counts the outputs).
    /// Returns the Fock matrices.
    pub fn exact_first_order_fock(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
        charged_by_caller: bool,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let spec = FockSpec {
            coulomb: d,
            exchange: d,
            k_scale: 0.5,
        };
        let budget = Fock1Budget {
            band_bytes: crate::reduce::default_band_bytes(),
            charge_outputs: !charged_by_caller,
        };
        let mut first = first_order_ao(prep, op, bounds, natoms, &[], &[spec], budget)?;
        Ok(first.f1.remove(0))
    }

    /// Exact four-centre `J^x` (AO matrices, one per coordinate) at fixed `d`.
    pub fn exact_j_first_order(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let zero = Array2::<f64>::zeros(d.dim());
        let spec = FockSpec {
            coulomb: d,
            exchange: &zero,
            k_scale: 0.0,
        };
        Ok(deriv1_g_matrices(
            prep,
            op,
            bounds,
            natoms,
            &[spec],
            Fock1Budget::unconfigured(),
        )?
        .remove(0))
    }

    /// [`rhf_hessian_parts`] with one of the [`RijMutants`] applied.
    #[allow(clippy::too_many_arguments)]
    pub fn rhf_hessian_parts_mutated(
        ctx: &ParallelContext,
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        rhf: &ScfResult,
        config: &RhfConfig,
        mutants: &RijMutants,
    ) -> Result<RhfHessianParts, FerricError> {
        rhf_hessian_parts_with(
            ctx,
            mol,
            prep,
            op,
            bounds,
            rhf,
            config,
            mutants,
            &RikMutants::default(),
        )
    }

    /// [`rhf_hessian_parts`] with one of the [`RikMutants`] applied.
    #[allow(clippy::too_many_arguments)]
    pub fn rhf_hessian_parts_rik_mutated(
        ctx: &ParallelContext,
        mol: &Molecule,
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        rhf: &ScfResult,
        config: &RhfConfig,
        mutants: &RikMutants,
    ) -> Result<RhfHessianParts, FerricError> {
        rhf_hessian_parts_with(
            ctx,
            mol,
            prep,
            op,
            bounds,
            rhf,
            config,
            &RijMutants::default(),
            mutants,
        )
    }

    /// Exact four-centre K skeleton `-1/4 sum D_mula D_nusg d2(munu|lasg)` at fixed `d`.
    pub fn exact_k_skeleton(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        skeleton_hess_2e(
            prep,
            op,
            bounds,
            natoms,
            &Gamma::new().exchange(-0.25, d, d),
            crate::reduce::default_band_bytes(),
        )
    }

    /// Exact four-centre `-1/2 K^x` (the exchange part of `F^x`, AO matrices).
    pub fn exact_k_first_order(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let zero = Array2::<f64>::zeros(d.dim());
        let spec = FockSpec {
            coulomb: &zero,
            exchange: d,
            k_scale: 0.5,
        };
        Ok(deriv1_g_matrices(
            prep,
            op,
            bounds,
            natoms,
            &[spec],
            Fock1Budget::unconfigured(),
        )?
        .remove(0))
    }
}

/// Symmetrize the response and bundle the five terms.
fn parts_from_terms(skeleton: [Array2<f64>; 4], resp: ResponseTerm) -> RhfHessianParts {
    let [nuclear, one_electron, overlap, two_electron] = skeleton;
    let (response, response_asymmetry) = symmetrize(&resp.raw);
    RhfHessianParts {
        nuclear,
        one_electron,
        overlap,
        two_electron,
        response,
        response_asymmetry,
        cphf_iterations: resp.iterations,
        cphf_max_residual: resp.max_residual,
    }
}

/// `[nocc_α, nocc_β]` from the molecule's charge and multiplicity, the same
/// rule as [`crate::gradient::uhf_gradient`].
fn uhf_occupations(mol: &Molecule) -> [usize; 2] {
    let nelec = mol.nelec() as i64;
    let two_s = mol.multiplicity as i64 - 1;
    [
        ((nelec + two_s) / 2) as usize,
        ((nelec - two_s) / 2) as usize,
    ]
}

fn uhf_spin_densities(uhf: &ScfResult) -> Result<(&Array2<f64>, &Array2<f64>), FerricError> {
    uhf_spin_densities_for(Reference::Uhf, uhf)
}

fn uhf_spin_densities_for(
    reference: Reference,
    res: &ScfResult,
) -> Result<(&Array2<f64>, &Array2<f64>), FerricError> {
    let db = res.density_beta.as_ref().ok_or_else(|| {
        refusal(
            reference,
            &format!("a {} result without a β density", reference.label()),
        )
    })?;
    Ok((&res.density_alpha, db))
}

/// Which SCF reference a Hessian differentiates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reference {
    Rhf,
    Uhf,
    Rohf,
}

impl Reference {
    fn label(self) -> &'static str {
        match self {
            Reference::Rhf => "RHF",
            Reference::Uhf => "UHF",
            Reference::Rohf => "ROHF",
        }
    }

    fn scope(self) -> &'static str {
        match self {
            Reference::Rhf => "closed-shell RHF with exact four-centre J/K, RI-J and/or RI-K",
            Reference::Uhf => "UHF of any multiplicity with exact J/K, RI-J and/or RI-K",
            Reference::Rohf => "ROHF with exact J/K, RI-J and/or RI-K",
        }
    }
}

/// Refuse, before any SCF, a configuration or operator the analytic RHF
/// Hessian does not implement. [`rhf_hessian`] repeats this and adds the
/// checks that need the molecule, basis and converged result.
pub fn rhf_hessian_preflight(op: Operator, config: &RhfConfig) -> Result<(), FerricError> {
    preflight(Reference::Rhf, op, config)
}

/// [`rhf_hessian_preflight`] for the analytic UHF Hessian (the same
/// configuration checks; the refusal names UHF).
pub fn uhf_hessian_preflight(op: Operator, config: &RhfConfig) -> Result<(), FerricError> {
    preflight(Reference::Uhf, op, config)
}

/// [`rhf_hessian_preflight`] for the analytic ROHF Hessian (the same
/// configuration checks plus the external-potential refusal).
pub fn rohf_hessian_preflight(op: Operator, config: &RhfConfig) -> Result<(), FerricError> {
    preflight(Reference::Rohf, op, config)
}

fn preflight(reference: Reference, op: Operator, config: &RhfConfig) -> Result<(), FerricError> {
    match preflight_problem(reference, op, config)? {
        Some(what) => Err(refusal(reference, &what)),
        None => Ok(()),
    }
}

fn preflight_problem(
    reference: Reference,
    op: Operator,
    config: &RhfConfig,
) -> Result<Option<String>, FerricError> {
    if let Some(what) = operator_refusal(op) {
        return Ok(Some(what));
    }
    if config.xc.is_some() {
        return Ok(Some(xc_refusal(reference).to_string()));
    }
    if let Some(what) = config_refusal(config)? {
        return Ok(Some(what.to_string()));
    }
    Ok(reference_config_refusal(reference, config).map(str::to_string))
}

/// Why a Hartree-Fock Hessian refuses a Kohn-Sham configuration, naming where
/// the KS Hessian lives for that reference. Closed shell: the analytic
/// moving-grid KS Hessian (`rks_moving_grid_hessian`). UKS: the analytic
/// moving-grid UKS Hessian (`uks_moving_grid_hessian`) for LDA/GGA pure or
/// global hybrids, with other functionals on `"fd"`. ROKS: no analytic Hessian
/// exists (ROKS frequencies are central differences of the analytic gradient),
/// so the refusal says so rather than letting a ROKS request be read as merely
/// misrouted. Without
/// this refusal the UHF/ROHF Hessian would differentiate the Hartree-Fock
/// energy at the KS orbitals and return a wrong Hessian silently.
fn xc_refusal(reference: Reference) -> &'static str {
    match reference {
        Reference::Rhf => {
            "Kohn-Sham DFT (xc; the closed-shell Kohn-Sham Hessian is the analytic \
             moving-grid one, hessian = \"analytic-moving-grid\", which \"auto\" selects)"
        }
        Reference::Uhf => {
            "open-shell Kohn-Sham DFT (UKS xc; the UKS Hessian is the analytic moving-grid one, \
             uks_moving_grid_hessian, hessian = \"analytic-moving-grid\", which \"auto\" selects \
             for LDA/GGA pure or global hybrids; other functionals fall back to \"fd\")"
        }
        Reference::Rohf => {
            "open-shell Kohn-Sham DFT (ROKS xc; no analytic ROKS Hessian exists: not yet \
             implemented, next unit: the ROKS Roothaan-coupled response with the spin-polarized \
             XC kernel; ROKS frequencies are central differences of the analytic ROKS gradient, \
             hessian = \"auto\" or \"fd\")"
        }
    }
}

/// Configuration refusals that depend on the reference: the ROHF Hessian is
/// validated without an external potential (RHF/UHF support one).
fn reference_config_refusal(reference: Reference, config: &RhfConfig) -> Option<&'static str> {
    let ext = config.external_potential.as_ref()?;
    let present =
        !ext.point_charges.is_empty() || !ext.smeared_charges.is_empty() || ext.field.is_some();
    (reference == Reference::Rohf && present)
        .then_some("an external potential (point charges, smeared charges or a field)")
}

fn refusal(reference: Reference, what: &str) -> FerricError {
    FerricError::General(format!(
        "analytic {} Hessian: {what} is not supported ({}); use \
         ferric_scf::frequencies::harmonic_frequencies, which differentiates analytic \
         gradients numerically",
        reference.label(),
        reference.scope()
    ))
}

/// Refuse an SCF result whose recorded functional ([`ScfResult::xc`]) is not
/// the one `config` states. `config` is otherwise the only record of the
/// Hamiltonian a Hessian differentiates, so a Kohn-Sham result handed in with
/// an `xc = None` configuration would pass every Hartree-Fock check and be
/// differentiated as the HF energy at KS orbitals. `hessian` names the Hessian
/// in the message. (The Kohn-Sham Hessian does not use this: it rebuilds the
/// KS Fock matrix and refuses a result it does not reproduce, which also covers
/// results from the injected fixed-grid route, recorded as
/// [`crate::result::INJECTED_XC`].)
fn scf_functional_mismatch(
    hessian: &str,
    res: &ScfResult,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    if res.xc == config.xc {
        return Ok(());
    }
    let say = |x: &Option<String>| match x {
        Some(name) => format!("the functional {name:?}"),
        None => "Hartree-Fock (no functional)".to_string(),
    };
    Err(FerricError::General(format!(
        "{hessian}: the SCF result was converged with {} but the configuration states {}; \
         pass the configuration the SCF ran with (the Hessian differentiates the energy that \
         configuration defines)",
        say(&res.xc),
        say(&config.xc)
    )))
}

/// The Hartree-Fock Hessians' result/configuration checks:
/// [`scf_functional_mismatch`] and then [`check_supported_except_functional`].
fn check_supported(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    res: &ScfResult,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    let hessian = format!("analytic {} Hessian", reference.label());
    scf_functional_mismatch(&hessian, res, config)?;
    check_supported_except_functional(reference, mol, prep, op, bounds, res, config)
}

/// [`check_supported`] without the recorded-functional check: for the
/// Kohn-Sham Hessian, which runs the closed-shell checklist on a copy of its
/// configuration with `xc` cleared and checks the functional through its Fock
/// residual.
fn check_supported_except_functional(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    res: &ScfResult,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    if let Some(what) = spin_refusal(reference, res.spin) {
        return Err(refusal(reference, what));
    }
    if !res.converged {
        return Err(FerricError::ScfConvergence {
            iterations: res.iterations,
            last_energy: res.energy,
        });
    }
    preflight(reference, op, config)?;
    if bounds.op != op {
        return Err(refusal(
            reference,
            "Schwarz bounds built for a different operator",
        ));
    }
    if let Some(what) = system_refusal(reference, mol, prep) {
        return Err(refusal(reference, what));
    }
    if let Some(what) = df_route_refusal(res, config) {
        return Err(refusal(reference, &what));
    }
    match state_refusal(reference, mol, res) {
        Some(what) => Err(refusal(reference, what)),
        None => Ok(()),
    }
}

/// Why `res`'s density-fitting route is refused (`None` = exact SCF, or the
/// supported RI-J and/or RI-K for closed-shell RHF, UHF and ROHF, consistent with the
/// configuration; an ECP composes, see the module docs).
fn df_route_refusal(res: &ScfResult, config: &RhfConfig) -> Option<String> {
    let route = crate::gradient::active_df_route(res)?;
    let clean = |s: &Option<AuxBasis>| s.as_ref().and_then(AuxBasis::fit).cloned();
    if route.rsh_k.is_some() {
        return Some("a range-separated density-fitted exchange SCF".into());
    }
    if route.op != Operator::coulomb() {
        return Some("a density-fitted SCF with a non-Coulomb operator".into());
    }
    if clean(&config.df_j_aux) != route.j_aux {
        return Some(format!(
            "an SCF result whose RI-J basis ({:?}) differs from the configuration's ({:?})",
            route.j_aux, config.df_j_aux
        ));
    }
    if clean(&config.df_k_aux) != route.k_aux {
        return Some(format!(
            "an SCF result whose RI-K basis ({:?}) differs from the configuration's ({:?})",
            route.k_aux, config.df_k_aux
        ));
    }
    None
}

/// Why the RHF/UHF entry points refuse an ROHF result.
const ROHF_USE_ROHF_HESSIAN: &str = "an ROHF reference (use rohf_hessian)";

fn spin_refusal(reference: Reference, spin: Spin) -> Option<&'static str> {
    match (reference, spin) {
        (Reference::Rhf, Spin::Restricted)
        | (Reference::Uhf, Spin::Unrestricted)
        | (Reference::Rohf, Spin::RestrictedOpen) => None,
        (Reference::Rohf, _) => Some("a non-ROHF (RHF/UHF) result"),
        (_, Spin::RestrictedOpen) => Some(ROHF_USE_ROHF_HESSIAN),
        (Reference::Rhf, _) => Some("an open-shell (UHF) reference (use uhf_hessian)"),
        (Reference::Uhf, _) => Some("a restricted (RHF) SCF result (use rhf_hessian)"),
    }
}

/// A ROHF skeleton needs the β density and the converged spin Focks (the
/// energy-weighted density is built from them).
fn rohf_state_refusal(res: &ScfResult) -> Option<&'static str> {
    if res.density_beta.is_none() || res.rohf_spin_focks.is_none() {
        Some("an ROHF result without β density or spin Fock matrices")
    } else if res.cosx_final.is_some() {
        Some("a COSX-converged result (its spin Focks carry the seminumerical exchange)")
    } else {
        None
    }
}

/// A UHF result must carry β orbitals, and each spin's density must be built
/// from its first `nocc_σ` MOs (aufbau), which the response assumes. (The RHF
/// path reads `nocc = nelec/2` and its closed-shell density directly.)
fn state_refusal(reference: Reference, mol: &Molecule, uhf: &ScfResult) -> Option<&'static str> {
    match reference {
        Reference::Rhf => None,
        Reference::Rohf => rohf_state_refusal(uhf),
        Reference::Uhf => uhf_state_refusal(mol, uhf),
    }
}

/// A semicanonicalized ROHF/ROKS result is `Spin::Unrestricted` but keeps its
/// `rohf_spin_focks`. Its orbitals are ROHF orbitals, for which the per-spin
/// occupied-virtual Fock blocks do NOT vanish, and the UHF CPHF assumes they
/// do: it would return a wrong Hessian silently (measured 7.8e-2 Ha/Bohr^2 against
/// PySCF's FD Hessian on NH2/cc-pVDZ). `hessian::rohf_hessian` is the Hessian for these results
/// (it maps them back to ROHF orbitals).
fn semicanonical_refusal(uhf: &ScfResult) -> Option<&'static str> {
    crate::semicanonical::is_semicanonicalized(uhf).then_some(
        "a semicanonicalized ROHF/ROKS result (UHF-form orbitals that are not a UHF \
         stationary point: the per-spin occupied-virtual Fock blocks do not vanish; use \
         rohf_hessian, which maps it back)",
    )
}

/// Whether the highest of the first `nocc` eigenvalues lies above the lowest
/// of the rest (strictly: a degenerate pair split across the boundary by an
/// exact tie is aufbau).
fn non_aufbau_eigenvalues(eps: &[f64], nocc: usize) -> bool {
    if nocc == 0 || nocc >= eps.len() {
        return false;
    }
    let homo = eps[..nocc]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let lumo = eps[nocc..].iter().copied().fold(f64::INFINITY, f64::min);
    homo > lumo
}

fn uhf_state_refusal(mol: &Molecule, uhf: &ScfResult) -> Option<&'static str> {
    if let Some(what) = semicanonical_refusal(uhf) {
        return Some(what);
    }
    let (Some(cb), Some(eb), Some(db), Some(fb)) = (
        uhf.mos_beta.as_ref(),
        uhf.eps_beta.as_ref(),
        uhf.density_beta.as_ref(),
        uhf.fock_beta.as_ref(),
    ) else {
        return Some("a UHF result without β orbitals");
    };
    let nocc = uhf_occupations(mol);
    let spins = [
        (
            &uhf.mos_alpha,
            uhf.eps_alpha.len(),
            &uhf.density_alpha,
            nocc[0],
        ),
        (cb, eb.len(), db, nocc[1]),
    ];
    for (c, neps, d, n) in spins {
        if n > c.ncols() || neps != c.ncols() {
            return Some("a UHF result whose MO count does not fit its occupations");
        }
        let c_occ = c.slice(s![.., ..n]);
        if max_abs(&(c_occ.dot(&c_occ.t()) - d)) > OCC_CONSISTENCY_TOL {
            return Some("non-aufbau UHF occupations (e.g. MOM)");
        }
    }
    // MOs consistent with D can still be non-aufbau: a UKS exit accepted as a
    // degenerate orbital swap returns C reordered to build D, so an occupied
    // eigenvalue sits above a virtual one. The response equations assume the
    // aufbau ordering, so refuse that too.
    for (e, n) in [(&uhf.eps_alpha, nocc[0]), (eb, nocc[1])] {
        if non_aufbau_eigenvalues(e, n) {
            return Some("non-aufbau UHF occupations (an occupied orbital above a virtual one)");
        }
    }
    // MOs consistent with D, eigenvalues in aufbau order, can still be a
    // non-stationary state: MOs that build D without being F's eigenvectors
    // leave the occupied-virtual Fock block at the orbital gradient. A
    // backstop: the UHF exit hands back such MOs (D's semicanonical orbitals)
    // only for a D whose eigenvalues cross, which the check above refuses.
    if [
        (&uhf.mos_alpha, &uhf.fock_alpha, nocc[0]),
        (cb, fb, nocc[1]),
    ]
    .into_iter()
    .any(|(c, f, n)| occupied_virtual_fock(c, f, n) > STATIONARITY_TOL)
    {
        return Some(
            "a non-stationary UHF state (its MOs leave an occupied-virtual Fock block \
             above the stationarity bound)",
        );
    }
    None
}

/// How the pre-SCF checks treat an exchange metric whose roundoff bound
/// exceeds the finite-difference route's own error
/// ([`crate::hessian_df_k::RikConditioning::admits_analytic`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricGate {
    /// Refuse (what `HessianMethod::Auto` consults: it then runs finite
    /// differences).
    Auto,
    /// Accept; the Hessian itself warns (an explicitly requested analytic
    /// route).
    Explicit,
}

/// The pre-SCF support check of the analytic Hartree-Fock Hessian for
/// `reference` (the checks of [`analytic_hessian_available`] and its UHF/ROHF
/// siblings) with the conditioning gate applied as `gate` says. Returns the
/// RI-K metric's conditioning when K is fitted, for the certificate.
///
/// Agreed over `ctx` ([`crate::rank_agree::stage::HESSIAN_AVAILABLE`]): the
/// RI-K memory probe reads this rank's own pool, and `hessian = "auto"` runs
/// finite differences when the check fails, so a rank whose probe refused
/// alone would take another route (other collectives) than the rest. Every
/// rank gets `Ok` only when every rank's check passed.
pub fn analytic_hessian_check(
    ctx: &ParallelContext,
    reference: crate::frequencies::FrequencyReference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
    gate: MetricGate,
) -> Result<Option<crate::hessian_df_k::RikConditioning>, FerricError> {
    use crate::frequencies::FrequencyReference as F;
    let r = match reference {
        F::Rhf => Reference::Rhf,
        F::Uhf => Reference::Uhf,
        F::Rohf => Reference::Rohf,
    };
    crate::rank_agree::agree_ok(
        ctx,
        available(r, mol, prep, op, config, true, gate),
        crate::rank_agree::stage::HESSIAN_AVAILABLE,
    )
}

/// [`available`] as `Auto` consults it, for a Hartree-Fock reference.
fn auto_available(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    available(reference, mol, prep, op, config, true, MetricGate::Auto).map(drop)
}

/// Whether [`rhf_hessian`] can run for this molecule, basis, operator and SCF
/// configuration, decided BEFORE any SCF: the configuration checks of
/// [`rhf_hessian_preflight`], a closed-shell (multiplicity 1) molecule, the
/// system checks (ghost atoms, an ECP not applied to the molecule, an ECP
/// system with shells above f, odd electron count), and that libint2 can
/// build the second-derivative engines for this basis — which fails for a
/// library generated without second derivatives (the mpqc4 2.7.2 export) and
/// for shells above the library's second-derivative angular momentum (f for
/// conda-forge 2.13.1), since libint2 checks the basis's maximum L when it
/// constructs an engine.
pub fn analytic_hessian_available(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    auto_available(Reference::Rhf, mol, prep, op, config)
}

/// [`analytic_hessian_available`] for [`rohf_hessian`]: the same checks, any
/// multiplicity and electron count, and additionally no external potential (an
/// ECP is supported).
pub fn analytic_rohf_hessian_available(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    auto_available(Reference::Rohf, mol, prep, op, config)
}

/// [`analytic_hessian_available`] for [`uhf_hessian`]: the same checks, except
/// that any multiplicity and electron count are accepted.
pub fn analytic_uhf_hessian_available(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    auto_available(Reference::Uhf, mol, prep, op, config)
}

/// Whether the analytic Hessian evaluates any four-centre integral
/// derivative: some part of the two-particle density stays exact — Coulomb
/// unfitted, or exchange present (`exchange`: Hartree-Fock, or a hybrid
/// functional) and unfitted. With J fitted and K fitted or absent (RI-JK
/// Hartree-Fock, a pure functional on RI-J) the four-centre skeleton is zero
/// and never built (`skeleton_hess_2e` is not called), so a libint2 without
/// four-centre second derivatives (conda-forge win-64 2.13.1) still serves it.
fn needs_four_centre(config: &RhfConfig, exchange: bool) -> bool {
    let fitted = |n: &Option<AuxBasis>| n.as_ref().is_some_and(|a| a.fit().is_some());
    !fitted(&config.df_j_aux) || (exchange && !fitted(&config.df_k_aux))
}

/// The probe of `available`: the integral classes the Hessian will request
/// are checked against the linked libint2's per-class table
/// ([`ferric_integrals::capability::require_libint_class`]) BEFORE any engine
/// exists — a class libint2 did not generate would otherwise construct fine
/// and abort the process on its first compute — then the one-electron (and,
/// when `four_centre`, four-centre) second-derivative engines are built, which
/// also catches libint2's own `lmax_exceeded`. One-body first derivatives
/// (first-order core Hamiltonian and overlap) and, with exact terms, the
/// four-centre first derivatives (first-order Fock) are needed too; the fitted
/// three-/two-centre first derivatives are `ri_engine_check`'s.
fn second_derivative_engines(
    prep: &PreparedBasis,
    op: Operator,
    four_centre: bool,
) -> Result<(), FerricError> {
    require_hessian_classes(prep.max_l(), four_centre)?;
    Engine::new_1e_deriv2(ffi::OP_NUCLEAR, prep, 1e-14)?;
    Engine::new_1e_deriv2(ffi::OP_OVERLAP, prep, 1e-14)?;
    if four_centre {
        Engine::new_2e_deriv2(op, prep, 1e-14)?;
    }
    Ok(())
}

/// The libint2 classes `second_derivative_engines` needs, at max shell `l`:
/// one-body first and second derivatives, plus the four-centre ones when
/// some two-electron term stays exact.
fn require_hessian_classes(l: i32, four_centre: bool) -> Result<(), FerricError> {
    use ferric_integrals::capability::{require_libint_class, LibintClass};
    let one_body = [(LibintClass::OneBody, 2), (LibintClass::OneBody, 1)];
    let four = [(LibintClass::FourCentre, 2), (LibintClass::FourCentre, 1)];
    let extra: &[(LibintClass, usize)] = if four_centre { &four } else { &[] };
    one_body
        .iter()
        .chain(extra)
        .try_for_each(|&(class, deriv)| require_libint_class(class, deriv, l, l))
}

/// `exchange`: whether the energy has an exact-exchange term (always for
/// Hartree-Fock; for Kohn-Sham, a hybrid), which decides with the fitting
/// bases whether four-centre derivatives are needed ([`needs_four_centre`]).
fn available(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
    exchange: bool,
    gate: MetricGate,
) -> Result<Option<crate::hessian_df_k::RikConditioning>, FerricError> {
    preflight(reference, op, config)?;
    if reference == Reference::Rhf && mol.multiplicity != 1 {
        return Err(refusal(
            reference,
            "an open-shell (multiplicity > 1) molecule",
        ));
    }
    if let Some(what) = system_refusal(reference, mol, prep) {
        return Err(refusal(reference, what));
    }
    let cond = ri_engine_check(reference, mol, prep, op, config, gate)?;
    let engines = second_derivative_engines(prep, op, needs_four_centre(config, exchange));
    engines.map(|_| cond).map_err(|e| {
        FerricError::General(format!(
            "analytic {} Hessian: libint2 cannot build second-derivative engines for \
             this basis (a library without second derivatives, or shells above its \
             second-derivative angular momentum): {e}",
            reference.label()
        ))
    })
}

/// RI-J and/or RI-K (RHF, UHF and ROHF): the pre-SCF checks that need the molecule and the fitting basis,
/// so that `Auto` falls back to finite differences instead of failing after the
/// SCF. The first-derivative three- and two-centre engines for each named
/// fitting basis must exist (the second derivatives are a stencil of their
/// blocks); and the metric must have no
/// eigenvalue below the DF-K cut (it depends on the geometry and the fitting
/// basis only): for RI-J the full inverse is numerically singular there, for
/// RI-K those are the modes `DfK` drops and the truncated energy's second
/// derivative is not implemented.
fn ri_engine_check(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    config: &RhfConfig,
    gate: MetricGate,
) -> Result<Option<crate::hessian_df_k::RikConditioning>, FerricError> {
    let named = |n: &Option<AuxBasis>| n.as_ref().and_then(AuxBasis::fit).cloned();
    let (j_name, k_name) = (named(&config.df_j_aux), named(&config.df_k_aux));
    let mut conditioning = None;
    if j_name.is_none() && k_name.is_none() {
        return Ok(conditioning);
    }
    for (name, label, exchange) in [(j_name, "RI-J", false), (k_name, "RI-K", true)] {
        let Some(name) = name else { continue };
        let fail = |e: FerricError| {
            FerricError::General(format!(
                "analytic {} Hessian: the {label} fitting basis {name:?} or its first-derivative \
                 three-/two-centre engines are unavailable: {e}",
                reference.label()
            ))
        };
        let dfbs = name.prepare(mol).map_err(fail)?;
        Engine::new_3center_deriv(op, prep, &dfbs, DF_ERI_PRECISION).map_err(fail)?;
        Engine::new_2center_deriv(op, &dfbs, DF_ERI_PRECISION).map_err(fail)?;
        if exchange {
            conditioning = Some(match gate {
                MetricGate::Auto => crate::hessian_df::probe_exchange_metric(&dfbs, op)?,
                MetricGate::Explicit => crate::hessian_df::exchange_metric_conditioning(&dfbs, op)?,
            });
            rik_memory_probe(reference, mol, prep, dfbs.nbasis())?;
        } else {
            crate::hessian_df::probe_metric(&dfbs, op)?;
        }
    }
    Ok(conditioning)
}

/// The RI-K Hessian keeps `~3N` copies of an `(naux, nocc²)` tensor and a dense
/// `(3N, naux, naux)` metric derivative resident (see `hessian_df_k`), which
/// grows like `N⁴`. Decided BEFORE the SCF from the sizes alone: when a global
/// memory pool is installed and the estimate does not fit, the probe refuses
/// (`Auto` falls back to finite differences; `Analytic` reports the same typed
/// error from the reservation itself). With no pool installed (library use)
/// there is no budget to check against and nothing is refused.
fn rik_memory_probe(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
    naux: usize,
) -> Result<(), FerricError> {
    // One channel per spin for UHF (α and β occupied counts), one for RHF.
    let noccs: Vec<usize> = match reference {
        Reference::Uhf | Reference::Rohf => uhf_occupations(mol)
            .into_iter()
            .filter(|&m| m > 0)
            .collect(),
        _ => vec![(mol.nelec() / 2) as usize],
    };
    let nocc = noccs.iter().sum::<usize>();
    let bytes =
        crate::hessian_df_k::rik_peak_bytes_channels(mol.atoms.len(), prep.nbasis(), &noccs, naux);
    // This rank's own pool: agreed by the caller (`analytic_hessian_check`).
    crate::rank_agree::fault_point(crate::rank_agree::stage::RIK_MEMORY_PROBE)?;
    match ferric_core::memory::pool::try_reserve_global("RI-K Hessian memory probe", bytes) {
        Some(_inert_or_released) => Ok(()),
        None => Err(refusal(
            reference,
            &format!(
                "an RI-K Hessian whose resident tensors (about {:.2} GB for {} atoms, {} basis \
                 functions, {} occupied orbitals (n_alpha + n_beta for UHF), {} auxiliary functions) do not fit the memory \
                 pool",
                bytes as f64 / 1e9,
                mol.atoms.len(),
                prep.nbasis(),
                nocc,
                naux
            ),
        )),
    }
}

/// `X = √2 C_occ` for the RI-K fit, checked to reproduce the density the rest
/// of the Hessian uses (the UHF path makes the same aufbau-occupation check).
fn rik_occupied_factor(
    rhf: &ScfResult,
    nocc: usize,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let x = rhf.mos_r().slice(s![.., ..nocc]).to_owned() * std::f64::consts::SQRT_2;
    if max_abs(&(x.dot(&x.t()) - d)) > OCC_CONSISTENCY_TOL {
        return Err(refusal(
            Reference::Rhf,
            "an RHF result whose density is not built from its first nocc MOs (RI-K needs the \
             occupied factor)",
        ));
    }
    Ok(x)
}

fn operator_refusal(op: Operator) -> Option<String> {
    (op.is_composite() || op.kind != OperatorKind::Coulomb)
        .then(|| format!("the {:?} two-electron operator", op.kind))
}

fn config_refusal(config: &RhfConfig) -> Result<Option<&'static str>, FerricError> {
    let named = |s: &Option<AuxBasis>| s.as_ref().is_some_and(|a| a.fit().is_some());
    let checks = [
        (
            crate::cosx_gradient::scf_exchange_is_cosx(config, false)?,
            "COSX seminumerical exchange",
        ),
        (
            (named(&config.df_j_aux) || named(&config.df_k_aux)) && ext_or_field_present(config),
            "density-fitted J/K (RI) combined with an external potential (untested)",
        ),
        (
            config.cosmo.is_some() || config.pcm.is_some(),
            "implicit solvation",
        ),
        (config.polarizable.is_some(), "polarizable embedding"),
        (
            config.smearing_sigma.is_some() || config.fractional_occ,
            "fractional occupations",
        ),
        (!config.constraints.is_empty(), "constrained DFT"),
        // MOM can land on a non-aufbau state, which the post-SCF occupation
        // check refuses. Refusing it here, before the SCF, lets `Auto` fall
        // back to finite differences instead of erroring after the SCF.
        (config.mom_enabled(), "maximum-overlap (MOM) occupations"),
        (
            config.relativistic.is_some(),
            "relativistic = \"x2c1e\" (the X2C-1e core Hamiltonian has no nuclear \
             derivatives here)",
        ),
    ];
    Ok(checks.iter().find(|(bad, _)| *bad).map(|(_, what)| *what))
}

/// Whether the configuration carries any external potential.
fn ext_or_field_present(config: &RhfConfig) -> bool {
    config.external_potential.as_ref().is_some_and(|ext| {
        !ext.point_charges.is_empty() || !ext.smeared_charges.is_empty() || ext.field.is_some()
    })
}

/// Why an ECP on the libecpint backend is refused (see `crate::hessian_ecp`).
const ECP_LIBECPINT_REFUSAL: &str = "an ECP on the libecpint backend \
     (FERRIC_ECP_BACKEND=libecpint: the ECP skeleton is noise-dominated and biased, \
     2.76e-6 Ha/Bohr^2 on Ag2/aug-cc-pVDZ-PP against 3e-10 on the default quadrature backend)";

/// An ECP system with `FERRIC_ECP_BACKEND=libecpint` selected.
fn ecp_on_libecpint(mol: &Molecule, bs: &ferric_core::basis::BasisSet) -> bool {
    has_ecp(mol, bs)
        && ferric_integrals::ecp::ecp_backend()
            .is_ok_and(|b| b == ferric_integrals::ecp::EcpBackend::Libecpint)
}

/// The ECP-specific reasons the analytic Hessian does not apply.
fn ecp_refusal(mol: &Molecule, prep: &PreparedBasis) -> Option<&'static str> {
    let bs = prep.basis_set();
    let checks = [
        (
            has_ecp(mol, bs) && prep.max_l() > MAX_ECP_HESSIAN_L,
            "an ECP system with shells above f (the ECP skeleton is a stencil of \
             first-derivative blocks limited to l <= 3)",
        ),
        (
            ecp_inconsistent(mol, bs),
            "an ECP not applied consistently to the molecule (Molecule::apply_ecp)",
        ),
        (ecp_on_libecpint(mol, bs), ECP_LIBECPINT_REFUSAL),
    ];
    checks.iter().find(|(bad, _)| *bad).map(|(_, what)| *what)
}

fn system_refusal(
    reference: Reference,
    mol: &Molecule,
    prep: &PreparedBasis,
) -> Option<&'static str> {
    if mol.atoms.iter().any(|a| a.ghost) {
        return Some("ghost atoms");
    }
    if let Some(what) = ecp_refusal(mol, prep) {
        return Some(what);
    }
    let checks = [
        (
            reference == Reference::Rhf && mol.nelec() % 2 != 0,
            "an odd electron count",
        ),
        (
            prep.atoms().len() != mol.atoms.len(),
            "a basis whose nuclear centres differ from the molecule's atoms",
        ),
    ];
    checks.iter().find(|(bad, _)| *bad).map(|(_, what)| *what)
}

/// `max|C_occᵀ F C_vir|` over the first `nocc` and the remaining columns of
/// `c` (zero padding columns contribute zero).
fn occupied_virtual_fock(c: &Array2<f64>, f: &Array2<f64>, nocc: usize) -> f64 {
    let occ = c.slice(s![.., ..nocc]);
    let vir = c.slice(s![.., nocc..]);
    max_abs(&occ.t().dot(f).dot(&vir))
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Symmetrize `m`, returning `(½(m + mᵀ), max |m − mᵀ|)`.
fn symmetrize(m: &Array2<f64>) -> (Array2<f64>, f64) {
    let asym = (m - &m.t()).iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    (0.5 * (m + &m.t()), asym)
}

// ---------------------------------------------------------------------------
// Term 1: Nuclear repulsion second derivatives
// ---------------------------------------------------------------------------

/// Nuclear repulsion Hessian: `d²V_nn / dR_{A,x} dR_{B,y}`.
///
/// Shape: (3*natom, 3*natom). This is a pure geometry term — no integrals.
///
/// For A ≠ B:
///   d²(Z_A Z_B / r_AB) / dR_{Ax} dR_{By}
///     = Z_A Z_B * (−3 (R_Ax − R_Bx)(R_Ay − R_By) / r^5 + δ_{xy} / r^3)
///
/// Diagonal blocks (A = A) are the negative sum of all off-diagonal blocks.
pub fn hess_nuclear_repulsion(mol: &Molecule) -> Array2<f64> {
    let natoms = mol.atoms.len();
    let n3 = 3 * natoms;
    let mut h = Array2::<f64>::zeros((n3, n3));

    for i in 0..natoms {
        let ai = &mol.atoms[i];
        if ai.ghost {
            continue;
        }
        let za = ai.effective_z() as f64;
        let ri = [ai.x, ai.y, ai.zpos];

        for j in 0..natoms {
            if i == j {
                continue;
            }
            let aj = &mol.atoms[j];
            if aj.ghost {
                continue;
            }
            let zb = aj.effective_z() as f64;
            let rj = [aj.x, aj.y, aj.zpos];

            let d = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let r = r2.sqrt();
            let r3 = r * r2;
            let r5 = r3 * r2;
            let zz = za * zb;

            // Off-diagonal block (i, j)
            for x in 0..3 {
                for y in 0..3 {
                    let val = zz * (-3.0 * d[x] * d[y] / r5 + if x == y { 1.0 / r3 } else { 0.0 });
                    h[(3 * i + x, 3 * j + y)] = val;
                    // Diagonal block accumulation: h[i,i] -= h[i,j]
                    h[(3 * i + x, 3 * i + y)] -= val;
                }
            }
        }
    }

    h
}

// ---------------------------------------------------------------------------
// Shared scatter of unique second-derivative blocks
// ---------------------------------------------------------------------------

/// Centre→atom table entry for an external point-charge centre, whose
/// derivative blocks are computed (libint2 writes them) but discarded.
const EXTERNAL_CENTRE: usize = usize::MAX;

/// External charges per libint2 call in [`contract_external_deriv2`].
const EXTERNAL_CHUNK: usize = 4;

/// The configuration's external point charges (empty without a potential).
fn extra_charges(config: &RhfConfig) -> &[PointCharge] {
    config
        .external_potential
        .as_ref()
        .map_or(&[], |e| e.point_charges.as_slice())
}

/// Uniform-field, smeared-charge and ECP skeleton terms (zero without any);
/// see `crate::hessian_field`, `crate::hessian_smeared` and
/// `crate::hessian_ecp`.
fn extra_skeleton(
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &RhfConfig,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let n3 = 3 * mol.atoms.len();
    let mut h = match nonzero_field(config.external_potential.as_ref()) {
        Some(f) => field_skeleton_hessian(prep, mol, f, d)?,
        None => Array2::zeros((n3, n3)),
    };
    if let Some(e) = config.external_potential.as_ref() {
        if !e.smeared_charges.is_empty() {
            h += &smeared_skeleton_hessian(prep, &e.smeared_charges, d)?;
        }
    }
    if has_ecp(mol, prep.basis_set()) {
        h += &ecp_skeleton_hessian(mol, prep.basis_set(), d)?;
    }
    Ok(h)
}

/// Add `∂(E·r)/∂x` to every spin's first-derivative Fock matrix (the field
/// is part of `h`, so it enters `F^x` exactly like `∂V_ext/∂x`), and the
/// smeared-charge attraction derivative `∂V_smeared/∂x` and the ECP
/// derivative `∂V_ECP/∂x`.
fn add_extra_first_order(
    first: &mut FirstOrderAo,
    mol: &Molecule,
    prep: &PreparedBasis,
    config: &RhfConfig,
) -> Result<(), FerricError> {
    if let Some(f) = nonzero_field(config.external_potential.as_ref()) {
        add_to_every_spin(first, &field_first_derivative_matrices(prep, mol, f)?);
    }
    if let Some(e) = config.external_potential.as_ref() {
        if !e.smeared_charges.is_empty() {
            let dm = smeared_first_derivative_matrices(prep, &e.smeared_charges)?;
            add_to_every_spin(first, &dm);
        }
    }
    if has_ecp(mol, prep.basis_set()) && !ECP_FIRST_ORDER_DROPPED.with(std::cell::Cell::get) {
        let dm = ecp_first_derivative_matrices(mol, prep.basis_set())?;
        add_to_every_spin(first, &dm);
    }
    Ok(())
}

thread_local! {
    /// Negative-control switch of [`rij_support::with_ecp_first_order_dropped`]
    /// (always `false` outside it).
    static ECP_FIRST_ORDER_DROPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `F^x += dm[x]` for every spin.
fn add_to_every_spin(first: &mut FirstOrderAo, dm: &[Array2<f64>]) {
    for spin in &mut first.f1 {
        for (fx, m) in spin.iter_mut().zip(dm) {
            *fx += m;
        }
    }
}

/// Nuclear-repulsion Hessian plus the point- and smeared-charge–nuclear terms.
fn nuclear_term(mol: &Molecule, config: &RhfConfig) -> Array2<f64> {
    let mut h = hess_nuclear_repulsion(mol);
    if let Some(e) = config.external_potential.as_ref() {
        h += &e.charge_nuclear_hessian(mol);
    }
    h
}

/// Add libint2's unique second-derivative values to the Cartesian Hessian.
///
/// `vals[deriv2_pair_index(ncoord, i, j)]` is `∂²X/∂q_i∂q_j` (i ≤ j) over
/// `ncoord = 3·centre_atoms.len()` coordinates, `q_{3k+a}` being axis `a` of
/// centre `k`, which sits on atom `centre_atoms[k]`. The Hessian element for
/// atoms (A, B) is the sum over every centre pair on (A, B) of BOTH orders,
/// so an off-diagonal `i < j` value goes to `(row_i, row_j)` and
/// `(row_j, row_i)` — which, when two centres share an atom, correctly lands
/// twice on the same element (`∂²/∂A² f(A₁,A₂)|_{A₁=A₂=A} = f₁₁ + 2f₁₂ + f₂₂`).
/// Whether either centre of the coordinate pair `(i, j)` is an external
/// point charge. Those are fixed MM coordinates, not Hessian variables: their
/// derivative blocks are dropped.
fn involves_external_centre(centre_atoms: &[usize], i: usize, j: usize) -> bool {
    centre_atoms[i / 3] == EXTERNAL_CENTRE || centre_atoms[j / 3] == EXTERNAL_CENTRE
}

/// `h[(r, c)] += v`, and `h[(c, r)] += v` too when `mirror` (an off-diagonal
/// coordinate pair; tested on the coordinate indices, not on `r != c`, because
/// two centres on one atom must land twice on the same element).
fn add_symmetric(h: &mut Array2<f64>, r: usize, c: usize, v: f64, mirror: bool) {
    h[(r, c)] += v;
    if mirror {
        h[(c, r)] += v;
    }
}

fn scatter_unique_pairs(h: &mut Array2<f64>, vals: &[f64], centre_atoms: &[usize]) {
    let ncoord = 3 * centre_atoms.len();
    debug_assert_eq!(vals.len(), ncoord * (ncoord + 1) / 2);
    let row = |q: usize| 3 * centre_atoms[q / 3] + q % 3;
    for i in 0..ncoord {
        for j in i..ncoord {
            let v = vals[deriv2_pair_index(ncoord, i, j)];
            if v == 0.0 || involves_external_centre(centre_atoms, i, j) {
                continue;
            }
            add_symmetric(h, row(i), row(j), v, i != j);
        }
    }
}

/// `out[b] = Σ_k weights[k] · blocks[b·n + k]` for every block `b`, `n = weights.len()`.
fn contract_blocks(blocks: &[f64], weights: &[f64]) -> Vec<f64> {
    let n = weights.len();
    blocks
        .chunks_exact(n)
        .map(|blk| blk.iter().zip(weights).map(|(x, w)| x * w).sum())
        .collect()
}

/// [`contract_blocks`] into a reused buffer, with the four-lane
/// [`crate::gradient::deriv_walk::dot`] (the 2e skeleton's 78 blocks).
fn contract_blocks_into(blocks: &[f64], weights: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.extend(
        blocks
            .chunks_exact(weights.len())
            .map(|blk| crate::gradient::deriv_walk::dot(blk, weights)),
    );
}

/// AO weights of one canonical shell pair (s1 ≥ s2): `w_μν`, plus `w_νμ` when
/// the pair stands for both orders (s1 ≠ s2).
fn pair_weights(
    w: &Array2<f64>,
    o1: usize,
    n1: usize,
    o2: usize,
    n2: usize,
    both: bool,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(n1 * n2);
    for i in 0..n1 {
        for j in 0..n2 {
            let (mu, nu) = (o1 + i, o2 + j);
            out.push(if both {
                w[(mu, nu)] + w[(nu, mu)]
            } else {
                w[(mu, nu)]
            });
        }
    }
    out
}

/// Number of point charges a 1e engine of `op_kind` differentiates: the
/// nuclei (plus any external charges) for nuclear attraction, none otherwise.
fn one_electron_charge_count(
    op_kind: std::os::raw::c_int,
    natoms: usize,
    extra: &[PointCharge],
) -> usize {
    if op_kind == ffi::OP_NUCLEAR {
        natoms + extra.len()
    } else {
        0
    }
}

/// Centre→atom table of a 1e engine with `n_charges` operator centres: bra
/// centre, ket centre (both overwritten per shell pair), then one centre per
/// nucleus in `prep.atoms()` order, then the external charges.
fn centre_table(natoms: usize, n_charges: usize) -> Vec<usize> {
    let mut centres = vec![0usize; 2 + n_charges];
    for (c, slot) in centres[2..].iter_mut().enumerate() {
        *slot = if c < natoms { c } else { EXTERNAL_CENTRE };
    }
    centres
}

/// Number of point charges a 1e engine of `op_kind` differentiates (nuclear
/// only), and the centre→atom table for its coordinates: bra centre, ket
/// centre, then one centre per nucleus in `prep.atoms()` order (= molecule
/// order; [`system_refusal`] rejects a mismatch).
fn one_electron_centres(
    op_kind: std::os::raw::c_int,
    prep: &PreparedBasis,
    extra: &[PointCharge],
) -> (usize, Vec<usize>) {
    let natoms = prep.atoms().len();
    let n_charges = one_electron_charge_count(op_kind, natoms, extra);
    (n_charges, centre_table(natoms, n_charges))
}

/// Load the nuclei (and, for the nuclear-attraction engine, the external
/// charges after them) into a 1e engine.
fn load_charges(
    eng: &mut Engine,
    prep: &PreparedBasis,
    extra: &[PointCharge],
) -> Result<(), FerricError> {
    if extra.is_empty() {
        eng.set_point_charges(prep)
    } else {
        eng.set_point_charges_extra(prep, extra)
    }
}

// ---------------------------------------------------------------------------
// Terms 2 and 3: skeleton one-electron and overlap
// ---------------------------------------------------------------------------

/// Term 2: `Σ_μν D_μν ∂²(T + V)_μν/∂x∂y`.
///
/// The nuclear-attraction engine differentiates w.r.t. both basis-function
/// centres AND every nucleus (libint2 rebuilds the operator-centre blocks by
/// translational invariance, `engine.impl.h` Engine::compute1), so the
/// Hellmann-Feynman `∂²/∂R_C²` of `−Z_C/|r − R_C|` and the mixed basis/nucleus
/// terms are all included. PySCF: `hcore_deriv(ia, ja)` in `_partial_hess_ejk`.
fn skeleton_hess_1e(
    prep: &PreparedBasis,
    natoms: usize,
    extra: &[PointCharge],
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let h = skeleton_hess_1e_nuclei(prep, natoms, d)?;
    Ok(h + &contract_external_deriv2(prep, natoms, extra, d)?)
}

/// Kinetic + nuclear-attraction part of Term 2 (nuclei only, no external
/// charges), accumulated in that order.
fn skeleton_hess_1e_nuclei(
    prep: &PreparedBasis,
    natoms: usize,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let mut h = contract_1e_deriv2(prep, natoms, &[], ffi::OP_KINETIC, d)?;
    h += &contract_1e_deriv2(prep, natoms, &[], ffi::OP_NUCLEAR, d)?;
    Ok(h)
}

/// External-charge part of Term 2: `Σ_μν D_μν ∂²V_ext/∂x∂y` over the basis
/// centres (the charge-centre blocks are MM coordinates and are discarded).
///
/// The charges enter the nuclear-attraction operator linearly, and libint2
/// sizes its second-derivative output by the number of operator centres, so
/// handing it all `n` charges at once costs O(n²) coordinate pairs per shell
/// pair. They are instead worked through in chunks of [`EXTERNAL_CHUNK`]
/// charges (engine holding only that chunk), which is linear in `n`.
fn contract_external_deriv2(
    prep: &PreparedBasis,
    natoms: usize,
    extra: &[PointCharge],
    weight: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let mut h = Array2::<f64>::zeros((3 * natoms, 3 * natoms));
    if extra.is_empty() {
        return Ok(h);
    }
    let mut eng = Engine::new_1e_deriv2(ffi::OP_NUCLEAR, prep, 1e-14)?;
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();
    for chunk in extra.chunks(EXTERNAL_CHUNK) {
        eng.set_point_charges_only(chunk)?;
        let mut centres = vec![EXTERNAL_CENTRE; 2 + chunk.len()];
        for (s1, s2) in Triangle::Lower.pairs(prep.nshells()) {
            centres[0] = sh2at[s1];
            centres[1] = sh2at[s2];
            let wv = pair_weights(weight, offs[s1], dims[s1], offs[s2], dims[s2], s1 != s2);
            let blocks = eng.compute_1e_deriv2_block(prep, s1, s2, chunk.len());
            let vals = contract_blocks(blocks, &wv);
            scatter_unique_pairs(&mut h, &vals, &centres);
        }
    }
    Ok(h)
}

/// Term 3: `−Σ_μν W_μν ∂²S_μν/∂x∂y`. PySCF: the `s1aa`/`s1ab` · `dme0` part
/// of `e1` in `_partial_hess_ejk`.
fn skeleton_hess_overlap(
    prep: &PreparedBasis,
    natoms: usize,
    w: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    Ok(-contract_1e_deriv2(prep, natoms, &[], ffi::OP_OVERLAP, w)?)
}

/// `Σ_μν weight_μν ∂²O_μν/∂x∂y` for the 1e operator `op_kind`, over canonical
/// shell pairs.
fn contract_1e_deriv2(
    prep: &PreparedBasis,
    natoms: usize,
    extra: &[PointCharge],
    op_kind: std::os::raw::c_int,
    weight: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let (n_charges, mut centres) = one_electron_centres(op_kind, prep, extra);
    let mut eng = Engine::new_1e_deriv2(op_kind, prep, 1e-14)?;
    if n_charges > 0 {
        load_charges(&mut eng, prep, extra)?;
    }
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();
    let mut h = Array2::<f64>::zeros((3 * natoms, 3 * natoms));
    for (s1, s2) in Triangle::Lower.pairs(prep.nshells()) {
        centres[0] = sh2at[s1];
        centres[1] = sh2at[s2];
        let wv = pair_weights(weight, offs[s1], dims[s1], offs[s2], dims[s2], s1 != s2);
        let blocks = eng.compute_1e_deriv2_block(prep, s1, s2, n_charges);
        let vals = contract_blocks(blocks, &wv);
        scatter_unique_pairs(&mut h, &vals, &centres);
    }
    Ok(h)
}

// ---------------------------------------------------------------------------
// Term 4: skeleton two-electron
// ---------------------------------------------------------------------------

/// Term 4: `Σ_μνλσ Γ_μνλσ ∂²(μν|λσ)/∂x∂y` for the two-particle density `gam`:
/// RHF `Γ = ½D_μνD_λσ − ¼D_μλD_νσ` ([`Gamma::rhf`]), UHF
/// `Γ = ½D_μνD_λσ − ½(D^α_μλD^α_νσ + D^β_μλD^β_νσ)` ([`Gamma::uhf`]) — the same
/// Γ as [`crate::gradient::twoelectron_gradient`] /
/// [`crate::gradient::twoelectron_gradient_uhf`], so this is the derivative of
/// that gradient term at fixed densities. PySCF: `ej − ek` of
/// `_partial_hess_ejk` (int2e_ipip1 / ip1ip2 / ipvip1 contractions).
///
/// Runs on the contraction-rotated shells when the bounds carry a rotation
/// (`crate::gradient::gradient_rotation`: `T` is geometry-independent and
/// keeps each shell on its atom, so the second derivatives of the rotated
/// integrals contracted with the rotated Γ are the same sum). The quartets
/// come from a [`QuartetWalk`] screened at [`HESS_2E_SCREEN`] against the
/// pairwise bound of Γ (at most `max|D|²`), in fixed groups of bra pairs:
/// each group's quartets are added onto a zeroed partial in walk order, the
/// partials onto the Hessian in group order, so no thread count changes a
/// bit.
fn skeleton_hess_2e(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    natoms: usize,
    gam: &Gamma<'_>,
    band_bytes: usize,
) -> Result<Array2<f64>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        return skeleton_hess_2e(
            &r.basis.prep,
            op,
            &r.bounds,
            natoms,
            &gam.rotated(&r),
            band_bytes,
        );
    }
    let n3 = 3 * natoms;
    let mut h = Array2::<f64>::zeros((n3, n3));
    if gam.is_zero() {
        return Ok(h);
    }
    // Memory planes (`deriv_walk`): Γ's density copies (the rotated
    // operands), the density bound, the work list and one band of
    // `(3N, 3N)` group partials.
    let _copies_charge = deriv_walk::charge_density_copies(SKELETON_PLANE, gam.owned_bytes())?;
    let walk = QuartetWalk::new(
        bounds,
        gam.weight(prep),
        HESS_2E_SCREEN,
        crate::reduce::TARGET_GROUPS,
        SKELETON_PLANE,
    )?;
    if walk.n_groups() == 0 {
        return Ok(h);
    }
    // The run's band (`band_bytes`), capped at SKELETON_BAND_BYTES.
    let part_bytes = n3 * n3 * std::mem::size_of::<f64>();
    let (width, _band_charge) = deriv_walk::charge_group_band(
        SKELETON_PLANE,
        walk.n_groups().min(crate::reduce::band_width(
            n3,
            band_bytes.min(SKELETON_BAND_BYTES),
        )),
        part_bytes,
    )?;
    let (dims, offs, sh2at) = (
        prep.shell_dims(),
        prep.shell_offsets(),
        prep.shell_to_atom(),
    );
    let pool = EnginePool::from_fn(|| Engine::new_2e_deriv2(op, prep, 1e-14))?;
    crate::reduce::grouped_deterministic_sum(
        &mut h,
        walk.n_groups(),
        n3,
        width * part_bytes,
        |g| {
            let mut hp = Array2::<f64>::zeros((n3, n3));
            let (mut gbuf, mut vals) = (Vec::new(), Vec::new());
            let mut scratch = GammaScratch::default();
            pool.with(|eng| {
                walk.for_each_in_group(g, |s1, s2, s3, s4| {
                    if let Some(dq) = eng.compute_eri_deriv2_quartet(prep, s1, s2, s3, s4) {
                        let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                        gam.perm_summed(&blk, &mut gbuf, &mut scratch);
                        contract_blocks_into(dq, &gbuf, &mut vals);
                        scatter_unique_pairs(&mut hp, &vals, &blk.atoms);
                    }
                });
            });
            Ok(hp)
        },
    )?;
    Ok(h)
}

/// Most work groups of the first-order Fock walk ([`deriv1_g_matrices`]):
/// each folds a `specs·3N·nbf²` partial, so the count bounds the zeroing and
/// folding traffic.
const MAX_QUARTET_GROUPS: usize = 96;

/// `out[idx] = Σ_perms Γ` for every AO quartet of `blk`, in the row-major
/// `[n1][n2][n3][n4]` order of libint2's blocks, from a closure (the test
/// oracle of [`Gamma::perm_summed`]).
#[cfg(test)]
fn perm_summed_gamma<G>(blk: &QuartetBlock, gam: &G, out: &mut Vec<f64>)
where
    G: Fn(usize, usize, usize, usize) -> f64,
{
    let [n1, n2, n3, n4] = blk.n;
    let [o1, o2, o3, o4] = blk.o;
    out.clear();
    for a in 0..n1 {
        for b in 0..n2 {
            for c in 0..n3 {
                for dd in 0..n4 {
                    out.push(sum_equivalent_perms(
                        gam,
                        o1 + a,
                        o2 + b,
                        o3 + c,
                        o4 + dd,
                        blk.sym12,
                        blk.sym34,
                        blk.sym1234,
                    ));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// First-order AO matrices for the response
// ---------------------------------------------------------------------------

/// The two-electron part of one spin's fixed-density first-order Fock matrix,
/// `G^x = J^x(coulomb) − k_scale·K^x(exchange)`: RHF `(D, D, ½)`; UHF spin σ
/// `(D_α + D_β, D_σ, 1)`.
#[derive(Clone, Copy)]
struct FockSpec<'a> {
    coulomb: &'a Array2<f64>,
    exchange: &'a Array2<f64>,
    k_scale: f64,
}

/// `∂S/∂x` and the fixed-density first-order Fock matrices
/// `∂F_σ/∂x|_D = ∂h/∂x + G_σ^x` for every nuclear coordinate x (length 3N,
/// each nbf × nbf, symmetric), one Fock set per [`FockSpec`] (`f1[spin][x]`).
/// PySCF: `make_h1` (`h1ao`; UHF `(h1aoa, h1aob)`) and the `s1ao` assembled in
/// `hess_elec` / `solve_mo1`.
struct FirstOrderAo {
    s1: Vec<Array2<f64>>,
    f1: Vec<Vec<Array2<f64>>>,
    /// The pool charge of `s1`, `∂h/∂x` and `f1` (`None` when the caller's
    /// phase charge counts them), held as long as the matrices.
    _charge: Option<ferric_core::memory::pool::Reservation>,
}

fn first_order_ao(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    natoms: usize,
    extra: &[PointCharge],
    specs: &[FockSpec<'_>],
    budget: Fock1Budget,
) -> Result<FirstOrderAo, FerricError> {
    // `∂S/∂x`, `∂h/∂x` and the Fock sets live through the CPHF; charged here
    // unless the caller's phase charge counts them (`Fock1Budget`).
    let nbf = prep.nbasis();
    let _charge = if budget.charge_outputs {
        Some(ferric_core::memory::pool::reserve_global(
            &format!("{FOCK1_PLANE} matrices"),
            ((2 + specs.len()) * 3 * natoms * nbf * nbf).saturating_mul(std::mem::size_of::<f64>()),
        )?)
    } else {
        None
    };
    let s1 = deriv1_1e_matrices(prep, natoms, &[], ffi::OP_OVERLAP)?;
    let mut h1 = deriv1_1e_matrices(prep, natoms, &[], ffi::OP_KINETIC)?;
    for (h, v) in h1
        .iter_mut()
        .zip(deriv1_1e_matrices(prep, natoms, extra, ffi::OP_NUCLEAR)?)
    {
        *h += &v;
    }
    let g = deriv1_g_matrices(prep, op, bounds, natoms, specs, budget)?;
    let f1 = g
        .into_iter()
        .map(|gs| {
            gs.into_iter()
                .zip(&h1)
                .map(|(gx, h)| h + &gx)
                .collect::<Vec<_>>()
        })
        .collect();
    Ok(FirstOrderAo { s1, f1, _charge })
}

/// Full AO matrices `∂O/∂x` of a 1e operator for every nuclear coordinate,
/// including (nuclear attraction) the operator-centre derivatives.
fn deriv1_1e_matrices(
    prep: &PreparedBasis,
    natoms: usize,
    extra: &[PointCharge],
    op_kind: std::os::raw::c_int,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let (n_charges, mut centres) = one_electron_centres(op_kind, prep, extra);
    let mut eng = Engine::new_1e_deriv(op_kind, prep, 1e-14)?;
    if n_charges > 0 {
        load_charges(&mut eng, prep, extra)?;
    }
    let nbf = prep.nbasis();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();
    let mut mats = vec![Array2::<f64>::zeros((nbf, nbf)); 3 * natoms];
    for (s1, s2) in Triangle::Lower.pairs(prep.nshells()) {
        centres[0] = sh2at[s1];
        centres[1] = sh2at[s2];
        let Some(blocks) = eng.compute_1e_deriv_block_n(prep, s1, s2, n_charges) else {
            continue;
        };
        let n = dims[s1] * dims[s2];
        for (k, &atom) in centres.iter().enumerate() {
            if atom == EXTERNAL_CENTRE {
                continue;
            }
            for a in 0..3 {
                let src = &blocks[(3 * k + a) * n..(3 * k + a + 1) * n];
                let pair = (offs[s1], dims[s1], offs[s2], dims[s2]);
                scatter_pair_block(&mut mats[3 * atom + a], src, pair, s1 != s2);
            }
        }
    }
    Ok(mats)
}

/// Add a shell-pair block (row-major n1 × n2) at (o1, o2), and its transpose
/// at (o2, o1) when the canonical pair stands for both orders.
fn scatter_pair_block(
    m: &mut Array2<f64>,
    src: &[f64],
    (o1, n1, o2, n2): (usize, usize, usize, usize),
    both: bool,
) {
    for i in 0..n1 {
        for j in 0..n2 {
            let v = src[i * n2 + j];
            m[(o1 + i, o2 + j)] += v;
            if both {
                m[(o2 + j, o1 + i)] += v;
            }
        }
    }
}

/// `G^x_pq = Σ_rs [∂(pq|rs)/∂x D^J_rs − k ∂(pr|qs)/∂x D^K_rs]` for every
/// nuclear coordinate x and every [`FockSpec`] `(D^J, D^K, k)`, from ERI first
/// derivatives (PySCF `make_h1`'s `vj1 − ½vk1`, UHF `vj1 − vk1a/b`, +
/// transpose). Returns `g[spec][x]`; each quartet's derivatives are computed
/// once for all specs.
///
/// Runs on the contraction-rotated shells when the bounds carry a rotation
/// (`G^x = T G'^x Tᵀ` from the rotated densities `Tᵀ D T`, as for J and K).
/// The quartets come from a [`QuartetWalk`] screened at [`FOCK1_SCREEN`]
/// against the pairwise density bound ([`Weight::Linear`], at most the former
/// single `max(|D^J|, k|D^K|)`), in at most [`MAX_QUARTET_GROUPS`] fixed
/// groups; each group fills a stacked `(specs·3N·nbf²)` partial, folded in
/// group order (`grouped_deterministic_fold_columns`, buffers reused), so the
/// result is independent of the thread count.
fn deriv1_g_matrices(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    natoms: usize,
    specs: &[FockSpec<'_>],
    budget: Fock1Budget,
) -> Result<Vec<Vec<Array2<f64>>>, FerricError> {
    if let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? {
        let nbf = prep.nbasis();
        let _copies_charge = deriv_walk::charge_density_copies(
            FOCK1_PLANE,
            2 * specs.len() * nbf * nbf * std::mem::size_of::<f64>(),
        )?;
        let rot: Vec<(Array2<f64>, Array2<f64>)> = specs
            .iter()
            .map(|sp| (r.forward(sp.coulomb), r.forward(sp.exchange)))
            .collect();
        let rspecs: Vec<FockSpec<'_>> = specs
            .iter()
            .zip(&rot)
            .map(|(sp, (j, k))| FockSpec {
                coulomb: j,
                exchange: k,
                k_scale: sp.k_scale,
            })
            .collect();
        let g = deriv1_g_matrices(&r.basis.prep, op, &r.bounds, natoms, &rspecs, budget)?;
        // Each rotated matrix is dropped as its back-rotation is made.
        return g
            .into_iter()
            .map(|gs| gs.into_iter().map(|x| r.back(&x)).collect())
            .collect();
    }
    let nbf = prep.nbasis();
    let nsh = prep.nshells();
    let n3 = 3 * natoms;
    let nmat = specs.len() * n3;
    let (mut tj, mut tk) = (
        Array2::<f64>::zeros((nsh, nsh)),
        Array2::<f64>::zeros((nsh, nsh)),
    );
    for sp in specs {
        shell_block_max_into(prep, &sp.coulomb.view(), 1.0, &mut tj);
        shell_block_max_into(prep, &sp.exchange.view(), sp.k_scale, &mut tk);
    }
    symmetrize_max(&mut tj);
    symmetrize_max(&mut tk);
    // Memory planes (`deriv_walk`): the density bounds, the work list, the
    // operands' layout copies, the accumulator `acc` (with `Fock1Budget::
    // charge_outputs`; the RI-K route's `reserve_cphf_phase` counts it
    // otherwise) and one band of stacked `(specs·3N·nbf²)` group partials. The
    // returned matrices are charged by `first_order_ao`.
    let walk = QuartetWalk::new(
        bounds,
        Weight::Linear { tj, tk },
        FOCK1_SCREEN,
        MAX_QUARTET_GROUPS,
        FOCK1_PLANE,
    )?;
    let ops: Vec<FockOperands<'_>> = specs.iter().map(FockOperands::new).collect();
    let _copies_charge = deriv_walk::charge_density_copies(
        FOCK1_PLANE,
        deriv_walk::owned_bytes(ops.iter().flat_map(|o| [&o.dj, &o.dk])),
    )?;
    let (dims, offs, sh2at) = (
        prep.shell_dims(),
        prep.shell_offsets(),
        prep.shell_to_atom(),
    );
    let mat_len = nbf * nbf;
    let _acc_charge = if budget.charge_outputs {
        Some(ferric_core::memory::pool::reserve_global(
            &format!("{FOCK1_PLANE} accumulator"),
            (nmat * mat_len).saturating_mul(std::mem::size_of::<f64>()),
        )?)
    } else {
        None
    };
    let mut acc = vec![0.0f64; nmat * mat_len];
    if walk.n_groups() > 0 {
        // Partials held at once: the band budget over the stacked partial size,
        // never more than MAX_FOLD_PARTIALS or the group count, narrowed to
        // what the pool has free (the band changes no bit).
        let part_bytes = nmat * mat_len * std::mem::size_of::<f64>();
        let (band, _band_charge) = deriv_walk::charge_group_band(
            FOCK1_PLANE,
            (budget.band_bytes / part_bytes.max(1))
                .clamp(1, crate::reduce::MAX_FOLD_PARTIALS)
                .min(walk.n_groups()),
            part_bytes,
        )?;
        let pool = EnginePool::from_fn(|| Engine::new_2e_deriv(op, prep, 1e-14))?;
        let mut scratch = Vec::new();
        crate::reduce::grouped_deterministic_fold_columns(
            &mut acc,
            walk.n_groups(),
            band,
            &mut scratch,
            |g, y| {
                y.fill(0.0);
                let mut v = Vec::new();
                let mut tiles: Vec<FockTiles> =
                    (0..ops.len()).map(|_| FockTiles::default()).collect();
                let mut work = FockWork::default();
                pool.with(|eng| {
                    walk.for_each_in_group(g, |s1, s2, s3, s4| {
                        let Some(dq) = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4) else {
                            return;
                        };
                        let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                        for (t, o) in tiles.iter_mut().zip(&ops) {
                            t.gather(o, &blk);
                        }
                        let (atoms, n_atoms) = distinct_atoms(&blk.atoms);
                        for &atom in &atoms[..n_atoms] {
                            for a in 0..3 {
                                atom_summed_deriv(dq, &blk, atom, a, &mut v);
                                for (si, t) in tiles.iter().enumerate() {
                                    let m = si * n3 + 3 * atom + a;
                                    t.scatter(
                                        &v,
                                        &blk,
                                        &mut y[m * mat_len..(m + 1) * mat_len],
                                        nbf,
                                        &mut work,
                                    );
                                }
                            }
                        }
                    });
                });
            },
        );
    }
    Ok((0..specs.len())
        .map(|sp| {
            (0..n3)
                .map(|x| {
                    let i = sp * n3 + x;
                    Array2::from_shape_vec((nbf, nbf), acc[i * mat_len..(i + 1) * mat_len].to_vec())
                        .expect("nbf × nbf")
                })
                .collect()
        })
        .collect())
}

/// The distinct atoms among a quartet's four shell centres, ascending:
/// `(atoms, count)`.
fn distinct_atoms(atoms: &[usize; 4]) -> ([usize; 4], usize) {
    let mut out = *atoms;
    out.sort_unstable();
    let mut n = 0;
    for i in 0..4 {
        if i == 0 || out[i] != out[n - 1] {
            out[n] = out[i];
            n += 1;
        }
    }
    (out, n)
}

/// `out[idx] = Σ_{k: atom(k) = atom} dq[(3k + a)·bs + idx]` — the derivative of
/// the quartet w.r.t. axis `a` of `atom` (all shell centres on that atom move).
fn atom_summed_deriv(dq: &[f64], blk: &QuartetBlock, atom: usize, a: usize, out: &mut Vec<f64>) {
    let bs = blk.block_sz;
    out.clear();
    out.resize(bs, 0.0);
    for k in (0..4).filter(|&k| blk.atoms[k] == atom) {
        let src = &dq[(3 * k + a) * bs..(3 * k + a + 1) * bs];
        for (o, s) in out.iter_mut().zip(src) {
            *o += s;
        }
    }
}

/// One [`FockSpec`]'s densities in standard layout, with which halves are
/// live (an all-zero `D^J`, or `k·D^K`, is skipped).
struct FockOperands<'a> {
    dj: ndarray::CowArray<'a, f64, ndarray::Ix2>,
    dk: ndarray::CowArray<'a, f64, ndarray::Ix2>,
    k: f64,
    j_on: bool,
    k_on: bool,
}

impl<'a> FockOperands<'a> {
    fn new(sp: &FockSpec<'a>) -> Self {
        FockOperands {
            dj: sp.coulomb.as_standard_layout(),
            dk: sp.exchange.as_standard_layout(),
            k: sp.k_scale,
            j_on: sp.coulomb.iter().any(|&x| x != 0.0),
            k_on: sp.k_scale != 0.0 && sp.exchange.iter().any(|&x| x != 0.0),
        }
    }
}

/// One spec's density tiles for one quartet: Coulomb `r[c,d] = D^J_λσ + s34
/// D^J_σλ`, `p[a,b] = D^J_μν + s12 D^J_νμ`; exchange (scaled by `−k`, with
/// the permutation flags folded in) as two-lane tiles over the index pairs
/// `(b,d)`, `(a,c)`, `(a,d)`, `(b,c)`.
#[derive(Default)]
struct FockTiles {
    j_on: bool,
    k_on: bool,
    p: Vec<f64>,
    r: Vec<f64>,
    kbd: Vec<[f64; 2]>,
    kac: Vec<[f64; 2]>,
    kad: Vec<[f64; 2]>,
    kbc: Vec<[f64; 2]>,
}

/// Per-thread accumulators of [`FockTiles::scatter`].
#[derive(Default)]
struct FockWork {
    t12: Vec<f64>,
    t34: Vec<f64>,
    gac: Vec<[f64; 2]>,
    gbd: Vec<[f64; 2]>,
    gbc: Vec<[f64; 2]>,
    gad: Vec<[f64; 2]>,
}

impl FockTiles {
    fn gather(&mut self, o: &FockOperands<'_>, blk: &QuartetBlock) {
        let [n1, n2, n3, n4] = blk.n;
        let [o1, o2, o3, o4] = blk.o;
        let f = |b: bool| if b { 1.0 } else { 0.0 };
        let (f12, f34, f1234) = (f(blk.sym12), f(blk.sym34), f(blk.sym1234));
        self.j_on = o.j_on;
        self.k_on = o.k_on;
        if o.j_on {
            let dj = &o.dj;
            self.p.clear();
            for i in 0..n1 {
                for j in 0..n2 {
                    let (mu, nu) = (o1 + i, o2 + j);
                    self.p.push(dj[(mu, nu)] + f12 * dj[(nu, mu)]);
                }
            }
            self.r.clear();
            for k in 0..n3 {
                for l in 0..n4 {
                    let (la, sg) = (o3 + k, o4 + l);
                    self.r.push(dj[(la, sg)] + f34 * dj[(sg, la)]);
                }
            }
        }
        if o.k_on {
            let (dk, c) = (&o.dk, -o.k);
            self.kbd.clear();
            for j in 0..n2 {
                for l in 0..n4 {
                    let (nu, sg) = (o2 + j, o4 + l);
                    self.kbd.push([c * dk[(nu, sg)], c * f1234 * dk[(sg, nu)]]);
                }
            }
            self.kac.clear();
            for i in 0..n1 {
                for k in 0..n3 {
                    let (mu, la) = (o1 + i, o3 + k);
                    self.kac.push([
                        c * f12 * f34 * dk[(mu, la)],
                        c * f1234 * f12 * f34 * dk[(la, mu)],
                    ]);
                }
            }
            self.kad.clear();
            for i in 0..n1 {
                for l in 0..n4 {
                    let (mu, sg) = (o1 + i, o4 + l);
                    self.kad
                        .push([c * f12 * dk[(mu, sg)], c * f1234 * f12 * dk[(sg, mu)]]);
                }
            }
            self.kbc.clear();
            for j in 0..n2 {
                for k in 0..n3 {
                    let (nu, la) = (o2 + j, o3 + k);
                    self.kbc
                        .push([c * f34 * dk[(nu, la)], c * f1234 * f34 * dk[(la, nu)]]);
                }
            }
        }
    }

    /// Add one derivative block `v` of the quartet into `G` (`gx`, row-major
    /// `nbf × nbf`): every distinct index permutation `(p,q,r,t)` of the
    /// canonical quartet adds `v·D^J_rt` to `G_pq` and `−k v·D^K_qt` to
    /// `G_pr` (`J_pq = Σ_rs (pq|rs) D_rs`, `K_pr = Σ_qs (pq|rs) D_qs` over all
    /// ordered AO tuples; the permutation set of
    /// `crate::gradient::sum_equivalent_perms`).
    fn scatter(&self, v: &[f64], blk: &QuartetBlock, gx: &mut [f64], nbf: usize, w: &mut FockWork) {
        let [n1, n2, n3, n4] = blk.n;
        let [o1, o2, o3, o4] = blk.o;
        let n34 = n3 * n4;
        if self.j_on {
            w.t12.clear();
            w.t34.clear();
            w.t34.resize(n34, 0.0);
            for (ab, vab) in v.chunks_exact(n34).enumerate() {
                let pab = self.p[ab];
                let mut t = 0.0;
                for ((x, r), t34) in vab.iter().zip(&self.r).zip(w.t34.iter_mut()) {
                    t += x * r;
                    *t34 += x * pab;
                }
                w.t12.push(t);
            }
            for i in 0..n1 {
                for j in 0..n2 {
                    let t = w.t12[i * n2 + j];
                    let (mu, nu) = (o1 + i, o2 + j);
                    gx[mu * nbf + nu] += t;
                    if blk.sym12 {
                        gx[nu * nbf + mu] += t;
                    }
                }
            }
            if blk.sym1234 {
                for k in 0..n3 {
                    for l in 0..n4 {
                        let t = w.t34[k * n4 + l];
                        let (la, sg) = (o3 + k, o4 + l);
                        gx[la * nbf + sg] += t;
                        if blk.sym34 {
                            gx[sg * nbf + la] += t;
                        }
                    }
                }
            }
        }
        if self.k_on {
            for (buf, len) in [
                (&mut w.gac, n1 * n3),
                (&mut w.gbd, n2 * n4),
                (&mut w.gbc, n2 * n3),
                (&mut w.gad, n1 * n4),
            ] {
                buf.clear();
                buf.resize(len, [0.0; 2]);
            }
            for i in 0..n1 {
                for j in 0..n2 {
                    let vab = &v[(i * n2 + j) * n34..(i * n2 + j + 1) * n34];
                    let kbd = &self.kbd[j * n4..(j + 1) * n4];
                    let kad = &self.kad[i * n4..(i + 1) * n4];
                    for k in 0..n3 {
                        let kac = self.kac[i * n3 + k];
                        let kbc = self.kbc[j * n3 + k];
                        let vc = &vab[k * n4..(k + 1) * n4];
                        let mut gac = [0.0; 2];
                        let mut gbc = [0.0; 2];
                        let gbd = &mut w.gbd[j * n4..(j + 1) * n4];
                        let gad = &mut w.gad[i * n4..(i + 1) * n4];
                        for l in 0..n4 {
                            let x = vc[l];
                            gac[0] += x * kbd[l][0];
                            gac[1] += x * kbd[l][1];
                            gbc[0] += x * kad[l][0];
                            gbc[1] += x * kad[l][1];
                            gbd[l][0] += x * kac[0];
                            gbd[l][1] += x * kac[1];
                            gad[l][0] += x * kbc[0];
                            gad[l][1] += x * kbc[1];
                        }
                        let e = &mut w.gac[i * n3 + k];
                        e[0] += gac[0];
                        e[1] += gac[1];
                        let e = &mut w.gbc[j * n3 + k];
                        e[0] += gbc[0];
                        e[1] += gbc[1];
                    }
                }
            }
            // G_μλ (perm 1) and G_λμ (perm 5).
            for i in 0..n1 {
                for k in 0..n3 {
                    let [x, y] = w.gac[i * n3 + k];
                    let (mu, la) = (o1 + i, o3 + k);
                    gx[mu * nbf + la] += x;
                    gx[la * nbf + mu] += y;
                }
            }
            // G_νσ (perm 4) and G_σν (perm 8).
            for j in 0..n2 {
                for l in 0..n4 {
                    let [x, y] = w.gbd[j * n4 + l];
                    let (nu, sg) = (o2 + j, o4 + l);
                    gx[nu * nbf + sg] += x;
                    gx[sg * nbf + nu] += y;
                }
            }
            // G_νλ (perm 2) and G_λν (perm 6).
            for j in 0..n2 {
                for k in 0..n3 {
                    let [x, y] = w.gbc[j * n3 + k];
                    let (nu, la) = (o2 + j, o3 + k);
                    gx[nu * nbf + la] += x;
                    gx[la * nbf + nu] += y;
                }
            }
            // G_μσ (perm 3) and G_σμ (perm 7).
            for i in 0..n1 {
                for l in 0..n4 {
                    let [x, y] = w.gad[i * n4 + l];
                    let (mu, sg) = (o1 + i, o4 + l);
                    gx[mu * nbf + sg] += x;
                    gx[sg * nbf + mu] += y;
                }
            }
        }
    }
}

/// Scatter one quartet's (derivative) integrals into `G = J(D^J) − k·K(D^K)`
/// element by element over [`equivalent_perms`] (the former kernel, kept as
/// the test oracle of [`FockTiles::scatter`]).
#[cfg(test)]
fn scatter_g(gx: &mut Array2<f64>, v: &[f64], blk: &QuartetBlock, spec: &FockSpec<'_>) {
    let (dj, dk, k) = (spec.coulomb, spec.exchange, spec.k_scale);
    let [n1, n2, n3, n4] = blk.n;
    let [o1, o2, o3, o4] = blk.o;
    let mut idx = 0;
    for a in 0..n1 {
        for b in 0..n2 {
            for c in 0..n3 {
                for dd in 0..n4 {
                    let val = v[idx];
                    idx += 1;
                    if val == 0.0 {
                        continue;
                    }
                    let (perms, np) = equivalent_perms([o1 + a, o2 + b, o3 + c, o4 + dd], blk);
                    for &[p, q, r, t] in &perms[..np] {
                        gx[(p, q)] += val * dj[(r, t)];
                        gx[(p, r)] -= k * val * dk[(q, t)];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
/// The distinct index permutations of `(μν|λσ)` a canonical quartet stands
/// for — the same set, in the same order, that
/// [`crate::gradient::sum_equivalent_perms`] sums Γ over.
fn equivalent_perms(i: [usize; 4], blk: &QuartetBlock) -> ([[usize; 4]; 8], usize) {
    let [mu, nu, la, sg] = i;
    let (s12, s34, s1234) = (blk.sym12, blk.sym34, blk.sym1234);
    let candidates = [
        (true, [mu, nu, la, sg]),
        (s12, [nu, mu, la, sg]),
        (s34, [mu, nu, sg, la]),
        (s12 && s34, [nu, mu, sg, la]),
        (s1234, [la, sg, mu, nu]),
        (s1234 && s12, [la, sg, nu, mu]),
        (s1234 && s34, [sg, la, mu, nu]),
        (s1234 && s12 && s34, [sg, la, nu, mu]),
    ];
    let mut out = [[0usize; 4]; 8];
    let mut n = 0;
    for (keep, perm) in candidates {
        if keep {
            out[n] = perm;
            n += 1;
        }
    }
    (out, n)
}

// ---------------------------------------------------------------------------
// Term 5: CPHF orbital response
// ---------------------------------------------------------------------------

/// Unsymmetrized response term plus CPHF diagnostics.
struct ResponseTerm {
    raw: Array2<f64>,
    iterations: Vec<usize>,
    max_residual: f64,
}

impl ResponseTerm {
    fn new(raw: Array2<f64>, sols: &[CphfSolution]) -> Self {
        ResponseTerm {
            raw,
            iterations: sols.iter().map(|s| s.iterations).collect(),
            max_residual: sols.iter().fold(0.0f64, |m, s| m.max(s.residual)),
        }
    }
}

/// Converged canonical MOs of one spin (or the restricted set) split into
/// occupied/virtual blocks.
struct MoFrame<'a> {
    c: ArrayView2<'a, f64>,
    c_occ: ArrayView2<'a, f64>,
    c_vir: ArrayView2<'a, f64>,
    eps_occ: Array1<f64>,
    /// `ε_a − ε_i`, nvir × nocc (the CPHF diagonal and preconditioner).
    denom: Array2<f64>,
    /// Electrons per occupied orbital: 2 (RHF) or 1 (one UHF spin).
    occ: f64,
}

impl<'a> MoFrame<'a> {
    fn new(c: &'a Array2<f64>, eps: &[f64], nocc: usize, occ: f64) -> Self {
        let nmo = c.ncols();
        let eps_occ = Array1::from(eps[..nocc].to_vec());
        let denom = Array2::from_shape_fn((nmo - nocc, nocc), |(a, i)| eps[nocc + a] - eps[i]);
        MoFrame {
            c: c.view(),
            c_occ: c.slice(s![.., ..nocc]),
            c_vir: c.slice(s![.., nocc..]),
            eps_occ,
            denom,
            occ,
        }
    }

    fn nocc(&self) -> usize {
        self.c_occ.ncols()
    }

    /// `D1(U) = occ · (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)` for a virtual–occupied rotation U.
    fn response_density(&self, u_vo: &Array2<f64>) -> Array2<f64> {
        let half = self.c_vir.dot(u_vo).dot(&self.c_occ.t());
        self.occ * (&half + &half.t())
    }

    /// `D_oo = −occ · C_o S_oo C_oᵀ`, the density of the fixed occupied block
    /// `U_oo = −½ S_oo`.
    fn occupied_density(&self, s1_oo: &Array2<f64>) -> Array2<f64> {
        -self.occ * self.c_occ.dot(s1_oo).dot(&self.c_occ.t())
    }

    /// `X = occ · C_v U` with [`Self::response_density`] `= X C_oᵀ + C_o Xᵀ`.
    fn response_factor(&self, u_vo: &Array2<f64>) -> Array2<f64> {
        self.occ * self.c_vir.dot(u_vo)
    }

    /// `X = −(occ/2) · C_o S_oo` with [`Self::occupied_density`]
    /// `= X C_oᵀ + C_o Xᵀ` (`S_oo` symmetric).
    fn occupied_factor(&self, s1_oo: &Array2<f64>) -> Array2<f64> {
        (-0.5 * self.occ) * self.c_occ.dot(s1_oo)
    }

    /// `Cᵀ M C_occ` (nmo × nocc).
    fn to_mo(&self, m: &Array2<f64>) -> Array2<f64> {
        self.c.t().dot(m).dot(&self.c_occ)
    }

    /// [`MoFrame::to_mo`] of every matrix in `mats`.
    fn to_mo_all(&self, mats: &[Array2<f64>]) -> Vec<Array2<f64>> {
        mats.iter().map(|m| self.to_mo(m)).collect()
    }

    /// `C_vᵀ M C_occ` (nvir × nocc).
    fn vo(&self, m: &Array2<f64>) -> Array2<f64> {
        self.c_vir.t().dot(m).dot(&self.c_occ)
    }
}

/// A Coulomb matrix and the per-spin exchange matrices.
type UhfJk = (Array2<f64>, [Array2<f64>; 2]);

/// Exact four-centre two-electron potentials for the CPHF, one engine pool
/// reused across every iteration.
struct TwoElectronBuilder<'a> {
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    pool: EnginePool,
    /// RI-J: the SCF's `DfJ` replaces the exact Coulomb matrix (exchange stays
    /// the exact four-centre `K`).
    df_j: Option<std::cell::RefCell<crate::df_j::DfJ<'static>>>,
    /// RI-K: the SCF's `DfK` replaces the exact exchange matrix (its density
    /// path takes the indefinite response densities).
    df_k: Option<std::cell::RefCell<crate::df_k::DfK<'static>>>,
    /// RI-K of factored densities: `L_P = B_P C_o` of the solve's occupied
    /// block, one slot per spin (RHF/RKS use slot 0, the open-shell kernels
    /// slot `σ` for `C_σ,o`), built at the first factored exchange and
    /// rebuilt whenever a different `C_o` is passed to that slot
    /// ([`crate::df_k::DfK::build_factored_many`]).
    k_half: std::cell::RefCell<[Option<crate::df_k::OccHalfTransform>; 2]>,
    /// Tests only: fitted K through the density path for every density (the
    /// oracle of the factored route).
    k_density_path: bool,
    /// RHF-only options of `G`.
    rhf_g: RhfG<'a>,
    /// Mutation tests only (UHF): the UHF channel defects of [`UhfDfMutants`]
    /// that act inside the CPHF kernel.
    uhf_mutants: UhfDfMutants,
    /// Spin-polarized Kohn-Sham (UKS): the spin-coupled XC kernel response and
    /// the global-hybrid fraction `a`, so the UHF `v_σ` becomes
    /// `J(D1_α + D1_β) − a K(D1_σ) + V1^σ_xc[D1_α, D1_β]`; `None` for every
    /// Hartree-Fock path.
    uks_xc: Option<(&'a UksXcResponseFn<'a>, f64)>,
    /// Spin-polarized Kohn-Sham in the MO form the CPKS iterates in: the
    /// kernel and the global-hybrid fraction `a`. Its responses are added by
    /// the solver on the MO blocks ([`Self::xc_mo_uhf`]), not to `v_σ`.
    uks_xc_mo: Option<(&'a crate::ks_fixed_grid::PolarizedXcMoResponse, f64)>,
    /// `FERRIC_TIMING` phase totals of the `G` builds (exact J/K, fitted J,
    /// fitted K, XC kernel); inert when timing is off.
    phases: std::cell::RefCell<ferric_core::timing::PhaseAccumulator>,
    /// Band bytes of the exact J/K reductions and of the CPHF lockstep block
    /// ([`cphf_block`]): the run's ([`hessian_band_bytes`]) when the driver
    /// sets it, else the env/auto budget's.
    band_bytes: usize,
}

/// The factored form `D_k = X_k C_oᵀ + C_o X_kᵀ` of a block of RHF/RKS
/// densities: the occupied block `C_o` and one `X_k` (`n × nocc`) per
/// density, in order. The fitted exchange of such densities goes through
/// [`crate::df_k::DfK::build_factored_many`].
type KFactors<'c, 'x> = (ArrayView2<'c, f64>, &'x [Array2<f64>]);

/// The per-spin factored form of a block of open-shell spin-density pairs:
/// `D_σ,k = X_σ,k C_σ,oᵀ + C_σ,o X_σ,kᵀ`, one [`KFactors`] per spin (α, β).
/// UHF/UKS: `C_σ,o` the spin's occupied MOs, `X_σ = C_σ,v U_σ` or
/// `−½ C_σ,o S_σ,oo`; ROHF: `C_σ,o = C[:, ..n_σ]` of its one orbital set and
/// `X_σ = (C U)[:, ..n_σ]` (`hessian::rohf`).
type UhfKFactors<'c, 'x> = [KFactors<'c, 'x>; 2];

/// One `[α, β]` pair of AO matrices.
type SpinPair = [Array2<f64>; 2];

/// The optional per-spin factored form a `G` build may be given.
type SpinFactors<'c, 'x> = Option<UhfKFactors<'c, 'x>>;

/// RHF-only options of the CPHF `G`.
#[derive(Default)]
struct RhfG<'a> {
    /// Mutation tests only: build `K − ½J` instead of `J − ½K`.
    swap_jk: bool,
    /// Kohn-Sham: the exchange-correlation kernel response `V1_xc[D1]` added to
    /// the RHF `G(D1)`; `None` for every Hartree-Fock path.
    xc: Option<&'a XcResponseFn<'a>>,
    /// Kohn-Sham in the MO form the CPKS iterates in: the kernel whose
    /// projected responses the solver adds ([`TwoElectronBuilder::xc_mo_rhf`]);
    /// `G` itself then carries no XC term.
    xc_mo: Option<&'a crate::ks_fixed_grid::XcMoResponse>,
    /// Kohn-Sham global-hybrid fraction `a` of exact exchange: the Kohn-Sham
    /// `G(D) = J(D) − (a/2)K(D) + V1_xc[D]`. Read only for Kohn-Sham (`xc` or
    /// `xc_mo` set).
    exx: f64,
}

impl RhfG<'_> {
    fn kohn_sham(&self) -> bool {
        self.xc.is_some() || self.xc_mo.is_some()
    }
}

/// The XC potential responses to a block of symmetric AO density changes, one
/// per density, in order (applied in lockstep, see
/// [`crate::ks_fixed_grid::XcResponse::apply_many`]).
type XcResponseFn<'a> = dyn Fn(&[&Array2<f64>]) -> Vec<Array2<f64>> + 'a;

/// The spin-coupled XC potential responses `(V1^α, V1^β)` to a block of
/// symmetric spin density changes `(D1_α, D1_β)`, one pair per coordinate.
type UksXcResponseFn<'a> = dyn Fn(&[[&Array2<f64>; 2]]) -> Vec<[Array2<f64>; 2]> + 'a;

impl<'a> TwoElectronBuilder<'a> {
    fn new(
        ctx: &'a ParallelContext,
        prep: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
    ) -> Result<Self, FerricError> {
        let pool = EnginePool::new(
            bounds.op,
            prep,
            ferric_integrals::engine_pool::eri_precision(),
        )?;
        Ok(TwoElectronBuilder {
            ctx,
            prep,
            bounds,
            pool,
            df_j: None,
            df_k: None,
            k_half: Default::default(),
            k_density_path: false,
            rhf_g: RhfG::default(),
            uhf_mutants: UhfDfMutants::default(),
            uks_xc: None,
            uks_xc_mo: None,
            phases: Default::default(),
            band_bytes: crate::reduce::default_band_bytes(),
        })
    }

    /// Size the exact J/K reduction bands and the CPHF lockstep block from
    /// `band_bytes` (the run's, [`hessian_band_bytes`]).
    fn with_band_bytes(mut self, band_bytes: usize) -> Self {
        self.band_bytes = band_bytes;
        self
    }

    /// Spin-polarized Kohn-Sham: add the spin-coupled XC kernel response to the
    /// UHF `v_σ` and scale its exchange by `exx` (0 for a pure functional).
    fn with_uks_xc_response(mut self, xc: &'a UksXcResponseFn<'a>, exx: f64) -> Self {
        self.uks_xc = Some((xc, exx));
        self
    }

    /// Kohn-Sham with the XC kernel in MO form: `G` is Coulomb and
    /// `−(exx/2)·K`; the solver adds the kernel's projected responses.
    fn with_xc_mo_response(mut self, xc: &'a crate::ks_fixed_grid::XcMoResponse, exx: f64) -> Self {
        self.rhf_g.xc_mo = Some(xc);
        self.rhf_g.exx = exx;
        self
    }

    /// Spin-polarized Kohn-Sham with the XC kernel in MO form (see
    /// [`Self::with_xc_mo_response`]).
    fn with_uks_xc_mo_response(
        mut self,
        xc: &'a crate::ks_fixed_grid::PolarizedXcMoResponse,
        exx: f64,
    ) -> Self {
        self.uks_xc_mo = Some((xc, exx));
        self
    }

    /// The MO-form XC responses `C_outᵀ V1_xc[D1(U)] C_o` of the rotations
    /// `us` (rows `input`), or `None` without an MO kernel.
    fn xc_mo_rhf(
        &self,
        us: &[&Array2<f64>],
        input: MoRows,
        output: MoRows,
    ) -> Option<Vec<Array2<f64>>> {
        let xc = self.rhf_g.xc_mo?;
        Some(self.timed("XC kernel apply", || xc.apply_many(us, input, output)))
    }

    /// [`Self::xc_mo_rhf`] for spin-rotation pairs (UKS).
    fn xc_mo_uhf(
        &self,
        us: &[[&Array2<f64>; 2]],
        input: MoRows,
        output: MoRows,
    ) -> Option<Vec<[Array2<f64>; 2]>> {
        let (xc, _) = self.uks_xc_mo?;
        Some(self.timed("XC kernel apply", || xc.apply_many(us, input, output)))
    }

    /// The UKS exchange fraction (1 for Hartree-Fock) and whether the
    /// reference is Hartree-Fock.
    fn uhf_exx(&self) -> (f64, bool) {
        match (self.uks_xc, self.uks_xc_mo) {
            (Some((_, exx)), _) | (None, Some((_, exx))) => (exx, false),
            (None, None) => (1.0, true),
        }
    }

    /// Add the Kohn-Sham XC kernel response to the RHF `G`, which is then
    /// Coulomb, `−(exx/2)·K` (`exx` = 0 for a pure functional) and that
    /// response: the AO route, the oracle of the MO kernel (tests only).
    #[cfg(test)]
    fn with_xc_response(mut self, xc: Option<&'a XcResponseFn<'a>>, exx: f64) -> Self {
        self.rhf_g.xc = xc;
        self.rhf_g.exx = exx;
        self
    }

    /// Fitted K through the density path for every density (the oracle of the
    /// factored route; tests and the `cphf_density_path_k` oracle switch of
    /// [`UhfDfMutants`] / [`ks::KsFixedGridMutants`] only).
    fn with_density_path_k(mut self) -> Self {
        self.k_density_path = true;
        self
    }

    /// [`Self::with_density_path_k`] when `on`.
    fn with_density_path_k_if(self, on: bool) -> Self {
        if on {
            self.with_density_path_k()
        } else {
            self
        }
    }

    /// Replace the exact Coulomb and/or exchange matrix of `G` by the SCF's
    /// own fitted builders.
    fn fitted(
        mut self,
        df_j: Option<crate::df_j::DfJ<'static>>,
        df_k: Option<crate::df_k::DfK<'static>>,
        swap_jk: bool,
    ) -> Self {
        self.df_j = df_j.map(std::cell::RefCell::new);
        self.df_k = df_k.map(std::cell::RefCell::new);
        self.rhf_g.swap_jk = swap_jk;
        self
    }

    fn with_uhf_mutants(mut self, m: UhfDfMutants) -> Self {
        if m.cphf_exact_k {
            // Mutant: the exact four-centre K where the SCF fitted it.
            self.df_k = None;
        }
        self = self.with_density_path_k_if(m.cphf_density_path_k);
        self.uhf_mutants = m;
        self
    }

    /// Exact `(J(D), K(D))` for a symmetric `D`, homogeneous in `D`
    /// ([`crate::rhf::build_jk_with_pool_homogeneous`]): the CPHF search
    /// directions shrink with the residual, and the absolute J/K screen would
    /// otherwise drop a growing share of their coupling.
    fn jk(&self, d: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        self.timed("exact J/K build", || self.jk_untimed(d))
    }

    /// Run `f`, adding its wall time to `label` in [`Self::phases`] (inert
    /// when `FERRIC_TIMING` is off).
    fn timed<T>(&self, label: &'static str, f: impl FnOnce() -> T) -> T {
        let token = self.phases.borrow().begin(label);
        let out = f();
        self.phases.borrow_mut().stop(token);
        out
    }

    /// Print the `G` phase table under `title` (`FERRIC_TIMING` only).
    fn report_phases(&self, title: &str) {
        self.phases.borrow().report(title);
    }

    fn jk_untimed(&self, d: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let n = d.nrows();
        let mut j = Array2::<f64>::zeros((n, n));
        let mut k = Array2::<f64>::zeros((n, n));
        crate::rhf::build_jk_with_pool_homogeneous(
            self.ctx,
            self.prep,
            self.bounds,
            CPHF_JK_THRESH,
            d,
            &mut j,
            &mut k,
            &self.pool,
            self.band_bytes,
        )?;
        Ok((j, k))
    }

    /// The exact Coulomb matrices of `jd` and exchange matrices of `kd` from
    /// one quartet pass ([`crate::rhf::build_multi_jk_with_pool_homogeneous`]).
    fn multi_jk(
        &self,
        jd: &[&Array2<f64>],
        kd: &[&Array2<f64>],
    ) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
        self.timed("exact J/K build (block)", || {
            crate::rhf::build_multi_jk_with_pool_homogeneous(
                self.ctx,
                self.prep,
                self.bounds,
                CPHF_JK_THRESH,
                jd,
                kd,
                &self.pool,
                self.band_bytes,
            )
        })
    }

    /// The RHF/RKS `G(D) = J(D) − (a/2)·K(D) + V1_xc[D]` of many symmetric
    /// densities (Hartree-Fock: `a` = 1, no XC term). Where the SCF fitted a
    /// matrix its own builder replaces the exact one (RI-J the Coulomb matrix,
    /// RI-K the exchange matrix); the exact J (and K, unless fitted or `a` = 0)
    /// of all densities come from one quartet pass, the fitted J of all from
    /// one pass over the RI tensor, the XC responses of all from one lockstep
    /// kernel application. With `factors` (the form of every density of `ds`)
    /// the fitted K of all comes from one factored pass
    /// ([`Self::rhf_fitted_exchanges`]).
    fn g_rhf_many(
        &self,
        ds: &[Array2<f64>],
        factors: Option<KFactors<'_, '_>>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        // Hartree-Fock: the whole exchange (`exx` = 1) and no XC response.
        let xc = self.rhf_g.xc;
        let exx = if self.rhf_g.kohn_sham() {
            self.rhf_g.exx
        } else {
            1.0
        };
        let exact_j = self.df_j.is_none();
        let exact_k = exx != 0.0 && self.df_k.is_none();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let none: [&Array2<f64>; 0] = [];
        let (js, ks) = self.multi_jk(
            if exact_j { &refs } else { &none },
            if exact_k { &refs } else { &none },
        )?;
        let coulomb = self.rhf_coulombs(&refs, js)?;
        let mut exchange = self.rhf_exchanges(&refs, ks, factors, exx)?.into_iter();
        let mut v_xc = match xc {
            Some(xc) => self.timed("XC kernel apply", || xc(&refs)),
            None => Vec::new(),
        }
        .into_iter();
        let mut out = Vec::with_capacity(ds.len());
        for mut j in coulomb {
            if let Some(mut k) = exchange.next() {
                if !self.rhf_g.kohn_sham() && self.rhf_g.swap_jk {
                    std::mem::swap(&mut j, &mut k);
                }
                j.scaled_add(-0.5 * exx, &k);
            }
            if let Some(v) = v_xc.next() {
                j += &v;
            }
            out.push(j);
        }
        Ok(out)
    }

    /// [`Self::g_rhf_many`] of the CPHF response densities of the vo
    /// amplitudes `us`, each passed with its exchange factor.
    fn g_rhf_responses(
        &self,
        frame: &MoFrame<'_>,
        us: &[&Array2<f64>],
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let dens: Vec<Array2<f64>> = us.iter().map(|u| frame.response_density(u)).collect();
        let xs: Vec<Array2<f64>> = us.iter().map(|u| frame.response_factor(u)).collect();
        self.g_rhf_many(&dens, Some((frame.c_occ, &xs)))
    }

    /// The Coulomb matrices of `ds`: the SCF's RI-J where it fitted J (all
    /// densities from one pass, [`crate::df_j::DfJ::build_many`]), else the
    /// `exact` matrices of the shared quartet pass.
    fn rhf_coulombs(
        &self,
        ds: &[&Array2<f64>],
        exact: Vec<Array2<f64>>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        match &self.df_j {
            Some(df) => self.timed("fitted J build", || df.borrow_mut().build_many(ds)),
            None if exact.len() == ds.len() => Ok(exact),
            None => Err(FerricError::General(
                "CPHF G: no exact Coulomb matrix was built for these densities".into(),
            )),
        }
    }

    /// The exchange matrix of every density of `ds`, in order: the SCF's RI-K
    /// where it fitted K ([`Self::rhf_fitted_exchanges`]), else the `exact`
    /// matrices of the shared quartet pass. Empty when `exx` = 0.
    fn rhf_exchanges(
        &self,
        ds: &[&Array2<f64>],
        exact: Vec<Array2<f64>>,
        factors: Option<KFactors<'_, '_>>,
        exx: f64,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        if exx == 0.0 {
            return Ok(Vec::new());
        }
        let ks = match self.rhf_fitted_exchanges(ds, factors)? {
            Some(ks) => ks,
            None => ds
                .iter()
                .enumerate()
                .map(|(i, d)| Self::exact_exchange(d, exact.get(i)))
                .collect::<Result<Vec<_>, FerricError>>()?,
        };
        if ks.len() != ds.len() {
            return Err(FerricError::General(
                "CPHF G: one exchange matrix per density expected".into(),
            ));
        }
        Ok(ks)
    }

    /// The `exact` exchange matrix of `d` from the shared quartet pass.
    fn exact_exchange(
        d: &Array2<f64>,
        exact: Option<&Array2<f64>>,
    ) -> Result<Array2<f64>, FerricError> {
        match exact {
            Some(k) if k.dim() == d.dim() => Ok(k.clone()),
            _ => Err(FerricError::General(
                "CPHF G: no exact exchange matrix was built for this density".into(),
            )),
        }
    }

    /// The SCF's RI-K of every density of `ds`, in order, or `None` where the
    /// SCF did not fit K. With `factors` all come from one factored pass over
    /// the tensor ([`crate::df_k::DfK::build_factored_many`]); without them
    /// (or under [`Self::with_density_path_k`]) one density-path build each.
    fn rhf_fitted_exchanges(
        &self,
        ds: &[&Array2<f64>],
        factors: Option<KFactors<'_, '_>>,
    ) -> Result<Option<Vec<Array2<f64>>>, FerricError> {
        use crate::fock::KBuilder;
        let Some(df) = &self.df_k else {
            return Ok(None);
        };
        if let Some((c_occ, xs)) = factors.filter(|_| !self.k_density_path) {
            if xs.len() != ds.len() {
                return Err(FerricError::General(
                    "CPHF G: one exchange factor per density expected".into(),
                ));
            }
            let half = self.occupied_half(df, c_occ, 0)?;
            let xr: Vec<&Array2<f64>> = xs.iter().collect();
            let ks = self.timed("fitted K build", || {
                df.borrow_mut().build_factored_many(&half, &xr)
            })?;
            return Ok(Some(ks));
        }
        self.timed("fitted K build", || {
            ds.iter()
                .map(|d| {
                    let mut k = Array2::<f64>::zeros(d.dim());
                    df.borrow_mut().build(d, &mut k)?;
                    Ok(k)
                })
                .collect::<Result<Vec<_>, FerricError>>()
        })
        .map(Some)
    }

    /// `L_P = B_P C_o` for `c_occ` in cache `slot` (the spin): the one built
    /// for this solve, or built now when there is none or it belongs to
    /// another `C_o`.
    fn occupied_half(
        &self,
        df: &std::cell::RefCell<crate::df_k::DfK<'static>>,
        c_occ: ArrayView2<'_, f64>,
        slot: usize,
    ) -> Result<std::cell::Ref<'_, crate::df_k::OccHalfTransform>, FerricError> {
        let stale = self.k_half.borrow()[slot]
            .as_ref()
            .is_none_or(|h| h.c_occ() != c_occ);
        if stale {
            // Release the stale tensor (and its pool charge) before building.
            self.k_half.borrow_mut()[slot] = None;
            let half = self.timed("fitted K half-transform", || {
                df.borrow_mut().occupied_half_transform(c_occ)
            })?;
            self.k_half.borrow_mut()[slot] = Some(half);
        }
        Ok(std::cell::Ref::map(self.k_half.borrow(), |h| {
            h[slot].as_ref().expect("built above")
        }))
    }

    /// The SCF's RI-K `[K(D_α), K(D_β)]` of every spin pair of `ds`, in
    /// order. With `factors` (the per-spin form of every pair) each spin's
    /// matrices come from one factored pass over the tensor with that spin's
    /// `L_P = B_P C_σ,o` ([`crate::df_k::DfK::build_factored_many`]); without
    /// them (or under [`Self::with_density_path_k`]) one density-path build
    /// per spin density. The `cphf_k_from_total` mutant of [`UhfDfMutants`]
    /// gives both spins `K(D_α + D_β)` on either route.
    fn uhf_fitted_exchanges(
        &self,
        df: &std::cell::RefCell<crate::df_k::DfK<'static>>,
        ds: &[[Array2<f64>; 2]],
        factors: Option<UhfKFactors<'_, '_>>,
    ) -> Result<Vec<[Array2<f64>; 2]>, FerricError> {
        let Some(factors) = factors.filter(|_| !self.k_density_path) else {
            return ds.iter().map(|d| self.fitted_exchange(df, d)).collect();
        };
        let mut per_spin: [Vec<Array2<f64>>; 2] = Default::default();
        for (sp, (c_occ, xs)) in factors.into_iter().enumerate() {
            if xs.len() != ds.len() {
                return Err(FerricError::General(
                    "CPHF G: one exchange factor per spin density expected".into(),
                ));
            }
            let half = self.occupied_half(df, c_occ, sp)?;
            let xr: Vec<&Array2<f64>> = xs.iter().collect();
            per_spin[sp] = self.timed("fitted K build", || {
                df.borrow_mut().build_factored_many(&half, &xr)
            })?;
        }
        let [ka, kb] = per_spin;
        Ok(ka
            .into_iter()
            .zip(kb)
            .map(|(a, b)| {
                if self.uhf_mutants.cphf_k_from_total {
                    let t = a + &b;
                    [t.clone(), t]
                } else {
                    [a, b]
                }
            })
            .collect())
    }

    /// [`Self::g_uhf`] of many spin-density pairs: the exact J of every total
    /// density (and the K of every spin density, for Hartree-Fock or a hybrid,
    /// where the SCF did not fit them) in one quartet pass, the fitted J of
    /// every total density in one RI pass, the fitted K of every spin density
    /// in one factored pass per spin when `factors` gives their form
    /// ([`Self::uhf_fitted_exchanges`]), and the XC responses of every pair in
    /// one lockstep kernel application.
    fn g_uhf_many(
        &self,
        ds: &[[Array2<f64>; 2]],
        factors: Option<UhfKFactors<'_, '_>>,
    ) -> Result<Vec<[Array2<f64>; 2]>, FerricError> {
        // Hartree-Fock: the whole exchange (`exx` = 1) and no XC response.
        let xc = self.uks_xc.map(|(xc, _)| xc);
        let (exx, hartree_fock) = self.uhf_exx();
        let (js, ks) = self.uhf_exact_jk_many(ds, exx)?;
        let coulomb = match &self.df_j {
            Some(df) => self.fitted_coulombs(df, ds)?,
            None => js,
        };
        let mut fitted_k = match &self.df_k {
            Some(df) if exx != 0.0 => self.uhf_fitted_exchanges(df, ds, factors)?,
            _ => Vec::new(),
        }
        .into_iter();
        let mut v_xc = self.uks_xc_many(xc, ds).into_iter();
        let mut out = Vec::with_capacity(ds.len());
        for (i, j) in coulomb.into_iter().enumerate() {
            let (mut ga, mut gb) = match v_xc.next() {
                Some([va, vb]) => (&j + &va, j + &vb),
                None => (j.clone(), j),
            };
            if exx != 0.0 {
                let [ka, kb] =
                    self.uhf_exchange(fitted_k.next(), ks.get(2 * i..2 * i + 2), hartree_fock)?;
                ga.scaled_add(-exx, &ka);
                gb.scaled_add(-exx, &kb);
            }
            out.push([ga, gb]);
        }
        Ok(out)
    }

    /// The exact `J(D_α + D_β)` of every pair (unless fitted) and `K(D_σ)` of
    /// every spin density (unless fitted or `exx` = 0), from one quartet pass.
    fn uhf_exact_jk_many(
        &self,
        ds: &[[Array2<f64>; 2]],
        exx: f64,
    ) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
        let totals: Vec<Array2<f64>> = if self.df_j.is_none() {
            ds.iter().map(|d| &d[0] + &d[1]).collect()
        } else {
            Vec::new()
        };
        let jd: Vec<&Array2<f64>> = totals.iter().collect();
        let kd: Vec<&Array2<f64>> = if exx != 0.0 && self.df_k.is_none() {
            ds.iter().flat_map(|d| [&d[0], &d[1]]).collect()
        } else {
            Vec::new()
        };
        self.multi_jk(&jd, &kd)
    }

    /// The UKS XC responses of every pair of `ds` in one lockstep application;
    /// empty for Hartree-Fock (`xc` = `None`).
    fn uks_xc_many(
        &self,
        xc: Option<&UksXcResponseFn<'_>>,
        ds: &[[Array2<f64>; 2]],
    ) -> Vec<[Array2<f64>; 2]> {
        let Some(xc) = xc else {
            return Vec::new();
        };
        let pairs: Vec<[&Array2<f64>; 2]> = ds.iter().map(|d| [&d[0], &d[1]]).collect();
        self.timed("XC kernel apply", || xc(&pairs))
    }

    /// The per-spin exchange matrices `[K(D_α), K(D_β)]`: the SCF's RI-K
    /// pair `fitted` where it fitted K, else the `exact` pair of the shared
    /// quartet pass. `hartree_fock` applies the UHF CPHF mutant of
    /// [`UhfDfMutants`].
    fn uhf_exchange(
        &self,
        fitted: Option<[Array2<f64>; 2]>,
        exact: Option<&[Array2<f64>]>,
        hartree_fock: bool,
    ) -> Result<[Array2<f64>; 2], FerricError> {
        let mut k = match (fitted, exact) {
            (Some(k), _) => k,
            (None, Some([ka, kb])) if self.df_k.is_none() => [ka.clone(), kb.clone()],
            (None, _) => {
                return Err(FerricError::General(
                    "CPHF G: no exact exchange matrices were built for this density pair".into(),
                ))
            }
        };
        if hartree_fock && self.uhf_mutants.cphf_wrong_spin_k {
            k.swap(0, 1);
        }
        Ok(k)
    }

    /// UHF spin potentials `v_σ = J(D_α + D_β) − K(D_σ)` for spin densities
    /// `d = [D_α, D_β]` (PySCF `gen_response` of a UHF object, `hermi = 1`).
    /// With `factors` (one factor per spin, the form of `d`) the fitted K
    /// takes the factored route ([`Self::uhf_fitted_exchanges`]).
    fn g_uhf(&self, d: &SpinPair, factors: SpinFactors<'_, '_>) -> Result<SpinPair, FerricError> {
        if let Some((xc, exx)) = self.uks_xc {
            return self.g_uks(d, xc, exx, factors);
        }
        let (j, [ka, kb]) = self.uhf_jk(d, factors)?;
        Ok([&j - &ka, j - &kb])
    }

    /// The UKS `v_σ = J(D1_α + D1_β) − a K(D1_σ) + V1^σ_xc`. The exact quartet
    /// loop runs only for what the SCF did not fit; a pure functional builds
    /// no exchange (and an exact J from the total density, one build).
    fn g_uks(
        &self,
        d: &[Array2<f64>; 2],
        xc: &UksXcResponseFn<'_>,
        exx: f64,
        factors: Option<UhfKFactors<'_, '_>>,
    ) -> Result<[Array2<f64>; 2], FerricError> {
        let zero = || Array2::<f64>::zeros(d[0].dim());
        // The exact quartet pass builds only what is not fitted: J alone for a
        // pure functional, J and both spin K in ONE pass for a hybrid.
        let exact_j = self.df_j.is_none();
        let exact_k = exx != 0.0 && self.df_k.is_none();
        let (mut j, mut k) = if exact_j || exact_k {
            let (j, k) = self.timed("exact J/K build", || {
                crate::rhf::build_spin_jk_with_pool_homogeneous(
                    self.ctx,
                    self.prep,
                    self.bounds,
                    CPHF_JK_THRESH,
                    [&d[0], &d[1]],
                    exact_k,
                    &self.pool,
                    self.band_bytes,
                )
            })?;
            (j, k.unwrap_or_else(|| [zero(), zero()]))
        } else {
            (zero(), [zero(), zero()])
        };
        if let Some(df) = &self.df_j {
            j = self.fitted_coulomb(df, d)?;
        }
        if exx != 0.0 {
            if let Some(df) = &self.df_k {
                k = self.fitted_exchange_pair(df, d, factors)?;
            }
        }
        let [va, vb] = self
            .timed("XC kernel apply", || xc(&[[&d[0], &d[1]]]))
            .remove(0);
        let [ka, kb] = k;
        let mut ga = &j + &va;
        ga.scaled_add(-exx, &ka);
        let mut gb = j + &vb;
        gb.scaled_add(-exx, &kb);
        Ok([ga, gb])
    }

    /// The Coulomb matrix of the TOTAL response density and the exchange matrix
    /// of each spin's response density. Where the SCF fitted a matrix its own
    /// builder replaces the exact one: RI-J on the total density (one Coulomb
    /// matrix for both spins), RI-K per spin density (the fitted exchange never
    /// couples the spins; with `factors` it takes the factored route, else
    /// the density path takes the indefinite response densities as they are).
    fn uhf_jk(&self, d: &SpinPair, factors: SpinFactors<'_, '_>) -> Result<UhfJk, FerricError> {
        let (mut j, mut k) = self.exact_spin_jk(d)?;
        if let Some(df) = &self.df_j {
            j = self.fitted_coulomb(df, d)?;
        }
        if let Some(df) = &self.df_k {
            k = self.fitted_exchange_pair(df, d, factors)?;
        }
        if self.uhf_mutants.cphf_wrong_spin_k {
            k.swap(0, 1);
        }
        Ok((j, k))
    }

    /// Exact `J(D_α + D_β)` and per-spin `K(D_σ)`; nothing is built (zeros)
    /// when both are fitted, as the shared quartet loop builds J and K together
    /// so a half-fitted case costs what the exact one does.
    fn exact_spin_jk(&self, d: &[Array2<f64>; 2]) -> Result<UhfJk, FerricError> {
        if self.df_j.is_some() && self.df_k.is_some() {
            let zero = || Array2::<f64>::zeros(d[0].dim());
            return Ok((zero(), [zero(), zero()]));
        }
        let (ja, ka) = self.jk(&d[0])?;
        let (jb, kb) = self.jk(&d[1])?;
        Ok((ja + &jb, [ka, kb]))
    }

    /// The fitted Coulomb matrix of the total density of one spin pair.
    fn fitted_coulomb(
        &self,
        df: &std::cell::RefCell<crate::df_j::DfJ<'static>>,
        d: &[Array2<f64>; 2],
    ) -> Result<Array2<f64>, FerricError> {
        Ok(self.fitted_coulombs(df, std::slice::from_ref(d))?.remove(0))
    }

    /// The fitted Coulomb matrices of the total densities `D_α + D_β` of every
    /// spin pair of `ds`, all from one pass over the RI tensor
    /// ([`crate::df_j::DfJ::build_many`]).
    fn fitted_coulombs(
        &self,
        df: &std::cell::RefCell<crate::df_j::DfJ<'static>>,
        ds: &[[Array2<f64>; 2]],
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let totals: Vec<Array2<f64>> = ds
            .iter()
            .map(|d| {
                if self.uhf_mutants.cphf_j_from_alpha {
                    d[0].clone()
                } else {
                    &d[0] + &d[1]
                }
            })
            .collect();
        let refs: Vec<&Array2<f64>> = totals.iter().collect();
        self.timed("fitted J build", || df.borrow_mut().build_many(&refs))
    }

    /// [`Self::uhf_fitted_exchanges`] of one spin pair.
    fn fitted_exchange_pair(
        &self,
        df: &std::cell::RefCell<crate::df_k::DfK<'static>>,
        d: &[Array2<f64>; 2],
        factors: Option<UhfKFactors<'_, '_>>,
    ) -> Result<[Array2<f64>; 2], FerricError> {
        Ok(self
            .uhf_fitted_exchanges(df, std::slice::from_ref(d), factors)?
            .remove(0))
    }

    /// The density-path RI-K `[K(D_α), K(D_β)]` of one spin pair (the oracle
    /// of the factored route, and the route for densities given without
    /// their factors).
    fn fitted_exchange(
        &self,
        df: &std::cell::RefCell<crate::df_k::DfK<'static>>,
        d: &[Array2<f64>; 2],
    ) -> Result<[Array2<f64>; 2], FerricError> {
        use crate::fock::KBuilder;
        let mut k = [
            Array2::<f64>::zeros(d[0].dim()),
            Array2::<f64>::zeros(d[1].dim()),
        ];
        let total = &d[0] + &d[1];
        for sp in 0..2 {
            let dens = if self.uhf_mutants.cphf_k_from_total {
                &total
            } else {
                &d[sp]
            };
            self.timed("fitted K build", || df.borrow_mut().build(dens, &mut k[sp]))?;
        }
        Ok(k)
    }
}

/// Term 5 (PySCF `hess_elec` after `solve_mo1`), unsymmetrized:
///
/// ```text
///   R[x, y] = 4 Σ_pi F^x_pi U^y_pi − 4 Σ_pi S^x_pi ε_i U^y_pi − 2 Σ_ij S^x_ij ε^y_ij
/// ```
///
/// with `p` over all MOs, `i, j` occupied, MO-basis `F^x = Cᵀ ∂F/∂x|_D C_occ`
/// and `S^x = Cᵀ ∂S/∂x C_occ`, from the caller's `G` builder (the Kohn-Sham
/// path adds the XC kernel response to it).
fn cpks_response_with(
    g: &TwoElectronBuilder<'_>,
    rhf: &ScfResult,
    nocc: usize,
    first: &FirstOrderAo,
) -> Result<ResponseTerm, FerricError> {
    let rhf = &*rhf.retained()?;
    let frame = MoFrame::new(rhf.mos_r(), rhf.eps_r(), nocc, 2.0);
    let (h1_mo, s1_mo) = g.timed("MO transforms + assembly", || {
        (frame.to_mo_all(&first.f1[0]), frame.to_mo_all(&first.s1))
    });
    let sols = solve_cphf_block(g, &frame, &h1_mo, &s1_mo)?;
    let raw = g.timed("MO transforms + assembly", || {
        assemble_response(&h1_mo, &s1_mo, &sols, &frame)
    });
    Ok(ResponseTerm::new(raw, &sols))
}

/// UHF term 5 (PySCF `uhf.hess_elec` after `uhf.solve_mo1` → `ucphf.solve`),
/// unsymmetrized: [`assemble_response`] of each spin (unit occupation), summed,
/// from the caller's `G` builder (the UKS path adds the spin-coupled XC kernel
/// response to it).
fn ucphf_response_with(
    g: &TwoElectronBuilder<'_>,
    uhf: &ScfResult,
    nocc: [usize; 2],
    first: &FirstOrderAo,
) -> Result<ResponseTerm, FerricError> {
    let uhf = &*uhf.retained()?;
    let frames = [
        MoFrame::new(uhf.mos_a(), uhf.eps_a(), nocc[0], 1.0),
        MoFrame::new(uhf.mos_b(), uhf.eps_b(), nocc[1], 1.0),
    ];
    let (h1_mo, s1_mo) = g.timed("MO transforms + assembly", || {
        let h1_mo = [
            frames[0].to_mo_all(&first.f1[0]),
            frames[1].to_mo_all(&first.f1[1]),
        ];
        let s1_mo = [
            frames[0].to_mo_all(&first.s1),
            frames[1].to_mo_all(&first.s1),
        ];
        (h1_mo, s1_mo)
    });
    let sols = solve_ucphf_block(g, &frames, &h1_mo, &s1_mo)?;
    let raw = g.timed("MO transforms + assembly", || {
        assemble_response(&h1_mo[0], &s1_mo[0], &sols[0], &frames[0])
            + assemble_response(&h1_mo[1], &s1_mo[1], &sols[1], &frames[1])
    });
    // The α and β solutions share one coupled solve: same iterations/residual.
    Ok(ResponseTerm::new(raw, &sols[0]))
}

/// `FERRIC_TIMING` only: the CPHF iteration count per nuclear coordinate.
fn report_cphf_iterations(what: &str, resp: &ResponseTerm) {
    if ferric_core::timing::enabled() {
        let total: usize = resp.iterations.iter().sum();
        eprintln!(
            "[timing] {what} CPHF: {} coordinates, {total} iterations (max {}), max residual {:.1e}",
            resp.iterations.len(),
            resp.iterations.iter().max().copied().unwrap_or(0),
            resp.max_residual
        );
    }
}

static UCPHF_FAIL_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Make every UKS (block) CPHF solve from now on fail as a response
/// failure (`true`), or solve normally again (`false`). Test hook for the
/// `hessian = "auto"` fallback: the natural trigger (the OH π-hole zero mode,
/// `pᵀAp` ~ −2e-10) is rounding-level and does not fail on every machine.
/// Process-wide, so tests that use it serialise.
#[doc(hidden)]
pub fn fail_ucphf_for_test(on: bool) {
    UCPHF_FAIL_FOR_TEST.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Prefix of every response-solve (CPHF/CPKS) failure [`at_coordinate`]
/// names: a non-positive orbital-Hessian curvature or no convergence.
const CPHF_FAILURE_PREFIX: &str = "CPHF for nuclear coordinate";

/// Whether `e` is a failure of the coupled-perturbed response solve (as
/// opposed to the SCF, a refusal or an integral error): the one error
/// `HessianMethod::Auto` answers with the finite-difference Hessian for UKS.
pub(crate) fn is_response_failure(e: &FerricError) -> bool {
    matches!(e, FerricError::Convergence(m) if m.starts_with(CPHF_FAILURE_PREFIX))
}

/// Name the nuclear coordinate in a CPHF convergence error.
fn at_coordinate(x: usize, e: FerricError) -> FerricError {
    match e {
        FerricError::Convergence(msg) => FerricError::Convergence(format!(
            "{CPHF_FAILURE_PREFIX} {x} (atom {}, axis {}): {msg}",
            x / 3,
            x % 3
        )),
        other => other,
    }
}

/// One perturbation's CPHF solution for one spin (or the restricted set): the
/// full first-order MO coefficients `U` (nmo × nocc, occupied block `−½S_oo`)
/// and the first-order occupied orbital-energy matrix `ε^x` (nocc × nocc).
struct CphfSolution {
    u: Array2<f64>,
    e1: Array2<f64>,
    iterations: usize,
    residual: f64,
}

/// Coordinates per lockstep block of [`solve_cphf_block`] /
/// [`solve_ucphf_block`] and its pool charge. One block J/K pass returns
/// `per_coord` `nbf × nbf` matrices per coordinate and accumulates them in a
/// stack of the same size, so a coordinate costs `2·per_coord·nbf²` doubles:
/// the block holds as many as fit `band_bytes` (the run's budget through
/// [`crate::reduce::resolve_band_bytes`], formerly a fixed 32 MiB that cut the
/// block to 2 coordinates at 1000 basis functions), never more than the
/// `ncoord` coordinates there are, narrowed to what the pool has free and at
/// least one, which is reserved outright (a pool that cannot hold one refuses
/// by name). A collapse to one of a wider budget width is reported through
/// [`ferric_core::memory::warn_width_collapsed`]. Never reads the thread count.
/// Each coordinate runs the same PCG recurrence at any width; the exact J/K
/// pass screens the block's densities together, so the width moves the
/// response only at J/K rounding (`*_cphf_block_matches_one_coordinate_blocks`).
///
/// Under MPI the width is agreed over `ctx`: it sets how many lockstep
/// blocks, so how many J/K collectives, the CPHF runs, and each rank's budget
/// and pool are its own. Every rank takes the narrowest rank's width, the
/// wide charge is kept only when every rank's succeeded, else every rank
/// falls back to one coordinate together, and a refusal of that is an error
/// on every rank ([`crate::rank_agree::stage::CPHF_BLOCK`], also a
/// fault-injection site). On one rank, or without `mpi`, as before.
fn cphf_block(
    ctx: &ParallelContext,
    nbf: usize,
    per_coord: usize,
    ncoord: usize,
    band_bytes: usize,
) -> Result<(usize, ferric_core::memory::pool::Reservation), FerricError> {
    use crate::rank_agree::{agree_ok, agree_plan, fault_point, stage::CPHF_BLOCK};
    use ferric_core::memory::pool;
    let unit = (2 * per_coord * nbf * nbf * std::mem::size_of::<f64>()).max(1);
    let full = (band_bytes / unit).clamp(1, ncoord.max(1));
    let free = pool::global_available_bytes();
    let mine = free.map_or(full, |a| full.min(a / unit).max(1));
    // The narrowest rank's width (exact in f64: at most the coordinate count).
    let want = ctx.all_reduce_extremes(mine as f64).1 as usize;
    let wide =
        fault_point(CPHF_BLOCK).map(|()| pool::try_reserve_global(CPHF_BLOCK_PLANE, want * unit));
    let (width, charge) = match agree_plan(ctx, wide, CPHF_BLOCK)? {
        Some(r) => (want, r),
        None => (
            1,
            agree_ok(
                ctx,
                pool::reserve_global(CPHF_BLOCK_PLANE, unit),
                CPHF_BLOCK,
            )?,
        ),
    };
    if width < full {
        ferric_core::memory::choices::record_changed(
            "cphf-block",
            format!("{width} coordinates per lockstep block"),
            ferric_core::memory::resolve_numeric_budget(None),
            format!("the free memory does not hold {full}"),
        );
    }
    if width == 1 && full > 1 {
        ferric_core::memory::warn_width_collapsed(
            CPHF_BLOCK_PLANE,
            1,
            full,
            free.unwrap_or(0),
            "the CPHF builds one coordinate's response per integral pass",
        );
    }
    Ok((width, charge))
}

/// PySCF `cphf.solve_withs1` for every coordinate, with conjugate gradient in
/// place of its Krylov solver (see the module doc for the equations). The
/// coordinates of a block are solved in lockstep ([`pcg_block`]) so each
/// iteration builds the exact J/K of all of them in one quartet pass
/// ([`TwoElectronBuilder::g_rhf_many`]). Each coordinate runs exactly
/// [`pcg`]'s recurrence.
fn solve_cphf_block(
    g: &TwoElectronBuilder<'_>,
    frame: &MoFrame<'_>,
    h1: &[Array2<f64>],
    s1: &[Array2<f64>],
) -> Result<Vec<CphfSolution>, FerricError> {
    let (block, _block_charge) = cphf_block(g.ctx, frame.c.nrows(), 2, h1.len(), g.band_bytes)?;
    solve_cphf_blocks_of(g, frame, h1, s1, block)
}

/// [`solve_cphf_block`] with `block` coordinates per lockstep block. With an
/// MO-form XC kernel ([`TwoElectronBuilder::xc_mo_rhf`]) its projected
/// responses are added on the MO blocks: the virtual rows of the occupied
/// response to the right-hand side, the virtual rows of the rotation response
/// to every matrix-vector product, and the occupied rows of both to `ε^x`.
fn solve_cphf_blocks_of(
    g: &TwoElectronBuilder<'_>,
    frame: &MoFrame<'_>,
    h1: &[Array2<f64>],
    s1: &[Array2<f64>],
    block: usize,
) -> Result<Vec<CphfSolution>, FerricError> {
    let nocc = frame.nocc();
    let mut out = Vec::with_capacity(h1.len());
    for x0 in (0..h1.len()).step_by(block) {
        let xs = x0..(x0 + block).min(h1.len());
        let s1_oo: Vec<Array2<f64>> = xs
            .clone()
            .map(|x| s1[x].slice(s![..nocc, ..]).to_owned())
            .collect();
        let occ: Vec<Array2<f64>> = s1_oo.iter().map(|s| frame.occupied_density(s)).collect();
        let occ_x: Vec<Array2<f64>> = s1_oo.iter().map(|s| frame.occupied_factor(s)).collect();
        let g_oo = g.g_rhf_many(&occ, Some((frame.c_occ, &occ_x)))?;
        let xc_oo = occupied_xc_mo(g, &s1_oo);
        let rhs: Vec<Array2<f64>> = xs
            .clone()
            .zip(&g_oo)
            .enumerate()
            .map(|(k, (x, goo))| {
                let rhs = cphf_rhs(frame, &h1[x], &s1[x], goo);
                match &xc_oo {
                    Some(v) => rhs - v[k].slice(s![nocc.., ..]),
                    None => rhs,
                }
            })
            .collect();
        let precond = vec![frame.denom.clone(); rhs.len()];
        let response = |us: &[&Array2<f64>]| g.g_rhf_responses(frame, us);
        let matvec = |us: &[&Array2<f64>]| -> Result<Vec<Array2<f64>>, FerricError> {
            let mut av: Vec<Array2<f64>> = response(us)?
                .iter()
                .zip(us)
                .map(|(gu, u)| &frame.denom * *u + frame.vo(gu))
                .collect();
            if let Some(v) = g.xc_mo_rhf(us, MoRows::Virtual, MoRows::Virtual) {
                av.iter_mut().zip(v).for_each(|(a, v)| *a += &v);
            }
            Ok(av)
        };
        let solved =
            pcg_block(g.ctx, matvec, &rhs, &precond).map_err(|(i, e)| at_coordinate(x0 + i, e))?;
        let xs_vo: Vec<&Array2<f64>> = solved.iter().map(|s| &s.0).collect();
        let g1 = response(&xs_vo)?;
        let xc_e1 = rotation_xc_oo(g, &xs_vo, xc_oo.as_deref(), nocc);
        for (k, (((x, (u_vo, it, res)), goo), g1)) in xs.zip(solved).zip(g_oo).zip(g1).enumerate() {
            let mut sol = finish_cphf(
                frame,
                &h1[x],
                &s1[x].slice(s![..nocc, ..]).to_owned(),
                u_vo,
                &(goo + &g1),
                (it, res),
            );
            if let Some(e) = &xc_e1 {
                sol.e1 += &e[k];
            }
            out.push(sol);
        }
    }
    Ok(out)
}

/// The MO-form XC response of each coordinate's occupied density
/// `D_oo = −occ C_o S_oo C_oᵀ` (the rotation `U_oo = −½ S_oo`) on all MO rows,
/// `(nmo, nocc)`; `None` without an MO kernel.
fn occupied_xc_mo(g: &TwoElectronBuilder<'_>, s1_oo: &[Array2<f64>]) -> Option<Vec<Array2<f64>>> {
    let u_oo: Vec<Array2<f64>> = s1_oo.iter().map(|s| -0.5 * s).collect();
    let refs: Vec<&Array2<f64>> = u_oo.iter().collect();
    g.xc_mo_rhf(&refs, MoRows::Occupied, MoRows::All)
}

/// The occupied-occupied XC terms of `ε^x`: the occupied rows of the occupied
/// response `xc_oo` plus those of the converged rotations' response.
fn rotation_xc_oo(
    g: &TwoElectronBuilder<'_>,
    u_vo: &[&Array2<f64>],
    xc_oo: Option<&[Array2<f64>]>,
    nocc: usize,
) -> Option<Vec<Array2<f64>>> {
    let xc_oo = xc_oo?;
    let v1 = g.xc_mo_rhf(u_vo, MoRows::Virtual, MoRows::Occupied)?;
    Some(
        v1.into_iter()
            .zip(xc_oo)
            .map(|(v, o)| v + o.slice(s![..nocc, ..]))
            .collect(),
    )
}

/// PySCF `ucphf.solve_withs1` for every coordinate: per coordinate the α and β
/// rotations are ONE linear system (stacked into a column), coupled through the
/// Coulomb part of [`TwoElectronBuilder::g_uhf_many`]; block by block in
/// lockstep as [`solve_cphf_block`].
fn solve_ucphf_block(
    g: &TwoElectronBuilder<'_>,
    frames: &[MoFrame<'_>; 2],
    h1: &[Vec<Array2<f64>>; 2],
    s1: &[Vec<Array2<f64>>; 2],
) -> Result<[Vec<CphfSolution>; 2], FerricError> {
    if UCPHF_FAIL_FOR_TEST.load(std::sync::atomic::Ordering::SeqCst) {
        return Err(at_coordinate(
            0,
            FerricError::Convergence("failure forced by fail_ucphf_for_test".into()),
        ));
    }
    let (block, _block_charge) =
        cphf_block(g.ctx, frames[0].c.nrows(), 3, h1[0].len(), g.band_bytes)?;
    solve_ucphf_blocks_of(g, frames, h1, s1, block)
}

/// [`solve_ucphf_block`] with `block` coordinates per lockstep block. With an
/// MO-form XC kernel ([`TwoElectronBuilder::xc_mo_uhf`]) its projected
/// responses are added on each spin's MO blocks, as in
/// [`solve_cphf_blocks_of`].
fn solve_ucphf_blocks_of(
    g: &TwoElectronBuilder<'_>,
    frames: &[MoFrame<'_>; 2],
    h1: &[Vec<Array2<f64>>; 2],
    s1: &[Vec<Array2<f64>>; 2],
    block: usize,
) -> Result<[Vec<CphfSolution>; 2], FerricError> {
    let ncoord = h1[0].len();
    let mut out: [Vec<CphfSolution>; 2] = [Vec::new(), Vec::new()];
    let nocc = [0, 1].map(|sp| frames[sp].nocc());
    let s1_oo = |sp: usize, x: usize| s1[sp][x].slice(s![..nocc[sp], ..]).to_owned();
    for x0 in (0..ncoord).step_by(block) {
        let xs = x0..(x0 + block).min(ncoord);
        let s1_pairs: Vec<[Array2<f64>; 2]> =
            xs.clone().map(|x| [0, 1].map(|sp| s1_oo(sp, x))).collect();
        let occ: Vec<[Array2<f64>; 2]> = s1_pairs
            .iter()
            .map(|p| [0, 1].map(|sp| frames[sp].occupied_density(&p[sp])))
            .collect();
        let occ_x: [Vec<Array2<f64>>; 2] = [0, 1].map(|sp| {
            s1_pairs
                .iter()
                .map(|p| frames[sp].occupied_factor(&p[sp]))
                .collect()
        });
        let g_oo = g.g_uhf_many(&occ, Some(spin_factors(frames, &occ_x)))?;
        let xc_oo = occupied_xc_mo_uhf(g, &s1_pairs);
        let rhs: Vec<Array2<f64>> = xs
            .clone()
            .zip(&g_oo)
            .enumerate()
            .map(|(k, (x, goo))| {
                pack(&[0, 1].map(|sp| {
                    let rhs = cphf_rhs(&frames[sp], &h1[sp][x], &s1[sp][x], &goo[sp]);
                    match &xc_oo {
                        Some(v) => rhs - v[k][sp].slice(s![nocc[sp].., ..]),
                        None => rhs,
                    }
                }))
            })
            .collect();
        let precond = vec![pack(&[frames[0].denom.clone(), frames[1].denom.clone()]); rhs.len()];
        let response = |us: &[[Array2<f64>; 2]]| -> Result<Vec<[Array2<f64>; 2]>, FerricError> {
            let dens: Vec<[Array2<f64>; 2]> = us
                .iter()
                .map(|u| [0, 1].map(|sp| frames[sp].response_density(&u[sp])))
                .collect();
            let xs: [Vec<Array2<f64>>; 2] = [0, 1].map(|sp| {
                us.iter()
                    .map(|u| frames[sp].response_factor(&u[sp]))
                    .collect()
            });
            g.g_uhf_many(&dens, Some(spin_factors(frames, &xs)))
        };
        let matvec = |vs: &[&Array2<f64>]| -> Result<Vec<Array2<f64>>, FerricError> {
            let us: Vec<[Array2<f64>; 2]> = vs.iter().map(|v| unpack(v, frames)).collect();
            let xc = g.xc_mo_uhf(&pair_refs(&us), MoRows::Virtual, MoRows::Virtual);
            Ok(response(&us)?
                .iter()
                .zip(&us)
                .enumerate()
                .map(|(k, (r, u))| {
                    pack(&[0, 1].map(|sp| {
                        let av = &frames[sp].denom * &u[sp] + frames[sp].vo(&r[sp]);
                        match &xc {
                            Some(v) => av + &v[k][sp],
                            None => av,
                        }
                    }))
                })
                .collect())
        };
        let solved =
            pcg_block(g.ctx, matvec, &rhs, &precond).map_err(|(i, e)| at_coordinate(x0 + i, e))?;
        let us: Vec<[Array2<f64>; 2]> = solved.iter().map(|s| unpack(&s.0, frames)).collect();
        let v1 = response(&us)?;
        let xc_e1 = rotation_xc_oo_uhf(g, &us, xc_oo.as_deref(), nocc);
        let stats = solved.iter().map(|(_, it, res)| (*it, *res));
        for (k, ((((x, [ua, ub]), stats), [goa, gob]), [va, vb])) in
            xs.zip(us).zip(stats).zip(g_oo).zip(v1).enumerate()
        {
            let mut sa = finish_cphf(&frames[0], &h1[0][x], &s1_oo(0, x), ua, &(goa + &va), stats);
            let mut sb = finish_cphf(&frames[1], &h1[1][x], &s1_oo(1, x), ub, &(gob + &vb), stats);
            if let Some(e) = &xc_e1 {
                sa.e1 += &e[k][0];
                sb.e1 += &e[k][1];
            }
            out[0].push(sa);
            out[1].push(sb);
        }
    }
    Ok(out)
}

/// The per-spin factored form `(C_σ,o, X_σ)` of a block of UHF/UKS spin
/// densities whose factors are `xs[σ]`.
fn spin_factors<'c, 'x>(
    frames: &[MoFrame<'c>; 2],
    xs: &'x [Vec<Array2<f64>>; 2],
) -> UhfKFactors<'c, 'x> {
    [(frames[0].c_occ, &xs[0]), (frames[1].c_occ, &xs[1])]
}

/// `[&a, &b]` views of owned spin pairs.
fn pair_refs(ps: &[[Array2<f64>; 2]]) -> Vec<[&Array2<f64>; 2]> {
    ps.iter().map(|[a, b]| [a, b]).collect()
}

/// [`occupied_xc_mo`] for spin pairs (each spin's `U_oo = −½ S_oo`, occupancy
/// 1).
fn occupied_xc_mo_uhf(
    g: &TwoElectronBuilder<'_>,
    s1_oo: &[[Array2<f64>; 2]],
) -> Option<Vec<[Array2<f64>; 2]>> {
    let u_oo: Vec<[Array2<f64>; 2]> = s1_oo.iter().map(|p| p.clone().map(|s| -0.5 * s)).collect();
    g.xc_mo_uhf(&pair_refs(&u_oo), MoRows::Occupied, MoRows::All)
}

/// [`rotation_xc_oo`] for spin pairs.
fn rotation_xc_oo_uhf(
    g: &TwoElectronBuilder<'_>,
    us: &[[Array2<f64>; 2]],
    xc_oo: Option<&[[Array2<f64>; 2]]>,
    nocc: [usize; 2],
) -> Option<Vec<[Array2<f64>; 2]>> {
    let xc_oo = xc_oo?;
    let v1 = g.xc_mo_uhf(&pair_refs(us), MoRows::Virtual, MoRows::Occupied)?;
    Some(
        v1.into_iter()
            .zip(xc_oo)
            .map(|([va, vb], o)| {
                [
                    va + o[0].slice(s![..nocc[0], ..]),
                    vb + o[1].slice(s![..nocc[1], ..]),
                ]
            })
            .collect(),
    )
}

/// [`pcg`] for several independent systems in lockstep: each runs exactly
/// [`pcg`]'s recurrence and stops on its own, and `apply` sees the search
/// directions of all still-running systems at once (one batched operator
/// application per iteration). An error carries the index of its system.
///
/// Under several ranks of `ctx` the right-hand sides and every operator
/// application are rank 0's ([`crate::driver::hold_root_state`]): the
/// application is a collective when it builds exact J or K, and its fitted
/// part comes from each rank's own builders, so without the broadcast a
/// residual test or the positive-definiteness check could stop one rank
/// and not another. On one rank nothing is broadcast.
fn pcg_block<F>(
    ctx: &ParallelContext,
    mut apply: F,
    rhs: &[Array2<f64>],
    precond: &[Array2<f64>],
) -> Result<Vec<(Array2<f64>, usize, f64)>, (usize, FerricError)>
where
    F: FnMut(&[&Array2<f64>]) -> Result<Vec<Array2<f64>>, FerricError>,
{
    let hold = |v: &mut Vec<Array2<f64>>| {
        crate::driver::hold_root_state(ctx, &mut v.iter_mut().collect::<Vec<_>>(), &mut []);
    };
    let mut held_rhs = rhs.to_vec();
    hold(&mut held_rhs);
    let rhs = &held_rhs[..];
    let mut apply = |ps: &[&Array2<f64>]| -> Result<Vec<Array2<f64>>, FerricError> {
        let out = apply(ps).and_then(|o| {
            crate::rank_agree::fault_point(crate::rank_agree::stage::CPHF_APPLY).map(|()| o)
        });
        // Agreed before the broadcast: the application ends in each rank's
        // own fitted part.
        let mut out = crate::rank_agree::agree_ok(ctx, out, crate::rank_agree::stage::CPHF_APPLY)?;
        hold(&mut out);
        Ok(out)
    };
    struct State {
        x: Array2<f64>,
        r: Array2<f64>,
        p: Array2<f64>,
        rz: f64,
        res: f64,
        done: Option<usize>,
    }
    let tol = CPHF_TOL;
    let dot = |a: &Array2<f64>, b: &Array2<f64>| (a * b).sum();
    let xs: Vec<Array2<f64>> = rhs.iter().zip(precond).map(|(b, m)| b / m).collect();
    let ax = apply(&xs.iter().collect::<Vec<_>>()).map_err(|e| (0, e))?;
    let mut st: Vec<State> = xs
        .into_iter()
        .zip(ax)
        .zip(rhs.iter().zip(precond))
        .map(|((x, ax), (b, m))| {
            let r = b - &ax;
            let res = max_abs(&r);
            let z = &r / m;
            let rz = dot(&r, &z);
            State {
                x,
                r,
                p: z,
                rz,
                res,
                done: (res < tol).then_some(0),
            }
        })
        .collect();
    for it in 1..=CPHF_MAX_ITER {
        let active: Vec<usize> = (0..st.len()).filter(|&i| st[i].done.is_none()).collect();
        if active.is_empty() {
            break;
        }
        let ps: Vec<&Array2<f64>> = active.iter().map(|&i| &st[i].p).collect();
        let aps = apply(&ps).map_err(|e| (active[0], e))?;
        for (&i, ap) in active.iter().zip(aps) {
            let s = &mut st[i];
            let pap = dot(&s.p, &ap);
            if pap.is_nan() || pap <= 0.0 {
                return Err((
                    i,
                    FerricError::Convergence(format!(
                        "orbital Hessian is not positive definite (pᵀAp = {pap:.3e} at \
                         iteration {it}); the SCF reference is not a stable minimum"
                    )),
                ));
            }
            let alpha = s.rz / pap;
            s.x.scaled_add(alpha, &s.p);
            s.r.scaled_add(-alpha, &ap);
            s.res = max_abs(&s.r);
            if s.res < tol {
                s.done = Some(it);
                continue;
            }
            let z = &s.r / &precond[i];
            let rz_new = dot(&s.r, &z);
            s.p = &z + &(rz_new / s.rz * &s.p);
            s.rz = rz_new;
        }
    }
    st.into_iter()
        .enumerate()
        .map(|(i, s)| match s.done {
            Some(it) => Ok((s.x, it, s.res)),
            None => Err((
                i,
                FerricError::Convergence(format!(
                    "CPHF did not converge in {CPHF_MAX_ITER} iterations (max |residual| \
                     {:.3e} > {tol:.0e})",
                    s.res
                )),
            )),
        })
        .collect()
}

/// The RHF/RKS CPHF operator `A·U = Δε ∘ U + G(D¹[U])_vo` on one vo block
/// (the matvec of [`solve_cphf_block`] for a single coordinate).
#[cfg(test)]
fn cphf_matvec(
    g: &TwoElectronBuilder<'_>,
    frame: &MoFrame<'_>,
    u: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let gu = g.g_rhf_responses(frame, &[u])?.remove(0);
    Ok(&frame.denom * u + frame.vo(&gu))
}

/// The CPHF right-hand side `S_vo·ε_i − F_vo − G(D_oo)_vo` (solve `A U = rhs`).
fn cphf_rhs(
    frame: &MoFrame<'_>,
    h1: &Array2<f64>,
    s1: &Array2<f64>,
    g_oo: &Array2<f64>,
) -> Array2<f64> {
    let nocc = frame.nocc();
    let mut rhs = &s1.slice(s![nocc.., ..]) * &frame.eps_occ - h1.slice(s![nocc.., ..]);
    rhs -= &frame.vo(g_oo);
    rhs
}

/// Assemble `U` (occupied block `−½S_oo`, virtual block `u_vo`) and
/// `ε^x_ij = F^x_ij + G(D^x)_ij − ½ S^x_ij (ε_i + ε_j)` from a converged
/// rotation, `g_tot = G(D_oo^x + D1(U^x_vo))`.
fn finish_cphf(
    frame: &MoFrame<'_>,
    h1: &Array2<f64>,
    s1_oo: &Array2<f64>,
    u_vo: Array2<f64>,
    g_tot: &Array2<f64>,
    (iterations, residual): (usize, f64),
) -> CphfSolution {
    let nocc = frame.nocc();
    let mut u = Array2::<f64>::zeros((h1.nrows(), nocc));
    u.slice_mut(s![..nocc, ..]).assign(&(-0.5 * s1_oo));
    u.slice_mut(s![nocc.., ..]).assign(&u_vo);

    let eps = &frame.eps_occ;
    let mut e1 = h1.slice(s![..nocc, ..]).to_owned() + frame.c_occ.t().dot(g_tot).dot(&frame.c_occ);
    for ((i, j), v) in e1.indexed_iter_mut() {
        *v -= 0.5 * s1_oo[(i, j)] * (eps[i] + eps[j]);
    }
    CphfSolution {
        u,
        e1,
        iterations,
        residual,
    }
}

/// Stack the α and β blocks (row-major) into one column, so [`pcg`] solves the
/// coupled UHF system with its elementwise vector algebra unchanged.
fn pack(blocks: &[Array2<f64>; 2]) -> Array2<f64> {
    let v: Vec<f64> = blocks[0].iter().chain(blocks[1].iter()).copied().collect();
    let n = v.len();
    Array2::from_shape_vec((n, 1), v).expect("a Vec of length n always forms an (n, 1) column")
}

/// Inverse of [`pack`], with each spin's block shaped like its `denom`.
fn unpack(x: &Array2<f64>, frames: &[MoFrame<'_>; 2]) -> [Array2<f64>; 2] {
    let col = x.column(0);
    let na = frames[0].denom.len();
    let block = |sp: usize, lo: usize, hi: usize| {
        Array2::from_shape_vec(frames[sp].denom.dim(), col.slice(s![lo..hi]).to_vec())
            .expect("pack/unpack block sizes come from the same denom shapes")
    };
    [block(0, 0, na), block(1, na, col.len())]
}

/// Jacobi-preconditioned conjugate gradient for `A x = rhs` with `A` symmetric
/// positive definite (`precond` = diag of A). Returns `(x, iterations, final
/// max |residual|)`; a non-positive curvature `pᵀAp` or `CPHF_MAX_ITER`
/// iterations without reaching `CPHF_TOL` is a typed error.
fn pcg<F>(
    apply: F,
    rhs: &Array2<f64>,
    precond: &Array2<f64>,
) -> Result<(Array2<f64>, usize, f64), FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    pcg_to(apply, rhs, precond, CPHF_TOL)
}

/// [`pcg`] to an explicit max-abs residual tolerance `tol`.
fn pcg_to<F>(
    mut apply: F,
    rhs: &Array2<f64>,
    precond: &Array2<f64>,
    tol: f64,
) -> Result<(Array2<f64>, usize, f64), FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    let dot = |a: &Array2<f64>, b: &Array2<f64>| (a * b).sum();
    let mut x = rhs / precond;
    let mut r = rhs - &apply(&x)?;
    let mut res = max_abs(&r);
    if res < tol {
        return Ok((x, 0, res));
    }
    let mut z = &r / precond;
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for it in 1..=CPHF_MAX_ITER {
        let ap = apply(&p)?;
        let pap = dot(&p, &ap);
        if pap.is_nan() || pap <= 0.0 {
            return Err(FerricError::Convergence(format!(
                "orbital Hessian is not positive definite (pᵀAp = {pap:.3e} at iteration \
                 {it}); the SCF reference is not a stable minimum"
            )));
        }
        let alpha = rz / pap;
        x.scaled_add(alpha, &p);
        r.scaled_add(-alpha, &ap);
        res = max_abs(&r);
        if res < tol {
            return Ok((x, it, res));
        }
        z = &r / precond;
        let rz_new = dot(&r, &z);
        p = &z + &(rz_new / rz * &p);
        rz = rz_new;
    }
    Err(FerricError::Convergence(format!(
        "CPHF did not converge in {CPHF_MAX_ITER} iterations (max |residual| {res:.3e} > \
         {tol:.0e})"
    )))
}

/// `R[x, y]` of [`cpks_response_with`] from the per-perturbation solutions of one
/// frame: `2·occ Σ_pi (F^x − S^x ε)_pi U^y_pi − occ Σ_ij S^x_ij ε^y_ij`
/// (RHF occ = 2; each UHF spin occ = 1, PySCF `uhf.hess_elec`).
fn assemble_response(
    h1_mo: &[Array2<f64>],
    s1_mo: &[Array2<f64>],
    sols: &[CphfSolution],
    frame: &MoFrame<'_>,
) -> Array2<f64> {
    let n3 = h1_mo.len();
    let nocc = frame.nocc();
    let mut r = Array2::<f64>::zeros((n3, n3));
    for x in 0..n3 {
        let hs = (2.0 * frame.occ) * (&h1_mo[x] - &(&s1_mo[x] * &frame.eps_occ));
        let s1_oo = s1_mo[x].slice(s![..nocc, ..]);
        for (y, sol) in sols.iter().enumerate() {
            r[(x, y)] = (&hs * &sol.u).sum() - frame.occ * (&s1_oo * &sol.e1).sum();
        }
    }
    r
}

// ---------------------------------------------------------------------------
// Frequencies from the analytic Hessian
// ---------------------------------------------------------------------------

/// Harmonic frequencies from [`rhf_hessian`] at an already-converged SCF.
///
/// The Hessian goes through the same mass-weighting, translation/rotation
/// projection and diagonalization as the finite-difference path
/// ([`super::frequencies::frequencies_from_cartesian_hessian`]).
/// `asymmetry` carries [`RhfHessianParts::response_asymmetry`] (the only
/// non-symmetric term), `n_gradient_evaluations` is 0 and `energy` is
/// `rhf.energy`. The driver that also runs the SCF is
/// [`super::frequencies::harmonic_frequencies_analytic`].
pub fn analytic_frequencies(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &RhfConfig,
) -> Result<super::frequencies::FrequencyResult, FerricError> {
    let masses = super::frequencies::atom_masses(mol)?;
    let parts = rhf_hessian_parts(ctx, mol, prep, op, bounds, rhf, config)?;
    frequencies_from_parts(mol, &parts, &masses, rhf.energy)
}

/// [`analytic_frequencies`] from [`rohf_hessian`] at a converged ROHF. The
/// driver that also runs the SCF is
/// [`super::frequencies::harmonic_frequencies_analytic_rohf`].
pub fn analytic_frequencies_rohf(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rohf: &ScfResult,
    config: &RhfConfig,
) -> Result<super::frequencies::FrequencyResult, FerricError> {
    let masses = super::frequencies::atom_masses(mol)?;
    let parts = rohf_hessian_parts(ctx, mol, prep, op, bounds, rohf, config)?;
    frequencies_from_parts(mol, &parts, &masses, rohf.energy)
}

/// [`analytic_frequencies`] from [`uhf_hessian`] at a converged UHF. The
/// driver that also runs the SCF is
/// [`super::frequencies::harmonic_frequencies_analytic_uhf`].
pub fn analytic_frequencies_uhf(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    uhf: &ScfResult,
    config: &RhfConfig,
) -> Result<super::frequencies::FrequencyResult, FerricError> {
    let masses = super::frequencies::atom_masses(mol)?;
    let parts = uhf_hessian_parts(ctx, mol, prep, op, bounds, uhf, config)?;
    frequencies_from_parts(mol, &parts, &masses, uhf.energy)
}

/// [`analytic_frequencies`] from [`rks_moving_grid_hessian`] at a converged
/// closed-shell KS SCF; `hessian_source` is
/// [`super::frequencies::HessianSource::AnalyticMovingGrid`]. The driver that
/// also runs the SCF is
/// [`super::frequencies::harmonic_frequencies_ks_moving_grid`].
pub fn analytic_frequencies_ks_moving_grid(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rks: &ScfResult,
    config: &RhfConfig,
) -> Result<super::frequencies::FrequencyResult, FerricError> {
    let masses = super::frequencies::atom_masses(mol)?;
    let parts = rks_moving_grid_hessian_parts(ctx, mol, prep, op, bounds, rks, config)?;
    let mut result = frequencies_from_parts(mol, &parts, &masses, rks.energy)?;
    result.hessian_source = super::frequencies::HessianSource::AnalyticMovingGrid;
    Ok(result)
}

fn frequencies_from_parts(
    mol: &Molecule,
    parts: &RhfHessianParts,
    masses: &[f64],
    energy: f64,
) -> Result<super::frequencies::FrequencyResult, FerricError> {
    let mut result =
        super::frequencies::frequencies_from_cartesian_hessian(mol, &parts.total(), masses)?;
    result.asymmetry = parts.response_asymmetry;
    result.n_gradient_evaluations = 0;
    result.hessian_source = super::frequencies::HessianSource::Analytic;
    result.energy = energy;
    Ok(result)
}

/// Fixed-density pieces of the analytic SCF Hessian, for assembling one
/// outside ferric (the Python `AoIntegrals.hess_*` / `*_deriv` blocks). Every
/// function wraps the term [`rhf_hessian_parts`] itself uses, nuclei only (no
/// external charges or field); index `3·atom + xyz` throughout.
pub mod blocks {
    use super::*;

    /// `Σ D_μν ∂²h_μν/∂x∂y`, (3N, 3N): kinetic, nuclear attraction (basis-
    /// and nuclear-centre derivatives) and V_ECP. Term 2 of [`RhfHessianParts`].
    pub fn hess_hcore(
        mol: &Molecule,
        prep: &PreparedBasis,
        d: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        if let Some(what) = ecp_refusal(mol, prep) {
            return Err(FerricError::General(format!(
                "hess_hcore: not supported for {what}"
            )));
        }
        let mut h = skeleton_hess_1e_nuclei(prep, mol.atoms.len(), d)?;
        if has_ecp(mol, prep.basis_set()) {
            h += &ecp_skeleton_hessian(mol, prep.basis_set(), d)?;
        }
        Ok(h)
    }

    /// `Σ W_μν ∂²S_μν/∂x∂y`, (3N, 3N), for any W, with no sign (term 3 of
    /// [`RhfHessianParts`] is its negative at the energy-weighted density).
    pub fn hess_overlap(
        prep: &PreparedBasis,
        natoms: usize,
        w: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        contract_1e_deriv2(prep, natoms, &[], ffi::OP_OVERLAP, w)
    }

    /// `(hJ, hK)`, each (3N, 3N): the second integral derivatives of
    /// `½Tr[D J(D)]` and `½Tr[D K(D)]` at fixed D (closed-shell term 4 is
    /// `hJ − ½hK`).
    pub fn hess_jk(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let hj = skeleton_hess_2e(
            prep,
            op,
            bounds,
            natoms,
            &Gamma::new().coulomb(0.5, d, d),
            crate::reduce::default_band_bytes(),
        )?;
        let hk = skeleton_hess_2e(
            prep,
            op,
            bounds,
            natoms,
            &Gamma::new().exchange(0.5, d, d),
            crate::reduce::default_band_bytes(),
        )?;
        Ok((hj, hk))
    }

    /// `∂h/∂x` as AO matrices (length 3N): kinetic, nuclear attraction
    /// (including the nuclear-centre derivatives) and V_ECP.
    pub fn hcore_deriv(
        mol: &Molecule,
        prep: &PreparedBasis,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let natoms = mol.atoms.len();
        let mut h1 = deriv1_1e_matrices(prep, natoms, &[], ffi::OP_KINETIC)?;
        for (h, v) in h1
            .iter_mut()
            .zip(deriv1_1e_matrices(prep, natoms, &[], ffi::OP_NUCLEAR)?)
        {
            *h += &v;
        }
        if has_ecp(mol, prep.basis_set()) {
            for (h, v) in h1
                .iter_mut()
                .zip(ecp_first_derivative_matrices(mol, prep.basis_set())?)
            {
                *h += &v;
            }
        }
        Ok(h1)
    }

    /// `∂S/∂x` as AO matrices (length 3N).
    pub fn overlap_deriv(
        prep: &PreparedBasis,
        natoms: usize,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        deriv1_1e_matrices(prep, natoms, &[], ffi::OP_OVERLAP)
    }

    /// `(J^x, K^x)` (each length 3N) with `J^x_μν = Σ ∂(μν|λσ)/∂x D_λσ` and
    /// `K^x_μν = Σ ∂(μλ|νσ)/∂x D_λσ`: the integral-derivative part of the
    /// first-order Fock matrix at fixed D (closed shell `J^x − ½K^x`).
    pub fn jk_deriv(
        prep: &PreparedBasis,
        op: Operator,
        bounds: &SchwarzBounds,
        natoms: usize,
        d: &Array2<f64>,
    ) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
        let zero = Array2::<f64>::zeros(d.dim());
        let specs = [
            FockSpec {
                coulomb: d,
                exchange: &zero,
                k_scale: 0.0,
            },
            // G = J − k·K with J = 0 and k = 1 is −K.
            FockSpec {
                coulomb: &zero,
                exchange: d,
                k_scale: 1.0,
            },
        ];
        let mut g = deriv1_g_matrices(
            prep,
            op,
            bounds,
            natoms,
            &specs,
            Fock1Budget::unconfigured(),
        )?;
        let k = g
            .pop()
            .expect("two specs")
            .into_iter()
            .map(|m| -m)
            .collect();
        let j = g.pop().expect("two specs");
        Ok((j, k))
    }

    /// The density-fitted twins of [`hess_jk`] and [`jk_deriv`], from the
    /// RI-J / RI-K Hessian code `rhf_hessian_parts` runs under an SCF with
    /// `df_j_aux = df_k_aux = aux`: the derivatives of ½Tr[D J_DF(D)] and
    /// ½Tr[D K_DF(D)] (fits, aux centres and metric all differentiated).
    #[derive(Debug, Clone)]
    pub struct DfJkHessian {
        /// RI-J skeleton, (3N, 3N).
        pub hj: Array2<f64>,
        /// RI-K skeleton, (3N, 3N).
        pub hk: Array2<f64>,
        /// `∂J_DF[D]/∂x` (length 3N).
        pub jx: Vec<Array2<f64>>,
        /// `∂K_DF[D]/∂x` (length 3N).
        pub kx: Vec<Array2<f64>>,
    }

    /// [`DfJkHessian`] for any symmetric `d`. The RI-K code takes an energy
    /// `α Tr[D K(D)]` through a factor `D = X Xᵀ`, so an indefinite `d = P − N`
    /// (eigen-split) goes by polarization, `Q(P − N) = 2Q(P) + 2Q(N) −
    /// Q(P + N)`, as three channels in one pass (as `df_k_gradient_any`).
    pub fn df_jk_hessian(
        mol: &Molecule,
        obs: &PreparedBasis,
        aux: &ferric_core::basis::BasisSet,
        op: Operator,
        budget: usize,
        d: &Array2<f64>,
    ) -> Result<DfJkHessian, FerricError> {
        use crate::hessian_df_k::{rik_channel_terms_with_aux, RikChannel};
        use ndarray_linalg::{Eigh, UPLO};
        let natoms = mol.atoms.len();
        let rij = crate::hessian_df::rij_terms_with_aux(
            natoms,
            obs,
            PreparedBasis::new(mol, aux)?,
            op,
            budget,
            d,
            &RijMutants::default(),
        )?;
        let (evals, evecs) = d
            .eigh(UPLO::Upper)
            .map_err(|e| FerricError::Lapack(format!("DF Hessian: density eigh failed: {e}")))?;
        let scale = evals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let tol = 1e-8 * scale;
        // X with X Xᵀ = Σ_{kept λ} |λ| v vᵀ.
        let factor = |keep: &dyn Fn(f64) -> bool| -> Array2<f64> {
            let cols: Vec<usize> = (0..evals.len()).filter(|&k| keep(evals[k])).collect();
            let mut x = Array2::<f64>::zeros((d.nrows(), cols.len()));
            for (j, &k) in cols.iter().enumerate() {
                x.column_mut(j)
                    .assign(&(&evecs.column(k) * evals[k].abs().sqrt()));
            }
            x
        };
        let (xp, xn) = (factor(&|l| l > tol), factor(&|l| l < -tol));
        let xa = ndarray::concatenate(ndarray::Axis(1), &[xp.view(), xn.view()])
            .map_err(|e| FerricError::General(format!("DF Hessian: factor concat: {e}")))?;
        let channels: Vec<RikChannel<'_>> = if xn.ncols() == 0 {
            vec![RikChannel { x: &xp, alpha: 0.5 }]
        } else {
            vec![
                RikChannel { x: &xp, alpha: 1.0 },
                RikChannel { x: &xn, alpha: 1.0 },
                RikChannel {
                    x: &xa,
                    alpha: -0.5,
                },
            ]
        };
        let mut rik = rik_channel_terms_with_aux(
            natoms,
            obs,
            PreparedBasis::new(mol, aux)?,
            op,
            budget,
            &channels,
            &RikMutants::default(),
        )?;
        // K is linear in D: K^x[P − N] = K^x[P] − K^x[N].
        let mut kx = rik.channels.remove(0).first_order_k;
        if xn.ncols() > 0 {
            for (k, kn) in kx.iter_mut().zip(rik.channels.remove(0).first_order_k) {
                *k -= &kn;
            }
        }
        Ok(DfJkHessian {
            hj: rij.skeleton,
            hk: rik.skeleton,
            jx: rij.first_order_j,
            kx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        Molecule::parse_xyz(
            "3\nwater\nO 0.000000 0.000000 0.117300\n\
             H 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n",
            0,
            1,
        )
        .unwrap()
    }

    fn h2() -> Molecule {
        Molecule::parse_xyz("2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).unwrap()
    }

    /// CH4/aug-cc-pVDZ RHF: diffuse functions give many small-bound quartets,
    /// the case where the absolute J/K screen bites hardest.
    fn ch4_aug() -> (PreparedBasis, SchwarzBounds, ScfResult) {
        let xyz = "5\nch4\nC 0 0 0\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\n\
                   H -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("aug-cc-pvdz").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let cfg = RhfConfig {
            energy_conv: 1e-12,
            density_conv: 1e-10,
            ..Default::default()
        };
        let rhf =
            crate::rhf::solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
                .unwrap();
        (prep, bounds, rhf)
    }

    /// The former 2e skeleton: the flat quartet list screened against
    /// `max_d²`, the closure Γ, every quartet's 78 contracted blocks
    /// scattered in list order (one worker). The test oracle of
    /// [`skeleton_hess_2e`].
    fn flat_skeleton_reference<G>(
        prep: &PreparedBasis,
        bounds: &SchwarzBounds,
        natoms: usize,
        max_d: f64,
        gam: &G,
    ) -> Array2<f64>
    where
        G: Fn(usize, usize, usize, usize) -> f64 + Sync,
    {
        let quads = screened_quartets_with(prep.nshells(), bounds, max_d * max_d, HESS_2E_SCREEN);
        let (dims, offs, sh2at) = (
            prep.shell_dims(),
            prep.shell_offsets(),
            prep.shell_to_atom(),
        );
        let mut eng = Engine::new_2e_deriv2(Operator::coulomb(), prep, 1e-14).unwrap();
        let n3 = 3 * natoms;
        let mut h = Array2::<f64>::zeros((n3, n3));
        let mut g = Vec::new();
        for &(s1, s2, s3, s4) in &quads {
            let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
            perm_summed_gamma(&blk, gam, &mut g);
            if let Some(dq) = eng.compute_eri_deriv2_quartet(prep, s1, s2, s3, s4) {
                scatter_unique_pairs(&mut h, &contract_blocks(dq, &g), &blk.atoms);
            }
        }
        h
    }

    /// The former first-order Fock matrices: the flat list screened against
    /// `max(|D^J|, k|D^K|)` and the element-by-element permutation scatter
    /// ([`scatter_g`]). The test oracle of [`deriv1_g_matrices`].
    fn flat_g_reference(
        prep: &PreparedBasis,
        bounds: &SchwarzBounds,
        natoms: usize,
        specs: &[FockSpec<'_>],
    ) -> Vec<Vec<Array2<f64>>> {
        let max_d = specs
            .iter()
            .map(|sp| max_abs(sp.coulomb).max(sp.k_scale * max_abs(sp.exchange)))
            .fold(0.0f64, f64::max);
        let quads = screened_quartets_with(prep.nshells(), bounds, max_d, FOCK1_SCREEN);
        let nbf = prep.nbasis();
        let (dims, offs, sh2at) = (
            prep.shell_dims(),
            prep.shell_offsets(),
            prep.shell_to_atom(),
        );
        let mut eng = Engine::new_2e_deriv(Operator::coulomb(), prep, 1e-14).unwrap();
        let mut g = vec![vec![Array2::<f64>::zeros((nbf, nbf)); 3 * natoms]; specs.len()];
        let mut v = Vec::new();
        for &(s1, s2, s3, s4) in &quads {
            let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
            let Some(dq) = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4) else {
                continue;
            };
            let (atoms, na) = distinct_atoms(&blk.atoms);
            for &atom in &atoms[..na] {
                for a in 0..3 {
                    atom_summed_deriv(dq, &blk, atom, a, &mut v);
                    for (gs, spec) in g.iter_mut().zip(specs) {
                        scatter_g(&mut gs[3 * atom + a], &v, &blk, spec);
                    }
                }
            }
        }
        g
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Water/cc-pVDZ RHF density, uneven spin densities and a non-symmetric
    /// O(0.03·|D|) perturbation, on fresh (unrotated) bounds.
    fn water_densities() -> (
        Molecule,
        PreparedBasis,
        SchwarzBounds,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
        Array2<f64>,
    ) {
        let mol = water();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let rhf = crate::rhf::solve_rhf(
            &ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &RhfConfig::default(),
        )
        .unwrap();
        let d = rhf.density_r().clone();
        let dd = d.dot(&d);
        let ds = &dd * (0.05 / max_abs(&dd));
        let (da, db) = (&d * 0.5 + &ds, &d * 0.5 - &ds);
        let n = d.nrows();
        let ns = Array2::from_shape_fn((n, n), |(i, j)| {
            0.03 * d[(i, j)] * (1.0 + 0.5 * ((i as f64) - 0.7 * (j as f64)).sin())
        });
        let fresh = SchwarzBounds::compute(op, &prep).unwrap();
        (mol, prep, fresh, d, da, db, ns)
    }

    /// Anchor: the walk skeleton equals the flat closure skeleton for the RHF,
    /// UHF, Coulomb-only and exchange-only Γ (≤ 1e-11 Ha/Bohr², the bar
    /// being 1e-9), and has the same bits at 1, 3 and 8 threads.
    #[test]
    fn walk_skeleton_matches_the_flat_closure_skeleton() {
        let (mol, prep, bounds, d, da, db, _) = water_densities();
        let op = Operator::coulomb();
        let natoms = mol.atoms.len();
        let m = max_abs(&d);
        let cases: Vec<(&str, Gamma<'_>, Array2<f64>)> = vec![
            (
                "rhf",
                Gamma::rhf(&d),
                flat_skeleton_reference(&prep, &bounds, natoms, m, &|a, b, c, e| {
                    gamma(&d, a, b, c, e)
                }),
            ),
            (
                "uhf",
                Gamma::uhf(&d, &da, &db),
                flat_skeleton_reference(&prep, &bounds, natoms, m, &|a, b, c, e| {
                    gamma_uhf(&d, &da, &db, a, b, c, e)
                }),
            ),
            (
                "j",
                Gamma::new().coulomb(0.5, &d, &d),
                flat_skeleton_reference(&prep, &bounds, natoms, m, &|a, b, c, e| {
                    0.5 * d[(a, b)] * d[(c, e)]
                }),
            ),
            (
                "k",
                Gamma::new().exchange(-0.25, &d, &d),
                flat_skeleton_reference(&prep, &bounds, natoms, m, &|a, b, c, e| {
                    -0.25 * d[(a, c)] * d[(b, e)]
                }),
            ),
        ];
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        for (name, gam, want) in &cases {
            let got = skeleton_hess_2e(
                &prep,
                op,
                &bounds,
                natoms,
                gam,
                crate::reduce::default_band_bytes(),
            )
            .unwrap();
            let diff = max_abs_diff(&got, want);
            eprintln!("skeleton {name}: max |walk − flat| = {diff:.3e}");
            assert!(diff <= 1e-11, "{name}: {diff:e}");
            for threads in [1usize, 3, 8] {
                let h = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        skeleton_hess_2e(
                            &prep,
                            op,
                            &bounds,
                            natoms,
                            gam,
                            crate::reduce::default_band_bytes(),
                        )
                        .unwrap()
                    });
                assert_eq!(bits(&h), bits(&got), "{name}: threads {threads}");
            }
        }
    }

    /// Anchor: the tiled first-order Fock matrices equal the element scatter
    /// for an RHF spec, a UHF spin spec and a spec with a NON-symmetric
    /// exchange density (symmetric densities would hide a transposed tile).
    #[test]
    fn tiled_first_order_fock_matches_the_element_scatter() {
        let (mol, prep, bounds, d, da, db, ns) = water_densities();
        let natoms = mol.atoms.len();
        let dk = &d + &ns;
        let specs = [
            FockSpec {
                coulomb: &d,
                exchange: &d,
                k_scale: 0.5,
            },
            FockSpec {
                coulomb: &d,
                exchange: &da,
                k_scale: 1.0,
            },
            FockSpec {
                coulomb: &db,
                exchange: &dk,
                k_scale: 0.7,
            },
        ];
        let got = deriv1_g_matrices(
            &prep,
            Operator::coulomb(),
            &bounds,
            natoms,
            &specs,
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let want = flat_g_reference(&prep, &bounds, natoms, &specs);
        let mut worst = 0.0f64;
        for (gs, ws) in got.iter().zip(&want) {
            for (g, w) in gs.iter().zip(ws) {
                worst = worst.max(max_abs_diff(g, w));
            }
        }
        eprintln!("first-order Fock: max |tiled − element| = {worst:.3e}");
        assert!(worst <= 1e-12, "{worst:e}");
        let bits = |v: &Vec<Vec<Array2<f64>>>| {
            v.iter()
                .flatten()
                .flat_map(|m| m.iter().map(|x| x.to_bits()))
                .collect::<Vec<u64>>()
        };
        for threads in [1usize, 5] {
            let g = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    deriv1_g_matrices(
                        &prep,
                        Operator::coulomb(),
                        &bounds,
                        natoms,
                        &specs,
                        Fock1Budget::unconfigured(),
                    )
                    .unwrap()
                });
            assert_eq!(bits(&g), bits(&got), "threads {threads}");
        }
    }

    /// Anchor: on bounds that carry a contraction rotation (water/cc-pVDZ is
    /// generally contracted) the rotated skeleton and first-order Fock
    /// matrices equal the unrotated ones.
    #[test]
    fn rotated_skeleton_and_first_order_fock_match_unrotated() {
        let (mol, prep, bounds, d, da, db, _) = water_densities();
        let op = Operator::coulomb();
        let natoms = mol.atoms.len();
        let rotated = SchwarzBounds::compute(op, &prep).unwrap();
        rotated
            .gc
            .set_request(Some(crate::direct_jk::GcRotate::Auto));
        assert!(
            crate::gradient::gradient_rotation(&prep, op, &rotated)
                .unwrap()
                .is_some(),
            "fixture: water/cc-pVDZ must rotate"
        );
        let gam = Gamma::uhf(&d, &da, &db);
        let h0 = skeleton_hess_2e(
            &prep,
            op,
            &bounds,
            natoms,
            &gam,
            crate::reduce::default_band_bytes(),
        )
        .unwrap();
        let h1 = skeleton_hess_2e(
            &prep,
            op,
            &rotated,
            natoms,
            &gam,
            crate::reduce::default_band_bytes(),
        )
        .unwrap();
        let dh = max_abs_diff(&h0, &h1);
        let specs = [FockSpec {
            coulomb: &d,
            exchange: &da,
            k_scale: 1.0,
        }];
        let g0 = deriv1_g_matrices(
            &prep,
            op,
            &bounds,
            natoms,
            &specs,
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let g1 = deriv1_g_matrices(
            &prep,
            op,
            &rotated,
            natoms,
            &specs,
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let dg = g0[0]
            .iter()
            .zip(&g1[0])
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0, f64::max);
        eprintln!("rotated vs unrotated: skeleton {dh:.3e}, first-order Fock {dg:.3e}");
        assert!(dh <= 1e-10 && dg <= 1e-10, "skeleton {dh:e}, Fock {dg:e}");
    }

    /// −μ^y_vo, a CPHF right-hand side with an O(0.1) scale, nvir × nocc.
    fn dipole_rhs(prep: &PreparedBasis, rhf: &ScfResult, nocc: usize) -> Array2<f64> {
        let c = rhf.mos_r();
        let dip = ferric_integrals::oneelectron::dipole(prep, [0.0; 3]).unwrap();
        let (cv, co) = (c.slice(s![.., nocc..]), c.slice(s![.., ..nocc]));
        -cv.t().dot(&dip[1]).dot(&co)
    }

    /// The CPHF operator is linear, so `A(2⁻³⁰·U) = 2⁻³⁰·A(U)` bit for bit
    /// once the J/K screen sees a scale-free density. Also prints the relative
    /// miss over `s = 1e-2 .. 1e-9`. With the screen on the raw density the
    /// 2⁻³⁰ miss is 1.1e-4 relative (5.2e-6 at s = 1e-8; measured).
    #[test]
    fn cphf_matvec_is_homogeneous() {
        let (prep, bounds, rhf) = ch4_aug();
        let ctx = ParallelContext::default();
        let nocc = 5;
        let frame = MoFrame::new(rhf.mos_r(), rhf.eps_r(), nocc, 2.0);
        let g = TwoElectronBuilder::new(&ctx, &prep, &bounds).unwrap();
        let u = dipole_rhs(&prep, &rhf, nocc) / &frame.denom;
        let full = cphf_matvec(&g, &frame, &u).unwrap();
        let amax = max_abs(&full);
        let miss = |s: f64| {
            let small = cphf_matvec(&g, &frame, &(s * &u)).unwrap();
            max_abs(&(&small / s - &full)) / amax
        };
        for k in 2..=9 {
            let s = 10f64.powi(-k);
            eprintln!("CPHF A(sU)/s − A(U): s = {s:.0e}  rel {:.3e}", miss(s));
        }
        let exact = miss(2f64.powi(-30));
        assert!(exact == 0.0, "CPHF A(2^-30 U) rel miss {exact:.3e}");
    }

    /// Dipole CPHF on CH4/aug-cc-pVDZ to a 1e-13 max-abs residual, 1000×
    /// below [`CPHF_TOL`], so the last search directions are ~1e-14. The
    /// Jacobi-preconditioned operator is well conditioned (CG converges
    /// geometrically; measured 13 iterations), so the bound is 40. With the
    /// J/K screen on the raw search direction PCG stalls at 4.8e-13 and fails
    /// after 200 iterations (measured).
    #[test]
    fn cphf_pcg_converges_past_the_production_tolerance() {
        let (prep, bounds, rhf) = ch4_aug();
        let ctx = ParallelContext::default();
        let nocc = 5;
        let frame = MoFrame::new(rhf.mos_r(), rhf.eps_r(), nocc, 2.0);
        let g = TwoElectronBuilder::new(&ctx, &prep, &bounds).unwrap();
        let rhs = dipole_rhs(&prep, &rhf, nocc);
        let result = pcg_to(|u| cphf_matvec(&g, &frame, u), &rhs, &frame.denom, 1e-13);
        let (_, iters, resid) = result.unwrap();
        eprintln!("CPHF PCG to 1e-13: {iters} iterations, resid {resid:.3e}");
        assert!(iters <= 40, "CPHF PCG to 1e-13: {iters} iterations");
    }

    /// Distorted water in 6-31G* (no symmetry zeros in the response), its
    /// prepared basis, Schwarz table and SCF settings tight enough for CPHF.
    fn distorted_water(charge: i32, mult: usize) -> (Molecule, PreparedBasis, SchwarzBounds) {
        let xyz = "3\nwater\nO 0.02 -0.01 0.1173\nH 0.0 0.80 -0.45\nH 0.05 -0.74 -0.50\n";
        let mol = Molecule::parse_xyz(xyz, charge, mult).unwrap();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("6-31g*").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        (mol, prep, bounds)
    }

    fn tight_scf() -> RhfConfig {
        RhfConfig {
            energy_conv: 1e-12,
            density_conv: 1e-10,
            ..Default::default()
        }
    }

    /// `max |R − Rᵀ|`: zero for an exact CPHF solve, the response term's own
    /// consistency probe at the production tolerance.
    fn asymmetry(r: &Array2<f64>) -> f64 {
        max_abs(&(r - &r.t()))
    }

    /// Lockstep blocks batch independent CPHF solves. All 3N coordinates in one
    /// block (one J/K quartet pass per iteration for every density, one shared
    /// density screen) must reproduce one-coordinate blocks, the trivial limit
    /// of the batching (each pass built from one density). Each coordinate runs
    /// the same PCG recurrence in both, so they differ only by J/K rounding and
    /// by the quartets the shared screen keeps, both far below the CPHF
    /// tolerance. Bar: the sum of the two response terms' consistency probes
    /// `max |R − Rᵀ|`, which measure the CPHF solve error at that tolerance.
    #[test]
    fn rhf_cphf_block_matches_one_coordinate_blocks() {
        let ctx = ParallelContext::default();
        let (mol, prep, bounds) = distorted_water(0, 1);
        let op = Operator::coulomb();
        let rhf = crate::rhf::solve_rhf(&ctx, &mol, &prep, op, &bounds, &tight_scf()).unwrap();
        let nocc = (mol.nelec() / 2) as usize;
        let d = rhf.density_r();
        let spec = FockSpec {
            coulomb: d,
            exchange: d,
            k_scale: 0.5,
        };
        let first = first_order_ao(
            &prep,
            op,
            &bounds,
            mol.atoms.len(),
            &[],
            &[spec],
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let frame = MoFrame::new(rhf.mos_r(), rhf.eps_r(), nocc, 2.0);
        let h1 = frame.to_mo_all(&first.f1[0]);
        let s1 = frame.to_mo_all(&first.s1);
        let g = TwoElectronBuilder::new(&ctx, &prep, &bounds).unwrap();
        let response = |block: usize| {
            let sols = solve_cphf_blocks_of(&g, &frame, &h1, &s1, block).unwrap();
            assemble_response(&h1, &s1, &sols, &frame)
        };
        let (all, one) = (response(h1.len()), response(1));
        let diff = max_abs(&(&all - &one));
        let bar = asymmetry(&all) + asymmetry(&one);
        eprintln!("RHF CPHF block vs one-coordinate blocks: {diff:.3e} (bar {bar:.3e})");
        assert!(
            diff <= bar,
            "RHF CPHF block response differs by {diff:.3e} > {bar:.3e}"
        );
    }

    /// The lockstep block width comes from the band bytes it is given (the
    /// run's budget), capped at the coordinate count, narrowed to the pool's
    /// free bytes with a reported collapse, and refused by name below one
    /// coordinate. The former fixed 32 MiB would give 9 at the first bar.
    #[test]
    fn cphf_block_width_follows_the_band_bytes_and_the_pool() {
        use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
        let _s = ferric_testkit::pool::CleanSlot::acquire();
        let (nbf, per, ncoord) = (10, 2, 9);
        let unit = 2 * per * nbf * nbf * 8;
        clear_global();
        let one = ParallelContext::for_rank(0, 1);
        let width = |band: usize| cphf_block(&one, nbf, per, ncoord, band).map(|(w, _)| w);
        assert_eq!(width(4 * unit).unwrap(), 4, "band bytes set the width");
        assert_eq!(width(1 << 30).unwrap(), ncoord, "capped at the coordinates");
        assert_eq!(width(1).unwrap(), 1, "at least one coordinate");
        install_global(MemoryPool::with_capacity_bytes(2 * unit + 100));
        assert_eq!(width(1 << 30).unwrap(), 2, "narrowed to the pool");
        clear_global();
        ferric_core::memory::reset_width_collapse_warnings();
        install_global(MemoryPool::with_capacity_bytes(unit + 100));
        assert_eq!(width(1 << 30).unwrap(), 1);
        assert!(
            ferric_core::memory::width_collapse_was_reported(CPHF_BLOCK_PLANE),
            "a collapse to one coordinate must be reported"
        );
        clear_global();
        install_global(MemoryPool::with_capacity_bytes(unit / 2));
        match width(1 << 30) {
            Err(FerricError::MemoryExhausted(msg)) => {
                assert!(msg.contains(CPHF_BLOCK_PLANE), "{msg}")
            }
            other => panic!("expected a refusal naming the block, got {other:?}"),
        }
        clear_global();
    }

    /// [`rhf_cphf_block_matches_one_coordinate_blocks`] for the coupled UHF
    /// CPHF (H2O+ doublet), whose block pass builds `J(D_α + D_β)`, `K(D_α)`
    /// and `K(D_β)` of every coordinate at once. Same bar.
    #[test]
    fn uhf_cphf_block_matches_one_coordinate_blocks() {
        let ctx = ParallelContext::default();
        let (mol, prep, bounds) = distorted_water(1, 2);
        let uhf = crate::uhf::solve_uhf(&ctx, &mol, &prep, &bounds, &tight_scf()).unwrap();
        let nocc = uhf_occupations(&mol);
        let (da, db) = uhf_spin_densities(&uhf).unwrap();
        let d = da + db;
        let specs = [da, db].map(|ds| FockSpec {
            coulomb: &d,
            exchange: ds,
            k_scale: 1.0,
        });
        let op = Operator::coulomb();
        let first = first_order_ao(
            &prep,
            op,
            &bounds,
            mol.atoms.len(),
            &[],
            &specs,
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let frames = [
            MoFrame::new(uhf.mos_a(), uhf.eps_a(), nocc[0], 1.0),
            MoFrame::new(uhf.mos_b(), uhf.eps_b(), nocc[1], 1.0),
        ];
        let h1 = [0, 1].map(|sp| frames[sp].to_mo_all(&first.f1[sp]));
        let s1 = [0, 1].map(|sp| frames[sp].to_mo_all(&first.s1));
        let g = TwoElectronBuilder::new(&ctx, &prep, &bounds).unwrap();
        let response = |block: usize| {
            let sols = solve_ucphf_blocks_of(&g, &frames, &h1, &s1, block).unwrap();
            assemble_response(&h1[0], &s1[0], &sols[0], &frames[0])
                + assemble_response(&h1[1], &s1[1], &sols[1], &frames[1])
        };
        let (all, one) = (response(h1[0].len()), response(1));
        let diff = max_abs(&(&all - &one));
        let bar = asymmetry(&all) + asymmetry(&one);
        eprintln!("UHF CPHF block vs one-coordinate blocks: {diff:.3e} (bar {bar:.3e})");
        assert!(
            diff <= bar,
            "UHF CPHF block response differs by {diff:.3e} > {bar:.3e}"
        );
    }

    #[test]
    fn nuclear_hessian_h2_symmetry() {
        let m = h2();
        let h = hess_nuclear_repulsion(&m);
        assert_eq!(h.dim(), (6, 6));

        // H2 along z: only zz blocks are nonzero
        // d²(1/r)/dz1 dz2 = d²(1/|z1-z2|)/dz1 dz2 = -2/r³ (off-diag)
        // d²(1/r)/dz1 dz1 = +2/r³ (diagonal, from -sum rule)
        let r = 0.74 * ferric_core::units::ANGSTROM_TO_BOHR; // Angstrom -> Bohr
        let expected = 2.0 / (r * r * r);

        // h[z1,z1] should be positive (restoring force)
        assert!(
            (h[(2, 2)] - expected).abs() < 1e-6,
            "h[z1,z1] = {}, expected {}",
            h[(2, 2)],
            expected
        );
        // h[z1,z2] should be negative
        assert!(
            (h[(2, 5)] + expected).abs() < 1e-6,
            "h[z1,z2] = {}, expected {}",
            h[(2, 5)],
            -expected
        );

        // Perpendicular (x) blocks: h[x1,x2] = ZZ*(−3·0·0/r⁵ + 1/r³) = 1/r³
        // Diagonal sum rule: h[x1,x1] = −h[x1,x2] = −1/r³
        let expected_diag_perp = -1.0 / (r * r * r);
        assert!(
            (h[(0, 0)] - expected_diag_perp).abs() < 1e-6,
            "h[x1,x1] = {}, expected {}",
            h[(0, 0)],
            expected_diag_perp
        );
    }

    #[test]
    fn nuclear_hessian_symmetric() {
        let m = water();
        let h = hess_nuclear_repulsion(&m);
        let n3 = 3 * m.atoms.len();
        for i in 0..n3 {
            for j in 0..n3 {
                assert!(
                    (h[(i, j)] - h[(j, i)]).abs() < 1e-12,
                    "nuclear Hessian not symmetric at ({i},{j}): {} vs {}",
                    h[(i, j)],
                    h[(j, i)]
                );
            }
        }
    }

    #[test]
    fn nuclear_hessian_translational_invariance() {
        let m = water();
        let h = hess_nuclear_repulsion(&m);
        let natoms = m.atoms.len();

        // Translational invariance: Σ_B d²V/dR_A dR_B = 0 for all A
        for a in 0..natoms {
            for x in 0..3 {
                let mut sum = [0.0; 3];
                for b in 0..natoms {
                    for y in 0..3 {
                        sum[y] += h[(3 * a + x, 3 * b + y)];
                    }
                }
                for y in 0..3 {
                    assert!(
                        sum[y].abs() < 1e-10,
                        "translational invariance violated: Σ_B h[{a}{x},{b}{y}] = {}",
                        sum[y],
                        b = "B",
                        y = y
                    );
                }
            }
        }
    }

    /// Sum rules: the skeleton's rows sum to zero over the atoms per axis
    /// (`Σ_B ∂²/∂A_α∂B_β = 0`), and `Σ_A G^{A_α} = 0`.
    #[test]
    fn walk_skeleton_and_first_order_fock_are_translation_invariant() {
        let (mol, prep, bounds, d, da, db, ns) = water_densities();
        let op = Operator::coulomb();
        let natoms = mol.atoms.len();
        let h = skeleton_hess_2e(
            &prep,
            op,
            &bounds,
            natoms,
            &Gamma::uhf(&d, &da, &db),
            crate::reduce::default_band_bytes(),
        )
        .unwrap();
        let mut worst_h = 0.0f64;
        for r in 0..3 * natoms {
            for b in 0..3 {
                let s: f64 = (0..natoms).map(|at| h[(r, 3 * at + b)]).sum();
                worst_h = worst_h.max(s.abs());
            }
        }
        let dk = &d + &ns;
        let specs = [FockSpec {
            coulomb: &d,
            exchange: &dk,
            k_scale: 0.5,
        }];
        let g = deriv1_g_matrices(
            &prep,
            op,
            &bounds,
            natoms,
            &specs,
            Fock1Budget::unconfigured(),
        )
        .unwrap();
        let mut worst_g = 0.0f64;
        for a in 0..3 {
            let mut s = Array2::<f64>::zeros(d.dim());
            for at in 0..natoms {
                s += &g[0][3 * at + a];
            }
            worst_g = worst_g.max(max_abs(&s));
        }
        eprintln!(
            "sum rules: skeleton {worst_h:.3e} (|H| {:.3e}), G {worst_g:.3e}",
            max_abs(&h)
        );
        assert!(
            worst_h <= 1e-10 && worst_g <= 1e-10,
            "skeleton {worst_h:e}, G {worst_g:e}"
        );
    }
}
