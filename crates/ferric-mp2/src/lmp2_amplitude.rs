//! Amplitude-space single-threshold local MP2 (Wang/Shen/Head-Gordon,
//! JCTC 19, 7577 (2023)) — Rust Phase 2 of the prototype in
//! `scripts/amplitude_lmp2_proto.py`.
//!
//! Pipeline: Boys-localized active occupieds + VV-HV orthogonal localized
//! virtuals → integral-free R⁻⁶ pair gate → per-unique-pair direct RI
//! assembly of (ia|jb) in the localized basis (Schwarz candidate subsets,
//! optional domain-local fit / aux truncation) → single threshold ε gating
//! integral magnitudes (keep (i,a,j,b) iff |(ia|jb)|>ε or |(ib|ja)|>ε —
//! the symmetric Eq-8 test, closed under the exchange swap so the
//! Hylleraas energy retains full same-spin exchange) → ragged per-pair
//! domain-block preconditioned-CG solve → Hylleraas energy.
//! Derivation: `book/src/13-local-mp2/01-amplitude-lmp2.md` (Hylleraas
//! stationarity, swap-closure ⇒ one-sided error, gate/fit/aux bounds).
//!
//! # Exactness anchor
//!
//! ε=0 (full mask) must reproduce [`crate::rimp2::ri_mp2`] — canonical
//! orbitals + closed-form denominators vs localized orbitals + ragged CG is
//! an independent-construction pair sharing only the RI integrals, so the
//! bar is CG tolerance (1e-9), not the RI floor. Enforced in
//! `tests/lmp2_amplitude.rs` together with the construction mutation test
//! (dropping one hard virtual must break the anchor).
//!
//! # PCG tolerance
//!
//! The energy is the stationary Hylleraas form, so its solver error is second
//! order in the residual and bounded per run by
//! [`cg_energy_error_bound`].
//! The default stop (`AmplitudeLmp2Config::cg_energy_target`, a
//! [`CgEnergyTarget`]) is an energy
//! target of
//! [`LMP2_CG_ENERGY_TARGET_DEFAULT`]
//! = 1e-7 Ha: the solve stops at the residual that puts the bound at a quarter
//! of the target, never above relres
//! [`LMP2_CG_RTOL_CEILING`] and
//! never below the 1e-11 floor, and continues on the same Krylov sequence if
//! the bound on the true residual misses the target. `CgEnergyTarget::Strict`
//! (`"strict"` on the CLI and in Python) keeps the earlier rule: stop at relres
//! 1e-6 and continue only if the bound exceeds 1e-10 Ha
//! ([`CgRtolPolicy`]). Running out of
//! iterations at either stage is an error. Only the two
//! local-MP2 energy drivers read these settings. dRPA (its own fixed-point `fp_rtol`), local OP-MP3
//! (`cg_rtol` or its own constant), ferric-cc's LinLCCD and ferric-pbc's
//! Gamma LMP2 share the PCG under their own fixed tolerances; the last two use
//! the LINEAR energy, whose error is first order, and keep 1e-11.
//!
//! # Documented deviations from the paper (match the Python rig's wiki note)
//!
//! - Hard virtuals: spread-weighted pivoted-Cholesky selection of
//!   projected-AO candidates + Löwdin (same construction as the Python
//!   rig, using the emultipole2 second-moment integrals), instead of the
//!   paper's weighted symmetric orthogonalization of the full redundant
//!   set. Anchors are invariant to the selection weighting (the selected
//!   set spans the same space); only domain compactness depends on it.
//! - The dense global-metric J (`assemble_localized`) survives only as the
//!   test/cross-check path. Production assembly is
//!   [`crate::lmp2_amplitude::assemble_ragged_direct_aux`]: integral-free R⁻⁶ pair gate before any
//!   GEMM (`pair_gate_cal`), per-unique-pair whitened Gram GEMMs over
//!   exact-Schwarz candidate subsets, optional per-pair domain-local
//!   same-kernel fits (`fit_radius_bohr`) and ε-linked aux truncation
//!   (`aux_tail_frac`) — no no·nv × no·nv object is ever formed. The
//!   3-index B tensor is still built globally (`eri3_mo_ov_blocked`), so
//!   the assembly is NOT integral-direct and no asymptotic scaling claim
//!   attaches.

use ferric_core::layout::{
    rows_as_points, spatial_order, submatrix, CurveFrame, IndexRuns, Permutation, DEFAULT_CELL_BOHR,
};
use ferric_mo::localize::{localize, OccupiedScheme, Settings, System};
use ferric_scf::PreparedAux;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, Axis};
use std::collections::HashMap;
use std::sync::Arc;

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::exec::WorkerWidth;
use ferric_core::linalg::{eigh_dc, eigvalsh_dc, max_or_nan, Uplo};
use ferric_core::lowdin::lowdin_orthonormalize;
use ferric_core::memory::pool::{count_global, try_reserve_global, Reservation};
use ferric_core::memory::trace;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::retained_mos;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{dipole, overlap, r2_moment};
use ferric_integrals::operator::Operator;
use ferric_scf::result::ScfResult;

use crate::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use crate::near_levels::NearLevels;
use crate::pair_product::{PairPlan, PairProduct, Parity};
use crate::ragged::{
    check_swap_closed, lanczos_kappa, occupied_gate, occupied_kappa, pair_blocks_gated,
    pair_blocks_screened, solve_ragged_stored_steered, BudgetedSolve, MatvecPath, PairBlock,
    Ragged,
};
use crate::rimp2::{ri_mp2, RiMp2Config};
use ferric_integrals::threeindex::coulomb_metric_2c;
use ferric_mo::boys::{boys_localize_checked, LambdaBoysSpec};
pub use ferric_mo::localize::cholesky::{pivoted_cholesky_order, PIVOT_TIE_RTOL};
use ferric_mo::metric::metric_inverse_sqrt;
use ferric_mo::minimal_basis::cross_overlap_with_minimal;
use ferric_mo::mo_stream::{eri3_budget_bytes, eri3_mo_ov_blocked};

/// The default PCG relative-residual target of local MP2. The Hylleraas
/// energy's solver error is second order in the residual, so this is enough
/// while the per-run bound holds ([`LMP2_CG_ENERGY_ERROR_TARGET`]).
pub const LMP2_CG_RTOL_DEFAULT: f64 = 1e-6;
/// The tightest tolerance the adaptive policies go to, and the one they use
/// when the bound is undefined (no positive gap).
pub const LMP2_CG_RTOL_STRICT: f64 = 1e-11;
/// The Hylleraas solver-error bound (Ha) the adaptive policy
/// ([`CgEnergyTarget::Strict`], and the other PCG consumers' `cg_rtol: None`)
/// keeps a run under.
pub const LMP2_CG_ENERGY_ERROR_TARGET: f64 = 1e-10;
/// The default local-MP2 energy target (Ha) of [`CgEnergyTarget::default`].
/// Measured 2026-11-27 on C8-C16 n-alkanes / cc-pVDZ at ε = 1e-4 … 1e-5: 8-9
/// PCG iterations instead of 11-13, solver error at most 3.4e-9 Ha (the bound
/// over-estimates it 7.0-7.5x).
pub const LMP2_CG_ENERGY_TARGET_DEFAULT: f64 = 1e-7;
/// The loosest relative residual the energy-target stop accepts, whatever the
/// bound allows: a solve is never declared converged above it.
pub const LMP2_CG_RTOL_CEILING: f64 = 1e-4;

/// The stopping rule of the local-MP2 amplitude PCG
/// ([`AmplitudeLmp2Config::cg_energy_target`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CgEnergyTarget {
    /// Stop at the relative residual that puts [`cg_energy_error_bound`] at a
    /// quarter of this energy (Hartree, finite and > 0;
    /// [`rtol_for_energy_target`]), clamped to [[`LMP2_CG_RTOL_STRICT`],
    /// [`LMP2_CG_RTOL_CEILING`]]; check the bound on the true residual and
    /// tighten on the same Krylov sequence if it misses. The default is
    /// `Ha(`[`LMP2_CG_ENERGY_TARGET_DEFAULT`]`)`.
    Ha(f64),
    /// The rule before the energy target became the default: relres
    /// [`LMP2_CG_RTOL_DEFAULT`], tightened while the bound exceeds
    /// [`LMP2_CG_ENERGY_ERROR_TARGET`], never below [`LMP2_CG_RTOL_STRICT`].
    /// Bit-identical to it (energies and iteration counts). Spelled
    /// `cg_energy_target = "strict"` on the CLI and in Python.
    Strict,
}

impl Default for CgEnergyTarget {
    fn default() -> Self {
        CgEnergyTarget::Ha(LMP2_CG_ENERGY_TARGET_DEFAULT)
    }
}

impl CgEnergyTarget {
    /// The keyword that selects [`CgEnergyTarget::Strict`] on the CLI and in
    /// Python.
    pub const STRICT_KEYWORD: &'static str = "strict";

    /// A user-written target: an energy (validated, finite and > 0) ...
    pub fn from_ha(target_ha: f64) -> Result<Self, FerricError> {
        let t = CgEnergyTarget::Ha(target_ha);
        t.validate()?;
        Ok(t)
    }

    /// ... or the keyword [`Self::STRICT_KEYWORD`]; anything else is an error.
    pub fn from_keyword(word: &str) -> Result<Self, FerricError> {
        if word.trim().eq_ignore_ascii_case(Self::STRICT_KEYWORD) {
            Ok(CgEnergyTarget::Strict)
        } else {
            Err(FerricError::General(format!(
                "cg_energy_target: unknown value \"{word}\"; expected an energy > 0 \
                 (Hartree) or \"{}\" (the relres 1e-6 / 1e-10 Ha rule)",
                Self::STRICT_KEYWORD
            )))
        }
    }

    /// An `Ha` target must be a finite energy > 0 (Hartree).
    pub fn validate(&self) -> Result<(), FerricError> {
        match *self {
            CgEnergyTarget::Ha(t) if !(t.is_finite() && t > 0.0) => {
                Err(FerricError::General(format!(
                    "cg_energy_target must be a finite energy > 0 (Hartree) or \"{}\", got {t}",
                    Self::STRICT_KEYWORD
                )))
            }
            _ => Ok(()),
        }
    }
}

/// Safety factor on the residual when tightening: the bound lands at a quarter
/// of the target instead of on it.
const CG_TIGHTEN_SAFETY: f64 = 0.5;

/// Configuration for amplitude-threshold local MP2 (WSHG23 single-threshold scheme).
#[derive(Debug, Clone)]
pub struct AmplitudeLmp2Config {
    /// The single threshold ε on |(ia|jb)| in the localized basis (Eq. 8).
    /// ε = 0 keeps everything (the exactness-anchor limit).
    pub eps: f64,
    /// Width of the smooth cutoff: elements between `eps` and
    /// `eps / switch_ratio` are weighted down to 0 ([`crate::cutoff`]).
    /// Default [`SWITCH_RATIO_DEFAULT`]; 1 is the sharp mask of the paper,
    /// whose energy jumps where an element crosses `eps`. Unused at `eps = 0`.
    pub switch_ratio: f64,
    /// Number of lowest occupied orbitals excluded from correlation.
    pub frozen_core: usize,
    /// PCG relative-residual target. `None` (the default) is the adaptive
    /// policy: [`LMP2_CG_RTOL_DEFAULT`], continued to a tighter tolerance if
    /// [`cg_energy_error_bound`] at the achieved residual exceeds
    /// [`LMP2_CG_ENERGY_ERROR_TARGET`], never tighter than
    /// [`LMP2_CG_RTOL_STRICT`]. `Some(x)` runs at exactly `x` with no
    /// tightening (and wins over `cg_energy_target`). Rust API only: the CLI
    /// and Python do not expose it.
    pub cg_rtol: Option<f64>,
    /// The PCG stopping rule when `cg_rtol` is `None`. Default (in
    /// [`Default`] and [`AmplitudeLmp2Config::production`]):
    /// `CgEnergyTarget::Ha(`[`LMP2_CG_ENERGY_TARGET_DEFAULT`]`)`, the 1e-7 Ha
    /// energy target. [`CgEnergyTarget::Strict`] is the earlier relres 1e-6 /
    /// 1e-10 Ha rule, bit-identical. Also `[local] cg_energy_target` (CLI)
    /// and `cg_energy_target=` (Python `run_rimp2`), each taking an energy or
    /// `"strict"`.
    pub cg_energy_target: CgEnergyTarget,
    /// Iteration limit over the whole solve, tightening included.
    pub cg_max_iter: usize,
    /// 3-index working-memory budget; `None` → the shared rimp2 default.
    pub eri3_budget_bytes: Option<usize>,
    /// Integral-free pair gate: `Some(cal)` skips pair blocks whose
    /// London-type estimate `cal·(σᵢσⱼ)³/R⁶` falls below θ = 1e-2·eps
    /// (the paper's linked gate) BEFORE any solver work — and before any
    /// per-pair fit when `fit_radius_bohr` is set. `cal` is the
    /// conservatively calibrated constant from the Python rig (p95:
    /// ~0.7 Coulomb, ~0.02 erfc ω=1, stable C8→C10). Diagonal pairs are
    /// never gated; eps = 0 makes the gate inert (anchor limit).
    pub pair_gate_cal: Option<f64>,
    /// ε-linked per-pair aux (naux) truncation for the whitened path:
    /// `Some(f)` drops, per pair, the aux functions whose L1 tail bound
    /// Σ_dropped max_a|B̃_Pia|·max_b|B̃_Pjb| stays ≤ f·ε — an EXACT
    /// elementwise bound on the Gram perturbation, so the aux error is
    /// rigorously ≤ f·ε per element. With the occupied gate of a smooth cutoff the
    /// score also covers what that gate reads, with the same bound. `Some(0.0)` and `None` keep every
    /// aux function (byte-identical trivial limit). Inactive at ε = 0 and
    /// on the domain-fit path (which has its own aux domains).
    pub aux_tail_frac: Option<f64>,
    /// Also compute the canonical `ri_mp2` reference inside the driver (the
    /// honesty printout). OPT-IN, default false: the reference is a full
    /// N^5 canonical RI-MP2 that forms the global (naux, nocc·nvir) tensor —
    /// exactly what the local (and especially the integral-direct) path
    /// exists to avoid, so leaving it on by default made no run
    /// reduced-cost. Off: `e_corr_canonical_ri` is NaN, `t_reference_s` is
    /// 0 and `ri_mp2` is never called. Turn it on for validation and for
    /// the ε = 0 exactness anchors.
    pub compute_reference: bool,
    /// `Some(r)`: per-pair domain-local same-kernel RI fit — for pair
    /// (i,j) only aux functions within `r` Bohr of either Boys centroid
    /// enter the fit (J_ij = A_D V_DD⁻¹ A_D; with one shared domain and
    /// the same-kernel metric the Dunlap robust correction cancels
    /// identically). `None`: global-metric fit (byte-identical to the
    /// original path). r ≥ 1e5 must reproduce the global fit to machine
    /// precision (trivial-limit anchor, tested).
    pub fit_radius_bohr: Option<f64>,
    /// Adaptive Fvv product of the PCG matvec (perf plan #3e): a pair block
    /// whose retained-pattern density ρ = kept/(|Da|·|Db|) is BELOW this
    /// threshold ρ* multiplies Fvv by a sparse column/row scatter over its
    /// retained elements instead of two dense GEMMs. `0.0` (the default)
    /// keeps every block dense — byte-identical to the pre-switch path.
    /// The crossover ρ* is not measured yet (benchmark pending).
    pub fvv_sparse_rho: f64,
    /// Which VV-HV build the drivers that build the space use
    /// ([`crate::vvhv_local::VirtualSpace`]): the dense default, or the
    /// opt-in local build. Ignored by the `*_with_virtuals` entry points.
    pub virtual_space: crate::vvhv_local::VirtualSpace,
    /// Fock-propagated widening of the Eq-8 mask
    /// ([`crate::ragged::fock_dressed_gate`], theory.md §12.6): `Some(κ)`
    /// also keeps element (a,b) of pair (i,j) when its one-step
    /// virtual-Fock-dressed integral `|g̃_ab|` (or `|g̃_ba|`) exceeds κ·ε —
    /// the amplitudes the integral-size mask misses because they are driven
    /// through the off-diagonal VV-HV Fock coupling, not by their own
    /// integral. `None` (the library default) is the plain WSHG23 mask,
    /// bitwise. Inert at ε = 0. The CLI and Python local MP2 (in-core and
    /// integral-direct) set it to [`FOCK_SCREEN_KAPPA_DEFAULT`] unless the
    /// user turns it off.
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied localization (Bohr²/Ha²,
    /// [`ferric_mo::boys::lambda_boys_localize_checked`]): Boys plus
    /// `λ Σ_i F_ii²`, started from the converged Boys orbitals. `0.0` is
    /// plain Boys, bit for bit. Default [`ferric_mo::boys::LAMBDA_BOYS_DEFAULT`]
    /// for local MP2, dRPA and LinLCCD; the rCCD family, which runs at ε = 0,
    /// uses `0.0` ([`AmplitudeLmp2Config::plain_boys`]). Invisible at ε = 0 (the energy is invariant under
    /// occupied rotations); at finite ε it changes the mask.
    pub lambda_boys: f64,
    /// How the λ-Boys optimiser runs (Jacobi sweeps, then Newton;
    /// [`ferric_mo::boys::LambdaBoysSolver`]). Default and production:
    /// [`ferric_mo::boys::LAMBDA_BOYS_SOLVER`]. Unused at `lambda_boys = 0`.
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The localization of the occupied orbitals (default Boys). Like
    /// `lambda_boys`, which only Boys reads, it changes the mask at finite ε
    /// and nothing at ε = 0.
    pub localization: OccupiedScheme,
    /// Compute the Hylleraas mask certificate
    /// ([`crate::lmp2_mask_certificate`]) after the solve: an interval
    /// on the error of the amplitude mask for the integrals solved. In-core
    /// global-metric path only (`fit_radius_bohr` and `aux_tail_frac` unset);
    /// the integral-direct driver refuses it. Default false.
    pub mask_certificate: bool,
    /// Near-set threshold τ of the mask certificate (library only; the CLI
    /// and Python use the default). `None` (default) is τ = `eps / switch_ratio`. The
    /// bounds hold for every τ ≥ 0: a larger τ moves dropped
    /// amplitudes from the near set into the far term (cheaper, looser);
    /// `f64::INFINITY` leaves the near set empty and the far term alone.
    pub mask_certificate_tau: Option<f64>,
}

/// κ of the Fock-propagated screen ([`AmplitudeLmp2Config::fock_screen`])
/// that the user-facing local MP2 entry points (CLI `[local]` with `scheme =
/// "amplitude-threshold"`, Python `run_rimp2(local=...)`) switch on by
/// default on both the in-core and the integral-direct path; `[local]
/// fock_screen = false` / `fock_screen=False` turns it off. The library
/// default (`AmplitudeLmp2Config::default`) stays `None`, the plain Eq-8 mask
/// bitwise. The decision measurements (integral-direct 2026-11-18; in-core
/// 2026-11-18, n-alkanes C12-C24, naphthalene, adamantane, ACONF20, 6-31G /
/// cc-pVDZ-RI, all-electron) are in book chapter 13,
/// §amplitude-lmp2-fock-screen-default.
pub const FOCK_SCREEN_KAPPA_DEFAULT: f64 = 1.0;

/// THE validator of an amplitude threshold ε (finite and ≥ 0; 0 keeps every
/// amplitude). Every local method reads it: the local MP2 and dRPA entries,
/// [`crate::local_operators::LocalEps`], local OP-MP3, the periodic Γ-point
/// LMP2 and the CLI's `[local] eps` / `eps_sweep`. `what` names the setting
/// in the message (`"[local] eps"`, `"local OP-MP3: eps"`, ...).
pub fn check_eps(what: &str, eps: f64) -> Result<(), String> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(format!("{what} must be finite and >= 0 (got {eps})"))
    }
}

impl Default for AmplitudeLmp2Config {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            frozen_core: 0,
            cg_rtol: None,
            cg_energy_target: CgEnergyTarget::default(),
            cg_max_iter: 400,
            eri3_budget_bytes: None,
            pair_gate_cal: None,
            aux_tail_frac: None,
            compute_reference: false,
            fit_radius_bohr: None,
            fvv_sparse_rho: 0.0,
            virtual_space: crate::vvhv_local::VirtualSpace::Dense,
            fock_screen: None,
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            localization: OccupiedScheme::Boys,
            mask_certificate: false,
            mask_certificate_tau: None,
        }
    }
}

impl AmplitudeLmp2Config {
    /// `eps` with `switch_ratio`.
    pub fn cutoff(&self) -> Cutoff {
        Cutoff {
            eps: self.eps,
            ratio: self.switch_ratio,
        }
    }

    /// [`Self::lambda_boys`] with [`Self::lambda_boys_solver`].
    pub fn lambda_boys_spec(&self) -> ferric_mo::boys::LambdaBoysSpec {
        ferric_mo::boys::LambdaBoysSpec {
            lambda: self.lambda_boys,
            solver: self.lambda_boys_solver,
            scheme: self.localization,
        }
    }

    /// [`Default`] with the [`CgEnergyTarget::Strict`] PCG stop (relres 1e-6
    /// / 1e-10 Ha) in place of the default 1e-7 Ha energy target. For tests
    /// that compare against canonical RI-MP2 (or an exact dense solve) tighter
    /// than that target guarantees; use it as the struct-update base
    /// (`..AmplitudeLmp2Config::strict_cg()`).
    pub fn strict_cg() -> Self {
        Self {
            cg_energy_target: CgEnergyTarget::Strict,
            ..Default::default()
        }
    }

    /// THE production local-MP2 model: what the CLI (`kind = "rimp2"` with
    /// `[local] scheme = "amplitude-threshold"`), the Python binding and
    /// every benchmark run when no model key is given. `eps`, `frozen_core`
    /// and the 3-index budget come from the caller; the Fock-propagated
    /// screen is on at κ = [`FOCK_SCREEN_KAPPA_DEFAULT`], the occupieds are
    /// λ-Boys at [`ferric_mo::boys::LAMBDA_BOYS_DEFAULT`], the virtual space is
    /// the dense VV-HV build, the pair gate is off. ([`Default`] differs: it
    /// has no Fock screen.)
    ///
    /// This is the single source. The CLI derives its `[local]` defaults
    /// from it, and `local_rimp2_configs_are_the_production_defaults`
    /// (ferric-cli) fails if a keyless `[local]` section resolves to
    /// anything else, field for field. A timing or memory measurement of
    /// "production" LMP2 must start from this and
    /// `crate::lmp2_direct::DirectConfig::production`.
    pub fn production(eps: f64, frozen_core: usize, eri3_budget_bytes: Option<usize>) -> Self {
        Self {
            eps,
            frozen_core,
            eri3_budget_bytes,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            virtual_space: crate::vvhv_local::VirtualSpace::Dense,
            ..Default::default()
        }
    }

    /// [`Self::production`] of the integral-direct path: with the pair gate at
    /// [`crate::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL`].
    pub fn production_direct(
        eps: f64,
        frozen_core: usize,
        eri3_budget_bytes: Option<usize>,
    ) -> Self {
        Self {
            pair_gate_cal: Some(crate::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL),
            ..Self::production(eps, frozen_core, eri3_budget_bytes)
        }
    }

    /// The assembly configuration of the local dRPA and LinLCCD: threshold,
    /// Fock-screen κ and λ-Boys weight, the frozen core and the 3-index budget
    /// from the caller, every other field at its default.
    ///
    /// A λ-Boys optimiser that misses its targets does not stop these methods
    /// ([`ferric_mo::boys::LambdaBoysSolver::use_unconverged`]): they go on with
    /// the orbitals it reached and report a warning. An unconverged plain Boys
    /// localization is an error, as in local MP2.
    pub fn family(
        (eps, fock_screen, lambda_boys): (f64, Option<f64>, impl Into<LambdaBoysSpec>),
        frozen_core: usize,
        eri3_budget_bytes: Option<usize>,
    ) -> Self {
        let LambdaBoysSpec {
            lambda,
            solver,
            scheme,
        } = lambda_boys.into();
        Self {
            eps,
            frozen_core,
            eri3_budget_bytes,
            fock_screen,
            lambda_boys: lambda,
            localization: scheme,
            lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver {
                use_unconverged: true,
                ..solver
            },
            ..Default::default()
        }
    }

    /// [`Self::family`] for the rCCD family, which runs at ε = 0 only: plain
    /// Boys occupieds (λ = [`ferric_mo::boys::LAMBDA_BOYS_PLAIN`]) and no
    /// screen.
    pub fn plain_boys(eps: f64, frozen_core: usize, eri3_budget_bytes: Option<usize>) -> Self {
        let maps = (eps, None, ferric_mo::boys::LAMBDA_BOYS_PLAIN);
        Self::family(maps, frozen_core, eri3_budget_bytes)
    }
}

/// Result of an amplitude-threshold local MP2 calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct AmplitudeLmp2Result {
    /// Local MP2 correlation energy (Hylleraas functional at the PCG
    /// amplitudes, Hartree).
    pub e_corr: f64,
    /// Reference SCF energy plus `e_corr` (Hartree).
    pub e_total: f64,
    /// Canonical RI-MP2 on the same (mol, obs, dfbs, op, frozen_core) —
    /// the independent-construction reference; at ε=0 `e_corr` must match
    /// this to CG tolerance. NaN unless `compute_reference` was set (the
    /// default is off).
    pub e_corr_canonical_ri: f64,
    /// Kept fraction of the `(no·nv)²` amplitude entries after the ε mask.
    pub keep_fraction: f64,
    /// Ordered occupied pairs `(i,j)` carrying a block, as a fraction of `no²`.
    pub pair_fraction: f64,
    /// Mean over occupied `i` of the number of distinct virtuals appearing in
    /// the domains of `i`'s pair blocks.
    pub dom_mean: f64,
    /// Maximum over occupied `i` of the same per-orbital virtual-domain size.
    pub dom_max: usize,
    /// PCG iterations over the whole solve, tightening included.
    pub cg_iterations: usize,
    /// The PCG's recursive relative residual.
    pub cg_relres: f64,
    /// The true relative residual `‖J + A t‖ / ‖PJ‖`, from the energy's matvec.
    pub cg_true_relres: f64,
    /// Always true on a returned result: a PCG that runs out of iterations,
    /// at the first tolerance or while tightening, is an `Err`
    /// ([`solve_under_rtol_policy`]). Whether the energy-error target was met
    /// is a separate question: [`CgRtolOutcome::target_met`].
    pub cg_converged: bool,
    /// Valence virtuals in the VV-HV space ([`VvHv::n_valence`]).
    pub n_valence_virt: usize,
    /// Hard virtuals in the VV-HV space ([`VvHv::n_hard`]).
    pub n_hard_virt: usize,
    /// Multiply-add count of one ragged matvec vs its dense equivalent
    /// (2·(no²·nv³ + no³·nv²)) — the counter pair the prototype's scaling
    /// table quotes.
    pub ragged_flops_per_matvec: u64,
    /// Dense-equivalent multiply-add count of one matvec,
    /// `2·(no²·nv³ + no³·nv²)`.
    pub dense_flops_per_matvec: u64,
    /// Unique off-diagonal pairs removed by the integral-free gate
    /// (0 when the gate is off or eps = 0).
    pub n_pairs_gated: usize,
    /// Mean per-pair aux contraction length (== naux when the ε-linked aux
    /// truncation is off; in the integral-direct path, the mean strip row
    /// count).
    pub aux_dom_mean: f64,
    /// Maximum per-pair aux contraction length (same conventions as
    /// `aux_dom_mean`).
    pub aux_dom_max: usize,
    /// κ estimate of the diagonally preconditioned CG operator from the CG
    /// coefficients ([`crate::ragged::lanczos_kappa`]; a lower bound, NaN
    /// when undefined). The 1e-6 default gives it fewer iterations, so values
    /// are not comparable with runs from before that default.
    pub cg_lanczos_kappa_est: f64,
    /// Mean in-block retained-pattern density (kept / (|Da|·|Db|)) over the
    /// pair blocks (0 when there are no blocks).
    pub block_density_mean: f64,
    /// Minimum in-block retained-pattern density over the pair blocks (0
    /// when there are no blocks).
    pub block_density_min: f64,
    /// Unordered pairs (i ≤ j) that carry a block.
    pub n_pairs_unique: usize,
    /// Whether the integral-free pair gate was configured
    /// (`pair_gate_cal.is_some()`; inert at ε = 0).
    pub gate_on: bool,
    /// Size of the plan of the PCG's matvec
    /// ([`crate::ragged::PlanDecision::plan_bytes`]).
    pub solve_plan_bytes: usize,
    /// Bytes resident beside the plan for the whole solve: the ragged system,
    /// the PCG vectors and one worker of the matvec
    /// ([`crate::ragged::solve_resident_bytes`]).
    pub solve_resident_bytes: usize,
    /// Bound (Ha) on the Hylleraas energy's CG solver error at the final TRUE
    /// residual, `3·‖PJ‖²·relres²/λ_min` with λ_min ≥ 2(ε_LUMO −
    /// ε_HOMO) ([`cg_energy_error_bound`]); NaN if the gap is not positive.
    pub cg_energy_error_bound: f64,
    /// Which tolerance the solve ran to, and why.
    pub cg_rtol_outcome: CgRtolOutcome,
    /// The matvec the PCG ran.
    pub matvec_path: MatvecPath,
    /// Per-stage wall-clock seconds.
    pub timings: StageTimings,
    /// Which VV-HV build produced the virtual space, with its counters.
    pub virtual_space: crate::vvhv_local::VirtualSpaceReport,
    /// The occupied localization: λ, sweeps, final gradient, wall time.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// The Hylleraas mask certificate, when
    /// [`AmplitudeLmp2Config::mask_certificate`] was set and it fit in memory.
    pub mask_certificate: Option<crate::lmp2_mask_certificate::MaskCertificate>,
    /// Why a requested mask certificate is missing: the memory pool refused its
    /// arrays after the solve. The energies are complete.
    pub mask_certificate_not_computed: Option<String>,
}

/// Where a solve's PCG tolerance came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgRtolSource {
    /// The `"strict"` rule ([`CgEnergyTarget::Strict`]: relres 1e-6 tightened
    /// to a 1e-10 Ha bound), with its bound defined. Not the default.
    Strict,
    /// The energy-target stop (`AmplitudeLmp2Config::cg_energy_target` =
    /// `CgEnergyTarget::Ha(t)`, the default at 1e-7 Ha), with its bound
    /// defined.
    EnergyBound,
    /// Either stopping rule with no positive gap: the bound is undefined, so
    /// the solve ran at [`LMP2_CG_RTOL_STRICT`].
    StrictNoGap,
    /// `cg_rtol: Some(x)`, taken literally.
    Explicit,
}

impl CgRtolSource {
    /// Kebab-case label for printouts (`"strict"`,
    /// `"energy-bound"`, `"strict-no-gap"`, `"explicit"`).
    pub fn as_str(self) -> &'static str {
        match self {
            CgRtolSource::Strict => "strict",
            CgRtolSource::EnergyBound => "energy-bound",
            CgRtolSource::StrictNoGap => "strict-no-gap",
            CgRtolSource::Explicit => "explicit",
        }
    }
}

/// What the tolerance policy did on one solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgRtolOutcome {
    /// Where the starting tolerance came from.
    pub source: CgRtolSource,
    /// The last tolerance the PCG ran to.
    pub rtol_used: f64,
    /// Whether the bound forced a continuation past the starting tolerance.
    pub tightened: bool,
    /// The bound target (Ha); `None` unless the bound governed the solve.
    pub target_ha: Option<f64>,
    /// Whether the bound at the final true residual met the target; `None`
    /// when no target applied. `Some(false)` means the PCG did converge, either
    /// at the floor or with a true residual that drifted from the recursive one.
    pub target_met: Option<bool>,
}

/// The tolerance rule [`solve_under_rtol_policy`] applies. Production builds
/// it from `AmplitudeLmp2Config::cg_rtol`; tests reach the tightening branch
/// by lowering `target_ha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CgRtolPolicy {
    /// Run the PCG to exactly this relative residual, with no tightening.
    Explicit(f64),
    /// Start at `start` and tighten while the solver-error bound exceeds
    /// `target_ha`, never below `floor`; with no positive gap (bound
    /// undefined) the solve runs at `floor`.
    Adaptive {
        /// Initial relative-residual tolerance.
        start: f64,
        /// Tightest relative-residual tolerance the policy will use.
        floor: f64,
        /// Target (Hartree) for [`cg_energy_error_bound`].
        target_ha: f64,
    },
    /// Start at the residual that puts [`cg_energy_error_bound`] at a quarter
    /// of `target_ha` ([`rtol_for_energy_target`]), clamped to
    /// `[floor, ceiling]`, and tighten from there exactly as
    /// [`CgRtolPolicy::Adaptive`] does; with no positive gap the solve runs
    /// at `floor`. `ceiling` is the loosest residual ever accepted.
    EnergyBound {
        /// Target (Hartree) for [`cg_energy_error_bound`].
        target_ha: f64,
        /// Tightest relative-residual tolerance the policy will use.
        floor: f64,
        /// Loosest relative-residual tolerance the policy will accept.
        ceiling: f64,
    },
}

impl CgRtolPolicy {
    /// `Some(x)` → [`CgRtolPolicy::Explicit`]`(x)`; `None` → the adaptive
    /// default ([`LMP2_CG_RTOL_DEFAULT`] → [`LMP2_CG_RTOL_STRICT`],
    /// target [`LMP2_CG_ENERGY_ERROR_TARGET`]).
    pub fn from_config(cg_rtol: Option<f64>) -> Self {
        Self::from_settings(cg_rtol, CgEnergyTarget::Strict)
    }

    /// The policy of `AmplitudeLmp2Config::{cg_rtol, cg_energy_target}`: an
    /// explicit `cg_rtol` wins; else `CgEnergyTarget::Ha(t)` is
    /// [`CgRtolPolicy::EnergyBound`] at `t` between [`LMP2_CG_RTOL_STRICT`]
    /// and [`LMP2_CG_RTOL_CEILING`]; else (`Strict`) the adaptive policy of
    /// [`CgRtolPolicy::from_config`].
    pub fn from_settings(cg_rtol: Option<f64>, cg_energy_target: CgEnergyTarget) -> Self {
        match (cg_rtol, cg_energy_target) {
            (Some(x), _) => CgRtolPolicy::Explicit(x),
            (None, CgEnergyTarget::Strict) => CgRtolPolicy::Adaptive {
                start: LMP2_CG_RTOL_DEFAULT,
                floor: LMP2_CG_RTOL_STRICT,
                target_ha: LMP2_CG_ENERGY_ERROR_TARGET,
            },
            (None, CgEnergyTarget::Ha(target_ha)) => CgRtolPolicy::EnergyBound {
                target_ha,
                floor: LMP2_CG_RTOL_STRICT,
                ceiling: LMP2_CG_RTOL_CEILING,
            },
        }
    }
}

/// The pattern counters both LMP2 drivers report, computed from the
/// assembled ragged system.
pub(crate) struct RaggedCounters {
    pub keep_fraction: f64,
    pub pair_fraction: f64,
    pub dom_mean: f64,
    pub dom_max: usize,
    pub dense_flops: u64,
    pub block_density_mean: f64,
    pub block_density_min: f64,
    pub n_pairs_unique: usize,
}

impl RaggedCounters {
    pub(crate) fn new(rg: &Ragged, no: usize, nv: usize) -> Self {
        let (mut dens_sum, mut dens_min) = (0.0f64, f64::INFINITY);
        let mut per_i: Vec<Vec<bool>> = vec![vec![false; nv]; no];
        let order = rg.ordered();
        for r in &order {
            let pb = &rg.pairs[r.p];
            let k = pb.pat.iter().filter(|&&x| x).count();
            let dens = k as f64 / pb.pat.len().max(1) as f64;
            dens_sum += dens;
            dens_min = dens_min.min(dens);
            for &a in r.rows(rg) {
                per_i[r.i][a] = true;
            }
        }
        let dom: Vec<usize> = per_i
            .iter()
            .map(|v| v.iter().filter(|&&x| x).count())
            .collect();
        let npb = order.len();
        Self {
            keep_fraction: crate::ragged::kept_fraction(rg, no, nv),
            pair_fraction: npb as f64 / (no * no) as f64,
            dom_mean: if no > 0 {
                dom.iter().sum::<usize>() as f64 / no as f64
            } else {
                0.0
            },
            dom_max: dom.iter().copied().max().unwrap_or(0),
            dense_flops: 2
                * ((no * no) as u64 * (nv as u64).pow(3) + (no as u64).pow(3) * (nv * nv) as u64),
            block_density_mean: if npb > 0 { dens_sum / npb as f64 } else { 0.0 },
            block_density_min: if npb > 0 { dens_min } else { 0.0 },
            n_pairs_unique: order.iter().filter(|r| r.i <= r.j).count(),
        }
    }
}

impl std::fmt::Display for AmplitudeLmp2Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Amplitude-LMP2 total: {:.10} Ha (corr: {:.10}, keep: {:.1}%, {} CG iters)",
            self.e_total,
            self.e_corr,
            self.keep_fraction * 100.0,
            self.cg_iterations
        )
    }
}

/// Wall-clock per pipeline stage, seconds. `t_reference_s` is the canonical
/// ri_mp2 reference — NOT part of the method cost, reported separately so
/// benchmark tables can exclude it; exactly 0 when the (opt-in) reference
/// was not computed.
#[derive(Debug, Clone, Default)]
pub struct StageTimings {
    /// VV-HV virtual construction (`build_vvhv` + `check_vvhv`). Set by the
    /// drivers that build the space ([`amplitude_lmp2`],
    /// `lmp2_direct::amplitude_lmp2_direct`); 0 on the `*_with_virtuals`
    /// entry points, whose caller built it.
    pub t_spaces_s: f64,
    /// Occupied Boys localization + localized-space setup
    /// (`localized_spaces`): part of `t_assembly_s`, reported on its own.
    pub t_loc_s: f64,
    /// Localized basis (Boys, Fock blocks, RI factors) plus ragged pair-block
    /// assembly.
    pub t_assembly_s: f64,
    /// PCG solve and energy evaluation.
    pub t_solve_s: f64,
    /// Opt-in canonical RI-MP2 reference; 0 when it was not computed.
    pub t_reference_s: f64,
}

/// VV-HV orthogonal localized virtual space.
#[derive(Debug, Clone)]
pub struct VvHv {
    /// (nao, nvir) — valence virtuals first, then hard virtuals.
    pub c_vloc: Array2<f64>,
    /// Number of valence virtuals (the leading columns of `c_vloc`).
    pub n_valence: usize,
    /// Number of hard virtuals (the trailing columns of `c_vloc`).
    pub n_hard: usize,
    /// The Boys localization of the valence virtuals converged to a point that
    /// was not confirmed as a maximum (a warning gave the reason): the
    /// orbitals span the right space but may be less local than they could be.
    pub maximum_unconfirmed: bool,
    /// The atom of each hard virtual, in their order ([`NearLevels::new`]).
    pub hard_atom: Vec<usize>,
    /// Why the hard virtuals are AOs picked by rank instead of the atoms' own
    /// complement; `None` where they are the complement. Such a run warns
    /// ([`ferric_mo::boys::LambdaBoysReport::warnings`]).
    pub ranked_hard: Option<&'static str>,
}

impl VvHv {
    /// The same orbitals with the valence and the hard block each ordered
    /// along the spatial curve of `mol` ([`spatial_order`] of the dipole
    /// centroids), valence still first. A pair's virtual domain is then few
    /// long index runs, which is what the PCG gathers copy
    /// ([`crate::ragged::gather_into`]).
    ///
    /// Each orbital also gets a fixed sign (`fix_signs`).
    ///
    /// A relabelling only: no element, domain or energy depends on the order
    /// or the signs beyond summation round-off, except the estimates of
    /// [`crate::robust_fit::sketch::PairSketch`], which the fixed signs keep from following
    /// the rounding of the localization. The blocks are sorted apart because their
    /// domains have different radii, so mixing them would cut the runs.
    pub fn sorted(self, mol: &Molecule, obs: &PreparedBasis) -> Result<Self, FerricError> {
        let nv = self.c_vloc.ncols();
        let mut centers = Array2::<f64>::zeros((nv, 3));
        for (x, dm) in dipole(obs, [0.0; 3])?.iter().enumerate() {
            for (a, v) in column_expectations(dm, &self.c_vloc)
                .into_iter()
                .enumerate()
            {
                centers[(a, x)] = v;
            }
        }
        let centers = rows_as_points(centers.view());
        let atoms: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
        let frame = CurveFrame::around(&atoms, DEFAULT_CELL_BOHR)?;
        let (valence, hard) = centers.split_at(self.n_valence);
        let mut order = spatial_order(valence, &frame).order();
        order.extend(
            spatial_order(hard, &frame)
                .order()
                .into_iter()
                .map(|k| self.n_valence + k),
        );
        let hard_atom = order[self.n_valence..]
            .iter()
            .filter_map(|&k| self.hard_atom.get(k - self.n_valence).copied())
            .collect();
        let sorted = Permutation::from_order(order)?.gather_axis(self.c_vloc.view(), Axis(1));
        Ok(Self {
            c_vloc: fix_signs(sorted.as_standard_layout().into_owned()),
            n_valence: self.n_valence,
            n_hard: self.n_hard,
            maximum_unconfirmed: self.maximum_unconfirmed,
            hard_atom,
            ranked_hard: self.ranked_hard,
        })
    }
}

/// Give each column the sign that makes its largest element positive: the first of those
/// within a thousandth of the largest, which symmetry can make equal up to rounding.
fn fix_signs(mut c: Array2<f64>) -> Array2<f64> {
    for mut column in c.columns_mut() {
        let most = column.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let first = column.iter().find(|x| x.abs() >= 0.999 * most);
        if first.is_some_and(|&x| x < 0.0) {
            column.mapv_inplace(|x| -x);
        }
    }
    c
}

// ---------------------------------------------------------------------------
// orthonormalization of the virtual spaces
// ---------------------------------------------------------------------------

/// The selected hard virtuals, Löwdin-orthonormalized in the metric `s`. `pub`
/// so ferric-pbc's Gamma LMP2 builds its periodic VV-HV space the same way.
pub fn orthonormal_hard_virtuals(
    c: &Array2<f64>,
    s: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let who = "local MP2 hard virtuals";
    Ok(lowdin_orthonormalize(c, s, who)?.into_vectors_warning(who))
}

/// Canonical orthonormalization keeping the `rank` largest-eigenvalue
/// directions; errors if the kept spectrum dips below the lindep floor.
/// `pub` for ferric-pbc, like [`pivoted_cholesky_order`].
pub fn canonical_orth(
    c: &Array2<f64>,
    s: &Array2<f64>,
    rank: usize,
) -> Result<Array2<f64>, FerricError> {
    const LINDEP: f64 = 1e-8;
    let o = c.t().dot(&s.dot(c));
    let (w, v) = eigh_dc(&o, Uplo::Lower)?;
    // eigh returns ascending; take the top `rank`.
    let n = w.len();
    if rank > n {
        return Err(FerricError::General(format!(
            "lmp2_amplitude canonical_orth: rank {rank} > candidate dim {n}"
        )));
    }
    let kept: Vec<usize> = (n - rank..n).collect();
    let wmin = kept.iter().map(|&k| w[k]).fold(f64::INFINITY, f64::min);
    if wmin < LINDEP {
        return Err(FerricError::General(format!(
            "lmp2_amplitude canonical_orth: rank {rank} unreachable (min kept eig {wmin:.2e})"
        )));
    }
    let nao = c.nrows();
    let mut out = Array2::<f64>::zeros((nao, rank));
    for (col, &k) in kept.iter().enumerate() {
        let f = 1.0 / w[k].sqrt();
        let dir = c.dot(&v.column(k).to_owned());
        out.column_mut(col).assign(&(dir.mapv(|x| x * f)));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// VV-HV construction
// ---------------------------------------------------------------------------

/// Build the VV-HV orthogonal localized virtual space (paper §2.1; see the
/// module doc for the documented HV-selection deviation).
pub fn build_vvhv(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
) -> Result<VvHv, FerricError> {
    build_vvhv_with_fock(mol, obs, obs_bs, rhf, rhf.fock_r())
}

/// [`build_vvhv`] with the AO Fock matrix `f_ao` that pseudo-canonicalizes
/// the hard virtuals supplied by the caller (the seam for a reference whose
/// Fock operator is not `rhf.fock_r()`). `build_vvhv` is this with
/// `rhf.fock_r()`. The occupied MOs still come from `rhf`.
pub fn build_vvhv_with_fock(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
) -> Result<VvHv, FerricError> {
    build_vvhv_with(mol, obs, obs_bs, rhf, f_ao, solve_spd)
}

/// The SPD solve `S⁻¹·B` [`build_vvhv`] uses (a seam so tests can build the
/// space with a frozen oracle solver).
type SpdSolve = fn(&Array2<f64>, &Array2<f64>) -> Result<Array2<f64>, FerricError>;

fn build_vvhv_with(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    solve: SpdSolve,
) -> Result<VvHv, FerricError> {
    build_vvhv_traced(mol, obs, obs_bs, rhf, f_ao, solve, HardSet::AtomComplement).map(|(v, _)| v)
}

/// Which vectors, projected out of the occupied and valence virtual space and
/// orthonormalized, become the hard virtuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HardSet {
    /// [`atom_complement`]: fixed per element and basis, so the hard virtuals
    /// follow the atoms without a step.
    AtomComplement,
    /// Projected AOs picked by a spread-weighted pivoted Cholesky. Two of them
    /// can change rank along a path, and the hard virtuals then jump. Used
    /// where the complement does not exist: the SCF dropped linearly dependent
    /// functions, [`atom_complement`] returned `None`, or its vectors are
    /// linearly dependent in the molecule.
    PivotedAos,
    /// The complement with one column set to another, to force the dependence.
    #[cfg(test)]
    DependentComplement,
}

/// [`VvHv::ranked_hard`]: the SCF dropped functions.
const RANKED_DROPPED: &str = "the SCF dropped linearly dependent functions";
/// [`VvHv::ranked_hard`]: [`atom_complement`] returned `None`.
const RANKED_NO_COMPLEMENT: &str = "the basis of an atom does not hold its minimal functions";
/// [`VvHv::ranked_hard`]: the complement cannot be orthonormalized.
pub(crate) const RANKED_DEPENDENT: &str =
    "the hard functions of the atoms are linearly dependent in this molecule";

/// The vectors of [`atom_complement`] with their atoms, or why the build takes
/// the ranked AOs instead (`Err(None)`: the caller asked for them).
pub(crate) type ComplementOrRanked = Result<(Array2<f64>, Vec<usize>), Option<&'static str>>;

/// The hard set `hard` asks for, from the arguments of [`atom_complement`].
pub(crate) fn hard_complement(
    hard: HardSet,
    ao_atom: &[usize],
    s: &Array2<f64>,
    s_x: &Array2<f64>,
    min_atom: &[usize],
) -> ComplementOrRanked {
    if hard == HardSet::PivotedAos {
        return Err(None);
    }
    #[allow(unused_mut)] // for the test's set
    let mut set = match atom_complement(ao_atom, s, s_x, min_atom) {
        Ok(set) => set.ok_or(Some(RANKED_NO_COMPLEMENT))?,
        // an atom whose own functions are dependent in double precision
        Err(_) => return Err(Some(RANKED_DEPENDENT)),
    };
    #[cfg(test)]
    if hard == HardSet::DependentComplement {
        let first = set.0.column(0).to_owned();
        set.0.column_mut(1).assign(&first);
    }
    Ok(set)
}

/// Print the warning of a build that took the ranked AOs.
pub(crate) fn warn_ranked_hard(why: Option<&'static str>) {
    if let Some(why) = why {
        eprintln!("WARNING: {}", ferric_mo::boys::ranked_hard_warning(why));
    }
}

/// Smallest singular value of an atom's minimal functions in its own basis
/// (1 = represented exactly) at which [`atom_complement`] removes them.
const ATOM_MINIMAL_MIN: f64 = 1e-3;

/// For every atom, the part of its own basis orthogonal to its own minimal
/// functions, as columns in the AO basis (orthonormal within the atom), with
/// the atom of every column.
///
/// `s` is the AO overlap, `s_x` its overlap with the minimal functions and
/// `min_atom` their atoms. Only the one-centre blocks are read, so the space of
/// an atom depends on its element and basis alone. The columns inside that
/// space are arbitrary; a symmetric orthonormalization followed by a
/// diagonalization within each atom does not see the choice.
///
/// `None` when the basis of some atom does not represent its minimal functions
/// (singular value under [`ATOM_MINIMAL_MIN`]), again a property of the
/// element and basis.
pub(crate) fn atom_complement(
    ao_atom: &[usize],
    s: &Array2<f64>,
    s_x: &Array2<f64>,
    min_atom: &[usize],
) -> Result<Option<(Array2<f64>, Vec<usize>)>, FerricError> {
    let nao = ao_atom.len();
    let n_atoms = ao_atom.iter().max().map_or(0, |a| a + 1);
    let of = |atoms: &[usize], a: usize| -> Vec<usize> {
        (0..atoms.len()).filter(|&k| atoms[k] == a).collect()
    };
    let mut z = Array2::<f64>::zeros((nao, nao.saturating_sub(min_atom.len())));
    let mut parents = Vec::with_capacity(z.ncols());
    for a in 0..n_atoms {
        let (ao, mi) = (of(ao_atom, a), of(min_atom, a));
        if ao.len() < mi.len() {
            return Ok(None);
        }
        let block = s.select(Axis(0), &ao).select(Axis(1), &ao);
        let (half, _) = ferric_core::lowdin::symmetric_inverse_sqrt(&block)?;
        let m = half.dot(&s_x.select(Axis(0), &ao).select(Axis(1), &mi));
        // ascending: the complement first, then the minimal functions
        let (w, u) = eigh_dc(&m.dot(&m.t()), Uplo::Lower)?;
        let n_c = ao.len() - mi.len();
        if w[n_c..].iter().any(|x| *x < ATOM_MINIMAL_MIN.powi(2)) {
            return Ok(None);
        }
        let own = half.dot(&u.slice(s![.., ..n_c]));
        for k in 0..n_c {
            for (r, &mu) in ao.iter().enumerate() {
                z[(mu, parents.len())] = own[(r, k)];
            }
            parents.push(a);
        }
    }
    Ok(Some((z, parents)))
}

/// The dense build with its hard-virtual trace: the oracle of the local
/// build's anchor tests, and what the local build runs when the SCF dropped
/// linearly dependent functions ([`crate::vvhv_local`]).
pub(crate) fn build_vvhv_traced_dense(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    hard: HardSet,
) -> Result<(VvHv, Vec<usize>), FerricError> {
    build_vvhv_traced(mol, obs, obs_bs, rhf, f_ao, solve_spd, hard)
}

/// The orthonormal valence virtuals before their Boys localization,
/// (nao, `n_min − n_occ`): the STO-3G functions projected into the working
/// basis (`S⁻¹ S_x`), minus the span of the first `nocc_total` orbitals of
/// `c_all`, canonically orthonormalized in the overlap `s`.
///
/// `c_all` holds the retained MOs. `C Cᵀ = S⁻¹` when no function was dropped.
/// With a dropped function `S⁻¹` is (nearly) singular and reaches outside the
/// space the virtuals span, so `C Cᵀ` replaces it.
fn valence_virtual_start(
    (mol, obs, obs_bs): (&Molecule, &PreparedBasis, &BasisSet),
    c_all: &Array2<f64>,
    nocc_total: usize,
    s: &Array2<f64>,
    solve: SpdSolve,
) -> Result<ValenceSeed, FerricError> {
    let c_occ = c_all.slice(s![.., ..nocc_total]);
    let min = cross_overlap_with_minimal(mol, obs, obs_bs)?;
    // S⁻¹ S_x : projected minimal in obs AO space
    let t = if c_all.ncols() < s.nrows() {
        c_all.dot(&c_all.t().dot(&min.cross))
    } else {
        solve(s, &min.cross)?
    };
    let q_occ = c_occ.dot(&c_occ.t().dot(s));
    let tv = &t - &q_occ.dot(&t);
    let nmin = min.atom.len();
    let n_l = nmin.checked_sub(nocc_total).ok_or_else(|| {
        FerricError::General(format!(
            "lmp2_amplitude: minimal basis ({nmin}) smaller than nocc ({nocc_total})"
        ))
    })?;
    let orbitals = if n_l == 0 {
        Array2::<f64>::zeros((s.nrows(), 0))
    } else {
        canonical_orth(&tv, s, n_l)?
    };
    Ok(ValenceSeed {
        orbitals,
        s_x: min.cross,
        min_atom: min.atom,
    })
}

/// [`valence_virtual_start`], with the overlap ⟨AO | minimal⟩ it projected
/// from and the atom of every minimal function.
struct ValenceSeed {
    orbitals: Array2<f64>,
    s_x: Array2<f64>,
    min_atom: Vec<usize>,
}

/// [`build_vvhv_with`] with the hard set named. Also returns one label per hard
/// virtual, which tests compare across solvers: the AO picked at each pivot,
/// or the atom for [`HardSet::AtomComplement`].
fn build_vvhv_traced(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    solve: SpdSolve,
    hard: HardSet,
) -> Result<(VvHv, Vec<usize>), FerricError> {
    let s = overlap(obs);
    let nao = obs.nbasis();
    let space = rhf.closed_shell_space(mol, 0)?;
    let nocc_total = space.nocc_total;
    let c_occ_all = space.all_occupied().columns(rhf.mos_r()).to_owned();

    // valence virtuals: projected STO-3G minus the occupied span
    // The retained orbital space: with a dropped function its projector C Cᵀ
    // replaces S⁻¹ here and in the hard-virtual candidates.
    let c_all = retained_mos(rhf.mos_r())?;
    let nmo = c_all.ncols();
    let dropped = nmo < nao;
    let start = valence_virtual_start((mol, obs, obs_bs), &c_all, nocc_total, &s, solve)?;
    let cl = start.orbitals;
    let n_l = cl.ncols();
    let dip = dipole(obs, [0.0, 0.0, 0.0])?;
    let (c_l, maximum_unconfirmed) = if n_l > 0 {
        let boys = boys_localize_checked(&cl, &dip, LMP2_BOYS_MAX_SWEEPS)
            .map_err(|e| boys_error("valence virtuals", e))?;
        (boys.c_loc, boys.maximum_unconfirmed.is_some())
    } else {
        (Array2::<f64>::zeros((nao, 0)), false)
    };

    // hard virtuals: project occ+valence out of the hard set, Löwdin, per-atom
    // pseudo-canonicalize
    let n_h = nmo.checked_sub(nocc_total + n_l).ok_or_else(|| {
        FerricError::General(format!(
            "lmp2_amplitude: {nmo} retained orbitals do not hold the {nocc_total} occupied and \
             {n_l} valence virtual ones"
        ))
    })?;
    let mut labels = Vec::new();
    let mut hard_atom = Vec::new();
    let mut ranked_hard = None;
    let c_h = if n_h > 0 {
        let mut c_e = Array2::<f64>::zeros((nao, nocc_total + n_l));
        c_e.slice_mut(s![.., ..nocc_total]).assign(&c_occ_all);
        c_e.slice_mut(s![.., nocc_total..]).assign(&c_l);
        let fixed = if dropped {
            Err((hard != HardSet::PivotedAos).then_some(RANKED_DROPPED))
        } else {
            hard_complement(hard, &obs.ao_to_atom(), &s, &start.s_x, &start.min_atom)
        }
        .and_then(|(z, parents)| {
            let y = &z - &c_e.dot(&c_e.t().dot(&s.dot(&z)));
            let ch = orthonormal_hard_virtuals(&y, &s).map_err(|_| Some(RANKED_DEPENDENT))?;
            Ok((ch, parents))
        });
        ranked_hard = fixed.as_ref().err().copied().flatten();
        warn_ranked_hard(ranked_hard);
        let (mut ch, sel_parents) = if let Ok((ch, parents)) = fixed {
            labels.clone_from(&parents);
            (ch, parents)
        } else {
            // the projector onto the retained space without occ+valence
            let mut x = if dropped {
                c_all.dot(&c_all.t().dot(&s))
            } else {
                Array2::<f64>::eye(nao)
            };
            x -= &c_e.dot(&c_e.t().dot(&s)); // columns are the projected AOs
            let picked = pivoted_hard_set(obs, &s, &dip, &x, n_h)?;
            labels = picked.aos;
            (
                orthonormal_hard_virtuals(&picked.vectors, &s)?,
                picked.parents,
            )
        };
        // per-atom pseudo-canonicalization (block-diagonal — cannot
        // delocalize, unlike full semicanonicalization)
        // Only the ATOM-DIAGONAL blocks F^h_AA = C_{h,A}ᵀ F C_{h,A} are read
        // (the block gather below is the only use), so form F·C_h once and
        // contract each atom's columns against it: Σ_A nao·m_A² instead of
        // the full n_h × n_h product C_hᵀ (F C_h).
        let fch = f_ao.dot(&ch);
        let mut by_atom: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, &a) in sel_parents.iter().enumerate() {
            by_atom.entry(a).or_default().push(k);
        }
        hard_atom = sel_parents;
        for idx in by_atom.values() {
            let blk = ch.select(Axis(1), idx).t().dot(&fch.select(Axis(1), idx));
            let (_, u) = eigh_dc(&blk, Uplo::Lower)?;
            let cols: Vec<ndarray::Array1<f64>> =
                idx.iter().map(|&ic| ch.column(ic).to_owned()).collect();
            for (cnew, &ic) in idx.iter().enumerate() {
                let mut acc = ndarray::Array1::<f64>::zeros(nao);
                for (r, col) in cols.iter().enumerate() {
                    acc.scaled_add(u[(r, cnew)], col);
                }
                ch.column_mut(ic).assign(&acc);
            }
        }
        ch
    } else {
        Array2::<f64>::zeros((nao, 0))
    };

    let mut c_vloc = Array2::<f64>::zeros((nao, n_l + n_h));
    c_vloc.slice_mut(s![.., ..n_l]).assign(&c_l);
    c_vloc.slice_mut(s![.., n_l..]).assign(&c_h);
    let v = VvHv {
        c_vloc,
        n_valence: n_l,
        n_hard: n_h,
        maximum_unconfirmed,
        hard_atom,
        ranked_hard,
    };
    Ok((v, labels))
}

/// The hard set of [`HardSet::PivotedAos`].
struct PivotedHardSet {
    vectors: Array2<f64>,
    parents: Vec<usize>,
    aos: Vec<usize>,
}

/// Picks `n_h` columns of `x`, the AOs projected out of the occupied and
/// valence virtual space, by a pivoted Cholesky that prefers compact ones.
fn pivoted_hard_set(
    obs: &PreparedBasis,
    s: &Array2<f64>,
    dip: &[Array2<f64>; 3],
    x: &Array2<f64>,
    n_h: usize,
) -> Result<PivotedHardSet, FerricError> {
    let nao = x.nrows();
    let sx = s.dot(x);
    let mut keep_cols = Vec::new();
    for c in 0..nao {
        let nrm2 = x.column(c).dot(&sx.column(c));
        if nrm2 > 1e-8 {
            keep_cols.push((c, nrm2.sqrt()));
        }
    }
    let mut xn = Array2::<f64>::zeros((nao, keep_cols.len()));
    let mut parents = Vec::with_capacity(keep_cols.len());
    let a2a = obs.ao_to_atom();
    for (k, &(c, nrm)) in keep_cols.iter().enumerate() {
        xn.column_mut(k).assign(&(x.column(c).mapv(|v| v / nrm)));
        parents.push(a2a[c]);
    }
    // spread-weighted pivots (matches the Python rig): compact candidates
    // first, via w = 1/spread with spread = ⟨r²⟩ − |⟨r⟩|² per candidate.
    // One GEMM per moment operator (column_expectations), not four nao²
    // matvecs per candidate.
    let r2 = r2_moment(obs, [0.0; 3])?;
    let ncand = xn.ncols();
    let r2v = column_expectations(&r2, &xn);
    let dv: Vec<Vec<f64>> = dip.iter().map(|dm| column_expectations(dm, &xn)).collect();
    let w: Vec<f64> = (0..ncand)
        .map(|k| {
            let mut c2 = 0.0;
            for d in &dv {
                c2 += d[k] * d[k];
            }
            1.0 / (r2v[k] - c2).max(1e-6)
        })
        .collect();
    let wmax2 = w.iter().fold(0.0f64, |m, &x| m.max(x)).powi(2);
    let mut ov = xn.t().dot(&s.dot(&xn));
    for r in 0..ncand {
        for c in 0..ncand {
            ov[(r, c)] *= w[r] * w[c] / wmax2;
        }
    }
    let piv = pivoted_cholesky_order(&ov, n_h)?;
    let mut sel = Array2::<f64>::zeros((nao, n_h));
    let mut sel_parents = Vec::with_capacity(n_h);
    let mut aos = Vec::with_capacity(n_h);
    for (k, &p) in piv.iter().enumerate() {
        sel.column_mut(k).assign(&xn.column(p));
        sel_parents.push(parents[p]);
        aos.push(keep_cols[p].0);
    }
    Ok(PivotedHardSet {
        vectors: sel,
        parents: sel_parents,
        aos,
    })
}

/// `S⁻¹·B` for SPD `S`: ONE Cholesky factorization `S = L Lᵀ`, then two
/// multi-right-hand-side triangular solves (`L Y = B`, `Lᵀ X = Y`; LAPACK
/// trtrs → BLAS3 trsm). The version before 2026-11-06 did one BLAS2
/// forward/back pair per column of `B` (nmin of them), and the one before
/// that LU-factorized S once per column.
pub(crate) fn solve_spd(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Cholesky, Diag, SolveTriangular, UPLO};
    let l = a
        .cholesky(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("lmp2_amplitude Cholesky of S: {e}")))?;
    let y = l
        .solve_triangular(UPLO::Lower, Diag::NonUnit, b)
        .map_err(|e| FerricError::General(format!("lmp2_amplitude solve (L): {e}")))?;
    let lt = l.t().as_standard_layout().into_owned();
    lt.solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
        .map_err(|e| FerricError::General(format!("lmp2_amplitude solve (Lᵀ): {e}")))
}

/// Column-wise `diag(Aᵀ B)`: `out[k] = Σ_r a[r,k]·b[r,k]`, accumulated in row
/// order (one contiguous pass over two row-major arrays).
fn column_dots(a: &Array2<f64>, b: &Array2<f64>) -> Vec<f64> {
    assert_eq!(a.dim(), b.dim(), "column_dots: shape mismatch");
    let mut out = vec![0.0f64; a.ncols()];
    for (ra, rb) in a.rows().into_iter().zip(b.rows()) {
        for ((o, x), y) in out.iter_mut().zip(ra.iter()).zip(rb.iter()) {
            *o += x * y;
        }
    }
    out
}

/// `⟨c_k|M|c_k⟩` for every column `c_k` of `c`: ONE GEMM `M·C` and a
/// column-wise dot. Replaces per-column `c_k·(M·c_k)` matvec loops (BLAS2,
/// one nao² pass per column); the quantity is the same and only the
/// summation order differs (rounding level).
pub(crate) fn column_expectations(m: &Array2<f64>, c: &Array2<f64>) -> Vec<f64> {
    column_dots(c, &m.dot(c))
}

/// Orthonormality + span check against the canonical virtuals (the
/// construction half of the exactness anchor). Returns (dev_orth, dev_span);
/// a NaN element anywhere makes the deviation NaN (which the bar rejects).
pub fn check_vvhv(
    obs: &PreparedBasis,
    rhf: &ScfResult,
    nocc_total: usize,
    c_vloc: &Array2<f64>,
) -> (f64, f64) {
    let s = overlap(obs);
    let o = c_vloc.t().dot(&s.dot(c_vloc));
    let n = o.nrows();
    let mut dev_orth: f64 = 0.0;
    for r in 0..n {
        for c in 0..n {
            let target = if r == c { 1.0 } else { 0.0 };
            dev_orth = max_or_nan(dev_orth, (o[(r, c)] - target).abs());
        }
    }
    let c_vcan = rhf.mos_r().slice(s![.., nocc_total..]).to_owned();
    let u = c_vcan.t().dot(&s.dot(c_vloc));
    let uut = u.dot(&u.t());
    let utu = u.t().dot(&u);
    let mut dev_span: f64 = 0.0;
    for (m, dim) in [(&uut, uut.nrows()), (&utu, utu.nrows())] {
        for r in 0..dim {
            for c in 0..dim {
                let target = if r == c { 1.0 } else { 0.0 };
                dev_span = max_or_nan(dev_span, (m[(r, c)] - target).abs());
            }
        }
    }
    (dev_orth, dev_span)
}

// ---------------------------------------------------------------------------
// ragged per-pair domain-block PCG solver
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------

/// Refuse a Kohn-Sham SCF reference for local MP2 (`who` names the driver).
/// MP2 is defined on the Hartree-Fock Fock operator: the local drivers read
/// the reference's Fock matrix for the denominators and the f_oo/f_vv
/// coupling, so a KS reference would silently give MP2 with KS denominators.
/// Reads [`ScfResult::xc`], which every SCF entry point stamps (`None` =
/// Hartree-Fock; a hand-built result also says `None`).
pub fn require_hf_reference(rhf: &ScfResult, who: &str) -> Result<(), FerricError> {
    match &rhf.xc {
        None => Ok(()),
        Some(xc) => Err(FerricError::Unsupported {
            feature: format!("{who} on a Kohn-Sham reference ({xc})"),
            reason: "local MP2 takes its denominators and Fock coupling from the reference \
                     Fock matrix, which here is the Kohn-Sham one; run it on a Hartree-Fock \
                     (RHF) reference"
                .to_string(),
        }),
    }
}

/// [`amplitude_lmp2`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// `op` is the correlation operator (the system's Coulomb operator
/// unless the caller attenuates it).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn amplitude_lmp2_on(
    aux: &PreparedAux<'_>,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
) -> Result<AmplitudeLmp2Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_lmp2(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        op,
        rhf,
        cfg,
    )
}

/// Amplitude-threshold local MP2 with the VV-HV space built internally.
pub fn amplitude_lmp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
) -> Result<AmplitudeLmp2Result, FerricError> {
    require_hf_reference(rhf, "lmp2_amplitude")?;
    refuse_certificate_with_local_fit(cfg)?;
    lmp2_memory_check((mol, dfbs, rhf), cfg, LocalMp2Memory::in_core(cfg))?;
    let (vvhv, t_spaces_s, report) =
        checked_vvhv_with(mol, obs, obs_bs, rhf, "lmp2_amplitude", &cfg.virtual_space)?;
    let mut r = amplitude_lmp2_with_virtuals(mol, obs, dfbs, op, rhf, cfg, &vvhv)?;
    r.timings.t_spaces_s = t_spaces_s;
    r.virtual_space = report;
    eprintln!("lmp2_amplitude: {}", r.virtual_space.log_line(&r.timings));
    Ok(r)
}

/// The local MP2's part of the early memory check
/// ([`crate::local_memory::local_memory_check`]). In core it runs on the
/// global RI factor (with per-pair domain fits when `fit_radius_bohr` is
/// set, which form no global whitened copy); at ε = 0 the PCG holds its
/// [`crate::ragged::pcg_least_vectors`] amplitude vectors beside the full
/// pair space. At ε > 0 the ragged sets scale with the pattern and
/// the integral-direct strips with the locality maps; both are charged when
/// they exist, so the smallest tier adds nothing here except, with
/// `mask_certificate`, the certificate's pattern-independent floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalMp2Memory {
    /// The run's ε.
    pub eps: f64,
    /// The shared integral planes of the route.
    pub route: crate::local_memory::LocalRoute,
    /// The run also computes the mask certificate.
    pub mask_certificate: bool,
}

impl LocalMp2Memory {
    /// The in-core route of `cfg`.
    pub fn in_core(cfg: &AmplitudeLmp2Config) -> Self {
        use crate::local_memory::LocalRoute;
        Self {
            eps: cfg.eps,
            route: match cfg.fit_radius_bohr {
                None => LocalRoute::GlobalFactor,
                Some(_) => LocalRoute::GlobalFactorDomainFits,
            },
            mask_certificate: cfg.mask_certificate,
        }
    }

    /// The integral-direct route ([`crate::lmp2_direct`]).
    pub fn direct(eps: f64) -> Self {
        Self {
            eps,
            route: crate::local_memory::LocalRoute::OwnIntegrals,
            mask_certificate: false,
        }
    }
}

impl crate::local_memory::LocalMemoryModel for LocalMp2Memory {
    fn route(&self) -> crate::local_memory::LocalRoute {
        self.route
    }

    fn eps(&self) -> f64 {
        self.eps
    }

    fn way_out(&self, s: &crate::local_memory::LocalShapes, budget_bytes: usize) -> Option<String> {
        let without = Self {
            mask_certificate: false,
            ..*self
        };
        let need = crate::local_memory::local_memory_minimum("", &without, s);
        (self.mask_certificate && need <= budget_bytes).then(|| {
            format!(
                "mask_certificate = false lowers the need to {:.3} GB ({need} bytes), which fits.",
                need as f64 / 1e9
            )
        })
    }

    fn reserve_minimum(
        &self,
        s: &crate::local_memory::LocalShapes,
        plan: &mut ferric_core::memory::plan::MemoryPlan,
    ) -> String {
        if self.route == crate::local_memory::LocalRoute::OwnIntegrals {
            return "integral-direct strips and pair blocks (charged after the locality maps)"
                .into();
        }
        if self.eps != 0.0 {
            if self.mask_certificate {
                reserve_masked_certificate(s, plan);
            }
            return "eps-pattern PCG (charged by the solver)".into();
        }
        let pairs = s.no * (s.no + 1) / 2;
        let amplitudes = pairs.saturating_mul(s.nv * s.nv);
        plan.reserve(
            "exact PCG amplitude vectors",
            crate::ragged::pcg_least_vectors(false).saturating_mul(amplitudes),
            ferric_core::memory::plan::Lifetime::Transient,
        );
        if self.mask_certificate {
            reserve_exact_certificate(s, plan);
        }
        "exact (eps = 0) PCG".into()
    }
}

/// What the mask certificate holds at ε > 0 whatever the pattern: the whitened
/// factor, and either the naux × naux Gram matrix (some amplitude is far) or a
/// three-word entry for every amplitude (none is). The rest depends on the
/// pattern and is charged by the certificate itself.
fn reserve_masked_certificate(
    s: &crate::local_memory::LocalShapes,
    plan: &mut ferric_core::memory::plan::MemoryPlan,
) {
    let ov = s.no.saturating_mul(s.nv);
    let gram = s.naux.saturating_mul(s.naux);
    let entries = ov.saturating_mul(ov).saturating_mul(3);
    plan.reserve(
        "mask certificate (whitened RI factor, Gram matrix or entries)",
        ov.saturating_mul(s.naux).saturating_add(gram.min(entries)),
        ferric_core::memory::plan::Lifetime::Transient,
    );
}

/// The mask certificate's arrays at ε = 0, after the PCG: the whitened factor,
/// the amplitudes and one three-word entry per amplitude.
fn reserve_exact_certificate(
    s: &crate::local_memory::LocalShapes,
    plan: &mut ferric_core::memory::plan::MemoryPlan,
) {
    let ov = s.no.saturating_mul(s.nv);
    plan.reserve(
        "mask certificate (whitened RI factor, amplitudes, entries)",
        ov.saturating_mul(s.naux.saturating_add(ov.saturating_mul(4))),
        ferric_core::memory::plan::Lifetime::Transient,
    );
}

/// The early memory check of a local MP2 run on the reference `rhf`
/// ([`crate::local_memory::local_memory_check`] with `model`), before the
/// VV-HV space, the localization and any integral.
pub fn lmp2_memory_check(
    (mol, dfbs, rhf): (&Molecule, &PreparedBasis, &ScfResult),
    cfg: &AmplitudeLmp2Config,
    model: LocalMp2Memory,
) -> Result<(), FerricError> {
    use crate::local_memory::{local_memory_check, LocalShapes};
    let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), cfg.frozen_core)?;
    local_memory_check("amplitude LMP2", &model, &s, cfg.eri3_budget_bytes).map(drop)
}

/// Number of probe vectors [`probe_vvhv`] applies.
pub const VVHV_PROBE_VECTORS: usize = 4;

/// Deterministic pseudo-random `(n, k)` probe block, entries in [-1, 1)
/// (splitmix64; fixed seed, so a run is reproducible).
fn probe_block(n: usize, k: usize) -> Array2<f64> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    Array2::from_shape_simple_fn((n, k), || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    })
}

/// `√(a/b)` of two squared norms. Two zeros are vectors of length zero (a molecule without
/// virtual orbitals), which deviate from nothing: 0, where 0/0 is NaN.
fn norm_ratio(a: f64, b: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        return 0.0;
    }
    (a / b).sqrt()
}

/// Largest `‖y_k‖ / ‖z_k‖` over the columns of a probe block.
fn max_column_ratio(y: &Array2<f64>, z: &Array2<f64>) -> f64 {
    let yy = column_dots(y, y);
    let zz = column_dots(z, z);
    yy.iter()
        .zip(&zz)
        .map(|(a, b)| norm_ratio(*a, *b))
        .fold(0.0f64, max_or_nan)
}

/// Randomized form of [`check_vvhv`]: applies `O − I` (`O = Cᵀ S C`) and
/// `UᵀU − I`, `UUᵀ − I` (`U = C_canᵀ S C`) to [`VVHV_PROBE_VECTORS`] fixed
/// pseudo-random vectors and returns the largest `‖(M − I) z‖ / ‖z‖` for the
/// orthonormality and the span pair. Cost O(nao²·k) instead of the full
/// check's four O(nao²·nv) products.
///
/// It is an ESTIMATE, not a bound: for a deviation `E = M − I`,
/// `‖E z‖/‖z‖ ≈ ‖E‖_F/√n` for a random `z`, while the full check reports
/// `max|E_rs|`. A single bad element δ shows up as ≈ δ·√(2/n) (n = 435 at
/// C48: a δ = 1e-6 defect still reads ≈ 7e-8, over the 1e-8 bar), and a
/// construction error, which spoils whole columns, reads at its own size.
/// The full check stays available ([`FULL_VVHV_CHECK_ENV`], and always in
/// debug builds).
pub fn probe_vvhv(
    obs: &PreparedBasis,
    rhf: &ScfResult,
    nocc_total: usize,
    c_vloc: &Array2<f64>,
) -> (f64, f64) {
    let s = overlap(obs);
    let c_vcan = rhf.mos_r().slice(s![.., nocc_total..]).to_owned();
    let k = VVHV_PROBE_VECTORS;
    // orthonormality: Cᵀ S C z − z
    let z = probe_block(c_vloc.ncols(), k);
    let scz = s.dot(&c_vloc.dot(&z));
    let dev_orth = max_column_ratio(&(c_vloc.t().dot(&scz) - &z), &z);
    // span: Uᵀ U z − z and U Uᵀ z' − z'
    let uz = c_vcan.t().dot(&scz);
    let utuz = c_vloc.t().dot(&s.dot(&c_vcan.dot(&uz)));
    let d1 = max_column_ratio(&(utuz - &z), &z);
    let z2 = probe_block(c_vcan.ncols(), k);
    let utz2 = c_vloc.t().dot(&s.dot(&c_vcan.dot(&z2)));
    let uutz2 = c_vcan.t().dot(&s.dot(&c_vloc.dot(&utz2)));
    let d2 = max_column_ratio(&(uutz2 - &z2), &z2);
    (dev_orth, max_or_nan(d1, d2))
}

/// Env knob selecting the FULL [`check_vvhv`] inside [`checked_vvhv`]:
/// `1` = full check, `0` = randomized [`probe_vvhv`]; unset = full in debug
/// builds, probe in release. Any other value is an error.
pub const FULL_VVHV_CHECK_ENV: &str = "FERRIC_LMP2_FULL_VVHV_CHECK";

/// Parse [`FULL_VVHV_CHECK_ENV`]'s raw value (strict).
pub fn full_vvhv_check_requested(raw: Option<&str>) -> Result<bool, FerricError> {
    match raw {
        None => Ok(cfg!(debug_assertions)),
        Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(FerricError::General(format!(
            "{FULL_VVHV_CHECK_ENV}={other:?}: expected 0 or 1"
        ))),
    }
}

/// `build_vvhv` + the orthonormality/span check (under the 1e-8 bar),
/// returning the space and the wall seconds both took. `who` names the
/// driver in the error. The check is the full O(nao²·nv) [`check_vvhv`] in
/// debug builds or with [`FULL_VVHV_CHECK_ENV`]`=1`, else the O(nao²)
/// randomized [`probe_vvhv`] (the check is an anchor-type guard; it never
/// changes the space or the energy).
pub fn checked_vvhv(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    who: &str,
) -> Result<(VvHv, f64), FerricError> {
    checked_vvhv_with(
        mol,
        obs,
        obs_bs,
        rhf,
        who,
        &crate::vvhv_local::VirtualSpace::Dense,
    )
    .map(|(v, t, _)| (v, t))
}

/// [`checked_vvhv`] with the build selected by `vs`: the dense default or
/// the opt-in local build ([`crate::vvhv_local`]). Both pass the same
/// construction check under the same 1e-8 bar. Returns the space, the wall
/// seconds (build + check) and the report naming the build.
pub fn checked_vvhv_with(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    who: &str,
    vs: &crate::vvhv_local::VirtualSpace,
) -> Result<(VvHv, f64, crate::vvhv_local::VirtualSpaceReport), FerricError> {
    checked_vvhv_with_fock(mol, obs, obs_bs, rhf, rhf.fock_r(), who, vs)
}

/// [`checked_vvhv_with`] with the AO Fock matrix `f_ao` that
/// pseudo-canonicalizes the hard virtuals supplied by the caller
/// ([`build_vvhv_with_fock`], [`crate::vvhv_local::build_vvhv_local_with_fock`]):
/// the seam for a reference whose Fock operator is not `rhf.fock_r()`.
/// The construction check is the same. The virtuals come back in the order of
/// [`VvHv::sorted`], here for every local method at once.
pub fn checked_vvhv_with_fock(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    who: &str,
    vs: &crate::vvhv_local::VirtualSpace,
) -> Result<(VvHv, f64, crate::vvhv_local::VirtualSpaceReport), FerricError> {
    use crate::vvhv_local::{build_vvhv_local_with_fock, VirtualSpace, VirtualSpaceReport};
    let full = match std::env::var(FULL_VVHV_CHECK_ENV) {
        Ok(raw) => full_vvhv_check_requested(Some(&raw))?,
        Err(std::env::VarError::NotPresent) => full_vvhv_check_requested(None)?,
        Err(e) => return Err(FerricError::General(format!("{FULL_VVHV_CHECK_ENV}: {e}"))),
    };
    let t0 = std::time::Instant::now();
    let (vv, report) = match vs {
        VirtualSpace::Dense => (
            build_vvhv_with_fock(mol, obs, obs_bs, rhf, f_ao)?,
            VirtualSpaceReport::Dense,
        ),
        VirtualSpace::Local(lc) => {
            let loc = build_vvhv_local_with_fock(mol, obs, obs_bs, rhf, f_ao, lc)?;
            let report = VirtualSpaceReport::Local {
                config: lc.clone(),
                stats: loc.stats,
            };
            (loc.vv, report)
        }
    };
    let vv = vv.sorted(mol, obs)?;
    let nocc_total = (mol.nelec() as usize) / 2;
    verify_vvhv(obs, rhf, nocc_total, &vv.c_vloc, full, who)?;
    Ok((vv, t0.elapsed().as_secs_f64(), report))
}

/// The pass/fail half of [`checked_vvhv`]: the full check (`full`) or the
/// probe, against the 1e-8 bar.
pub fn verify_vvhv(
    obs: &PreparedBasis,
    rhf: &ScfResult,
    nocc_total: usize,
    c_vloc: &Array2<f64>,
    full: bool,
    who: &str,
) -> Result<(), FerricError> {
    let rhf = &*rhf.retained()?;
    let (dev_orth, dev_span, kind) = if full {
        let (o, s) = check_vvhv(obs, rhf, nocc_total, c_vloc);
        (o, s, "full")
    } else {
        let (o, s) = probe_vvhv(obs, rhf, nocc_total, c_vloc);
        (o, s, "probe")
    };
    // `!(x <= bar)` also fails a NaN deviation
    if !(dev_orth <= 1e-8 && dev_span <= 1e-8) {
        return Err(FerricError::General(format!(
            "{who}: VV-HV construction check ({kind}) failed (orth {dev_orth:.2e}, span \
             {dev_span:.2e})"
        )));
    }
    Ok(())
}

/// The assembled localized-basis problem: everything the solver consumes.
/// Public so tests can run an INDEPENDENT naive dense reference on the
/// exact same inputs (the ragged-vs-dense cross-check).
#[derive(Debug)]
pub struct LocalizedProblem {
    /// (no·nv, no·nv), row index i·nv+a — (ia|jb) in the localized basis.
    pub j_dense: Array2<f64>,
    /// Fock matrix in the localized active occupieds, `C_loccᵀ F C_locc`, (no, no).
    pub f_oo: Array2<f64>,
    /// Fock matrix in the localized virtuals, `C_vlocᵀ F C_vloc`, (nv, nv).
    pub f_vv: Arc<Array2<f64>>,
    /// Number of active (non-frozen) occupied orbitals.
    pub no: usize,
    /// Number of localized virtual orbitals.
    pub nv: usize,
    /// Boys-localized active occupied coefficients, (nao, no) — exposed so
    /// downstream methods (LinLCCD ladders) can transform additional blocks
    /// in the SAME localized basis.
    pub c_locc: Array2<f64>,
    /// Boys centroids of the active localized occupieds, (no, 3) Bohr.
    pub occ_centers: Array2<f64>,
    /// Orbital spreads σᵢ = sqrt(⟨r²⟩ − |⟨r⟩|²), Bohr.
    pub occ_spreads: Vec<f64>,
    /// The hard virtuals that share their cutoff.
    pub near: Arc<NearLevels>,
    /// What the occupied localization did.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// RAII charge against the shared memory pool for `j_dense`, held for as
    /// long as this struct is.
    ///
    /// Before the pool migration, `lmp2_amplitude.rs` had ZERO memory guards
    /// of any kind: the config's `eri3_budget_bytes` reached exactly one
    /// consumer (`eri3_mo_ov_blocked`), and `j_dense` -- an `(no·nv)²` dense
    /// matrix, the largest object on this path and the one every downstream
    /// LinLCCD / dRPA consumer iterates against -- was allocated with no
    /// check, no warning and no log line.
    ///
    /// The guard is a struct field rather than a scoped local because
    /// `j_dense` escapes into this struct and outlives its builder; a scoped
    /// guard would credit the pool back while the matrix is resident for the
    /// whole amplitude solve.
    ///
    /// Inert when no pool is installed.
    pub(crate) _charge: ferric_core::memory::pool::Reservation,
}

/// The basis-stage products (everything BEFORE any 4-index work): localized
/// coefficients, Fock blocks, centroids/spreads (the pair gate's inputs),
/// and the raw + whitening RI pieces.
#[derive(Debug, Clone)]
pub struct LocalizedBasis {
    /// Boys-localized active occupied coefficients, (nao, no).
    pub c_locc: Array2<f64>,
    /// Fock matrix in the localized active occupieds, `C_loccᵀ F C_locc`, (no, no).
    pub f_oo: Array2<f64>,
    /// Fock matrix in the localized virtuals, `C_vlocᵀ F C_vloc`, (nv, nv).
    pub f_vv: Arc<Array2<f64>>,
    /// Boys centroids of the active localized occupieds, (no, 3) Bohr.
    pub occ_centers: Array2<f64>,
    /// Orbital spreads σᵢ = sqrt(⟨r²⟩ − |⟨r⟩|²), Bohr.
    pub occ_spreads: Vec<f64>,
    /// Number of active (non-frozen) occupied orbitals.
    pub no: usize,
    /// Number of localized virtual orbitals.
    pub nv: usize,
    /// UNWHITENED (P|ia), (naux, no·nv).
    pub b_flat: Array2<f64>,
    /// 2-center metric (P|Q).
    pub v2c: Array2<f64>,
    /// Wall seconds of `localized_spaces` inside [`assemble_basis`].
    pub t_loc_s: f64,
    /// The occupied localization that produced `c_locc`.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// The hard virtuals that share their cutoff.
    pub near: Arc<NearLevels>,
}

/// Everything the correlation stage needs about the LOCALIZED spaces, with
/// no integral tensor attached — the shared front end of both the global
/// (`assemble_basis`) and integral-direct (`crate::lmp2_direct`) assemblies.
#[derive(Debug, Clone)]
pub struct LocalizedSpaces {
    /// Boys-localized active occupied coefficients, (nao, no).
    pub c_locc: Array2<f64>,
    /// Copy of the caller's VV-HV virtuals, (nao, nv).
    pub c_vloc: Array2<f64>,
    /// Fock matrix in the localized active occupieds, `C_loccᵀ F C_locc`, (no, no).
    pub f_oo: Array2<f64>,
    /// Fock matrix in the localized virtuals, `C_vlocᵀ F C_vloc`, (nv, nv).
    pub f_vv: Arc<Array2<f64>>,
    /// Boys centroids of the active localized occupieds, (no, 3) Bohr.
    pub occ_centers: Array2<f64>,
    /// Orbital spreads σᵢ = sqrt(⟨r²⟩ − |⟨r⟩|²), Bohr.
    pub occ_spreads: Vec<f64>,
    /// Dipole centroids ⟨a|r|a⟩ of the localized virtuals, (nv, 3) Bohr —
    /// the distance rule for the direct path's virtual domains.
    pub virt_centers: Array2<f64>,
    /// Number of active (non-frozen) occupied orbitals.
    pub no: usize,
    /// Number of localized virtual orbitals.
    pub nv: usize,
    /// The occupied localization that produced `c_locc`.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// The hard virtuals that share their cutoff.
    pub near: Arc<NearLevels>,
}

/// Localized-space stage shared by all assembly paths: Boys occupieds,
/// centroids/spreads, Fock blocks, virtual centroids. No RI work here.
/// Plain Boys (λ = 0); [`localized_spaces_lambda`] takes λ.
pub fn localized_spaces(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    frozen_core: usize,
    vvhv: &VvHv,
) -> Result<LocalizedSpaces, FerricError> {
    localized_spaces_with_fock(mol, obs, rhf, rhf.fock_r(), frozen_core, vvhv, 0.0)
}

/// [`localized_spaces`] with λ-Boys occupieds
/// ([`ferric_mo::boys::lambda_boys_localize_checked`]); `lambda_boys = 0.0` is
/// [`localized_spaces`] bit for bit.
pub fn localized_spaces_lambda(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    frozen_core: usize,
    vvhv: &VvHv,
    lambda_boys: impl Into<ferric_mo::boys::LambdaBoysSpec>,
) -> Result<LocalizedSpaces, FerricError> {
    let _timing = ferric_core::timing::Stage::scope("local: localize");
    localized_spaces_with_fock(mol, obs, rhf, rhf.fock_r(), frozen_core, vvhv, lambda_boys)
}

/// [`localized_spaces_lambda`] with the AO Fock matrix `f_ao` supplied by
/// the caller: it weights the λ-Boys objective and gives the localized
/// `f_oo`/`f_vv` blocks (the seam for a reference whose Fock operator is
/// not `rhf.fock_r()`). The occupied MOs still come from `rhf`.
/// [`localized_spaces_lambda`] is this with `rhf.fock_r()`.
pub fn localized_spaces_with_fock(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    frozen_core: usize,
    vvhv: &VvHv,
    lambda_boys: impl Into<ferric_mo::boys::LambdaBoysSpec>,
) -> Result<LocalizedSpaces, FerricError> {
    localized_spaces_capped(
        mol,
        obs,
        rhf,
        f_ao,
        frozen_core,
        vvhv,
        LMP2_BOYS_MAX_SWEEPS,
        lambda_boys.into(),
    )
}

/// Jacobi-sweep cap of the Boys localizations behind the amplitude LMP2
/// family (occupieds and valence virtuals).
pub(crate) const LMP2_BOYS_MAX_SWEEPS: usize = 200;

/// An unconverged Boys localization is refused (solver honesty): the
/// orbitals still span the right space, so the ε = 0 energy would be
/// unchanged, but every locality map (pair gate, aux/virtual domains, AO
/// supports, integral batches) is built from their centroids and supports,
/// so a localization stopped short silently changes the truncation.
pub(crate) fn boys_error(what: &str, e: FerricError) -> FerricError {
    FerricError::Convergence(format!("amplitude LMP2 ({what}): {e}"))
}

/// The active occupieds `c_occ` in the localization `spec` asks for, their
/// centroids, and the record of what was done.
fn localized_occupieds(
    (mol, obs): (&Molecule, &PreparedBasis),
    rhf: &ScfResult,
    c_occ: &Array2<f64>,
    (dip, f_ao): (&[Array2<f64>; 3], &Array2<f64>),
    boys_max_sweeps: usize,
    spec: &ferric_mo::boys::LambdaBoysSpec,
) -> Result<(Array2<f64>, Array2<f64>, ferric_mo::boys::LambdaBoysReport), FerricError> {
    if spec.scheme == OccupiedScheme::Boys {
        let (boys, report) = ferric_mo::boys::lambda_boys_localize_checked(
            c_occ,
            dip,
            f_ao,
            spec.lambda,
            boys_max_sweeps,
            &spec.solver,
        )
        .map_err(|e| boys_error("occupieds", e))?;
        return Ok((boys.c_loc, boys.centers, report));
    }
    if spec.lambda != 0.0 {
        return Err(FerricError::General(format!(
            "local correlation: lambda_boys = {} belongs to Boys localization; set it to 0 \
             for {}",
            spec.lambda,
            spec.scheme.name()
        )));
    }
    let sys = System {
        mol,
        obs,
        obs_bs: obs.basis_set(),
    };
    // IBO builds its atomic orbitals from the whole occupied block, frozen
    // core included
    let all = rhf
        .closed_shell_space(mol, 0)?
        .all_occupied()
        .columns(rhf.mos_r())
        .to_owned();
    let settings = Settings {
        max_sweeps: boys_max_sweeps,
        ..Settings::default()
    };
    let out = localize(&sys, spec.scheme.scheme(), c_occ, Some(&all), &settings)?;
    let report = ferric_mo::boys::LambdaBoysReport {
        localization: spec.scheme,
        ..Default::default()
    };
    Ok((out.c_loc, out.centers, report))
}

/// [`localized_spaces_lambda`] with an explicit Boys sweep cap (the test
/// hook for the non-convergence error).
#[allow(clippy::too_many_arguments)]
pub(crate) fn localized_spaces_capped(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    frozen_core: usize,
    vvhv: &VvHv,
    boys_max_sweeps: usize,
    lambda_boys: ferric_mo::boys::LambdaBoysSpec,
) -> Result<LocalizedSpaces, FerricError> {
    let settings = (boys_max_sweeps, lambda_boys);
    spaces_from(
        (mol, obs),
        (rhf, f_ao),
        (frozen_core, vvhv),
        Occupied::Localize(settings),
    )
}

/// Where the localized occupieds of [`spaces_from`] come from.
enum Occupied<'a> {
    /// Localize the reference's own, with this sweep cap and setting.
    Localize((usize, ferric_mo::boys::LambdaBoysSpec)),
    /// Take these.
    Given(&'a Array2<f64>),
}

/// [`LocalizedSpaces`] on the caller's own localized occupied orbitals
/// `c_occ`, `(nao, no)`: any orthonormal set spanning the active occupied
/// space. The pair and domain maps are built from their centroids and
/// spreads; at ε = 0 the choice changes nothing.
///
/// # Errors
/// A wrong shape, orbitals that are not orthonormal, or ones outside the
/// active occupied space.
pub fn localized_spaces_with_occupied(
    mol: &Molecule,
    obs: &PreparedBasis,
    rhf: &ScfResult,
    frozen_core: usize,
    vvhv: &VvHv,
    c_occ: &Array2<f64>,
) -> Result<LocalizedSpaces, FerricError> {
    let given = Occupied::Given(c_occ);
    spaces_from((mol, obs), (rhf, rhf.fock_r()), (frozen_core, vvhv), given)
}

/// How far given occupied orbitals may be from orthonormal and from the
/// span of the reference's active occupieds (largest element).
const GIVEN_ORBITAL_TOL: f64 = 1e-8;

fn check_given_occupieds(
    obs: &PreparedBasis,
    canonical: &Array2<f64>,
    given: &Array2<f64>,
) -> Result<(), FerricError> {
    let refuse = |why: String| {
        Err(FerricError::General(format!(
            "local correlation: the given occupied orbitals {why}"
        )))
    };
    if given.dim() != canonical.dim() {
        return refuse(format!(
            "are {:?}; expected {:?}",
            given.dim(),
            canonical.dim()
        ));
    }
    if given.iter().any(|v| !v.is_finite()) {
        return refuse("are not finite".into());
    }
    let s = overlap(obs);
    let gram = given.t().dot(&s.dot(given));
    let outside = canonical.dot(&canonical.t().dot(&s.dot(given))) - given;
    let worst = |m: &Array2<f64>| m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let not_orthonormal = worst(&(gram - Array2::<f64>::eye(given.ncols())));
    if not_orthonormal > GIVEN_ORBITAL_TOL {
        return refuse(format!(
            "are not orthonormal (off by {not_orthonormal:.1e})"
        ));
    }
    let off_span = worst(&outside);
    if off_span > GIVEN_ORBITAL_TOL {
        return refuse(format!(
            "are not in the active occupied space (off by {off_span:.1e})"
        ));
    }
    Ok(())
}

fn spaces_from(
    (mol, obs): (&Molecule, &PreparedBasis),
    (rhf, f_ao): (&ScfResult, &Array2<f64>),
    (frozen_core, vvhv): (usize, &VvHv),
    occupied: Occupied<'_>,
) -> Result<LocalizedSpaces, FerricError> {
    // The conjugate-gradient solves need a positive orbital-energy operator.
    ferric_scf::occupations::require_gap(mol, rhf, "local correlation")?;
    let active = rhf.closed_shell_space(mol, frozen_core)?.active_occupied();
    let no = active.len();
    let c_occ_can = active.columns(rhf.mos_r()).to_owned();
    let dip = dipole(obs, [0.0, 0.0, 0.0])?;
    let (c_locc, occ_centers, mut lambda_report) = match occupied {
        Occupied::Localize((sweeps, spec)) => {
            localized_occupieds((mol, obs), rhf, &c_occ_can, (&dip, f_ao), sweeps, &spec)?
        }
        Occupied::Given(c) => {
            check_given_occupieds(obs, &c_occ_can, c)?;
            let centers = ferric_integrals::oneelectron::orbital_centroids(&dip, c);
            let report = ferric_mo::boys::LambdaBoysReport {
                given_orbitals: true,
                ..Default::default()
            };
            (c.clone(), centers, report)
        }
    };
    lambda_report.maximum_unconfirmed |= vvhv.maximum_unconfirmed;
    lambda_report.ranked_hard = vvhv.ranked_hard;
    // ⟨i|r²|i⟩ and the virtual dipole centroids: one GEMM per operator
    // (column_expectations), not one nao² matvec per orbital and component
    let r2 = r2_moment(obs, [0.0; 3])?;
    let r2v = column_expectations(&r2, &c_locc);
    let occ_spreads: Vec<f64> = (0..no)
        .map(|i| {
            let c2: f64 = (0..3).map(|x| occ_centers[(i, x)].powi(2)).sum();
            (r2v[i] - c2).max(1e-10).sqrt()
        })
        .collect();
    let c_vloc = vvhv.c_vloc.clone();
    let nv = c_vloc.ncols();
    let mut virt_centers = Array2::<f64>::zeros((nv, 3));
    for (x, dm) in dip.iter().enumerate() {
        for (a, v) in column_expectations(dm, &c_vloc).into_iter().enumerate() {
            virt_centers[(a, x)] = v;
        }
    }
    let f_oo = c_locc.t().dot(&f_ao.dot(&c_locc));
    let f_vv = c_vloc.t().dot(&f_ao.dot(&c_vloc));
    let near = Arc::new(NearLevels::new(&vvhv.hard_atom, &f_vv.diag().to_vec()));
    Ok(LocalizedSpaces {
        c_locc,
        c_vloc,
        f_oo,
        f_vv: Arc::new(f_vv),
        occ_centers,
        occ_spreads,
        virt_centers,
        no,
        nv,
        lambda_boys: lambda_report,
        near,
    })
}

/// Basis stage of the assembly — no (no·nv)² object is ever formed here.
pub fn assemble_basis(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    vvhv: &VvHv,
) -> Result<LocalizedBasis, FerricError> {
    let t_loc0 = std::time::Instant::now();
    let sp = localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, vvhv, cfg.lambda_boys_spec())?;
    let t_loc_s = t_loc0.elapsed().as_secs_f64();
    assemble_basis_on_spaces((obs, dfbs), op, (&sp, vvhv), cfg.eri3_budget_bytes, t_loc_s)
}

/// The operator-dependent half of [`assemble_basis`]: the unwhitened RI
/// factor `(P|op|ia)` and the metric `(P|op|Q)` of `op` on already-built
/// [`LocalizedSpaces`]. The spaces (Boys occupieds, VV-HV virtuals, Fock
/// blocks, centroids) do not depend on the operator, so a caller that needs
/// several operators on one localization (the ranges of a range-separated
/// method) builds the spaces once and calls this per operator; each result is
/// bit-identical to [`assemble_basis`] at that operator. `t_loc_s` is the
/// localization wall time to record in the result.
pub fn assemble_basis_on_spaces(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    op: Operator,
    (sp, vvhv): (&LocalizedSpaces, &VvHv),
    eri3_budget: Option<usize>,
    t_loc_s: f64,
) -> Result<LocalizedBasis, FerricError> {
    let LocalizedSpaces {
        c_locc,
        f_oo,
        f_vv,
        occ_centers,
        occ_spreads,
        no,
        nv,
        lambda_boys,
        near,
        ..
    } = sp.clone();
    let c_vloc = &vvhv.c_vloc;
    let shapes = crate::local_memory::LocalShapes {
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
        no,
        nv,
    };
    crate::local_memory::check_basis_planes(&shapes, eri3_budget)?;
    let budget = eri3_budget_bytes(eri3_budget);
    let b3 = eri3_mo_ov_blocked(op, obs, dfbs, &c_locc, c_vloc, budget)?;
    let naux = b3.shape()[0];
    let v2c = coulomb_metric_2c(op, dfbs)?;
    let b_flat = b3
        .into_shape_with_order((naux, no * nv))
        .map_err(|e| FerricError::General(format!("lmp2_amplitude reshape: {e}")))?;
    Ok(LocalizedBasis {
        c_locc,
        f_oo,
        f_vv,
        occ_centers,
        occ_spreads,
        no,
        nv,
        b_flat,
        v2c,
        t_loc_s,
        lambda_boys,
        near,
    })
}

/// Assemble the localized-basis problem (Boys occupieds, caller's virtuals,
/// RI J via the same helpers the canonical reference uses).
pub fn assemble_localized(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    vvhv: &VvHv,
) -> Result<LocalizedProblem, FerricError> {
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, cfg, vvhv)?;
    let (no, nv) = (lb.no, lb.nv);
    // DEBIT the shared pool for `j_dense` BEFORE building it -- the point of a
    // gate is to answer "does this fit?" before the allocation, not after.
    //
    // Charged for `j_dense` alone and not for the `btilde` transient below:
    // `btilde` is (naux, no*nv), which is naux/(no*nv) times SMALLER, and it
    // dies at the end of the match arm. Charging a transient for the struct's
    // lifetime is the over-estimating-guard bug. `lb.b_flat` is charged by
    // `eri3_mo_ov_blocked`'s own path inside `assemble_basis`.
    //
    // HARD: `j_dense` is dense by construction on this path -- the ragged /
    // domain-blocked alternative is a DIFFERENT entry point
    // (`assemble_ragged_direct`), chosen by the caller, not a fallback this
    // function can take. A caller who cannot afford the dense matrix has a
    // real alternative, and refusing here with an occupancy breakdown naming
    // the plane is how they find out, rather than being OOM-killed.
    let _j_dense_charge = ferric_mo::ov_store::charge_mo_side(
        &format!("LMP2 j_dense (no={no}, nv={nv}; dense (no*nv)^2 localized ERI)"),
        no.saturating_mul(nv)
            .saturating_mul(no)
            .saturating_mul(nv)
            .saturating_mul(8),
    )?;
    let j_dense = match cfg.fit_radius_bohr {
        None => {
            let vis = metric_inverse_sqrt(&lb.v2c, op)?;
            let btilde = vis.dot(&lb.b_flat); // (naux, no*nv)
            btilde.t().dot(&btilde) // (no*nv, no*nv)
        }
        Some(r) => DomainFit::new(&lb, mol, dfbs, r).dense()?,
    };
    Ok(LocalizedProblem {
        j_dense,
        f_oo: lb.f_oo,
        f_vv: lb.f_vv,
        no,
        nv,
        c_locc: lb.c_locc,
        occ_centers: lb.occ_centers,
        occ_spreads: lb.occ_spreads,
        near: lb.near,
        lambda_boys: lb.lambda_boys,
        _charge: _j_dense_charge,
    })
}

/// The atom position (`mol`, Bohr) of every shell.
pub(crate) fn shell_points(mol: &Molecule, prep: &PreparedBasis) -> Vec<[f64; 3]> {
    let at = |&a: &usize| [mol.atoms[a].x, mol.atoms[a].y, mol.atoms[a].zpos];
    prep.shell_to_atom().iter().map(at).collect()
}

/// Position of each function's parent atom (`mol` positions), Bohr.
fn function_points(mol: &Molecule, prep: &PreparedBasis) -> Vec<[f64; 3]> {
    prep.ao_to_atom()
        .into_iter()
        .map(|ai| {
            let at = &mol.atoms[ai];
            [at.x, at.y, at.zpos]
        })
        .collect()
}

/// Per-pair domain-local same-kernel RI fit: J_ij = A_{i,D} V_DD⁻¹ A_{j,D}
/// with D = aux functions within `radius` Bohr of either pair centroid.
/// With one shared domain and the same-kernel metric the Dunlap robust
/// correction cancels identically (first-order fit error is zero by
/// construction) — the formulation the ferric domain-fitting lane validated.
struct DomainFit<'a> {
    /// (naux, no*nv), UNWHITENED (P|ia).
    b_flat: &'a Array2<f64>,
    v: &'a Array2<f64>,
    nv: usize,
    radius: f64,
    /// Per occupied: the aux functions within `radius` of its centroid.
    aux_of: Vec<IndexRuns>,
}

impl<'a> DomainFit<'a> {
    fn new(lb: &'a LocalizedBasis, mol: &Molecule, dfbs: &PreparedBasis, radius: f64) -> Self {
        let aux = function_points(mol, dfbs);
        let aux_of = rows_as_points(lb.occ_centers.view())
            .into_iter()
            .map(|c| IndexRuns::within(&aux, c, radius))
            .collect();
        Self {
            b_flat: &lb.b_flat,
            v: &lb.v2c,
            nv: lb.nv,
            radius,
            aux_of,
        }
    }

    /// One pair's fit block J_ij (nv, nv).
    fn pair(&self, i: usize, j: usize) -> Result<Array2<f64>, FerricError> {
        self.pair_with(i, j, None).map(|(g, _)| g)
    }

    /// J_ij and, from the `dressed` factor, the numerator of the occupied gate
    /// with every J in it fitted on the domain of this pair.
    fn pair_with(
        &self,
        i: usize,
        j: usize,
        dressed: Option<&DressedFactor<'_>>,
    ) -> Result<(Array2<f64>, Option<Array2<f64>>), FerricError> {
        use ndarray_linalg::InverseC;
        let dom = self.aux_of[i].union(&self.aux_of[j]);
        if dom.is_empty() {
            return Err(FerricError::General(format!(
                "lmp2_amplitude: empty aux domain for pair ({i},{j}) at radius {} Bohr",
                self.radius
            )));
        }
        // SPD same-kernel metric: Cholesky-based inverse (faster + tighter than LU)
        let vdd_inv = submatrix(self.v.view(), &dom, &dom).invc().map_err(|e| {
            FerricError::General(format!("lmp2_amplitude V_DD Cholesky inverse: {e}"))
        })?;
        let nv = self.nv;
        let rows_of = |k: usize| {
            let bk = self.b_flat.slice(s![.., k * nv..(k + 1) * nv]);
            submatrix(bk, &dom, &IndexRuns::full(nv))
        };
        let (b_i, b_j) = (rows_of(i), rows_of(j));
        let g = b_i.t().dot(&vdd_inv.dot(&b_j));
        let n = dressed.map(|d| {
            let rows = |k| submatrix(d.columns(k).view(), &dom, &IndexRuns::full(nv));
            let mut n = rows(i).t().dot(&vdd_inv.dot(&b_j));
            n += &b_i.t().dot(&vdd_inv.dot(&rows(j)));
            n
        });
        Ok((g, n))
    }

    /// Every pair's block, as the dense (no*nv, no*nv) matrix.
    fn dense(&self) -> Result<Array2<f64>, FerricError> {
        let (no, nv) = (self.aux_of.len(), self.nv);
        let mut j_dense = Array2::<f64>::zeros((no * nv, no * nv));
        for i in 0..no {
            for j in i..no {
                let blk = self.pair(i, j)?;
                for a in 0..nv {
                    for b in 0..nv {
                        j_dense[(i * nv + a, j * nv + b)] = blk[(a, b)];
                        j_dense[(j * nv + b, i * nv + a)] = blk[(a, b)];
                    }
                }
            }
        }
        Ok(j_dense)
    }
}

/// The integral-free R⁻⁶ pair gate (paper's linked gate): returns the
/// (no·no) keep mask and the count of gated UNIQUE off-diagonal pairs.
/// Symmetric by construction; diagonal pairs are never gated; ε = 0 makes
/// the gate inert (θ = 0). Extracted so every assembly path applies the
/// EXACT same rule.
pub fn pair_gate_keep(
    occ_centers: &Array2<f64>,
    occ_spreads: &[f64],
    no: usize,
    eps: f64,
    cal: f64,
) -> (Vec<bool>, usize) {
    pair_gate_keep_with(
        |i, j| {
            (0..3)
                .map(|x| (occ_centers[(i, x)] - occ_centers[(j, x)]).powi(2))
                .sum()
        },
        occ_spreads,
        no,
        eps,
        cal,
    )
}

/// [`pair_gate_keep`] with a caller-supplied SQUARED centroid distance
/// `rij2(i, j)` (Bohr²). The molecular gate passes the Euclidean distance
/// (the closure above is the exact expression the gate always used, so the
/// molecular path is byte-identical — pinned by
/// `pair_gate_keep_with_euclid_is_bitwise_pair_gate_keep`); ferric-pbc's
/// Gamma LMP2 passes the MINIMUM-IMAGE distance (a raw Cartesian distance
/// across a supercell boundary is wrong there).
pub fn pair_gate_keep_with<D>(
    rij2: D,
    occ_spreads: &[f64],
    no: usize,
    eps: f64,
    cal: f64,
) -> (Vec<bool>, usize)
where
    D: Fn(usize, usize) -> f64,
{
    let theta = 1e-2 * eps;
    let mut keep = vec![true; no * no];
    let mut n_gated = 0usize;
    for i in 0..no {
        for j in 0..no {
            if i == j {
                continue;
            }
            let rij2: f64 = rij2(i, j);
            let est = cal * (occ_spreads[i] * occ_spreads[j]).powi(3) / rij2.powi(3).max(1e-12);
            if est < theta {
                keep[i * no + j] = false;
                if i < j {
                    n_gated += 1;
                }
            }
        }
    }
    (keep, n_gated)
}

/// The linear energy form E = Σ (2 t_iajb − t_ibja) J_iajb over the
/// retained pattern — t_ibja is read from the SAME pair block at swapped
/// positions (zero outside the union domains). Exact at the converged
/// amplitudes but not stationary: its error is first order in the CG
/// residual. It was the molecular drivers' energy until perf Stage D and is
/// kept, arithmetic unchanged, as the oracle of [`hylleraas_energy`]
/// (`hylleraas_is_stationary`). ferric-pbc's Gamma LMP2 still uses it
/// (its numbers are not changed by Stage D).
pub fn linear_energy(rg: &Ragged, t: &[Array2<f64>]) -> f64 {
    swap_contract(rg, t, |p, r, c| rg.pairs[p].j_blk[(r, c)])
}

/// Σ over the retained pattern of (2 t_iajb − t_ibja)·w_iajb, with the same
/// accumulation order as the original linear energy (direct and exchange
/// sums kept apart, combined once at the end).
fn swap_contract<W>(rg: &Ragged, t: &[Array2<f64>], w: W) -> f64
where
    W: Fn(usize, usize, usize) -> f64,
{
    let mut e_dir = 0.0;
    let mut e_exx = 0.0;
    for (p, pb) in rg.pairs.iter().enumerate() {
        if !rg.owns(p) {
            continue;
        }
        let (nb, both) = (pb.db.len(), rg.weight(p));
        for (r, &a) in pb.da.iter().enumerate() {
            for (c, &b) in pb.db.iter().enumerate() {
                if !pb.pat[r * nb + c] {
                    continue;
                }
                let jv = both * w(p, r, c);
                e_dir += t[p][(r, c)] * jv;
                let sr = pb.pos_da[b];
                let sc = pb.pos_db[a];
                if sr != usize::MAX && sc != usize::MAX {
                    e_exx += t[p][(sr, sc)] * jv;
                }
            }
        }
    }
    rg.sum_over_ranks(2.0 * e_dir - e_exx)
}

/// The stationary Hylleraas energy
/// `E_H(t) = Σ (2 t_iajb − t_ibja)·(2 J_iajb + (A t)_iajb)` over the retained
/// pattern, where `A` is the pattern-projected Fock superoperator of the
/// solve (one extra matvec). With the residual R = J + A t this is
/// E_lin + Σ t̃·R, so it equals [`linear_energy`] at the solution; on a
/// swap-closed pattern (`crate::ragged::check_swap_closed`) its gradient is
/// 2(2 − S)R, so the error is second order in the residual and
/// E_H(t) − E* = ⟨(2 − S)δ, Aδ⟩ ≥ 0 (an upper bound).
///
/// `plan`: the [`PairPlan`] the solve ran through; `None` makes every virtual
/// product dense. The same operator either way.
///
/// Stationarity needs a swap-closed pattern, so this function CHECKS it
/// ([`check_swap_closed`], O(Σ|D|²) comparisons, small beside the matvec)
/// and errors instead of returning a non-stationary number.
pub fn hylleraas_energy(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    plan: Option<&PairPlan>,
    t: &[Array2<f64>],
) -> Result<f64, FerricError> {
    hylleraas_energy_and_residual(rg, f_oo, plan, t).map(|(e, _)| e)
}

/// [`hylleraas_energy`] plus the norm of the TRUE residual `‖J + A t‖` over the
/// pattern, read from the energy's own matvec (no extra one). The PCG's relres
/// is its recursive residual, which can drift from this one.
pub fn hylleraas_energy_and_residual(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    plan: Option<&PairPlan>,
    t: &[Array2<f64>],
) -> Result<(f64, f64), FerricError> {
    check_swap_closed(rg).map_err(|e| {
        FerricError::General(format!(
            "hylleraas_energy: amplitude pattern is not swap-closed ({e}); the Hylleraas \
             energy would not be stationary"
        ))
    })?;
    let sparse = plan.map_or(&[][..], PairPlan::fvv_sparse);
    let at = PairProduct::new(rg, f_oo, sparse, Parity::Even)?.apply(t, &mut 0);
    let energy = swap_contract(rg, t, |p, r, c| {
        2.0 * rg.pairs[p].j_blk[(r, c)] + at[p][(r, c)]
    });
    let r2: f64 = rg
        .pairs
        .iter()
        .zip(&at)
        .enumerate()
        .map(|(p, (pb, a))| {
            pb.j_blk
                .iter()
                .zip(a.iter())
                .zip(&pb.pat)
                .filter(|&(_, &k)| k)
                .map(|((j, av), _)| (j + av) * (j + av))
                .sum::<f64>()
                * rg.weight(p)
        })
        .sum();
    Ok((energy, rg.sum_over_ranks(r2).sqrt()))
}

/// `‖P J‖`: the 2-norm of the pattern-projected right-hand side over every
/// block — the `bnorm` the PCG's `relres` is relative to.
pub fn pattern_rhs_norm(rg: &Ragged) -> f64 {
    // a hollow block's empty `j_blk` adds nothing
    let local = rg
        .pairs
        .iter()
        .enumerate()
        .map(|(p, pb)| {
            pb.j_blk
                .iter()
                .zip(&pb.pat)
                .filter(|&(_, &k)| k)
                .map(|(j, _)| j * j)
                .sum::<f64>()
                * rg.weight(p)
        })
        .sum::<f64>();
    rg.sum_over_ranks(local).sqrt()
}

/// A rigorous lower bound on λ_min of the pattern-projected PCG operator
/// `A`: `2·(ε_LUMO − ε_HOMO)` from the eigenvalues of the localized-space
/// Fock blocks (`f_vv` spans the whole virtual space, `f_oo` the active
/// occupieds). The unprojected operator's eigenvalues are ε_a + ε_b − ε_i −
/// ε_j ≥ 2(ε_LUMO − ε_HOMO), and the pattern/domain projection is a
/// compression, so by Cauchy interlacing its λ_min is no smaller. (The CG
/// Lanczos Ritz values are NOT used: the smallest Ritz value is an UPPER
/// bound on λ_min, and of the preconditioned operator.) NaN if not positive.
///
/// Only the two extreme eigenvalues are read, so the spectra come from an
/// eigenvalues-only solve (LAPACK `dsyevd` with `jobz = 'N'`:
/// tridiagonalization + root-free QR, no eigenvector accumulation) — the same
/// eigenvalues as the former full `eigh` to rounding. An iterative (Lanczos/LOBPCG) λ_min was
/// rejected: its Ritz value is an UPPER bound on the smallest eigenvalue,
/// which would void this function's rigor.
pub fn operator_lambda_min_lower_bound(
    f_oo: &Array2<f64>,
    f_vv: &Array2<f64>,
) -> Result<f64, FerricError> {
    let eo = eigvalsh_dc(f_oo, Uplo::Lower)?;
    let ev = eigvalsh_dc(f_vv, Uplo::Lower)?;
    let (Some(&homo), Some(&lumo)) = (eo.last(), ev.first()) else {
        return Ok(f64::NAN);
    };
    let lb = 2.0 * (lumo - homo);
    Ok(if lb > 0.0 { lb } else { f64::NAN })
}

/// A-priori bound on the Hylleraas energy's solver error at the achieved
/// residual: `E_H(t) − E* = ⟨(2 − S)A⁻¹R, R⟩ ≤ 3·‖R‖²/λ_min(A)`, with the
/// swap `S` (eigenvalues ±1, so ‖2 − S‖ = 3) commuting with `A`, and
/// ‖R‖ = relres·‖PJ‖. Hence `3·‖PJ‖²·relres²/λ_min`, with λ_min from
/// [`operator_lambda_min_lower_bound`]. Holds for the recursive CG residual
/// the solve reports (to rounding).
pub fn cg_energy_error_bound(rhs_norm: f64, relres: f64, lambda_min: f64) -> f64 {
    3.0 * (rhs_norm * relres).powi(2) / lambda_min
}

/// The tolerance to continue to when the bound at `relres` exceeds `target_ha`:
/// the residual that puts the bound at a quarter of the target, capped at
/// `floor`. `None` when the bound already holds, or when the residual is
/// already at the floor (the target is then unreachable; the caller reports it).
pub fn tightened_cg_rtol(
    relres: f64,
    rhs_norm: f64,
    lambda_min: f64,
    floor: f64,
    target_ha: f64,
) -> Option<f64> {
    if cg_energy_error_bound(rhs_norm, relres, lambda_min) <= target_ha {
        return None;
    }
    let next = rtol_for_energy_target(rhs_norm, lambda_min, target_ha).max(floor);
    (relres >= next).then_some(next)
}

/// The relative residual at which [`cg_energy_error_bound`] is a quarter of
/// `target_ha`: `0.5·√(target·λ_min/3)/‖PJ‖` (residual safety factor 0.5).
/// `+∞` when `‖PJ‖ = 0`.
pub fn rtol_for_energy_target(rhs_norm: f64, lambda_min: f64, target_ha: f64) -> f64 {
    CG_TIGHTEN_SAFETY * (target_ha * lambda_min / 3.0).sqrt() / rhs_norm
}

/// What [`solve_under_rtol_policy`] returns; its PCG always converged.
pub struct PolicySolve {
    /// The converged PCG solve with the plan it ran through.
    pub budgeted: BudgetedSolve,
    /// Which tolerance the solve ran to, and whether the bound met its target.
    pub outcome: CgRtolOutcome,
    /// The stationary energy of the final amplitudes.
    pub e_hylleraas: f64,
    /// `‖J + A t‖ / ‖PJ‖` from the energy's matvec (0 when `‖PJ‖` is 0).
    pub true_relres: f64,
    /// [`cg_energy_error_bound`] at `true_relres` (NaN with no positive gap).
    pub bound: f64,
}

/// The budgeted ragged solve under a tolerance policy, its energy, and the
/// bound at the final TRUE residual. Tightening is steered by the PCG's
/// recursive residual (a stop costs no matvec) and continues the same Krylov
/// sequence, so its result is bitwise a straight solve at the final tolerance.
/// The target verdict uses the true residual. If that misses where the
/// recursive one passed, the run is reported as not meeting the target and is
/// not iterated further: the two differ only once the recursion has drifted,
/// and more steps of the same recursion would not reduce the true residual.
/// The same holds at the floor: a target that needs more than the floor is
/// reported through `target_met`, not as an error.
///
/// Running out of iterations is an error whichever tolerance was being sought:
/// the first one, or a tighter one the bound asked for. The message of the
/// second names the residual, the tolerance, the iterations, the bound and the
/// remedy.
pub fn solve_under_rtol_policy(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    f_vv: &Array2<f64>,
    policy: CgRtolPolicy,
    max_iter: usize,
    budget_bytes: usize,
    fvv_rho_star: f64,
) -> Result<PolicySolve, FerricError> {
    let lambda_min = operator_lambda_min_lower_bound(f_oo, f_vv)?;
    let rhs_norm = pattern_rhs_norm(rg);
    let (start, source, governing) = match policy {
        CgRtolPolicy::Explicit(x) => (x, CgRtolSource::Explicit, None),
        CgRtolPolicy::Adaptive { floor, .. } | CgRtolPolicy::EnergyBound { floor, .. }
            if lambda_min.is_nan() =>
        {
            (floor, CgRtolSource::StrictNoGap, None)
        }
        CgRtolPolicy::EnergyBound {
            target_ha,
            floor,
            ceiling,
        } => (
            rtol_for_energy_target(rhs_norm, lambda_min, target_ha).clamp(floor, ceiling),
            CgRtolSource::EnergyBound,
            Some((floor, target_ha)),
        ),
        CgRtolPolicy::Adaptive {
            start,
            floor,
            target_ha,
        } => (start, CgRtolSource::Strict, Some((floor, target_ha))),
    };
    let (mut rtol_used, mut tightened) = (start, false);
    let b = solve_ragged_stored_steered(
        rg,
        f_oo,
        start,
        max_iter,
        budget_bytes,
        fvv_rho_star,
        |relres| {
            let (floor, target_ha) = governing?;
            let next = tightened_cg_rtol(relres, rhs_norm, lambda_min, floor, target_ha)?;
            rtol_used = next;
            tightened = true;
            Some(next)
        },
    )?;
    let (e_hylleraas, r_true) = hylleraas_energy_and_residual(rg, f_oo, b.plan(), &b.solve.t)?;
    let true_relres = if rhs_norm > 0.0 {
        r_true / rhs_norm
    } else {
        0.0
    };
    let bound = cg_energy_error_bound(rhs_norm, true_relres, lambda_min);
    let outcome = CgRtolOutcome {
        source,
        rtol_used,
        tightened,
        target_ha: governing.map(|(_, t)| t),
        target_met: governing.map(|(_, t)| bound <= t),
    };
    if !b.solve.converged {
        return Err(FerricError::General(unconverged_message(
            b.solve.relres,
            b.solve.iterations,
            &outcome,
            true_relres,
            bound,
        )));
    }
    Ok(PolicySolve {
        budgeted: b,
        outcome,
        e_hylleraas,
        true_relres,
        bound,
    })
}

/// Why a PCG that ran out of iterations failed the solve.
fn unconverged_message(
    relres: f64,
    iterations: usize,
    o: &CgRtolOutcome,
    true_relres: f64,
    bound: f64,
) -> String {
    if !o.tightened {
        return format!(
            "ragged CG failed to converge (relres {relres:.2e} after {iterations} iters)"
        );
    }
    // Tightening aims below the target, so the iterations can run out after the
    // bound has already met it.
    let target = o.target_ha.unwrap_or(f64::NAN);
    let bound_state = if bound <= target {
        format!(
            "the solver-error bound {bound:.2e} Ha meets the {target:.0e} Ha target, but the \
             tightened tolerance was not reached"
        )
    } else {
        format!("the solver-error bound is still {bound:.2e} Ha against the {target:.0e} Ha target")
    };
    format!(
        "ragged CG ran out of iterations while tightening: relres {relres:.2e} (true \
         {true_relres:.2e}) after {iterations} iters, seeking cg_rtol {:.2e}; {bound_state}. \
         Raise AmplitudeLmp2Config::cg_max_iter, or set an explicit \
         AmplitudeLmp2Config::cg_rtol to accept the looser tolerance",
        o.rtol_used,
    )
}

/// `fvv_sparse_rho` must be a finite ρ* ≥ 0 (a density threshold): NaN or a
/// negative value is a configuration error, not a silent "all dense".
pub fn validate_fvv_sparse_rho(rho: f64) -> Result<(), FerricError> {
    if rho.is_nan() || rho < 0.0 {
        return Err(FerricError::General(format!(
            "fvv_sparse_rho must be >= 0 (a pattern-density threshold), got {rho}"
        )));
    }
    Ok(())
}

/// Direct (never-dense) ragged assembly shared by the amplitude-threshold
/// family: integral-free pair gate BEFORE any GEMM/fit, per-unique-pair
/// whitened Gram GEMMs over exact-Schwarz candidate subsets (or per-pair
/// domain-local fits), one block for both orders of a pair, rayon-parallel
/// with deterministic (i, j)-ordered collection. `scale` multiplies every
/// block (dRPA uses 2.0 for B = 2(ia|jb)); the Eq-8 threshold and the
/// Schwarz bound both act on the SCALED integrals, so eps means the same
/// thing to every consumer. Returns (ragged blocks, gated unique pairs).
#[allow(clippy::too_many_arguments)]
pub fn assemble_ragged_direct(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    op: Operator,
    lb: &LocalizedBasis,
    eps: impl Into<Cutoff>,
    scale: f64,
    pair_gate_cal: Option<f64>,
    fit_radius_bohr: Option<f64>,
) -> Result<(Ragged, usize), FerricError> {
    assemble_ragged_direct_aux(
        mol,
        dfbs,
        op,
        lb,
        eps,
        scale,
        pair_gate_cal,
        fit_radius_bohr,
        None,
        None,
    )
    .map(|(rg, g, _, _)| (rg, g))
}

/// What bounds the integrals and the gates of a pair in the in-core assembly, as
/// `no × nv` rows with the largest element of each.
struct CandidateBounds {
    /// The Schwarz factors `√scale ‖B̃_ia‖`; `None` without a whitened factor.
    q: Option<(Vec<f64>, Vec<f64>)>,
    /// The weights of [`crate::ragged::fock_bound_keeps`]; `None` without the Fock
    /// screen or a valid bound.
    fock_w: Option<(Vec<f64>, Vec<f64>)>,
    /// The same for [`crate::ragged::occupied_bound_keeps`].
    occ_w: Option<(Vec<f64>, Vec<f64>)>,
    nv: usize,
    eps: f64,
    /// The Fock screen's κ, only at ε > 0.
    fock_kappa: Option<f64>,
}

impl CandidateBounds {
    /// The bounds of the averaged gates of `near`. The Fock one is a sum of
    /// products, and the average of a sum is at most the sum of the averages.
    fn new(
        btilde: Option<ArrayView2<'_, f64>>,
        dressed: Option<&DressedFactor<'_>>,
        (f_vv, fo, fv): (&Array2<f64>, &[f64], &[f64]),
        near: &NearLevels,
        (eps, scale): (f64, f64),
        fock_kappa: Option<f64>,
    ) -> Self {
        let (no, nv) = (fo.len(), fv.len());
        // Schwarz on the SCALED integrals: |scale·J| <= (√s·q)_ia (√s·q)_jb
        let sq = scale.sqrt();
        let q: Option<Vec<f64>> = btilde.map(|bt| {
            let norm = |c: ndarray::ArrayView1<'_, f64>| sq * c.dot(&c).sqrt();
            bt.columns().into_iter().map(norm).collect()
        });
        // Fock-aware bound (only with the screen on): the plain Schwarz
        // pre-filter is a bound on the Eq-8 mask only.
        let fock_w = q
            .as_ref()
            .filter(|_| fock_kappa.is_some())
            .and_then(|q| crate::ragged::fock_bound_weights(q, no, f_vv, fo, fv))
            .map(|(w, _)| w);
        let occ_w = dressed.filter(|_| q.is_some()).and_then(|d| {
            let q: Vec<f64> = d.norms().iter().map(|x| sq * x).collect();
            crate::ragged::occupied_bound_weights(&q, fo, fv)
        });
        let averaged = |x: Vec<f64>| {
            let x = near.bound(&x, nv);
            let most = row_max(&x, (no, nv));
            (x, most)
        };
        Self {
            q: q.map(averaged),
            fock_w: fock_w.map(averaged),
            occ_w: occ_w.map(averaged),
            nv,
            eps,
            fock_kappa,
        }
    }

    /// Candidate virtuals of pair (i, j). With the Fock screen off: the plain
    /// Eq-8 Schwarz pre-filter `q_ia·max_b q_jb ≥ ε` (either orientation). With it
    /// on: the bound of the Fock gate or that of the occupied gate. No Schwarz
    /// factors, ε = 0, or the screen on with no valid bound: every virtual.
    fn candidates(&self, i: usize, j: usize) -> Vec<usize> {
        let (nv, eps) = (self.nv, self.eps);
        match (&self.q, eps > 0.0, self.fock_kappa, &self.fock_w) {
            (Some((qv, qmax)), true, None, _) => (0..nv)
                .filter(|&a| qv[i * nv + a] * qmax[j] >= eps || qv[j * nv + a] * qmax[i] >= eps)
                .collect(),
            (Some(q), true, Some(kappa), Some(w)) => (0..nv)
                .filter(|&a| self.screened_gate_keeps(q, w, (i, j, a), kappa))
                .collect(),
            _ => (0..nv).collect(),
        }
    }

    /// Whether the Fock gate or the occupied gate of pair (i, j) can reach ε with
    /// the virtual `a`.
    fn screened_gate_keeps(
        &self,
        (qv, qmax): &(Vec<f64>, Vec<f64>),
        (w, wmax): &(Vec<f64>, Vec<f64>),
        (i, j, a): (usize, usize, usize),
        kappa: f64,
    ) -> bool {
        let (nv, eps) = (self.nv, self.eps);
        crate::ragged::fock_bound_keeps(qv, qmax, w, wmax, nv, i, j, a, eps, kappa)
            || self.occ_w.as_ref().is_some_and(|(u, umax)| {
                let (q, u) = (
                    (qv.as_slice(), qmax.as_slice()),
                    (u.as_slice(), umax.as_slice()),
                );
                crate::ragged::occupied_bound_keeps(q, u, nv, (i, j, a), (eps, kappa))
            })
    }
}

/// `B̃ = M B` for the metric factor `M` (`MᵀM = V⁻¹`) that
/// [`metric_inverse_sqrt`] picks for `op`: for the Cholesky operators by one
/// triangular solve ([`ferric_mo::metric::cholesky_whiten`], no explicit `L⁻¹`
/// and half the flops of the GEMM), else the symmetric eigh factor (erf).
pub fn whiten_b(
    v2c: &Array2<f64>,
    b: &Array2<f64>,
    op: Operator,
) -> Result<Array2<f64>, FerricError> {
    whiten_owned(v2c, b.into(), op)
}

/// [`whiten_b`] of a factor that need not outlive it: an owned one is
/// overwritten by the triangular solve instead of copied.
pub(crate) fn whiten_owned(
    v2c: &Array2<f64>,
    b: ndarray::CowArray<'_, f64, ndarray::Ix2>,
    op: Operator,
) -> Result<Array2<f64>, FerricError> {
    use ferric_integrals::operator::OperatorKind;
    match op.kind {
        OperatorKind::ErfCoulomb | OperatorKind::Terf => Ok(metric_inverse_sqrt(v2c, op)?.dot(&b)),
        _ => ferric_mo::metric::cholesky_whiten(v2c, b.into_owned()),
    }
}

/// The mask inputs shared by every pair of [`assemble_ragged_direct_aux`].
struct PairMaskCtx<'a> {
    f_vv: &'a Array2<f64>,
    fo: &'a [f64],
    fv: &'a [f64],
    cut: Cutoff,
    near: &'a NearLevels,
    /// The Fock screen's κ, only at ε > 0.
    fock_kappa: Option<f64>,
    fock_screen: Option<f64>,
    scale: f64,
}

/// Where one pair's integrals come from.
pub(crate) enum PairGram<'a> {
    /// The scaled square `scale·(B̃_iᵀB̃_j)[a, b]` over every virtual.
    Square(ArrayView2<'a, f64>),
    /// The unscaled whitened factor columns `B̃_i`, `B̃_j` (rows = the aux
    /// functions used); the products are formed on the candidate subset.
    Factors(ArrayView2<'a, f64>, ArrayView2<'a, f64>),
}

impl PairGram<'_> {
    /// The scaled block on `cand × cand`.
    pub(crate) fn on_candidates(&self, cand: &[usize], scale: f64) -> Array2<f64> {
        match self {
            PairGram::Square(g) => g.select(Axis(0), cand).select(Axis(1), cand),
            PairGram::Factors(bi, bj) => scaled_tdot(
                bi.select(Axis(1), cand).view(),
                bj.select(Axis(1), cand).view(),
                scale,
            ),
        }
    }
}

/// `scale · aᵀ b`.
fn scaled_tdot(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, scale: f64) -> Array2<f64> {
    let mut g = a.t().dot(&b);
    if scale != 1.0 {
        g.mapv_inplace(|x| scale * x);
    }
    g
}

/// The site of a [`DressedFactor`] that is not held, in the record of choices.
pub(crate) const DRESSED_FACTOR_SITE: &str = "occupied-gate-factor";

/// The factor columns dressed with the occupied Fock couplings,
///
/// `U_i = Σ_{k ≠ i} F_ik B_k`,
///
/// so that the numerator of the occupied gate
/// ([`crate::ragged::occupied_couplings`]) is `U_iᵀ B_j + B_iᵀ U_j` in the
/// metric of `B`. All of them are held when the memory pool grants their bytes
/// (as many as `B`); otherwise each is formed when it is read, by the same sums
/// in the same order, so the values do not depend on the memory.
pub(crate) struct DressedFactor<'a> {
    b: ArrayView2<'a, f64>,
    f_oo: &'a Array2<f64>,
    nv: usize,
    held: Option<(Array2<f64>, ferric_core::memory::pool::Reservation)>,
}

impl<'a> DressedFactor<'a> {
    /// From the factor `b` `(rows, no·nv)`.
    pub(crate) fn new(b: ArrayView2<'a, f64>, f_oo: &'a Array2<f64>) -> Self {
        use rayon::prelude::*;
        let nv = b.ncols() / f_oo.nrows().max(1);
        let charge = ferric_mo::ov_store::charge_mo_side(
            "local MP2 factor dressed with the occupied Fock couplings",
            8 * b.len(),
        );
        let mut out = Self {
            b,
            f_oo,
            nv,
            held: None,
        };
        match charge {
            Ok(charge) => {
                let mut u = Array2::<f64>::zeros(b.dim());
                u.axis_chunks_iter_mut(Axis(1), nv.max(1))
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(i, u_i)| out.form(i, u_i));
                out.held = Some((u, charge));
            }
            Err(_) => {
                let what = format!(
                    "the memory left does not hold the second three-index factor of the occupied \
                     gate ({:.3} GB); its columns are formed for each pair that reads them (same \
                     bits, more time)",
                    8.0 * b.len() as f64 / 1e9
                );
                eprintln!("local MP2: {what}");
                let budget = ferric_core::memory::resolve_numeric_budget(None);
                ferric_core::memory::choices::record(DRESSED_FACTOR_SITE, what, budget);
            }
        }
        out
    }

    /// `U_i` into the zeroed `out`.
    fn form(&self, i: usize, mut out: ndarray::ArrayViewMut2<'_, f64>) {
        let nv = self.nv;
        for (mut u, b) in out.rows_mut().into_iter().zip(self.b.rows()) {
            for k in (0..self.f_oo.nrows()).filter(|&k| k != i) {
                u.scaled_add(self.f_oo[(i, k)], &b.slice(s![k * nv..(k + 1) * nv]));
            }
        }
    }

    /// `U_i`, `(rows, nv)`.
    pub(crate) fn columns(&self, i: usize) -> ndarray::CowArray<'_, f64, ndarray::Ix2> {
        match &self.held {
            Some((u, _)) => u.slice(s![.., i * self.nv..(i + 1) * self.nv]).into(),
            None => {
                let mut u = Array2::<f64>::zeros((self.b.nrows(), self.nv));
                self.form(i, u.view_mut());
                u.into()
            }
        }
    }

    /// The largest `|U_P,ia|` over the virtuals, `(P, i)`, as [`aux_row_max`].
    fn row_max(&self) -> Array2<f64> {
        let mut most = Array2::zeros((self.b.nrows(), self.f_oo.nrows()));
        for (i, mut of_i) in most.columns_mut().into_iter().enumerate() {
            for (x, row) in of_i.iter_mut().zip(self.columns(i).rows()) {
                *x = row.iter().fold(0.0f64, |m, u| m.max(u.abs()));
            }
        }
        most
    }

    /// `‖U_i[:, a]‖` as `no × nv`, row-major.
    fn norms(&self) -> Vec<f64> {
        let of = |i| {
            let u = self.columns(i);
            let norm = |c: ndarray::ArrayView1<'_, f64>| c.dot(&c).sqrt();
            u.columns().into_iter().map(norm).collect::<Vec<_>>()
        };
        (0..self.f_oo.nrows()).flat_map(of).collect()
    }
}

/// `scale · (U_iᵀ B_j + B_iᵀ U_j)` over the virtuals `cand`.
fn occupied_numerator(
    (b_i, u_i): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
    (b_j, u_j): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
    cand: &[usize],
    scale: f64,
) -> Array2<f64> {
    let on = |x: ArrayView2<'_, f64>| x.select(Axis(1), cand);
    let mut n = scaled_tdot(on(u_i).view(), on(b_j).view(), scale);
    n += &scaled_tdot(on(b_i).view(), on(u_j).view(), scale);
    n
}

/// The block of the pair (i, j) on the candidate virtuals `cand` (non-empty).
/// Every candidate: the square and the gate over it. A proper subset under
/// the Fock screen: `g[cand, :]` and `g[:, cand]`, the dressed gate with its
/// Fock sums over every virtual ([`crate::ragged::fock_dressed_gate_rect`]),
/// and the kept values from `g[cand, cand]`. A proper subset without it:
/// `g[cand, cand]` and the plain Eq-8 mask. `occupied` is the numerator of the
/// occupied gate on `cand × cand`; its sums run over every occupied.
fn pair_blocks_of(
    (i, j): (usize, usize),
    cand: &[usize],
    gram: PairGram<'_>,
    occupied: Option<Array2<f64>>,
    c: &PairMaskCtx<'_>,
) -> Vec<PairBlock> {
    let nv = c.fv.len();
    let (nc, sc) = (cand.len(), c.scale);
    if nc == nv {
        let g = match gram {
            PairGram::Square(g) => g.to_owned(),
            PairGram::Factors(bi, bj) => scaled_tdot(bi, bj, sc),
        };
        return pair_blocks_screened(
            i,
            j,
            &g,
            cand,
            nv,
            c.f_vv,
            c.fo,
            c.fv,
            c.cut,
            c.fock_screen,
            c.near,
            occupied,
        );
    }
    if let Some(kappa) = c.fock_kappa {
        return screened_subset_blocks((i, j), cand, gram, occupied, kappa, c);
    }
    let g = gram.on_candidates(cand, sc);
    pair_blocks_screened(
        i,
        j,
        &g,
        cand,
        nv,
        c.f_vv,
        c.fo,
        c.fv,
        c.cut,
        c.fock_screen,
        c.near,
        occupied,
    )
}

/// [`pair_blocks_of`] on a proper subset of the virtuals under the Fock screen
/// with `kappa`.
fn screened_subset_blocks(
    (i, j): (usize, usize),
    cand: &[usize],
    gram: PairGram<'_>,
    occupied: Option<Array2<f64>>,
    kappa: f64,
    c: &PairMaskCtx<'_>,
) -> Vec<PairBlock> {
    let (g_cf, g_fc) = match gram {
        PairGram::Square(g) => (g.select(Axis(0), cand), g.select(Axis(1), cand)),
        PairGram::Factors(bi, bj) => (
            scaled_tdot(bi.select(Axis(1), cand).view(), bj, c.scale),
            scaled_tdot(bi, bj.select(Axis(1), cand).view(), c.scale),
        ),
    };
    let g = g_cf.select(Axis(1), cand);
    let e_occ = (c.fo[i], c.fo[j]);
    let mut dressed = vec![crate::ragged::fock_dressed_rect(
        (&g_cf, &g_fc),
        cand,
        c.f_vv,
        e_occ,
        c.fv,
        kappa,
    )];
    dressed.extend(occupied.map(|n| occupied_gate(n, cand, e_occ, c.fv, kappa)));
    let (e, cut) = ((c.fo, c.fv), (c.cut, c.near));
    pair_blocks_gated((i, j), &g, &g, &dressed, cand, e, cut)
}

/// Partners of one occupied whose square Gram blocks are formed in one
/// wide product (`nv × width·nv`): at most 32 partners (task balance) and
/// ~32 MB. A function of `nv` only, so the task list never depends on the
/// thread count.
pub fn gram_partner_block(nv: usize) -> usize {
    const WIDE_GRAM_BYTES: usize = 32 << 20;
    (WIDE_GRAM_BYTES / (8 * nv * nv).max(1)).clamp(1, 32)
}

/// The tasks of [`with_pair_grams`]: `unique` (sorted by `i`) cut into runs of
/// one occupied `i` and at most [`gram_partner_block`] partners. A function of
/// the problem only.
pub(crate) fn gram_tasks(unique: &[(usize, usize)], nv: usize) -> Vec<&[(usize, usize)]> {
    let mut tasks = Vec::new();
    let mut start = 0;
    while start < unique.len() {
        let i = unique[start].0;
        let len = unique[start..].iter().take_while(|p| p.0 == i).count();
        tasks.extend(unique[start..start + len].chunks(gram_partner_block(nv)));
        start += len;
    }
    tasks
}

/// `f` of every task of [`gram_tasks`], in order, with the charge of what it
/// made (`bytes` of each result). A worker holds the columns of its task's
/// partners in a factor of `rows` rows and `squares` products over all virtuals;
/// as many run as the memory left holds beside the results, each with its own
/// charge. `most_made` bounds the bytes of a task's results before it runs. How
/// many run changes no bit: a task does not see the others.
pub(crate) fn gram_tiles<'t, T: Send>(
    tasks: &[&'t [(usize, usize)]],
    shape: (usize, usize, usize),
    (bytes, most_made): (
        impl Fn(&T) -> usize + Sync,
        impl Fn(&[(usize, usize)]) -> usize + Sync,
    ),
    f: impl Fn(&'t [(usize, usize)]) -> Vec<T> + Sync + Send,
) -> Vec<(Vec<T>, Reservation)> {
    use rayon::prelude::*;
    let free = WorkerWidth::beside_live(0, 0, None).budget_bytes;
    let most_made: Vec<usize> = tasks.par_iter().map(|t| most_made(t)).collect();
    gram_tiles_within(free, (tasks, most_made.as_slice()), shape, bytes, f)
}

/// [`gram_tiles`] with `free` bytes for the results and the workers, in rounds of
/// [`gram_round`]: what a round made is taken off `free` at its true size.
fn gram_tiles_within<'t, T: Send>(
    free: usize,
    (tasks, most_made): (&[&'t [(usize, usize)]], &[usize]),
    (nv, rows, squares): (usize, usize, usize),
    bytes: impl Fn(&T) -> usize + Sync,
    f: impl Fn(&'t [(usize, usize)]) -> Vec<T> + Sync + Send,
) -> Vec<(Vec<T>, Reservation)> {
    const WHAT: &str = "wide products of the pair integrals";
    let scratch = |blk: &[(usize, usize)]| 8 * blk.len() * nv * (rows + squares * nv);
    let most = tasks.iter().map(|t| scratch(t)).max().unwrap_or(0);
    let held = |made: &Vec<T>| made.iter().map(&bytes).sum::<usize>();
    let mut left = free;
    let mut out: Vec<(Vec<T>, Reservation)> = Vec::with_capacity(tasks.len());
    while out.len() < tasks.len() {
        let done = out.len();
        let (n, width) = gram_round(&most_made[done..], most, left);
        let mut round: Vec<Option<(Vec<T>, Reservation)>> = (0..n).map(|_| None).collect();
        let jobs = tasks[done..done + n].iter().zip(&mut round).collect();
        width.for_each_tile(WHAT, jobs, |(blk, out)| {
            let _worker = try_reserve_global(WHAT, scratch(blk));
            let made = f(blk);
            let charge = count_global("pair blocks", held(&made));
            *out = Some((made, charge));
        });
        out.extend(round.into_iter().map(|o| o.expect("every task ran")));
        let made: usize = out[done..].iter().map(|(made, _)| held(made)).sum();
        left = left.saturating_sub(made);
    }
    out
}

/// How many of the next tasks run before the memory is counted again, and at what
/// width: the results of a round take at most half of the `left` bytes by their
/// bound `most_made`, the workers the rest. At least one task and one worker.
fn gram_round(most_made: &[usize], per_worker: usize, left: usize) -> (usize, WorkerWidth) {
    let (mut n, mut held) = (0, 0usize);
    for &m in most_made {
        let with = held.saturating_add(m);
        if n > 0 && with > left / 2 {
            break;
        }
        (n, held) = (n + 1, with);
    }
    (n, WorkerWidth::beside(per_worker, held, left))
}

/// Whether [`with_pair_grams`] forms the whole square of a pair with the
/// candidates `cand`: at least half of the `nv` virtuals.
fn forms_square(cand: &[usize], nv: usize) -> bool {
    2 * cand.len() >= nv
}

/// The partners `j` of `blk` whose square is formed.
fn square_partners<C: AsRef<[usize]>>(
    blk: &[(usize, usize)],
    cands: &[C],
    nv: usize,
) -> Vec<usize> {
    blk.iter()
        .zip(cands)
        .filter(|(_, c)| forms_square(c.as_ref(), nv))
        .map(|(&(_, j), _)| j)
        .collect()
}

/// `columns(j)`, `(rows, nv)`, of every partner side by side in `rhs`.
fn gather_partners<'a>(
    rhs: &mut Array2<f64>,
    partners: &[usize],
    nv: usize,
    columns: impl Fn(usize) -> ndarray::CowArray<'a, f64, ndarray::Ix2>,
) {
    for (w, &j) in partners.iter().enumerate() {
        rhs.slice_mut(s![.., w * nv..(w + 1) * nv])
            .assign(&columns(j));
    }
}

/// A dressed factor with its columns `U_i` of one occupied.
struct DressedRow<'a, 'b> {
    factor: &'a DressedFactor<'b>,
    u_i: ndarray::CowArray<'a, f64, ndarray::Ix2>,
}

impl<'a, 'b> DressedRow<'a, 'b> {
    fn new(factor: &'a DressedFactor<'b>, i: usize) -> Self {
        Self {
            factor,
            u_i: factor.columns(i),
        }
    }

    /// [`occupied_numerator`] of the pair (i, j), whose factor columns are `b_i`
    /// and `b_j`.
    fn numerator(
        &self,
        j: usize,
        (b_i, b_j): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
        cand: &[usize],
        scale: f64,
    ) -> Array2<f64> {
        let u_j = self.factor.columns(j);
        occupied_numerator((b_i, self.u_i.view()), (b_j, u_j.view()), cand, scale)
    }
}

/// The squares over every virtual of one occupied `i` and several partners, side
/// by side.
struct SquareGrams {
    /// `scale · B̃_iᵀ [B̃_j …]`.
    g: Array2<f64>,
    /// `scale · (U_iᵀ [B_j …] + B_iᵀ [U_j …])`, with a dressed factor.
    occupied: Option<Array2<f64>>,
    nv: usize,
}

impl SquareGrams {
    /// From the factor `bt`, its columns `b_i` of the occupied and the `dressed`
    /// factor. Both products go through one right-hand side.
    fn form(
        bt: ArrayView2<'_, f64>,
        b_i: ArrayView2<'_, f64>,
        dressed: Option<&DressedRow<'_, '_>>,
        partners: &[usize],
        scale: f64,
    ) -> Self {
        let nv = b_i.ncols();
        let mut rhs = Array2::<f64>::zeros((bt.nrows(), partners.len() * nv));
        let b = |j: usize| bt.slice(s![.., j * nv..(j + 1) * nv]).into();
        gather_partners(&mut rhs, partners, nv, b);
        let g = scaled_tdot(b_i, rhs.view(), scale);
        let occupied = dressed.map(|d| {
            let mut n = Array2::<f64>::zeros((nv, rhs.ncols()));
            general_mat_mul(scale, &d.u_i.t(), &rhs, 0.0, &mut n);
            gather_partners(&mut rhs, partners, nv, |j| d.factor.columns(j));
            general_mat_mul(scale, &b_i.t(), &rhs, 1.0, &mut n);
            n
        });
        Self { g, occupied, nv }
    }

    /// The square of partner number `w`, and its occupied numerator on `cand`.
    fn pair(&self, w: usize, cand: &[usize]) -> (PairGram<'_>, Option<Array2<f64>>) {
        let cols = s![.., w * self.nv..(w + 1) * self.nv];
        let on = |x: &Array2<f64>| {
            let x = x.slice(cols);
            x.select(Axis(0), cand).select(Axis(1), cand)
        };
        (
            PairGram::Square(self.g.slice(cols)),
            self.occupied.as_ref().map(on),
        )
    }
}

/// `f((i, j), candidates, gram, occupied)` for every pair of one [`gram_tasks`]
/// task, in order, with the integrals of the factor `bt` `(naux, no·nv)`.
/// `occupied` is the scaled numerator of the occupied gate on the candidates,
/// with the `dressed` factor of `bt`.
///
/// The square blocks of the task's occupied `i` are formed by ONE wide
/// product `B̃_iᵀ [B̃_j …]` over its partners and sliced per pair, instead of a
/// gathered GEMM per pair. A partner whose candidate set is under half the
/// virtuals keeps its own narrow products, which are cheaper than its square.
pub(crate) fn with_pair_grams<C: AsRef<[usize]>, T>(
    bt: ArrayView2<'_, f64>,
    blk: &[(usize, usize)],
    cands: &[C],
    nv: usize,
    scale: f64,
    dressed: Option<&DressedFactor<'_>>,
    mut f: impl FnMut((usize, usize), &[usize], PairGram<'_>, Option<Array2<f64>>) -> T,
) -> Vec<T> {
    let cols = |k: usize| s![.., k * nv..(k + 1) * nv];
    let b_i = bt.slice(cols(blk[0].0));
    let dressed = dressed.map(|d| DressedRow::new(d, blk[0].0));
    let dressed = dressed.as_ref();
    let squares = SquareGrams::form(bt, b_i, dressed, &square_partners(blk, cands, nv), scale);
    let mut w = 0;
    blk.iter()
        .zip(cands)
        .map(|(&(i, j), c)| {
            let cand = c.as_ref();
            if forms_square(cand, nv) {
                w += 1;
                let (gram, occupied) = squares.pair(w - 1, cand);
                return f((i, j), cand, gram, occupied);
            }
            let b_j = bt.slice(cols(j));
            let occupied = dressed.map(|d| d.numerator(j, (b_i, b_j), cand, scale));
            f((i, j), cand, PairGram::Factors(b_i, b_j), occupied)
        })
        .collect()
}

/// What the ε-linked aux truncation of a pair reads: per aux function `P` and
/// occupied `i` the largest size `n_Pi` of `B̃_P,ia` over the virtuals, and with
/// the occupied gate that of the dressed factor, `u_Pi`.
struct AuxTail<'a> {
    n: Array2<f64>,
    /// `u` and κ of the gate.
    occupied: Option<(Array2<f64>, f64)>,
    fo: &'a [f64],
    /// The lowest virtual level.
    fv_min: f64,
}

impl<'a> AuxTail<'a> {
    fn new(
        bt: ArrayView2<'_, f64>,
        occupied: Option<(&DressedFactor<'_>, f64)>,
        (fo, fv): (&'a [f64], &[f64]),
    ) -> Self {
        let n = aux_row_max(bt, (fo.len(), fv.len()));
        let occupied = occupied.map(|(d, kappa)| (d.row_max(), kappa));
        let fv_min = fv.iter().copied().fold(f64::INFINITY, f64::min);
        Self {
            n,
            occupied,
            fo,
            fv_min,
        }
    }

    /// The score of each aux function for the pair `(i, j)`: at least what leaving
    /// it out changes in an integral, `n_Pi n_Pj`, and in the occupied gate,
    /// `(u_Pi n_Pj + n_Pi u_Pj)/(κ Δ)` with the smallest denominator
    /// `Δ = 2 min_a f_aa − f_ii − f_jj` of the pair.
    fn scores(&self, i: usize, j: usize) -> Vec<f64> {
        let n = &self.n;
        let integral = |p: usize| n[(p, i)] * n[(p, j)];
        match &self.occupied {
            None => (0..n.nrows()).map(integral).collect(),
            Some((u, kappa)) => {
                let least = (2.0 * self.fv_min - self.fo[i] - self.fo[j]) * kappa;
                let gate = |p| (u[(p, i)] * n[(p, j)] + n[(p, i)] * u[(p, j)]) / least;
                (0..n.nrows()).map(|p| integral(p).max(gate(p))).collect()
            }
        }
    }

    /// The aux rows of the pair `(i, j)`: the fewest whose dropped scores sum to at
    /// most `budget`, so that no integral and no element of the occupied gate
    /// moves by more. Ascending.
    fn rows(&self, i: usize, j: usize, budget: f64) -> Vec<usize> {
        aux_tail_rows(self.scores(i, j), budget)
    }
}

/// The smallest set of rows (by `scores`) whose dropped tail-sum is ≤ `budget`.
/// Ascending.
fn aux_tail_rows(scores: Vec<f64>, budget: f64) -> Vec<usize> {
    let naux = scores.len();
    let mut scored: Vec<(f64, usize)> = scores.into_iter().zip(0..).collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("NaN aux score"));
    let total: f64 = scored.iter().map(|x| x.0).sum();
    let mut kept = Vec::with_capacity(naux);
    let mut acc = 0.0;
    for &(sc, pp) in &scored {
        if total - acc <= budget {
            break;
        }
        kept.push(pp);
        acc += sc;
    }
    kept.sort_unstable();
    kept
}

/// [`assemble_ragged_direct`] with the ε-linked per-pair AUX truncation
/// (see `AmplitudeLmp2Config::aux_tail_frac`) and the optional
/// Fock-propagated gate (`AmplitudeLmp2Config::fock_screen`). Returns
/// `(ragged, gated_pairs, aux_dom_mean, aux_dom_max)` — the last two are
/// (naux, naux) when truncation is off.
#[allow(clippy::too_many_arguments)]
pub fn assemble_ragged_direct_aux(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    op: Operator,
    lb: &LocalizedBasis,
    eps: impl Into<Cutoff>,
    scale: f64,
    pair_gate_cal: Option<f64>,
    fit_radius_bohr: Option<f64>,
    aux_tail_frac: Option<f64>,
    fock_screen: Option<f64>,
) -> Result<(Ragged, usize, f64, usize), FerricError> {
    let cut: Cutoff = eps.into();
    let eps = cut.floor();
    let no = lb.no;
    let (f_oo, f_vv) = (&lb.f_oo, &lb.f_vv);
    let mut n_pairs_gated = 0usize;
    let keep_pair: Option<Vec<bool>> = pair_gate_cal.map(|cal| {
        let (keep, gated) = pair_gate_keep(&lb.occ_centers, &lb.occ_spreads, no, eps, cal);
        n_pairs_gated = gated;
        keep
    });

    let (btilde, domain_fit) = match fit_radius_bohr {
        None => {
            let t = ferric_core::timing::Stage::start("lmp2:whiten B");
            let bt = whiten_b(&lb.v2c, &lb.b_flat, op)?;
            t.end();
            (Some(bt), None)
        }
        Some(r) => (None, Some(DomainFit::new(lb, mol, dfbs, r))),
    };
    let (rg, aux_dom_mean, aux_dom_max) = assemble_pairs(
        (btilde.as_ref().map(|b| b.view()), domain_fit.as_ref()),
        (f_oo, f_vv, &lb.near),
        keep_pair.as_deref(),
        (cut, scale),
        aux_tail_frac,
        fock_screen,
    )?;
    Ok((rg, n_pairs_gated, aux_dom_mean, aux_dom_max))
}

/// The Eq-8 ragged system of a caller-supplied dressed factor `b`
/// `(rows, no·nv)`, `(ia|jb) = Σ_P b[P, i·nv+a] b[P, j·nv+b]`, with the
/// localized Fock blocks `(f_oo, f_vv)` and the hard virtuals `near` that share a
/// smooth cutoff: [`assemble_ragged_direct`] after its whitening, with every pair
/// a candidate.
pub fn assemble_ragged_on_factor(
    b: ArrayView2<'_, f64>,
    (f_oo, f_vv, near): (&Array2<f64>, &Arc<Array2<f64>>, &NearLevels),
    cutoff: impl Into<Cutoff>,
) -> Result<Ragged, FerricError> {
    let ov = f_oo.nrows() * f_vv.nrows();
    if b.ncols() != ov {
        return Err(FerricError::General(format!(
            "the dressed factor has {} columns, expected no*nv = {ov}",
            b.ncols()
        )));
    }
    assemble_pairs(
        (Some(b), None),
        (f_oo, f_vv, near),
        None,
        (cutoff.into(), 1.0),
        None,
        None,
    )
    .map(|r| r.0)
}

/// The largest element of each of the `no` rows of `x` (rows of `nv`), 0 of a
/// row without elements.
fn row_max(x: &[f64], (no, nv): (usize, usize)) -> Vec<f64> {
    let of = |i: usize| x[i * nv..(i + 1) * nv].iter().copied().fold(0.0, f64::max);
    (0..no).map(of).collect()
}

/// The largest `|B̃_P,ia|` over the virtuals, `(P, i)`: the row weights of the aux
/// tail bound.
fn aux_row_max(bt: ArrayView2<'_, f64>, (no, nv): (usize, usize)) -> Array2<f64> {
    Array2::from_shape_fn((bt.nrows(), no), |(p, i)| {
        (i * nv..(i + 1) * nv).fold(0.0f64, |m, ia| m.max(bt[(p, ia)].abs()))
    })
}

/// The blocks of one pair and the aux functions used; 0 with a pair-local fit.
type PairOut = (Vec<PairBlock>, usize);

/// Pair (i, j) from the aux `rows` of the whitened factor `bt` only.
fn pair_on_aux_rows(
    bt: ArrayView2<'_, f64>,
    (i, j): (usize, usize),
    cand: &[usize],
    rows: &[usize],
    dressed: Option<&DressedFactor<'_>>,
    ctx: &PairMaskCtx<'_>,
) -> PairOut {
    let nv = ctx.fv.len();
    let b = |k: usize| bt.slice(s![.., k * nv..(k + 1) * nv]).select(Axis(0), rows);
    let (bi, bj) = (b(i), b(j));
    let occupied = dressed.map(|d| {
        let u = |k| d.columns(k).select(Axis(0), rows);
        let (ui, uj) = (u(i), u(j));
        let (of_i, of_j) = ((bi.view(), ui.view()), (bj.view(), uj.view()));
        occupied_numerator(of_i, of_j, cand, ctx.scale)
    });
    let gram = PairGram::Factors(bi.view(), bj.view());
    (
        pair_blocks_of((i, j), cand, gram, occupied, ctx),
        rows.len(),
    )
}

/// Pair (i, j) from its own domain-local fit.
fn pair_from_fit(
    fit: &DomainFit<'_>,
    (i, j): (usize, usize),
    cand: &[usize],
    dressed: Option<&DressedFactor<'_>>,
    ctx: &PairMaskCtx<'_>,
) -> Result<PairOut, FerricError> {
    let (mut g, mut occupied) = fit.pair_with(i, j, dressed)?;
    if ctx.scale != 1.0 {
        for x in std::iter::once(&mut g).chain(&mut occupied) {
            x.mapv_inplace(|x| ctx.scale * x);
        }
    }
    let gram = PairGram::Square(g.view());
    Ok((pair_blocks_of((i, j), cand, gram, occupied, ctx), 0))
}

/// The blocks of every pair in order, and the mean and the largest number of aux
/// functions used by a pair that has one.
fn joined_pairs(per_pair: Vec<PairOut>) -> (Vec<PairBlock>, f64, usize) {
    let used: Vec<usize> = per_pair
        .iter()
        .filter(|(blocks, _)| !blocks.is_empty())
        .map(|(_, used)| *used)
        .collect();
    let mean = match used.is_empty() {
        true => 0.0,
        false => used.iter().sum::<usize>() as f64 / used.len() as f64,
    };
    let most = used.iter().copied().max().unwrap_or(0);
    let blocks = per_pair.into_iter().flat_map(|(blocks, _)| blocks);
    (blocks.collect(), mean, most)
}

/// The pair stage of [`assemble_ragged_direct_aux`], from the whitened factor
/// or the per-pair domain fits (exactly one of `source` is `Some`), over the
/// pairs `keep_pair` (`no × no`; `None`: all) keeps. Returns `(ragged, mean and
/// largest number of aux functions used per pair)`.
fn assemble_pairs(
    source: (Option<ArrayView2<'_, f64>>, Option<&DomainFit<'_>>),
    (f_oo, f_vv, near): (&Array2<f64>, &Arc<Array2<f64>>, &NearLevels),
    keep_pair: Option<&[bool]>,
    (cut, scale): (Cutoff, f64),
    aux_tail_frac: Option<f64>,
    fock_screen: Option<f64>,
) -> Result<(Ragged, f64, usize), FerricError> {
    let (btilde, domain_fit) = source;
    let eps = cut.floor();
    let (no, nv) = (f_oo.nrows(), f_vv.nrows());
    // a sharp mask reads each element alone
    let alone = NearLevels::default();
    let near = if cut.is_smooth() { near } else { &alone };
    let fo: Vec<f64> = (0..no).map(|i| f_oo[(i, i)]).collect();
    let fv: Vec<f64> = (0..nv).map(|a| f_vv[(a, a)]).collect();
    let fock_kappa = fock_screen.filter(|_| eps > 0.0);
    // The third gate of a smooth cutoff: the occupied Fock couplings.
    let raw = match (&btilde, &domain_fit) {
        (Some(bt), _) => bt.view(),
        (None, Some(fit)) => fit.b_flat.view(),
        (None, None) => unreachable!("exactly one of btilde and domain_fit is Some"),
    };
    let dressed = occupied_kappa(cut, fock_screen).map(|_| DressedFactor::new(raw, f_oo));
    let dressed = dressed.as_ref();
    let bounds = CandidateBounds::new(
        btilde,
        dressed,
        (f_vv, &fo, &fv),
        near,
        (eps, scale),
        fock_kappa,
    );
    let n_block: Option<AuxTail> = match (btilde, aux_tail_frac, eps > 0.0) {
        (Some(bt), Some(f), true) if f > 0.0 => {
            let occupied = dressed.zip(occupied_kappa(cut, fock_screen));
            Some(AuxTail::new(bt, occupied, (&fo, &fv)))
        }
        _ => None,
    };
    let tail_budget = aux_tail_frac.map(|f| f * eps);
    let unique: Vec<(usize, usize)> = (0..no)
        .flat_map(|i| (i..no).map(move |j| (i, j)))
        .filter(|&(i, j)| keep_pair.map_or(true, |kp| kp[i * no + j]))
        .collect();
    let ctx = PairMaskCtx {
        f_vv,
        fo: &fo,
        fv: &fv,
        cut,
        near,
        fock_kappa,
        fock_screen,
        scale,
    };
    let cands_of = |i: usize, j: usize| near.close(bounds.candidates(i, j));
    use rayon::prelude::*;
    let t_pairs = ferric_core::timing::Stage::start("lmp2:pair blocks");
    // the charge of the blocks, until their owner charges the system
    let mut block_charges = Vec::new();
    let per_pair: Vec<PairOut> = match (&btilde, &n_block, tail_budget) {
        // Every pair reads all of B̃, through the wide products of
        // `with_pair_grams`; collected in `unique` order.
        (Some(bt), None, _) => {
            let tasks = gram_tasks(&unique, nv);
            let shape = (nv, bt.nrows(), 1 + usize::from(dressed.is_some()));
            let held = |out: &PairOut| out.0.iter().map(PairBlock::heap_bytes).sum();
            let most_held = |blk: &[(usize, usize)]| -> usize {
                let of = |&(i, j): &(usize, usize)| {
                    PairBlock::most_heap_bytes(cands_of(i, j).len(), nv, cut.is_smooth())
                };
                blk.iter().map(of).sum()
            };
            let per_task = gram_tiles(&tasks, shape, (held, most_held), |blk| {
                let cands: Vec<Vec<usize>> = blk.iter().map(|&(i, j)| cands_of(i, j)).collect();
                let b = bt.view();
                with_pair_grams(b, blk, &cands, nv, scale, dressed, |ij, cand, gram, occ| {
                    if cand.is_empty() {
                        return (Vec::new(), 0);
                    }
                    (pair_blocks_of(ij, cand, gram, occ, &ctx), bt.nrows())
                })
            });
            let (made, charges): (Vec<_>, Vec<_>) = per_task.into_iter().unzip();
            block_charges = charges;
            made.into_iter().flatten().collect()
        }
        // ε-linked aux truncation: each pair reads its own aux rows.
        (Some(bt), Some(nb), Some(budget)) => unique
            .par_iter()
            .map(|&(i, j)| {
                let cand = cands_of(i, j);
                if cand.is_empty() {
                    return (Vec::new(), 0);
                }
                let rows = nb.rows(i, j, budget);
                pair_on_aux_rows(bt.view(), (i, j), &cand, &rows, dressed, &ctx)
            })
            .collect(),
        // per-pair domain-local fit: every virtual is a candidate
        (None, _, _) => {
            let Some(fit) = &domain_fit else {
                unreachable!("exactly one of btilde and domain_fit is Some")
            };
            let fitted: Vec<Result<PairOut, FerricError>> = unique
                .par_iter()
                .map(|&(i, j)| pair_from_fit(fit, (i, j), &cands_of(i, j), dressed, &ctx))
                .collect();
            fitted.into_iter().collect::<Result<_, _>>()?
        }
        (Some(_), Some(_), None) => unreachable!("n_block is built only with a tail budget"),
    };
    t_pairs.end();
    let (pairs, aux_dom_mean, aux_dom_max) = joined_pairs(per_pair);
    let rg = Ragged::from_pairs(pairs, Arc::clone(f_vv));
    drop(block_charges);
    Ok((rg, aux_dom_mean, aux_dom_max))
}

/// The Hylleraas mask certificate of the in-core solve when
/// [`AmplitudeLmp2Config::mask_certificate`] is set (τ =
/// `mask_certificate_tau`, default [`Cutoff::floor`]), else `None`. Its `t_s` counts the
/// whitening.
///
/// Everything the stage reads is charged to the pool while it runs: `rg`, the
/// amplitudes `t`, the RI factor with its whitened copy, and the metric. The
/// certificate charges its own arrays. This is a new charge and not the
/// solve's: that one also holds the other PCG vectors, which are freed by now.
fn mask_certificate_if_requested(
    cfg: &AmplitudeLmp2Config,
    lb: &LocalizedBasis,
    rg: &Ragged,
    t: &[Array2<f64>],
    op: Operator,
    e_corr: f64,
) -> Result<Option<crate::lmp2_mask_certificate::MaskCertificate>, FerricError> {
    if !cfg.mask_certificate {
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    let factors = 2 * lb.b_flat.len() + lb.v2c.len();
    let _charge = ferric_mo::ov_store::charge_mo_side(
        "mask certificate inputs (ragged system, amplitudes, RI factor and its whitened copy, metric)",
        rg.heap_bytes()
            + crate::ragged::amplitude_vector_bytes(rg)
            + factors * std::mem::size_of::<f64>(),
    )?;
    let btilde = whiten_b(&lb.v2c, &lb.b_flat, op)?;
    let mut cert = crate::lmp2_mask_certificate::mask_certificate(
        &crate::lmp2_mask_certificate::MaskCertificateInputs {
            rg,
            t,
            f_oo: &lb.f_oo,
            f_vv: &lb.f_vv,
            btilde: &btilde,
            tau: cfg
                .mask_certificate_tau
                .unwrap_or_else(|| cfg.cutoff().floor()),
            e_corr,
        },
    )?;
    cert.t_s = t0.elapsed().as_secs_f64();
    Ok(Some(cert))
}

/// Store the certificate stage's outcome on `r`. A refused memory charge must
/// not cost the finished energy: it warns, and `r` says what did not fit. Any
/// other error is returned.
fn attach_mask_certificate(
    r: &mut AmplitudeLmp2Result,
    outcome: Result<Option<crate::lmp2_mask_certificate::MaskCertificate>, FerricError>,
) -> Result<(), FerricError> {
    match outcome {
        Err(FerricError::MemoryExhausted(why)) => {
            // the rest of the message is the pool's occupancy report
            let why = why.lines().next().unwrap_or_default();
            let note = format!(
                "not computed: {why}. The energy is complete without it; \
                 mask_certificate = false skips this stage"
            );
            eprintln!("warning: lmp2_amplitude: mask certificate {note}");
            r.mask_certificate_not_computed = Some(note);
        }
        done => r.mask_certificate = done?,
    }
    Ok(())
}

/// The mask certificate needs `g = B̃ᵀB̃` on the whole amplitude space, the
/// integrals the solve used on the kept set; the pair-local fit and the aux
/// truncation change `g` pair by pair, so they are refused.
pub(crate) fn refuse_certificate_with_local_fit(
    cfg: &AmplitudeLmp2Config,
) -> Result<(), FerricError> {
    if cfg.mask_certificate && (cfg.fit_radius_bohr.is_some() || cfg.aux_tail_frac.is_some()) {
        return Err(FerricError::General(
            "lmp2_amplitude: mask_certificate needs the global-metric RI integrals \
             (fit_radius_bohr and aux_tail_frac unset): the pair-local fit changes the \
             integrals pair by pair, and the certificate would not bound that error"
                .into(),
        ));
    }
    Ok(())
}

/// Same as [`amplitude_lmp2`], with a caller-supplied virtual space — the
/// mutation-test entry point (a deliberately broken space must fail the
/// ε=0 anchor).
pub fn amplitude_lmp2_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLmp2Config,
    vvhv: &VvHv,
) -> Result<AmplitudeLmp2Result, FerricError> {
    require_hf_reference(rhf, "lmp2_amplitude")?;
    refuse_certificate_with_local_fit(cfg)?;
    if trace::trace_enabled() {
        eprintln!(
            "[ferric-mem] lmp2-amplitude entry rss={}",
            trace::rss_for_trace()
        );
    }
    // ---- basis stage: NO 4-index object is formed here ----
    let t0 = std::time::Instant::now();
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, cfg, vvhv)?;
    amplitude_lmp2_from_basis((mol, obs, dfbs), op, rhf, (cfg, vvhv), &lb, t0)
}

/// [`amplitude_lmp2_with_virtuals`] from an already-assembled
/// [`LocalizedBasis`] for `op` (the ε-dependent stage: ragged assembly, PCG
/// solve, Hylleraas energy). `t_start` is when the caller began the basis
/// stage, so the assembly timing keeps its meaning. Lets a caller share one
/// localization across operators ([`assemble_basis_on_spaces`]).
pub fn amplitude_lmp2_from_basis(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    (cfg, vvhv): (&AmplitudeLmp2Config, &VvHv),
    lb: &LocalizedBasis,
    t_start: std::time::Instant,
) -> Result<AmplitudeLmp2Result, FerricError> {
    cfg.cutoff().validate("amplitude LMP2")?;
    refuse_certificate_with_local_fit(cfg)?;
    let t0 = t_start;
    let (no, nv) = (lb.no, lb.nv);
    let f_oo = &lb.f_oo;

    let (rg, n_pairs_gated, aux_dom_mean, aux_dom_max) = assemble_ragged_direct_aux(
        mol,
        dfbs,
        op,
        lb,
        cfg.cutoff(),
        1.0,
        cfg.pair_gate_cal,
        cfg.fit_radius_bohr,
        cfg.aux_tail_frac,
        cfg.fock_screen,
    )?;
    let budget = eri3_budget_bytes(cfg.eri3_budget_bytes);
    let beside = std::mem::size_of::<f64>() * (lb.b_flat.len() + lb.v2c.len());
    crate::ragged::note_solve_over_budget("lmp2_amplitude", &rg, cfg.cg_max_iter, beside, budget);
    let t_assembly_s = t0.elapsed().as_secs_f64();

    // canonical reference on the same (mol, basis, aux, op, frozen core) —
    // OPT-IN (the honesty printout; off by default, see `compute_reference`)
    let t0 = std::time::Instant::now();
    let e_ref = if cfg.compute_reference {
        ri_mp2(
            mol,
            obs,
            dfbs,
            op,
            rhf,
            &RiMp2Config {
                frozen_core: cfg.frozen_core,
                memory_budget_bytes: cfg.eri3_budget_bytes,
                ..Default::default()
            },
        )?
        .mp2_corr
    } else {
        f64::NAN
    };
    let t_reference_s = if cfg.compute_reference {
        t0.elapsed().as_secs_f64()
    } else {
        0.0
    };

    // ---- ragged solve ----
    let t0 = std::time::Instant::now();
    let (mut r, t) = solve_count_keep(
        &rg,
        (f_oo, &lb.f_vv),
        rhf.energy,
        cfg,
        vvhv,
        (no, nv),
        "lmp2_amplitude",
    )?;
    let t_solve_s = t0.elapsed().as_secs_f64();
    let certificate = mask_certificate_if_requested(cfg, lb, &rg, &t, op, r.e_corr);
    attach_mask_certificate(&mut r, certificate)?;
    drop(t);
    r.e_corr_canonical_ri = e_ref;
    r.n_pairs_gated = n_pairs_gated;
    r.aux_dom_mean = aux_dom_mean;
    r.aux_dom_max = aux_dom_max;
    r.lambda_boys = lb.lambda_boys;
    r.timings = StageTimings {
        t_spaces_s: 0.0,
        t_loc_s: lb.t_loc_s,
        t_assembly_s,
        t_solve_s,
        t_reference_s,
    };
    Ok(r)
}

/// The ragged PCG solve + Hylleraas energy + pattern counters shared by
/// both LMP2 drivers. The caller fills the reference energy, the gate/aux
/// counters and the timings (left NaN/0 here).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_and_count(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    f_vv: &Array2<f64>,
    e_scf: f64,
    cfg: &AmplitudeLmp2Config,
    vvhv: &VvHv,
    no: usize,
    nv: usize,
    who: &str,
) -> Result<AmplitudeLmp2Result, FerricError> {
    solve_count_keep(rg, (f_oo, f_vv), e_scf, cfg, vvhv, (no, nv), who).map(|(r, _)| r)
}

/// [`solve_and_count`] that also returns the masked amplitudes `t_P`, one
/// block per pair of `rg` (the mask certificate reads them).
fn solve_count_keep(
    rg: &Ragged,
    (f_oo, f_vv): (&Array2<f64>, &Array2<f64>),
    e_scf: f64,
    cfg: &AmplitudeLmp2Config,
    vvhv: &VvHv,
    (no, nv): (usize, usize),
    who: &str,
) -> Result<(AmplitudeLmp2Result, Vec<Array2<f64>>), FerricError> {
    validate_fvv_sparse_rho(cfg.fvv_sparse_rho)?;
    cfg.cg_energy_target.validate().map_err(|e| match e {
        FerricError::General(m) => FerricError::General(format!("{who}: {m}")),
        e => e,
    })?;
    // fail fast, before the solve (hylleraas_energy checks it again)
    check_swap_closed(rg).map_err(|e| {
        FerricError::General(format!(
            "{who}: amplitude pattern is not swap-closed ({e}); the Hylleraas energy \
             would not be stationary"
        ))
    })?;
    let budget = eri3_budget_bytes(cfg.eri3_budget_bytes);
    let PolicySolve {
        budgeted: b,
        outcome,
        e_hylleraas: e_corr,
        true_relres,
        bound,
    } = solve_under_rtol_policy(
        rg,
        f_oo,
        f_vv,
        CgRtolPolicy::from_settings(cfg.cg_rtol, cfg.cg_energy_target),
        cfg.cg_max_iter,
        budget,
        cfg.fvv_sparse_rho,
    )
    .map_err(|e| match e {
        FerricError::General(m) => FerricError::General(format!("{who}: {m}")),
        e => e,
    })?;
    let (s, plan) = (&b.solve, b.decision);
    if outcome.target_met == Some(false) {
        eprintln!(
            "warning: {who}: solver-error bound {bound:.2e} Ha is above the {:.0e} Ha target \
             (true relres {true_relres:.2e}, recursive {:.2e}, after {} iters, rtol {:.0e})",
            outcome.target_ha.unwrap_or(f64::NAN),
            s.relres,
            s.iterations,
            outcome.rtol_used
        );
    }
    let c = RaggedCounters::new(rg, no, nv);
    let res = AmplitudeLmp2Result {
        e_corr,
        e_total: e_scf + e_corr,
        e_corr_canonical_ri: f64::NAN,
        keep_fraction: c.keep_fraction,
        pair_fraction: c.pair_fraction,
        dom_mean: c.dom_mean,
        dom_max: c.dom_max,
        cg_iterations: s.iterations,
        cg_relres: s.relres,
        cg_true_relres: true_relres,
        cg_converged: s.converged,
        n_valence_virt: vvhv.n_valence,
        n_hard_virt: vvhv.n_hard,
        ragged_flops_per_matvec: s.flops_per_matvec,
        dense_flops_per_matvec: c.dense_flops,
        n_pairs_gated: 0,
        aux_dom_mean: 0.0,
        aux_dom_max: 0,
        cg_lanczos_kappa_est: lanczos_kappa(&s.trace),
        block_density_mean: c.block_density_mean,
        block_density_min: c.block_density_min,
        n_pairs_unique: c.n_pairs_unique,
        gate_on: cfg.pair_gate_cal.is_some(),
        solve_plan_bytes: plan.plan_bytes,
        solve_resident_bytes: plan.resident_bytes,
        cg_energy_error_bound: bound,
        cg_rtol_outcome: outcome,
        matvec_path: plan.path,
        timings: StageTimings::default(),
        virtual_space: crate::vvhv_local::VirtualSpaceReport::CallerSupplied,
        lambda_boys: ferric_mo::boys::LambdaBoysReport::default(),
        mask_certificate: None,
        mask_certificate_not_computed: None,
    };
    Ok((res, b.solve.t))
}

#[cfg(test)]
/// Every column of `a` equals a DISTINCT column of `b` up to sign within
/// 1e-10 (a bijection), and the number of columns whose partner is not
/// at the same index. Symmetry-equivalent hard-virtual candidates tie
/// exactly in the pivoted Cholesky, so a last-bit change may swap their
/// ORDER; a reordering of the virtual set leaves every energy invariant,
/// while any genuinely different column fails here.
pub(crate) fn match_columns_up_to_sign_and_order(
    a: &Array2<f64>,
    b: &Array2<f64>,
) -> (bool, usize) {
    let mut used = vec![false; b.ncols()];
    let mut permuted = 0;
    for (k, ca) in a.columns().into_iter().enumerate() {
        let hit = b.columns().into_iter().enumerate().find(|(j, cb)| {
            let sign = if ca.dot(cb) < 0.0 { -1.0 } else { 1.0 };
            !used[*j]
                && ca
                    .iter()
                    .zip(cb.iter())
                    .all(|(x, y)| (x - sign * y).abs() <= 1e-10)
        });
        match hit {
            Some((j, _)) => {
                used[j] = true;
                permuted += usize::from(j != k);
            }
            None => return (false, permuted),
        }
    }
    (true, permuted)
}

#[cfg(test)]
/// Boys functional `Σ_i |⟨i|r|i⟩|²` of the columns of `c` (`dip` the AO
/// dipole matrices).
pub(crate) fn boys_functional(c: &Array2<f64>, dip: &[Array2<f64>; 3]) -> f64 {
    dip.iter()
        .map(|dm| {
            column_expectations(dm, c)
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
        })
        .sum()
}

#[cfg(test)]
/// What [`compare_vvhv_spaces`] measured between two VV-HV spaces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VvhvSpaceDiff {
    /// Every hard column equals a distinct reference hard column up to
    /// sign within 1e-10 ([`match_columns_up_to_sign_and_order`]).
    pub hard_columns_match: bool,
    /// Hard columns whose partner is at a different index.
    pub hard_reordered: usize,
    /// max-abs deviation of the valence AO projectors `C_l C_lᵀ`.
    pub valence_span_dev: f64,
    /// Relative deviation of the valence Boys functionals.
    pub valence_boys_rel_dev: f64,
}

#[cfg(test)]
impl VvhvSpaceDiff {
    /// Hard columns strict (<= 1e-10, sign, none reordered), valence span
    /// <= 1e-10 and valence Boys functional <= 1e-12 relative.
    pub(crate) fn matches(&self) -> bool {
        self.hard_columns_match
            && self.hard_reordered == 0
            && self.valence_span_dev <= 1e-10
            && self.valence_boys_rel_dev <= 1e-12
    }
}

#[cfg(test)]
/// Compare two VV-HV spaces from the SAME RHF built by two code paths, on
/// the quantities each block is determined by to rounding. The caller
/// checks shapes, block sizes and the hard-virtual subset/pivot order; a
/// shape or block-size mismatch here reports a non-match.
///
/// The HARD block is compared column by column (sign-fixed, <= 1e-10,
/// none reordered): it depends on the valence block only through its span,
/// so it is determined to rounding.
///
/// The VALENCE block is NOT compared column by column. Its columns are the
/// output of Boys localization, which stops once every Jacobi angle is
/// below 1e-8, so they are fixed only to the Boys stopping tolerance, not
/// to rounding. On benzene/6-31G (15 valence virtuals, 26 sweeps) two paths
/// whose inputs differ in the last bits stop at iterates that differ by
/// 6.7e-9 (|C|max 8.3). A 1e-10 column comparison passed before e45466457
/// (dsyevd SCF eigensolver) only because those bits happened to line up;
/// the change of RHF bits made it fail without any lmp2 change. What the
/// valence block IS determined to rounding is compared instead: (i) its
/// span, as the AO projector `C_l C_lᵀ` (<= 1e-10; measured 1.4e-13),
/// which catches a leaked, missing or mis-projected valence direction; and
/// (ii) the Boys functional, stationary at the optimum, so its error is
/// second order in the 1e-8 orbital error (<= 1e-12 relative; measured
/// 3e-15), which catches a missing, unconverged or wrong-branch
/// localization.
pub(crate) fn compare_vvhv_spaces(obs: &PreparedBasis, a: &VvHv, b: &VvHv) -> VvhvSpaceDiff {
    if a.c_vloc.dim() != b.c_vloc.dim() || (a.n_valence, a.n_hard) != (b.n_valence, b.n_hard) {
        return VvhvSpaceDiff {
            hard_columns_match: false,
            hard_reordered: 0,
            valence_span_dev: f64::INFINITY,
            valence_boys_rel_dev: f64::INFINITY,
        };
    }
    let nl = a.n_valence;
    let hard = |v: &VvHv| v.c_vloc.slice(s![.., nl..]).to_owned();
    let (hard_columns_match, hard_reordered) =
        match_columns_up_to_sign_and_order(&hard(a), &hard(b));
    let val = |v: &VvHv| v.c_vloc.slice(s![.., ..nl]).to_owned();
    let (cl_a, cl_b) = (val(a), val(b));
    let valence_span_dev = cl_a
        .dot(&cl_a.t())
        .iter()
        .zip(cl_b.dot(&cl_b.t()).iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let dip = dipole(obs, [0.0; 3]).expect("AO dipole integrals");
    let (f_a, f_b) = (boys_functional(&cl_a, &dip), boys_functional(&cl_b, &dip));
    VvhvSpaceDiff {
        hard_columns_match,
        hard_reordered,
        valence_span_dev,
        valence_boys_rel_dev: ((f_a - f_b) / f_b).abs(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_mo::localize::cholesky::select_pivot;
    use ferric_mo::minimal_basis::{ecp_core_subshells, minimal_valence_shells};

    /// The overlap with the minimal basis and its size.
    fn cross_overlap_with_minimal(
        mol: &Molecule,
        obs: &PreparedBasis,
        obs_bs: &BasisSet,
    ) -> Result<(Array2<f64>, usize), FerricError> {
        let m = ferric_mo::minimal_basis::cross_overlap_with_minimal(mol, obs, obs_bs)?;
        Ok((m.cross, m.atom.len()))
    }

    /// Leaving out the aux rows that [`AuxTail`] drops moves neither an integral nor
    /// an element of the occupied gate by more than the budget. The rows chosen
    /// for the integrals alone move the gate by more.
    #[test]
    fn the_aux_tail_bounds_the_occupied_gate() {
        let (no, nv, naux) = (3, 6, 40);
        // rows that matter less and less, and one occupied with a small factor
        // whose Fock coupling to a large one is strong
        let b = Array2::from_shape_fn((naux, no * nv), |(p, x)| {
            let of_occ = if x / nv == 0 { 1e-3 } else { 1.0 };
            of_occ * (-(p as f64) / 4.0).exp() * (1.0 + 0.3 * ((7 * p + 3 * x) as f64).sin())
        });
        let f_oo = Array2::from_shape_fn((no, no), |(i, k)| match i == k {
            true => -1.0 + 0.1 * i as f64,
            false => 0.4,
        });
        let fo: Vec<f64> = f_oo.diag().to_vec();
        let fv: Vec<f64> = (0..nv).map(|a| 0.2 + 0.1 * a as f64).collect();
        let (dressed, kappa) = (DressedFactor::new(b.view(), &f_oo), 1.0);
        let both = AuxTail::new(b.view(), Some((&dressed, kappa)), (&fo, &fv));
        let plain = AuxTail::new(b.view(), None, (&fo, &fv));
        let (i, j, budget) = (0, 1, 1e-4);
        let cand: Vec<usize> = (0..nv).collect();
        // the largest change of an integral and of an element of the gate
        let moved = |rows: &[usize]| {
            let left_out: Vec<usize> = (0..naux).filter(|p| !rows.contains(p)).collect();
            assert!(!left_out.is_empty(), "nothing is dropped");
            let of = |k: usize| {
                let b = b.slice(s![.., k * nv..(k + 1) * nv]);
                let u = dressed.columns(k).select(Axis(0), &left_out);
                (b.select(Axis(0), &left_out), u)
            };
            let ((b_i, u_i), (b_j, u_j)) = (of(i), of(j));
            let of = ((b_i.view(), u_i.view()), (b_j.view(), u_j.view()));
            let n = occupied_numerator(of.0, of.1, &cand, 1.0);
            let gate = occupied_gate(n, &cand, (fo[i], fo[j]), &fv, kappa);
            let largest = |x: Array2<f64>| x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            (largest(b_i.t().dot(&b_j)), largest(gate))
        };
        let (integral, gate) = moved(&both.rows(i, j, budget));
        assert!(
            integral <= budget && gate <= budget,
            "{integral:.1e} {gate:.1e}"
        );
        let (integral, gate) = moved(&plain.rows(i, j, budget));
        assert!(
            integral <= budget && gate > 10.0 * budget,
            "{integral:.1e} {gate:.1e}"
        );
    }

    /// The dressed factor held in memory and the one formed column block by column
    /// block give the same bits, on the wide and on the narrow products, and the
    /// numerator is the sum over the integrals.
    #[test]
    fn the_occupied_numerator_does_not_depend_on_what_is_held() {
        let (no, nv, naux) = (4, 9, 13);
        let b = Array2::from_shape_fn((naux, no * nv), |(p, x)| ((7 * p + 3 * x) as f64).sin());
        let f_oo = Array2::from_shape_fn((no, no), |(i, k)| -1.0 / (1 + i + k) as f64);
        let held = DressedFactor::new(b.view(), &f_oo);
        let formed = DressedFactor {
            b: b.view(),
            f_oo: &f_oo,
            nv,
            held: None,
        };
        assert!(held.held.is_some());
        let unique: Vec<(usize, usize)> =
            (0..no).flat_map(|i| (i..no).map(move |j| (i, j))).collect();
        let j_all = b.t().dot(&b);
        let block =
            |k: usize, l: usize| j_all.slice(s![k * nv..(k + 1) * nv, l * nv..(l + 1) * nv]);
        for blk in gram_tasks(&unique, nv) {
            // whole squares, and few candidates in every other pair
            let few = [1usize, 4];
            let every: Vec<usize> = (0..nv).collect();
            let cands: Vec<&[usize]> = (0..blk.len())
                .map(|k| {
                    if k % 2 == 0 {
                        every.as_slice()
                    } else {
                        few.as_slice()
                    }
                })
                .collect();
            let of = |d: &DressedFactor<'_>| {
                with_pair_grams(b.view(), blk, &cands, nv, 2.0, Some(d), |ij, cand, _, n| {
                    (ij, cand.to_vec(), n.unwrap())
                })
            };
            for ((ij, cand, x), (_, _, y)) in of(&held).into_iter().zip(of(&formed)) {
                assert_eq!(x, y, "{ij:?}");
                let want = crate::ragged::occupied_couplings(&f_oo, ij, block)
                    .select(Axis(0), &cand)
                    .select(Axis(1), &cand)
                    * 2.0;
                let off = (&x - &want).iter().fold(0.0f64, |m, d| m.max(d.abs()));
                assert!(off < 1e-12, "{ij:?}: {off:.1e}");
            }
        }
    }

    /// The results that stay and the scratch of the running workers never take more
    /// than the free memory together, on a pool wider than that memory holds. With
    /// less than one worker needs, every task still runs, one at a time.
    #[test]
    fn gram_tiles_leave_room_for_what_they_made() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let pairs: Vec<(usize, usize)> = (0..32).map(|j| (0, j)).collect();
        let tasks: Vec<&[(usize, usize)]> = pairs.chunks(1).collect();
        // 8 * 2 * (6 + 2) bytes of scratch, a quarter of it made
        let (shape, scratch, made) = ((2, 6, 1), 128, 32);
        let most_made = vec![made; tasks.len()];
        let run = |free: usize| {
            let (live, held) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let (peak, widest) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let out = gram_tiles_within(
                free,
                (tasks.as_slice(), most_made.as_slice()),
                shape,
                |_: &usize| made,
                |blk| {
                    let running = live.fetch_add(1, SeqCst) + 1;
                    widest.fetch_max(running, SeqCst);
                    peak.fetch_max(running * scratch + held.load(SeqCst), SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    held.fetch_add(made, SeqCst);
                    live.fetch_sub(1, SeqCst);
                    vec![blk[0].1]
                },
            );
            let got: Vec<usize> = out.into_iter().flat_map(|(made, _)| made).collect();
            assert_eq!(got, (0..32).collect::<Vec<_>>());
            (peak.into_inner(), widest.into_inner())
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        pool.install(|| {
            for workers in [1, 2, 4] {
                let free = tasks.len() * made + workers * scratch;
                let (peak, _) = run(free);
                assert!(peak <= free, "{workers}: {peak} > {free}");
            }
            assert_eq!(run(0).1, 1);
        });
        // ample memory: one round of everything
        let (n, width) = gram_round(&[made; 32], scratch, 1 << 20);
        assert_eq!(n, 32);
        assert!(width.width > 1000);
    }

    /// The bound that sizes a round covers the block made from the candidates, with
    /// every element kept and, under a smooth cutoff, every element shifted.
    #[test]
    fn the_bytes_of_a_block_are_within_the_bound_of_its_candidates() {
        let (nv, cand) = (9, [0usize, 2, 3, 7]);
        let (fo, fv) = ([-1.0, -0.5], vec![0.5; 9]);
        let f_vv = Array2::from_diag(&ndarray::Array1::from(fv.clone()));
        // 0.7 of eps: in the switch of width 2
        let g = Array2::from_elem((4, 4), 0.7e-3);
        for (eps, ratio, shifted) in [(1e-3, 2.0, 10), (0.0, 1.0, 0)] {
            let cut = Cutoff { eps, ratio };
            let near = NearLevels::default();
            let blocks =
                pair_blocks_screened(0, 1, &g, &cand, nv, &f_vv, &fo, &fv, cut, None, &near, None);
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].denom.shift.len(), shifted);
            assert_eq!(blocks[0].da.len(), 4);
            let most = PairBlock::most_heap_bytes(4, nv, cut.is_smooth());
            assert_eq!(blocks[0].heap_bytes(), most);
        }
    }

    /// A dressed factor that memory does not hold is in the record of the run; one
    /// that is held is not.
    #[test]
    fn a_dressed_factor_that_is_not_held_is_recorded() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices::snapshot, pool};
        let b = Array2::<f64>::ones((50, 12));
        let f_oo = Array2::<f64>::ones((3, 3));
        for (bytes, held) in [(1 << 20, true), (8 * b.len() - 1, false)] {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(bytes));
            let of = DressedFactor::new(b.view(), &f_oo);
            let said = snapshot().iter().any(|c| c.site == DRESSED_FACTOR_SITE);
            assert_eq!((of.held.is_some(), said), (held, !held));
            drop(of);
            pool::clear_global();
        }
    }

    /// `strict_cg()` is `Default` with only the PCG stop changed.
    #[test]
    fn strict_cg_differs_from_default_only_in_the_cg_energy_target() {
        let strict = AmplitudeLmp2Config::strict_cg();
        assert_eq!(strict.cg_energy_target, CgEnergyTarget::Strict);
        assert_ne!(strict.cg_energy_target, CgEnergyTarget::default());
        let normalised = AmplitudeLmp2Config {
            cg_energy_target: CgEnergyTarget::default(),
            ..strict
        };
        assert_eq!(
            format!("{normalised:?}"),
            format!("{:?}", AmplitudeLmp2Config::default())
        );
    }

    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// The pre-Stage-B `solve_spd`: one LU factorization per column. Frozen
    /// here as the oracle of the Cholesky version.
    fn solve_spd_lu_oracle(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        use ndarray_linalg::Solve;
        let mut out = Array2::<f64>::zeros((a.nrows(), b.ncols()));
        for c in 0..b.ncols() {
            let col = a
                .solve(&b.column(c).to_owned())
                .map_err(|e| FerricError::General(format!("oracle solve: {e}")))?;
            out.column_mut(c).assign(&col);
        }
        Ok(out)
    }

    fn rhf_631g(xyz: &str) -> (Molecule, PreparedBasis, BasisSet, ScfResult) {
        let mol = Molecule::load_xyz(&format!(
            "{}/../../testdata/molecules/{xyz}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default().with_energy_conv(1e-10);
        let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
        (mol, obs, bs, rhf)
    }

    fn c4_631g() -> (Molecule, PreparedBasis, BasisSet, ScfResult) {
        rhf_631g("alkane_4.xyz")
    }

    /// Solver honesty: an occupied Boys localization that hits its sweep cap
    /// and has no Newton iterations to finish it is an error, not a silently
    /// used half-localized basis. C4/6-31G with a one-sweep cap must refuse
    /// (the occupieds need many sweeps from the canonical start); the
    /// production cap must succeed on the same system, so the refusal is the
    /// cap and not something else.
    #[test]
    fn unconverged_occupied_boys_is_an_error() {
        let (mol, obs, bs, rhf) = c4_631g();
        let vvhv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let no_newton = ferric_mo::boys::LambdaBoysSpec {
            lambda: 0.0,
            solver: ferric_mo::boys::LambdaBoysSolver {
                newton_iters: 0,
                ..ferric_mo::boys::LAMBDA_BOYS_SOLVER
            },
            scheme: OccupiedScheme::Boys,
        };
        let err = localized_spaces_capped(&mol, &obs, &rhf, rhf.fock_r(), 4, &vvhv, 1, no_newton)
            .expect_err("a one-sweep Boys localization must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("occupieds") && msg.contains("Boys localization did not converge"),
            "{msg}"
        );
        assert!(localized_spaces_capped(
            &mol,
            &obs,
            &rhf,
            rhf.fock_r(),
            4,
            &vvhv,
            LMP2_BOYS_MAX_SWEEPS,
            no_newton
        )
        .is_ok());
    }

    /// λ-Boys starts from converged Boys orbitals. When only its own optimiser
    /// stops short, the error names the key that avoids it.
    #[test]
    fn unconverged_lambda_boys_is_an_error_that_names_its_key() {
        let (mol, obs, bs, rhf) = c4_631g();
        let vvhv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let short = ferric_mo::boys::LambdaBoysSpec {
            lambda: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            solver: ferric_mo::boys::LambdaBoysSolver {
                jacobi_sweeps: 1,
                newton_iters: 0,
                ..ferric_mo::boys::LAMBDA_BOYS_SOLVER
            },
            scheme: OccupiedScheme::Boys,
        };
        let cap = LMP2_BOYS_MAX_SWEEPS;
        let err = localized_spaces_capped(&mol, &obs, &rhf, rhf.fock_r(), 4, &vvhv, cap, short)
            .expect_err("an unconverged lambda-Boys localization must be refused");
        assert!(err.to_string().contains("lambda_boys = 0"), "{err}");
    }

    /// The second pyrazine of the S22x5 pyrazine dimer at 1.2 times the
    /// equilibrium distance, with the first as ghosts (Å).
    const PYRAZINE_B_GHOST_A: &str = "20
pyrazine B + ghost A
@C 0.39565304 1.05943214 -0.69613900
@C 0.39565304 1.05943214 0.69613900
@N -0.00326336 0.00022738 1.41448000
@C -0.39184736 -1.05969731 0.69672900
@C -0.39184736 -1.05969731 -0.69672900
@N -0.00326336 0.00022738 -1.41448000
@H 0.71898338 1.93337025 -1.24728000
@H 0.71898338 1.93337025 1.24728000
@H -0.71315225 -1.93436275 1.24756000
@H -0.71315225 -1.93436275 -1.24756000
C 4.44236747 0.64313200 1.13004500
C 3.90662250 -0.64268943 1.13063100
N 3.63360143 -1.30673885 0.00000000
C 3.90662250 -0.64268943 -1.13063100
C 4.44236747 0.64313200 -1.13004500
N 4.71985240 1.30597985 0.00000000
H 4.65332561 1.15247121 2.06186400
H 3.68688698 -1.14774434 2.06239900
H 3.68688698 -1.14774434 -2.06239900
H 4.65332561 1.15247121 -2.06186400
";

    /// RHF of `mol`, its overlap, dipoles and valence virtuals before the
    /// Boys localization.
    type ValenceStart = (
        PreparedBasis,
        ScfResult,
        Array2<f64>,
        [Array2<f64>; 3],
        Array2<f64>,
    );
    fn valence_start_of(mol: &Molecule, bs: &BasisSet, cfg: &RhfConfig) -> ValenceStart {
        let obs = PreparedBasis::new(mol, bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(&ParallelContext::default(), mol, &obs, op, &bounds, cfg).unwrap();
        let nocc = (mol.nelec() as usize) / 2;
        let s_ao = overlap(&obs);
        let c_all = retained_mos(rhf.mos_r()).unwrap();
        let start = valence_virtual_start((mol, &obs, bs), &c_all, nocc, &s_ao, solve_spd).unwrap();
        let dip = dipole(&obs, [0.0; 3]).unwrap();
        (obs, rhf, s_ao, dip, start.orbitals)
    }

    /// Largest coefficient difference between two sets of localized orbitals,
    /// each column of `a` matched to the column of `b` it overlaps most, up to
    /// sign (a difference linear in the rotation angle).
    fn worst_matched_column(a: &Array2<f64>, b: &Array2<f64>, s_ao: &Array2<f64>) -> f64 {
        let o = a.t().dot(&s_ao.dot(b));
        let mut worst = 0.0f64;
        for i in 0..o.nrows() {
            let j = (0..o.ncols())
                .max_by(|&p, &q| o[(i, p)].abs().total_cmp(&o[(i, q)].abs()))
                .unwrap();
            let sg = o[(i, j)].signum();
            for (x, y) in a.column(i).iter().zip(b.column(j)) {
                worst = worst.max((x - sg * y).abs());
            }
        }
        worst
    }

    /// The Newton stage reaches the maximum the sweeps go to: pyrazine's
    /// valence virtuals (6-31G, no ghosts) with the sweeps cut at three
    /// quarters of what they need, against sweeps run to convergence. The
    /// production build agrees with one or the other.
    ///
    /// Bar: the sweeps stop at a rotation of 1e-8 rad per sweep with the
    /// error falling by a factor ρ per sweep, so they are within about
    /// 1e-8/(1 − ρ) of the maximum, and N sweeps to fall from order 1 to
    /// 1e-8 give 1/(1 − ρ) ≈ N/18; `1e-8 N` leaves a factor of 18.
    #[test]
    fn newton_stage_reaches_the_jacobi_maximum_of_pyrazine_valence_virtuals() {
        let monomer: String = format!(
            "10\npyrazine B\n{}\n",
            PYRAZINE_B_GHOST_A
                .lines()
                .skip(12)
                .collect::<Vec<_>>()
                .join("\n")
        );
        let mol = Molecule::parse_xyz(&monomer, 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let cfg = RhfConfig::default().with_energy_conv(1e-10);
        let (obs, rhf, s_ao, dip, start) = valence_start_of(&mol, &bs, &cfg);
        assert_eq!(start.ncols(), 13, "10 sigma* and 3 pi* orbitals");
        let full = ferric_mo::boys::boys_localize(&start, &dip, 20_000);
        assert!(
            full.converged && full.iterations >= 8,
            "{}",
            full.iterations
        );
        let cut = full.iterations - full.iterations / 4;
        assert!(!ferric_mo::boys::boys_localize(&start, &dip, cut).converged);
        let newton = boys_localize_checked(&start, &dip, cut).unwrap();
        let dev = worst_matched_column(&newton.c_loc, &full.c_loc, &s_ao);
        let rel = boys_functional(&newton.c_loc, &dip) / boys_functional(&full.c_loc, &dip) - 1.0;
        eprintln!(
            "pyrazine VV: {} sweeps, or {cut} + {} Newton; orbitals {dev:.2e}, functional {rel:+.2e}",
            full.iterations, newton.newton_iters
        );
        assert!(newton.newton_iters > 0);
        assert!(rel.abs() < 1e-12, "functional differs by {rel:+.2e}");
        assert!(dev < 1e-8 * full.iterations.max(100) as f64, "{dev:.2e}");
        let vv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let built = vv.c_vloc.slice(s![.., ..13]).to_owned();
        assert!(boys_functional(&built, &dip) >= boys_functional(&full.c_loc, &dip) - 1e-9);
    }

    /// Valence virtuals whose sweeps converge are the plain sweeps' bit for
    /// bit (benzene, against the frozen column sweep), through the production
    /// build.
    #[test]
    fn converged_valence_virtuals_are_the_plain_sweeps_bit_for_bit() {
        let (mol, obs, bs, rhf) = rhf_631g("benzene.xyz");
        let nocc = (mol.nelec() as usize) / 2;
        let c_all = retained_mos(rhf.mos_r()).unwrap();
        let s_ao = overlap(&obs);
        let start = valence_virtual_start((&mol, &obs, &bs), &c_all, nocc, &s_ao, solve_spd)
            .unwrap()
            .orbitals;
        let dip = dipole(&obs, [0.0; 3]).unwrap();
        let plain = boys_column_oracle(&start, &dip, LMP2_BOYS_MAX_SWEEPS);
        assert!(plain.converged && plain.iterations > 1);
        let vv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let built = vv.c_vloc.slice(s![.., ..vv.n_valence]).to_owned();
        assert_eq!(bits(&built), bits(&plain.c_loc));
    }

    /// The reported failure: pyrazine B with ghost A, aug-cc-pVDZ, RI-JK. The
    /// sweeps do not converge in 200; the Newton stage does, to a stationary
    /// point at least as high, reproducibly, in the same span.
    #[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
    #[test]
    fn stalled_pyrazine_valence_virtuals_converge_through_the_newton_stage() {
        let mol = Molecule::parse_xyz(PYRAZINE_B_GHOST_A, 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("aug-cc-pvdz").unwrap();
        let jk = || ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap();
        let cfg = RhfConfig::default()
            .with_df_j_aux(jk())
            .with_df_k_aux(jk())
            .with_max_iter(400)
            .with_density_conv(1e-9);
        let (_obs, _rhf, s_ao, dip, start) = valence_start_of(&mol, &bs, &cfg);
        let plain = ferric_mo::boys::boys_localize(&start, &dip, LMP2_BOYS_MAX_SWEEPS);
        assert!(!plain.converged, "the sweeps converge: nothing is tested");
        let r = boys_localize_checked(&start, &dip, LMP2_BOYS_MAX_SWEEPS).unwrap();
        let gain = boys_functional(&r.c_loc, &dip) - boys_functional(&plain.c_loc, &dip);
        let moved = worst_matched_column(&plain.c_loc, &r.c_loc, &s_ao);
        eprintln!(
            "pyrazine B + ghost A: {} valence virtuals, {} Newton iterations, functional \
             {gain:+.3e} Bohr^2 above the last sweep, orbitals moved {moved:.2e}",
            start.ncols(),
            r.newton_iters
        );
        assert!(r.newton_iters > 0 && gain > -1e-9);
        // same input, same bits
        let again = boys_localize_checked(&start, &dip, LMP2_BOYS_MAX_SWEEPS).unwrap();
        assert_eq!(bits(&r.c_loc), bits(&again.c_loc));
        // a stationary point: more sweeps from it have nothing to do
        let polish = ferric_mo::boys::boys_localize(&r.c_loc, &dip, 1);
        let dev = worst_matched_column(&polish.c_loc, &r.c_loc, &s_ao);
        assert!(dev < 1e-7, "one more sweep moves the orbitals by {dev:.2e}");
        // still orthonormal, in the span of the start
        let p = start.t().dot(&s_ao.dot(&r.c_loc));
        let ptp = p.t().dot(&p) - Array2::<f64>::eye(start.ncols());
        assert!(ptp.iter().all(|v| v.abs() < 1e-10));
    }

    /// The core subshells dropped for an ECP hold exactly its electrons, for
    /// every ECP the bundled sets put on an element STO-3G covers, and are
    /// tighter than every shell of the same l that stays.
    #[test]
    fn ecp_core_shells_hold_the_ecp_electrons() {
        let min_bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for name in ["aug-cc-pvdz-pp", "def2-svp"] {
            let bs = ferric_core::basis::bundled(name).unwrap();
            for z in 1..=54 {
                let all = min_bs.for_element(z).unwrap();
                let kept = minimal_valence_shells(z, all, &bs).unwrap();
                let nf = |v: &[ferric_core::basis::Shell]| -> usize {
                    v.iter().map(|s| (2 * s.l + 1) as usize).sum()
                };
                let n_core = bs.ecp_for_element(z).map_or(0, |e| e.n_core);
                assert_eq!(2 * (nf(all) - nf(&kept)), n_core as usize, "{name} Z={z}");
                if n_core == 0 {
                    assert_eq!(kept.as_slice(), all);
                } else {
                    seen.insert(n_core);
                }
                let top = |s: &ferric_core::basis::Shell| {
                    s.exponents.iter().fold(0.0f64, |m, &e| m.max(e))
                };
                for d in all.iter().filter(|s| !kept.contains(s)) {
                    assert!(kept.iter().all(|k| k.l != d.l || top(k) < top(d)));
                }
            }
        }
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [10, 28]);
        assert!(ecp_core_subshells(12).is_none());
    }

    /// HBr (10-electron ECP) and HI (28) in aug-cc-pVDZ-PP have one valence
    /// virtual, the σ*, and the whole VV-HV space is the complement of the
    /// occupieds: `C_v C_vᵀ + C_o C_oᵀ = S⁻¹`. HBr all-electron (aug-cc-pVDZ)
    /// has the same count. A molecule the ECP was not applied to is refused.
    #[test]
    fn valence_virtual_count_on_ecp_atoms() {
        for (sym, r, basis, n_core) in [
            ("Br", 1.414, "aug-cc-pvdz-pp", 10),
            ("I", 1.609, "aug-cc-pvdz-pp", 28),
            ("Br", 1.414, "aug-cc-pvdz", 0),
        ] {
            let bs = ferric_core::basis::bundled(basis).unwrap();
            let bare =
                Molecule::parse_xyz(&format!("2\nHX\n{sym} 0 0 0\nH 0 0 {r}\n"), 0, 1).unwrap();
            let mut mol = bare.clone();
            mol.apply_ecp(&bs);
            assert_eq!(mol.atoms[0].n_core_ecp, n_core);
            let obs = PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let bounds = SchwarzBounds::compute(op, &obs).unwrap();
            let cfg = RhfConfig::default().with_energy_conv(1e-10);
            let rhf =
                solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
            let vv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
            assert_eq!(vv.n_valence, 1, "H{sym}/{basis}");
            let nocc = (mol.nelec() as usize) / 2;
            assert_eq!(vv.n_valence + vv.n_hard + nocc, obs.nbasis());
            let s_ao = overlap(&obs);
            let c_o = rhf.mos_r().slice(s![.., ..nocc]).to_owned();
            let p = c_o.dot(&c_o.t()) + vv.c_vloc.dot(&vv.c_vloc.t());
            let dev = max_abs_dev(&p.dot(&s_ao), &Array2::eye(obs.nbasis()));
            assert!(
                dev < 1e-9,
                "H{sym}/{basis}: resolution of identity {dev:.2e}"
            );
            // the σ* has its centroid on the bond axis
            let dip = dipole(&obs, [0.0; 3]).unwrap();
            let sigma = vv.c_vloc.slice(s![.., ..1]).to_owned();
            for d in &dip[..2] {
                assert!(column_expectations(d, &sigma)[0].abs() < 1e-6);
            }
            if n_core > 0 {
                let e = cross_overlap_with_minimal(&bare, &obs, &bs)
                    .unwrap_err()
                    .to_string();
                assert!(e.contains("apply_ecp"), "{e}");
            }
        }
    }

    /// λ-Boys exactness anchors on C4/6-31G (frozen core 4, cc-pvdz-ri):
    ///
    /// * `lambda_boys = 0` is the plain-Boys localized space bit for bit;
    /// * λ = 10 really rotates (sweeps ≥ 1, G rises, F_oo more diagonal);
    /// * at ε = 0 the energy is invariant: λ = 10 and λ = 0 agree with each
    ///   other and with canonical RI-MP2 to 1e-12 Ha. Both solves run at the
    ///   strict PCG tolerance (relres 1e-11), where the Hylleraas solver
    ///   error, second order in the residual, is ~1e-22·‖J‖²/λ_min; what is
    ///   left is summation-order rounding on a ~0.4 Ha sum, ~1e-14.
    ///
    /// Measured (2026-11-18): λ10 − λ0 = 2.9e-14 Ha, λ10 − canonical 8.8e-15
    /// Ha; λ-Boys ran 7 sweeps. Mutations seen to fail here (2026-11-18): the
    /// angle built with −λ, or with the F term dropped (the optimiser output
    /// stops being the λ-Boys optimum); the coefficients left unrotated
    /// (F_oo not more diagonal); U accumulated with the wrong sign in one
    /// column (non-orthogonal C: the ε = 0 energy assertion fails).
    #[test]
    fn lambda_boys_is_inert_at_eps_zero_and_plain_boys_at_lambda_zero() {
        let (mol, obs, bs, rhf) = c4_631g();
        let vvhv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let plain = localized_spaces(&mol, &obs, &rhf, 4, &vvhv).unwrap();
        let l0 = localized_spaces_lambda(&mol, &obs, &rhf, 4, &vvhv, 0.0).unwrap();
        assert_eq!(l0.c_locc, plain.c_locc);
        assert_eq!(l0.f_oo, plain.f_oo);
        assert_eq!(l0.occ_centers, plain.occ_centers);
        assert_eq!(l0.lambda_boys.sweeps, 0);
        // ε = 0 invariance
        let aux = ferric_core::basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux).unwrap();
        let run = |lam: f64, reference: bool| {
            let cfg = AmplitudeLmp2Config {
                eps: 0.0,
                frozen_core: 4,
                cg_rtol: Some(LMP2_CG_RTOL_STRICT),
                compute_reference: reference,
                lambda_boys: lam,
                ..Default::default()
            };
            amplitude_lmp2_with_virtuals(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &cfg, &vvhv)
                .unwrap()
        };
        let r0 = run(0.0, true);
        let r10 = run(10.0, false);
        eprintln!(
            "C4/6-31G eps=0: lambda10-lambda0 {:.3e}, lambda10-canonical {:.3e}, lambda0-canonical {:.3e}; {:?}",
            r10.e_corr - r0.e_corr,
            r10.e_corr - r0.e_corr_canonical_ri,
            r0.e_corr - r0.e_corr_canonical_ri,
            r10.lambda_boys
        );
        assert_eq!(r10.lambda_boys.lambda, 10.0);
        assert!(
            (r10.e_corr - r0.e_corr).abs() < 1e-12,
            "λ changed the ε = 0 energy: {} vs {}",
            r10.e_corr,
            r0.e_corr
        );
        assert!(
            (r10.e_corr - r0.e_corr_canonical_ri).abs() < 1e-12,
            "λ = 10 at ε = 0 vs canonical: {} vs {}",
            r10.e_corr,
            r0.e_corr_canonical_ri
        );
        let l10 = localized_spaces_lambda(&mol, &obs, &rhf, 4, &vvhv, 10.0).unwrap();
        let rep = l10.lambda_boys;
        assert!(
            rep.sweeps >= 1 && rep.objective_end > rep.objective_start,
            "{rep:?}"
        );
        let off = |f: &Array2<f64>| {
            let mut s = 0.0;
            for i in 0..f.nrows() {
                for j in 0..f.ncols() {
                    if i != j {
                        s += f[(i, j)] * f[(i, j)];
                    }
                }
            }
            s
        };
        assert!(
            off(&l10.f_oo) < off(&plain.f_oo),
            "{} vs {}",
            off(&l10.f_oo),
            off(&plain.f_oo)
        );
    }

    /// B1 anchor: the one-Cholesky multi-RHS `solve_spd` reproduces the
    /// frozen per-column-LU oracle on C4/6-31G's projected-minimal system
    /// (≤ 1e-10 relative), and the VV-HV space built on it matches the
    /// oracle-built space ([`assert_vvhv_spaces_match`]: same hard-virtual
    /// subset in the same order — before the near-tie pivot rule, four tied
    /// columns swapped order here — same hard columns, same valence span and
    /// Boys functional) and passes the orthonormality/span check.
    #[test]
    fn solve_spd_cholesky_matches_lu_oracle_and_vvhv_is_unchanged() {
        let (mol, obs, bs, rhf) = c4_631g();
        let s = overlap(&obs);
        let (s_x, _) = cross_overlap_with_minimal(&mol, &obs, &bs).unwrap();
        let new = solve_spd(&s, &s_x).unwrap();
        let old = solve_spd_lu_oracle(&s, &s_x).unwrap();
        let scale = old.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let dev = (&new - &old).iter().fold(0.0f64, |m, x| m.max(x.abs())) / scale;
        assert!(dev <= 1e-10, "solve_spd vs LU oracle: {dev:.3e}");

        assert_vvhv_matches_lu_oracle(&mol, &obs, &bs, &rhf);
    }

    /// Two VV-HV spaces from the SAME RHF built by two code paths agree:
    /// same shape, block sizes and hard-virtual subset/pivot order, and
    /// [`compare_vvhv_spaces`] matches (strict hard columns; valence span and
    /// Boys functional, see there for why not valence columns).
    fn assert_vvhv_spaces_match(
        obs: &PreparedBasis,
        new: (&VvHv, &[usize]),
        old: (&VvHv, &[usize]),
        what: &str,
    ) {
        let ((v_new, h_new), (v_old, h_old)) = (new, old);
        assert_eq!(v_new.c_vloc.dim(), v_old.c_vloc.dim(), "{what}: shape");
        assert_eq!(
            (v_new.n_valence, v_new.n_hard),
            (v_old.n_valence, v_old.n_hard),
            "{what}: block sizes"
        );
        assert!(
            v_new.n_hard > 0 && v_new.n_valence > 0,
            "{what}: an empty block makes the test vacuous"
        );
        assert_eq!(h_new, h_old, "{what}: hard-virtual subset/order differs");
        let d = compare_vvhv_spaces(obs, v_new, v_old);
        assert!(d.matches(), "{what}: {d:?}");
    }

    /// The VV-HV space built on the Cholesky `solve_spd` against the one
    /// built on the frozen LU oracle ([`assert_vvhv_spaces_match`]: same
    /// hard-virtual subset in the same pivot order, same hard columns, same
    /// valence span and Boys functional), plus the orthonormality/span check.
    fn assert_vvhv_matches_lu_oracle(
        mol: &Molecule,
        obs: &PreparedBasis,
        bs: &BasisSet,
        rhf: &ScfResult,
    ) {
        for hard in [HardSet::AtomComplement, HardSet::PivotedAos] {
            let build =
                |solve| build_vvhv_traced(mol, obs, bs, rhf, rhf.fock_r(), solve, hard).unwrap();
            let (v_new, h_new) = build(solve_spd as SpdSolve);
            let (v_old, h_old) = build(solve_spd_lu_oracle);
            let what = format!("LU oracle, {hard:?}");
            assert_vvhv_spaces_match(obs, (&v_new, &h_new), (&v_old, &h_old), &what);
            let nocc = (mol.nelec() as usize) / 2;
            let (o, sp) = check_vvhv(obs, rhf, nocc, &v_new.c_vloc);
            assert!(
                o <= 1e-8 && sp <= 1e-8,
                "VV-HV check, {hard:?}: orth {o:.2e} span {sp:.2e}"
            );
        }
    }

    /// B1 oracle on symmetric non-alkanes, where symmetry-equivalent hard
    /// candidates (water's two H, benzene's six CH) tie exactly: with the
    /// near-tie rule the Cholesky- and LU-built spaces select the same
    /// hard-virtual subset in the same order.
    #[test]
    fn vvhv_matches_lu_oracle_on_symmetric_molecules() {
        for xyz in ["water.xyz", "benzene.xyz"] {
            let (mol, obs, bs, rhf) = rhf_631g(xyz);
            assert_vvhv_matches_lu_oracle(&mol, &obs, &bs, &rhf);
        }
    }

    /// Near-ties (within PIVOT_TIE_RTOL relative) go to the LOWEST index,
    /// so a last-bit perturbation cannot move the pivot; a real gap still
    /// wins; eliminated (-inf) entries are never chosen.
    #[test]
    fn select_pivot_breaks_near_ties_toward_the_lowest_index() {
        let tie = [1.0, 2.0, 2.0 * (1.0 + 1e-14), 0.5];
        assert_eq!(select_pivot(&tie).0, 1);
        let mut flipped = tie;
        flipped.swap(1, 2);
        assert_eq!(select_pivot(&flipped).0, 1);
        assert_eq!(select_pivot(&[1.0, 2.0, 2.0 + 1e-6]).0, 2);
        assert_eq!(select_pivot(&[f64::NEG_INFINITY, 0.3, 0.3]).0, 1);
    }

    /// Byte-identity guard for the ferric-pbc seam: the closure form with
    /// the Euclidean distance reproduces `pair_gate_keep` exactly (mask and
    /// count), across thresholds that gate some but not all pairs.
    #[test]
    fn pair_gate_keep_with_euclid_is_bitwise_pair_gate_keep() {
        let no = 6;
        let centers = Array2::from_shape_fn((no, 3), |(i, x)| 1.7 * i as f64 + 0.3 * x as f64);
        let spreads: Vec<f64> = (0..no).map(|i| 0.8 + 0.1 * i as f64).collect();
        let mut seen_partial = false;
        for eps in [0.0, 1e-6, 1e-4, 1e-2] {
            let a = pair_gate_keep(&centers, &spreads, no, eps, 0.7);
            let b = pair_gate_keep_with(
                |i, j| {
                    (0..3)
                        .map(|x| (centers[(i, x)] - centers[(j, x)]).powi(2))
                        .sum()
                },
                &spreads,
                no,
                eps,
                0.7,
            );
            assert_eq!(a, b, "eps {eps}");
            seen_partial |= a.1 > 0 && a.1 < no * (no - 1) / 2;
        }
        assert!(
            seen_partial,
            "no threshold gated a strict subset; the test is vacuous"
        );
    }

    // -----------------------------------------------------------------------
    // T018 constant-factor fixes (2026-11-06): FROZEN pre-fix oracles. Each is
    // a verbatim copy of the code the fix replaced, so every new path is
    // compared against the old one in the same process (no golden numbers).
    // -----------------------------------------------------------------------

    /// FROZEN pre-2026-11-06 `solve_spd`: one Cholesky, then one BLAS2
    /// forward/back solve per right-hand side.
    fn solve_spd_percol_oracle(
        a: &Array2<f64>,
        b: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        use ndarray_linalg::{FactorizeC, SolveC, UPLO};
        let f = a
            .factorizec(UPLO::Lower)
            .map_err(|e| FerricError::General(format!("oracle Cholesky: {e}")))?;
        let mut out = Array2::<f64>::zeros((a.nrows(), b.ncols()));
        for (c, mut oc) in out.columns_mut().into_iter().enumerate() {
            let col = f
                .solvec(&b.column(c))
                .map_err(|e| FerricError::General(format!("oracle solve: {e}")))?;
            oc.assign(&col);
        }
        Ok(out)
    }

    /// FROZEN pre-2026-11-06 `boys_localize`: the Jacobi sweep rotating two
    /// stride-nocc COLUMNS of a row-major (nbas, nocc) array.
    fn boys_column_oracle(
        c_occ: &Array2<f64>,
        dip: &[Array2<f64>; 3],
        max_iter: usize,
    ) -> ferric_mo::boys::BoysResult {
        let nbas = c_occ.nrows();
        let nocc = c_occ.ncols();
        let mut c = c_occ.to_owned();
        let mut d: [Array2<f64>; 3] = std::array::from_fn(|alpha| {
            let dip_c: Array2<f64> = dip[alpha].dot(&c);
            c.t().dot(&dip_c)
        });
        let mut converged = false;
        let mut iterations = 0;
        'outer: for _sweep in 0..max_iter {
            iterations += 1;
            let mut max_theta: f64 = 0.0;
            for i in 0..nocc {
                for j in (i + 1)..nocc {
                    let mut big_a = 0.0_f64;
                    let mut big_b = 0.0_f64;
                    for dm in d.iter() {
                        let da = dm[(i, i)] - dm[(j, j)];
                        let oa = dm[(i, j)];
                        big_a += da * da / 4.0 - oa * oa;
                        big_b += oa * da;
                    }
                    let theta = f64::atan2(-big_b, big_a) / 4.0;
                    if theta.abs() > max_theta {
                        max_theta = theta.abs();
                    }
                    if theta.abs() < 1e-12 {
                        continue;
                    }
                    let cos_t = theta.cos();
                    let sin_t = theta.sin();
                    for mu in 0..nbas {
                        let ci = c[(mu, i)];
                        let cj = c[(mu, j)];
                        c[(mu, i)] = cos_t * ci - sin_t * cj;
                        c[(mu, j)] = sin_t * ci + cos_t * cj;
                    }
                    for dm in d.iter_mut() {
                        for p in 0..nocc {
                            let dpi = dm[(p, i)];
                            let dpj = dm[(p, j)];
                            dm[(p, i)] = cos_t * dpi - sin_t * dpj;
                            dm[(p, j)] = sin_t * dpi + cos_t * dpj;
                        }
                        for p in 0..nocc {
                            let dip_val = dm[(i, p)];
                            let djp = dm[(j, p)];
                            dm[(i, p)] = cos_t * dip_val - sin_t * djp;
                            dm[(j, p)] = sin_t * dip_val + cos_t * djp;
                        }
                    }
                }
            }
            if max_theta < 1e-8 {
                converged = true;
                break 'outer;
            }
        }
        let mut centers = Array2::zeros((nocc, 3));
        for i in 0..nocc {
            for alpha in 0..3 {
                centers[(i, alpha)] = d[alpha][(i, i)];
            }
        }
        ferric_mo::boys::BoysResult {
            c_loc: c,
            centers,
            iterations,
            converged,
            newton_iters: 0,
            maximum_unconfirmed: None,
        }
    }

    /// FROZEN pre-2026-11-06 `build_vvhv_traced` (with the frozen per-column
    /// solve and Boys): per-candidate BLAS2 spread weights and the FULL
    /// n_h × n_h hard-virtual Fock.
    fn build_vvhv_pre_fix_oracle(
        mol: &Molecule,
        obs: &PreparedBasis,
        obs_bs: &BasisSet,
        rhf: &ScfResult,
    ) -> Result<(VvHv, Vec<usize>), FerricError> {
        let s = overlap(obs);
        let nao = obs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let c_occ_all = rhf.mos_r().slice(s![.., ..nocc_total]).to_owned();
        let (s_x, nmin) = cross_overlap_with_minimal(mol, obs, obs_bs)?;
        let t = solve_spd_percol_oracle(&s, &s_x)?;
        let q_occ = c_occ_all.dot(&c_occ_all.t().dot(&s));
        let tv = &t - &q_occ.dot(&t);
        let n_l = nmin - nocc_total;
        let dip = dipole(obs, [0.0, 0.0, 0.0])?;
        let c_l = if n_l > 0 {
            let cl = canonical_orth(&tv, &s, n_l)?;
            boys_column_oracle(&cl, &dip, 200).c_loc
        } else {
            Array2::<f64>::zeros((nao, 0))
        };
        let n_h = nao - nocc_total - n_l;
        let mut hard_aos = Vec::with_capacity(n_h);
        let c_h = if n_h > 0 {
            let mut c_e = Array2::<f64>::zeros((nao, nocc_total + n_l));
            c_e.slice_mut(s![.., ..nocc_total]).assign(&c_occ_all);
            c_e.slice_mut(s![.., nocc_total..]).assign(&c_l);
            let proj = c_e.dot(&c_e.t().dot(&s));
            let mut x = Array2::<f64>::eye(nao);
            x -= &proj;
            let sx = s.dot(&x);
            let mut keep_cols = Vec::new();
            for c in 0..nao {
                let nrm2 = x.column(c).dot(&sx.column(c));
                if nrm2 > 1e-8 {
                    keep_cols.push((c, nrm2.sqrt()));
                }
            }
            let mut xn = Array2::<f64>::zeros((nao, keep_cols.len()));
            let mut parents = Vec::with_capacity(keep_cols.len());
            let a2a = obs.ao_to_atom();
            for (k, &(c, nrm)) in keep_cols.iter().enumerate() {
                xn.column_mut(k).assign(&(x.column(c).mapv(|v| v / nrm)));
                parents.push(a2a[c]);
            }
            let r2 = r2_moment(obs, [0.0; 3])?;
            let ncand = xn.ncols();
            let mut w = vec![0.0f64; ncand];
            for (k, wk) in w.iter_mut().enumerate() {
                let col = xn.column(k);
                let r2v = col.dot(&r2.dot(&col));
                let mut c2 = 0.0;
                for dm in dip.iter() {
                    let d = col.dot(&dm.dot(&col));
                    c2 += d * d;
                }
                *wk = 1.0 / (r2v - c2).max(1e-6);
            }
            let wmax2 = w.iter().fold(0.0f64, |m, &x| m.max(x)).powi(2);
            let mut ov = xn.t().dot(&s.dot(&xn));
            for r in 0..ncand {
                for c in 0..ncand {
                    ov[(r, c)] *= w[r] * w[c] / wmax2;
                }
            }
            let piv = pivoted_cholesky_order(&ov, n_h)?;
            let mut sel = Array2::<f64>::zeros((nao, n_h));
            let mut sel_parents = Vec::with_capacity(n_h);
            for (k, &p) in piv.iter().enumerate() {
                sel.column_mut(k).assign(&xn.column(p));
                sel_parents.push(parents[p]);
                hard_aos.push(keep_cols[p].0);
            }
            let mut ch = orthonormal_hard_virtuals(&sel, &s)?;
            let f_ao = rhf.fock_r();
            let fh = ch.t().dot(&f_ao.dot(&ch));
            let mut by_atom: HashMap<usize, Vec<usize>> = HashMap::new();
            for (k, &a) in sel_parents.iter().enumerate() {
                by_atom.entry(a).or_default().push(k);
            }
            for idx in by_atom.values() {
                let m = idx.len();
                let mut blk = Array2::<f64>::zeros((m, m));
                for (r, &ir) in idx.iter().enumerate() {
                    for (c, &ic) in idx.iter().enumerate() {
                        blk[(r, c)] = fh[(ir, ic)];
                    }
                }
                let (_, u) = eigh_dc(&blk, Uplo::Lower)?;
                let cols: Vec<ndarray::Array1<f64>> =
                    idx.iter().map(|&ic| ch.column(ic).to_owned()).collect();
                for (cnew, &ic) in idx.iter().enumerate() {
                    let mut acc = ndarray::Array1::<f64>::zeros(nao);
                    for (r, col) in cols.iter().enumerate() {
                        acc.scaled_add(u[(r, cnew)], col);
                    }
                    ch.column_mut(ic).assign(&acc);
                }
            }
            ch
        } else {
            Array2::<f64>::zeros((nao, 0))
        };
        let mut c_vloc = Array2::<f64>::zeros((nao, n_l + n_h));
        c_vloc.slice_mut(s![.., ..n_l]).assign(&c_l);
        c_vloc.slice_mut(s![.., n_l..]).assign(&c_h);
        Ok((
            VvHv {
                c_vloc,
                n_valence: n_l,
                n_hard: n_h,
                maximum_unconfirmed: false,
                ranked_hard: None,
                hard_atom: Vec::new(),
            },
            hard_aos,
        ))
    }

    /// FROZEN pre-2026-11-06 `localized_spaces`: per-orbital BLAS2 spreads
    /// and centroids, column-sweep Boys.
    fn localized_spaces_pre_fix_oracle(
        mol: &Molecule,
        obs: &PreparedBasis,
        rhf: &ScfResult,
        frozen_core: usize,
        vvhv: &VvHv,
    ) -> LocalizedSpaces {
        let nocc_total = (mol.nelec() as usize) / 2;
        let no = nocc_total - frozen_core;
        let c_occ_can = rhf
            .mos_r()
            .slice(s![.., frozen_core..nocc_total])
            .to_owned();
        let dip = dipole(obs, [0.0, 0.0, 0.0]).unwrap();
        let boys = boys_column_oracle(&c_occ_can, &dip, 200);
        let c_locc = boys.c_loc;
        let occ_centers = boys.centers;
        let r2 = r2_moment(obs, [0.0; 3]).unwrap();
        let mut occ_spreads = Vec::with_capacity(no);
        for i in 0..no {
            let col = c_locc.column(i);
            let r2v = col.dot(&r2.dot(&col));
            let c2: f64 = (0..3).map(|x| occ_centers[(i, x)].powi(2)).sum();
            occ_spreads.push((r2v - c2).max(1e-10).sqrt());
        }
        let c_vloc = vvhv.c_vloc.clone();
        let nv = c_vloc.ncols();
        let mut virt_centers = Array2::<f64>::zeros((nv, 3));
        for a in 0..nv {
            let col = c_vloc.column(a);
            for (x, dm) in dip.iter().enumerate() {
                virt_centers[(a, x)] = col.dot(&dm.dot(&col));
            }
        }
        let f_ao = rhf.fock_r();
        let f_oo = c_locc.t().dot(&f_ao.dot(&c_locc));
        let f_vv = c_vloc.t().dot(&f_ao.dot(&c_vloc));
        LocalizedSpaces {
            c_locc,
            c_vloc,
            f_oo,
            f_vv: f_vv.into(),
            occ_centers,
            occ_spreads,
            virt_centers,
            no,
            nv,
            lambda_boys: ferric_mo::boys::LambdaBoysReport::default(),
            near: Default::default(),
        }
    }

    fn max_abs_dev(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        assert_eq!(a.dim(), b.dim());
        a.iter()
            .zip(b.iter())
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
    }

    fn bits(a: &Array2<f64>) -> Vec<u64> {
        a.iter().map(|x| x.to_bits()).collect()
    }

    /// Fixes (a) spread-weight GEMMs + multi-RHS `solve_spd` and (c) the
    /// atom-diagonal hard-virtual Fock blocks reproduce the frozen pre-fix
    /// VV-HV space with its pivoted hard set ([`assert_vvhv_spaces_match`]: the SAME hard-virtual
    /// subset in the same pivot order, the same hard columns to ≤ 1e-10, and
    /// the same valence span and Boys functional), on an alkane (C8) and on
    /// molecules with exact symmetry ties (water, benzene).
    #[test]
    fn vvhv_matches_the_pre_cubic_fix_oracle() {
        for xyz in ["alkane_8.xyz", "water.xyz", "benzene.xyz"] {
            let (mol, obs, bs, rhf) = rhf_631g(xyz);
            let (v_new, h_new) = build_vvhv_traced(
                &mol,
                &obs,
                &bs,
                &rhf,
                rhf.fock_r(),
                solve_spd,
                HardSet::PivotedAos,
            )
            .unwrap();
            let (v_old, h_old) = build_vvhv_pre_fix_oracle(&mol, &obs, &bs, &rhf).unwrap();
            assert_vvhv_spaces_match(&obs, (&v_new, &h_new), (&v_old, &h_old), xyz);
        }
    }

    /// Fix (a) in `localized_spaces` (GEMM spreads/centroids) and the
    /// row-major Boys sweep, on the SAME VV-HV input: Boys orbitals,
    /// centroids and both Fock blocks are BITWISE the pre-fix ones (Boys is
    /// a pure layout change; the Fock GEMMs are untouched), the spreads and
    /// virtual centroids agree to ≤ 1e-12 (summation order only).
    #[test]
    fn localized_spaces_match_the_pre_cubic_fix_oracle() {
        let (mol, obs, bs, rhf) = rhf_631g("alkane_8.xyz");
        let vvhv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let new = localized_spaces(&mol, &obs, &rhf, 8, &vvhv).unwrap();
        let old = localized_spaces_pre_fix_oracle(&mol, &obs, &rhf, 8, &vvhv);
        assert_eq!(bits(&new.c_locc), bits(&old.c_locc), "Boys orbitals");
        assert_eq!(new.c_locc.strides(), old.c_locc.strides(), "Boys layout");
        assert_eq!(bits(&new.occ_centers), bits(&old.occ_centers));
        assert_eq!(bits(&new.f_oo), bits(&old.f_oo));
        assert_eq!(bits(&new.f_vv), bits(&old.f_vv));
        let ds = new
            .occ_spreads
            .iter()
            .zip(&old.occ_spreads)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let dc = max_abs_dev(&new.virt_centers, &old.virt_centers);
        eprintln!("spreads dev {ds:.2e} virt_centers dev {dc:.2e}");
        assert!(
            ds <= 1e-12 && dc <= 1e-12,
            "spreads {ds:.2e} centers {dc:.2e}"
        );
    }

    /// The row-major Boys sweep is bitwise the column sweep (orbitals,
    /// centers, sweep count) on the canonical occupieds and on a canonical
    /// virtual block (VV-HV's valence virtuals are already Boys-localized
    /// and would converge in one sweep, which tests nothing).
    #[test]
    fn boys_row_sweep_is_bitwise_the_column_sweep() {
        let (mol, obs, _bs, rhf) = rhf_631g("alkane_8.xyz");
        let nocc = (mol.nelec() as usize) / 2;
        let dip = dipole(&obs, [0.0; 3]).unwrap();
        let occ = rhf.mos_r().slice(s![.., ..nocc]).to_owned();
        let virt = rhf.mos_r().slice(s![.., nocc..nocc + 24]).to_owned();
        for c in [occ, virt] {
            let a = ferric_mo::boys::boys_localize(&c, &dip, 200);
            let b = boys_column_oracle(&c, &dip, 200);
            assert!(a.iterations > 1, "no rotation happened: vacuous");
            assert_eq!(a.iterations, b.iterations);
            assert_eq!(a.converged, b.converged);
            assert_eq!(bits(&a.c_loc), bits(&b.c_loc));
            assert_eq!(bits(&a.centers), bits(&b.centers));
        }
    }

    /// Fix (d): the eigenvalues-only λ_min bound equals the former full-eigh
    /// one to ≤ 1e-13 relative on a real C8 Fock pair (and is positive).
    #[test]
    fn lambda_bound_from_eigvalsh_matches_full_eigh() {
        let (mol, obs, bs, rhf) = rhf_631g("alkane_8.xyz");
        let vvhv = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let sp = localized_spaces(&mol, &obs, &rhf, 8, &vvhv).unwrap();
        let new = operator_lambda_min_lower_bound(&sp.f_oo, &sp.f_vv).unwrap();
        let (eo, _) = eigh_dc(&sp.f_oo, Uplo::Lower).unwrap();
        let (ev, _) = eigh_dc(&sp.f_vv, Uplo::Lower).unwrap();
        let old = 2.0 * (ev[0] - eo[eo.len() - 1]);
        eprintln!("lambda new {new:.17e} old {old:.17e}");
        assert!(old > 0.0);
        assert!(
            ((new - old) / old).abs() <= 1e-13,
            "lambda {new:.17e} vs {old:.17e}"
        );
    }

    /// Whatever signs an orbital comes with, it leaves with one, also where symmetry makes
    /// its two largest elements equal up to rounding.
    #[test]
    fn signs_do_not_follow_the_input() {
        let want = ndarray::array![[0.7, 0.1], [-0.7, 0.9], [0.1, -0.2]];
        for (x, y) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
            for noise in [-1e-9, 1e-9] {
                let mut c = &want * &ndarray::array![x, y];
                c[(1, 0)] *= 1.0 + noise;
                let c = fix_signs(c);
                assert!((&c - &want).iter().all(|d| d.abs() < 1e-8), "{c}");
            }
        }
    }

    fn same_orbital(a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> bool {
        a == b || a == -&b
    }

    /// The estimates of the other gate depend on the numbers of the virtuals.
    fn exact_gate() -> crate::lmp2_direct::DirectConfig {
        crate::lmp2_direct::DirectConfig {
            exact_gate: true,
            ..crate::lmp2_direct::DirectConfig::production()
        }
    }

    /// [`VvHv::sorted`] on C8H18/6-31G: a relabelling within each block, the
    /// same integral-direct LMP2 energy as the unsorted space to 1e-12 Ha
    /// (tight CG, so the two differ by summation round-off only), and longer
    /// column runs in the PCG gathers.
    #[test]
    fn sorted_virtuals_keep_the_energy_and_lengthen_the_gather_runs() {
        use crate::lmp2_direct::{
            amplitude_lmp2_direct_with_virtuals, assemble_ragged_direct_local,
        };
        let (mol, obs, bs, rhf) = rhf_631g("alkane_8.xyz");
        let aux_bs = ferric_core::basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let plain = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let sorted = plain.clone().sorted(&mol, &obs).unwrap();

        assert_eq!(sorted.n_valence, plain.n_valence);
        let nl = plain.n_valence;
        let mut taken = vec![false; plain.c_vloc.ncols()];
        let mut moved = 0;
        for (k, col) in sorted.c_vloc.columns().into_iter().enumerate() {
            let old = (0..taken.len())
                .find(|&a| !taken[a] && same_orbital(plain.c_vloc.column(a), col))
                .expect("every sorted column is an input column, up to its sign");
            taken[old] = true;
            assert_eq!(old < nl, k < nl, "column {old} left its block");
            moved += usize::from(old != k);
        }
        assert!(moved > 0, "the input was already sorted: vacuous");

        let cfg = AmplitudeLmp2Config {
            eps: 1e-3,
            frozen_core: 8,
            pair_gate_cal: Some(0.7),
            ..AmplitudeLmp2Config::strict_cg()
        };
        let dcfg = exact_gate();
        let run = |v: &VvHv| {
            let (r, _) =
                amplitude_lmp2_direct_with_virtuals(&mol, &obs, &dfbs, op, &rhf, &cfg, &dcfg, v)
                    .unwrap();
            assert!(r.cg_converged);
            let sp = localized_spaces(&mol, &obs, &rhf, 8, v).unwrap();
            let gate = cfg.pair_gate_cal;
            let (rg, _, _) = assemble_ragged_direct_local(
                &mol,
                &obs,
                &dfbs,
                op,
                &sp,
                cfg.cutoff(),
                1.0,
                gate,
                &dcfg,
            )
            .unwrap();
            (r.e_corr, crate::ragged::mean_gather_run(&rg))
        };
        let ((e0, run0), (e1, run1)) = (run(&plain), run(&sorted));
        eprintln!("E {e0:.14} {e1:.14}; mean gather run {run0:.2} -> {run1:.2}");
        assert!((e1 - e0).abs() <= 1e-12, "order moved E by {:.3e}", e1 - e0);
        assert!(run1 > run0, "runs {run0:.2} -> {run1:.2}");
    }

    /// End to end: the integral-direct LMP2 energy through every fix
    /// (`amplitude_lmp2_direct`) equals the pre-fix pipeline (frozen VV-HV,
    /// frozen localized spaces, same assembly and solve) to ≤ 1e-12 Ha on C8
    /// at production maps, Coulomb, eps = 1e-3.
    #[test]
    fn direct_lmp2_energy_matches_the_pre_cubic_fix_pipeline() {
        use crate::lmp2_direct::{assemble_ragged_direct_local, DirectConfig};
        let (mol, obs, bs, rhf) = rhf_631g("alkane_8.xyz");
        let aux_bs = ferric_core::basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let cfg = AmplitudeLmp2Config {
            eps: 1e-3,
            frozen_core: 8,
            pair_gate_cal: Some(0.7),
            // the frozen oracle localizes with plain Boys
            lambda_boys: 0.0,
            ..Default::default()
        };
        let dcfg = DirectConfig {
            aux_radius_bohr: 10.0,
            virt_radius_bohr: Some(12.0),
            ao_tail: 1e-3,
            schwarz_skip: 1e-5,
            batch_merge: 4,
            ..Default::default()
        };
        // the frozen oracle picks its hard virtuals by rank
        let f = rhf.fock_r();
        let (mut v_new, _) =
            build_vvhv_traced_dense(&mol, &obs, &bs, &rhf, f, HardSet::PivotedAos).unwrap();
        // and gives each its own cutoff
        v_new.hard_atom.clear();
        let (r_new, _) = crate::lmp2_direct::amplitude_lmp2_direct_with_virtuals(
            &mol, &obs, &dfbs, op, &rhf, &cfg, &dcfg, &v_new,
        )
        .unwrap();
        let (v_old, _) = build_vvhv_pre_fix_oracle(&mol, &obs, &bs, &rhf).unwrap();
        let sp_old = localized_spaces_pre_fix_oracle(&mol, &obs, &rhf, 8, &v_old);
        let (rg, _, _) = assemble_ragged_direct_local(
            &mol,
            &obs,
            &dfbs,
            op,
            &sp_old,
            cfg.cutoff(),
            1.0,
            cfg.pair_gate_cal,
            &dcfg,
        )
        .unwrap();
        let r_old = solve_and_count(
            &rg,
            &sp_old.f_oo,
            &sp_old.f_vv,
            rhf.energy,
            &cfg,
            &v_old,
            sp_old.no,
            sp_old.nv,
            "oracle",
        )
        .unwrap();
        let de = r_new.e_corr - r_old.e_corr;
        eprintln!(
            "E_corr new {:.15} old {:.15} dE {de:+.3e}",
            r_new.e_corr, r_old.e_corr
        );
        assert!(r_new.e_corr < -0.1, "vacuous energy");
        assert!(de.abs() <= 1e-12, "dE {de:+.3e}");
    }

    /// The non-MP2 members' assembly configuration is plain Boys: λ = 0
    /// (the dRPA / LinLCCD / rCCD drivers all build theirs through
    /// `plain_boys`), the caller's eps / frozen core / budget, every other
    /// field at its default — while local MP2's own default stays λ-Boys.
    #[test]
    fn plain_boys_config_is_lambda_zero() {
        let c = AmplitudeLmp2Config::plain_boys(3e-5, 2, Some(1 << 20));
        assert_eq!(c.lambda_boys.to_bits(), 0.0f64.to_bits());
        assert_eq!(
            ferric_mo::boys::LAMBDA_BOYS_PLAIN.to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(
            (c.eps, c.frozen_core, c.eri3_budget_bytes),
            (3e-5, 2, Some(1 << 20))
        );
        let d = AmplitudeLmp2Config::default();
        assert_eq!(d.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
        assert_ne!(d.lambda_boys, c.lambda_boys);
        assert_eq!(
            (c.cg_max_iter, c.fock_screen, c.pair_gate_cal),
            (d.cg_max_iter, d.fock_screen, d.pair_gate_cal)
        );
    }

    /// Fix (b): the randomized probe passes the real space far below the
    /// bar, and FAILS (as does the full check) a space with one column
    /// rescaled by 1+1e-6 (orthonormality) or one hard virtual rotated
    /// towards an occupied orbital (span); the env knob parses strictly.
    #[test]
    fn vvhv_probe_passes_the_real_space_and_catches_defects() {
        let (mol, obs, bs, rhf) = c4_631g();
        let nocc = (mol.nelec() as usize) / 2;
        let v = build_vvhv(&mol, &obs, &bs, &rhf).unwrap();
        let (po, ps) = probe_vvhv(&obs, &rhf, nocc, &v.c_vloc);
        let (fo, fs) = check_vvhv(&obs, &rhf, nocc, &v.c_vloc);
        eprintln!("probe {po:.2e}/{ps:.2e} full {fo:.2e}/{fs:.2e}");
        assert!(po <= 1e-11 && ps <= 1e-11, "probe {po:.2e} {ps:.2e}");
        for full in [false, true] {
            verify_vvhv(&obs, &rhf, nocc, &v.c_vloc, full, "t").unwrap();
        }
        let k = v.n_valence + 1; // a hard virtual
        let mut scaled = v.c_vloc.clone();
        scaled.column_mut(k).mapv_inplace(|x| x * (1.0 + 1e-6));
        let occ = rhf.mos_r().column(nocc - 1).to_owned();
        let mut leaked = v.c_vloc.clone();
        let (c, s_) = (1e-3f64.cos(), 1e-3f64.sin());
        let col = &leaked.column(k).to_owned() * c + &occ * s_;
        leaked.column_mut(k).assign(&col);
        for (name, bad) in [("scaled", &scaled), ("leaked", &leaked)] {
            let (o, s) = probe_vvhv(&obs, &rhf, nocc, bad);
            eprintln!("{name}: probe orth {o:.2e} span {s:.2e}");
            for full in [false, true] {
                assert!(
                    verify_vvhv(&obs, &rhf, nocc, bad, full, "t").is_err(),
                    "{name} (full={full}) passed"
                );
            }
        }
        assert!(full_vvhv_check_requested(Some("1")).unwrap());
        assert!(!full_vvhv_check_requested(Some("0")).unwrap());
        assert_eq!(
            full_vvhv_check_requested(None).unwrap(),
            cfg!(debug_assertions)
        );
        for bad in ["", "true", " 1", "2"] {
            assert!(full_vvhv_check_requested(Some(bad)).is_err(), "{bad:?}");
        }
    }

    /// Both checks pass a space without virtual orbitals when there are none, and
    /// fail an empty space when there are some.
    #[test]
    fn the_vvhv_checks_of_an_empty_space() {
        let (mol, obs, _, rhf) = c4_631g();
        let none = Array2::<f64>::zeros((obs.nbasis(), 0));
        let nmo = rhf.mos_r().ncols();
        let nocc = (mol.nelec() as usize) / 2;
        for full in [false, true] {
            verify_vvhv(&obs, &rhf, nmo, &none, full, "t").unwrap();
            assert!(verify_vvhv(&obs, &rhf, nocc, &none, full, "t").is_err());
        }
    }
}
