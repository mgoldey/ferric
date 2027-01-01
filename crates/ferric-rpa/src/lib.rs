//! PDEP-RPA: projector-density-eigenpotential RPA correlation energy.
//!
//! # Lint policy
//!
//! Two clippy lints are allowed crate-wide because the patterns they flag are
//! deliberate in numerical/quantum-chemistry code:
//!
//! - `needless_range_loop`: tensor contractions and MO-index loops
//!   (`for i in 0..3 { for j in 0..3 { t[i][j] ... } }`) read more clearly with
//!   explicit indices than with `iter().enumerate().zip(...)`; the index *is*
//!   the physics (Cartesian component, orbital, atom).
//! - `excessive_precision`: reference tables (minimax quadrature nodes/weights,
//!   Lebedev grids) are transcribed at full source precision on purpose;
//!   trimming digits to f64's last representable place is lossy churn.
//!
//! # Threading note
//!
//! The hot path parallelizes over imaginary-frequency quadrature points with
//! rayon. Inside each task, OpenBLAS is invoked for GEMM/SYRK/eigh. On a
//! multi-core machine that gives a *product* of threads (rayon × OpenBLAS),
//! which oversubscribes and hurts wall-clock by 3-5×. The CLI and the Python
//! module hold OpenBLAS at one thread in parallel regions; a Rust program gets
//! the same by calling `ferric_core::blas_threads::init_threading` first.
#![allow(clippy::needless_range_loop)] // tensor/MO-index loops read clearer with explicit indices
#![allow(clippy::excessive_precision)] // reference tables transcribed at full source precision

/// AO-basis RPA correlation energy (Laplace-transform formulation). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod ao_rpa;
/// `B(P|ia)` on the tensor store (memory, disk or recomputed ov panels).
pub mod b_ov_store;
/// Boys orbital localization for RPA seed construction.
pub mod boys_localize;
/// Memory budget estimation for PDEP-RPA stages.
pub mod budget;
/// Result certificates of PDEP-RPA and RS-MP2+RPA runs.
pub mod certificate;
/// Per-spin RPA channel (B_ov, orbital energies) for unrestricted dispatch.
pub mod channel;
/// PDEP-RPA configuration: eigensolver, quadrature, chi0 backend, sparsity.
pub mod config;
/// Diagnostic RI-dRPA energy for cross-validation.
pub mod diagnostics;
/// Dispersion coefficients: isotropic/anisotropic C6 via Casimir-Polder integration.
pub mod dispersion;
/// DLPNO-RPA (domain-based local pair natural orbital RPA). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod dlpno_rpa;
/// Imaginary-frequency quadrature evaluation and RPA correlation energy.
pub mod energy;
/// Full-range dRPA in imaginary time, whole or with local windows.
pub mod imaginary_time;
/// `ε̃(iω)⁻¹ − I` per quadrature node on the tensor store (memory or disk).
pub mod inverse_dielectric;
/// The panel-outer frequency loop: one dielectric accumulator per frequency
/// over the ov panels of `B(P|ia)` from any source (memory, disk, recomputed).
pub mod panel_freq;

/// The closed-shell dRPA energy over MPI ranks with `B(P|ia)` distributed.
pub mod dist_rpa;
pub mod energy_route;
/// RPA variants with exchange (SOSEX, RPAx-I/II, RPAX2, Szabo-Ostlund), dense reference route.
pub mod exchange_variants;
/// RPA nuclear gradient via finite-difference.
pub mod gradient;
/// Analytic closed-shell RI-dRPA nuclear gradient (Z-vector relaxed densities).
pub mod gradient_analytic;
/// Laplace-separable chi0 kernel for the PDEP dielectric matvec.
pub mod laplace_chi0;
/// Short-range MP2 + long-range RPA composite method.
pub mod lr_local_fit;
pub mod lr_local_response;
/// MPI-distributed PDEP-RPA frequency quadrature.
#[cfg(feature = "mpi")]
pub mod mpi_rpa;
/// Geometry optimization using RPA gradients.
pub mod optimize;
/// Direct RPA by the plasmon formula: one dense eigenvalue problem over the excitations.
pub mod plasmon;
/// PNO truncation for local RPA (OSV/DNV). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod pno;
/// Post-RPA properties: polarizability, Hirshfeld/Lowdin charges, ESP, electric field.
pub mod properties;
/// The PDEP-RPA property bundle (NPZ / Python) and its exports.
pub mod property_bundle;
/// Minimax imaginary-frequency quadrature construction.
pub mod quadrature;
/// Dielectric response eigenmodes as real-space aux-basis densities.
pub mod response_modes;
/// The distributed auxiliary response matrix and its log-determinant.
pub mod ring_response;
/// The names of the full-rank dRPA evaluations.
pub mod rpa_route;
pub mod rs_mp2_rpa;
pub mod rs_mp2_rpa_local;
pub mod rs_mp2_rpa_matched;
/// Boys-screened B-tile construction for sparse chi0.
pub mod screen;
/// Boys-localized seed vectors for the dielectric eigensolver (no production caller). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod seeds;
/// Eigenpairs of the static dielectric matrix.
pub mod static_eigs;
/// Dense Sternheimer (Adler-Wiser) chi0 and dielectric matrix evaluation.
pub mod sternheimer;
/// Sparse Sternheimer chi0 via Boys-screened B-tiles.
pub mod sternheimer_sparse;
pub mod time_quadrature;
/// Stage timing instrumentation for PDEP-RPA.
pub mod timing;
/// Both spins' `B(P|ia)` on the tensor store (open-shell log-det dRPA and
/// SR-MP2 + LR-RPA scan).
pub mod u_b_ov_store;

pub use rs_mp2_rpa::{
    open_scan_plan, rs_mp2_lr_rpa, rs_mp2_lr_rpa_erf_terf_scan, rs_mp2_lr_rpa_erf_terf_scan_on,
    rs_mp2_lr_rpa_on, rs_mp2_lr_rpa_points, rs_mp2_lr_rpa_points_on, rs_mp2_lr_rpa_r0_scan,
    rs_mp2_lr_rpa_r0_scan_on, rs_mp2_lr_rpa_scan, rs_mp2_lr_rpa_scan_on, ErfTerfGrid, LrAuxStats,
    RangeTerms, RingSelection, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult, ScanPoint,
};

pub use energy_route::{
    aux_route_charge, aux_route_charge_bytes, aux_route_charge_bytes_on, aux_route_charge_on,
    exact_drpa_config, run_pdep_rpa_energy, run_pdep_rpa_energy_fitted_on,
    run_pdep_rpa_energy_from_intermediates, run_pdep_rpa_energy_on, run_u_pdep_rpa_energy,
    run_u_pdep_rpa_energy_on, RpaEnergyRoute,
};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{OrbitalSpace, OrbitalSpaces};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::intermediates::compute_rpa_intermediates_fitted;
use ferric_mo::omega_ri::RiFit;
use ferric_scf::occupations::{refuse_ungapped, ungapped};
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2};

pub use config::{Chi0Backend, Chi0Sparsity, Eigensolver, PdepRpaConfig};
pub use dispersion::{
    casimir_polder_c6, pdep_dynamic_polarizability, ts_dynamic_polarizability, C6Result,
    DispersionPartition, DynamicPolarizability,
};
pub use inverse_dielectric::{DielectricNodes, InverseDielectric};

pub use exchange_variants::{
    rpax_on_uhf, rpax_peak_bytes, rpax_peak_bytes_dims, rpax_preflight_uhf, run_rpa_variants,
    run_rpax, ChannelStability, RingIntegrals, RingProblem, RpaVariant, RpaVariantsConfig,
    RpaVariantsResult, RpaxChannel, RpaxResult, VariantOutcome,
};
pub use screen::{build_screened_bov, build_screened_bov_boys, ScreenedBov};
pub use static_eigs::{
    full_rank_dense_static_eigs, full_rank_static_eigs, operator_static_eigs, StaticEigs,
};

/// Crate-wide serialization for tests that SET or transitively READ the
/// process-global `FERRIC_MEM_BUDGET_GB` / `FERRIC_PDEP_PANEL` / legacy
/// budget env vars. `ao_rpa`, `static_eigs`, and `rs_mp2_rpa` each independently
/// mutate one of these (a private per-module lock cannot stop a cross-module
/// race — e.g. `panel_width_honors_explicit_budget_argument` asserts
/// the NO-env-set default (256) via `static_eigs::panel_width`, which
/// transitively calls `ferric_core::memory::resolve_budget`; a concurrently-
/// running test elsewhere in this crate that `set_var`s `FERRIC_MEM_BUDGET_GB`
/// mid-flight flips that assertion — observed twice under parallel test
/// execution). Mirrors `ferric_dft::TEST_BUDGET_ENV_LOCK`'s exact pattern;
/// poisoning is tolerated via `into_inner` at use sites.
#[cfg(test)]
pub(crate) static TEST_BUDGET_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Clear the budget-family env vars for a test's lifetime, restoring them on
/// drop.
///
/// [`TEST_BUDGET_ENV_LOCK`] is NOT sufficient on its own: a `Mutex` serialises
/// threads within ONE PROCESS, and `cargo nextest` runs every test in its own
/// process. It also cannot help when the value comes from the ENVIRONMENT
/// rather than a sibling test -- ci.yml sets `FERRIC_MEM_BUDGET_GB: "3"`
/// workflow-wide, which is what broke
/// `panel_width_honors_explicit_budget_argument` (got 986, expected
/// 256) the moment the test tier was sharded into separate processes.
///
/// A test whose precondition is "no budget env var" must ENFORCE it. Take the
/// lock AND this guard.
#[cfg(test)]
pub(crate) struct BudgetEnvCleared(Vec<(&'static str, Option<String>)>);

#[cfg(test)]
impl BudgetEnvCleared {
    pub(crate) fn new() -> Self {
        Self(
            [
                "FERRIC_MEM_BUDGET_GB",
                static_eigs::ENV_PANEL,
                static_eigs::ENV_LEGACY_PANEL,
            ]
            .into_iter()
            .map(|k| {
                let prev = std::env::var(k).ok();
                // SAFETY: one test per process under nextest, which is how CI runs them.
                unsafe { std::env::remove_var(k) };
                (k, prev)
            })
            .collect(),
        )
    }
}

#[cfg(test)]
impl Drop for BudgetEnvCleared {
    fn drop(&mut self) {
        for (k, v) in &self.0 {
            match v {
                // SAFETY: one test per process under nextest, which is how CI runs them.
                Some(val) => unsafe { std::env::set_var(k, val) },
                // SAFETY: one test per process under nextest, which is how CI runs them.
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

/// Allocating wrapper that dispatches the χ₀ kernel (Dense vs Laplace) based on
/// whether a `LaplaceKernel` is supplied.
///
/// This is the single seam through which the static eigensolve's projections select
/// the backend. `eval_eigenvalues_at_frequencies` has its own (faster) in-place
/// path because it lives in the hot frequency loop where rhs_scaled/out
/// scratch buffers are reused across frequencies.
fn dielectric_apply(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    laplace: Option<&laplace_chi0::LaplaceKernel>,
) -> Array2<f64> {
    match laplace {
        None => sternheimer::dielectric_matrix(v_mat, b_ov, eps_occ, eps_vir, omega),
        Some(q) => laplace_chi0::dielectric_matrix_laplace(v_mat, b_ov, eps_occ, eps_vir, omega, q),
    }
}

/// Build an atom-localized seed for [`Eigensolver::Projected`] in the dressed aux basis.
///
/// For each atom A, constructs:
///   - 1 isotropic vector: uniform over all aux functions on atom A
///   - 3 directional vectors: linearly weighted by aux-function index modulo 3
///     (x/y/z surrogates) over aux functions on atom A
///
/// Total seed size: 4 * N_atoms vectors (before QR rank-reduction).
/// After QR, dependent columns are discarded; the result has at most
/// min(4*natoms, naux) orthonormal columns.
fn build_atom_seed(dfbs: &PreparedBasis) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::QR;

    let naux = dfbs.nbasis();
    let natoms = dfbs.natoms();

    let n_seed_cols = 4 * natoms;
    let mut seed = Array2::<f64>::zeros((naux, n_seed_cols));

    for (atom, aux_indices) in dfbs.atom_ao_ranges().into_iter().enumerate() {
        if aux_indices.is_empty() {
            continue;
        }

        let n_on_atom = aux_indices.len() as f64;

        // Isotropic: 1/sqrt(n) for each aux function on this atom
        let inv_norm = n_on_atom.sqrt().recip();
        for p in aux_indices.clone() {
            seed[(p, 4 * atom)] = inv_norm;
        }

        // Three directional vectors: weight aux functions by index modulo 3
        // These provide differentiated projections across the aux space of each atom,
        // seeding the x/y/z directional response components.
        for dim in 0..3usize {
            let mut col: Array1<f64> = Array1::zeros(naux);
            for (k, p) in aux_indices.clone().enumerate() {
                if k % 3 == dim {
                    col[p] = 1.0;
                }
            }
            let norm = col.dot(&col).sqrt();
            if norm > 1e-14 {
                col.mapv_inplace(|x| x / norm);
            }
            seed.column_mut(4 * atom + 1 + dim).assign(&col);
        }
    }

    // QR-orthonormalize: drops linearly dependent columns, keeps only rank(seed) vectors.
    let (q, _r) = seed
        .qr()
        .map_err(|e| FerricError::General(format!("atom seed QR failed: {e}")))?;
    Ok(q)
}

/// Build an [`Eigensolver::Projected`] seed from a Boys-screened B-tile representation.
///
/// For each Boys-localized occupied i_loc, build a seed column equal to the
/// sum of its tile columns (i.e., Σ_a B^P_{i_loc, a}) scattered back to the
/// full naux index via `p_lists[i_loc]`. Result has up to `nocc_loc` columns;
/// QR drops linearly dependent / zero columns.
///
/// This is the "Boys-as-seed" effect: starts the Krylov subspace from
/// localized-occupied → aux projections, which is where the dominant
/// dielectric eigenmodes live.
fn build_boys_screened_seed(sb: &ScreenedBov) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::QR;

    let naux = sb.naux;
    let nocc_loc = sb.n_occ_loc;
    let mut seed = Array2::<f64>::zeros((naux, nocc_loc));

    for i_loc in 0..nocc_loc {
        let p_list = &sb.p_lists[i_loc];
        let tile = &sb.tiles[i_loc];
        if p_list.is_empty() {
            continue;
        }
        // Sum over virtuals → length-m_i vector.
        let col_sum: Array1<f64> = tile.sum_axis(ndarray::Axis(1));
        for (slot, &p) in p_list.iter().enumerate() {
            seed[(p, i_loc)] = col_sum[slot];
        }
    }

    // QR-orthonormalize; drops null/dependent columns.
    let (q, _r) = seed
        .qr()
        .map_err(|e| FerricError::General(format!("Boys-screened seed QR failed: {e}")))?;
    Ok(q)
}

/// Results from a PDEP-RPA calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct PdepRpaResult {
    /// RPA (ring) correlation energy in Hartree. Never includes
    /// [`e_singles`](Self::e_singles).
    pub e_rpa: f64,
    /// The second-order singles energy of a ROHF reference, Hartree
    /// ([`ferric_scf::singles::rohf_singles_energy`]: each spin's own
    /// Hartree-Fock Fock matrix, active occupied orbitals). `None` for every
    /// other reference. The total correlation energy is
    /// [`e_corr_total`](Self::e_corr_total).
    pub e_singles: Option<f64>,
    /// Number of eigenpotentials retained after truncation.
    pub n_eigenpotentials: usize,
    /// Static dielectric eigenvalues λ_α(0), length M.
    pub eigenvalues_static: Vec<f64>,
    /// PDEP eigenpotentials in the RI auxiliary basis (physical coefficients).
    /// Shape (naux, M). Column α gives the c_α^P of the charge density
    /// ρ_α(r) = Σ_P c_α^P χ_P(r); the eigenpotential is its Coulomb potential
    /// V_α(r) = ∫ ρ_α(r') / |r − r'| dr' (see [`response_modes`]).
    ///
    /// With the dressed tensor B̃ = F·(Q|ia) (F = `v_inv_sqrt`: the Cholesky
    /// factor L⁻¹ for Coulomb/erfc, a symmetric eigh V^{-1/2} for erf/terf), a
    /// dressed eigenvector u_α corresponds to the aux function
    /// Σ_P (Fᵀu_α)_P χ_P, so c_α = Fᵀ·u_α. These satisfy c_αᵀ V c_β = δ_αβ and
    /// c_αᵀ (V + Π) c_β = λ_α(0) δ_αβ with V the aux metric and Π the
    /// physical-aux static polarizability (up to the null modes an erf eigh
    /// factor drops). Consumers that need the dressed vectors back must invert
    /// Fᵀ, not F — see `ferric_gw::w_pdep::redress_eigenpotentials`.
    pub eigenpotentials: Array2<f64>,
    /// Eigenvectors of ε̃(0) in the V^{-1/2}-dressed RI basis, shape (naux, M).
    /// These are the raw eigensolver output before back-transformation and
    /// are needed for the PDEP-truncated polarizability: dressed_Uᵀ · B̃ gives
    /// the correct projection onto the PDEP subspace.
    pub dressed_eigenvectors: Array2<f64>,
    /// Imaginary-frequency quadrature points ω_k.
    pub quad_freqs: Vec<f64>,
    /// Quadrature weights w_k.
    pub quad_weights: Vec<f64>,
    /// λ_α(iω_k) tensor, shape (N_quad, M).
    pub eigenvalues_freq: Array2<f64>,
    /// Per-frequency dynamic inverse-dielectric matrices W̃_d(iω_k) = ε̃_proj⁻¹ − I
    /// in the *fixed* PDEP eigenvector basis, length N_quad, each shape (M, M).
    ///
    /// `None` for the Laplace χ₀ path (not yet wired). Required by ferric-gw's
    /// Σ_c: the diagonal `eigenvalues_freq` weights are computed in a per-ω
    /// rotated eigenbasis and are NOT consistent with the static B̃ projection,
    /// so the GW self-energy must use these full matrices instead.
    pub inv_dielectric_freq: Option<InverseDielectric>,
    /// RI-dRPA sanity-check energy (None unless run_diagnostics=true).
    pub e_rpa_dft_diag: Option<f64>,
    /// Whether the static eigensolve gave eigenpairs
    /// ([`static_eigs::StaticEigs::converged`]). `false` only under
    /// [`Eigensolver::Projected`] with an `eigensolver_max_vecs` below
    /// `naux`: the energy above is then built on Ritz pairs of unknown error,
    /// fewer than were asked for. Callers that need a guarantee should check
    /// this; the CLI and Python bindings only warn.
    pub eigensolver_converged: bool,
    /// Which construction produced `e_rpa` (see [`energy_route`]). On
    /// [`RpaEnergyRoute::AuxBasisLogDet`] no static eigensolve ran, so
    /// `eigenvalues_static`, `eigenpotentials` and `dressed_eigenvectors` are
    /// empty and `n_eigenpotentials` is `naux` (every mode kept).
    pub route: RpaEnergyRoute,
}

impl PdepRpaResult {
    /// The total correlation energy, `e_rpa` plus the singles energy of a
    /// ROHF reference.
    pub fn e_corr_total(&self) -> f64 {
        self.e_rpa + self.e_singles.unwrap_or(0.0)
    }

    /// The dimension of the static problem (the dressed auxiliary basis
    /// size), i.e. how many eigenpotentials there were to keep:
    /// `dressed_eigenvectors.nrows()`. `eigenvalues_static` holds only the
    /// KEPT modes, so its length is `n_eigenpotentials`, not this.
    pub fn n_aux_modes(&self) -> usize {
        self.dressed_eigenvectors.nrows()
    }
}

impl std::fmt::Display for PdepRpaResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PDEP-RPA correlation: {:.10} Ha ({} eigenpotentials, converged: {})",
            self.e_rpa, self.n_eigenpotentials, self.eigensolver_converged
        )
    }
}

/// RAII guards holding this run's pool charge for the RPA planes, phase by
/// phase ([`budget::phased_run_charge`]).
///
/// * `_persistent` covers the planes held for the whole run (metric buffers,
///   the full `b_ov`, the retained inverse-dielectric stack). Over budget
///   these REFUSE. It is reserved by the preflight.
/// * `_drpa` covers the dRPA phase, reserved by
///   [`RpaPoolCharge::reserve_drpa_phase`] once the intermediates are built:
///   the static eigensolve planes. The frequency scratch is charged by the loop
///   that holds it (`energy::frequency_groups`), for the workers it runs.
///
/// The `(naux, nao, nao)` AO tensor is charged by `ThreeIndexSource` itself
/// for as long as it lives, at the tier the budget admits, and is gone before
/// the dRPA phase starts. The guards are held by the CALLER for the whole
/// solve: dropping them at the end of the preflight would credit the bytes
/// back before a single plane was allocated.
///
/// The panel allowance is what the budget leaves beside the planes resident
/// through the dRPA phase, or, when the pool has no room for the scratch that
/// allowance was sized for, what the pool actually has left.
pub(crate) struct RpaPoolCharge {
    _persistent: ferric_core::memory::pool::Reservation,
    /// The dRPA phase's reservations, taken by [`Self::reserve_drpa_phase`]
    /// once the AO tensor has been dropped.
    _drpa: Vec<ferric_core::memory::pool::Reservation>,
    label: String,
    charge: budget::ScanCharge,
    /// `charge.drpa_soft` at [`energy::NOMINAL_PANEL_WORKERS`]: the scratch
    /// the panel width is sized for, whatever the pool.
    nominal_scratch: usize,
    allowance: energy::PanelAllowance,
    /// Rows and columns of `B(P|ia)`.
    b_shape: (usize, usize),
    /// Where the inverse-dielectric matrices go.
    stack: Tier,
    /// Set by [`admit_or_go_on`]: the run is over its budget, and its planes are
    /// counted, not reserved.
    over: bool,
}

impl RpaPoolCharge {
    fn new(
        _persistent: ferric_core::memory::pool::Reservation,
        label: String,
        (shape, charge, allowance): (
            budget::PeakEstimateShape,
            budget::ScanCharge,
            energy::PanelAllowance,
        ),
    ) -> Self {
        // `drpa_soft` is one worker's scratch.
        let nominal_scratch = charge
            .drpa_soft
            .saturating_mul(energy::NOMINAL_PANEL_WORKERS);
        Self {
            _persistent,
            _drpa: Vec::new(),
            label,
            charge,
            nominal_scratch,
            allowance,
            b_shape: (shape.naux, shape.nocc.saturating_mul(shape.nvir)),
            stack: shape.inv_dielectric.unwrap_or(Tier::Memory),
            over: false,
        }
    }

    /// The budget the AO tier is chosen at: what the run's budget leaves
    /// after the persistent planes and the stream chunk. Hand it to
    /// `ThreeIndexSource::build` through the builders' `memory_budget_bytes`
    /// (never 0, which reads as unset), so the tier built is the tier
    /// charged.
    pub(crate) fn ao_budget(&self) -> usize {
        self.charge.ao_budget.max(1)
    }

    /// Reserve the dRPA phase and return the panel allowance its frequency
    /// loop is sized against. Called AFTER `compute_rpa_intermediates`
    /// returned: the AO tensor is dropped there, so the planes of this phase
    /// are never co-resident with it, which is what the phased charge
    /// ([`budget::phased_run_charge`]) assumes.
    ///
    /// The static eigensolve planes (hard) are reserved. The loop keeps its
    /// allowance when the pool has room for the scratch of the nominal worker
    /// count, and otherwise runs panelled to what the pool has left. Panels of
    /// whole blocks move no bit; one below a block does, and is recorded as a
    /// change. The choice never reads the live workers. The loop itself charges
    /// the scratch of the workers it runs.
    pub(crate) fn reserve_drpa_phase(&mut self) -> Result<energy::PanelAllowance, FerricError> {
        self.reserve_drpa_phase_in(ferric_core::memory::pool::global())
    }

    /// [`Self::reserve_drpa_phase`] with the room for the frequency scratch read
    /// from `scratch` (the process pool in production).
    fn reserve_drpa_phase_in(
        &mut self,
        scratch: Option<ferric_core::memory::pool::MemoryPool>,
    ) -> Result<energy::PanelAllowance, FerricError> {
        self.hold_static_eigensolve()?;
        if self.over {
            return Ok(self.allowance);
        }
        // Without a pool the loop sizes itself. Counted bytes are not held
        // against the panel, whose width can move the last digits.
        let rest = match scratch.map(|p| p.reservable_bytes()) {
            Some(rest) if rest < self.nominal_scratch => rest,
            _ => return Ok(self.allowance),
        };
        let allowance = match rest {
            0 => energy::PanelAllowance::NoRoom,
            rest => energy::PanelAllowance::Scratch(rest),
        };
        self.note_narrowed(allowance);
        Ok(allowance)
    }

    /// Charge the static eigensolve planes; a run over its budget counts them.
    fn hold_static_eigensolve(&mut self) -> Result<(), FerricError> {
        use ferric_core::memory::pool;
        let (label, bytes) = (
            format!("{} [static eigensolve]", self.label),
            self.charge.drpa_hard,
        );
        if self.over {
            self._drpa.push(pool::count_global(&label, bytes));
        } else if bytes > 0 {
            self._drpa.push(pool::reserve_global(&label, bytes)?);
        }
        Ok(())
    }

    /// Record the panels of `allowance`.
    fn note_narrowed(&self, allowance: energy::PanelAllowance) {
        use ferric_core::memory::{choices, resolve_numeric_budget};
        let (naux, nov) = self.b_shape;
        let width = energy::panel_width(naux, nov, energy::panel_sizing_workers(), allowance);
        let chosen = format!("panels of {width} of {nov} occupied-virtual columns");
        let budget = resolve_numeric_budget(None);
        if width >= nov.min(crate::sternheimer::SYRK_SUM_BLOCK) {
            return choices::record(energy::FREQUENCY_PANEL_SITE, chosen, budget);
        }
        let what = format!(
            "{:.3} GB of panel scratch",
            self.nominal_scratch as f64 / 1e9
        );
        choices::record_short(energy::FREQUENCY_PANEL_SITE, chosen, budget, &what);
    }
}

/// The closed-shell preflight charge of `planes` for this molecule, with the
/// shape it was computed from. Cheap shape values only (nelec/nbasis
/// accessors, no ERI/GEMM work). See `budget.rs` for what the estimate covers;
/// this is the closed-shell (`compute_rpa_intermediates`) formula for
/// nocc/nvir.
///
/// The charge is the phased one ([`budget::phased_run_charge`]): the
/// persistent planes, then the largest of the build phase (the AO tensor at
/// the tier the budget admits, plus the stream chunk) and the dRPA phase.
/// That is the rs-mp2-rpa scan's Coulomb stage without its spin phase, so a
/// standalone dRPA is admitted wherever the scan is.
///
/// `nmo` is the orbitals the reference retained
/// ([`ferric_core::orbitals::retained_mo_count`]), or before the SCF the
/// basis size, their upper bound.
pub(crate) fn closed_shell_charge(
    mol: &Molecule,
    obs: &PreparedBasis,
    nmo: usize,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
    planes: budget::EnergyRoutePlanes,
) -> Result<
    (
        budget::PeakEstimateShape,
        budget::ScanCharge,
        energy::PanelAllowance,
    ),
    FerricError,
> {
    let naux = dfbs.nbasis();
    let nbas = obs.nbasis();
    let space = OrbitalSpace::of_closed_shell(mol, nmo, config.frozen_core)?;
    let (nocc, nvir) = (space.nocc, space.nvir);
    let n_keep = naux; // trunc_thresh unknown pre-eigensolver; conservative upper bound
    let shape = budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_quad: config.quadrature.n_points,
        // One worker's scratch is the hard minimum; the loop runs as many as
        // the budget has room for (`energy::frequency_groups`).
        n_workers: 1,
        n_keep,
        grid: None,
        // The (naux, nao, nao) AO tensor ThreeIndexSource holds while b_ov
        // streams out of it, at the tier the budget admits.
        nao: nbas,
        // Read the live flag, not a constant: under it the per-frequency
        // inverse-dielectric stack is RETAINED, so n_quad multiplies peak bytes
        // instead of only wall time. ferric_gw sets this for every GW method.
        inv_dielectric: config.need_inv_dielectric_freq.then_some(Tier::Memory),
    };
    // Charge the per-worker scratch at the width the frequency loop will
    // allocate. Under a SET budget (config, kwarg or environment) the panel
    // is sized against what that budget leaves BESIDE the planes resident
    // through the dRPA phase ([`budget::panel_budget_beside`], as the
    // rs-mp2-rpa scan does): the AO tensor is gone by then. Unbudgeted
    // (auto-detected) runs keep the full width. The Laplace-chi0 loop is
    // never panelled: full width, and the allowance bounds its workers only.
    let resolved = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    let at = |shape| {
        closed_shell_charge_of(
            shape,
            planes,
            frequency_loop_is_panelled(config),
            (resolved.bytes, resolved.explicit_bytes()),
        )
    };
    let (charge, allowance) = at(shape);
    if shape.inv_dielectric.is_none() {
        return Ok((shape, charge, allowance));
    }
    let width = energy::panel_width(
        n_keep,
        nocc * nvir,
        energy::panel_sizing_workers(),
        allowance,
    );
    let shape = budget::PeakEstimateShape {
        inv_dielectric: Some(stack_tier(
            shape,
            (
                charge.total,
                charge.persistent.saturating_add(charge.drpa_hard),
                resolved.bytes,
            ),
            (width, nocc * nvir),
        )?),
        ..shape
    };
    let (charge, allowance) = at(shape);
    Ok((shape, charge, allowance))
}

/// Where the inverse-dielectric matrices of a run of `shape` go, given what the
/// run needs with all of them in memory: `total` bytes at its peak, `hard` of
/// them reserved from the pool (the persistent planes and the static eigensolve
/// beside them), and an occupied-virtual panel of `width`
/// of `nov` columns. They stay when that fits the budget and the pool and leaves
/// the panel at least one block of the dielectric's sum, below which the last
/// digits would follow the budget.
fn stack_tier(
    shape: budget::PeakEstimateShape,
    (total, hard, budget_bytes): (usize, usize, usize),
    (width, nov): (usize, usize),
) -> Result<Tier, FerricError> {
    let room = ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX);
    let fits =
        total <= budget_bytes && hard <= room && width >= nov.min(sternheimer::SYRK_SUM_BLOCK);
    inverse_dielectric::placement((shape.n_quad, shape.n_keep), fits)
}

/// [`closed_shell_charge`] of a shape: the charge at the panel width the
/// frequency loop will take, and the allowance that width is sized against.
/// `panelled` is [`frequency_loop_is_panelled`]; `budget` the resolved budget
/// and the SET one (`None` when auto-detected or unset: full width).
pub(crate) fn closed_shell_charge_of(
    shape: budget::PeakEstimateShape,
    planes: budget::EnergyRoutePlanes,
    panelled: bool,
    (budget_bytes, explicit): (usize, Option<usize>),
) -> (budget::ScanCharge, energy::PanelAllowance) {
    let nov = shape.nocc.saturating_mul(shape.nvir);
    let stream = ferric_mo::mo_rows::mo_stream_scratch_bytes(shape.naux, nov);
    let at = |width: usize| budget::phased_run_charge(shape, planes, (budget_bytes, stream), width);
    let floor = at(1);
    let allowance =
        budget::panel_budget_beside(explicit, floor.persistent.saturating_add(floor.drpa_hard));
    let panel_width = if panelled {
        energy::panel_width(shape.n_keep, nov, energy::panel_sizing_workers(), allowance)
    } else {
        nov.max(1)
    };
    let mut charge = at(panel_width);
    if !panelled {
        // The Laplace kernel's own copies of the projection.
        charge = budget::with_drpa_scratch(charge, budget::laplace_kernel_extra_bytes(shape));
    }
    (charge, allowance)
}

/// Whether the closed-shell frequency loop of `config` honours a panel
/// allowance. The dense-chi0 loops do; the Laplace-chi0 eigenvalue loop
/// (`energy::eval_eigenvalues_at_frequencies_laplace`) holds a full-width
/// `(m, nov)` scratch and an `(m, m)` matrix per worker whatever the budget,
/// plus its kernel's own copies ([`budget::laplace_kernel_extra_bytes`]), so a
/// pre-flight must charge it at full width with those added.
pub(crate) fn frequency_loop_is_panelled(config: &PdepRpaConfig) -> bool {
    matches!(config.chi0_backend, Chi0Backend::Dense)
}

/// The ceiling check of [`preflight_check_closed_shell`]: the whole charge
/// against the resolved budget. Returns the label the reservation reuses; a
/// refusal is [`FerricError::MemoryExhausted`].
fn closed_shell_ceiling(
    shape: budget::PeakEstimateShape,
    charge: &budget::ScanCharge,
    config: &PdepRpaConfig,
    label_prefix: &str,
) -> Result<String, FerricError> {
    let budget::PeakEstimateShape {
        naux, nocc, nvir, ..
    } = shape;
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    let label = format!("{label_prefix} preflight (naux={naux}, nocc={nocc}, nvir={nvir})");
    ferric_core::memory::check_alloc(
        &format!("{label} (AO tensor tier {})", charge.ao_tier.name()),
        charge.total,
        budget_bytes,
    )
    .map_err(memory_refusal)?;
    Ok(label)
}

/// [`ferric_core::memory::check_alloc`]'s refusal as the memory error it is.
fn memory_refusal(e: FerricError) -> FerricError {
    match e {
        FerricError::General(msg) => FerricError::MemoryExhausted(msg),
        other => other,
    }
}

/// The ceiling check [`run_pdep_rpa`] runs on entry (the static-eigenbasis
/// route's charge against the budget), with nothing reserved. Every shape it
/// reads comes from the molecule, the two bases and `config` (`nbf` stands in
/// for the MO count, as it does on entry), so a caller can run it before the
/// reference SCF: `ferric_gw::preflight` does, for GW's screening. A budget
/// refusal is [`FerricError::MemoryExhausted`]; any other error (a frozen
/// core that leaves no occupied orbital) is the one `run_pdep_rpa` returns.
pub fn preflight_ceiling_closed_shell(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<(), FerricError> {
    let (shape, charge, _) = closed_shell_charge(
        mol,
        obs,
        obs.nbasis(),
        dfbs,
        config,
        budget::EnergyRoutePlanes::StaticEigenbasis,
    )?;
    closed_shell_ceiling(shape, &charge, config, "RPA").map(|_| ())
}

/// Pre-flight peak-memory gate shared by [`run_pdep_rpa`] and
/// [`run_pdep_rpa_energy`]: the [`closed_shell_charge`] ceiling check, then
/// the reservation of the persistent planes, both before ANY large
/// allocation.
///
/// The dRPA phase's planes are NOT reserved here: they are taken by
/// [`RpaPoolCharge::reserve_drpa_phase`] after the intermediates are built,
/// when the AO tensor has been dropped. Holding them through the build
/// charged the AO tensor on top of the eigensolve planes and the frequency
/// scratch, which the scan's phases never do (and which refused s22-15 at
/// aug-cc-pVTZ at ~25 GiB where the scan needs ~10-14 GB).
pub(crate) fn preflight_check_closed_shell(
    mol: &Molecule,
    obs: &PreparedBasis,
    nmo: usize,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
    label_prefix: &str,
    planes: budget::EnergyRoutePlanes,
) -> Result<RpaPoolCharge, FerricError> {
    let (shape, charge, allowance) = closed_shell_charge(mol, obs, nmo, dfbs, config, planes)?;
    // The ceiling check decides whether the job is admissible AT ALL; it also
    // gates the unbudgeted path, where the pool is inert.
    let label = closed_shell_ceiling(shape, &charge, config, label_prefix)?;
    let _persistent = ferric_core::memory::pool::reserve_global(
        &format!("{label} [in-core]"),
        charge.persistent,
    )?;
    Ok(RpaPoolCharge::new(
        _persistent,
        label,
        (shape, charge, allowance),
    ))
}

/// [`preflight_check_closed_shell`] for a driver that has always run whatever
/// its budget: a run the check would refuse goes on with its least plan, the
/// inverse-dielectric matrices on scratch disk unless `[memory] storage` keeps
/// them, says so and is recorded
/// ([`ferric_core::memory::choices::go_on_over_budget`]).
///
/// `fits_everywhere` settles over the ranks whether the plan fits, so all of them
/// take the same panels. The panel of the least plan is one block of the
/// dielectric's sum ([`sternheimer::SYRK_SUM_BLOCK`]): no narrower one saves
/// much, and it moves no bit.
#[cfg(feature = "mpi")]
pub(crate) fn admit_or_go_on(
    mol: &Molecule,
    (obs, nmo, dfbs): (&PreparedBasis, usize, &PreparedBasis),
    config: &PdepRpaConfig,
    label: &str,
    fits_everywhere: impl FnOnce(Result<bool, FerricError>) -> Result<bool, FerricError>,
) -> Result<RpaPoolCharge, FerricError> {
    use ferric_core::memory::{choices, pool, resolve_budget_bytes};
    use ferric_integrals::three_index_source::{planned_residency, AUX_FOLD_GRID};
    let planes = budget::EnergyRoutePlanes::StaticEigenbasis;
    let budget_bytes = resolve_budget_bytes(config.memory_budget_bytes);
    let plan = closed_shell_charge(mol, obs, nmo, dfbs, config, planes);
    let fits = plan.as_ref().map(|(_, charge, _)| {
        // What the two steps reserve beside the planes held through both.
        let steps = charge.drpa_hard.max(charge.ao_resident);
        let hard = charge.persistent.saturating_add(steps);
        let room = pool::global_reservable_bytes().unwrap_or(usize::MAX);
        charge.total <= budget_bytes && hard <= room
    });
    let fits = fits_everywhere(fits.map_err(|e| FerricError::General(e.to_string())));
    let (shape, mut charge, mut allowance) = plan?;
    let fits = fits?;
    let label = format!(
        "{label} (naux={}, nocc={}, nvir={})",
        shape.naux, shape.nocc, shape.nvir
    );
    let what = format!("{label} [in-core]");
    if fits {
        let held = pool::reserve_global(&what, charge.persistent)?;
        return Ok(RpaPoolCharge::new(held, label, (shape, charge, allowance)));
    }
    let nov = shape.nocc.saturating_mul(shape.nvir);
    let block = nov.min(sternheimer::SYRK_SUM_BLOCK);
    let scratch = shape
        .n_keep
        .saturating_mul(block.saturating_add(shape.n_keep))
        .saturating_mul(8);
    allowance =
        energy::PanelAllowance::Scratch(scratch.saturating_mul(energy::panel_sizing_workers()));
    charge.drpa_soft = scratch;
    // The AO tensor's two blocks on disk, a fold of rows each.
    let row = shape.nao.saturating_mul(shape.nao).saturating_mul(8);
    let blocks = row.saturating_mul(2 * AUX_FOLD_GRID.min(shape.naux));
    charge.ao_budget = charge.ao_budget.max(blocks);
    // The source reserves a tensor its budget holds, so one the pool does not
    // hold must not look as if it fitted.
    let whole = row.saturating_mul(shape.naux);
    let free = pool::global_reservable_bytes().unwrap_or(usize::MAX);
    if whole > free {
        charge.ao_budget = charge.ao_budget.min(whole - 1);
    }
    let (_, ao) = planned_residency(shape.nao, shape.naux, charge.ao_budget);
    let build = ao.saturating_add(charge.stream_scratch);
    let need = charge
        .persistent
        .saturating_add(build.max(charge.drpa_hard.saturating_add(scratch)));
    // The pool can be the shorter of the two.
    let room = pool::global_reservable_bytes().map_or(budget_bytes, |r| r.min(budget_bytes));
    choices::go_on_over_budget(&label, need, room);
    let held = pool::count_global(&what, charge.persistent);
    Ok(RpaPoolCharge {
        over: true,
        ..RpaPoolCharge::new(held, label, (shape, charge, allowance))
    })
}

/// Vectors in the subspace of [`Eigensolver::Projected`]: what the caller asked
/// for, else the whole space. The memory budget has no say, because a smaller
/// subspace is a different approximation.
fn projected_space(config: &PdepRpaConfig, naux: usize) -> usize {
    match config.eigensolver_max_vecs {
        0 => naux,
        n => n,
    }
}

/// Top-level PDEP-RPA energy calculation.
pub fn run_pdep_rpa(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    run_pdep_rpa_fitted(mol, obs, dfbs, op, rhf, config, &RiFit::Coulomb)
}

/// [`run_pdep_rpa`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_pdep_rpa_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("run_pdep_rpa_on", rhf)?;
    let sys = aux.system();
    run_pdep_rpa(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, config)
}

/// Refuse the [`PdepRpaConfig`] options that rebuild Coulomb-fitted
/// 3-index quantities outside the dressed `b_ov` (the Boys-screened chi0
/// recomputes its own fit), so a non-Coulomb fit can never be silently
/// mixed with a Coulomb one.
fn check_fit_supported(fit: &RiFit, config: &PdepRpaConfig, who: &str) -> Result<(), FerricError> {
    if fit.is_coulomb() {
        return Ok(());
    }
    if !matches!(config.chi0_sparsity, Chi0Sparsity::Dense) {
        return Err(FerricError::General(format!(
            "{who}: the {} fit supports chi0_sparsity = dense only (the Boys-screened chi0 \
             builds its own Coulomb-fitted 3-index tensor)",
            fit.label()
        )));
    }
    Ok(())
}

/// [`run_pdep_rpa_fitted`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_pdep_rpa_fitted_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("run_pdep_rpa_fitted_on", rhf)?;
    run_pdep_rpa_fitted(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        rhf,
        config,
        fit,
    )
}

/// [`run_pdep_rpa`] with an explicit RI fitting metric. `RiFit::OmegaRi`
/// is omega-RI RPA (Luenser, Schurkus, Ochsenfeld, JCTC 13, 1647 (2017)):
/// the 3-index integrals are erfc(omega r)/r-attenuated and the fit is
/// dressed by `V~^-1 V V~^-1` ([`ferric_mo::omega_ri::fit_dressing`]), so
/// everything after `b_ov` is the unchanged full-rank PDEP-RPA. `omega = 0`
/// is the Coulomb fit.
#[allow(clippy::too_many_arguments)]
pub fn run_pdep_rpa_fitted(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    fitted_rpa((mol, obs, dfbs, op, rhf), config, fit, false)
}

/// [`run_pdep_rpa_fitted`]; with `energy_only` by the aux-basis log-det where
/// `config` asks for nothing that needs the static modes.
pub(crate) fn fitted_rpa(
    (mol, obs, dfbs, op, rhf): energy_route::SystemRefs<'_>,
    config: &PdepRpaConfig,
    fit: &RiFit,
    energy_only: bool,
) -> Result<PdepRpaResult, FerricError> {
    ferric_scf::occupations::require_gap(mol, rhf, "RPA")?;
    check_fit_supported(fit, config, "RPA")?;
    let log_det = energy_only && energy_route::static_route_required(config).is_none();
    let planes = if log_det {
        budget::EnergyRoutePlanes::AuxBasisLogDet
    } else {
        budget::EnergyRoutePlanes::StaticEigenbasis
    };
    // Bound at FUNCTION scope: the planes stay resident through
    // `compute_rpa_intermediates` and the whole
    // `run_pdep_rpa_from_intermediates` solve below.
    let mut pool_charge = preflight_check_closed_shell(
        mol,
        obs,
        ferric_core::orbitals::retained_mo_count(rhf.mos_r())?,
        dfbs,
        config,
        "RPA",
        planes,
    )?;
    // Step 1: Build RI-MO B^P_ia tensor and V^{-1/2}. RPA only needs the
    // occ-vir block; skip the full-MP2 amplitudes/density that the gradient
    // path requires.
    // The AO tier's budget (what the persistent planes leave), out of
    // memory under `storage = "disk"` / `"recompute"`.
    let ao_budget =
        b_ov_store::ao_source_budget(pool_charge.ao_budget(), dfbs.nbasis(), obs.nbasis())?;
    let _t_setup = crate::timing::Stage::start("pdep:rpa_intermediates(ERI3+metric+MOtransform)");
    let inter = compute_rpa_intermediates_fitted(
        obs,
        dfbs,
        op,
        rhf,
        &rhf.orbital_spaces(mol, config.frozen_core)?,
        Some(ao_budget),
        fit,
    )?;
    _t_setup.end();
    let freq = pool_charge.reserve_drpa_phase()?;
    if log_det {
        let sys = (mol, obs, dfbs, op, rhf);
        return energy_route::energy_from_intermediates_panelled(&inter, sys, (config, freq), true);
    }
    run_pdep_rpa_from_intermediates_panelled(
        &inter,
        mol,
        obs,
        dfbs,
        op,
        rhf,
        (config, freq, pool_charge.stack),
    )
}

/// Output of the static eigensolve stage (Steps 1-5 of
/// [`run_pdep_rpa_from_intermediates`]) — everything needed to enter the
/// imaginary-frequency quadrature loop (Steps 6-8), but not the
/// frequency-dependent results themselves.
///
/// Factored out so [`crate::mpi_rpa::run_pdep_rpa_mpi`] can share this
/// (replicated, NOT MPI-distributed — see that module's docs for why) setup
/// stage verbatim instead of re-deriving it or duplicating
/// `run_pdep_rpa_from_intermediates`'s eigensolver dispatch, and so the two
/// entry points cannot silently drift apart on the eigensolve logic.
pub(crate) struct EigensolveStage {
    pub eigenvectors: Array2<f64>,
    pub eigenvalues_static: Vec<f64>,
    /// Physical aux coefficients `v_inv_sqrtᵀ · eigenvectors` (becomes
    /// `PdepRpaResult::eigenpotentials`).
    pub eigenpotentials_aux: Array2<f64>,
    pub n_keep: usize,
    pub quad_freqs: Vec<f64>,
    pub quad_weights: Vec<f64>,
    pub eigensolver_converged: bool,
    /// `Some` only for `Chi0Backend::Laplace` — callers restricted to the
    /// Dense backend (e.g. `run_pdep_rpa_mpi`) can assume this is `None`.
    pub laplace_chi0_quad: Option<laplace_chi0::LaplaceKernel>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pdep_rpa_eigensolve(
    inter: &ferric_mo::intermediates::RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<EigensolveStage, FerricError> {
    let b_ov = &inter.b_ov;
    let naux = inter.naux;

    // Step 2: Extract orbital energy slices.
    let (eps_occ, eps_vir) = inter.orbital_space().active_energies(rhf.eps_r());

    // Step 3: the static eigensolve at ω = 0.
    let max_vecs = projected_space(config, naux);

    // References, not clones: the eigensolves call these closures within their
    // own frame, and `b_ov` alone is GBs at benzene/aug-cc-pVQZ.
    let b_ov_ref = b_ov;
    let eps_occ_ref = &eps_occ;
    let eps_vir_ref = &eps_vir;

    // Build the Laplace quadrature once if the Laplace χ₀ backend was selected.
    // The same `(t_l, w_l)` are reused in the static eigensolve
    // and in the frequency loop's `eval_eigenvalues_at_frequencies` path.
    let laplace_chi0_quad: Option<laplace_chi0::LaplaceKernel> = match config.chi0_backend {
        Chi0Backend::Dense => None,
        Chi0Backend::Laplace { n_quad } => Some(laplace_chi0::build_laplace_for_gaps(
            eps_occ_ref,
            eps_vir_ref,
            n_quad,
        )?),
    };

    // Seed of `Eigensolver::Projected`: when modes are truncated and naux > 4·N_atoms,
    // four vectors per atom, so that a small subspace holds the strongest modes;
    // otherwise unit vectors. The whole space is the same whatever the seed.
    let use_atom_seed = config.trunc_thresh > 0.0 && naux > 4 * dfbs.natoms();

    // Optional screened-tile representation (Boys-localized occupied,
    // per-orbital aux-row screening). Only used by the static
    // eigensolve when `chi0_sparsity = BoysScreened`. The
    // energy integration still uses the dense b_ov path for correctness.
    let _t_screen_build =
        crate::timing::Stage::start("pdep:boys_screen_build(localize+screened_3idx)");
    let screened_bov_opt: Option<ScreenedBov> = match config.chi0_sparsity {
        Chi0Sparsity::Dense => None,
        Chi0Sparsity::BoysScreened {
            thresh,
            dist_cutoff,
        } => {
            let (sb, _boys) = screen::build_screened_bov_boys(
                mol,
                obs,
                dfbs,
                op,
                rhf,
                config.frozen_core,
                thresh,
                dist_cutoff,
            )?;
            Some(sb)
        }
    };
    _t_screen_build.end();

    let _t_eig = crate::timing::Stage::start("pdep:eigensolve");
    // Every arm asks for all naux pairs. An iterative solve for the modes above
    // the threshold loses here: RI aux sets have ~20-30 functions/atom, so
    // physical thresholds keep 58-86% of the modes (<1% in a plane-wave basis),
    // and at that fraction one SYRK + eigh beats narrow Krylov blocks (C8/DZ
    // 0.5 s vs 1.4 s, C8/TZ 3.3 s vs > 10 min). Truncation saves in the
    // quadrature stage, after the eigensolve.
    let static_eigs = match (config.eigensolver, screened_bov_opt.as_ref()) {
        (Eigensolver::Projected, sb) => {
            let laplace_q = laplace_chi0_quad.as_ref();
            // The Boys seed comes from the screened tiles, summed over virtuals.
            let seed = match sb {
                Some(sb) => Some(build_boys_screened_seed(sb)?),
                None if use_atom_seed => Some(build_atom_seed(dfbs)?),
                None => None,
            };
            static_eigs::projected_static_eigs(naux, max_vecs, seed, |v| match sb {
                Some(sb) => sternheimer_sparse::dielectric_matrix_screened(v, sb, eps_vir_ref, 0.0),
                None => dielectric_apply(v, b_ov_ref, eps_occ_ref, eps_vir_ref, 0.0, laplace_q),
            })?
        }
        (Eigensolver::Dense, Some(sb)) => {
            static_eigs::operator_static_eigs(naux, sb.n_occ_loc.min(naux), |v| {
                sternheimer_sparse::dielectric_apply_screened(v, sb, eps_vir_ref, 0.0)
            })?
        }
        // With `Chi0Backend::Laplace` the matrix diagonalized is the Laplace one.
        (Eigensolver::Dense, None) => {
            let scale = laplace_chi0::static_scale_factors(
                eps_occ_ref,
                eps_vir_ref,
                4.0,
                laplace_chi0_quad.as_ref(),
            );
            static_eigs::full_rank_static_eigs(&[(b_ov_ref, &scale)], config.memory_budget_bytes)?
        }
    };
    _t_eig.end();
    // Stage-seam RSS safety net (Item 3): observability only, never a hard
    // error. The static eigensolve is the other large co-resident
    // allocation `budget.rs::estimate_peak_bytes` accounts for (the assembled
    // naux×naux dielectric + its eigh output) — check actual RSS right after
    // it fully drains, before the (usually much smaller) truncation/quadrature
    // stages below.
    ferric_core::memory::warn_if_rss_over(
        "RPA eigensolve stage complete",
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
        1.1,
    );

    // Step 4: Truncate by departure from identity (|λ_α(0) − 1| > trunc_thresh;
    // trunc_thresh = 0 keeps every mode, see PdepRpaConfig::n_kept_modes).
    let n_keep = config.n_kept_modes(&static_eigs.eigenvalues);

    let eigenvalues_static: Vec<f64> = static_eigs.eigenvalues[..n_keep].to_vec();
    let eigenvectors = static_eigs
        .eigenvectors
        .slice(ndarray::s![.., ..n_keep])
        .to_owned();

    // Back-transform from the dressed basis to physical aux-basis coefficients.
    // B̃ = F·(Q|ia) with F = v_inv_sqrt, so a dressed vector u is the aux
    // function Σ_P (Fᵀu)_P χ_P: c_α = Fᵀ · u_α. The TRANSPOSE matters: F is the
    // lower-triangular Cholesky L⁻¹ on the Coulomb/erfc path (only the erf/terf
    // eigh factor is symmetric), and L⁻¹·u satisfies none of cᵀVc = I /
    // cᵀ(V+Π)c = diag(λ). Pinned by tests/pdep_eigenpotentials_are_physical.rs.
    let eigenpotentials_aux = inter.v_inv_sqrt.t().dot(&eigenvectors);

    // Step 5: Build quadrature grid.
    let grid = quadrature::build_quadrature(&config.quadrature, &[(eps_occ, eps_vir)])?;
    let (quad_freqs, quad_weights) = (grid.freqs, grid.weights);

    Ok(EigensolveStage {
        eigenvectors,
        eigenvalues_static,
        eigenpotentials_aux,
        n_keep,
        quad_freqs,
        quad_weights,
        eigensolver_converged: static_eigs.converged(),
        laplace_chi0_quad,
    })
}

/// dRPA energy from PRE-BUILT RI intermediates, skipping the (P|op|ia) transform.
///
/// See the original doc comment (still accurate): this composes
/// `run_pdep_rpa_eigensolve` (Steps 1-5, replicated/local eigensolve) with
/// the serial imaginary-frequency quadrature evaluation (Steps 6-8). The
/// eigensolve helper is shared verbatim with
/// `crate::mpi_rpa::run_pdep_rpa_mpi` (behind the `mpi` feature), which instead routes Steps 6-8
/// through the MPI-distributed frequency evaluators — the two entry points
/// cannot silently diverge on the (replicated) eigensolve setup because
/// they call the exact same function for it.
///
/// # `op` and `config.frozen_core` do NOT determine the energy here
///
/// Both are already baked into `inter` by the caller's
/// `compute_rpa_intermediates` — the energy comes entirely from `inter.b_ov`,
/// `inter.nocc`, `inter.nvir`, `inter.first_occ`. On the DEFAULT dense path
/// (`Chi0Sparsity::Dense`) the `op` argument reaches exactly one place,
/// `screen::build_screened_bov_boys` inside the `BoysScreened` arm, which never
/// executes; `config.frozen_core` likewise only reaches that arm.
///
/// So passing a WRONG `op` here is silently inert rather than an error, and no
/// test can catch it — there is nothing to catch. This was found 2026-07-26 by
/// mutation testing: two seeded mutations (wrong `op`, zeroed `frozen_core`)
/// escaped every test, while their harmful siblings — wrong *intermediates*,
/// and `frozen_core` dropped from the `OrbitalSpaces` that BUILD the
/// intermediates — were caught immediately.
///
/// **Callers must keep `op` consistent with the operator used to build `inter`
/// anyway.** [`crate::rs_mp2_rpa`] makes three calls here with different
/// operators and is correct today, but by convention only: the argument is not
/// protecting it. If the Boys-screened path is ever made the default, a
/// mismatched `op` becomes a live wrong-answer bug rather than a no-op.
#[allow(clippy::too_many_arguments)]
pub fn run_pdep_rpa_from_intermediates(
    inter: &ferric_mo::intermediates::RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    run_pdep_rpa_from_intermediates_panelled(
        inter,
        mol,
        obs,
        dfbs,
        op,
        rhf,
        (
            config,
            config.memory_budget_bytes.into(),
            inverse_dielectric::placement((config.quadrature.n_points, inter.naux), true)?,
        ),
    )
}

/// [`run_pdep_rpa_from_intermediates`] with the frequency loop's panel sized
/// by `freq` instead of `config.memory_budget_bytes`, and the inverse-dielectric
/// matrices, when asked for, kept at `stack`. A caller that holds
/// planes beside the dRPA (the rs-mp2-rpa scan) passes what the budget leaves
/// after them ([`budget::panel_budget_beside`]); everything else (the
/// eigensolve, the stage-seam check) still reads `config`.
pub(crate) fn run_pdep_rpa_from_intermediates_panelled(
    inter: &ferric_mo::intermediates::RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    (config, freq, stack): (&PdepRpaConfig, energy::PanelAllowance, Tier),
) -> Result<PdepRpaResult, FerricError> {
    ferric_scf::occupations::require_gap(mol, rhf, "RPA")?;
    let b_ov = &inter.b_ov;
    let (eps_occ, eps_vir) = inter.orbital_space().active_energies(rhf.eps_r());

    if config.need_inv_dielectric_freq && !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return Err(FerricError::General(
            "RPA: need_inv_dielectric_freq is supported on the Dense chi0_backend only \
             (the Laplace backend has no inverse-dielectric evaluator)"
                .into(),
        ));
    }

    let stage = run_pdep_rpa_eigensolve(inter, mol, obs, dfbs, op, rhf, config)?;
    let eigenvectors = stage.eigenvectors;
    let quad_freqs = stage.quad_freqs;
    let quad_weights = stage.quad_weights;

    // Step 6: Evaluate λ_α(iω_k). Dispatch to the Laplace-separable kernel
    // when the user opted in via `chi0_backend`.
    let _t_quad = crate::timing::Stage::start("pdep:freq_quad(lambda+invdielectric)");
    // Energy-only fast path: the correlation energy needs only
    // Σ_α [ln λ_α + (1 − λ_α)] = ln det(ε) + tr(I − ε), which LU (dgetrf)
    // gives for ~half the FLOPs of the eigenvalues-only dsyevd. Taken when the
    // caller opts out of `eigenvalues_freq` (see `need_eigenvalues_freq`) AND
    // nothing else downstream needs a per-frequency diagonalization. The
    // Laplace-χ₀ backend has no log-det sibling, so it keeps the eigen path.
    let logdet_ok = !config.need_eigenvalues_freq
        && !config.need_inv_dielectric_freq
        && stage.laplace_chi0_quad.is_none();
    let trace_log_summands = if logdet_ok {
        Some(energy::eval_trace_log_summands_panelled(
            &eigenvectors,
            b_ov,
            (eps_occ, eps_vir),
            &quad_freqs,
            freq,
        )?)
    } else {
        None
    };
    // Empty (0 × 0) when the log-det path ran: the field is then not meaningful
    // and the caller asked not to have it. Every consumer of `eigenvalues_freq`
    // must set `need_eigenvalues_freq: true` (the default).
    let eigenvalues_freq = if logdet_ok {
        Array2::<f64>::zeros((0, 0))
    } else {
        match stage.laplace_chi0_quad.as_ref() {
            None => energy::eval_eigenvalues_panelled(
                &eigenvectors,
                b_ov,
                (eps_occ, eps_vir),
                &quad_freqs,
                freq,
            )?,
            // Not panelled: the pre-flights charge this loop at full width
            // (`frequency_loop_is_panelled`), so `freq` bounds its workers only.
            Some(q) => energy::eval_eigenvalues_at_frequencies_laplace(
                &eigenvectors,
                b_ov,
                eps_occ,
                eps_vir,
                &quad_freqs,
                q,
                freq,
            )?,
        }
    };

    // Step 6b: Per-frequency full inverse-dielectric matrices in the PDEP basis
    // (for the GW self-energy; not needed by the RPA energy). Only the dense
    // (non-Laplace) χ₀ path is wired here. Gated on `need_inv_dielectric_freq`
    // so energy-only runs never form them; GW/BSE/property callers set the flag.
    let inv_dielectric_freq = match (
        config.need_inv_dielectric_freq,
        stage.laplace_chi0_quad.as_ref(),
    ) {
        (true, None) => Some(energy::eval_inv_dielectric_matrices(
            &eigenvectors,
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            (freq, stack),
        )?),
        (true, Some(_)) => {
            return Err(FerricError::General(
                "RPA: need_inv_dielectric_freq cannot be honoured on the Laplace chi0_backend \
                 (no inverse-dielectric evaluator); refusing rather than returning none"
                    .into(),
            ))
        }
        (false, _) => None,
    };

    _t_quad.end();
    // Stage-seam RSS safety net (Item 3): observability only, never a hard
    // error. This is the stage the memory incident's post-mortem flagged as
    // budget-blind — the per-worker frequency-quadrature scratch scales with
    // rayon thread count (see energy.rs/sternheimer.rs's panelled fix above),
    // so this checks whether actual RSS stayed near the preflight estimate
    // once that stage has fully drained.
    ferric_core::memory::warn_if_rss_over(
        "RPA freq_quad stage complete",
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
        1.1,
    );

    // Step 7: Integrate RPA correlation energy. Both branches evaluate the same
    // quantity; the log-det one just never formed the eigenvalues.
    let e_rpa = match trace_log_summands.as_ref() {
        Some(s) => energy::rpa_correlation_energy_from_summands(&quad_weights, s),
        None => energy::rpa_correlation_energy(&quad_weights, &eigenvalues_freq),
    };

    // Step 8: Diagnostic RI-dRPA energy (optional — full naux²×N_quad cost).
    let e_rpa_dft_diag = if config.run_diagnostics {
        Some(diagnostics::ri_drpa_energy(
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            &quad_weights,
            config.memory_budget_bytes,
        )?)
    } else {
        None
    };

    Ok(PdepRpaResult {
        e_rpa,
        e_singles: None,
        n_eigenpotentials: stage.n_keep,
        eigenvalues_static: stage.eigenvalues_static,
        eigenpotentials: stage.eigenpotentials_aux,
        dressed_eigenvectors: eigenvectors,
        quad_freqs,
        quad_weights,
        eigenvalues_freq,
        inv_dielectric_freq,
        e_rpa_dft_diag,
        eigensolver_converged: stage.eigensolver_converged,
        route: RpaEnergyRoute::StaticEigenbasis,
    })
}

/// Shape check for the metric factor `F` of a parts entry: `(naux, naux_src)`
/// with `naux_src >= naux` (see [`ferric_mo::intermediates::RpaIntermediates::v_inv_sqrt`]).
///
/// The rectangular case is exactly the periodic RS-GDF factor after a lindep
/// cut; handing in its untransposed map `W` `(naux_ao, naux_kept)` instead of
/// `Wᵀ` fails here (`nrows = naux_ao != naux_kept`) rather than panicking in
/// the back-transform GEMM (#573).
fn check_metric_factor(f: &Array2<f64>, naux: usize) -> Result<(), String> {
    if f.nrows() != naux || f.ncols() < naux {
        return Err(format!(
            "v_inv_sqrt is {:?}, expected F of shape (naux, naux_src) = ({naux}, >= {naux}) with \
             B = F·(Q|ia) and eigenpotentials c = Fᵀ·u; a periodic RS-GDF caller must pass the \
             TRANSPOSE of RsGdf::metric_inv_sqrt()",
            f.dim()
        ));
    }
    Ok(())
}

/// Full-rank closed-shell dRPA energy from caller-supplied parts: RI
/// intermediates plus the ACTIVE occupied/virtual orbital energies, with no
/// `Molecule`, orbital `PreparedBasis` or aux `PreparedBasis`.
///
/// Added for the periodic (Gamma-point) driver in `ferric-pbc`, whose
/// `b_ov` comes from a lattice-summed, lindep-filtered RS-GDF tensor: there
/// is no molecular aux basis whose `nbasis()` equals `inter.naux` (the
/// filter drops metric eigenvectors), and the denominators carry a Madelung
/// shift the caller applies itself, so neither `dfbs` nor `rhf.eps_r()` can be
/// read here. [`run_pdep_rpa_from_intermediates`] is NOT modified and does
/// not call this function; the molecular path is unchanged by construction.
///
/// # What it runs (the same calls as the molecular default path)
///
/// The `(Eigensolver::Dense, Chi0Sparsity::Dense)` arm of
/// `run_pdep_rpa_eigensolve` (full-rank identity seed →
/// [`static_eigs::full_rank_dense_static_eigs`], i.e. one dense `eigh` of
/// `ε̃(0) = I + Π(0)`), the same [`PdepRpaConfig::n_kept_modes`] count, then
/// the same frequency evaluators and energy integrators as
/// [`run_pdep_rpa_from_intermediates`]. Fed the molecular `inter` and
/// `rhf.eps_r()` slices with an admissible config, it returns the
/// molecular energy bit for bit (`ferric-pbc/tests/pbc_drpa.rs`).
///
/// # Metric factor convention (`inter.v_inv_sqrt`)
///
/// `F = v_inv_sqrt` is `(naux, naux_src)` with `b_ov = F·(Q|ia)`, and the
/// exported eigenpotentials are the physical aux coefficients `c = Fᵀ·u` —
/// the ONE convention of [`ferric_mo::intermediates::RpaIntermediates::v_inv_sqrt`],
/// identical to the molecular drivers'. A periodic RS-GDF caller therefore
/// passes `RsGdf::metric_inv_sqrt().t()` (`Wᵀ`, rectangular after a lindep
/// cut), never `W`; a factor whose row count is not `naux` is refused. Until
/// #573 the closed- and open-shell parts entries read opposite conventions
/// (`F·u` vs `Fᵀ·u`), so one of them was always wrong for any non-symmetric
/// factor. Pinned by `tests/pdep_eigenpotentials_are_physical.rs`
/// (`parts_entries_*`): `cᵀVc = I`, `cᵀ(V+Π)c = diag(λ)` for a rectangular,
/// non-symmetric `F`.
///
/// # Refused configurations (config honesty: errors, never silent)
///
/// * `trunc_thresh != 0` — PDEP truncation on this path is unmeasured, and
///   the molecular atom seed it would select sizes itself from
///   `dfbs.natoms()`, which does not exist here.
/// * `chi0_sparsity` other than `Dense` — the Boys-screened path rebuilds a
///   molecular 3-index tensor.
/// * `chi0_backend` other than `Dense`, `eigensolver` other than `Dense` —
///   not needed by any caller yet; refused rather than half-supported.
/// * shape mismatches between `b_ov`, `naux`, `nocc`, `nvir` and the energy
///   slices; a `v_inv_sqrt` that is not `(naux, >= naux)`; any non-positive or
///   non-finite `e_ia`.
///
/// `config.frozen_core` is ignored (it is baked into `inter` and the slices
/// by the caller). The memory ceiling check is the molecular one
/// ([`budget::estimate_peak_bytes`] with no resident AO tensor, `nao = 0`),
/// without a pool reservation: the caller owns the `b_ov` it passes in.
pub fn run_pdep_rpa_from_parts(
    inter: &ferric_mo::intermediates::RpaIntermediates,
    eps_occ: &[f64],
    eps_vir: &[f64],
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    let (nocc, nvir, naux) = (inter.nocc, inter.nvir, inter.naux);
    let b_ov = &inter.b_ov;
    let err = |m: String| {
        Err(FerricError::General(format!(
            "run_pdep_rpa_from_parts: {m}"
        )))
    };
    if config.trunc_thresh != 0.0 {
        return err(format!(
            "trunc_thresh must be 0 (full rank) on this path, got {}",
            config.trunc_thresh
        ));
    }
    if !matches!(config.chi0_sparsity, Chi0Sparsity::Dense) {
        return err("chi0_sparsity must be Dense (Boys screening needs a molecule)".into());
    }
    if !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return err("chi0_backend must be Dense".into());
    }
    if !matches!(config.eigensolver, Eigensolver::Dense) {
        return err("eigensolver must be Dense (one full-rank eigh)".into());
    }
    if config.quadrature.n_points == 0 {
        return err("quadrature.n_points must be > 0".into());
    }
    if naux == 0 || nocc == 0 || nvir == 0 {
        return err(format!(
            "empty space (naux {naux}, nocc {nocc}, nvir {nvir})"
        ));
    }
    if b_ov.dim() != (naux, nocc * nvir) {
        return err(format!(
            "b_ov is {:?}, expected (naux, nocc·nvir) = ({naux}, {})",
            b_ov.dim(),
            nocc * nvir
        ));
    }
    if let Err(m) = check_metric_factor(&inter.v_inv_sqrt, naux) {
        return err(m);
    }
    if eps_occ.len() != nocc || eps_vir.len() != nvir {
        return err(format!(
            "{} occupied / {} virtual energies for nocc {nocc}, nvir {nvir}",
            eps_occ.len(),
            eps_vir.len()
        ));
    }
    if let Some((homo, lumo)) = ungapped(eps_occ, eps_vir) {
        return err(format!(
            "every e_ia = ε_a − ε_i must be finite and > 0 (HOMO {homo}, LUMO {lumo}); the dRPA \
             frequency integral is undefined otherwise"
        ));
    }

    // Molecular-style ceiling check (no AO tensor on this path).
    let shape = |tier: Option<Tier>| budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_quad: config.quadrature.n_points,
        n_workers: 1, // the loops run as many as the budget has room for
        n_keep: naux,
        grid: None,
        nao: 0,
        inv_dielectric: tier,
    };
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    let in_memory = budget::estimate_peak_bytes(shape(Some(Tier::Memory)));
    let stack = if config.need_inv_dielectric_freq {
        inverse_dielectric::placement(
            (config.quadrature.n_points, naux),
            in_memory <= budget_bytes,
        )?
    } else {
        Tier::Memory
    };
    let est = budget::estimate_peak_bytes(shape(config.need_inv_dielectric_freq.then_some(stack)));
    ferric_core::memory::check_alloc(
        &format!("RPA (from parts) preflight (naux={naux}, nocc={nocc}, nvir={nvir})"),
        est,
        budget_bytes,
    )?;

    // Eigensolve: the (`Eigensolver::Dense`, dense χ₀) arm, verbatim.
    let lz = static_eigs::full_rank_dense_static_eigs(
        b_ov,
        (eps_occ, eps_vir),
        config.memory_budget_bytes,
    )?;
    let n_keep = config.n_kept_modes(&lz.eigenvalues);
    let eigenvalues_static: Vec<f64> = lz.eigenvalues[..n_keep].to_vec();
    let eigenvectors = lz.eigenvectors.slice(ndarray::s![.., ..n_keep]).to_owned();
    // c = Fᵀ·u, the ONE `RpaIntermediates::v_inv_sqrt` convention (#573) —
    // the same back-transform as `run_pdep_rpa_eigensolve`. (`F·u` is correct only for an untransposed RS-GDF map.)
    let eigenpotentials_aux = inter.v_inv_sqrt.t().dot(&eigenvectors);
    let grid = quadrature::build_quadrature(&config.quadrature, &[(eps_occ, eps_vir)])?;
    let (quad_freqs, quad_weights) = (grid.freqs, grid.weights);

    let logdet_ok = !config.need_eigenvalues_freq && !config.need_inv_dielectric_freq;
    let (e_rpa, eigenvalues_freq) = if logdet_ok {
        let s = energy::eval_trace_log_summands_budgeted(
            &eigenvectors,
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            config.memory_budget_bytes,
        )?;
        (
            energy::rpa_correlation_energy_from_summands(&quad_weights, &s),
            Array2::<f64>::zeros((0, 0)),
        )
    } else {
        let ev = energy::eval_eigenvalues_at_frequencies_budgeted(
            &eigenvectors,
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            config.memory_budget_bytes,
        )?;
        (energy::rpa_correlation_energy(&quad_weights, &ev), ev)
    };
    let inv_dielectric_freq = if config.need_inv_dielectric_freq {
        Some(energy::eval_inv_dielectric_matrices(
            &eigenvectors,
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            (config.memory_budget_bytes.into(), stack),
        )?)
    } else {
        None
    };
    let e_rpa_dft_diag = if config.run_diagnostics {
        Some(diagnostics::ri_drpa_energy(
            b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            &quad_weights,
            config.memory_budget_bytes,
        )?)
    } else {
        None
    };
    if !e_rpa.is_finite() {
        return err(format!("non-finite dRPA energy {e_rpa}"));
    }
    Ok(PdepRpaResult {
        e_rpa,
        e_singles: None,
        n_eigenpotentials: n_keep,
        eigenvalues_static,
        eigenpotentials: eigenpotentials_aux,
        dressed_eigenvectors: eigenvectors,
        quad_freqs,
        quad_weights,
        eigenvalues_freq,
        inv_dielectric_freq,
        e_rpa_dft_diag,
        eigensolver_converged: lz.converged(),
        route: RpaEnergyRoute::StaticEigenbasis,
    })
}

/// Refuse a spin channel (alpha, beta: occupied and virtual energies) without a
/// finite, positive gap. An empty channel passes.
pub(crate) fn refuse_ungapped_spins(spins: [(&[f64], &[f64]); 2]) -> Result<(), FerricError> {
    // χ₀'s scale factors are sqrt(2 e_ia / (ω² + e_ia²)): a non-positive or
    // non-finite e_ia makes them NaN, which would surface only as an opaque
    // LAPACK failure in the full-rank eigh. Refuse it here with the gap, as
    // `run_u_pdep_rpa_from_parts` already does. (A ROHF/ROKS reference whose
    // returned orbitals and stored spin Focks belonged to different
    // determinants produced exactly this; see `OccupationGuard::exit_labels`.)
    for (label, (eo, ev)) in ["alpha", "beta"].into_iter().zip(spins) {
        if eo.is_empty() || ev.is_empty() {
            continue;
        }
        refuse_ungapped(eo, ev, label, "run_u_pdep_rpa")?;
    }
    Ok(())
}

/// Open-shell PDEP-RPA energy (UHF or ROHF reference).
///
/// Dispatches on `rhf.spin`:
/// * `Restricted`  — error (use [`run_pdep_rpa`] instead).
/// * `Unrestricted` / `RestrictedOpen` — builds per-spin B_ov_α and
///   B_ov_β, diagonalizes the *summed* dielectric ε̃ = I + Π_α + Π_β,
///   integrates RPA correlation via the same trace-log quadrature.
///
/// A ROHF/ROKS reference is first semi-canonicalized
/// ([`ferric_scf::semicanonical::unrestricted_reference`]): each spin gets the
/// orbitals and orbital energies of its own Fock operator `F_σ`, diagonalized in
/// its occupied and virtual blocks. A UHF reference is used as-is.
///
/// # Supported options (the closed-shell `PdepRpaConfig` knobs)
///
/// * `eigensolver`: `Dense` (default; one full-rank `eigh` of `ε̃_U(0)`) and
///   `Projected` (identity seed; full rank unless `eigensolver_max_vecs` is
///   smaller). Either is then truncated by `trunc_thresh`.
/// * `chi0_backend`: `Dense` and `Laplace { n_quad }` (one Laplace
///   quadrature per spin, each on that spin's own gap range).
/// * `run_diagnostics`: fills `e_rpa_dft_diag` with the full-basis
///   [`diagnostics::u_ri_drpa_energy`] (no eigensolver, no truncation).
/// * `need_inv_dielectric_freq`: Dense backend only.
///
/// # ROHF singles
///
/// On ROHF orbitals (Hartree-Fock, not ROKS) the result carries the
/// second-order singles energy in [`PdepRpaResult::e_singles`], apart from the
/// ring energy `e_rpa`; their sum is [`PdepRpaResult::e_corr_total`]. It is the plain
/// second-order term, not the renormalized one (rSE). A UHF reference has none
/// (Brillouin), and a ROKS or UKS one gets none: there it would need the
/// Hartree-Fock Fock matrix of the Kohn-Sham orbitals.
///
/// For the energy alone, [`run_u_pdep_rpa_energy`] also runs with both spins'
/// `B(P|ia)` on disk or recomputed.
///
/// # Refused (config honesty: errors, never silent)
///
/// * `chi0_sparsity = BoysScreened`. The screened χ₀ representation
///   ([`screen::build_screened_bov_boys`]) is built from a closed-shell
///   reference (`mos_r`, `fock_r`, `nelec / 2` occupied); no per-spin
///   version exists.
/// * `chi0_backend = Laplace` with `need_inv_dielectric_freq = true`: the
///   inverse-dielectric stack is built on the Dense backend only.
///
/// `need_eigenvalues_freq = false` is accepted and has no effect:
/// `eigenvalues_freq` is always populated on this path (no open-shell
/// log-det evaluator).
pub fn run_u_pdep_rpa(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    run_u_pdep_rpa_fitted(mol, obs, dfbs, op, rhf, config, &RiFit::Coulomb)
}

/// [`run_u_pdep_rpa_fitted`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `scf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn run_u_pdep_rpa_fitted_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    run_u_pdep_rpa_fitted(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        scf,
        config,
        fit,
    )
}

/// [`run_u_pdep_rpa`] with an explicit RI fitting metric (see
/// [`run_pdep_rpa_fitted`]).
#[allow(clippy::too_many_arguments)]
pub fn run_u_pdep_rpa_fitted(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    use ferric_mo::intermediates::compute_rpa_intermediates_spin_fitted;
    use ferric_scf::Spin;
    check_fit_supported(fit, config, "U-PDEP-RPA")?;

    if matches!(rhf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "run_u_pdep_rpa: use run_pdep_rpa for closed-shell results".into(),
        ));
    }
    // Refuse the Boys-screened χ₀ before any integral work: the screened
    // representation is closed-shell only (see the doc comment).
    if let Chi0Sparsity::BoysScreened { .. } = config.chi0_sparsity {
        return Err(FerricError::General(format!(
            "run_u_pdep_rpa: chi0_sparsity {:?} is the Boys-screened χ₀, which is implemented \
             for closed-shell (RHF) references only; use chi0_sparsity = \"dense\" for an \
             open-shell reference",
            config.chi0_sparsity
        )));
    }
    let e_singles = reference_singles(mol, rhf, config.frozen_core)?;
    // ROHF/ROKS -> per-spin semi-canonical orbitals and energies; UHF borrowed.
    let rhf_view = ferric_scf::semicanonical::unrestricted_reference(mol, rhf)?;
    let rhf: &ScfResult = &rhf_view;

    let nmo = [
        ferric_core::orbitals::retained_mo_count(rhf.mos_a())?,
        ferric_core::orbitals::retained_mo_count(rhf.mos_b())?,
    ];
    let UPdepPreflight {
        bytes,
        ao_budget,
        freq,
        stack,
        label,
    } = u_pdep_preflight(mol, obs, nmo, dfbs, config)?;
    ferric_core::memory::check_alloc(
        &label,
        bytes,
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )?;

    // The AO tier's budget (what both spins' planes leave), out of memory
    // under `storage = "disk"` / `"recompute"`. An omega-RI fit gates its
    // own planes on this budget and keeps the whole of it.
    let ao_budget = b_ov_store::ao_source_budget(
        if fit.is_coulomb() {
            ao_budget.max(1)
        } else {
            ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes)
        },
        dfbs.nbasis(),
        obs.nbasis(),
    )?;
    let _t_setup = crate::timing::Stage::start("updep:rpa_intermediates(ERI3+metric+MOtransform)");
    let spaces = rhf.orbital_spaces(mol, config.frozen_core)?;
    let inter_a = compute_rpa_intermediates_spin_fitted(
        obs,
        dfbs,
        op,
        rhf,
        &spaces,
        Some(ao_budget),
        true,
        fit,
    )?;
    let inter_b = compute_rpa_intermediates_spin_fitted(
        obs,
        dfbs,
        op,
        rhf,
        &spaces,
        Some(ao_budget),
        false,
        fit,
    )?;
    _t_setup.end();
    debug_assert_eq!(inter_a.naux, inter_b.naux);
    let r = u_pdep_rpa_from_intermediates(&inter_a, &inter_b, rhf, (config, freq, stack))?;
    Ok(PdepRpaResult { e_singles, ..r })
}

/// The singles energy an RPA correlation energy on `scf` includes
/// ([`ferric_scf::singles::rohf_singles_energy`]): `Some` for ROHF orbitals
/// only.
pub(crate) fn reference_singles(
    mol: &Molecule,
    scf: &ScfResult,
    frozen_core: usize,
) -> Result<Option<f64>, FerricError> {
    Ok(ferric_scf::singles::rohf_singles_energy(mol, scf, frozen_core)?.map(|e| e.total()))
}

/// What the U-PDEP-RPA pre-flight decides, from cheap shape values only.
struct UPdepPreflight {
    /// The figure checked against the budget.
    bytes: usize,
    /// What the AO source may hold beside both spins' planes.
    ao_budget: usize,
    /// The frequency loop's panel allowance.
    freq: energy::PanelAllowance,
    /// Where the inverse-dielectric matrices go.
    stack: Tier,
    /// The check's label.
    label: String,
}

/// [`UPdepPreflight`] of a run. `nmo` is `[α, β]`: the orbitals the reference
/// retained, or before the SCF the basis size, their upper bound.
fn u_pdep_preflight(
    mol: &Molecule,
    obs: &PreparedBasis,
    nmo: [usize; 2],
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<UPdepPreflight, FerricError> {
    // Pre-flight peak-memory gate (M2-style fail-fast, see budget.rs). Cheap
    // shape values only, for BOTH spins: both spins'
    // planes stay resident through the spin-summed dielectric, while the AO
    // tensor lives through the builds only (`u_pdep_charge`).
    let nbas = obs.nbasis();
    let naux = dfbs.nbasis();
    let spaces = OrbitalSpaces::unrestricted(mol, nmo, config.frozen_core)?;
    let [a, b] = spaces.alpha_beta()?;
    let (nocc_a, nvir_a, nocc_b, nvir_b) = (a.nocc, a.nvir, b.nocc, b.nvir);
    let n_keep = naux;
    // The retained stack is spin-SUMMED, not per-spin: U-GW builds ONE
    // ε̃_U = I + Π_α + Π_β and inverts it, so there is a single n_quad x m^2
    // stack for the pair. Charge it on the alpha shape only — charging both
    // would double-count it, which is the over-estimation direction and
    // would refuse U-GW jobs that fit.
    let shape_a = budget::PeakEstimateShape {
        naux,
        nocc: nocc_a,
        nvir: nvir_a,
        n_quad: config.quadrature.n_points,
        n_workers: 1, // the loops run as many as the budget has room for
        n_keep,
        grid: None,
        nao: nbas,
        inv_dielectric: config.need_inv_dielectric_freq.then_some(Tier::Memory),
    };
    let shape_b = budget::PeakEstimateShape {
        naux,
        nocc: nocc_b,
        nvir: nvir_b,
        n_quad: config.quadrature.n_points,
        n_workers: 1,
        n_keep,
        grid: None,
        // The AO tensor is spin-INDEPENDENT (one (naux, nao, nao) source
        // feeds both channels), so it is charged on the alpha shape only —
        // charging it twice would refuse U-RPA jobs that fit.
        nao: 0,
        inv_dielectric: None,
    };
    let (mut bytes, mut ao_budget, mut freq) = u_pdep_charge((shape_a, shape_b), config);
    let mut stack = Tier::Memory;
    if shape_a.inv_dielectric.is_some() {
        let nov = (nocc_a * nvir_a).max(nocc_b * nvir_b);
        let width =
            energy::unrestricted_panel_width(naux, nov, energy::panel_sizing_workers(), freq);
        let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
        stack = stack_tier(shape_a, (bytes, 0, budget_bytes), (width, nov))?;
        let shape_a = budget::PeakEstimateShape {
            inv_dielectric: Some(stack),
            ..shape_a
        };
        (bytes, ao_budget, freq) = u_pdep_charge((shape_a, shape_b), config);
    }
    let label = format!(
        "U-PDEP-RPA preflight (naux={naux}, nocc_a={nocc_a}, nvir_a={nvir_a}, \
         nocc_b={nocc_b}, nvir_b={nvir_b})"
    );
    Ok(UPdepPreflight {
        bytes,
        ao_budget,
        freq,
        stack,
        label,
    })
}

/// The bytes the U-PDEP-RPA pre-flight ([`run_u_pdep_rpa`]) checks against
/// the budget for this system and `config`.
#[doc(hidden)]
pub fn u_pdep_charge_bytes(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<usize, FerricError> {
    Ok(u_pdep_preflight(mol, obs, [obs.nbasis(); 2], dfbs, config)?.bytes)
}

/// The U-PDEP-RPA ceiling-check figure, the AO source's budget and the
/// frequency loop's panel allowance.
///
/// Charged by phase ([`budget::scan_charge_unrestricted`], without its pair
/// loop): both spins' metric and `b_ov` planes for the whole run, and beside
/// them the larger of the build (AO tensor at the tier it takes, stream chunk)
/// and the dRPA (one spin-summed eigensolve, both projections, the loop's
/// per-worker scratch, and the inverse-dielectric stack when asked for).
///
/// Without a SET budget (config, kwarg or environment) the loop runs at full
/// width. Under one the dense loop panels like the closed-shell one: its
/// scratch is sized against what the budget leaves beside the planes resident
/// through it ([`budget::panel_budget_beside`]) and charged at that width. The
/// Laplace-chi0 loop is not panelled and keeps the figure of every plane at
/// once ([`budget::estimate_peak_bytes`] per spin).
fn u_pdep_charge(
    (shape_a, shape_b): (budget::PeakEstimateShape, budget::PeakEstimateShape),
    config: &PdepRpaConfig,
) -> (usize, usize, energy::PanelAllowance) {
    let limit = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    let (resolved, explicit) = (limit.bytes, limit.explicit_bytes());
    if !frequency_loop_is_panelled(config) {
        let (all, resident) = every_plane_at_once([shape_a, shape_b]);
        // The allowance bounds how many frequencies run at once, no panel.
        return (
            all,
            resolved,
            budget::panel_budget_beside(explicit, resident),
        );
    }
    // The inverse-dielectric matrices: one set per run, charged on alpha.
    let stack = budget::estimate_peak_bytes(shape_a).saturating_sub(budget::estimate_peak_bytes(
        budget::PeakEstimateShape {
            inv_dielectric: None,
            ..shape_a
        },
    ));
    let resident = budget::scan_persistent_bytes(shape_a)
        .saturating_add(budget::scan_persistent_bytes(shape_b))
        .saturating_add(budget::unrestricted_static_eigensolve_bytes((
            shape_a, shape_b,
        )))
        .saturating_add(stack);
    let allowance = budget::panel_budget_beside(explicit, resident);
    let nov = |s: budget::PeakEstimateShape| s.nocc.saturating_mul(s.nvir);
    let width = energy::unrestricted_panel_width(
        shape_a.n_keep.min(shape_a.naux),
        nov(shape_a).max(nov(shape_b)).max(1),
        energy::panel_sizing_workers(),
        allowance,
    );
    let stream = |s| ferric_mo::mo_rows::mo_stream_scratch_bytes(shape_a.naux, nov(s));
    let c = budget::scan_charge_unrestricted(
        (shape_a, shape_b),
        resolved,
        width,
        stream(shape_a).max(stream(shape_b)),
    );
    let build = c.ao_resident.saturating_add(c.stream_scratch);
    let drpa = resident.saturating_add(c.drpa_soft);
    let total = drpa.max(c.persistent.saturating_add(build));
    (total, c.ao_budget, allowance)
}

/// Both spins' planes with nothing released in between
/// ([`budget::estimate_peak_bytes`] of each), and the part of them that is not
/// frequency scratch.
fn every_plane_at_once(shapes: [budget::PeakEstimateShape; 2]) -> (usize, usize) {
    let sum = |f: &dyn Fn(budget::PeakEstimateShape) -> usize| {
        shapes.iter().fold(0usize, |t, &s| t.saturating_add(f(s)))
    };
    let all = sum(&budget::estimate_peak_bytes);
    (all, all.saturating_sub(sum(&budget::quad_scratch_bytes)))
}

/// The part of [`run_u_pdep_rpa`] after the two spin intermediates are built:
/// slice each spin's active occupied / virtual energies out of the
/// UHF-shaped `rhf` (a ROHF reference must already be semi-canonicalized),
/// refuse an ungapped channel, and run the shared spin-summed core.
///
/// `run_u_pdep_rpa` calls this, and so does the open-shell rs-mp2-rpa driver,
/// which builds one pair of intermediates per operator and feeds it to both
/// the U-MP2 components and this dRPA.
pub(crate) fn u_pdep_rpa_from_intermediates(
    inter_a: &ferric_mo::intermediates::RpaIntermediates,
    inter_b: &ferric_mo::intermediates::RpaIntermediates,
    rhf: &ScfResult,
    (config, freq, stack): (&PdepRpaConfig, energy::PanelAllowance, Tier),
) -> Result<PdepRpaResult, FerricError> {
    // `rhf` is UHF-shaped here (a ROHF input was semi-canonicalized above).
    let (eps_occ_a, eps_vir_a) = inter_a.orbital_space().active_energies(rhf.eps_a());
    let (eps_occ_b, eps_vir_b) = inter_b.orbital_space().active_energies(rhf.eps_b());

    refuse_ungapped_spins([(eps_occ_a, eps_vir_a), (eps_occ_b, eps_vir_b)])?;

    // Everything below reads only the two intermediates, the four energy
    // slices and `config` (no mol/obs/dfbs/rhf), so it is shared verbatim with
    // `run_u_pdep_rpa_from_parts` — bit-identical by construction.
    u_pdep_rpa_core(
        inter_a,
        inter_b,
        (eps_occ_a, eps_vir_a),
        (eps_occ_b, eps_vir_b),
        (config, freq, stack),
    )
}

/// Open-shell full-rank dRPA energy from caller-supplied parts: the two
/// per-spin RI intermediates (sharing ONE aux metric) plus each spin's ACTIVE
/// occupied/virtual orbital energies, with no `Molecule`, orbital
/// `PreparedBasis`, aux `PreparedBasis` or `ScfResult`.
///
/// The open-shell sibling of [`run_pdep_rpa_from_parts`], added for the
/// periodic (Gamma-point) UHF driver in `ferric-pbc`, whose `b_ov` per spin is
/// transformed from ONE lattice-summed, lindep-filtered RS-GDF tensor and
/// whose occupied energies carry a per-spin Madelung shift the caller
/// applies. It runs exactly the post-intermediate part of
/// [`run_u_pdep_rpa`] (which calls the same private core): spin-summed
/// `ε̃(0) = I + Π_α + Π_β` (per-spin χ₀ prefactor 2), full-rank eigensolve,
/// the same frequency evaluator and energy integrator.
///
/// # Metric factor convention (`inter.v_inv_sqrt`)
///
/// `F = v_inv_sqrt` is `(naux, naux_src)` with `b_ov = F·(Q|ia)`, and the
/// exported eigenpotentials are the physical aux coefficients `c = Fᵀ·u` —
/// the ONE convention of [`ferric_mo::intermediates::RpaIntermediates::v_inv_sqrt`],
/// identical to the molecular drivers'. A periodic RS-GDF caller therefore
/// passes `RsGdf::metric_inv_sqrt().t()` (`Wᵀ`, rectangular after a lindep
/// cut), never `W`; a factor whose row count is not `naux` is refused. Until
/// #573 the closed- and open-shell parts entries read opposite conventions
/// (`F·u` vs `Fᵀ·u`), so one of them was always wrong for any non-symmetric
/// factor. Pinned by `tests/pdep_eigenpotentials_are_physical.rs`
/// (`parts_entries_*`): `cᵀVc = I`, `cᵀ(V+Π)c = diag(λ)` for a rectangular,
/// non-symmetric `F`.
///
/// # Refused configurations (config honesty: errors, never silent)
///
/// * `trunc_thresh != 0`, `chi0_sparsity != Dense`, `chi0_backend != Dense`,
///   `eigensolver != Dense` — as in the closed-shell parts path.
/// * `inter_a.naux != inter_b.naux` — a typed error here (the molecular path
///   only `debug_assert`s it): the spin-summed dielectric is meaningless
///   unless both channels live in the SAME aux basis.
/// * shape mismatches between each `b_ov`, `naux`, `nocc`, `nvir` and the
///   energy slices; a `v_inv_sqrt` that is not `(naux, >= naux)`; alpha and
///   beta factors that differ (the back-transform reads alpha's); any
///   non-positive or non-finite `e_ia` in a non-empty channel; both channels
///   empty.
///
/// One EMPTY spin channel (`nocc = 0` or `nvir = 0`, e.g. a high-spin
/// reference with no β electron) is accepted: it contributes nothing to Π.
/// `config.frozen_core` is ignored (baked into `inter_*` and the slices by
/// the caller). The memory ceiling check is the molecular one (sum of the
/// per-spin [`budget::estimate_peak_bytes`], no resident AO tensor).
pub fn run_u_pdep_rpa_from_parts(
    inter_a: &ferric_mo::intermediates::RpaIntermediates,
    inter_b: &ferric_mo::intermediates::RpaIntermediates,
    eps_occ_a: &[f64],
    eps_vir_a: &[f64],
    eps_occ_b: &[f64],
    eps_vir_b: &[f64],
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    let err = |m: String| {
        Err(FerricError::General(format!(
            "run_u_pdep_rpa_from_parts: {m}"
        )))
    };
    if config.trunc_thresh != 0.0 {
        return err(format!(
            "trunc_thresh must be 0 (full rank) on this path, got {}",
            config.trunc_thresh
        ));
    }
    if !matches!(config.chi0_sparsity, Chi0Sparsity::Dense) {
        return err("chi0_sparsity must be Dense (Boys screening needs a molecule)".into());
    }
    if !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return err("chi0_backend must be Dense".into());
    }
    if !matches!(config.eigensolver, Eigensolver::Dense) {
        return err("eigensolver must be Dense (one full-rank eigh)".into());
    }
    if config.quadrature.n_points == 0 {
        return err("quadrature.n_points must be > 0".into());
    }
    if inter_a.naux != inter_b.naux {
        return err(format!(
            "alpha and beta intermediates have different aux dimensions ({} vs {}); the \
             spin-summed dielectric needs ONE shared aux basis",
            inter_a.naux, inter_b.naux
        ));
    }
    let naux = inter_a.naux;
    if naux == 0 {
        return err("empty aux space (naux = 0)".into());
    }
    let mut any_nonempty = false;
    for (label, inter, eo, ev) in [
        ("alpha", inter_a, eps_occ_a, eps_vir_a),
        ("beta", inter_b, eps_occ_b, eps_vir_b),
    ] {
        let (nocc, nvir) = (inter.nocc, inter.nvir);
        if inter.b_ov.dim() != (naux, nocc * nvir) {
            return err(format!(
                "{label} b_ov is {:?}, expected (naux, nocc·nvir) = ({naux}, {})",
                inter.b_ov.dim(),
                nocc * nvir
            ));
        }
        if let Err(m) = check_metric_factor(&inter.v_inv_sqrt, naux) {
            return err(format!("{label} {m}"));
        }
        if eo.len() != nocc || ev.len() != nvir {
            return err(format!(
                "{label}: {} occupied / {} virtual energies for nocc {nocc}, nvir {nvir}",
                eo.len(),
                ev.len()
            ));
        }
        if nocc == 0 || nvir == 0 {
            continue;
        }
        any_nonempty = true;
        if let Some((homo, lumo)) = ungapped(eo, ev) {
            return err(format!(
                "{label}: every e_ia = ε_a − ε_i must be finite and > 0 (HOMO {homo}, LUMO \
                 {lumo}); the dRPA frequency integral is undefined otherwise"
            ));
        }
    }
    if !any_nonempty {
        return err("both spin channels are empty (no occupied-virtual pair)".into());
    }
    if inter_a.v_inv_sqrt != inter_b.v_inv_sqrt {
        return err(
            "alpha and beta carry different metric factors v_inv_sqrt; the eigenpotential \
             back-transform reads alpha's, so both spins must share ONE F"
                .into(),
        );
    }

    // Molecular-style ceiling check (per-spin sum, no AO tensor on this path).
    let shape = |nocc: usize, nvir: usize, stack: Option<Tier>| budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_quad: config.quadrature.n_points,
        n_workers: 1, // the loops run as many as the budget has room for
        n_keep: naux,
        grid: None,
        nao: 0,
        inv_dielectric: stack,
    };
    let planes = |stack| {
        every_plane_at_once([
            shape(inter_a.nocc, inter_a.nvir, stack),
            shape(inter_b.nocc, inter_b.nvir, None),
        ])
    };
    let limit = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    let stack = if config.need_inv_dielectric_freq {
        inverse_dielectric::placement(
            (config.quadrature.n_points, naux),
            planes(Some(Tier::Memory)).0 <= limit.bytes,
        )?
    } else {
        Tier::Memory
    };
    let (total, resident) = planes(config.need_inv_dielectric_freq.then_some(stack));
    ferric_core::memory::check_alloc(
        &format!(
            "U-PDEP-RPA (from parts) preflight (naux={naux}, nocc_a={}, nvir_a={}, nocc_b={}, \
             nvir_b={})",
            inter_a.nocc, inter_a.nvir, inter_b.nocc, inter_b.nvir
        ),
        total,
        limit.bytes,
    )?;

    // Under a set budget the loop panels and fans out into what the planes
    // above leave of it; otherwise it runs at full width.
    let freq = budget::panel_budget_beside(limit.explicit_bytes(), resident);
    let r = u_pdep_rpa_core(
        inter_a,
        inter_b,
        (eps_occ_a, eps_vir_a),
        (eps_occ_b, eps_vir_b),
        (config, freq, stack),
    )?;
    if !r.e_rpa.is_finite() {
        return err(format!("non-finite dRPA energy {}", r.e_rpa));
    }
    Ok(r)
}

/// The shared post-intermediate body of [`run_u_pdep_rpa`] and
/// [`run_u_pdep_rpa_from_parts`] (moved verbatim out of `run_u_pdep_rpa`).
fn u_pdep_rpa_core(
    inter_a: &ferric_mo::intermediates::RpaIntermediates,
    inter_b: &ferric_mo::intermediates::RpaIntermediates,
    (eps_occ_a, eps_vir_a): (&[f64], &[f64]),
    (eps_occ_b, eps_vir_b): (&[f64], &[f64]),
    (config, freq, stack): (&PdepRpaConfig, energy::PanelAllowance, Tier),
) -> Result<PdepRpaResult, FerricError> {
    let naux = inter_a.naux;

    if config.need_inv_dielectric_freq && !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return Err(FerricError::General(
            "U-PDEP-RPA: need_inv_dielectric_freq is supported on the Dense chi0_backend only \
             (the Laplace backend has no inverse-dielectric evaluator)"
                .into(),
        ));
    }

    let max_vecs = projected_space(config, naux);

    // Build per-spin Laplace quadratures if the Laplace χ₀ backend is
    // selected. Each spin has its own gap range so we keep two quadratures.
    let laplace_pair: Option<(laplace_chi0::LaplaceKernel, laplace_chi0::LaplaceKernel)> =
        match config.chi0_backend {
            Chi0Backend::Dense => None,
            Chi0Backend::Laplace { n_quad } => {
                let qa = laplace_chi0::build_laplace_for_gaps(eps_occ_a, eps_vir_a, n_quad)?;
                let qb = if eps_occ_b.is_empty() {
                    // Empty spin channel: build a degenerate quadrature; it
                    // never gets used in the per-spin accumulator (early-out).
                    qa.clone()
                } else {
                    laplace_chi0::build_laplace_for_gaps(eps_occ_b, eps_vir_b, n_quad)?
                };
                Some((qa, qb))
            }
        };

    // References, not clones: both `b_ov`s are read again by the frequency loop.
    let b_a = &inter_a.b_ov;
    let b_b = &inter_b.b_ov;
    let ea_o = eps_occ_a;
    let ea_v = eps_vir_a;
    let eb_o = eps_occ_b;
    let eb_v = eps_vir_b;
    let _t_eig = crate::timing::Stage::start("updep:eigensolve");
    let lap = laplace_pair.as_ref();
    let static_eigs = match config.eigensolver {
        // The spin-summed ε̃_U(0) = I + Π_α + Π_β, one SYRK of B_σ∘s_σ(0) per spin
        // into one triangle, with each spin's own Laplace quadrature.
        Eigensolver::Dense => {
            let s_a = laplace_chi0::static_scale_factors(ea_o, ea_v, 2.0, lap.map(|p| &p.0));
            let s_b = laplace_chi0::static_scale_factors(eb_o, eb_v, 2.0, lap.map(|p| &p.1));
            static_eigs::full_rank_static_eigs(
                &[(b_a, &s_a), (b_b, &s_b)],
                config.memory_budget_bytes,
            )?
        }
        Eigensolver::Projected => static_eigs::projected_static_eigs(naux, max_vecs, None, |v| {
            let chan_a = channel::RpaChannel::new(b_a, ea_o, ea_v);
            let chan_b = channel::RpaChannel::new(b_b, eb_o, eb_v);
            match lap {
                None => sternheimer::dielectric_apply_unrestricted(v, &chan_a, &chan_b, 0.0),
                Some((qa, qb)) => laplace_chi0::dielectric_matrix_laplace_unrestricted(
                    v, &chan_a, qa, &chan_b, qb, 0.0,
                ),
            }
        })?,
    };
    _t_eig.end();
    let n_keep = config.n_kept_modes(&static_eigs.eigenvalues);

    let eigenvalues_static: Vec<f64> = static_eigs.eigenvalues[..n_keep].to_vec();
    let eigenvectors = static_eigs
        .eigenvectors
        .slice(ndarray::s![.., ..n_keep])
        .to_owned();

    let _t_quad = crate::timing::Stage::start("updep:freq_quad(lambda+invdielectric)");
    // Physical aux coefficients c_α = Fᵀ · u_α (see run_pdep_rpa_eigensolve),
    // the ONE `RpaIntermediates::v_inv_sqrt` convention (#573). inter_a/inter_b
    // share the aux metric, hence the same factor F (the parts entry refuses
    // two different ones).
    let eigenpotentials_aux = inter_a.v_inv_sqrt.t().dot(&eigenvectors);

    let grid = quadrature::build_quadrature(
        &config.quadrature,
        &[(eps_occ_a, eps_vir_a), (eps_occ_b, eps_vir_b)],
    )?;
    let (quad_freqs, quad_weights) = (grid.freqs, grid.weights);

    let freq_chan_a = channel::RpaChannel::new(&inter_a.b_ov, eps_occ_a, eps_vir_a);
    let freq_chan_b = channel::RpaChannel::new(&inter_b.b_ov, eps_occ_b, eps_vir_b);
    let eigenvalues_freq = match laplace_pair.as_ref() {
        None => energy::eval_eigenvalues_unrestricted_panelled(
            &eigenvectors,
            (&freq_chan_a, &freq_chan_b),
            &quad_freqs,
            freq,
        )?,
        Some((qa, qb)) => energy::eval_eigenvalues_at_frequencies_laplace_unrestricted(
            &eigenvectors,
            &freq_chan_a,
            qa,
            &freq_chan_b,
            qb,
            &quad_freqs,
            freq,
        )?,
    };

    let e_rpa = energy::rpa_correlation_energy(&quad_weights, &eigenvalues_freq);

    // Gated on `need_inv_dielectric_freq` (M9): only U-GW consumes the
    // nquad inverse-dielectric matrices; energy-only runs skip it.
    let inv_dielectric_freq = match (config.need_inv_dielectric_freq, laplace_pair.as_ref()) {
        (true, None) => Some(energy::eval_inv_dielectric_matrices_unrestricted(
            &eigenvectors,
            &freq_chan_a,
            &freq_chan_b,
            &quad_freqs,
            (freq, stack),
        )?),
        (true, Some(_)) => return Err(FerricError::General(
            "U-PDEP-RPA: need_inv_dielectric_freq cannot be honoured on the Laplace chi0_backend \
                 (no inverse-dielectric evaluator); refusing rather than returning none"
                .into(),
        )),
        (false, _) => None,
    };
    _t_quad.end();

    // Full-basis U-RI-dRPA diagnostic (spin-summed ε̃ assembled densely at
    // every ω_k; no eigensolver, no truncation).
    let e_rpa_dft_diag = if config.run_diagnostics {
        Some(diagnostics::u_ri_drpa_energy(
            &freq_chan_a,
            &freq_chan_b,
            &quad_freqs,
            &quad_weights,
            config.memory_budget_bytes,
        )?)
    } else {
        None
    };

    Ok(PdepRpaResult {
        e_rpa,
        e_singles: None,
        n_eigenpotentials: n_keep,
        eigenvalues_static,
        eigenpotentials: eigenpotentials_aux,
        dressed_eigenvectors: eigenvectors,
        quad_freqs,
        quad_weights,
        eigenvalues_freq,
        inv_dielectric_freq,
        e_rpa_dft_diag,
        eigensolver_converged: static_eigs.converged(),
        route: RpaEnergyRoute::StaticEigenbasis,
    })
}

#[cfg(test)]
mod drpa_phase_tests {
    use super::*;
    use ferric_core::memory::pool::{MemoryPool, Reservation};

    /// The static eigensolve finds every eigenpair from a narrow seed whatever
    /// the budget. Catches: a subspace cap taken from the budget, which at
    /// 1 MB gave 8 vectors here and so an RPA energy from 8 of the 60 modes.
    #[test]
    fn the_rank_of_the_static_eigensolve_does_not_follow_the_budget() {
        use ndarray_linalg::{EigValsh, UPLO};
        let naux = 60;
        // 1 + B B^T: symmetric, every eigenvalue at least 1, none degenerate.
        let b = Array2::from_shape_fn((naux, naux), |(i, j)| {
            ((i * 7 + j * 13) as f64).sin() / (1.0 + i.abs_diff(j) as f64)
        });
        let a = Array2::<f64>::eye(naux) + b.dot(&b.t());
        let mut want = a.eigvalsh(UPLO::Upper).unwrap().to_vec();
        want.reverse();
        let seed =
            Array2::from_shape_fn((naux, 4), |(i, j)| ((i + 1) * (j + 2)) as f64).mapv(f64::cos);
        let solve = |space: usize| {
            static_eigs::projected_static_eigs(naux, space, Some(seed.clone()), |v| {
                v.t().dot(&a.dot(v))
            })
            .unwrap()
        };
        let cut = solve(8);
        assert_eq!(
            cut.eigenvalues.len(),
            8,
            "vacuous: the space does not cut the rank"
        );
        assert!(!cut.converged());
        for budget in [None, Some(1 << 20), Some(1 << 40)] {
            let config = PdepRpaConfig {
                eigensolver: Eigensolver::Projected,
                memory_budget_bytes: budget,
                ..Default::default()
            };
            let got = solve(projected_space(&config, naux));
            assert!(got.converged(), "{budget:?}");
            assert_eq!(got.eigenvalues.len(), naux, "{budget:?}");
            for (g, w) in got.eigenvalues.iter().zip(&want) {
                assert!((g - w).abs() < 1e-10 * want[0], "{budget:?}: {g} vs {w}");
            }
        }
    }

    /// A frequency panel that the pool narrows to whole blocks of its sum moves
    /// no bit and is a plain note; one below a block is a change unless the pool
    /// is the budget itself, and the loop's own note does not hide that. FAILS if
    /// every narrowed loop is recorded as changed, or a cut one in a pool smaller
    /// than the budget as the user's budget.
    #[test]
    fn only_a_cut_frequency_panel_is_recorded_as_a_change() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let prepared = |name: &str| {
            PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap()
        };
        let (obs, dfbs) = (prepared("cc-pvdz"), prepared("cc-pvdz-ri"));
        let config = PdepRpaConfig {
            memory_budget_bytes: Some(1 << 30),
            ..Default::default()
        };
        let planes = budget::EnergyRoutePlanes::AuxBasisLogDet;
        let (mut shape, charge, set) =
            closed_shell_charge(&mol, &obs, obs.nbasis(), &dfbs, &config, planes).unwrap();
        (shape.naux, shape.nocc, shape.nvir) = (100, 10, 100);
        let workers = energy::panel_sizing_workers();
        let scratch = |columns: usize| workers * 100 * (columns + 100) * 8;
        let at_in = |capacity: usize, columns: usize| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            let mut held = RpaPoolCharge::new(
                Reservation::inert("planes"),
                "t".into(),
                (shape, charge, set),
            );
            held.nominal_scratch = usize::MAX;
            let room = MemoryPool::with_capacity_bytes(scratch(columns));
            let tier = held.reserve_drpa_phase_in(Some(room)).unwrap();
            let width = energy::panel_width(100, 1000, workers, tier);
            energy::warn_if_panel_collapsed(width, 1000, tier);
            let c = choices::snapshot();
            pool::clear_global();
            assert_eq!(c.len(), 1, "{c:?}");
            (width, c[0].narrowed.is_some(), c[0].changed.is_some())
        };
        let at = |columns: usize| at_in(1 << 30, columns);
        assert_eq!(at(1000), (1000, false, false));
        assert_eq!(at(600), (512, false, false));
        assert_eq!(at(100), (100, false, true));
        let budget = ferric_core::memory::resolve_numeric_budget(None).bytes;
        assert_eq!(at_in(budget, 100), (100, true, false));
    }

    /// Catches: the panel tier, or the pre-flight charge, decided by the
    /// scratch of the live workers, so that a pool with room for two workers'
    /// scratch but not eight ran full width at two threads and panelled at
    /// eight (other last bits of ε̃), and a budget admitted at one thread was
    /// refused at 64.
    #[test]
    fn neither_the_charge_nor_the_panel_tier_reads_the_thread_count() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let prepared = |name: &str| {
            PreparedBasis::new(&mol, &ferric_core::basis::bundled(name).unwrap()).unwrap()
        };
        let (obs, dfbs) = (prepared("cc-pvdz"), prepared("cc-pvdz-ri"));
        let config = PdepRpaConfig {
            memory_budget_bytes: Some(1 << 30),
            ..Default::default()
        };
        let planes = budget::EnergyRoutePlanes::AuxBasisLogDet;
        let charge =
            || closed_shell_charge(&mol, &obs, obs.nbasis(), &dfbs, &config, planes).unwrap();
        let on = |threads: usize, room: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    // Its own pool: other tests of this binary read the process one.
                    let pool = MemoryPool::with_capacity_bytes(room);
                    let (shape, c, allowance) = charge();
                    let mut held = RpaPoolCharge::new(
                        Reservation::inert("planes"),
                        "t".into(),
                        (shape, c, allowance),
                    );
                    let tier = held.reserve_drpa_phase_in(Some(pool)).unwrap();
                    (
                        c.total,
                        u_pdep_charge_bytes(&mol, &obs, &dfbs, &config).unwrap(),
                        tier,
                    )
                })
        };
        let (shape, c, set) = charge();
        let (naux, nov) = (shape.naux, shape.nocc * shape.nvir);
        assert_eq!(c.drpa_soft, 8 * naux * (nov + naux), "one worker's scratch");
        let width = |a| energy::panel_width(naux, nov, energy::panel_sizing_workers(), a);
        assert_eq!(width(set), nov, "the set budget is ample");
        for (room, full) in [(2 * c.drpa_soft, false), (8 * c.drpa_soft, true)] {
            let one = on(1, room);
            assert_eq!(width(one.2) == nov, full, "room {room}");
            for threads in [4, 64] {
                assert_eq!(on(threads, room), one, "{threads} threads, room {room}");
            }
        }
    }
}
