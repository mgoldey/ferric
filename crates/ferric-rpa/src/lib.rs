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
//! which oversubscribes and hurts wall-clock by 3-5×. For best performance
//! set `OPENBLAS_NUM_THREADS=1` (or `BLIS_NUM_THREADS=1`) so each rayon
//! worker gets a dedicated single-threaded BLAS call.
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
/// Davidson eigensolver for the static dielectric matrix.
pub mod davidson;
/// Diagnostic RI-dRPA energy for cross-validation.
pub mod diagnostics;
/// Dispersion coefficients: isotropic/anisotropic C6 via Casimir-Polder integration.
pub mod dispersion;
/// DLPNO-RPA (domain-based local pair natural orbital RPA). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod dlpno_rpa;
/// Imaginary-frequency quadrature evaluation and RPA correlation energy.
pub mod energy;
/// The panel-outer frequency loop: one dielectric accumulator per frequency
/// over the ov panels of `B(P|ia)` from any source (memory, disk, recomputed).
pub mod panel_freq;

pub mod energy_route;
/// RPA variants with exchange (SOSEX, RPAx-I/II, RPAX2, Szabo-Ostlund), dense reference route.
pub mod exchange_variants;
/// RPA nuclear gradient via finite-difference.
pub mod gradient;
/// Analytic closed-shell RI-dRPA nuclear gradient (Z-vector relaxed densities).
pub mod gradient_analytic;
/// Block Lanczos eigensolver for the static dielectric matrix.
pub mod lanczos;
/// Laplace-separable chi0 kernel for the PDEP dielectric matvec.
pub mod laplace_chi0;
/// MPI-distributed PDEP-RPA frequency quadrature.
#[cfg(feature = "mpi")]
pub mod mpi_rpa;
/// Geometry optimization using RPA gradients.
pub mod optimize;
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
/// Short-range MP2 + long-range RPA composite method.
pub mod rs_mp2_rpa;
pub mod rs_mp2_rpa_local;
/// Boys-screened B-tile construction for sparse chi0.
pub mod screen;
/// Boys-localized seed vectors for the dielectric eigensolver (no production caller). Research route, feature `research`.
#[cfg(feature = "research")]
pub mod seeds;
/// Dense Sternheimer (Adler-Wiser) chi0 and dielectric matrix evaluation.
pub mod sternheimer;
/// Sparse Sternheimer chi0 via Boys-screened B-tiles.
pub mod sternheimer_sparse;
/// Stage timing instrumentation for PDEP-RPA.
pub mod timing;
/// Both spins' `B(P|ia)` on the tensor store (open-shell log-det dRPA and
/// SR-MP2 + LR-RPA scan).
pub mod u_b_ov_store;

pub use lanczos::{run_lanczos_full_rank, run_lanczos_seeded, LanczosResult};
pub use rs_mp2_rpa::{
    open_scan_plan, rs_mp2_lr_rpa, rs_mp2_lr_rpa_erf_terf_scan, rs_mp2_lr_rpa_erf_terf_scan_on,
    rs_mp2_lr_rpa_on, rs_mp2_lr_rpa_points, rs_mp2_lr_rpa_points_on, rs_mp2_lr_rpa_r0_scan,
    rs_mp2_lr_rpa_r0_scan_on, rs_mp2_lr_rpa_scan, rs_mp2_lr_rpa_scan_on, ErfTerfGrid, RangeTerms,
    RingSelection, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult, ScanPoint,
};

pub use energy_route::{
    aux_route_charge, aux_route_charge_bytes, aux_route_charge_bytes_on, aux_route_charge_on,
    exact_drpa_config, run_pdep_rpa_energy, run_pdep_rpa_energy_from_intermediates,
    run_pdep_rpa_energy_on, run_u_pdep_rpa_energy, run_u_pdep_rpa_energy_on, RpaEnergyRoute,
    EXACT_DRPA_QUAD_POINTS,
};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::omega_ri::RiFit;
use ferric_mp2::rimp2::{compute_rpa_intermediates_fitted, RiMp2Config};
use ferric_scf::{PreparedAux, ScfResult};
use ndarray::{Array1, Array2};

pub use config::{Chi0Backend, Chi0Sparsity, Eigensolver, PdepRpaConfig};
pub use dispersion::{
    casimir_polder_c6, pdep_dynamic_polarizability, ts_dynamic_polarizability, C6Result,
    DispersionPartition, DynamicPolarizability,
};
pub use exchange_variants::{
    rpax_peak_bytes, run_rpa_variants, run_rpax, ChannelStability, RingIntegrals, RingProblem,
    RpaVariant, RpaVariantsConfig, RpaVariantsResult, RpaxChannel, RpaxResult, VariantOutcome,
};
pub use screen::{build_screened_bov, build_screened_bov_boys, ScreenedBov};

/// Crate-wide serialization for tests that SET or transitively READ the
/// process-global `FERRIC_MEM_BUDGET_GB` / `FERRIC_LANCZOS_PANEL` / legacy
/// budget env vars. `ao_rpa`, `lanczos`, and `rs_mp2_rpa` each independently
/// mutate one of these (a private per-module lock cannot stop a cross-module
/// race — e.g. `lanczos_panel_width_honors_explicit_budget_argument` asserts
/// the NO-env-set default (256) via `lanczos::lanczos_panel_width`, which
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
/// `lanczos_panel_width_honors_explicit_budget_argument` (got 986, expected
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
            ["FERRIC_MEM_BUDGET_GB", "FERRIC_LANCZOS_PANEL"]
                .into_iter()
                .map(|k| {
                    let prev = std::env::var(k).ok();
                    std::env::remove_var(k);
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
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

/// Allocating wrapper that dispatches the χ₀ kernel (Dense vs Laplace) based on
/// whether a `LaplaceQuadrature` is supplied.
///
/// This is the single seam through which the Davidson/Lanczos callbacks select
/// the backend. `eval_eigenvalues_at_frequencies` has its own (faster) in-place
/// path because it lives in the hot post-Davidson loop where rhs_scaled/out
/// scratch buffers are reused across frequencies.
fn dielectric_apply(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    laplace: Option<&ferric_quadrature::LaplaceQuadrature>,
) -> Array2<f64> {
    match laplace {
        None => sternheimer::dielectric_matrix(v_mat, b_ov, eps_occ, eps_vir, omega),
        Some(q) => laplace_chi0::dielectric_matrix_laplace(v_mat, b_ov, eps_occ, eps_vir, omega, q),
    }
}

/// Build an atom-localized seed for Davidson in the dressed aux basis.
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

/// Build a Davidson/Lanczos seed from a Boys-screened B-tile representation.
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
    /// Davidson eigenvectors in the V^{-1/2}-dressed RI basis, shape (naux, M).
    /// These are the raw Davidson/Lanczos output before back-transformation and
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
    pub inv_dielectric_freq: Option<Vec<Array2<f64>>>,
    /// RI-dRPA sanity-check energy (None unless run_diagnostics=true).
    pub e_rpa_dft_diag: Option<f64>,
    /// Whether the static-dielectric eigensolve (Davidson or Lanczos, per
    /// `config.eigensolver`) met its residual-norm convergence tolerance.
    /// `false` means the eigenvalues/eigenpotentials above are the
    /// eigensolver's best-effort Ritz pairs after exhausting its iteration
    /// budget, not verified eigenpairs — Davidson itself hard-errors instead
    /// of ever returning `false` here (see [`davidson::DavidsonResult`]), so
    /// in practice only the Lanczos path (the default eigensolver) can set
    /// this `false`. Callers that need a hard guarantee should check this
    /// explicitly; the CLI and Python bindings only warn.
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
///   the static eigensolve planes (hard) and the per-worker
///   frequency-quadrature scratch (soft), which `energy::quad_panel_width`
///   already narrows when it does not fit, so a declined soft reservation
///   means the loop runs panelled.
///
/// The `(naux, nao, nao)` AO tensor is charged by `ThreeIndexSource` itself
/// for as long as it lives, at the tier the budget admits, and is gone before
/// the dRPA phase starts. The guards are held by the CALLER for the whole
/// solve: dropping them at the end of the preflight would credit the bytes
/// back before a single plane was allocated.
///
/// The panel allowance is what the budget leaves beside the planes resident
/// through the dRPA phase, or, when the soft scratch was declined, what the
/// pool actually has left.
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
}

impl RpaPoolCharge {
    fn new(
        _persistent: ferric_core::memory::pool::Reservation,
        label: String,
        n_workers: usize,
        (charge, allowance): (budget::ScanCharge, energy::PanelAllowance),
    ) -> Self {
        // `drpa_soft` is one worker's scratch times the workers that hold it.
        let nominal_scratch = (charge.drpa_soft / energy::frequency_scratch_workers(n_workers))
            .saturating_mul(energy::NOMINAL_PANEL_WORKERS);
        Self {
            _persistent,
            _drpa: Vec::new(),
            label,
            charge,
            nominal_scratch,
            allowance,
        }
    }

    /// The budget the AO tier is chosen at: what the run's budget leaves
    /// after the persistent planes and the stream chunk. Hand it to
    /// `ThreeIndexSource::build` through `RiMp2Config::memory_budget_bytes`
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
    /// The static eigensolve planes (hard) are reserved; the per-worker
    /// frequency scratch (soft) is taken when the pool has it, and the loop
    /// otherwise runs panelled to what the pool has left. Whether it does is
    /// decided at the nominal worker count, since the panel width moves the
    /// last bits of the dielectric; only the live workers' scratch is charged.
    pub(crate) fn reserve_drpa_phase(&mut self) -> Result<energy::PanelAllowance, FerricError> {
        self.reserve_drpa_phase_in(ferric_core::memory::pool::global())
    }

    /// [`Self::reserve_drpa_phase`] with the soft scratch taken from `scratch`
    /// (the process pool in production).
    fn reserve_drpa_phase_in(
        &mut self,
        scratch: Option<ferric_core::memory::pool::MemoryPool>,
    ) -> Result<energy::PanelAllowance, FerricError> {
        use ferric_core::memory::pool;
        if self.charge.drpa_hard > 0 {
            self._drpa.push(pool::reserve_global(
                &format!("{} [static eigensolve]", self.label),
                self.charge.drpa_hard,
            )?);
        }
        let soft_label = format!("{} [freq scratch]", self.label);
        match scratch {
            // Unbudgeted: the pool is inert, the loop sizes itself.
            None => Ok(self.allowance),
            Some(p) => match (p.available_bytes() >= self.nominal_scratch)
                .then(|| p.try_reserve(&soft_label, self.charge.drpa_soft))
                .flatten()
            {
                Some(r) => {
                    self._drpa.push(r);
                    Ok(self.allowance)
                }
                // Declined: the loop still runs, panelled to what is left.
                None => Ok(match p.available_bytes() {
                    0 => energy::PanelAllowance::NoRoom,
                    rest => energy::PanelAllowance::Scratch(rest),
                }),
            },
        }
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
pub(crate) fn closed_shell_charge(
    mol: &Molecule,
    obs: &PreparedBasis,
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
    use ferric_mp2::rimp2::active_occ;
    let naux = dfbs.nbasis();
    let nbas = obs.nbasis();
    let nocc_total = (mol.nelec() as usize) / 2;
    let nocc = active_occ(nocc_total, config.frozen_core)?;
    let nvir = nbas.saturating_sub(nocc_total);
    let n_workers = rayon::current_num_threads().max(1);
    let n_keep = naux; // trunc_thresh unknown pre-eigensolver; conservative upper bound
    let shape = budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_quad: config.quadrature.n_points,
        n_workers,
        n_keep,
        grid: None,
        // The (naux, nao, nao) AO tensor ThreeIndexSource holds while b_ov
        // streams out of it, at the tier the budget admits.
        nao: nbas,
        // Read the live flag, not a constant: under it the per-frequency
        // inverse-dielectric stack is RETAINED, so n_quad multiplies peak bytes
        // instead of only wall time. ferric_gw sets this for every GW method.
        need_inv_dielectric: config.need_inv_dielectric_freq,
    };
    // Charge the per-worker scratch at the width the frequency loop will
    // allocate. Under a SET budget (config, kwarg or environment) the panel
    // is sized against what that budget leaves BESIDE the planes resident
    // through the dRPA phase ([`budget::panel_budget_beside`], as the
    // rs-mp2-rpa scan does): the AO tensor is gone by then. Unbudgeted
    // (auto-detected) runs keep the full width. The Laplace-chi0 loop is
    // never panelled: full width.
    let resolved = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    let (charge, allowance) = closed_shell_charge_of(
        shape,
        planes,
        frequency_loop_is_panelled(config),
        (resolved.bytes, resolved.explicit_bytes()),
    );
    Ok((shape, charge, allowance))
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
    let stream = ferric_mp2::rimp2::mo_stream_scratch_bytes(shape.naux, nov);
    let at = |width: usize| budget::phased_run_charge(shape, planes, (budget_bytes, stream), width);
    let (allowance, panel_width) = if panelled {
        let floor = at(1);
        let allowance =
            budget::panel_budget_beside(explicit, floor.persistent.saturating_add(floor.drpa_hard));
        let width =
            energy::panel_width(shape.n_keep, nov, energy::panel_sizing_workers(), allowance);
        (allowance, width)
    } else {
        (energy::PanelAllowance::Unbudgeted, nov.max(1))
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
/// against the resolved budget. Returns the label the reservation reuses.
fn closed_shell_ceiling(
    shape: budget::PeakEstimateShape,
    charge: &budget::ScanCharge,
    config: &PdepRpaConfig,
    label_prefix: &str,
) -> Result<String, FerricError> {
    let budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_workers,
        ..
    } = shape;
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    let label = format!(
        "{label_prefix} preflight (naux={naux}, nocc={nocc}, nvir={nvir}, n_workers={n_workers})"
    );
    ferric_core::memory::check_alloc(
        &format!("{label} (AO tensor tier {})", charge.ao_tier.name()),
        charge.total,
        budget_bytes,
    )?;
    Ok(label)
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
        dfbs,
        config,
        budget::EnergyRoutePlanes::StaticEigenbasis,
    )?;
    // Only the ceiling check is a memory refusal; a shape error above (no
    // active occupied orbital, ...) propagates as it is.
    closed_shell_ceiling(shape, &charge, config, "PDEP-RPA")
        .map(|_| ())
        .map_err(|e| match e {
            FerricError::General(msg) => FerricError::MemoryExhausted(msg),
            other => other,
        })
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
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
    label_prefix: &str,
    planes: budget::EnergyRoutePlanes,
) -> Result<RpaPoolCharge, FerricError> {
    let (shape, charge, allowance) = closed_shell_charge(mol, obs, dfbs, config, planes)?;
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
        shape.n_workers,
        (charge, allowance),
    ))
}

/// Default Davidson subspace cap, derived from the memory budget.
///
/// The basis is `naux × max_vecs` doubles, and the expansion/Ritz/QR buffers
/// bring roughly 4 co-resident copies, so a quarter of the budget is allotted
/// and divided by `4 · naux · 8`.
///
/// Capped at the historical `3 · naux`, so an ample budget reproduces the
/// previous behavior exactly and only memory-constrained runs shrink the
/// subspace. Floored at a small multiple so Davidson always has room to build a
/// meaningful subspace — a cap of 1 or 2 would converge nothing.
///
/// Shrinking the subspace changes the converged eigenpairs only within
/// `eigensolver_conv_thresh` (Davidson restarts from the current Ritz vectors
/// when the basis fills, so the iterates, not the convergence criterion,
/// depend on the cap); mostly it changes the iteration count. That is the
/// difference from the MO-stream chunk, which k-blocks an accumulation.
/// Pure: the Davidson arms report a cap at its floor
/// ([`warn_if_davidson_collapsed`]).
fn davidson_default_max_vecs(naux: usize, budget_bytes: usize) -> usize {
    let per_vec_bytes = naux.max(1).saturating_mul(8).saturating_mul(4);
    let share = budget_bytes / 4;
    let derived = (share / per_vec_bytes.max(1)).max(DAVIDSON_MIN_VECS);
    derived.min(3 * naux.max(1))
}

/// The floor of [`davidson_default_max_vecs`].
const DAVIDSON_MIN_VECS: usize = 8;

/// Called by a Davidson eigensolve that runs with the budget-derived cap
/// `max_vecs` (not a user's `eigensolver_max_vecs`): warns when the budget
/// forced the floor.
fn warn_if_davidson_collapsed(config: &PdepRpaConfig, naux: usize, max_vecs: usize) {
    if config.eigensolver_max_vecs == 0
        && max_vecs == DAVIDSON_MIN_VECS
        && 3 * naux > DAVIDSON_MIN_VECS
    {
        ferric_core::memory::warn_width_collapsed(
            "PDEP Davidson subspace",
            max_vecs,
            3 * naux,
            ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
            "the Davidson subspace restarts at its minimum size; the eigenpairs still \
             converge to eigensolver_conv_thresh, but can move within that threshold \
             with the budget (set eigensolver_max_vecs to fix the subspace)",
        );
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
fn check_fit_supported(
    fit: &RiFit,
    config: &PdepRpaConfig,
    natoms: usize,
    who: &str,
) -> Result<(), FerricError> {
    if fit.is_coulomb() {
        return Ok(());
    }
    if !matches!(config.chi0_sparsity.resolve(natoms), Chi0Sparsity::Dense) {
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
/// dressed by `V~^-1 V V~^-1` ([`ferric_mp2::omega_ri::fit_dressing`]), so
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
    check_fit_supported(fit, config, mol.atoms.len(), "PDEP-RPA")?;
    // Bound at FUNCTION scope: the planes stay resident through
    // `compute_rpa_intermediates` and the whole
    // `run_pdep_rpa_from_intermediates` solve below.
    let mut pool_charge = preflight_check_closed_shell(
        mol,
        obs,
        dfbs,
        config,
        "PDEP-RPA",
        budget::EnergyRoutePlanes::StaticEigenbasis,
    )?;
    // Step 1: Build RI-MO B^P_ia tensor and V^{-1/2}. RPA only needs the
    // occ-vir block; skip the full-MP2 amplitudes/density that the gradient
    // path requires.
    let mp2_cfg = RiMp2Config {
        frozen_core: config.frozen_core,
        // The AO tier's budget (what the persistent planes leave), out of
        // memory under `storage = "disk"` / `"recompute"`.
        memory_budget_bytes: Some(b_ov_store::ao_source_budget(
            pool_charge.ao_budget(),
            dfbs.nbasis(),
            obs.nbasis(),
        )?),
        ..Default::default()
    };
    let _t_setup = crate::timing::Stage::start("pdep:rpa_intermediates(ERI3+metric+MOtransform)");
    let inter = compute_rpa_intermediates_fitted(mol, obs, dfbs, op, rhf, &mp2_cfg, fit)?;
    _t_setup.end();
    let freq = pool_charge.reserve_drpa_phase()?;
    run_pdep_rpa_from_intermediates_panelled(&inter, mol, obs, dfbs, op, rhf, (config, freq))
}

/// Output of the Davidson/Lanczos eigensolve stage (Steps 1-5 of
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
    pub laplace_chi0_quad: Option<ferric_quadrature::LaplaceQuadrature>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pdep_rpa_eigensolve(
    inter: &ferric_mp2::rimp2::RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<EigensolveStage, FerricError> {
    let b_ov = &inter.b_ov;
    let nocc = inter.nocc;
    let nvir = inter.nvir;
    let naux = inter.naux;
    let first_occ = inter.first_occ;
    let nocc_total = inter.nocc_total;

    // Step 2: Extract orbital energy slices.
    let eps_occ: Vec<f64> = rhf.eps_r()[first_occ..first_occ + nocc].to_vec();
    let eps_vir: Vec<f64> = rhf.eps_r()[nocc_total..nocc_total + nvir].to_vec();

    // Step 3: Run Davidson at ω=0.
    // The default subspace cap was a fixed 3·naux, bounding the Davidson basis
    // at naux·(3·naux)·8 bytes — 0.21 GB at naux=2976, 0.60 GB at naux=5000,
    // and ~4x that with the co-resident expansion/Ritz/QR buffers. It grows as
    // naux², and this file's own note asked for it to be gated on the budget
    // "if Davidson becomes the hot path at larger naux". Doing that now rather
    // than waiting: it is the same unguarded-subspace shape as CAS-CI's
    // Davidson, which crossed a 23 GB box.
    //
    // An explicit `eigensolver_max_vecs` still wins outright — a user who names
    // a subspace size gets it. Only the DEFAULT is budget-derived, and it is
    // capped at the historical 3·naux so an ample budget is unchanged.
    let max_vecs = if config.eigensolver_max_vecs == 0 {
        davidson_default_max_vecs(
            naux,
            ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
        )
    } else {
        config.eigensolver_max_vecs
    };

    // NOTE: these are references, not `b_ov.clone()` /
    // `eps_occ.clone()` / `eps_vir.clone()` owned copies moved into the
    // Davidson/Lanczos matvec closures below. None of
    // run_davidson_seeded/run_davidson_static/run_lanczos_full_rank_budgeted
    // require `'static` (they call `matvec` synchronously within their own
    // call frame, never spawning a thread or storing the closure past the
    // call — confirmed by reading davidson.rs/lanczos.rs), and `inter` (the
    // source of `b_ov`) is borrowed for this whole function's body (it's
    // read again below at `inter.v_inv_sqrt.t().dot(...)`), so the closures can
    // safely capture plain references instead. At benzene aug-cc-pVQZ scale
    // (naux≈2976, nov≈61740) `b_ov.clone()` alone would be ~1.4 GB — a pure
    // aliasing change, zero numerical effect (see `dense_legacy_path_clone_
    // elimination_is_bit_identical` regression test in this module).
    let b_ov_ref = b_ov;
    let eps_occ_ref = &eps_occ;
    let eps_vir_ref = &eps_vir;

    // Build the Laplace quadrature once if the Laplace χ₀ backend was selected.
    // The same `(t_l, w_l)` are reused at every (ω, V) inside the Davidson loop
    // and in the post-Davidson `eval_eigenvalues_at_frequencies` path.
    let laplace_chi0_quad: Option<ferric_quadrature::LaplaceQuadrature> = match config.chi0_backend
    {
        Chi0Backend::Dense => None,
        Chi0Backend::Laplace { n_quad } => Some(laplace_chi0::build_laplace_for_gaps(
            eps_occ_ref,
            eps_vir_ref,
            n_quad,
        )?),
    };
    let laplace_for_davidson = laplace_chi0_quad.clone();

    // Atom-localized seed gives 3·N_atoms scaling when n_desired ≪ naux (PDEP truncation
    // regime). When the caller asks for all naux modes (e.g. trunc_thresh = 0 for
    // apples-to-apples comparison with full RI-RPA), Davidson would have to grow the
    // subspace all the way back up — the identity seed converges faster in that case.
    //
    // Heuristic: when trunc_thresh > 0 AND naux > 4·N_atoms, use atom seed; otherwise
    // identity seed. This keeps the PDEP win for production runs without breaking the
    // full-basis verification path.
    let use_atom_seed = config.trunc_thresh > 0.0 && naux > 4 * dfbs.natoms();

    // Optional screened-tile representation (Boys-localized occupied,
    // per-orbital aux-row screening). Only used inside the Davidson/Lanczos
    // matvec closure when `chi0_sparsity = BoysScreened`. The post-Davidson
    // energy integration still uses the dense b_ov path for correctness.
    // Resolve Auto → Dense/BoysScreened by atom count (boys-screening-crossover).
    let resolved_sparsity = config.chi0_sparsity.resolve(mol.atoms.len());
    if let Chi0Sparsity::Auto {
        boys_thresh,
        atom_cutoff,
        ..
    } = config.chi0_sparsity
    {
        let picked = match resolved_sparsity {
            Chi0Sparsity::BoysScreened {
                thresh,
                dist_cutoff,
            } => {
                format!("BoysScreened{{{thresh:e}, dist_cutoff {dist_cutoff}}}")
            }
            _ => "Dense".to_string(),
        };
        let cmp = if mol.atoms.len() >= atom_cutoff {
            "≥"
        } else {
            "<"
        };
        eprintln!(
            "chi0_sparsity auto: {} atoms {cmp} cutoff {atom_cutoff} → {picked} (boys_thresh {boys_thresh:e})",
            mol.atoms.len()
        );
    }
    let _t_screen_build =
        crate::timing::Stage::start("pdep:boys_screen_build(localize+screened_3idx)");
    let screened_bov_opt: Option<ScreenedBov> = match resolved_sparsity {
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
        // `resolve` never returns Auto; this arm is unreachable but keeps the
        // match exhaustive without a catch-all that could hide a future variant.
        Chi0Sparsity::Auto { .. } => unreachable!("resolve() collapses Auto"),
    };
    _t_screen_build.end();

    let _t_eig = crate::timing::Stage::start("pdep:eigensolve(Davidson/Lanczos)");
    let davidson_result = match (config.eigensolver, screened_bov_opt.as_ref()) {
        // --- Sparse Boys-screened path ---
        (Eigensolver::Davidson, Some(sb)) => {
            warn_if_davidson_collapsed(config, naux, max_vecs);
            // Seed: localized-occupied → aux projection. Columns of the per-
            // orbital tile summed over virtuals and scattered back to full
            // naux via p_lists, then QR-orthonormalized. This is the "Boys
            // as seed" effect — falls out of the screened representation.
            let seed = build_boys_screened_seed(sb)?;
            let eps_vir_seed = eps_vir.clone();
            let sb_ref = sb;
            davidson::run_davidson_seeded(
                seed,
                |v_mat: &Array2<f64>, omega: f64| {
                    sternheimer_sparse::dielectric_matrix_screened(
                        v_mat,
                        sb_ref,
                        &eps_vir_seed,
                        omega,
                    )
                },
                config.eigensolver_conv_thresh,
                max_vecs,
                naux,
                false,
            )?
        }
        (Eigensolver::Lanczos, Some(sb)) => {
            let seed = build_boys_screened_seed(sb)?;
            let block_size = seed.ncols().max(1);
            let max_iter = (max_vecs / block_size).max(8);
            let eps_vir_lz = eps_vir.clone();
            let sb_ref = sb;
            let matvec = |v: &Array2<f64>| -> Array2<f64> {
                sternheimer_sparse::dielectric_apply_screened(v, sb_ref, &eps_vir_lz, 0.0)
            };
            let lz = lanczos::run_lanczos_seeded(
                seed,
                matvec,
                naux,
                max_iter,
                config.eigensolver_conv_thresh,
                config.verbose,
            )?;
            if !lz.converged {
                eprintln!(
                    "warning: PDEP eigenpotentials and the RPA energy built on them are \
                     best-effort: the Boys-screened Lanczos eigensolve did not converge ({})",
                    lanczos::lanczos_stall_summary(&lz, config.eigensolver_conv_thresh)
                );
            }
            davidson::DavidsonResult {
                eigenvalues: lz.eigenvalues,
                eigenvectors: lz.eigenvectors,
                converged: lz.converged,
            }
        }
        // --- Dense legacy path ---
        (Eigensolver::Davidson, None) => {
            warn_if_davidson_collapsed(config, naux, max_vecs);
            if use_atom_seed {
                let seed = build_atom_seed(dfbs)?;
                let laplace_q = laplace_for_davidson.as_ref();
                davidson::run_davidson_seeded(
                    seed,
                    |v_mat: &Array2<f64>, omega: f64| {
                        dielectric_apply(
                            v_mat,
                            b_ov_ref,
                            eps_occ_ref,
                            eps_vir_ref,
                            omega,
                            laplace_q,
                        )
                    },
                    config.eigensolver_conv_thresh,
                    max_vecs,
                    naux,
                    false,
                )?
            } else {
                let laplace_q = laplace_for_davidson.as_ref();
                davidson::run_davidson_static(
                    naux,
                    |v_mat: &Array2<f64>, omega: f64| {
                        dielectric_apply(
                            v_mat,
                            b_ov_ref,
                            eps_occ_ref,
                            eps_vir_ref,
                            omega,
                            laplace_q,
                        )
                    },
                    config.eigensolver_conv_thresh,
                    max_vecs,
                    naux,
                    false,
                )?
            }
        }
        // Targeted Lanczos is structurally unwinnable in the RI-GTO picture.
        // RI aux sets have ~20-30 functions/atom, so the PDEP mode fraction at
        // physical thresholds is 58-86% (vs <1% in WEST's PW basis). At M/naux
        // >40%, Krylov iteration (narrow m=26 GEMMs, poor BLAS saturation) is
        // slower than one dense SYRK+eigh. Measured: C8/DZ eigensolve 0.5s
        // dense vs 1.4s targeted; C8/TZ dense 3.3s, targeted >10min.
        // PDEP truncation savings come from the quadrature stage, not the
        // eigensolve, and post-eigensolve filtering already delivers them.
        (Eigensolver::Lanczos, None) => {
            // Full-rank identity seed (τ=0 or gradient path). Block Lanczos
            // with the naux-wide identity seed collapses to a single dense
            // eigh of A = ε̃(0) = I + Π. Assembles A in column-panels so the
            // matvec never materializes the whole naux-wide block at once.
            // Same χ₀ backend as the Davidson arm and the open-shell Lanczos
            // arm: with `Chi0Backend::Laplace` the static ε̃(0) being
            // diagonalized is the Laplace one, not the dense one. Either way
            // one SYRK of B∘s(0) (lanczos::full_rank_static_eigs).
            let scale = laplace_chi0::static_scale_factors(
                eps_occ_ref,
                eps_vir_ref,
                4.0,
                laplace_for_davidson.as_ref(),
            )?;
            let lz = lanczos::full_rank_static_eigs(
                &[(b_ov_ref, &scale)],
                naux,
                config.memory_budget_bytes,
            )?;
            davidson::DavidsonResult {
                eigenvalues: lz.eigenvalues,
                eigenvectors: lz.eigenvectors,
                converged: lz.converged,
            }
        }
    };
    _t_eig.end();
    // Stage-seam RSS safety net (Item 3): observability only, never a hard
    // error. The Davidson/Lanczos eigensolve is the other large co-resident
    // allocation `budget.rs::estimate_peak_bytes` accounts for (the assembled
    // naux×naux dielectric + its eigh output) — check actual RSS right after
    // it fully drains, before the (usually much smaller) truncation/quadrature
    // stages below.
    ferric_core::memory::warn_if_rss_over(
        "PDEP-RPA eigensolve stage complete",
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
        1.1,
    );

    // Step 4: Truncate by departure from identity (|λ_α(0) − 1| > trunc_thresh;
    // trunc_thresh = 0 keeps every mode, see PdepRpaConfig::n_kept_modes).
    let n_keep = config.n_kept_modes(&davidson_result.eigenvalues);

    let eigenvalues_static: Vec<f64> = davidson_result.eigenvalues[..n_keep].to_vec();
    let eigenvectors = davidson_result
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
    let (quad_freqs, quad_weights) = quadrature::build_quadrature(&config.quadrature);

    Ok(EigensolveStage {
        eigenvectors,
        eigenvalues_static,
        eigenpotentials_aux,
        n_keep,
        quad_freqs,
        quad_weights,
        eigensolver_converged: davidson_result.converged,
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
/// cannot silently diverge on the (replicated) Davidson/Lanczos setup because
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
/// and `frozen_core` dropped from the `RiMp2Config` that BUILDS the
/// intermediates — were caught immediately.
///
/// **Callers must keep `op` consistent with the operator used to build `inter`
/// anyway.** [`crate::rs_mp2_rpa`] makes three calls here with different
/// operators and is correct today, but by convention only: the argument is not
/// protecting it. If the Boys-screened path is ever made the default, a
/// mismatched `op` becomes a live wrong-answer bug rather than a no-op.
#[allow(clippy::too_many_arguments)]
pub fn run_pdep_rpa_from_intermediates(
    inter: &ferric_mp2::rimp2::RpaIntermediates,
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
        (config, config.memory_budget_bytes.into()),
    )
}

/// [`run_pdep_rpa_from_intermediates`] with the frequency loop's panel sized
/// by `freq` instead of `config.memory_budget_bytes`. A caller that holds
/// planes beside the dRPA (the rs-mp2-rpa scan) passes what the budget leaves
/// after them ([`budget::panel_budget_beside`]); everything else (the
/// eigensolve, the stage-seam check) still reads `config`.
pub(crate) fn run_pdep_rpa_from_intermediates_panelled(
    inter: &ferric_mp2::rimp2::RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    (config, freq): (&PdepRpaConfig, energy::PanelAllowance),
) -> Result<PdepRpaResult, FerricError> {
    let b_ov = &inter.b_ov;
    let nocc = inter.nocc;
    let nvir = inter.nvir;
    let first_occ = inter.first_occ;
    let nocc_total = inter.nocc_total;
    let eps_occ: Vec<f64> = rhf.eps_r()[first_occ..first_occ + nocc].to_vec();
    let eps_vir: Vec<f64> = rhf.eps_r()[nocc_total..nocc_total + nvir].to_vec();

    if config.need_inv_dielectric_freq && !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return Err(FerricError::General(
            "PDEP-RPA: need_inv_dielectric_freq is supported on the Dense chi0_backend only \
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
            (&eps_occ, &eps_vir),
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
                (&eps_occ, &eps_vir),
                &quad_freqs,
                freq,
            )?,
            // Not panelled: the pre-flights charge this loop at full width
            // (`frequency_loop_is_panelled`), so `freq` does not apply.
            Some(q) => energy::eval_eigenvalues_at_frequencies_laplace(
                &eigenvectors,
                b_ov,
                &eps_occ,
                &eps_vir,
                &quad_freqs,
                q,
            )?,
        }
    };

    // Step 6b: Per-frequency full inverse-dielectric matrices in the PDEP basis
    // (for the GW self-energy; not needed by the RPA energy). Only the dense
    // (non-Laplace) χ₀ path is wired here. Gated on `need_inv_dielectric_freq`
    // so energy-only runs never materialize the nquad × M² stack (~1.85 GB at
    // dimer/aTZ scale) — GW/BSE/property callers set the flag (M9).
    let inv_dielectric_freq = match (
        config.need_inv_dielectric_freq,
        stage.laplace_chi0_quad.as_ref(),
    ) {
        (true, None) => Some(energy::eval_inv_dielectric_matrices(
            &eigenvectors,
            b_ov,
            &eps_occ,
            &eps_vir,
            &quad_freqs,
        )?),
        (true, Some(_)) => return Err(FerricError::General(
            "PDEP-RPA: need_inv_dielectric_freq cannot be honoured on the Laplace chi0_backend \
                 (no inverse-dielectric evaluator); refusing rather than returning none"
                .into(),
        )),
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
        "PDEP-RPA freq_quad stage complete",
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
            &eps_occ,
            &eps_vir,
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
/// with `naux_src >= naux` (see [`ferric_mp2::rimp2::RpaIntermediates::v_inv_sqrt`]).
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
/// The `(Eigensolver::Lanczos, Chi0Sparsity::Dense)` arm of
/// `run_pdep_rpa_eigensolve` (full-rank identity seed →
/// [`lanczos::run_lanczos_full_rank_budgeted`], i.e. one dense `eigh` of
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
/// the ONE convention of [`ferric_mp2::rimp2::RpaIntermediates::v_inv_sqrt`],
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
/// * `chi0_backend` other than `Dense`, `eigensolver` other than `Lanczos` —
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
    inter: &ferric_mp2::rimp2::RpaIntermediates,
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
    if !matches!(config.eigensolver, Eigensolver::Lanczos) {
        return err("eigensolver must be Lanczos (full-rank dense eigh)".into());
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
    let n_workers = rayon::current_num_threads().max(1);
    let est = budget::estimate_peak_bytes(budget::PeakEstimateShape {
        naux,
        nocc,
        nvir,
        n_quad: config.quadrature.n_points,
        n_workers,
        n_keep: naux,
        grid: None,
        nao: 0,
        need_inv_dielectric: config.need_inv_dielectric_freq,
    });
    ferric_core::memory::check_alloc(
        &format!(
            "PDEP-RPA (from parts) preflight (naux={naux}, nocc={nocc}, nvir={nvir}, \
             n_workers={n_workers})"
        ),
        est,
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )?;

    // Eigensolve: the (Lanczos, Dense) full-rank arm, verbatim.
    let lz = lanczos::full_rank_dense_static_eigs(
        b_ov,
        (eps_occ, eps_vir),
        naux,
        config.memory_budget_bytes,
    )?;
    let n_keep = config.n_kept_modes(&lz.eigenvalues);
    let eigenvalues_static: Vec<f64> = lz.eigenvalues[..n_keep].to_vec();
    let eigenvectors = lz.eigenvectors.slice(ndarray::s![.., ..n_keep]).to_owned();
    // c = Fᵀ·u, the ONE `RpaIntermediates::v_inv_sqrt` convention (#573) —
    // the same back-transform as `run_pdep_rpa_eigensolve`. (`F·u` is correct only for an untransposed RS-GDF map.)
    let eigenpotentials_aux = inter.v_inv_sqrt.t().dot(&eigenvectors);
    let (quad_freqs, quad_weights) = quadrature::build_quadrature(&config.quadrature);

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
        eigensolver_converged: lz.converged,
        route: RpaEnergyRoute::StaticEigenbasis,
    })
}

/// `Some((HOMO, LUMO))` when the occupied/virtual energies do not have a
/// finite, positive gap (every χ₀ denominator e_ia = ε_a − ε_i must be > 0).
fn ungapped(eps_occ: &[f64], eps_vir: &[f64]) -> Option<(f64, f64)> {
    let homo = eps_occ.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lumo = eps_vir.iter().copied().fold(f64::INFINITY, f64::min);
    // f64::max/min skip a NaN, so check every energy, not just the extremes.
    let finite = eps_occ.iter().chain(eps_vir).all(|e| e.is_finite());
    let gapped = finite && homo.is_finite() && lumo.is_finite() && lumo - homo > 0.0;
    (!gapped).then_some((homo, lumo))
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
        if let Some((homo, lumo)) = ungapped(eo, ev) {
            return Err(FerricError::General(format!(
                "run_u_pdep_rpa: {label} orbital energies are not gapped (HOMO {homo}, LUMO \
                 {lumo}, gap {}); every e_ia = ε_a − ε_i must be finite and > 0 for χ₀. On a \
                 ROHF/ROKS reference these are the semi-canonical energies of the SCF's own \
                 spin Fock, so a negative gap means the reference's occupied block is not \
                 the lowest of its spin Fock (a non-aufbau state)",
                lumo - homo
            )));
        }
    }
    Ok(())
}

/// Open-shell PDEP-RPA energy (UHF or ROHF reference).
///
/// Dispatches on `rhf.spin`:
/// * `Restricted`  — error (use [`run_pdep_rpa`] instead).
/// * `Unrestricted` / `RestrictedOpen` — builds per-spin B_ov_α and
///   B_ov_β, runs Davidson on the *summed* dielectric ε̃ = I + Π_α + Π_β,
///   integrates RPA correlation via the same trace-log quadrature.
///
/// A ROHF/ROKS reference is first semi-canonicalized
/// ([`ferric_scf::semicanonical::unrestricted_reference`]): each spin gets the
/// orbitals and orbital energies of its own Fock operator `F_σ`, diagonalized in
/// its occupied and virtual blocks. A UHF reference is used as-is.
///
/// # Supported options (the closed-shell `PdepRpaConfig` knobs)
///
/// * `eigensolver`: `Lanczos` (default; full-rank dense `eigh` of
///   `ε̃_U(0)`) and `Davidson` (identity seed). Both are full rank, then
///   truncated by `trunc_thresh`.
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
/// * `chi0_sparsity = BoysScreened`, and `Auto` whenever it resolves to
///   `BoysScreened` for this molecule. The screened χ₀ representation
///   ([`screen::build_screened_bov_boys`]) is built from a closed-shell
///   reference (`mos_r`, `fock_r`, `nelec / 2` occupied); no per-spin
///   version exists. `Auto` resolving to `Dense` runs the dense path.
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
    use ferric_mp2::rimp2::compute_rpa_intermediates_spin_fitted;
    use ferric_scf::Spin;
    check_fit_supported(fit, config, mol.atoms.len(), "U-PDEP-RPA")?;

    if matches!(rhf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "run_u_pdep_rpa: use run_pdep_rpa for closed-shell results".into(),
        ));
    }
    // Refuse the Boys-screened χ₀ before any integral work: the screened
    // representation is closed-shell only (see the doc comment).
    if let Chi0Sparsity::BoysScreened { .. } = config.chi0_sparsity.resolve(mol.atoms.len()) {
        return Err(FerricError::General(format!(
            "run_u_pdep_rpa: chi0_sparsity {:?} resolves to the Boys-screened χ₀ for this \
             {}-atom molecule, which is implemented for closed-shell (RHF) references only; \
             use chi0_sparsity = \"dense\" for an open-shell reference",
            config.chi0_sparsity,
            mol.atoms.len()
        )));
    }
    let e_singles = reference_singles(mol, rhf, config.frozen_core)?;
    // ROHF/ROKS -> per-spin semi-canonical orbitals and energies; UHF borrowed.
    let rhf_view = ferric_scf::semicanonical::unrestricted_reference(mol, rhf)?;
    let rhf: &ScfResult = &rhf_view;

    let UPdepPreflight {
        bytes,
        ao_budget,
        freq,
        label,
    } = u_pdep_preflight(mol, obs, dfbs, config)?;
    ferric_core::memory::check_alloc(
        &label,
        bytes,
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )?;

    let mp2_cfg = RiMp2Config {
        frozen_core: config.frozen_core,
        // The AO tier's budget (what both spins' planes leave), out of memory
        // under `storage = "disk"` / `"recompute"`. An omega-RI fit gates its
        // own planes on this field and keeps the whole budget.
        memory_budget_bytes: Some(b_ov_store::ao_source_budget(
            if fit.is_coulomb() {
                ao_budget.max(1)
            } else {
                ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes)
            },
            dfbs.nbasis(),
            obs.nbasis(),
        )?),
        ..Default::default()
    };
    let _t_setup = crate::timing::Stage::start("updep:rpa_intermediates(ERI3+metric+MOtransform)");
    let inter_a =
        compute_rpa_intermediates_spin_fitted(mol, obs, dfbs, op, rhf, &mp2_cfg, true, fit)?;
    let inter_b =
        compute_rpa_intermediates_spin_fitted(mol, obs, dfbs, op, rhf, &mp2_cfg, false, fit)?;
    _t_setup.end();
    debug_assert_eq!(inter_a.naux, inter_b.naux);
    let r = u_pdep_rpa_from_intermediates(&inter_a, &inter_b, rhf, (config, freq))?;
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
    /// The check's label.
    label: String,
}

fn u_pdep_preflight(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<UPdepPreflight, FerricError> {
    // Pre-flight peak-memory gate (M2-style fail-fast, see budget.rs). Cheap
    // shape values only. Open-shell replicates compute_rpa_intermediates_spin's
    // internal nocc_total/nocc/nvir formula for BOTH spins: both spins'
    // planes stay resident through the spin-summed dielectric, while the AO
    // tensor lives through the builds only (`u_pdep_charge`).
    let nbas = obs.nbasis();
    let naux = dfbs.nbasis();
    let nelec_total = mol.nelec() as usize;
    let two_s = mol.multiplicity as i32 - 1;
    let nocc_total_a = ((nelec_total as i32 + two_s) / 2) as usize;
    let nocc_total_b = ((nelec_total as i32 - two_s) / 2) as usize;
    let nocc_a = ferric_mp2::rimp2::active_occ(nocc_total_a, config.frozen_core)?;
    let nocc_b = ferric_mp2::rimp2::active_occ(nocc_total_b, config.frozen_core)?;
    let nvir_a = nbas.saturating_sub(nocc_total_a);
    let nvir_b = nbas.saturating_sub(nocc_total_b);
    let n_workers = rayon::current_num_threads().max(1);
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
        n_workers,
        n_keep,
        grid: None,
        nao: nbas,
        need_inv_dielectric: config.need_inv_dielectric_freq,
    };
    let shape_b = budget::PeakEstimateShape {
        naux,
        nocc: nocc_b,
        nvir: nvir_b,
        n_quad: config.quadrature.n_points,
        n_workers,
        n_keep,
        grid: None,
        // The AO tensor is spin-INDEPENDENT (one (naux, nao, nao) source
        // feeds both channels), so it is charged on the alpha shape only —
        // charging it twice would refuse U-RPA jobs that fit.
        nao: 0,
        need_inv_dielectric: false,
    };
    let (bytes, ao_budget, freq) = u_pdep_charge((shape_a, shape_b), config);
    let label = format!(
        "U-PDEP-RPA preflight (naux={naux}, nocc_a={nocc_a}, nvir_a={nvir_a}, \
         nocc_b={nocc_b}, nvir_b={nvir_b}, n_workers={n_workers})"
    );
    Ok(UPdepPreflight {
        bytes,
        ao_budget,
        freq,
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
    Ok(u_pdep_preflight(mol, obs, dfbs, config)?.bytes)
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
    let resolved = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    if !frequency_loop_is_panelled(config) {
        let all = budget::estimate_peak_bytes(shape_a)
            .saturating_add(budget::estimate_peak_bytes(shape_b));
        return (all, resolved, energy::PanelAllowance::Unbudgeted);
    }
    // The retained inverse stack: one per run, charged on alpha.
    let stack = budget::estimate_peak_bytes(shape_a).saturating_sub(budget::estimate_peak_bytes(
        budget::PeakEstimateShape {
            need_inv_dielectric: false,
            ..shape_a
        },
    ));
    let resident = budget::scan_persistent_bytes(shape_a)
        .saturating_add(budget::scan_persistent_bytes(shape_b))
        .saturating_add(budget::unrestricted_static_eigensolve_bytes((
            shape_a, shape_b,
        )))
        .saturating_add(stack);
    let explicit = ferric_core::memory::resolve_budget(config.memory_budget_bytes).explicit_bytes();
    let allowance = budget::panel_budget_beside(explicit, resident);
    let nov = |s: budget::PeakEstimateShape| s.nocc.saturating_mul(s.nvir);
    let width = energy::unrestricted_panel_width(
        shape_a.n_keep.min(shape_a.naux),
        nov(shape_a).max(nov(shape_b)).max(1),
        energy::panel_sizing_workers(),
        allowance,
    );
    let stream = |s| ferric_mp2::rimp2::mo_stream_scratch_bytes(shape_a.naux, nov(s));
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

/// The part of [`run_u_pdep_rpa`] after the two spin intermediates are built:
/// slice each spin's active occupied / virtual energies out of the
/// UHF-shaped `rhf` (a ROHF reference must already be semi-canonicalized),
/// refuse an ungapped channel, and run the shared spin-summed core.
///
/// `run_u_pdep_rpa` calls this, and so does the open-shell rs-mp2-rpa driver,
/// which builds one pair of intermediates per operator and feeds it to both
/// the U-MP2 components and this dRPA.
pub(crate) fn u_pdep_rpa_from_intermediates(
    inter_a: &ferric_mp2::rimp2::RpaIntermediates,
    inter_b: &ferric_mp2::rimp2::RpaIntermediates,
    rhf: &ScfResult,
    (config, freq): (&PdepRpaConfig, energy::PanelAllowance),
) -> Result<PdepRpaResult, FerricError> {
    let eps_occ_a: Vec<f64> =
        rhf.eps_a()[inter_a.first_occ..inter_a.first_occ + inter_a.nocc].to_vec();
    let eps_vir_a: Vec<f64> =
        rhf.eps_a()[inter_a.nocc_total..inter_a.nocc_total + inter_a.nvir].to_vec();
    // `rhf` is UHF-shaped here (a ROHF input was semi-canonicalized above).
    let eps_b_full: &[f64] = rhf.eps_b();
    let eps_occ_b: Vec<f64> =
        eps_b_full[inter_b.first_occ..inter_b.first_occ + inter_b.nocc].to_vec();
    let eps_vir_b: Vec<f64> =
        eps_b_full[inter_b.nocc_total..inter_b.nocc_total + inter_b.nvir].to_vec();

    refuse_ungapped_spins([(&eps_occ_a, &eps_vir_a), (&eps_occ_b, &eps_vir_b)])?;

    // Everything below reads only the two intermediates, the four energy
    // slices and `config` (no mol/obs/dfbs/rhf), so it is shared verbatim with
    // `run_u_pdep_rpa_from_parts` — bit-identical by construction.
    u_pdep_rpa_core(
        inter_a,
        inter_b,
        (&eps_occ_a, &eps_vir_a),
        (&eps_occ_b, &eps_vir_b),
        (config, freq),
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
/// the ONE convention of [`ferric_mp2::rimp2::RpaIntermediates::v_inv_sqrt`],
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
///   `eigensolver != Lanczos` — as in the closed-shell parts path.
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
    inter_a: &ferric_mp2::rimp2::RpaIntermediates,
    inter_b: &ferric_mp2::rimp2::RpaIntermediates,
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
    if !matches!(config.eigensolver, Eigensolver::Lanczos) {
        return err("eigensolver must be Lanczos (full-rank dense eigh)".into());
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
    let n_workers = rayon::current_num_threads().max(1);
    let est = |nocc: usize, nvir: usize, need_inv: bool| {
        budget::estimate_peak_bytes(budget::PeakEstimateShape {
            naux,
            nocc,
            nvir,
            n_quad: config.quadrature.n_points,
            n_workers,
            n_keep: naux,
            grid: None,
            nao: 0,
            need_inv_dielectric: need_inv,
        })
    };
    let total = est(inter_a.nocc, inter_a.nvir, config.need_inv_dielectric_freq)
        .saturating_add(est(inter_b.nocc, inter_b.nvir, false));
    ferric_core::memory::check_alloc(
        &format!(
            "U-PDEP-RPA (from parts) preflight (naux={naux}, nocc_a={}, nvir_a={}, nocc_b={}, \
             nvir_b={}, n_workers={n_workers})",
            inter_a.nocc, inter_a.nvir, inter_b.nocc, inter_b.nvir
        ),
        total,
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )?;

    // Charged at full width above, so the loop runs at full width.
    let r = u_pdep_rpa_core(
        inter_a,
        inter_b,
        (eps_occ_a, eps_vir_a),
        (eps_occ_b, eps_vir_b),
        (config, energy::PanelAllowance::Unbudgeted),
    )?;
    if !r.e_rpa.is_finite() {
        return err(format!("non-finite dRPA energy {}", r.e_rpa));
    }
    Ok(r)
}

/// The shared post-intermediate body of [`run_u_pdep_rpa`] and
/// [`run_u_pdep_rpa_from_parts`] (moved verbatim out of `run_u_pdep_rpa`).
fn u_pdep_rpa_core(
    inter_a: &ferric_mp2::rimp2::RpaIntermediates,
    inter_b: &ferric_mp2::rimp2::RpaIntermediates,
    (eps_occ_a, eps_vir_a): (&[f64], &[f64]),
    (eps_occ_b, eps_vir_b): (&[f64], &[f64]),
    (config, freq): (&PdepRpaConfig, energy::PanelAllowance),
) -> Result<PdepRpaResult, FerricError> {
    let naux = inter_a.naux;

    if config.need_inv_dielectric_freq && !matches!(config.chi0_backend, Chi0Backend::Dense) {
        return Err(FerricError::General(
            "U-PDEP-RPA: need_inv_dielectric_freq is supported on the Dense chi0_backend only \
             (the Laplace backend has no inverse-dielectric evaluator)"
                .into(),
        ));
    }

    let max_vecs = if config.eigensolver_max_vecs == 0 {
        // Budget-derived default, capped at the historical 3·naux (see the
        // closed-shell path above).
        davidson_default_max_vecs(
            naux,
            ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
        )
    } else {
        config.eigensolver_max_vecs
    };

    // Build per-spin Laplace quadratures if the Laplace χ₀ backend is
    // selected. Each spin has its own gap range so we keep two quadratures.
    let laplace_pair: Option<(
        ferric_quadrature::LaplaceQuadrature,
        ferric_quadrature::LaplaceQuadrature,
    )> = match config.chi0_backend {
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

    // Eigensolve. Lanczos is preferred per [[ferric-rpa-status]]; Davidson
    // is kept as fallback to mirror the closed-shell dispatch.
    // NOTE (memory fix): these were `inter_a.b_ov.clone()` / `inter_b.b_ov
    // .clone()` plus owned copies of the four eigenvalue vectors, so the
    // matvec closures below could `move` owned data into themselves.
    //
    // The closed-shell path above already removed exactly these clones (see
    // its "NOTE (2026-07-21 memory fix)"), for reasons that apply verbatim
    // here: neither `run_lanczos_full_rank_budgeted` nor `run_davidson_static`
    // requires `'static` — both call `matvec` synchronously inside their own
    // call frame, never spawning a thread and never storing the closure past
    // the call — so a plain borrow suffices. The U path was simply never
    // given the same treatment.
    //
    // The cost of the omission is worse here than it was closed-shell,
    // because `inter_a`/`inter_b` are NOT dropped after the eigensolve: they
    // are read again below (`inter_a.v_inv_sqrt`, and both `b_ov`s feed the
    // frequency channels), so each clone was co-resident with its original for
    // the entire eigensolve AND quadrature stage — `2 * naux * (nocc_a*nvir_a
    // + nocc_b*nvir_b) * 8` bytes of pure duplicate.
    //
    // It also made the pre-flight gate above under-count: that gate sums
    // `estimate_peak_bytes` once per spin, i.e. ONE b_ov per spin, so it
    // missed the dominant term by ~2x — the guard under-reported exactly the
    // allocation that dominates this path.
    //
    // Pure aliasing change: the closures read the same values from the same
    // buffers, so every number produced is bit-identical.
    let b_a = &inter_a.b_ov;
    let b_b = &inter_b.b_ov;
    let ea_o = eps_occ_a;
    let ea_v = eps_vir_a;
    let eb_o = eps_occ_b;
    let eb_v = eps_vir_b;
    let lap_for_solver = laplace_pair.clone();

    let _t_eig = crate::timing::Stage::start("updep:eigensolve(Davidson/Lanczos)");
    let davidson_result = match (config.eigensolver, lap_for_solver) {
        (Eigensolver::Lanczos, lap_opt) => {
            // Full-rank identity seed → single dense eigh of the spin-summed
            // ε̃_U(0) = I + Π_α + Π_β, assembled by one SYRK of B_σ∘s_σ(0) per
            // spin into one triangle (lanczos::full_rank_static_eigs), with
            // each spin's own Laplace quadrature on that backend.
            let lap = lap_opt.as_ref();
            let s_a = laplace_chi0::static_scale_factors(ea_o, ea_v, 2.0, lap.map(|p| &p.0))?;
            let s_b = laplace_chi0::static_scale_factors(eb_o, eb_v, 2.0, lap.map(|p| &p.1))?;
            let lz = lanczos::full_rank_static_eigs(
                &[(b_a, &s_a), (b_b, &s_b)],
                naux,
                config.memory_budget_bytes,
            )?;
            davidson::DavidsonResult {
                eigenvalues: lz.eigenvalues,
                eigenvectors: lz.eigenvectors,
                converged: lz.converged,
            }
        }
        (Eigensolver::Davidson, lap_opt) => {
            warn_if_davidson_collapsed(config, naux, max_vecs);
            let lap = lap_opt;
            davidson::run_davidson_static(
                naux,
                move |v_mat: &Array2<f64>, omega: f64| {
                    let chan_a = channel::RpaChannel::new(b_a, ea_o, ea_v);
                    let chan_b = channel::RpaChannel::new(b_b, eb_o, eb_v);
                    match &lap {
                        None => sternheimer::dielectric_apply_unrestricted(
                            v_mat, &chan_a, &chan_b, omega,
                        ),
                        Some((qa, qb)) => laplace_chi0::dielectric_matrix_laplace_unrestricted(
                            v_mat, &chan_a, qa, &chan_b, qb, omega,
                        ),
                    }
                },
                config.eigensolver_conv_thresh,
                max_vecs,
                naux,
                false,
            )?
        }
    };

    _t_eig.end();
    let n_keep = config.n_kept_modes(&davidson_result.eigenvalues);

    let eigenvalues_static: Vec<f64> = davidson_result.eigenvalues[..n_keep].to_vec();
    let eigenvectors = davidson_result
        .eigenvectors
        .slice(ndarray::s![.., ..n_keep])
        .to_owned();

    let _t_quad = crate::timing::Stage::start("updep:freq_quad(lambda+invdielectric)");
    // Physical aux coefficients c_α = Fᵀ · u_α (see run_pdep_rpa_eigensolve),
    // the ONE `RpaIntermediates::v_inv_sqrt` convention (#573). inter_a/inter_b
    // share the aux metric, hence the same factor F (the parts entry refuses
    // two different ones).
    let eigenpotentials_aux = inter_a.v_inv_sqrt.t().dot(&eigenvectors);

    let (quad_freqs, quad_weights) = quadrature::build_quadrature(&config.quadrature);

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
        )?,
    };

    let e_rpa = energy::rpa_correlation_energy(&quad_weights, &eigenvalues_freq);

    // Gated on `need_inv_dielectric_freq` (M9): only U-GW consumes the
    // nquad × M² inverse-dielectric stack; energy-only runs skip it.
    let inv_dielectric_freq = match (config.need_inv_dielectric_freq, laplace_pair.as_ref()) {
        (true, None) => Some(energy::eval_inv_dielectric_matrices_unrestricted(
            &eigenvectors,
            &freq_chan_a,
            &freq_chan_b,
            &quad_freqs,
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
        eigensolver_converged: davidson_result.converged,
        route: RpaEnergyRoute::StaticEigenbasis,
    })
}

#[cfg(test)]
mod drpa_phase_tests {
    use super::*;
    use ferric_core::memory::pool::{MemoryPool, Reservation};

    /// Catches: the panel tier decided by the scratch of the live workers, so
    /// that a pool with room for two workers' scratch but not eight ran full
    /// width at two threads and panelled at eight (other last bits of ε̃).
    #[test]
    fn the_panel_tier_does_not_read_the_thread_count() {
        let (naux, nocc, nvir) = (40, 5, 30);
        let nov = nocc * nvir;
        let charge = |n_workers: usize| {
            let shape = budget::PeakEstimateShape {
                naux,
                nocc,
                nvir,
                n_quad: 16,
                n_workers,
                n_keep: naux,
                grid: None,
                nao: 0,
                need_inv_dielectric: false,
            };
            let c = closed_shell_charge_of(
                shape,
                budget::EnergyRoutePlanes::AuxBasisLogDet,
                true,
                (1 << 30, None),
            );
            RpaPoolCharge::new(Reservation::inert("planes"), "t".into(), n_workers, c)
        };
        let (two, eight) = (charge(2).charge.drpa_soft, charge(8).charge.drpa_soft);
        assert_eq!(eight, 4 * two);
        let allowance = |n_workers: usize, room: usize| {
            // Its own pool: other tests of this binary read the process one.
            let pool = MemoryPool::with_capacity_bytes(room);
            charge(n_workers).reserve_drpa_phase_in(Some(pool)).unwrap()
        };
        let room = 2 * two;
        assert!(two < room && room < eight, "vacuous budget");
        let tight = allowance(2, room);
        assert_eq!(tight, allowance(8, room));
        let width = energy::panel_width(naux, nov, energy::panel_sizing_workers(), tight);
        assert!(width < nov, "vacuous: width {width} of {nov}");
        assert_eq!(allowance(2, eight), energy::PanelAllowance::Unbudgeted);
        assert_eq!(allowance(8, eight), energy::PanelAllowance::Unbudgeted);
    }
}
