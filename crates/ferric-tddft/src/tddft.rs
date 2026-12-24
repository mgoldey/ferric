//! Linear-response TDDFT for closed-shell references (the restricted driver;
//! UHF/UKS references are dispatched to `crate::unrestricted`).
//!
//! Implements the Tamm–Dancoff approximation (TDA, equivalent to CIS for HF)
//! and the full Casida equations for singlet or (`M_S = 0`) triplet
//! excitations ([`TddftConfig::spin`]); the singlet matrices are:
//!
//! TDA:    A X = ω X
//! Casida: (A−B)^{1/2} (A+B) (A−B)^{1/2} Z = Ω² Z
//!
//! where A_{ia,jb} = δ_{ij}δ_{ab}(ε_a − ε_i) + 2(ia|jb) − c_HF(ij|ab) + K_{ia,jb}
//!       B_{ia,jb} = 2(ia|bj) − c_HF(ib|aj) + K_{ia,jb}
//!
//! and `K_{ia,jb} = (ia| f_αα + f_αβ |jb)` is the singlet XC-kernel block
//! (PySCF `get_ab`'s `iajb`). With real orbitals `(ia|f_xc|jb) = (ia|f_xc|bj)`,
//! so the same block enters A and B. It is built by
//! [`ferric_dft::lr_kernel::fxc_ov_block`] — the SAME code the
//! PySCF-validated `ferric_gw::tddft::run_tda_dft` uses — and the functional
//! gate [`ferric_dft::lr_kernel::resolve_response_xc`] hard-refuses every
//! functional without a complete kernel (VV10); τ-only meta-GGAs (SCAN /
//! r2SCAN / TPSS) take the τ kernel. There is no kernel-less DFT path: a KS
//! reference either gets its f_xc term or an error.
//!
//! Range-separated hybrids replace `c_HF (pq|rs)` by
//! `c_sr (pq|rs) + (c_lr − c_sr) (pq|rs)_ω`, the second term over a second set
//! of RI tensors of the erf(ωr)/r operator in its own metric. Triplets drop
//! the Coulomb term and take the `f_αα − f_αβ` kernel. Derivations:
//! `book/src/19-tddft/04-rsh.md#rsh-split` (range separation) and §9 (triplets).
//!
//! Scope: this module assembles the closed-shell (restricted) problem.
//! [`run_tddft`] sends an unrestricted (UHF / UKS) reference to
//! `crate::unrestricted`, which builds the two-spin A/B space; only ROHF /
//! ROKS references are refused (`book/src/19-tddft/06-unrestricted.md#unrestricted-spin-problem`).
//!
//! # Solvers
//!
//! [`TddftSolver::Dense`] assembles A (and B) as `dim × dim` matrices
//! (`dim = nocc·nvir`) and diagonalizes them fully; the f_xc block costs
//! `dim` AO kernel applications. [`TddftSolver::Davidson`] never forms them:
//! [`crate::davidson`] iterates on products with a block of vectors
//! (the private `matvec` module: RI Coulomb, `c_HF` RI exchange and one batched f_xc
//! application per block, [`ferric_dft::lr_kernel::SingletOvFxc`]). Both
//! report each root's residual. [`TddftSolver::Auto`] takes the dense path
//! up to [`AUTO_DENSE_MAX_DIM`].
//!
//! Under `FERRIC_TIMING` a phase table is printed to stderr (RI tensors,
//! kernel setup, assembly / products, eigensolve, oscillator strengths).

use crate::character::{x_minus_y, AtomPartitioner};
pub use crate::character::{
    AtomCharacter, AtomCharacterSet, AtomPartition, Excitation, PairSpin, RootAmplitudes,
};
use crate::davidson::{DavidsonOutcome, DavidsonSettings};
use crate::matvec::ExchangeTensors;
use crate::matvec::ResponseOperator;
use crate::pcm::{DeclaredPcm, PcmKernel};
pub use crate::pcm::{PcmSolvation, TddftPcm};
use crate::vv_store::{vv_blocks, vv_pair, RebuiltVv, VvFactor};
use ferric_core::exec::WorkerWidth;
use ferric_core::memory::plan::{Lifetime, MemoryPlan, WidthRule};
use ferric_core::mol::Molecule;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_dft::fxc::{
    dense_kernel_ao_elems, dense_kernel_density_scratch_planes, kernel_grid, AoCharge,
    FxcKernelError, DENSE_KERNEL_APPLY_BUFFER_PLANES,
};
use ferric_dft::grid::{AtomicGridConfig, GridPoint};
use ferric_dft::libxc::XcDef;
pub use ferric_dft::lr_kernel::ResponseSpin;
use ferric_dft::lr_kernel::{
    fxc_ov_block, resolve_response_xc as resolve_kernel_xc, OvWindow, SingletKernel, SingletOvFxc,
    FXC_BLOCK_ASYMMETRY_TOL,
};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_mp2::metric_factor::MetricFactor;
use ferric_mp2::mo_factors::{
    ao_source_budget, ao_source_budget_beside, dressed_mo_blocks, note_grid_panels,
    usable_source_budget, MoPair, ROW_GRID,
};
use ferric_mp2::rimp2::{eri3_budget_bytes, mo_stream_scratch_bytes, MO_STREAM_CHUNK};
use ferric_scf::ks_gradient::KsGradGrids;
use ferric_scf::{PreparedAux, ScfResult};
use ferric_solve::casida::davidson_casida;
use ferric_solve::response::davidson_tda;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::decide_tier_dependent;
use ferric_tensors::store::{storage_policy, Residency, StoragePolicy, StoreWant, Tier};
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

/// TDDFT solution method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TddftMethod {
    /// Tamm–Dancoff approximation: diagonalize `A` alone (`B = 0`, `Y = 0`).
    Tda,
    /// Full linear response: solve the `(A, B)` problem through
    /// `(A−B)^½ (A+B) (A−B)^½ Z = Ω² Z` (dense, `dim = nocc·nvir`).
    Casida,
}

/// Which interaction kernel the response carries.
///
/// [`Self::Full`] is the reference's own: Coulomb, its exact exchange and (KS)
/// its f_xc, i.e. CIS / TDHF / TDDFT. [`Self::Hartree`] is the direct RPA
/// (time-dependent Hartree, "dRPA"): the response of the bare Coulomb
/// interaction alone,
///
/// ```text
/// A_{ia,jb} = δ_ij δ_ab (ε_a − ε_i) + 2 (ia|jb),   B_{ia,jb} = 2 (ia|jb)
/// ```
///
/// (singlets): no exact exchange `(ij|ab)`, `(ib|aj)`, no f_xc, whatever the
/// reference. This is the polarizability GW screens with, and the response
/// whose ring-diagram energy [`ferric_rpa`](https://docs.rs/ferric-rpa) sums.
/// The orbitals and orbital energies are the reference's (HF, or KS if
/// [`TddftConfig::xc`] names the functional the reference was converged with).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponseKernel {
    /// Coulomb + exact exchange + f_xc of the reference (CIS / TDHF / TDDFT).
    #[default]
    Full,
    /// Coulomb only (direct RPA / TD-Hartree).
    Hartree,
}

impl ResponseKernel {
    /// `"full"` or `"hartree"` (case-insensitive; `"drpa"` is an alias of
    /// `"hartree"`); anything else is an error.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "hartree" | "drpa" => Ok(Self::Hartree),
            other => Err(FerricError::General(format!(
                "TDDFT kernel '{other}' is not one of \"full\", \"hartree\""
            ))),
        }
    }

    /// Lower-case name, as the config key spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Hartree => "hartree",
        }
    }
}

/// Largest `dim = nocc·nvir` that [`TddftSolver::Auto`] solves densely.
pub const AUTO_DENSE_MAX_DIM: usize = 200;

/// Eigensolver for the response problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TddftSolver {
    /// Dense A (and B) and a full `eigh`; `dim` f_xc kernel applications.
    Dense,
    /// Matrix-free block Davidson ([`crate::davidson`]).
    Davidson,
    /// [`Self::Dense`] for `dim <= AUTO_DENSE_MAX_DIM` or when the Davidson
    /// guess space would cover half of `dim`, else [`Self::Davidson`].
    #[default]
    Auto,
}

impl TddftSolver {
    /// `"dense"`, `"davidson"` or `"auto"` (case-insensitive); anything else
    /// is an error.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "dense" => Ok(Self::Dense),
            "davidson" => Ok(Self::Davidson),
            "auto" => Ok(Self::Auto),
            other => Err(FerricError::General(format!(
                "TDDFT solver '{other}' is not one of \"dense\", \"davidson\", \"auto\""
            ))),
        }
    }

    /// The solver `Auto` resolves to for `dim` and `n_roots` (the others
    /// resolve to themselves).
    pub fn resolve(self, dim: usize, n_roots: usize) -> Self {
        match self {
            Self::Auto if dim <= AUTO_DENSE_MAX_DIM || 4 * n_roots.max(1) >= dim => Self::Dense,
            Self::Auto => Self::Davidson,
            other => other,
        }
    }

    /// Lower-case name, as the config key spells it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Davidson => "davidson",
            Self::Auto => "auto",
        }
    }
}

/// Configuration for a TDDFT calculation.
#[derive(Debug, Clone)]
pub struct TddftConfig {
    /// Number of lowest positive singlet roots returned (capped at
    /// `nocc·nvir`).
    pub n_roots: usize,
    /// TDA or full Casida response.
    pub method: TddftMethod,
    /// Optional resident-bytes ceiling for the dense `(ia, jb)` matrices and
    /// the RI 3-index build. `None` → resolved via
    /// [`ferric_core::memory::resolve_budget_bytes`] (env / cgroup / RAM
    /// auto-detect).
    ///
    /// A run whose declared reservations exceed it is refused with
    /// [`FerricError::MemoryExhausted`] and a per-term breakdown BEFORE the
    /// first large allocation (`build_b_tensors` declares the RI tensors and
    /// calls `MemoryPlan::check` before the AO→MO stream runs), so an
    /// over-large job fails in seconds instead of climbing until the OOM
    /// killer or an operator stops it. What was declared comes back in
    /// [`TddftResult::memory`].
    ///
    /// This field did not exist before: the crate had NO budget machinery at
    /// all, so `[memory] budget_gb` and a caller-supplied ceiling were both
    /// unreachable from here, and `build_b_tensors` hardcoded
    /// `eri3_budget_bytes(None)` — the same "silently discarded budget" defect
    /// ferric-rpa fixed three times (see `ferric_rpa::properties`). Threading
    /// it makes a pinned budget actually reach the allocations; see
    /// `caller_budget_is_honoured_not_discarded` in the tests below.
    pub memory_budget_bytes: Option<usize>,
    /// The functional the reference was converged with (e.g. `"PBE"`,
    /// `"B3LYP"`), or `None` for a Hartree–Fock reference (CIS / TDHF).
    ///
    /// It selects BOTH the exact-exchange fraction and the f_xc kernel, so it
    /// must name the reference's functional: `run_tddft` cannot check that
    /// (an `ScfResult` does not record its functional). A range-separated
    /// hybrid takes its c_sr, c_lr and ω from libxc; a functional without a
    /// complete kernel (VV10) is refused.
    pub xc: Option<String>,
    /// Integration grid for the f_xc kernel. `None` (default) takes the grid
    /// the reference SCF ran on ([`Self::response_grid`]); another grid
    /// evaluates the kernel on a different quadrature than the density it
    /// linearizes. Ignored for an HF reference. The grid a run used is
    /// [`TddftResult::grid`].
    pub grid: Option<AtomicGridConfig>,
    /// Override the exact-exchange fraction on the `−c_HF` terms. `None`
    /// (default) takes it from `xc` (1 for an HF reference). An override is a
    /// deliberate model change and is only accepted WITH a functional: an HF
    /// reference with `c_HF != 1` is neither CIS/TDHF nor any TDDFT, and is
    /// refused.
    pub c_hf_override: Option<f64>,
    /// Eigensolver; [`TddftSolver::Auto`] by default.
    pub solver: TddftSolver,
    /// Davidson iteration controls (ignored by the dense solver).
    pub davidson: DavidsonSettings,
    /// Singlet (default) or `M_S = 0` triplet excitations.
    pub spin: ResponseSpin,
    /// IEF-PCM solvent response (`None`: vacuum kernel). The reference must
    /// have been converged with the same ground-state model
    /// (`RhfConfig::pcm == Some(pcm.pcm)`); see [`TddftPcm`].
    pub pcm: Option<TddftPcm>,
    /// Population analyses to report in [`TddftResult::atom_character`], in
    /// the order asked for (empty, the default: not reported).
    ///
    /// Several schemes share the converged amplitudes, so asking for both
    /// Mulliken and Löwdin costs one extra partition pass over the same roots
    /// and no second response solve. Repeats are ignored.
    ///
    /// Opt-in because it costs work after the roots are converged: the AO
    /// overlap, one `S^{1/2}` for Löwdin, and per root and scheme two MO-basis
    /// contractions plus `O(nbasis · nmo²)` for the partition. That is small
    /// next to the response solve and not free.
    pub atom_character: Vec<AtomPartition>,
    /// The response kernel: the reference's own ([`ResponseKernel::Full`],
    /// default) or the Coulomb-only direct RPA ([`ResponseKernel::Hartree`]).
    ///
    /// `Hartree` is a closed-shell singlet model: it zeroes the exact-exchange
    /// fractions and drops f_xc, so [`Self::xc`] only documents which
    /// reference the orbitals came from (it is neither resolved nor read for a
    /// kernel). It is refused with a `c_hf_override`, a triplet (the Coulomb
    /// term is absent, A is diagonal), a PCM response and an unrestricted
    /// reference.
    pub kernel: ResponseKernel,
}

impl TddftConfig {
    /// The f_xc kernel's grid of a run on reference `scf`: [`Self::grid`] when
    /// set, else the grid `scf` recorded, else the default of [`Self::xc`]
    /// ([`KsGradGrids::from_result`]). `None` for an HF reference.
    pub fn response_grid(&self, scf: &ScfResult) -> Option<AtomicGridConfig> {
        let xc = self.xc.as_deref()?;
        let recorded = || KsGradGrids::from_result(scf, xc).main;
        Some(self.grid.clone().unwrap_or_else(recorded))
    }

    /// `n_roots` singlets by `method` on an HF reference, no budget pin and no
    /// `c_HF` override. Set `xc` for a KS reference; its grid is the SCF's.
    pub fn new(n_roots: usize, method: TddftMethod) -> Self {
        Self {
            n_roots,
            method,
            ..Self::default()
        }
    }

    /// Three TDA singlets on an HF reference: automatic solver, no budget pin
    /// and no `c_HF` override.
    fn hf_singlets() -> Self {
        Self {
            n_roots: 3,
            method: TddftMethod::Tda,
            memory_budget_bytes: None,
            xc: None,
            grid: None,
            c_hf_override: None,
            solver: TddftSolver::Auto,
            davidson: DavidsonSettings::default(),
            spin: ResponseSpin::Singlet,
            pcm: None,
            atom_character: Vec::new(),
            kernel: ResponseKernel::Full,
        }
    }
}

impl Default for TddftConfig {
    fn default() -> Self {
        Self::hf_singlets()
    }
}

/// Result of a TDDFT calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct TddftResult {
    /// Lowest `n_roots` positive excitation energies (Hartree) of the run's
    /// spin, ascending.
    pub excitation_energies: Vec<f64>,
    /// Eigenvalues of the TDA matrix `A` at or below zero (not above 1e-10
    /// Hartree), ascending; they are not in
    /// [`excitation_energies`](Self::excitation_energies). A negative one means
    /// the reference is not the lowest SCF solution. All of them from the dense solver; from Davidson the ones its
    /// subspace holds, not converged, each an upper bound. Always empty for
    /// Casida, where a negative `Ω²` is an error.
    pub nonpositive_roots: Vec<f64>,
    /// Length-gauge oscillator strengths, PySCF convention
    /// (`f = (2/3) Ω |<0|r|n>|²`, `<0|r|n> = √2 Σ_ia (X+Y)_ia <i|r|a>` with
    /// `|X|² − |Y|² = 1`; `Y = 0` for TDA). Exactly zero for triplets
    /// (spin-forbidden).
    pub oscillator_strengths: Vec<f64>,
    /// `<0|r|n>` (a.u., origin at 0), same ordering as the energies.
    pub transition_dipoles: Vec<[f64; 3]>,
    /// Solution method the roots were obtained with (copied from the config).
    pub method: TddftMethod,
    /// Exact-exchange fraction actually used on the full-Coulomb `−c_HF`
    /// terms (`c_sr` of a range-separated hybrid).
    pub c_hf: f64,
    /// Long-range (erf) exact-exchange fraction; equals `c_hf` unless
    /// `omega != 0`.
    pub c_lr: f64,
    /// Range-separation parameter ω (Bohr⁻¹) of the exchange; 0 for none.
    pub omega: f64,
    /// The spin of the roots of a restricted reference (copied from the
    /// config); `None` on an unrestricted reference, whose spin-conserving
    /// roots carry no singlet / triplet label (read [`Self::s2`]).
    pub spin: Option<ResponseSpin>,
    /// The reference the roots were computed on: restricted or unrestricted.
    pub reference: ferric_scf::Spin,
    /// `<S²>` of each root, same ordering as the energies
    /// (`book/src/19-tddft/06-unrestricted.md#unrestricted-each-root`):
    /// exactly 0 (singlet) or 2 (triplet) on a restricted reference; on an
    /// unrestricted one, `<S²>` of the excited determinant expansion with
    /// coefficients `X` (TDA) or `X = ((X+Y) + (X−Y))/2` renormalized to
    /// unit length (Casida).
    pub s2: Vec<f64>,
    /// `<S²>` of the reference determinant (0 for a restricted reference).
    pub s2_reference: f64,
    /// Whether the `(ia|f_xc|jb)` kernel block was added to A (and B). True for
    /// every KS reference — there is no kernel-less DFT path — and false only
    /// for an HF reference, where the kernel is identically zero.
    pub fxc_included: bool,
    /// The grid of the f_xc kernel ([`TddftConfig::response_grid`]); `None` for
    /// an HF reference.
    pub grid: Option<AtomicGridConfig>,
    /// The response kernel the roots were computed with (copied from the
    /// config); `Hartree` means `c_hf = c_lr = 0` and no f_xc by construction.
    pub kernel: ResponseKernel,
    /// The solver that ran ([`TddftSolver::Dense`] or
    /// [`TddftSolver::Davidson`], never `Auto`).
    pub solver: TddftSolver,
    /// Residual norm of each returned root, same ordering as the energies:
    /// `‖A X − ω X‖` (TDA, unit X) or `√((‖r+‖² + ‖r−‖²)/2)` (Casida, see
    /// [`crate::davidson`]). For the dense solver it is evaluated with the
    /// dense matrices.
    pub residuals: Vec<f64>,
    /// Davidson iterations (0 for the dense solver).
    pub iterations: usize,
    /// The PCM response that entered the kernel (`None`: vacuum kernel).
    pub pcm: Option<PcmResponseRecord>,
    /// `X` and `Y` of each root and their dominant `i → a` pairs
    /// ([`RootAmplitudes::dominant_pairs`]).
    pub amplitudes: RootAmplitudes,
    /// Per-atom hole and particle weights of each root, one entry per
    /// population analysis [`TddftConfig::atom_character`] asked for, in that
    /// order; empty when it asked for none. Each root's hole and particle
    /// weights sum to 1 over the atoms.
    pub atom_character: Vec<AtomCharacterSet>,
    /// What the memory plan declared, and the budget it was checked against.
    pub memory: ResponseMemory,
}

/// What the run's memory plan declared: the projected peak of the response's
/// own tensors and the budget it was checked against.
///
/// The peak is the sum of the plan's resident and per-worker reservations plus
/// its largest transient one
/// (`ferric_core::memory::plan::MemoryPlan::peak_bytes`), evaluated after the
/// run, so it is what the gate in
/// [`MemoryPlan::check`](ferric_core::memory::plan::MemoryPlan::check)
/// compared against the budget.
///
/// It is a **lower bound on the process peak, not a prediction of it**: it
/// counts the response tensors, the dense `(ia, jb)` matrices or the Davidson
/// subspace, and the f_xc grid values, and it does not count the reference
/// SCF's own residency, the integral engine's buffers, or the allocator's
/// fragmentation. Measured ratios of real peak RSS to this number are on the
/// TDDFT page.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseMemory {
    /// Sum of the declared reservations, in bytes, as the gate saw it.
    pub projected_peak_bytes: usize,
    /// The ceiling the reservations were checked against: the caller's
    /// [`TddftConfig::memory_budget_bytes`] when set, else the resolved
    /// default (env, cgroup or total RAM).
    pub budget_bytes: usize,
    /// Whether the budget came from the caller rather than the resolver.
    pub budget_explicit: bool,
    /// The largest single reservation, `(label, bytes)`.
    pub largest: Option<(String, usize)>,
    /// The breakdown, largest contributor first
    /// (`MemoryPlan::report`).
    pub report: String,
}

impl ResponseMemory {
    /// Projected peak in GB (10⁹ bytes, as the plan's messages print it).
    pub fn projected_peak_gb(&self) -> f64 {
        self.projected_peak_bytes as f64 / 1e9
    }

    /// Budget in GB.
    pub fn budget_gb(&self) -> f64 {
        self.budget_bytes as f64 / 1e9
    }

    /// Read a finished plan.
    pub(crate) fn from_plan(plan: &MemoryPlan, explicit: Option<usize>) -> Self {
        let largest = plan
            .reservations()
            .iter()
            .max_by_key(|r| r.bytes())
            .map(|r| (r.label.clone(), r.bytes()));
        Self {
            projected_peak_bytes: plan.peak_bytes(),
            budget_bytes: plan.budget_bytes(),
            budget_explicit: explicit.is_some(),
            largest,
            report: plan.report(),
        }
    }
}

/// What the PCM response term of a run was.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PcmResponseRecord {
    /// Equilibrium or nonequilibrium.
    pub solvation: PcmSolvation,
    /// Static dielectric of the ground-state reaction field.
    pub epsilon: f64,
    /// Dielectric of the response kernel (`ε∞` or `ε`).
    pub epsilon_response: f64,
    /// Cavity tesserae.
    pub n_tesserae: usize,
    /// Whether the term entered A and B: false for restricted triplets, whose
    /// transition density carries no charge.
    pub kernel_term: bool,
}

impl PcmResponseRecord {
    pub(crate) fn new(cfg: &TddftPcm, n_tesserae: usize, kernel_term: bool) -> Self {
        Self {
            solvation: cfg.solvation,
            epsilon: cfg.pcm.epsilon,
            epsilon_response: cfg.response_epsilon(),
            n_tesserae,
            kernel_term,
        }
    }
}

impl std::fmt::Display for TddftResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ha_to_ev = 27.211_386_245_988;
        writeln!(
            f,
            "TDDFT {:?} — {} roots:",
            self.method,
            self.excitation_energies.len()
        )?;
        for (i, (&e, &osc)) in self
            .excitation_energies
            .iter()
            .zip(&self.oscillator_strengths)
            .enumerate()
        {
            writeln!(
                f,
                "  {}: {:.6} Ha  ({:.4} eV)  f = {:.6}",
                i + 1,
                e,
                e * ha_to_ev,
                osc
            )?;
        }
        Ok(())
    }
}

/// What every RI tensor build of a response run reads besides the orbitals:
/// the orbital and auxiliary bases, the 3-index streaming budget
/// (`TddftConfig::memory_budget_bytes`), the label suffix its rows are
/// charged under in the run's plan ([`reserve_ri_set`]), and where the
/// Coulomb and the erf `B(P|ab)` live ([`place_vv`]; in memory unless set).
#[derive(Clone, Copy)]
pub(crate) struct RiInputs<'a> {
    pub(crate) obs: &'a PreparedBasis,
    pub(crate) dfbs: &'a PreparedBasis,
    pub(crate) memory_budget_bytes: Option<usize>,
    pub(crate) tag: &'a str,
    pub(crate) vv: [Option<Residency>; 2],
}

impl<'a> RiInputs<'a> {
    /// These inputs with `B(P|ab)` where [`place_vv`] put it.
    pub(crate) fn with_vv(self, vv: [Option<Residency>; 2]) -> Self {
        Self { vv, ..self }
    }

    /// The inputs of a run under `config`'s budget, rows labelled with `tag`.
    pub(crate) fn new(
        obs: &'a PreparedBasis,
        dfbs: &'a PreparedBasis,
        config: &TddftConfig,
        tag: &'a str,
    ) -> Self {
        Self {
            obs,
            dfbs,
            memory_budget_bytes: config.memory_budget_bytes,
            tag,
            vv: [None; 2],
        }
    }
}

/// Build the RI-dressed 3-index tensors needed for TDDFT.
///
/// Returns `(b_ov, b_oo, b_vv)`:
///   - `b_ov`: (naux, nocc*nvir)  — `(ia|jb) = Σ_P b_ov[P,ia] * b_ov[P,jb]`
///   - `b_oo`: (naux, nocc*nocc)  — for exchange `(ij|ab)`
///   - `b_vv`: (naux, nvir*nvir)  — for exchange `(ij|ab)`
///
/// Only the tensors `need` names are built ([`RiNeed`]); the others come back
/// as `(0, 0)` arrays (`b_vv`: `None`), which no reader of this run touches.
/// The built ones are returned to the caller and stay live for the whole of
/// [`run_tddft`], so they are `Resident` in `plan`. `b_vv` is the largest
/// (nvir ≫ nocc at any production basis) and is on the tensor store
/// ([`VvFactor`], placed by [`place_vv`]).
///
/// The `naux×nao²` AO source is not charged here: it is built at what the
/// budget leaves beside the RI tensors ([`stream_ri_set`]) and spills to disk
/// rather than allocating past it.
pub(crate) fn build_b_tensors(
    ri: RiInputs<'_>,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    need: RiNeed,
    plan: &mut MemoryPlan,
) -> Result<RiSetBlocks, FerricError> {
    let empty = || Array2::<f64>::zeros((0, 0));
    if !need.ov && !need.exchange {
        return Ok((empty(), empty(), None));
    }
    let op = Operator::coulomb();
    let m = MetricFactor::for_operator(op, ri.dfbs)?.into_matrix()?;
    // naux is only known once the metric is built, so the RI reservations are
    // declared here rather than at the entry point — still BEFORE the first
    // large allocation (the AO source and the stream below), which is the
    // property that matters.
    let set = RiSet {
        labels: &COULOMB_RI_LABELS,
        naux: m.nrows(),
        nao: ri.obs.nbasis(),
        nocc: c_occ.ncols(),
        nvir: c_vir.ncols(),
        need,
        tag: ri.tag,
    };
    reserve_ri_set(plan, &set, ri.vv[0]);
    plan.check()?;
    stream_ri_set(ri, op, m, (c_occ, c_vir), (&set, ri.vv[0]), plan)
}

/// `(b_ov, b_oo, b_vv)` of one operator.
pub(crate) type RiSetBlocks = (Array2<f64>, Array2<f64>, Option<VvFactor>);

/// The `(b_ov, b_oo, b_vv)` of `op` that `need` names, dressed by `m`, from
/// ONE pass over `op`'s AO source ([`dressed_mo_blocks`], the shared AO→MO
/// streamer, in its default aux chunks); the others come back as `(0, 0)`.
/// The AO source gets what the run's budget leaves beside every RI tensor
/// `plan` declares, the metric factor and the stream's MO chunk
/// ([`ao_source_budget_beside`]), and spills to disk rather than allocating
/// past it, or when `[memory] storage` says so ([`ao_source_budget`]); its
/// tier changes no bit.
///
/// A `b_vv` that is not whole in memory is filled after the other two, a
/// panel per pass, or keeps the metric and a source of a few aux rows to be
/// rebuilt from.
fn stream_ri_set(
    ri: RiInputs<'_>,
    op: Operator,
    m: Array2<f64>,
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    (set, vv): (&RiSet<'_>, Option<Residency>),
    plan: &MemoryPlan,
) -> Result<RiSetBlocks, FerricError> {
    let need = set.need;
    let vv_whole = set.vv_whole(vv);
    let wanted = [(need.ov, c_occ, c_vir), (need.exchange, c_occ, c_occ)];
    let mut pairs: Vec<MoPair<'_>> = wanted
        .iter()
        .filter(|(want, ..)| *want)
        .map(|&(_, l, r)| MoPair::new(l, r))
        .collect();
    if need.exchange && vv_whole {
        pairs.push(vv_pair(c_vir));
    }
    let beside = ri_tensor_bytes(plan).saturating_add(m.len().saturating_mul(8));
    let (naux_ao, nao) = (m.ncols(), ri.obs.nbasis());
    let left = ao_source_budget_beside(
        eri3_budget_bytes(ri.memory_budget_bytes),
        beside,
        naux_ao,
        set.chunk_width(vv),
    );
    // A source kept to recompute from is charged at its least size.
    let kept = vv.is_some_and(|r| r.tier == Tier::Recompute) && need.exchange;
    let budget = if kept {
        usable_source_budget(0, (naux_ao, nao), left)
    } else {
        left
    };
    let budget = ao_source_budget(budget, naux_ao, nao)?;
    let mut src = ThreeIndexSource::build(op, ri.obs, ri.dfbs, budget)?;
    let mut blocks = dressed_mo_blocks(&mut src, &m, &pairs, None, MO_STREAM_CHUNK)?.into_iter();
    let mut take = |want: bool| match want {
        true => blocks.next().expect("one block per wanted pair"),
        false => Array2::<f64>::zeros((0, 0)),
    };
    let (b_ov, b_oo) = (take(need.ov), take(need.exchange));
    let label = set.labels[2];
    let b_vv = match vv {
        _ if !need.exchange => None,
        Some(at) if !vv_whole => Some(VvFactor::build(RebuiltVv {
            src: std::cell::RefCell::new(Some(src)),
            m,
            c_vir: c_vir.clone(),
            at,
            label,
        })?),
        _ => Some(VvFactor::whole(take(true), set.nvir, label)?),
    };
    Ok((b_ov, b_oo, b_vv))
}

/// Which Coulomb-metric RI tensors a run reads.
///
/// `b_ov` is read by the Coulomb term `c_J (ia|jb)` and by the exchange
/// `(ib|aj)` of B (and its row count is the exchange's naux); `b_oo` and
/// `b_vv` only by the full-range exchange `c_sr (ij|ab)` (dense
/// [`build_a_matrix`], matrix-free `ResponseOperator::exchange`). A pure
/// functional (`c_sr = 0`) therefore never reads `b_oo`/`b_vv`, and a pure
/// triplet (`c_J = 0` too) reads none of them. The erf set of a
/// range-separated hybrid is always built whole (its own `Δc` term).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RiNeed {
    /// `b_ov`.
    pub(crate) ov: bool,
    /// `b_oo` and `b_vv`.
    pub(crate) exchange: bool,
}

impl RiNeed {
    /// Every tensor (the erf set; tests).
    pub(crate) const ALL: Self = Self {
        ov: true,
        exchange: true,
    };

    /// A closed-shell run with Coulomb factor `c_j` ([`coulomb_factor`]).
    pub(crate) fn restricted(mix: ExchangeMix, c_j: f64) -> Self {
        let exchange = mix.c_sr != 0.0;
        Self {
            ov: c_j != 0.0 || exchange,
            exchange,
        }
    }

    /// An unrestricted run: the cross-spin Coulomb term always reads `b_ov`.
    pub(crate) fn unrestricted(mix: ExchangeMix) -> Self {
        Self {
            ov: true,
            exchange: mix.c_sr != 0.0,
        }
    }
}

/// Reservation labels of one operator's `(b_ov, b_oo, b_vv)`.
pub(crate) type RiLabels = [&'static str; 3];

/// The Coulomb-metric tensors' labels.
pub(crate) const COULOMB_RI_LABELS: RiLabels =
    ["B(P|ia) [b_ov]", "B(P|ij) [b_oo]", "B(P|ab) [b_vv]"];

/// The erf-metric tensors' labels (range-separated hybrids).
pub(crate) const ERF_RI_LABELS: RiLabels = ["B_erf(P|ia)", "B_erf(P|ij)", "B_erf(P|ab)"];

/// Label (its start) of what a recomputed `B(P|ab)` keeps to be rebuilt from.
const VV_KEPT_LABEL: &str = "metric, orbitals and AO rows";

/// Bytes of every RI tensor `plan` declares: both operators' and both spins',
/// and what the recomputed ones keep.
/// The response matrices it also declares do not exist while these are built.
fn ri_tensor_bytes(plan: &MemoryPlan) -> usize {
    plan.reservations()
        .iter()
        .filter(|r| r.lifetime == Lifetime::Resident)
        .filter(|r| {
            COULOMB_RI_LABELS
                .iter()
                .chain(&ERF_RI_LABELS)
                .any(|l| r.label.starts_with(l))
                || r.label.starts_with(VV_KEPT_LABEL)
        })
        .map(|r| r.bytes())
        .fold(0, usize::saturating_add)
}

/// One operator's RI tensors for one spin, as the plan sees them.
///
/// `tag` is appended to every label and MUST differ between the spins of an
/// unrestricted run ([`crate::unrestricted`] passes " [alpha]" / " [beta]";
/// a closed-shell run passes ""): [`MemoryPlan::reserve`] REPLACES a
/// re-declared label, so the two spins under one label would charge one
/// spin's tensors while both are resident.
#[derive(Clone, Copy)]
pub(crate) struct RiSet<'a> {
    pub(crate) labels: &'static RiLabels,
    pub(crate) naux: usize,
    pub(crate) nao: usize,
    pub(crate) nocc: usize,
    pub(crate) nvir: usize,
    pub(crate) need: RiNeed,
    pub(crate) tag: &'a str,
}

impl RiSet<'_> {
    /// `B(P|ab)` as a store of `nvir` rows, `rows` per panel.
    fn vv_want(&self, rows: usize) -> StoreWant {
        StoreWant::new(
            format!("{}{}", self.labels[2], self.tag),
            self.nvir,
            self.naux.saturating_mul(self.nvir),
            rows,
        )
        .recomputable()
    }

    /// Whether `vv` is one panel in memory (`None`: the default).
    fn vv_whole(&self, vv: Option<Residency>) -> bool {
        vv.is_none_or(|r| r.tier == Tier::Memory && r.panel_rows >= self.nvir)
    }

    /// MO pairs of the widest stream that fills the set: one pass for all of
    /// it, or one for `b_ov` and `b_oo` and one per panel of `b_vv`.
    fn chunk_width(&self, vv: Option<Residency>) -> usize {
        let (o, v) = (self.nocc, self.nvir);
        let ov = if self.need.ov { o * v } else { 0 };
        let (oo, vv_pass) = match (self.need.exchange, vv) {
            (false, _) => (0, 0),
            (true, None) => (o * o, v * v),
            (true, Some(r)) => (o * o, r.panel_rows.min(v) * v),
        };
        if self.vv_whole(vv) {
            ov + oo + vv_pass
        } else {
            (ov + oo).max(vv_pass)
        }
    }
}

/// Declare the RI tensors `set.need` names of one operator's three,
/// `(naux, nocc·nvir)`, `(naux, nocc²)` and `(naux, nvir²)`, all live for the
/// whole run, and what building them holds beside them: the metric factor
/// `(naux, naux)` and the MO chunk of the widest stream that fills them. The
/// last tensor is charged where `vv` puts it; recomputed, it also keeps its
/// metric, virtual orbitals and a small AO source for the run, and a second
/// panel while one is rebuilt.
pub(crate) fn reserve_ri_set(plan: &mut MemoryPlan, set: &RiSet<'_>, vv: Option<Residency>) {
    let RiSet {
        labels,
        naux,
        nao,
        nocc,
        nvir,
        need,
        tag,
    } = *set;
    let in_core = [(need.ov, nocc * nvir), (need.exchange, nocc * nocc)];
    for (label, (built, width)) in labels.iter().zip(in_core) {
        if built {
            plan.reserve(
                &format!("{label}{tag}"),
                naux.saturating_mul(width),
                Lifetime::Resident,
            );
        }
    }
    let mut metric = naux.saturating_mul(naux);
    let mut rebuilt_panel = 0;
    if need.exchange {
        let at = vv.unwrap_or(Residency::memory(nvir));
        let want = set.vv_want(at.panel_rows);
        plan.reserve(&want.label, want.charged_elems(at.tier), Lifetime::Resident);
        if at.tier == Tier::Recompute {
            plan.reserve(
                &format!("{VV_KEPT_LABEL} of {}", want.label),
                metric
                    .saturating_add(nao.saturating_mul(nvir))
                    .saturating_add(usable_source_budget(0, (naux, nao), usize::MAX) / 8),
                Lifetime::Resident,
            );
            metric = 0;
            rebuilt_panel = want.charged_elems(Tier::Recompute);
        }
    }
    let width = set.chunk_width(vv);
    if width > 0 {
        plan.reserve(
            &format!("building {} and its set (metric, MO chunk){tag}", labels[0]),
            metric
                .saturating_add(rebuilt_panel)
                .saturating_add(mo_stream_scratch_bytes(naux, width) / 8),
            Lifetime::Transient,
        );
    }
}

/// Decide where every `B(P|ab)` of the run lives, from `[memory] storage` and
/// then the budget, and re-declare the sets in `plan` accordingly. `plan`
/// already declares everything the run holds, with these tensors in memory
/// ([`reserve_response_tensors`]). When that fits and the policy does not
/// say otherwise it is left alone; else the tensors go to scratch disk or are
/// recomputed, all in panels of one height set by the shapes and the budget:
/// whole blocks of [`ROW_GRID`] virtuals, which move no bit, wherever one block
/// fits (`explicit`, the run's own budget setting, is for the record of that).
/// Returns one residency per set, `None` for a set without the tensor.
pub(crate) fn place_vv(
    plan: &mut MemoryPlan,
    sets: &[RiSet<'_>],
    explicit: Option<usize>,
) -> Result<Vec<Option<Residency>>, FerricError> {
    let policy = storage_policy()?;
    let stored: Vec<RiSet<'_>> = sets.iter().filter(|s| s.need.exchange).copied().collect();
    let fits = plan.check().is_ok();
    if stored.is_empty()
        || policy == StoragePolicy::Memory
        || (policy == StoragePolicy::Auto && fits)
    {
        return Ok(vec![None; sets.len()]);
    }
    let rows = if fits {
        usize::MAX
    } else {
        vv_panel_rows(plan, &stored, explicit)
    };
    let plan_for = |tiers: &[Tier]| {
        let mut p = plan.clone();
        let wants = stored
            .iter()
            .enumerate()
            .map(|(k, set)| {
                let want = set.vv_want(rows);
                let at = Residency {
                    tier: tiers.get(k).copied().unwrap_or(Tier::Memory),
                    panel_rows: want.panel_rows,
                };
                reserve_ri_set(&mut p, set, Some(at));
                want
            })
            .collect();
        (p, wants)
    };
    let label = plan.label().to_string();
    let free = ferric_tensors::store::scratch::free_bytes(&ferric_tensors::store::scratch_dir());
    let (decided_plan, decided) = decide_tier_dependent(plan_for, policy, free, &mut |w, tier| {
        ferric_tensors::store::move_notice(&label, w, tier)
    });
    let mut decided = decided?.into_iter();
    *plan = decided_plan;
    Ok(sets
        .iter()
        .map(|s| s.need.exchange.then(|| decided.next()).flatten())
        .collect())
}

/// Virtuals per panel of the `B(P|ab)` of `sets`: the most whose panels (two
/// per tensor on disk, one more and its MO chunk while one is produced) fit
/// what `plan` leaves beside its smallest form, in whole blocks of
/// [`ROW_GRID`]; fewer (at least 1) where one block does not fit.
fn vv_panel_rows(plan: &MemoryPlan, sets: &[RiSet<'_>], explicit: Option<usize>) -> usize {
    let mut least = plan.clone();
    let one = Residency {
        tier: Tier::Recompute,
        panel_rows: 1,
    };
    let (mut held, mut produced, mut nvir) = (0usize, 0usize, 1usize);
    for set in sets {
        reserve_ri_set(&mut least, set, Some(one));
        let row = set
            .vv_want(1)
            .charged_elems(Tier::Recompute)
            .saturating_mul(8);
        held = held.saturating_add(row.saturating_mul(2));
        produced = produced.max(row.saturating_add(mo_stream_scratch_bytes(set.naux, set.nvir)));
        nvir = nvir.max(set.nvir);
    }
    let spare = plan.budget_bytes().saturating_sub(least.peak_bytes());
    let per_row = held.saturating_add(produced).max(1);
    let fit = WidthRule::up_to(nvir).width_within(spare, per_row);
    let rows = Grid::new(nvir, ROW_GRID).whole_or_less(fit);
    let block = per_row.saturating_mul(ROW_GRID.min(nvir));
    note_grid_panels(
        "tddft-vv-panels",
        explicit,
        (rows, ROW_GRID, nvir),
        least.peak_bytes().saturating_add(block),
    );
    rows
}

/// The erf(ωr)/r tensors of a range-separated hybrid (`book/src/19-tddft/04-rsh.md#rsh-split`):
/// `B^ω = M_ω (Q|erf|pq)` with `M_ωᵀ M_ω` the pseudo-inverse of the erf
/// metric `(P|erf|Q)` (eigendecomposition, near-null modes dropped:
/// [`MetricFactor::for_operator`] for the erf operator), over the same auxiliary
/// basis and in the same `ov`, `oo`, `vv` layout as [`build_b_tensors`].
pub(crate) fn build_lr_tensors(
    ri: RiInputs<'_>,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    omega: f64,
    plan: &mut MemoryPlan,
) -> Result<RiTensors, FerricError> {
    let op = Operator::erf(omega);
    let (nocc, nvir) = (c_occ.ncols(), c_vir.ncols());
    // The metric (naux², small) first: its pseudo-inverse drops near-null
    // modes, so the tensors have `m.nrows() <= naux` rows, and that is what
    // is charged — before the first tensor is streamed.
    let m = MetricFactor::for_operator(op, ri.dfbs)?.into_matrix()?;
    let set = RiSet {
        labels: &ERF_RI_LABELS,
        naux: m.nrows(),
        nao: ri.obs.nbasis(),
        nocc,
        nvir,
        need: RiNeed::ALL,
        tag: ri.tag,
    };
    reserve_ri_set(plan, &set, ri.vv[1]);
    plan.check()?;
    let (b_ov, b_oo, b_vv) = stream_ri_set(ri, op, m, (c_occ, c_vir), (&set, ri.vv[1]), plan)?;
    Ok(RiTensors {
        b_ov,
        b_oo,
        b_vv,
        lr: None,
    })
}

/// Declare every dense `(dim, dim)` matrix the requested method holds, with the
/// lifetimes read off the source rather than guessed.
///
/// This is the single place the peak is written down, and it is deliberately
/// verbose about WHICH matrices coexist, because co-residency is the part that
/// goes stale silently. Getting it wrong in EITHER direction is a defect:
/// under-counting OOMs, over-counting refuses jobs that would have fit.
///
/// # The scratch inside `build_a_matrix` / `build_b_matrix`
///
/// At most two `dim²` buffers are live at once, for every spin and exchange
/// mix:
///
/// * A: `coulomb = b_ovᵀ·b_ov` plus its `c_J * &coulomb` temporary (live for
///   one statement, and both dropped at the end of the Coulomb block); then
///   one `k_ij_ab = b_ooᵀ·b_vv` (`(nocc², nvir²)`, i.e. `dim²` elements) at a
///   time, for the Coulomb-operator exchange and then the erf one.
/// * B: `coulomb` plus its scaled temporary, the same product reused for the
///   exchange; then, for a range-separated hybrid, the erf `k_ov` alone after
///   `coulomb` is dropped.
///
/// So `2·dim²` of scratch, charged as ONE `Transient`. It is not charged
/// per-worker: neither builder uses rayon.
///
/// # TDA
///
/// Stage 1 (`build_a_matrix`): `a` + `2·dim²` scratch = `3·dim²`.
/// Stage 2 (`a.eigh`): `a` (still live — `eigh` takes `&self`) + the
/// eigenvector output = `2·dim²`.
///
/// (A KS reference adds a third alternative, see [`reserve_fxc_block`].)
///
/// Peak is stage 1. Declared as `a` resident plus the *alternatives* as
/// transients, so the plan takes `a` + max(scratch, eigenvectors) = `3·dim²`
/// and NOT `4·dim²` — charging the eigenvectors as resident on top of the
/// scratch would over-estimate by a whole matrix.
///
/// # Casida
///
/// Nine `dim²` matrices are simultaneously live at the widest point (just after
/// `m.eigh`), because nothing in the arm is dropped early: `a`, `b_mat`,
/// `a_plus_b`, `a_minus_b`, `amb_vecs`, `amb_sqrt`, `m`, `z` (the eigenvector
/// output) and `x = amb_sqrt·z`.
///
/// That is stage 3, and it dominates: the `build_a`/`build_b` stage peaks at
/// `a` + `b_mat` + `2·dim²` scratch = `4·dim²`, well under nine. So the nine
/// are declared resident and the earlier scratch adds NOTHING on top — it is
/// long dropped by the time the peak is reached, and adding it would
/// over-estimate by two matrices.
pub(crate) fn reserve_dense_response(plan: &mut MemoryPlan, method: TddftMethod, dim: usize) {
    let d2 = dim.saturating_mul(dim);
    let build_scratch = 2usize.saturating_mul(d2);

    match method {
        TddftMethod::Tda => {
            plan.reserve("A (ia,jb)", d2, Lifetime::Resident);
            // These two are the alternating occupants of the second slot, one
            // per stage — never simultaneous, so the plan takes the larger.
            plan.reserve("build_a_matrix scratch", build_scratch, Lifetime::Transient);
            plan.reserve("eigh eigenvectors", d2, Lifetime::Transient);
        }
        TddftMethod::Casida => {
            for label in [
                "A (ia,jb)",
                "B (ia,jb)",
                "A+B",
                "A-B",
                "(A-B) eigenvectors",
                "(A-B)^1/2",
                "M = (A-B)^1/2 (A+B) (A-B)^1/2",
                "M eigenvectors Z",
                "X = (A-B)^1/2 Z",
            ] {
                plan.reserve(label, d2, Lifetime::Resident);
            }
            // Deliberately NOT declared: the build-stage scratch is dropped
            // long before the nine-matrix peak above, so charging it would
            // over-estimate. See this function's docs.
        }
    }
}

/// The dense solver's `(dim, dim)` matrices go to a LAPACK eigensolver whole,
/// so an explicit `[memory] storage` of `disk` or `recompute` moves only the RI
/// tensors behind them: says so, and names the solver that forms no such
/// matrix.
pub(crate) fn dense_storage_notice(
    label: &str,
    solver: TddftSolver,
    dim: usize,
) -> Result<(), FerricError> {
    if solver != TddftSolver::Dense {
        return Ok(());
    }
    ferric_tensors::store::memory_only_notice(
        &format!("{label}: each matrix of the dense eigensolver (solver = \"davidson\" has none)"),
        dim.saturating_mul(dim).saturating_mul(8),
    )
}

/// Declare the f_xc block's scratch (KS reference only).
///
/// [`add_fxc_block`] holds the raw and the symmetrized `K` (`2·dim²`) while
/// the matrices it adds into are live.
///
/// * TDA: `a` + K + K_sym = `3·dim²` — a third alternating occupant of the
///   second slot next to [`reserve_dense_response`]'s build scratch and
///   eigenvectors, dropped before `eigh`, so it is `Transient`.
/// * Casida: `a` + `b_mat` + K + K_sym = `4·dim²`, well under the nine-matrix
///   peak, so nothing is added.
///
/// Not called for an HF reference: over-charging would refuse jobs that fit.
fn reserve_fxc_block(plan: &mut MemoryPlan, method: TddftMethod, dim: usize) {
    if method == TddftMethod::Tda {
        let k_pair = 2usize.saturating_mul(dim.saturating_mul(dim));
        plan.reserve("f_xc block (K + K_sym)", k_pair, Lifetime::Transient);
    }
}

/// Subtract `coef · (ij|ab)`, over the RI tensors `t` of one operator, from
/// the `(ia, jb)` element of `a`.
pub(crate) fn subtract_exchange_a(
    a: &mut Array2<f64>,
    t: ExchangeTensors<'_>,
    nocc: usize,
    nvir: usize,
    coef: f64,
) -> Result<(), FerricError> {
    // (ij|ab) = Σ_P B_oo[P, i*nocc+j] * B_vv[P, a*nvir+b], a panel of `a` at
    // a time, one product per block of it (`vv_blocks`).
    t.vv()?.for_each_panel(|a0, b_vv| {
        for (lo, hi) in vv_blocks(b_vv.ncols() / nvir) {
            let block = b_vv.slice(ndarray::s![.., lo * nvir..hi * nvir]);
            let k_ij_ab = t.b_oo.t().dot(&block); // (nocc*nocc, (hi-lo)*nvir)
            for i in 0..nocc {
                for da in 0..hi - lo {
                    let ia = i * nvir + a0 + lo + da;
                    for j in 0..nocc {
                        for b_idx in 0..nvir {
                            let jb = j * nvir + b_idx;
                            let ij = i * nocc + j;
                            let ab = da * nvir + b_idx;
                            a[(ia, jb)] -= coef * k_ij_ab[(ij, ab)];
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// Subtract `coef · (ib|aj)` from the `(ia, jb)` element of `b`, given
/// `k_ov = B_ovᵀ B_ov` of one operator: `(ib|aj) = (ib|ja)` is its `(ib, ja)`
/// element.
fn subtract_exchange_b(
    b: &mut Array2<f64>,
    k_ov: &Array2<f64>,
    nocc: usize,
    nvir: usize,
    coef: f64,
) {
    for i in 0..nocc {
        for a_idx in 0..nvir {
            let ia = i * nvir + a_idx;
            for j in 0..nocc {
                for b_idx in 0..nvir {
                    let jb = j * nvir + b_idx;
                    let ib = i * nvir + b_idx;
                    let ja = j * nvir + a_idx;
                    b[(ia, jb)] -= coef * k_ov[(ib, ja)];
                }
            }
        }
    }
}

/// Build the TDA A matrix in the (ia, jb) compound-index space.
///
/// A_{ia,jb} = δ_{ij}δ_{ab}(ε_a − ε_i) + c_J (ia|jb) − c_sr (ij|ab) − Δc (ij|ab)_ω
///
/// with `c_J` = 2 (singlet) or 0 (triplet) and the long-range term only for a
/// range-separated hybrid (`book/src/19-tddft/04-rsh.md#rsh-split`,
/// `book/src/19-tddft/05-triplets.md#triplets-spin-blocks`). The `+ K_{ia,jb}` f_xc block is
/// added by the caller.
pub(crate) fn build_a_matrix(
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    ri: &RiTensors,
    mix: ExchangeMix,
    c_j: f64,
) -> Result<Array2<f64>, FerricError> {
    let dim = nocc * nvir;
    let mut a = Array2::<f64>::zeros((dim, dim));

    // Diagonal: orbital energy differences
    for i in 0..nocc {
        for a_idx in 0..nvir {
            let ia = i * nvir + a_idx;
            a[(ia, ia)] = eps[nocc + a_idx] - eps[i];
        }
    }

    // Coulomb: c_J (ia|jb) = c_J B_ovᵀ B_ov.
    if c_j != 0.0 {
        let coulomb = ri.b_ov.t().dot(&ri.b_ov);
        a += &(c_j * &coulomb);
    }
    if mix.c_sr != 0.0 {
        subtract_exchange_a(&mut a, ri.tensors(), nocc, nvir, mix.c_sr)?;
    }
    if let (Some(lr), Some(dc)) = (ri.lr.as_deref(), mix.long_range()) {
        subtract_exchange_a(&mut a, lr.tensors(), nocc, nvir, dc)?;
    }

    // The (ia|f_xc|jb) block is added by `run_tddft` after this returns (it
    // needs the kernel and the reference density, and the SAME block also
    // goes into B). For an HF reference it is identically zero: CIS.
    Ok(a)
}

/// Build the TDDFT B matrix in the (ia, jb) compound-index space.
///
/// B_{ia,jb} = c_J (ia|bj) − c_sr (ib|aj) − Δc (ib|aj)_ω
///
/// (the `+ K_{ia,jb}` f_xc block is added by the caller). `(ia|bj) = (ia|jb)`
/// for real orbitals, so the Coulomb part is A's; the exchange `(ib|aj)` is
/// the `(ib, ja)` element of the same `B_ovᵀ B_ov` product.
pub(crate) fn build_b_matrix(
    nocc: usize,
    nvir: usize,
    ri: &RiTensors,
    mix: ExchangeMix,
    c_j: f64,
) -> Array2<f64> {
    let dim = nocc * nvir;
    let mut b = Array2::<f64>::zeros((dim, dim));
    if c_j != 0.0 || mix.c_sr != 0.0 {
        let coulomb = ri.b_ov.t().dot(&ri.b_ov);
        if c_j != 0.0 {
            b += &(c_j * &coulomb);
        }
        if mix.c_sr != 0.0 {
            subtract_exchange_b(&mut b, &coulomb, nocc, nvir, mix.c_sr);
        }
    }
    if let (Some(lr), Some(dc)) = (ri.lr.as_deref(), mix.long_range()) {
        let k_ov = lr.b_ov.t().dot(&lr.b_ov);
        subtract_exchange_b(&mut b, &k_ov, nocc, nvir, dc);
    }
    b
}

/// Transition dipoles and length-gauge oscillator strengths for the states in
/// `cols` (columns of `amplitudes`), in PySCF's convention:
///
/// ```text
///   <0|r|n> = √2 Σ_ia (X+Y)_{ia,n} <i|r|a>,   f_n = (2/3) Ω_n |<0|r|n>|²
/// ```
///
/// with `|X|² − |Y|² = 1` (TDA: `Y = 0`, `|X| = 1`). The `√2` is the singlet
/// spin-adaptation factor — the same one `ferric_gw::tddft` and `bse.rs` use,
/// both cross-checked against PySCF's `oscillator_strength`. This helper
/// previously omitted it (so TDA `f` was half PySCF's) and fed the Casida
/// branch an un-normalized `(A−B)^{1/2} Z`; both are fixed here.
#[allow(clippy::too_many_arguments)]
fn oscillator_strengths(
    obs: &PreparedBasis,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
    nocc: usize,
    nvir: usize,
    omegas: &Array1<f64>,
    amplitudes: &Array2<f64>,
    cols: &[usize],
) -> Result<(Vec<f64>, Vec<[f64; 3]>), FerricError> {
    let origin = [0.0, 0.0, 0.0];
    let mu_ao = oneelectron::dipole(obs, origin)?;

    // Transform dipole integrals to MO basis: μ^(MO)_{ia} = C_occ^T μ^(AO) C_vir
    let mu_ov: Vec<Array2<f64>> = (0..3)
        .map(|xyz| c_occ.t().dot(&mu_ao[xyz]).dot(c_vir))
        .collect();

    let mut osc = Vec::with_capacity(cols.len());
    let mut tdips = Vec::with_capacity(cols.len());
    for &n in cols {
        let omega_n = omegas[n];
        let mut tdip = [0.0_f64; 3];
        for xyz in 0..3 {
            let mut val = 0.0;
            for i in 0..nocc {
                for a in 0..nvir {
                    val += amplitudes[(i * nvir + a, n)] * mu_ov[xyz][(i, a)];
                }
            }
            tdip[xyz] = std::f64::consts::SQRT_2 * val;
        }
        let mu_sq = tdip[0] * tdip[0] + tdip[1] * tdip[1] + tdip[2] * tdip[2];
        osc.push((2.0 / 3.0) * omega_n * mu_sq);
        tdips.push(tdip);
    }
    Ok((osc, tdips))
}

/// Exact-exchange coefficients of a response run (`book/src/19-tddft/04-rsh.md#rsh-split`):
/// `c_sr (pq|rs) + (c_lr − c_sr) (pq|rs)_ω`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ExchangeMix {
    pub(crate) c_sr: f64,
    pub(crate) c_lr: f64,
    pub(crate) omega: f64,
}

impl ExchangeMix {
    /// A global hybrid (or HF, `c = 1`; a pure functional, `c = 0`).
    fn global(c: f64) -> Self {
        Self {
            c_sr: c,
            c_lr: c,
            omega: 0.0,
        }
    }

    /// `Δc = c_lr − c_sr` when the long-range erf term is present (ω ≠ 0;
    /// at ω = 0 the erf operator is identically zero).
    pub(crate) fn long_range(self) -> Option<f64> {
        (self.omega != 0.0).then_some(self.c_lr - self.c_sr)
    }
}

/// Resolve the exact-exchange coefficients and (for a KS reference) the XC
/// definition the f_xc kernel will be built from.
///
/// Split out of [`run_tddft`] so the refusals are testable without an SCF, and
/// so they fire BEFORE any integral work: a functional with no complete kernel
/// must cost the user nothing but the error.
pub(crate) fn resolve_response_xc(
    xc: Option<&str>,
    c_hf_override: Option<f64>,
) -> Result<(ExchangeMix, Option<ferric_dft::libxc::XcDef>), FerricError> {
    if let Some(c) = c_hf_override.filter(|c| !c.is_finite()) {
        return Err(FerricError::General(format!(
            "run_tddft: c_hf override must be finite, got {c}"
        )));
    }
    match xc {
        None => hf_exchange_mix(c_hf_override).map(|mix| (mix, None)),
        Some(name) => functional_exchange_mix(name, c_hf_override),
    }
}

/// [`resolve_response_xc`] for a run's config: the reference's own exchange
/// and kernel ([`ResponseKernel::Full`]), or none of either
/// ([`ResponseKernel::Hartree`], whose refusals fire here, before any integral
/// work).
pub(crate) fn resolve_config_xc(
    config: &TddftConfig,
) -> Result<(ExchangeMix, Option<ferric_dft::libxc::XcDef>), FerricError> {
    if config.kernel == ResponseKernel::Full {
        return resolve_response_xc(config.xc.as_deref(), config.c_hf_override);
    }
    let refuse = |why: &str| {
        Err(FerricError::General(format!(
            "run_tddft: the Hartree (direct RPA) kernel {why}"
        )))
    };
    if config.c_hf_override.is_some() {
        return refuse("has no exact exchange to scale; drop the c_hf override");
    }
    if config.spin != ResponseSpin::Singlet {
        return refuse(
            "is a singlet model: a triplet has no Coulomb term, so A is just the \
             orbital-energy difference",
        );
    }
    if config.pcm.is_some() {
        return refuse("is not combined with a PCM response (not implemented)");
    }
    Ok((ExchangeMix::global(0.0), None))
}

/// [`resolve_response_xc`] for an HF reference: c_HF = 1 (CIS / TDHF), and
/// any other override refused.
fn hf_exchange_mix(c_hf_override: Option<f64>) -> Result<ExchangeMix, FerricError> {
    match c_hf_override {
        Some(c) if c != 1.0 => Err(FerricError::General(format!(
            "run_tddft: c_hf = {c} on a Hartree-Fock reference (no functional) is \
             neither CIS/TDHF (c_hf = 1) nor any TDDFT — there is no f_xc kernel to \
             pair it with. Name the reference functional (config xc / [tddft] xc) or \
             drop the override."
        ))),
        _ => Ok(ExchangeMix::global(1.0)),
    }
}

/// [`resolve_response_xc`] for a named functional: libxc's coefficients, or a
/// global override (refused on a range-separated functional).
fn functional_exchange_mix(
    name: &str,
    c_hf_override: Option<f64>,
) -> Result<(ExchangeMix, Option<ferric_dft::libxc::XcDef>), FerricError> {
    let spec = resolve_kernel_xc(name, "run_tddft")?;
    let mix = ExchangeMix {
        c_sr: spec.c_sr,
        c_lr: spec.c_lr,
        omega: spec.omega,
    };
    match c_hf_override {
        None => Ok((mix, Some(spec.xc_kernel))),
        Some(c) if mix.omega != 0.0 => Err(FerricError::General(format!(
            "run_tddft: c_hf = {c} on the range-separated functional '{name}' \
             (c_sr = {}, c_lr = {}, omega = {}) does not say which range it \
             replaces. Refused; drop the override.",
            mix.c_sr, mix.c_lr, mix.omega
        ))),
        Some(c) => Ok((ExchangeMix::global(c), Some(spec.xc_kernel))),
    }
}

/// `<S²>` of a spin-adapted root of a closed-shell reference.
fn restricted_s2(spin: ResponseSpin) -> f64 {
    match spin {
        ResponseSpin::Singlet => 0.0,
        ResponseSpin::Triplet => 2.0,
    }
}

/// The refusal of an ROHF / ROKS reference
/// (`book/src/19-tddft/06-unrestricted.md#unrestricted-spin-problem`).
fn roks_refusal() -> FerricError {
    FerricError::General(
        "run_tddft: ROHF/ROKS references are refused. Their orbitals diagonalize one \
         Roothaan-coupled Fock operator, not separate alpha and beta Fock operators, so the \
         unrestricted A/B (orbital-energy differences on the diagonal) is not the response \
         of that reference; the ROKS response needs the ROHF orbital-rotation Hessian, which \
         is not implemented. Use a UHF/UKS reference."
            .to_string(),
    )
}

/// Refuse any reference `run_tddft` cannot treat, and return `nocc`.
///
/// There is no spin-resolved A/B assembly in this module: `eps_r`/`mos_r` and
/// `nocc = nelec/2` are closed-shell by construction (and `eps_r`/`mos_r`
/// ASSERT a restricted reference). [`run_tddft`] routes UHF/UKS to
/// `crate::unrestricted` before reaching this check, so it only fires for a
/// direct caller of the restricted path.
fn closed_shell_nocc(mol: &Molecule, scf: &ScfResult) -> Result<usize, FerricError> {
    if !scf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: scf.iterations,
            last_energy: scf.energy,
        });
    }
    if !matches!(scf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(format!(
            "run_tddft: closed-shell (restricted) references only; got a {:?} reference. \
             Open-shell TDA/TDDFT (spin-resolved A/B and the spin-flip kernel) is not \
             implemented.",
            scf.spin
        )));
    }
    let nelec = mol.nelec() as usize;
    if !nelec.is_multiple_of(2) {
        return Err(FerricError::General(format!(
            "run_tddft: closed-shell references only; {nelec} electrons is odd"
        )));
    }
    // The response takes the first `nocc` orbitals as occupied and every
    // `e_a - e_i` as an excitation.
    Ok(ferric_scf::occupations::require_gap(mol, scf, "run_tddft")?.0)
}

/// The f_xc kernel for a KS reference (`None` for HF), on `grid` — which must
/// be the reference SCF's grid — at the restricted reference D_α = D_β =
/// `density_alpha`. Its AO-on-grid cache is charged by the kernel itself
/// ([`AoCharge::GATE`]) for its lifetime; the driver plans it instead
/// ([`build_kernel_on`]). Test entry point.
#[cfg(test)]
pub(crate) fn build_kernel(
    mol: &Molecule,
    obs: &PreparedBasis,
    xc_def: Option<XcDef>,
    grid: &AtomicGridConfig,
    scf: &ScfResult,
) -> Result<Option<SingletKernel>, FerricError> {
    let def_points = match xc_def {
        Some(def) => Some((def, kernel_points(mol, grid)?)),
        None => None,
    };
    build_kernel_on(mol, obs, def_points, scf, AoCharge::GATE)
}

/// [`build_kernel`] on the grid points from [`kernel_points`], its AO planes
/// charged per `charge` ([`AoCharge::Caller`] when the run's committed plan
/// reserves them, [`reserve_fxc_kernel`]).
pub(crate) fn build_kernel_on(
    mol: &Molecule,
    obs: &PreparedBasis,
    def_points: Option<(XcDef, Vec<GridPoint>)>,
    scf: &ScfResult,
    charge: AoCharge,
) -> Result<Option<SingletKernel>, FerricError> {
    def_points
        .map(|(def, points)| {
            SingletKernel::on_grid(
                mol,
                obs.basis_set(),
                def,
                points,
                &scf.density_alpha,
                charge,
            )
            .map_err(kernel_error)
        })
        .transpose()
}

/// The f_xc kernel's grid (the reference SCF's, [`kernel_grid`]).
pub(crate) fn kernel_points(
    mol: &Molecule,
    grid: &AtomicGridConfig,
) -> Result<Vec<GridPoint>, FerricError> {
    kernel_grid(mol, grid)
        .map_err(|e| FerricError::General(format!("run_tddft: f_xc kernel grid: {e}")))
}

/// A kernel construction failure as the driver reports it: a budget refusal
/// stays a [`FerricError::MemoryExhausted`].
pub(crate) fn kernel_error(e: FxcKernelError) -> FerricError {
    let what = "run_tddft: f_xc kernel construction";
    match e {
        FxcKernelError::OutOfBudget(m) => FerricError::MemoryExhausted(format!("{what}: {m}")),
        FxcKernelError::Other(m) => FerricError::General(format!("{what}: {m}")),
    }
}

/// Label of the dense kernel's resident AO data in a TDDFT plan.
pub(crate) const FXC_KERNEL_AO_LABEL: &str = "f_xc kernel: AO values + gradients on the grid";

/// Label of the AO-basis back-projection buffer in a TDDFT plan.
pub(crate) const FXC_KERNEL_BUFFER_LABEL: &str = "f_xc kernel: back-projection buffer";

/// Declare a dense f_xc kernel applied in the AO basis (the dense restricted
/// `(ia)` block, [`add_fxc_block`]) on `npts` points over `nbf` functions,
/// which lives for the whole run (the unrestricted products use the screened
/// kernel, which charges itself: `unrestricted::fxc_kernel`):
///
/// * its AO values and gradients, `(nbf, npts)` χ + `(3, nbf, npts)` ∇χ
///   ([`dense_kernel_ao_elems`]), resident;
/// * the `(nbf, npts)` back-projection buffer the first `apply` allocates
///   and the kernel keeps ([`DENSE_KERNEL_APPLY_BUFFER_PLANES`]), resident;
/// * the density scratch of its reference and of each AO-basis product
///   ([`dense_kernel_density_scratch_planes`]: `D·χ` for both spins, or the
///   three `D·∂χ` of a τ functional), transient — dropped before the next
///   stage allocates.
///
/// The Davidson restricted path builds no dense kernel
/// ([`reserve_fxc_operator`]).
pub(crate) fn reserve_fxc_kernel(plan: &mut MemoryPlan, def: &XcDef, nbf: usize, npts: usize) {
    let plane = nbf.saturating_mul(npts);
    plan.reserve(
        FXC_KERNEL_AO_LABEL,
        dense_kernel_ao_elems(nbf, npts),
        Lifetime::Resident,
    );
    plan.reserve(
        FXC_KERNEL_BUFFER_LABEL,
        DENSE_KERNEL_APPLY_BUFFER_PLANES.saturating_mul(plane),
        Lifetime::Resident,
    );
    plan.reserve(
        "f_xc kernel: density scratch (D chi)",
        dense_kernel_density_scratch_planes(def).saturating_mul(plane),
        Lifetime::Transient,
    );
}

/// Declare the run's RI tensors before any is built, with the auxiliary
/// basis size as the row count (the metric pseudo-inverse keeps at most that
/// many; [`build_b_tensors`] / [`build_lr_tensors`] re-declare the exact
/// count under the same labels before streaming).
pub(crate) fn reserve_response_tensors(plan: &mut MemoryPlan, sets: &[RiSet<'_>]) {
    for set in sets {
        reserve_ri_set(plan, set, None);
    }
}

/// The Coulomb set of one spin and, for a range-separated hybrid, its erf
/// set, on `(naux, nao)` functions.
pub(crate) fn response_sets<'a>(
    (naux, nao): (usize, usize),
    space: &OvSpace,
    mix: ExchangeMix,
    need: RiNeed,
    tag: &'a str,
) -> Vec<RiSet<'a>> {
    let coulomb = RiSet {
        labels: &COULOMB_RI_LABELS,
        naux,
        nao,
        nocc: space.nocc,
        nvir: space.nvir,
        need,
        tag,
    };
    let erf = mix.long_range().map(|_| RiSet {
        labels: &ERF_RI_LABELS,
        need: RiNeed::ALL,
        ..coulomb
    });
    std::iter::once(coulomb).chain(erf).collect()
}

/// Check the whole run's plan and debit its peak from the process memory
/// pool when one is installed (the returned guard holds it until the run
/// ends); under `FERRIC_TIMING`, print the breakdown.
pub(crate) fn commit_plan(
    plan: &MemoryPlan,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    let charge = plan.commit()?;
    if ferric_core::timing::enabled() {
        eprint!("{}", plan.report());
    }
    Ok(charge)
}

/// Add the `K_{ia,jb} = (ia|f_αα ± f_αβ|jb)` block of `spin` to every matrix in
/// `targets` (A for TDA; A and B for Casida — with real orbitals
/// `(ia|f_xc|jb) = (ia|f_xc|bj)`, PySCF `get_ab`'s `a += iajb; b += iajb`).
/// A no-op without a kernel (HF reference).
///
/// K is built here and dropped on return, so it is live exactly as long as
/// [`reserve_fxc_block`] assumes.
pub(crate) fn add_fxc_block(
    kernel: Option<&SingletKernel>,
    spin: ResponseSpin,
    scf: &ScfResult,
    nocc: usize,
    nvir: usize,
    targets: &mut [&mut Array2<f64>],
) -> Result<(), FerricError> {
    let Some(kern) = kernel else {
        return Ok(());
    };
    let (k_fxc, asym_rel) = fxc_ov_block(kern, spin, scf.mos_r(), 0, nocc, nocc, nvir);
    // Symmetric by construction up to grid noise; a large asymmetry is an
    // adapter bug, and symmetrizing would hide it.
    if asym_rel > FXC_BLOCK_ASYMMETRY_TOL {
        return Err(FerricError::General(format!(
            "run_tddft: f_xc (ia)-block asymmetry {asym_rel:e} exceeds the grid-noise \
             tolerance {FXC_BLOCK_ASYMMETRY_TOL:e} — the AO→(ia) adapter is inconsistent"
        )));
    }
    for t in targets.iter_mut() {
        **t += &k_fxc;
    }
    Ok(())
}

/// TDA: eigenpairs of A; the eigenvectors are the unit-norm X.
pub(crate) fn solve_tda(a: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
    a.eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("TDDFT TDA diagonalization failed: {e}")))
}

/// Casida: `(A−B)^{1/2}(A+B)(A−B)^{1/2} Z = Ω² Z`. Returns Ω and
/// `(X+Y)_n = Ω_n^{-1/2} (A−B)^{1/2} Z_n`, which carries `|X|² − |Y|² = 1`
/// for unit `Z_n`.
pub(crate) fn solve_casida(
    a: &Array2<f64>,
    b_mat: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
    let dim = a.nrows();
    let a_plus_b = a + b_mat;
    let a_minus_b = a - b_mat;

    // (A−B) should be positive-definite for stable systems
    let (amb_vals, amb_vecs) = a_minus_b
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("TDDFT: (A-B) diagonalization failed: {e}")))?;

    // (A−B)^{1/2} = U diag(√λ) U^T
    let mut amb_sqrt = Array2::<f64>::zeros((dim, dim));
    for k in 0..dim {
        let s = amb_vals[k].sqrt();
        if !s.is_finite() {
            return Err(FerricError::General(format!(
                "TDDFT: (A-B) has negative eigenvalue {:.6e} — RPA instability",
                amb_vals[k]
            )));
        }
        for i in 0..dim {
            for j in 0..dim {
                amb_sqrt[(i, j)] += s * amb_vecs[(i, k)] * amb_vecs[(j, k)];
            }
        }
    }

    // M = (A−B)^{1/2} (A+B) (A−B)^{1/2}
    let m = amb_sqrt.dot(&a_plus_b).dot(&amb_sqrt);
    let (omega_sq, z) = m
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("TDDFT Casida diagonalization failed: {e}")))?;
    if let Some(&w2) = omega_sq.iter().find(|&&v| v < -NEGATIVE_OMEGA_SQ) {
        return Err(negative_omega_sq_error(w2));
    }
    let omega = omega_sq.mapv(|v| if v > 0.0 { v.sqrt() } else { 0.0 });

    let mut xpy = amb_sqrt.dot(&z);
    for (n, mut col) in xpy.columns_mut().into_iter().enumerate() {
        let scale = if omega[n] > 0.0 {
            1.0 / omega[n].sqrt()
        } else {
            0.0
        };
        col.mapv_inplace(|v| v * scale);
    }
    Ok((omega, xpy))
}

pub(crate) use ferric_core::davidson::{negative_omega_sq_error, NEGATIVE_OMEGA_SQ, POSITIVE_ROOT};

/// Indices of the lowest `n_roots` positive eigenvalues, ascending.
fn lowest_positive_roots(eigenvalues: &Array1<f64>, n_roots: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..eigenvalues.len())
        .filter(|&i| eigenvalues[i] > POSITIVE_ROOT)
        .collect();
    indices.sort_by(|&a, &b| eigenvalues[a].total_cmp(&eigenvalues[b]));
    indices.truncate(n_roots);
    indices
}

/// The eigenvalues [`lowest_positive_roots`] leaves out, ascending.
pub(crate) fn nonpositive_roots(eigenvalues: &Array1<f64>) -> Vec<f64> {
    let mut out: Vec<f64> = eigenvalues
        .iter()
        .copied()
        .filter(|&w| w <= POSITIVE_ROOT)
        .collect();
    out.sort_by(f64::total_cmp);
    out
}

/// What [`TddftResult::nonpositive_roots`] mean, for the run's output and the
/// certificate; `None` when there are none.
pub(crate) fn nonpositive_text(roots: &[f64]) -> Option<String> {
    let lowest = roots.first()?;
    Some(format!(
        "TDA has {} root(s) at or below zero (lowest {lowest:.6} Ha), left out of the excitation \
         energies: a negative one means the reference is not the lowest SCF solution (check it \
         with the SCF stability analysis)",
        roots.len()
    ))
}

/// Print [`nonpositive_text`] on stderr (rank 0).
pub(crate) fn warn_nonpositive(roots: &[f64]) {
    if let Some(text) = nonpositive_text(roots) {
        if ferric_core::parallel::ParallelContext::default().is_root() {
            eprintln!("[ferric] warning: {text}");
        }
    }
}

/// Roots of one solve: eigenvalues (ascending), amplitude columns (TDA `X`,
/// Casida `X+Y`), residuals and the Davidson iteration count.
pub(crate) struct Roots {
    pub(crate) omega: Array1<f64>,
    /// [`TddftResult::nonpositive_roots`].
    pub(crate) nonpositive: Vec<f64>,
    pub(crate) amplitudes: Array2<f64>,
    /// `X − Y = (A+B)(X+Y)/Ω` (Casida); `None` for TDA.
    pub(crate) xmy: Option<Array2<f64>>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) iterations: usize,
}

/// The `(ia)` space of a closed-shell reference.
pub(crate) struct OvSpace {
    pub(crate) nocc: usize,
    pub(crate) nvir: usize,
    pub(crate) c_occ: Array2<f64>,
    pub(crate) c_vir: Array2<f64>,
}

impl OvSpace {
    fn new(scf: &ScfResult, nocc: usize) -> Result<Self, FerricError> {
        Self::from_mos(scf.mos_r(), scf.eps_r().len(), nocc)
    }

    /// The space of `nocc` occupied and `nmo − nocc` virtual columns of `c`.
    pub(crate) fn from_mos(c: &Array2<f64>, nmo: usize, nocc: usize) -> Result<Self, FerricError> {
        let nvir = nmo.saturating_sub(nocc);
        if nocc * nvir == 0 {
            return Err(FerricError::General(
                "TDDFT: no excitations possible (nocc*nvir = 0)".to_string(),
            ));
        }
        Ok(Self {
            nocc,
            nvir,
            c_occ: c.slice(ndarray::s![.., ..nocc]).to_owned(),
            c_vir: c.slice(ndarray::s![.., nocc..nmo]).to_owned(),
        })
    }

    pub(crate) fn dim(&self) -> usize {
        self.nocc * self.nvir
    }

    /// `ε_a − ε_i` in `ia = i·nvir + a` order.
    pub(crate) fn orbital_differences(&self, eps: &[f64]) -> Array1<f64> {
        let (nocc, nvir) = (self.nocc, self.nvir);
        Array1::from_shape_fn(nocc * nvir, |ia| eps[nocc + ia % nvir] - eps[ia / nvir])
    }
}

/// The RI tensors of one operator, in standard layout (the matrix-free
/// products reshape their rows).
pub(crate) struct RiTensors {
    pub(crate) b_ov: Array2<f64>,
    pub(crate) b_oo: Array2<f64>,
    /// `None` when the run reads no exchange over this operator.
    pub(crate) b_vv: Option<VvFactor>,
    /// The erf-operator set of a range-separated hybrid (None otherwise).
    pub(crate) lr: Option<Box<RiTensors>>,
}

impl RiTensors {
    pub(crate) fn tensors(&self) -> ExchangeTensors<'_> {
        ExchangeTensors {
            b_ov: &self.b_ov,
            b_oo: &self.b_oo,
            b_vv: self.b_vv.as_ref(),
        }
    }
}

/// The Coulomb coefficient `c_J` of `spin`
/// (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`).
pub(crate) fn coulomb_factor(spin: ResponseSpin) -> f64 {
    match spin {
        ResponseSpin::Singlet => 2.0,
        ResponseSpin::Triplet => 0.0,
    }
}

/// `‖A x_n − ω_n x_n‖` for each column.
pub(crate) fn tda_residuals(a: &Array2<f64>, omega: &Array1<f64>, x: &Array2<f64>) -> Vec<f64> {
    let ax = a.dot(x);
    (0..x.ncols())
        .map(|n| {
            let r = &ax.column(n) - &(omega[n] * &x.column(n));
            r.dot(&r).sqrt()
        })
        .collect()
}

/// Casida residual of each dense root, defined as in [`crate::davidson`]:
/// with `X−Y = (A+B)(X+Y)/Ω`, `r+ = 0` and `r− = (A−B)(X−Y) − Ω (X+Y)`.
pub(crate) fn casida_residuals(
    a: &Array2<f64>,
    b_mat: &Array2<f64>,
    omega: &Array1<f64>,
    xpy: &Array2<f64>,
) -> Vec<f64> {
    let xmy = (a + b_mat).dot(xpy);
    let amb = a - b_mat;
    (0..xpy.ncols())
        .map(|n| {
            let xm = &xmy.column(n) / omega[n];
            let r = &amb.dot(&xm) - &(omega[n] * &xpy.column(n));
            (0.5 * r.dot(&r)).sqrt()
        })
        .collect()
}

/// Keep the lowest `n_roots` positive roots of a dense solve.
pub(crate) fn select_roots(
    omega: &Array1<f64>,
    amps: &Array2<f64>,
    n_roots: usize,
) -> (Array1<f64>, Array2<f64>) {
    let idx = lowest_positive_roots(omega, n_roots);
    (
        idx.iter().map(|&i| omega[i]).collect(),
        amps.select(ndarray::Axis(1), &idx),
    )
}

/// The terms a reference adds to the orbital-energy, Coulomb and exchange
/// parts of A and B: the f_xc kernel (`None` on an HF reference) and the
/// IEF-PCM kernel (`None` in vacuum). `K` is the reference's f_xc type,
/// [`SingletKernel`] restricted and `UksOvFxc` unrestricted.
pub(crate) struct KernelTerms<'a, K> {
    pub(crate) fxc: Option<&'a K>,
    pub(crate) pcm: Option<&'a PcmKernel>,
}

/// The dense path: assemble A (and B), add the f_xc block, diagonalize.
fn solve_dense(
    config: &TddftConfig,
    scf: &ScfResult,
    space: &OvSpace,
    ri: &RiTensors,
    mix: ExchangeMix,
    terms: KernelTerms<'_, SingletKernel>,
    acc: &mut PhaseAccumulator,
) -> Result<Roots, FerricError> {
    let (kernel, pcm) = (terms.fxc, terms.pcm);
    let (nocc, nvir) = (space.nocc, space.nvir);
    let n_roots = config.n_roots.min(space.dim());
    let eps = scf.eps_r();
    let (spin, c_j) = (config.spin, coulomb_factor(config.spin));
    let mut a = acc.time("dense: A assembly", || {
        build_a_matrix(eps, nocc, nvir, ri, mix, c_j)
    })?;
    // The PCM term sits where c_J (ia|jb) does, in A and in B.
    let pcm_block = pcm
        .filter(|_| c_j != 0.0)
        .map(|p| acc.time("dense: PCM block", || c_j * &p.dense()));
    if let Some(p) = &pcm_block {
        a += p;
    }
    match config.method {
        TddftMethod::Tda => {
            acc.time("dense: f_xc block", || {
                add_fxc_block(kernel, spin, scf, nocc, nvir, &mut [&mut a])
            })?;
            let (w, x) = acc.time("dense: eigh", || solve_tda(&a))?;
            let (omega, amplitudes) = select_roots(&w, &x, n_roots);
            let residuals = tda_residuals(&a, &omega, &amplitudes);
            Ok(Roots {
                omega,
                nonpositive: nonpositive_roots(&w),
                amplitudes,
                xmy: None,
                residuals,
                iterations: 0,
            })
        }
        TddftMethod::Casida => {
            let mut b_mat = acc.time("dense: B assembly", || {
                build_b_matrix(nocc, nvir, ri, mix, c_j)
            });
            if let Some(p) = &pcm_block {
                b_mat += p;
            }
            acc.time("dense: f_xc block", || {
                add_fxc_block(kernel, spin, scf, nocc, nvir, &mut [&mut a, &mut b_mat])
            })?;
            let (w, xpy) = acc.time("dense: eigh", || solve_casida(&a, &b_mat))?;
            let (omega, amplitudes) = select_roots(&w, &xpy, n_roots);
            let residuals = casida_residuals(&a, &b_mat, &omega, &amplitudes);
            let xmy = x_minus_y(&(&a + &b_mat).dot(&amplitudes), omega.as_slice().unwrap());
            Ok(Roots {
                omega,
                nonpositive: Vec::new(),
                amplitudes,
                xmy: Some(xmy),
                residuals,
                iterations: 0,
            })
        }
    }
}

/// Columns of the Davidson subspace and its products held at once: V and
/// A·V (TDA) or V, (A+B)·V and (A−B)·V (Casida), plus one block of new
/// vectors and their products.
pub(crate) fn reserve_davidson(plan: &mut MemoryPlan, config: &TddftConfig, dim: usize) {
    let stores = match config.method {
        TddftMethod::Tda => 2,
        TddftMethod::Casida => 3,
    };
    let space = config
        .davidson
        .max_space
        .unwrap_or_else(|| (12 * config.n_roots + 8).max(50))
        .min(dim);
    plan.reserve(
        "Davidson subspace and products",
        (stores + 1usize).saturating_mul(dim).saturating_mul(space),
        Lifetime::Resident,
    );
}

/// The matrix-free operator of one run.
fn response_operator<'a>(
    space: &OvSpace,
    eps: &[f64],
    ri: &'a RiTensors,
    mix: ExchangeMix,
    spin: ResponseSpin,
    fxc: Option<SingletOvFxc>,
    pcm: Option<&'a PcmKernel>,
) -> ResponseOperator<'a> {
    ResponseOperator {
        diag: space.orbital_differences(eps),
        coul: ri.tensors(),
        nocc: space.nocc,
        nvir: space.nvir,
        c_j: coulomb_factor(spin),
        c_hf: mix.c_sr,
        long_range: ri
            .lr
            .as_deref()
            .zip(mix.long_range())
            .map(|(lr, dc)| (lr.tensors(), dc)),
        fxc,
        pcm,
        budget: None,
    }
}

/// The matrix-free path. A KS reference's f_xc operator is built straight
/// from the grid `fxc` = (functional, points, blocks built at once)
/// ([`SingletOvFxc::on_points`]):
/// no dense kernel, so no whole-grid AO planes and no kernel reference.
#[allow(clippy::too_many_arguments)]
fn solve_davidson(
    config: &TddftConfig,
    (mol, obs): (&Molecule, &PreparedBasis),
    scf: &ScfResult,
    space: &OvSpace,
    ri: &RiTensors,
    mix: ExchangeMix,
    fxc: Option<(&XcDef, &[GridPoint], usize)>,
    pcm: Option<&PcmKernel>,
    acc: &mut PhaseAccumulator,
) -> Result<Roots, FerricError> {
    let (nocc, nvir) = (space.nocc, space.nvir);
    let fxc = acc
        .time("davidson: f_xc MO grid setup", || {
            fxc.map(|fxc| {
                SingletOvFxc::on_points(
                    mol,
                    obs.basis_set(),
                    fxc,
                    config.spin,
                    &scf.density_alpha,
                    scf.mos_r(),
                    OvWindow {
                        first_act: 0,
                        nocc_total: nocc,
                        nocc,
                        nvir,
                    },
                )
            })
            .transpose()
        })
        .map_err(|e| FerricError::General(format!("run_tddft: f_xc operator: {e}")))?;
    let mut op = response_operator(space, scf.eps_r(), ri, mix, config.spin, fxc, pcm);
    op.budget = config.memory_budget_bytes;
    let s = &config.davidson;
    let out: DavidsonOutcome = match config.method {
        TddftMethod::Tda => davidson_tda(|x| op.apply_a(x, acc), &op.diag, config.n_roots, s)?,
        TddftMethod::Casida => {
            davidson_casida(|x| op.apply_pm(x, acc), &op.diag, config.n_roots, s)?
        }
    };
    let xmy = match config.method {
        TddftMethod::Tda => None,
        TddftMethod::Casida => {
            let (p, _) = op.apply_pm(&out.vectors, acc)?;
            Some(x_minus_y(&p, out.eigenvalues.as_slice().unwrap()))
        }
    };
    Ok(Roots {
        omega: out.eigenvalues,
        nonpositive: out.nonpositive,
        amplitudes: out.vectors,
        xmy,
        residuals: out.residuals,
        iterations: out.iterations,
    })
}

/// Label of the Davidson f_xc operator's per-block construction scratch.
pub(crate) const FXC_BLOCK_SCRATCH_LABEL: &str =
    "f_xc operator: per-block AO values and density scratch";

/// Declare the MO-basis Davidson f_xc operator ([`SingletOvFxc::on_points`])
/// on `npts` points over `nbf` functions: its MO values, resident, and the
/// AO values, gradients and reference-density scratch of one block being
/// built ([`SingletOvFxc::block_scratch_doubles`]), transient. One block is
/// the hard minimum; how many more are built at once is
/// [`fxc_block_width`], so admission does not read the thread count. No
/// whole-grid AO plane exists on this path.
fn reserve_fxc_operator(
    plan: &mut MemoryPlan,
    def: &XcDef,
    space: &OvSpace,
    nbf: usize,
    npts: usize,
) {
    plan.reserve(
        FXC_MO_VALUES_LABEL,
        SingletOvFxc::resident_doubles(
            space.nocc,
            space.nvir,
            npts,
            SingletOvFxc::xc_has_gradients(def),
        ),
        Lifetime::Resident,
    );
    plan.reserve(
        FXC_BLOCK_SCRATCH_LABEL,
        SingletOvFxc::block_scratch_doubles(nbf, def),
        Lifetime::Transient,
    );
}

/// Blocks of the Davidson f_xc operator the budget lets be built at once
/// beside everything the admitted `plan` declares: at least 1, from the
/// problem and the budget only. The bits do not depend on it.
fn fxc_block_width(plan: &MemoryPlan, nbf: usize, def: &XcDef) -> Result<usize, FerricError> {
    let block = SingletOvFxc::block_scratch_doubles(nbf, def).saturating_mul(8);
    // `peak_bytes` holds the largest transient, so at least one block.
    let w = WorkerWidth::admit(
        FXC_BLOCK_SCRATCH_LABEL,
        plan.peak_bytes().saturating_sub(block),
        block,
        plan.budget_bytes(),
    )?;
    w.run_width("TDDFT f_xc operator blocks");
    Ok(w.width)
}

/// The memory plan of one `run_tddft` call, against the process memory
/// pool when one is installed (and the caller's budget): the dense matrices
/// (and the f_xc block for a KS reference) or the Davidson working set, the
/// RI tensors, and a KS reference's f_xc kernel on `fxc` = (functional, grid
/// points) — everything the run holds, declared before the first large
/// allocation so the plan can be committed once.
fn plan_response_memory(
    config: &TddftConfig,
    solver: TddftSolver,
    (space, mix, naux, nbf): (&OvSpace, ExchangeMix, usize, usize),
    fxc: Option<(&XcDef, usize)>,
) -> MemoryPlan {
    let label = match config.method {
        TddftMethod::Tda => "TDDFT/TDA",
        TddftMethod::Casida => "TDDFT/Casida",
    };
    let dim = space.dim();
    let mut plan = MemoryPlan::from_global_pool(config.memory_budget_bytes, label);
    if solver == TddftSolver::Dense {
        reserve_dense_response(&mut plan, config.method, dim);
        if fxc.is_some() {
            reserve_fxc_block(&mut plan, config.method, dim);
        }
    } else {
        reserve_davidson(&mut plan, config, dim);
    }
    let need = RiNeed::restricted(mix, coulomb_factor(config.spin));
    reserve_response_tensors(&mut plan, &response_sets((naux, nbf), space, mix, need, ""));
    if let Some((def, npts)) = fxc {
        if solver == TddftSolver::Davidson {
            reserve_fxc_operator(&mut plan, def, space, nbf, npts);
        } else {
            reserve_fxc_kernel(&mut plan, def, nbf, npts);
        }
    }
    plan
}

/// Label of the Davidson f_xc operator's MO values in a TDDFT plan.
const FXC_MO_VALUES_LABEL: &str = "f_xc MO values on the grid";

/// The Coulomb-metric RI tensors `need` names, plus the erf-metric set for a
/// range-separated hybrid (`book/src/19-tddft/04-rsh.md#rsh-split`), charged
/// to `plan` under labels suffixed with `ri.tag` (see [`reserve_ri_set`]).
pub(crate) fn build_response_tensors(
    ri: RiInputs<'_>,
    space: &OvSpace,
    mix: ExchangeMix,
    need: RiNeed,
    plan: &mut MemoryPlan,
    acc: &mut PhaseAccumulator,
) -> Result<RiTensors, FerricError> {
    let (c_occ, c_vir) = (&space.c_occ, &space.c_vir);
    let (b_ov, b_oo, b_vv) = acc.time("RI B tensors", || {
        build_b_tensors(ri, c_occ, c_vir, need, plan)
    })?;
    let lr = match mix.long_range() {
        Some(_) => Some(Box::new(acc.time("RI erf tensors", || {
            build_lr_tensors(ri, c_occ, c_vir, mix.omega, plan)
        })?)),
        None => None,
    };
    Ok(RiTensors {
        b_ov: b_ov.as_standard_layout().into_owned(),
        b_oo: b_oo.as_standard_layout().into_owned(),
        b_vv,
        lr,
    })
}

/// Oscillator strengths and transition dipoles of the roots. Triplets are
/// spin-forbidden: the spin-free dipole couples the closed-shell reference
/// to no triplet, so both are exactly zero
/// (`book/src/19-tddft/05-triplets.md#triplets-spin-blocks`).
fn transition_properties(
    obs: &PreparedBasis,
    space: &OvSpace,
    roots: &Roots,
    spin: ResponseSpin,
    acc: &mut PhaseAccumulator,
) -> Result<(Vec<f64>, Vec<[f64; 3]>), FerricError> {
    let nroots = roots.omega.len();
    match spin {
        ResponseSpin::Triplet => Ok((vec![0.0; nroots], vec![[0.0; 3]; nroots])),
        ResponseSpin::Singlet => {
            let cols: Vec<usize> = (0..nroots).collect();
            acc.time("oscillator strengths", || {
                oscillator_strengths(
                    obs,
                    &space.c_occ,
                    &space.c_vir,
                    space.nocc,
                    space.nvir,
                    &roots.omega,
                    &roots.amplitudes,
                    &cols,
                )
            })
        }
    }
}

/// Run a TDDFT (TDA or Casida) singlet calculation on a closed-shell reference.
///
/// `config.xc` names the functional the reference was converged with (`None`
/// for Hartree–Fock). It fixes both the exact-exchange fraction on the
/// `−c_HF` terms and the `(ia|f_xc|jb)` kernel block added to A and B:
///
///   * HF reference: `c_HF = 1`, no kernel — CIS (TDA) or TDHF (Casida).
///   * LDA / GGA / global hybrid / τ-only meta-GGA: `c_HF` from the
///     functional, kernel from [`ferric_dft::lr_kernel`] on
///     [`TddftConfig::response_grid`].
///
/// Coulomb and exchange integrals are RI (Coulomb metric) over `dfbs`.
/// `config.solver` picks the dense or the Davidson eigensolver (module docs).
///
/// # Memory
///
/// Dense: `dim = nocc*nvir` grows as N², so every dense matrix here is N⁴; a
/// water/cc-pVTZ Casida run holds nine co-resident dim² matrices. The plan
/// (`reserve_dense_response`, `reserve_fxc_block`, and the RI tensors in
/// `build_b_tensors`) is counted from the actual live sets in BOTH directions:
/// under-counting OOMs, over-counting refuses jobs that would have fit.
/// Davidson: the RI tensors, the subspace (`dim × max_space` per stored
/// product) and the MO values of the f_xc operator on the grid.
/// `B(P|ab)`, the largest RI tensor, and the AO tensor they are all built
/// from follow `[memory] storage` and the budget: in memory, on scratch disk
/// (read once per product) or recomputed, with the same bits. Everything else
/// is in memory.
///
/// # Errors
///
/// Hard errors — never a warning plus a number — for: an unconverged or
/// ROHF/ROKS reference (UHF/UKS are supported); a functional without a complete kernel (VV10);
/// a `c_hf` override on an HF reference or a range-separated hybrid; an
/// empty `(ia)` space; an over-budget allocation; an f_xc block whose
/// asymmetry exceeds the grid-noise tolerance; an RPA instability (Casida,
/// either spin, both solvers);
/// a Davidson root that does not converge.
pub fn run_tddft(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    scf: &ScfResult,
    config: &TddftConfig,
) -> Result<TddftResult, FerricError> {
    if !scf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: scf.iterations,
            last_energy: scf.energy,
        });
    }
    if let Some(p) = config.pcm.as_ref() {
        check_reference_solvent(scf, p)?;
    }
    // The (ia) space is what the retained MOs span.
    let scf = &*scf.retained()?;
    match scf.spin {
        ferric_scf::Spin::Unrestricted => {
            if ferric_scf::semicanonical::is_semicanonicalized(scf) {
                return Err(roks_refusal());
            }
            if config.kernel == ResponseKernel::Hartree {
                return Err(FerricError::General(
                    "run_tddft: the Hartree (direct RPA) kernel is closed-shell only; got an \
                     unrestricted reference"
                        .to_string(),
                ));
            }
            return crate::unrestricted::run_unrestricted(mol, obs, dfbs, scf, config);
        }
        ferric_scf::Spin::RestrictedOpen => return Err(roks_refusal()),
        ferric_scf::Spin::Restricted => {}
    }
    let mut acc = PhaseAccumulator::new().report_on_drop("TDDFT");
    let nocc = closed_shell_nocc(mol, scf)?;
    // Functional gate before any integral work.
    let (mix, xc_def) = resolve_config_xc(config)?;
    let space = OvSpace::new(scf, nocc)?;
    let dim = space.dim();
    let solver = config.solver.resolve(dim, config.n_roots.min(dim));

    let grid = config.response_grid(scf);
    let points = acc.time("f_xc kernel setup", || {
        xc_def
            .as_ref()
            .zip(grid.as_ref())
            .map(|(_, g)| kernel_points(mol, g))
            .transpose()
    })?;
    dense_storage_notice("TDDFT", solver, space.dim())?;
    let mut plan = plan_response_memory(
        config,
        solver,
        (&space, mix, dfbs.nbasis(), obs.nbasis()),
        xc_def.as_ref().zip(points.as_ref().map(Vec::len)),
    );
    let (pcm_declared, pcm_record) = declare_pcm(config, mol, &space, solver, &mut plan)?;
    let need = RiNeed::restricted(mix, coulomb_factor(config.spin));
    let sets = response_sets((dfbs.nbasis(), obs.nbasis()), &space, mix, need, "");
    let vv = place_vv(&mut plan, &sets, config.memory_budget_bytes)?;
    let _charge = commit_plan(&plan)?;
    let pcm_kernel = pcm_declared
        .map(|d| acc.time("PCM response setup", || d.build(obs, &[&space])))
        .transpose()?;
    let ri = build_response_tensors(
        RiInputs::new(obs, dfbs, config, "").with_vv([vv[0], vv.get(1).copied().flatten()]),
        &space,
        mix,
        need,
        &mut plan,
        &mut acc,
    )?;
    let fxc_included = xc_def.is_some();
    let roots = match solver {
        TddftSolver::Davidson => solve_davidson(
            config,
            (mol, obs),
            scf,
            &space,
            &ri,
            mix,
            xc_def
                .as_ref()
                .zip(points.as_deref())
                .map(|(def, pts)| fxc_block_width(&plan, obs.nbasis(), def).map(|w| (def, pts, w)))
                .transpose()?,
            pcm_kernel.as_ref(),
            &mut acc,
        )?,
        _ => {
            let kernel = acc.time("f_xc kernel setup", || {
                build_kernel_on(mol, obs, xc_def.zip(points), scf, AoCharge::Caller)
            })?;
            let terms = KernelTerms {
                fxc: kernel.as_ref(),
                pcm: pcm_kernel.as_ref(),
            };
            solve_dense(config, scf, &space, &ri, mix, terms, &mut acc)?
        }
    };

    let (oscillator_strengths, transition_dipoles) =
        transition_properties(obs, &space, &roots, config.spin, &mut acc)?;

    let amplitudes = RootAmplitudes::from_solver(
        vec![(space.nocc, space.nvir)],
        &roots.amplitudes,
        roots.xmy.as_ref(),
    );
    let atom_character = atom_character(
        config,
        mol,
        obs,
        &amplitudes,
        &[(&space.c_occ, &space.c_vir)],
        roots.omega.len(),
        &mut acc,
    )?;

    warn_nonpositive(&roots.nonpositive);
    Ok(TddftResult {
        excitation_energies: roots.omega.to_vec(),
        nonpositive_roots: roots.nonpositive,
        oscillator_strengths,
        transition_dipoles,
        method: config.method,
        c_hf: mix.c_sr,
        c_lr: mix.c_lr,
        omega: mix.omega,
        spin: Some(config.spin),
        reference: ferric_scf::Spin::Restricted,
        s2: vec![restricted_s2(config.spin); roots.omega.len()],
        s2_reference: 0.0,
        fxc_included,
        grid,
        kernel: config.kernel,
        solver,
        amplitudes,
        residuals: roots.residuals,
        iterations: roots.iterations,
        pcm: pcm_record,
        atom_character,
        memory: ResponseMemory::from_plan(&plan, config.memory_budget_bytes),
    })
}

/// [`TddftConfig::atom_character`] applied to the converged roots: the AO
/// overlap once, then each analysis's metric and per-root hole and particle
/// weights. Empty when the caller asked for none.
///
/// The schemes read the same amplitudes and the same overlap, which is what
/// makes a second scheme a partition pass rather than a second solve. The
/// arrays are `O(nbasis · nmo)` and are built after the response tensors and
/// the dense matrices are gone, so they are not in the memory plan.
pub(crate) fn atom_character(
    config: &TddftConfig,
    mol: &Molecule,
    obs: &PreparedBasis,
    amplitudes: &RootAmplitudes,
    mos: &[(&Array2<f64>, &Array2<f64>)],
    n_roots: usize,
    acc: &mut PhaseAccumulator,
) -> Result<Vec<AtomCharacterSet>, FerricError> {
    if config.atom_character.is_empty() {
        return Ok(Vec::new());
    }
    acc.time("atom-resolved character", || {
        let s = oneelectron::overlap(obs);
        let aoat = obs.ao_to_atom();
        let mut out: Vec<AtomCharacterSet> = Vec::new();
        for &partition in &config.atom_character {
            if out.iter().any(|set| set.partition == partition) {
                continue;
            }
            let p = AtomPartitioner::new(&s, aoat.clone(), mol.atoms.len(), partition)?;
            out.push(AtomCharacterSet {
                partition,
                roots: p.characters(amplitudes, mos, n_roots)?,
            });
        }
        Ok(out)
    })
}

/// A solvent response is only meaningful on the reference that was converged
/// in the same solvation model: the orbitals and orbital energies carry the
/// static reaction field, and the kernel term assumes it. Refuse a reference
/// converged in a different cavity or dielectric, in none, or one whose
/// solvent was not recorded (a restored checkpoint).
pub(crate) fn check_reference_solvent(scf: &ScfResult, cfg: &TddftPcm) -> Result<(), FerricError> {
    match scf.pcm.as_ref() {
        Some(ref_pcm) if ref_pcm.same_model(&cfg.pcm) => Ok(()),
        Some(ref_pcm) => Err(FerricError::General(format!(
            "run_tddft: the PCM response model (epsilon {}) differs from the one the reference \
             SCF was converged in (epsilon {}, or another cavity / S-D / probe setting); converge \
             the reference with the same RhfConfig::pcm as TddftConfig::pcm.pcm",
            cfg.pcm.epsilon, ref_pcm.epsilon
        ))),
        None => Err(FerricError::General(
            "run_tddft: a PCM response needs a reference converged in the same solvent \
             (RhfConfig::pcm = TddftConfig::pcm.pcm); this ScfResult records none (a vacuum SCF, \
             or a restored checkpoint, which does not store its solvent)"
                .to_string(),
        )),
    }
}

/// The restricted run's PCM response kernel, declared in `plan` (with the
/// dense block for the dense solver) but not built, and the record of what
/// runs; both `None` without [`TddftConfig::pcm`].
fn declare_pcm<'a>(
    config: &'a TddftConfig,
    mol: &Molecule,
    space: &OvSpace,
    solver: TddftSolver,
    plan: &mut MemoryPlan,
) -> Result<(Option<DeclaredPcm<'a>>, Option<PcmResponseRecord>), FerricError> {
    let Some(p) = config.pcm.as_ref() else {
        return Ok((None, None));
    };
    // A triplet transition density carries no charge: no PCM term to build.
    if coulomb_factor(config.spin) == 0.0 {
        // Count the cavity the kernel would have used.
        let nt = ferric_pcm::PcmContext::new(mol, &p.pcm)?.n_tesserae();
        return Ok((None, Some(PcmResponseRecord::new(p, nt, false))));
    }
    if solver == TddftSolver::Dense {
        reserve_pcm_dense(plan, space.dim());
    }
    let declared = DeclaredPcm::new(p, mol, &[space], plan)?;
    let record = PcmResponseRecord::new(p, declared.n_tesserae(), true);
    Ok((Some(declared), Some(record)))
}

/// The dense PCM block (`L_σᵀ Q L_τ`, its transpose and the scaled copy)
/// built while A is live.
pub(crate) fn reserve_pcm_dense(plan: &mut MemoryPlan, dim: usize) {
    plan.reserve(
        "PCM dense block",
        3usize.saturating_mul(dim.saturating_mul(dim)),
        Lifetime::Transient,
    );
}

/// [`run_tddft`] on the system `aux` was prepared on; see [`PreparedAux`] for
/// what such an entry point reads from the system.
pub fn run_tddft_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    config: &TddftConfig,
) -> Result<TddftResult, FerricError> {
    aux.check_reference(scf)?;
    let sys = aux.system();
    run_tddft(sys.mol(), sys.basis(), aux.basis(), scf, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: `B(P|ab)` panels of a height that follows the bytes left, which
    /// cut the exchange GEMMs differently at each budget.
    #[test]
    fn vv_panels_are_whole_blocks_wherever_one_fits() {
        let set = RiSet {
            labels: &COULOMB_RI_LABELS,
            naux: 900,
            nao: 230,
            nocc: 20,
            nvir: 205,
            need: RiNeed::ALL,
            tag: "",
        };
        let rows_at = |budget: usize| {
            let plan = MemoryPlan::with_budget_bytes(budget, "test");
            vv_panel_rows(&plan, &[set], Some(budget))
        };
        let mut least = MemoryPlan::with_budget_bytes(usize::MAX, "test");
        let one = Residency {
            tier: Tier::Recompute,
            panel_rows: 1,
        };
        reserve_ri_set(&mut least, &set, Some(one));
        // One virtual: two stored rows, a produced one and its MO chunk.
        let row = 8 * 900 * 205;
        let per_row = 3 * row + mo_stream_scratch_bytes(900, 205);
        let at = |rows: usize| least.peak_bytes() + rows * per_row;
        let mut seen = std::collections::BTreeSet::new();
        for rows in 16..260 {
            let got = rows_at(at(rows));
            assert!(got == 205 || got % ROW_GRID == 0, "{got} where {rows} fit");
            assert!(got <= rows);
            seen.insert(got);
        }
        assert!(seen.len() > 3, "vacuous: {seen:?}");
        assert_eq!(rows_at(at(15)), 15, "below one block: what fits");
    }

    #[test]
    fn hf_reference_is_cis_tdhf_with_no_kernel() {
        let (mix, def) = resolve_response_xc(None, None).unwrap();
        assert_eq!(mix, ExchangeMix::global(1.0));
        assert!(def.is_none(), "an HF reference has no f_xc kernel");
    }

    #[test]
    fn ks_references_always_get_a_kernel() {
        // The defect this pins: a KS reference used to run with NO kernel
        // (a warning and a kernel-less number). Every accepted functional must
        // now come back with a kernel definition.
        for (name, want_c_hf) in [("LDA", 0.0), ("PBE", 0.0), ("B3LYP", 0.2)] {
            let (mix, def) = resolve_response_xc(Some(name), None)
                .unwrap_or_else(|e| panic!("{name} must be accepted: {e}"));
            let c_hf = mix.c_sr;
            assert!(mix.long_range().is_none(), "{name}: not range-separated");
            assert!(def.is_some(), "{name}: accepted without an f_xc kernel");
            assert!(
                (c_hf - want_c_hf).abs() < 1e-12,
                "{name}: c_HF {c_hf} != {want_c_hf}"
            );
        }
    }

    #[test]
    fn tau_only_meta_gga_is_accepted_with_its_kernel() {
        for name in ["SCAN", "r2SCAN"] {
            let (mix, def) = resolve_response_xc(Some(name), None)
                .unwrap_or_else(|e| panic!("{name} has a tau f_xc kernel: {e}"));
            assert!(def.is_some(), "{name}: accepted without an f_xc kernel");
            assert_eq!(mix, ExchangeMix::global(0.0), "{name}: c_HF must be 0");
        }
    }

    #[test]
    fn vv10_is_refused_and_range_separation_resolved() {
        assert!(resolve_response_xc(Some("wB97X-V"), None).is_err());
        let (mix, def) = resolve_response_xc(Some("HYB_GGA_XC_CAM_B3LYP"), None).unwrap();
        assert!(def.is_some());
        let dc = mix.long_range().expect("CAM-B3LYP is range-separated");
        assert!(
            (dc - 0.46).abs() < 1e-12 && (mix.omega - 0.33).abs() < 1e-12,
            "{mix:?}"
        );
        // A c_hf override does not say which range it replaces.
        assert!(resolve_response_xc(Some("HYB_GGA_XC_CAM_B3LYP"), Some(0.2)).is_err());
    }

    #[test]
    fn c_hf_override_on_an_hf_reference_is_refused() {
        assert!(resolve_response_xc(None, Some(0.2)).is_err());
        // c_hf = 1 on an HF reference is just CIS/TDHF spelled out.
        assert_eq!(
            resolve_response_xc(None, Some(1.0)).unwrap().0,
            ExchangeMix::global(1.0)
        );
        // With a functional, an override is an explicit model change.
        assert_eq!(
            resolve_response_xc(Some("PBE"), Some(0.25)).unwrap().0,
            ExchangeMix::global(0.25)
        );
        assert!(resolve_response_xc(Some("PBE"), Some(f64::NAN)).is_err());
    }

    // ── Davidson route against the dense route ─────────────────────────────

    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    struct Case {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        scf: ScfResult,
    }

    impl Case {
        /// The RI inputs of this case under `cfg`'s budget, no label suffix.
        fn ri(&self, cfg: &TddftConfig) -> RiInputs<'_> {
            RiInputs::new(&self.obs, &self.dfbs, cfg, "")
        }
    }

    fn water(basis: &str, xc: Option<&str>) -> Case {
        let xyz = format!(
            "{}/../../testdata/molecules/water.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = Molecule::load_xyz(&xyz).unwrap();
        let obs = PreparedBasis::new(&mol, &ferric_core::basis::bundled(basis).unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        // The grid the tests below build their kernels on, for a meta-GGA too.
        let mut cfg = RhfConfig::default()
            .with_dft_grid(AtomicGridConfig::production())
            .with_density_conv(1e-9)
            .with_max_iter(200);
        cfg.xc = xc.map(str::to_string);
        cfg = cfg.with_ks_fits();
        let scf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
        assert!(scf.converged);
        Case {
            mol,
            obs,
            dfbs,
            scf,
        }
    }

    /// The plan's f_xc kernel charges equal the arrays a built kernel holds:
    /// the resident AO values + gradients (`chi.len() + dchi.len()`) and one
    /// `(nbf, npts)` back-projection buffer; a GGA and a τ functional. A
    /// Davidson plan holds neither: no whole-grid AO plane exists on that
    /// path, only the operator's MO values and its per-block scratch, so its
    /// peak is below the dense-kernel route's by at least the AO planes.
    ///
    /// Mutations (applied and reverted, 2026-12-05): `DENSE_KERNEL_AO_PLANES`
    /// = 3 fails the AO equality; planning the Davidson path with
    /// `reserve_fxc_kernel` again fails the no-AO-planes check.
    #[test]
    fn fxc_kernel_plan_matches_the_kernel_it_builds() {
        let grid = AtomicGridConfig::production();
        for xc in ["PBE", "r2SCAN"] {
            let c = water("sto-3g", Some(xc));
            let (_, def) = resolve_response_xc(Some(xc), None).unwrap();
            let def = def.expect("a KS reference has a kernel");
            let points = kernel_points(&c.mol, &grid).unwrap();
            let npts = points.len();
            let nbf = c.obs.nbasis();
            let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "test");
            reserve_fxc_kernel(&mut plan, &def, nbf, npts);
            let space = OvSpace::new(&c.scf, closed_shell_nocc(&c.mol, &c.scf).unwrap()).unwrap();
            let config = TddftConfig {
                xc: Some(xc.to_string()),
                ..TddftConfig::default()
            };
            let mix = resolve_response_xc(Some(xc), None).unwrap().0;
            let shape = (&space, mix, c.dfbs.nbasis(), nbf);
            let dav =
                plan_response_memory(&config, TddftSolver::Davidson, shape, Some((&def, npts)));
            let dense =
                plan_response_memory(&config, TddftSolver::Dense, shape, Some((&def, npts)));
            let (_, again) = resolve_response_xc(Some(xc), None).unwrap();
            let k = build_kernel_on(
                &c.mol,
                &c.obs,
                Some((again.expect("the same functional"), points)),
                &c.scf,
                AoCharge::Caller,
            )
            .unwrap()
            .unwrap();
            assert_eq!(SingletOvFxc::kernel_npts(&k), npts, "{xc}: grid");
            let elems = |label: &str| {
                plan.reservations()
                    .iter()
                    .find(|r| r.label == label)
                    .unwrap_or_else(|| panic!("{xc}: {label} not reserved"))
                    .elems
            };
            assert_eq!(elems(FXC_KERNEL_AO_LABEL), k.ao_elems(), "{xc}: AO planes");
            assert_eq!(elems(FXC_KERNEL_BUFFER_LABEL), nbf * npts, "{xc}: buffer");
            let has =
                |p: &MemoryPlan, label: &str| p.reservations().iter().any(|r| r.label == label);
            for label in [FXC_KERNEL_AO_LABEL, FXC_KERNEL_BUFFER_LABEL] {
                assert!(!has(&dav, label), "{xc}: Davidson plan holds {label}");
                assert!(has(&dense, label), "{xc}: dense plan lacks {label}");
            }
            assert!(
                has(&dav, FXC_BLOCK_SCRATCH_LABEL),
                "{xc}: block scratch unplanned"
            );
            // Admission does not depend on the pool, and the number of blocks
            // built at once is what the budget leaves (one at the floor).
            let peak_on = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        plan_response_memory(
                            &config,
                            TddftSolver::Davidson,
                            shape,
                            Some((&def, npts)),
                        )
                        .peak_bytes()
                    })
            };
            assert_eq!(peak_on(1), peak_on(16), "{xc}: plan reads the pool");
            let block = 8 * SingletOvFxc::block_scratch_doubles(nbf, &def);
            for extra in [0, 3] {
                let mut p =
                    MemoryPlan::with_budget_bytes(dav.peak_bytes() + extra * block, "block width");
                for r in dav.reservations() {
                    p.reserve_sized(&r.label, r.elems, r.elem_bytes, r.lifetime, r.workers);
                }
                assert_eq!(
                    fxc_block_width(&p, nbf, &def).unwrap(),
                    1 + extra,
                    "{xc}: extra {extra}"
                );
            }
        }
    }

    fn spectral_norm(m: &Array2<f64>) -> f64 {
        let s = 0.5 * (m + &m.t());
        let (w, _) = s.eigh(UPLO::Lower).unwrap();
        w.iter().fold(0.0_f64, |x, &y| x.max(y.abs()))
    }

    fn frobenius(m: &Array2<f64>) -> f64 {
        m.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn gap(w: &Array1<f64>, k: usize) -> f64 {
        (0..w.len())
            .filter(|&j| j != k)
            .map(|j| (w[j] - w[k]).abs())
            .fold(f64::INFINITY, f64::min)
    }

    /// Dense A, B (f_xc included), the matrix-free operator densified by
    /// applying it to the identity, and the run's `(ia)` space.
    struct Densified {
        a: Array2<f64>,
        b: Array2<f64>,
        a_mf: Array2<f64>,
        p_mf: Array2<f64>,
        m_mf: Array2<f64>,
        /// Elementwise rounding bound of the RI terms (see the test docs).
        ri_bar: f64,
        /// f_xc floor: `FXC_BLOCK_ASYMMETRY_TOL · max|K|` (0 for HF).
        fxc_bar: f64,
    }

    /// Dense A, B for `spin`, with the exchange coefficients of `xc` or, when
    /// given, `mix` (the f_xc kernel still comes from `xc`).
    fn densify_with(
        c: &Case,
        xc: Option<&str>,
        spin: ResponseSpin,
        mix: Option<ExchangeMix>,
    ) -> Densified {
        let nocc = closed_shell_nocc(&c.mol, &c.scf).unwrap();
        let (mix0, def) = resolve_response_xc(xc, None).unwrap();
        let mix = mix.unwrap_or(mix0);
        let space = OvSpace::new(&c.scf, nocc).unwrap();
        let (nvir, dim) = (space.nvir, space.dim());
        let mut plan = MemoryPlan::resolve(None, "test");
        let inputs = RiInputs::new(&c.obs, &c.dfbs, &TddftConfig::default(), "");
        let (b_ov, b_oo, b_vv) =
            build_b_tensors(inputs, &space.c_occ, &space.c_vir, RiNeed::ALL, &mut plan).unwrap();
        let lr = mix.long_range().map(|_| {
            Box::new(
                build_lr_tensors(inputs, &space.c_occ, &space.c_vir, mix.omega, &mut plan).unwrap(),
            )
        });
        let ri = RiTensors {
            b_ov: b_ov.as_standard_layout().into_owned(),
            b_oo: b_oo.as_standard_layout().into_owned(),
            b_vv,
            lr,
        };
        let grid = AtomicGridConfig::production();
        let kernel = build_kernel(&c.mol, &c.obs, def, &grid, &c.scf).unwrap();
        let eps = c.scf.eps_r();
        let c_j = coulomb_factor(spin);
        let mut a = build_a_matrix(eps, nocc, nvir, &ri, mix, c_j).unwrap();
        let mut b = build_b_matrix(nocc, nvir, &ri, mix, c_j);
        let mut fxc_bar = 0.0;
        if let Some(k) = kernel.as_ref() {
            let (kd, _) = fxc_ov_block(k, spin, c.scf.mos_r(), 0, nocc, nocc, nvir);
            fxc_bar = FXC_BLOCK_ASYMMETRY_TOL * kd.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        }
        add_fxc_block(
            kernel.as_ref(),
            spin,
            &c.scf,
            nocc,
            nvir,
            &mut [&mut a, &mut b],
        )
        .unwrap();
        let fxc = kernel.as_ref().map(|k| {
            SingletOvFxc::new_with_spin(
                k,
                spin,
                &c.scf.density_alpha,
                c.scf.mos_r(),
                0,
                nocc,
                nocc,
                nvir,
            )
            .unwrap()
        });
        let op = response_operator(&space, eps, &ri, mix, spin, fxc, None);
        let mut acc = PhaseAccumulator::new();
        let eye = Array2::<f64>::eye(dim);
        let a_mf = op.apply_a(&eye, &mut acc).unwrap();
        let (p_mf, m_mf) = op.apply_pm(&eye, &mut acc).unwrap();
        // Each RI element is a naux-term dot product, evaluated in a
        // different order by the two routes: each is within γ_n Σ|terms| of
        // the exact sum, n = naux. Σ|terms| is bounded by the largest element
        // of |B|ᵀ|B| for each term, weighted by the coefficient it enters with
        // (|A+B| has 2·c_J Coulomb + 2·c_sr exchange, + 2·|Δc| erf exchange);
        // the two routes together, 2γ_n times that.
        let naux = ri.b_ov.nrows() as f64;
        let gamma = naux * f64::EPSILON / (1.0 - naux * f64::EPSILON);
        let maxabs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |x, &y| x.max(y.abs()));
        let sums = |t: &RiTensors| {
            let s_j = maxabs(&t.b_ov.mapv(f64::abs).t().dot(&t.b_ov.mapv(f64::abs)));
            let vv = t.b_vv.as_ref().expect("built").to_dense();
            let s_k = maxabs(&t.b_oo.mapv(f64::abs).t().dot(&vv.mapv(f64::abs))).max(s_j);
            (s_j, s_k)
        };
        let (s_j, s_k) = sums(&ri);
        let mut ri_bar = 2.0 * gamma * (2.0 * c_j * s_j + 2.0 * mix.c_sr.abs() * s_k);
        if let (Some(lr), Some(dc)) = (ri.lr.as_deref(), mix.long_range()) {
            ri_bar += 2.0 * gamma * 2.0 * dc.abs() * sums(lr).1;
        }
        Densified {
            a,
            b,
            a_mf,
            p_mf,
            m_mf,
            ri_bar,
            fxc_bar,
        }
    }

    /// The matrix-free products, applied to the identity, reproduce the dense
    /// A, A+B and A−B elementwise, water/cc-pVDZ, HF, PBE and B3LYP.
    ///
    /// Bar: `ri_bar` (2γ_naux times the largest |B|ᵀ|B| magnitude sum, per
    /// term coefficient; derivation in `densify`) plus, for twice the f_xc
    /// block on A+B, `2·FXC_BLOCK_ASYMMETRY_TOL·max|K|` (the floor the
    /// matrix-free f_xc block is pinned at against the dense one,
    /// `ferric_dft::lr_kernel` `ov_operator_matches_the_dense_block`).
    ///
    /// Mutations (applied and reverted, 2026-11-13): dropping f_xc from `A x`
    /// fails PBE (A off by 9.2e-2 against a 1.8e-9 bar), and from `(A+B) x`
    /// (1.8e-1); halving the Coulomb factor fails HF on A (2 → 1: 1.6e-1
    /// against 9.8e-14) and on A+B (4 → 2: 3.2e-1). Each also fails the
    /// PySCF-referenced `validation_tddft` case through the Davidson route
    /// (`h2co_631g_pbe`, `h2co_631g_hf`: an oscillator strength off by
    /// 3e-2 to 3e-1). The roots test below
    /// does not catch these by design: its bar includes the measured operator
    /// difference.
    #[test]
    fn matrix_free_products_equal_the_dense_matrices() {
        for (xc, spin) in SPIN_CASES {
            let c = water("cc-pvdz", xc);
            let d = densify_with(&c, xc, spin, None);
            let maxdiff = |x: &Array2<f64>, y: &Array2<f64>| {
                (x - y).iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
            };
            let bar = d.ri_bar + 2.0 * d.fxc_bar;
            let da = maxdiff(&d.a_mf, &d.a);
            let dp = maxdiff(&d.p_mf, &(&d.a + &d.b));
            let dm = maxdiff(&d.m_mf, &(&d.a - &d.b));
            eprintln!("{xc:?} {spin:?}: A {da:.2e}, A+B {dp:.2e}, A-B {dm:.2e} (bar {bar:.2e})");
            assert!(da <= bar, "{xc:?} {spin:?}: A differs by {da:e} > {bar:e}");
            assert!(
                dp <= bar,
                "{xc:?} {spin:?}: A+B differs by {dp:e} > {bar:e}"
            );
            assert!(
                dm <= bar,
                "{xc:?} {spin:?}: A-B differs by {dm:e} > {bar:e}"
            );
        }
    }

    /// The (functional, spin) cases of the dense / matrix-free comparisons:
    /// HF, a GGA, a global and a range-separated hybrid, singlets and triplets.
    const SPIN_CASES: [(Option<&str>, ResponseSpin); 8] = [
        (None, ResponseSpin::Singlet),
        (Some("PBE"), ResponseSpin::Singlet),
        (Some("B3LYP"), ResponseSpin::Singlet),
        (Some("HYB_GGA_XC_CAM_B3LYP"), ResponseSpin::Singlet),
        (None, ResponseSpin::Triplet),
        (Some("PBE"), ResponseSpin::Triplet),
        (Some("B3LYP"), ResponseSpin::Triplet),
        (Some("HYB_GGA_XC_CAM_B3LYP"), ResponseSpin::Triplet),
    ];

    /// Exactness anchors of the range-separated exchange (`book/src/19-tddft/04-rsh.md#rsh-split`),
    /// water/cc-pVDZ on a B3LYP reference and kernel, singlet and triplet:
    ///
    /// * ω = 0 with `c_lr ≠ c_sr` (0.20, 0.65) assembles A, B and the
    ///   matrix-free A, A±B BITWISE equal to the global hybrid `c = c_sr`:
    ///   erf(0) = 0, and no erf tensors are built.
    /// * `c_sr = c_lr` = 0.20 at ω = 0.33: the erf tensors ARE built and
    ///   contracted, weighted by `Δc = 0`, so again bitwise. A long-range
    ///   term weighted by `c_lr` instead of `Δc` fails this.
    /// * Reachability: `c_lr` = 0.65 at ω = 0.33 moves A by far more than
    ///   rounding, so the comparison can see a long-range term.
    ///
    /// Mutation (2026-11-14): weighting the long-range term by `c_lr` in
    /// `ExchangeMix::long_range` fails the second anchor (A differs by
    /// 6.9e-2); dropping the long-range term fails the reachability check.
    #[test]
    fn range_separated_exchange_reduces_to_the_global_hybrid() {
        let xc = Some("B3LYP");
        let c = water("cc-pvdz", xc);
        let same = |x: &Densified, y: &Densified| {
            x.a == y.a && x.b == y.b && x.a_mf == y.a_mf && x.p_mf == y.p_mf && x.m_mf == y.m_mf
        };
        let maxdiff =
            |x: &Array2<f64>, y: &Array2<f64>| (x - y).iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        for spin in [ResponseSpin::Singlet, ResponseSpin::Triplet] {
            let mix = |c_sr, c_lr, omega| ExchangeMix { c_sr, c_lr, omega };
            let global = densify_with(&c, xc, spin, Some(ExchangeMix::global(0.2)));
            let w0 = densify_with(&c, xc, spin, Some(mix(0.2, 0.65, 0.0)));
            assert!(
                same(&w0, &global),
                "{spin:?}: omega = 0 is not the global hybrid"
            );
            let flat = densify_with(&c, xc, spin, Some(mix(0.2, 0.2, 0.33)));
            assert!(
                same(&flat, &global),
                "{spin:?}: c_sr = c_lr is not the global hybrid (A {:e}, A_mf {:e})",
                maxdiff(&flat.a, &global.a),
                maxdiff(&flat.a_mf, &global.a_mf)
            );
            let rsh = densify_with(&c, xc, spin, Some(mix(0.2, 0.65, 0.33)));
            let moved = maxdiff(&rsh.a, &global.a);
            eprintln!("{spin:?}: the long-range term moves A by {moved:.3e}");
            assert!(
                moved > 1e6 * rsh.ri_bar,
                "{spin:?}: long-range term invisible"
            );
        }
    }

    /// The RI tensors a run does not read are neither built nor planned, and
    /// nothing a run computes moves: water/cc-pVDZ, HF, PBE, B3LYP and
    /// CAM-B3LYP, singlet and triplet, the dense A and B and the matrix-free
    /// `A x`, `(A±B) x` on the identity are BITWISE equal between the tensors
    /// [`RiNeed::restricted`] builds and the full set. A pure functional
    /// plans and builds no `b_oo`/`b_vv`; a pure triplet no `b_ov` either; a
    /// hybrid all three.
    ///
    /// Mutation (applied and reverted, 2026-12-05): `exchange: false` in
    /// `RiNeed::restricted` (the hybrid's exchange tensors skipped) fails the
    /// built/planned check for B3LYP.
    #[test]
    fn unread_ri_tensors_are_not_built_and_nothing_moves() {
        for (xc, spin) in SPIN_CASES {
            let c = water("cc-pvdz", xc);
            let nocc = closed_shell_nocc(&c.mol, &c.scf).unwrap();
            let (mix, _) = resolve_response_xc(xc, None).unwrap();
            let space = OvSpace::new(&c.scf, nocc).unwrap();
            let (nvir, dim) = (space.nvir, space.dim());
            let c_j = coulomb_factor(spin);
            let cfg = TddftConfig::default();
            let build = |need: RiNeed| {
                let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "test");
                let mut acc = PhaseAccumulator::new();
                let ri = build_response_tensors(c.ri(&cfg), &space, mix, need, &mut plan, &mut acc)
                    .unwrap();
                let planned = |label: &str| plan.reservations().iter().any(|r| r.label == label);
                let rows = COULOMB_RI_LABELS.map(planned);
                (ri, rows)
            };
            let (full, _) = build(RiNeed::ALL);
            let (lean, rows) = build(RiNeed::restricted(mix, c_j));
            let hybrid = mix.c_sr != 0.0;
            let ov = hybrid || c_j != 0.0;
            let what = format!("{xc:?} {spin:?}");
            assert_eq!(rows, [ov, hybrid, hybrid], "{what}: planned rows");
            assert_eq!(
                [
                    !lean.b_ov.is_empty(),
                    !lean.b_oo.is_empty(),
                    lean.b_vv.is_some()
                ],
                [ov, hybrid, hybrid],
                "{what}: built tensors"
            );
            let eps = c.scf.eps_r();
            assert!(
                build_a_matrix(eps, nocc, nvir, &full, mix, c_j).unwrap()
                    == build_a_matrix(eps, nocc, nvir, &lean, mix, c_j).unwrap(),
                "{what}: dense A moved"
            );
            assert!(
                build_b_matrix(nocc, nvir, &full, mix, c_j)
                    == build_b_matrix(nocc, nvir, &lean, mix, c_j),
                "{what}: dense B moved"
            );
            let eye = Array2::<f64>::eye(dim);
            let mut acc = PhaseAccumulator::new();
            let op_full = response_operator(&space, eps, &full, mix, spin, None, None);
            let op_lean = response_operator(&space, eps, &lean, mix, spin, None, None);
            assert!(
                op_full.apply_a(&eye, &mut acc).unwrap()
                    == op_lean.apply_a(&eye, &mut acc).unwrap(),
                "{what}: A x moved"
            );
            assert!(
                op_full.apply_pm(&eye, &mut acc).unwrap()
                    == op_lean.apply_pm(&eye, &mut acc).unwrap(),
                "{what}: (A±B) x moved"
            );
        }
    }

    /// Pure-functional Casida through the Hermitian solve
    /// ([`ferric_solve::response::davidson_casida_diagonal_amb`]) returns the general
    /// solver's roots, water/cc-pVDZ PBE singlet and triplet with the f_xc
    /// operator, within 1e-10 Ha at conv_tol 1e-8 (both converged roots are
    /// within ‖r‖²/gap ≈ 1e-14 of the operator's eigenvalues), with fewer
    /// products here. Not the driver's default: on octane/def2-TZVP PBE it
    /// took 24 iterations against the general solve's 10 and a 24% slower
    /// f_xc product (2026-12-06), so the drivers keep [`davidson_casida`].
    #[test]
    fn hermitian_casida_equals_the_general_solve_for_pbe() {
        let xc = Some("PBE");
        let c = water("cc-pvdz", xc);
        let nocc = closed_shell_nocc(&c.mol, &c.scf).unwrap();
        let (mix, def) = resolve_response_xc(xc, None).unwrap();
        let def = def.unwrap();
        let space = OvSpace::new(&c.scf, nocc).unwrap();
        let points = kernel_points(&c.mol, &AtomicGridConfig::production()).unwrap();
        let cfg = TddftConfig::default();
        for spin in [ResponseSpin::Singlet, ResponseSpin::Triplet] {
            let need = RiNeed::restricted(mix, coulomb_factor(spin));
            let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "test");
            let mut acc = PhaseAccumulator::new();
            let ri =
                build_response_tensors(c.ri(&cfg), &space, mix, need, &mut plan, &mut acc).unwrap();
            let fxc = SingletOvFxc::on_points(
                &c.mol,
                c.obs.basis_set(),
                (&def, &points, usize::MAX),
                spin,
                &c.scf.density_alpha,
                c.scf.mos_r(),
                OvWindow {
                    first_act: 0,
                    nocc_total: nocc,
                    nocc,
                    nvir: space.nvir,
                },
            )
            .unwrap();
            let op = response_operator(&space, c.scf.eps_r(), &ri, mix, spin, Some(fxc), None);
            let s = DavidsonSettings {
                conv_tol: 1e-8,
                ..DavidsonSettings::default()
            };
            let general = davidson_casida(|x| op.apply_pm(x, &mut acc), &op.diag, 5, &s).unwrap();
            let herm = ferric_solve::response::davidson_casida_diagonal_amb(
                |x| op.apply_pm(x, &mut acc).map(|(p, _)| p),
                &op.diag,
                5,
                &s,
            )
            .unwrap();
            for k in 0..5 {
                let de = (herm.eigenvalues[k] - general.eigenvalues[k]).abs();
                assert!(de <= 1e-10, "{spin:?} root {k}: |dW| {de:e}");
            }
            eprintln!(
                "{spin:?}: products general {} hermitian {}",
                general.products, herm.products
            );
            assert!(
                herm.products < general.products,
                "{spin:?}: no fewer products"
            );
        }
    }

    fn run_with(
        c: &Case,
        xc: Option<&str>,
        spin: ResponseSpin,
        method: TddftMethod,
        solver: TddftSolver,
    ) -> TddftResult {
        let cfg = TddftConfig {
            n_roots: 5,
            method,
            xc: xc.map(str::to_string),
            grid: Some(AtomicGridConfig::production()),
            solver,
            spin,
            ..TddftConfig::default()
        };
        run_tddft(&c.mol, &c.obs, &c.dfbs, &c.scf, &cfg).unwrap()
    }

    /// `run_tddft` through the Davidson route equals the dense route,
    /// water/cc-pVDZ (dim 95; the default subspace of 50 restarts), HF, PBE
    /// and B3LYP, TDA and Casida.
    ///
    /// Bars (derived), per root k with Davidson residual r:
    ///
    /// * TDA: `‖r‖²/gap_k` (the Ritz value is within that of an eigenvalue of
    ///   the matrix-free operator Ã) + `‖Ã − A‖₂ ≤ ‖Ã − A‖_F` (Bauer–Fike
    ///   for the symmetric A) + `dim·ε·‖A‖₂` (the dense `eigh`).
    /// * Casida: Ω² is an eigenvalue of `(A−B)(A+B) = S H S⁻¹`
    ///   (`S = (A−B)^½`), so a perturbation `(E−, E+)` of `(A−B, A+B)` moves
    ///   it by at most `cond(S)·(‖E−‖‖A+B‖ + ‖A−B‖‖E+‖ + ‖E−‖‖E+‖)`
    ///   (Bauer–Fike with eigenvector matrix `S U`); the Davidson pair adds
    ///   `‖r_H‖/‖z‖` for `z = S(X−Y)`, whose H residual is
    ///   `r_H = S(Ω r+ + (A+B) r−)`: with `‖r±‖ ≤ √2 r`, `‖z‖ ≥ σ_min(S)‖X−Y‖`
    ///   and `‖X−Y‖ ≥ 1/‖X+Y‖` (`(X+Y)·(X−Y) = 1`), that is at most
    ///   `√2 r (Ω + ‖A+B‖) cond(S) ‖X+Y‖`, with `‖X+Y‖² ≈ Ω/λ_min(A+B)`; the
    ///   dense solve adds `dim·ε·‖A−B‖‖A+B‖`. Divided by `Ω + Ω_dense`.
    #[test]
    fn davidson_roots_equal_the_dense_roots() {
        for (xc, spin) in SPIN_CASES {
            let c = water("cc-pvdz", xc);
            let d = densify_with(&c, xc, spin, None);
            let dim = d.a.nrows() as f64;
            let eps = f64::EPSILON;
            // TDA.
            let dense = run_with(&c, xc, spin, TddftMethod::Tda, TddftSolver::Dense);
            let dav = run_with(&c, xc, spin, TddftMethod::Tda, TddftSolver::Davidson);
            assert_eq!(dav.solver, TddftSolver::Davidson);
            assert!(dav.iterations > 0);
            let (w_all, _) = solve_tda(&d.a).unwrap();
            let e_a = frobenius(&(&d.a_mf - &d.a));
            let floor = dim * eps * spectral_norm(&d.a);
            for k in 0..5 {
                let r = dav.residuals[k];
                assert!(r <= TddftConfig::default().davidson.conv_tol);
                let bar = r * r / gap(&w_all, k) + e_a + floor;
                let de = (dav.excitation_energies[k] - dense.excitation_energies[k]).abs();
                eprintln!("{xc:?} {spin:?} TDA root {k}: |dw| {de:.2e} (bar {bar:.2e}, r {r:.1e})");
                assert!(de <= bar, "{xc:?} TDA root {k}: |dw| {de:e} > bar {bar:e}");
            }
            // Casida.
            let dense = run_with(&c, xc, spin, TddftMethod::Casida, TddftSolver::Dense);
            let dav = run_with(&c, xc, spin, TddftMethod::Casida, TddftSolver::Davidson);
            let apb = &d.a + &d.b;
            let amb = &d.a - &d.b;
            let (lam, _) = amb.eigh(UPLO::Lower).unwrap();
            let (lmin, lmax) = (lam[0], lam[lam.len() - 1]);
            let cond = (lmax / lmin).sqrt();
            let e_p = frobenius(&(&d.p_mf - &apb));
            let e_m = frobenius(&(&d.m_mf - &amb));
            let (n_p, n_m) = (spectral_norm(&apb), lmax);
            let (lam_p, _) = apb.eigh(UPLO::Lower).unwrap();
            let pert = cond * (e_m * n_p + n_m * e_p + e_m * e_p);
            let floor = dim * eps * n_m * n_p;
            for k in 0..5 {
                let r = dav.residuals[k];
                let (om, om_d) = (dav.excitation_energies[k], dense.excitation_energies[k]);
                let xpy_norm = (om / lam_p[0]).sqrt();
                let solve = 2f64.sqrt() * r * (om + n_p) * cond * xpy_norm;
                let bar = (pert + solve + floor) / (om + om_d);
                let de = (om - om_d).abs();
                eprintln!(
                    "{xc:?} {spin:?} Casida root {k}: |dW| {de:.2e} (bar {bar:.2e}, r {r:.1e})"
                );
                assert!(
                    de <= bar,
                    "{xc:?} Casida root {k}: |dW| {de:e} > bar {bar:e}"
                );
            }
        }
    }

    /// Water in `basis_name` (STO-3G: 7 functions, 6-31G: 13), with its
    /// converged RHF, for the reference-check tests of the `*_on` entries.
    fn reference_check_water(
        basis_name: &str,
    ) -> (ferric_scf::PreparedSystem, ferric_scf::ScfResult) {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled(basis_name).unwrap();
        let sys = ferric_scf::PreparedSystem::new(mol, &bs).unwrap();
        let rhf = sys
            .solve_rhf(&ferric_scf::rhf::RhfConfig::default())
            .unwrap();
        (sys, rhf)
    }

    fn assert_reference_refused<T>(who: &str, r: Result<T, ferric_core::FerricError>) {
        let msg = r.map(|_| ()).unwrap_err().to_string();
        assert!(
            msg.contains("does not belong to this system"),
            "{who}: {msg}"
        );
    }

    #[test]
    fn the_on_entry_refuses_a_reference_of_another_system() {
        let (small, _) = reference_check_water("sto-3g");
        let (_large, rhf_large) = reference_check_water("6-31g");
        let aux = small
            .prepare_aux(&ferric_core::basis::bundled("cc-pvdz-ri").unwrap())
            .unwrap();
        assert_reference_refused(
            "run_tddft_on",
            run_tddft_on(&aux, &rhf_large, &TddftConfig::default()),
        );
    }
}
