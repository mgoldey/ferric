//! Density-fitted Coulomb matrix builder (RI-J).
//!
//! Replaces the O(N^4) direct ERI Coulomb build with O(N^2 · naux) GEMMs using
//! a 3-center auxiliary expansion:
//!
//!   J_{μν} = Σ_{P,Q} (μν|P) (P|Q)^{-1} (Q|λσ) D_{λσ}
//!          = Σ_P (μν|P) c_P,    c_P = Σ_Q (P|Q)^{-1} d_Q,    d_Q = Σ_{λσ} (Q|λσ) D_{λσ}
//!
//! The 3-center tensor B_{P,μν} = (P|μν) and the Cholesky factor of the Coulomb
//! metric V = L Lᵀ are precomputed once at construction; each build solves
//! V c = d against L (no explicit inverse is formed). Unlike DF-K's rank-2-per-P contraction,
//! DF-J's two passes are rank-1-per-P (a GEMV against the flattened density /
//! flattened accumulator): each block's GEMV already runs the full block width
//! `b` as its contraction/output dimension in one BLAS-adjacent call, so there
//! is no per-P GEMM stack to collapse into a wider GEMM. The idiom adopted from
//! DF-K (`df_k.rs::build`) here is about *parallelism and determinism*, not
//! GEMM shape:
//!
//!   Pass 1: d_P = Σ_μν B\[P,μν\] D\[μν\]. Each block is split into rayon-parallel
//!   aux-chunks; every chunk writes its GEMV result into a *disjoint* slice of
//!   `d_p` (indexed by aux row), so this pass needs no reduction at all — the
//!   result is bit-identical and thread-count independent by construction
//!   (disjoint writes, not summed partials).
//!
//!   Pass 2: J\[μν\] = Σ_P B\[P,μν\] c_P is a true reduction (every P contributes
//!   to the same μν output), so it uses
//!   `crate::reduce::grouped_deterministic_fold_columns`, which has the bits of the
//!   serial accumulator DF-K uses, over the same rayon aux-chunks.
//!
//! Block streaming (and its disk IO on the spill path) stays sequential in
//! `for_each_block`, exactly as DF-K; only the in-memory contraction of the
//! current block fans out over chunks.
//!
//! # f32 tensor storage (`[scf] ri_j_precision = "f32"`, opt-in)
//!
//! The RI-J raw tensor is f64 unless f32 is named
//! ([`RiJPrecision`]: `RhfConfig::ri_j_precision`,
//! CLI `[scf] ri_j_precision`, Python `ri_j_precision=`, or `dfj-f32` in
//! `[precision] mixed_kernels`). No task, functional, system size, memory
//! budget or device changes that. The f32 tier
//! (`ferric_integrals::three_index_source::f32_store`) holds the packed
//! triangle, or the Schwarz pair-screened columns when the screen drops pairs,
//! at 4 bytes per element, half the f64 tier; a tensor memory does not hold is
//! read from any other tier through the same rounding. Both passes multiply the f32
//! entries by the f64 vectors `w`, `c` and accumulate in f64; `w`, `d_P`, `c`,
//! the metric solve and `J` are never rounded. The device RI-J is not used for
//! such a tensor (it would need the f64 one), and the build is not behind the
//! SCF precision ladder (`crate::jk_ladder`): there is no f64 copy to fall back
//! to, so EVERY build is f32-stored. The kernel's provenance name is
//! `dfj-f32`.
//!
//! Per-build contract, elementwise (Higham, ASNA 2nd ed., §2.2, §3.1, §3.5;
//! u32 = 2⁻²⁴, u64 = 2⁻⁵³, γ_k(u) = ku/(1−ku), η = 2⁻¹⁵⁰ the f32 underflow
//! error). Each stored `B̂ = B(1+δ) + ε`, `|δ| ≤ u32`, `|ε| ≤ η`; the f64 sums of
//! `k` products `f64(B̂)·x` (exact upcast, one rounding per product and per
//! addition, ANY order) err by at most `γ_k(u64)·Σ|B̂||x|`, and
//! `Σ|B̂||x| ≤ (1+u32)Σ|B||x| + ηΣ|x|`. So, for whatever vector a pass is given,
//!
//!   pass 1: `|d̂_P − (Bw)_P| ≤ ε_d·(|B||w|)_P + (1+γ)·η·Σ|w|`,
//!           `ε_d = u32 + γ_cols(u64)(1+u32)`             ([`dfj_f32_d_error_factor`])
//!   pass 2: `|Ĵ_k − (Bᵀc)_k| ≤ ε_J·(|B|ᵀ|c|)_k + (1+γ)·η·Σ|c|`,
//!           `ε_J = u32 + γ_band(u64)(1+u32)`             ([`dfj_f32_j_error_factor`])
//!
//! `cols` = stored columns (n(n+1)/2 or the kept pairs), `band` = aux rows of
//! this rank. These are the factors of the device kernel `dfj-pack`
//! (`df_j_gpu::d_error_factor_mixed`/`j_error_factor_mixed`, the same f32-matrix
//! f64-vector GEMV model); only the summation order differs. End to end the
//! metric couples the passes: `ĉ − c = V⁻¹(d̂ − d)` carries ‖V⁻¹‖ (the Fock
//! matrix does), so `|Ĵ_k − J_k| ≤ ε_J(|B|ᵀ|ĉ|)_k + (|B|ᵀ|ĉ − c|)_k + …`.
//!
//! Energy, per build, first order: `E_J = ½ d̂ᵀV⁻¹d̂` with `d̂ = d + δB w`
//! EXACTLY (both passes read the same `B̂`), so
//! `Ê_J − E_J = cᵀ δB w + ½ δdᵀV⁻¹δd`; the first term is
//! `≤ ε_EJ·S_J`, `S_J = |c|ᵀ|B||w|`, `ε_EJ = u32 + γ_cols(u64) + γ_naux(u64)`
//! ([`dfj_f32_energy_error_factor`], the `jk_ladder` budget's ε_EJ); the second
//! is ≥ 0 and carries 1/λ_min(V), so `ε_EJ·S_J` is a first-order ESTIMATE.
//!
//! Converged energy. With no f64 copy the SCF converges to the stationary
//! point `D'` of `E'`, the energy functional with the rounded-`B̂` Coulomb
//! operator (still symmetric positive semidefinite: `E'_J = ½|L⁻¹B̂w|²`). With
//! `D*` the f64 SCF's minimum and both runs at their minima,
//!
//!   `L := E'_J(D') − E_J(D') ≤ E'(D') − E(D*) ≤ E'_J(D*) − E_J(D*) =: U`,
//!
//! (`E'(D') ≤ E'(D*)`, `E(D*) ≤ E(D')`, and `E' − E = E'_J − E_J` at any D):
//! the f32 SCF's energy error is FIRST order, `|U|, |L| ≲ ε_EJ·S_J` (measured
//! µEh-scale, the `dfj-pack` no-exit mutant's 1.2-5.1 µEh), and `U − L` is
//! second order. There is no f64 exit: the SCF never recomputes the stored
//! columns in f64, so the reported SCF energy of an f32-stored RI-J run is the
//! f32 functional's, first order in δB, inside `[L, U]`
//! (`tests/dfj_f32_storage.rs` checks the window).

mod many;

use crate::fock::JBuilder;
use ferric_core::gpu::mixed_host::{gamma, U32, U64};
use ferric_core::gpu::stats::{note_kernel_mixed, note_mixed_fallback, MixedFallback};
use ferric_core::gpu::{DeviceSite, MixedKernel};
use ferric_core::parallel::ParallelContext;
use ferric_core::timing::Stage;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::packed_len;
use ferric_integrals::three_index_source::pair_screen::aux_schwarz_max;
use ferric_integrals::three_index_source::{
    jk_storage, F32Declined, F32Rounding, JkPlacement, JkStorage, PairScreen, ThreeIndexSource,
};
use ferric_integrals::threeindex::coulomb_metric_2c;
use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_linalg::cholesky::{CholeskyFactorized, FactorizeC, SolveC};
use ndarray_linalg::UPLO;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering};

/// DF-J Coulomb builder. Uses a budget-bounded ThreeIndexSource for raw (P|μν).
///
/// ## MPI aux-band striping
/// Under MPI (`new_banded` with a multi-rank [`ParallelContext`]), each rank
/// builds and holds ONLY its own contiguous aux band `[band_p0, band_p1)` of the
/// raw (P|μν) tensor — so the resident B footprint scales with rank count, not
/// just the FLOPs. DF-J's two passes bracket a global coupling (`c_P = V^{-1}
/// d_P` mixes all P), so `build` does TWO all_reduces:
///   1. after Pass 1, sum the per-rank partial `d_P` vectors → the full `d_P`
///      (a naux-vector, cheap) so every rank can apply the full V^{-1};
///   2. after Pass 2, sum the per-rank partial J matrices → the full J.
/// With one rank (or the `mpi` feature off) the band is `0..naux` and both
/// reductions are skipped, so behavior is byte-identical to the serial path.
pub struct DfJ<'a> {
    /// Budget-bounded raw 3-index source (in-core or disk-spill) — holds only
    /// this rank's aux band `[band_p0, band_p1)`.
    source: ThreeIndexSource,
    /// Function pairs `(μ, ν <= μ)` the pair screen drops and `source` still
    /// holds: their weights and their J are zero ([`Self::screen_pairs`]), so
    /// J is the pair-screened tensor's wherever the integrals are kept.
    dropped: Vec<(u32, u32)>,
    /// `max_P √(P|P)` of the metric, the pair screen's auxiliary factor.
    q_aux_max: f64,
    /// Cholesky factor of the (naux, naux) Coulomb metric V. FULL (all ranks
    /// hold it — it is small, O(naux²), and the V^{-1} d_P solve couples all P).
    ///
    /// NOT an explicit inverse. JK-fit metrics are ill-conditioned (MEASURED
    /// cond(V) = 7.1e8 for benzene/def2-universal-jkfit), and the old
    /// `v.inv()` (LU + dgetri) followed by a GEMV has a forward error of
    /// ~eps·cond that is NOT a smooth function of the density: with D fixed
    /// to 1e-9 it made J jitter by ~8e-7 and the SCF energy by ~1e-5 Ha on
    /// benzene/STO-3G (HF and KS alike), floored the DIIS commutator at ~1e-7,
    /// and let ANY bit-level perturbation (a 1e-9 Å rigid translation, a
    /// reordered V_xc sum) move a "converged" energy by 1e-6..1e-4 Ha. A
    /// backward-stable Cholesky solve makes E_J = ½ dᵀV⁻¹d smooth to ~1e-13
    /// (see `df_j_energy_is_smooth_in_the_density`).
    v_chol: CholeskyFactorized<OwnedRepr<f64>>,
    /// Parallel context for the cross-rank reductions. `None` → serial / non-MPI
    /// (no reduction, full band).
    #[allow(dead_code)]
    ctx: Option<&'a ParallelContext>,
    /// The memory budget this source was built under — also caps the pass-2
    /// reduction band scratch via `resolve_band_bytes`.
    budget_bytes: usize,
    /// Device-resident copy state (feature `gpu`); `Untried` until the first
    /// build asks for it. See `crate::df_j_gpu`.
    #[cfg(feature = "gpu")]
    device: crate::df_j_gpu::DeviceSlot,
    /// Device bytes the same SCF's DF-K will want (0 = none): the J upload leaves
    /// that much of the pool free, so the larger K tensor is not locked out by
    /// the J build that runs first each iteration.
    #[cfg(feature = "gpu")]
    k_reserve_bytes: usize,
    /// The SCF site the device build is gated on ([`DfJ::route_device_by`]);
    /// `None` for a builder outside an SCF (response and gradient J), which
    /// has no J || XC overlap.
    #[cfg(feature = "gpu")]
    device_site: Option<DeviceSite>,
}

seam_flag!(
    /// Test seam (`test-seams` feature, mutation): the f32 tier rounds the
    /// integrals toward zero instead of to nearest.
    TRUNCATE_DFJ_F32,
    truncate_dfj_f32
);
seam_flag!(
    /// Test seam (`test-seams` feature, mutation): both f32-tier passes
    /// accumulate in f32 instead of f64.
    ACCUMULATE_DFJ_F32_IN_F32,
    accumulate_dfj_f32_in_f32
);

/// How the SCF's RI-J raw 3-index tensor is stored: `[scf] ri_j_precision`
/// (CLI), `ri_j_precision=` (Python), `RhfConfig::ri_j_precision` (library).
///
/// Only the STORAGE of the tensor changes: both passes accumulate in f64
/// against f64 vectors, and `d_P`, the metric solve and `J` stay f64 (module
/// docs, "f32 tensor storage"). The SCF's gradient, Hessian, optimize and
/// frequency paths follow the precision the SCF actually used
/// ([`crate::result::DfJkRoute::ri_j_precision`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RiJPrecision {
    /// One round-to-nearest f32 per stored integral, only when named: half the
    /// resident tensor (measured error: `site/src/reference/scf-options.md`).
    F32,
    /// The f64 tensor (the default).
    F64,
}

impl RiJPrecision {
    /// The default for an unset precision: every task, functional, system
    /// size, memory budget and device.
    pub const DEFAULT: Self = Self::F64;

    /// Strict parse of the TOML / Python spelling: `"f32"` or `"f64"`.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            other => Err(FerricError::General(format!(
                "unknown ri_j_precision {other:?} (expected \"f32\" or \"f64\")"
            ))),
        }
    }

    /// The TOML / Python spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// The precision an SCF requests for `requested` on `site`
    /// ([`resolve_ri_j_precision`]).
    pub fn resolve(requested: Option<Self>, site: DeviceSite) -> Self {
        resolve_ri_j_precision(requested, site).precision
    }
}

/// What the SCF's energy is used for (`RhfConfig::ri_j_task`): a label the run
/// log and the checkpoint carry. It does not choose the RI-J precision, which
/// is f64 for both unless f32 is named ([`resolve_ri_j_precision`]).
///
/// An f32 tensor named for a geometry task is honoured, but its energy surface
/// is jagged, because every stored integral is rounded anew when an atom
/// moves: MEASURED on sulfamethoxazole PBE/def2-SVP, an FD gradient (step 2e-3
/// Bohr) misses the analytic one by 2.1e-4 Ha/Bohr under f32 against 9.5e-7
/// under f64, and the ~9e-7 Ha jitter between nearby geometries is the size of
/// the optimizer's default `e_conv` (1e-6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RiJTask {
    /// Single-point energy (and anything computed at one geometry: SCF,
    /// properties, TDDFT, GW, MP2, a single gradient).
    #[default]
    Energy,
    /// Geometry and frequency tasks: optimization, harmonic frequencies,
    /// saddle search, IRC.
    Geometry,
}

impl RiJTask {
    /// The task spelling used in run logs and certificates.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Geometry => "geometry",
        }
    }
}

/// Why [`resolve_ri_j_precision`] chose its precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RiJPrecisionSource {
    /// The caller set `ri_j_precision`; it always wins.
    Explicit,
    /// `ri_j_precision` unset, `dfj-f32` named in `[precision] mixed_kernels`.
    MixedKernels,
    /// Nothing named: [`RiJPrecision::DEFAULT`] (f64).
    Default,
}

impl RiJPrecisionSource {
    /// Spelling used in the run log (`precision_source`) and certificate.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::MixedKernels => "mixed_kernels",
            Self::Default => "default",
        }
    }
}

/// A requested RI-J storage precision and why it was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedRiJPrecision {
    /// The precision the RI-J tensor is requested at (an f32 request may
    /// still fall back to f64 when the f32 tier declines; the builder's
    /// [`RiJ::precision`](crate::split_rij::RiJ::precision) says what ran).
    pub precision: RiJPrecision,
    /// Why.
    pub source: RiJPrecisionSource,
    /// The site it was resolved on. The RI-J build asks the device gate with
    /// it: its f64 tier, whether to keep every pair for the device upload,
    /// and the device build itself ([`DeviceSite::with_f64_tensor`]).
    pub site: DeviceSite,
}

/// The RI-J device site of an SCF on `nbf` basis functions: `xc` is `None`
/// for Hartree-Fock, else the functional's exchange mix
/// ([`DeviceSite::scf`]).
pub fn ri_j_site(nbf: usize, xc: Option<ferric_dft::xc_trait::KMix>) -> DeviceSite {
    DeviceSite::scf(
        nbf,
        xc.map(|k| ferric_core::gpu::ExactExchange {
            coefficient: k.sr,
            omega: k.omega,
        }),
    )
}

/// [`ri_j_site`] from a functional name (`None` for Hartree-Fock), for
/// callers that hold the configuration rather than the built functional. A
/// name that does not resolve counts as exact exchange, as the SCF would
/// refuse it.
pub fn ri_j_site_for_functional(nbf: usize, xc: Option<&str>) -> DeviceSite {
    ri_j_site(
        nbf,
        xc.map(|name| {
            ferric_dft::libxc::xc_def_from_name(name)
                .map(|d| ferric_dft::libxc::k_mix_from_xc_def(&d))
                .unwrap_or_default()
        }),
    )
}

/// THE resolution rule for an unset or set `ri_j_precision`, used by every
/// SCF (RHF/UHF/ROHF and their KS forms), decided BEFORE the RI-JK tensor
/// layout (`fock_assembly::build_df_jk`), which honours it on every route and
/// rank count:
///
/// 1. an explicit value always wins;
/// 2. unset with `dfj-f32` named in `[precision] mixed_kernels` is f32;
/// 3. otherwise [`RiJPrecision::DEFAULT`] (f64).
///
/// Nothing else enters: not the task, the functional, the system size, the
/// memory or the device. `site` is only carried along for the device gate.
pub fn resolve_ri_j_precision(
    explicit: Option<RiJPrecision>,
    site: DeviceSite,
) -> ResolvedRiJPrecision {
    let (precision, source) = match explicit {
        Some(p) => (p, RiJPrecisionSource::Explicit),
        None if ferric_core::gpu::mixed_kernel_named(MixedKernel::DfjF32) => {
            (RiJPrecision::F32, RiJPrecisionSource::MixedKernels)
        }
        None => (RiJPrecision::DEFAULT, RiJPrecisionSource::Default),
    };
    ResolvedRiJPrecision {
        precision,
        source,
        site,
    }
}

impl std::fmt::Display for RiJPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

const F32_UNSET: u8 = u8::MAX;
static DFJ_F32_OVERRIDE: AtomicU8 = AtomicU8::new(F32_UNSET);

/// Force the f32/f64 decision of every DfJ built from now on (`Some(true)`
/// f32, `Some(false)` f64), whatever precision its caller passes, or return
/// to the caller's precision (`None`). Test hook: process-wide, so tests that
/// use it serialise.
#[doc(hidden)]
pub fn set_dfj_f32_for_test(on: Option<bool>) {
    let v = match on {
        None => F32_UNSET,
        Some(false) => 0,
        Some(true) => 1,
    };
    DFJ_F32_OVERRIDE.store(v, Ordering::SeqCst);
}

/// Is f32 storage wanted for a builder asked for `precision`? The test hook
/// [`set_dfj_f32_for_test`] overrides it.
pub fn dfj_f32_wanted(precision: RiJPrecision) -> bool {
    match DFJ_F32_OVERRIDE.load(Ordering::SeqCst) {
        0 => false,
        1 => true,
        _ => precision == RiJPrecision::F32,
    }
}

fn f32_rounding() -> F32Rounding {
    if truncate_dfj_f32() {
        F32Rounding::TowardZero
    } else {
        F32Rounding::Nearest
    }
}

thread_local! {
    /// Fault injection ([`fail_ri_j_set_up_for_test`]): the next RI-J
    /// construction on this thread fails.
    static FAIL_SET_UP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Make every RI-J construction on THIS thread fail (a rank-local set-up
/// error, as a metric that will not factor) until the guard drops. Test hook
/// for the MPI tests that check a failing rank fails every rank.
#[doc(hidden)]
pub fn fail_ri_j_set_up_for_test() -> FailSetUpGuard {
    FAIL_SET_UP.with(|c| c.set(true));
    FailSetUpGuard(())
}

/// Clears [`fail_ri_j_set_up_for_test`] on drop.
#[doc(hidden)]
pub struct FailSetUpGuard(());

impl Drop for FailSetUpGuard {
    fn drop(&mut self) {
        FAIL_SET_UP.with(|c| c.set(false));
    }
}

/// An f32 request that could not be honoured: say so once per builder and
/// count it in the precision provenance (`f32_range` for a value beyond the
/// f32 range, `cpu_f64` otherwise).
///
/// Not for a tensor that only does not fit: its values are still the f32 ones
/// ([`note_f32_streamed`]).
fn note_f32_declined(why: &F32Declined) {
    eprintln!(
        "[ferric] RI-J: ri_j_precision = \"f32\" but the tensor stays f64 \
         ({why})"
    );
    // The run log's `ri_j_tensor` record names the requested and the stored
    // precision; this one says why they differ.
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "ri_j_f32_declined",
            serde_json::json!({ "reason": why.to_string() }),
        );
    }
    let reason = match why {
        F32Declined::OutOfRange { .. } | F32Declined::OtherRankOutOfRange => {
            MixedFallback::F32Range
        }
        _ => MixedFallback::CpuF64,
    };
    note_mixed_fallback(MixedKernel::DfjF32, reason);
}

/// The f32 tensor is not held (`why`): say once per builder that its values are
/// read through the rounding from `source` instead, which costs time each
/// iteration and changes no digit.
fn note_f32_streamed(why: &F32Declined, source: &ThreeIndexSource) {
    let from = if source.is_resident() {
        "the f64 tensor in memory"
    } else {
        "an f64 tensor on disk or recomputed"
    };
    eprintln!(
        "[ferric] RI-J: the f32 tensor is not held ({why}); the same f32 values are read from \
         {from} in every J build. The energy does not depend on this"
    );
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "ri_j_f32_streamed",
            serde_json::json!({ "reason": why.to_string(), "resident": source.is_resident() }),
        );
    }
}

/// ε of pass 1 on the f32 tensor: `|d̂_P − (Bw)_P| ≤ ε·(|B||w|)_P` (plus the
/// underflow term, module docs), `ε = u32 + γ_cols(u64)(1+u32)`.
pub fn dfj_f32_d_error_factor(cols: usize) -> f64 {
    U32 + gamma(cols, U64) * (1.0 + U32)
}

/// ε of pass 2 on the f32 tensor: `|Ĵ_k − (Bᵀc)_k| ≤ ε·(|B|ᵀ|c|)_k` (plus the
/// underflow term), `ε = u32 + γ_band(u64)(1+u32)`.
pub fn dfj_f32_j_error_factor(band_naux: usize) -> f64 {
    U32 + gamma(band_naux, U64) * (1.0 + U32)
}

/// First-order ε of one build's Coulomb energy: `|Ê_J − E_J| ≲ ε·|c|ᵀ|B||w|`,
/// `ε = u32 + γ_cols(u64) + γ_naux(u64)` (module docs; an estimate, the
/// second-order term carries 1/λ_min(V)).
pub fn dfj_f32_energy_error_factor(cols: usize, naux: usize) -> f64 {
    U32 + gamma(cols, U64) + gamma(naux, U64)
}

/// `Σ_k f64(a_k)·x_k` with f64 products and sums: four interleaved partial
/// sums, then the tail, in a fixed order (deterministic, vectorisable).
fn dot_f32_f64(a: &[f32], x: &[f64]) -> f64 {
    if accumulate_dfj_f32_in_f32() {
        return dot_f32_acc_f32(a, x);
    }
    let n4 = a.len().min(x.len()) / 4 * 4;
    let mut s = [0.0f64; 4];
    for (ac, xc) in a[..n4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(x[..n4].as_chunks::<4>().0)
    {
        s[0] += f64::from(ac[0]) * xc[0];
        s[1] += f64::from(ac[1]) * xc[1];
        s[2] += f64::from(ac[2]) * xc[2];
        s[3] += f64::from(ac[3]) * xc[3];
    }
    let mut tail = 0.0f64;
    for (&b, &v) in a[n4..].iter().zip(&x[n4..]) {
        tail += f64::from(b) * v;
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + tail
}

/// The `ACCUMULATE_DFJ_F32_IN_F32` mutant of [`dot_f32_f64`].
fn dot_f32_acc_f32(a: &[f32], x: &[f64]) -> f64 {
    let mut s = 0.0f32;
    for (&b, &v) in a.iter().zip(x) {
        s += b * v as f32;
    }
    f64::from(s)
}

/// Columns per tile of the pass-2 row update (a 8 KiB slab of `y`, kept in L1
/// while the chunk's rows stream through it).
const F32_PASS2_TILE: usize = 1024;

/// `y = Σ_r f64(rows[r])·c[r]` over the `rows.len() / cols` rows of one aux
/// chunk, overwriting `y` (its old contents are not read). f64 products and
/// sums, rows in ascending order for every element.
fn f32_rows_t_dot(rows: &[f32], cols: usize, c: &[f64], y: &mut [f64]) {
    let nrows = c.len();
    if accumulate_dfj_f32_in_f32() {
        let mut t = vec![0.0f32; cols];
        for (r, &cp) in rows.chunks_exact(cols).zip(c) {
            for (t, &b) in t.iter_mut().zip(r) {
                *t += b * cp as f32;
            }
        }
        for (y, t) in y.iter_mut().zip(&t) {
            *y = f64::from(*t);
        }
        return;
    }
    let mut k0 = 0usize;
    while k0 < cols {
        let k1 = (k0 + F32_PASS2_TILE).min(cols);
        let yt = &mut y[k0..k1];
        if nrows == 0 {
            yt.fill(0.0);
        }
        for (r, &cp) in c.iter().enumerate() {
            let bt = &rows[r * cols + k0..r * cols + k1];
            if r == 0 {
                for (y, &b) in yt.iter_mut().zip(bt) {
                    *y = f64::from(b) * cp;
                }
            } else {
                for (y, &b) in yt.iter_mut().zip(bt) {
                    *y += f64::from(b) * cp;
                }
            }
        }
        k0 = k1;
    }
}

impl<'a> std::fmt::Debug for DfJ<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DfJ")
            .field("budget_bytes", &self.budget_bytes)
            .finish_non_exhaustive()
    }
}

impl<'a> DfJ<'a> {
    /// Build the DF-J cache from orbital and auxiliary bases (FULL aux range,
    /// serial / single-rank — byte-identical to the pre-MPI path).
    ///
    /// `budget_bytes` is the hard ceiling for the resident raw 3-index footprint.
    /// Pass `usize::MAX` for the old in-core behaviour.
    pub fn new(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        Self::new_banded(op, obs, dfbs, budget_bytes, None)
    }

    /// [`DfJ::new`] storing the tensor at `precision`: the response J builds of
    /// a Hessian or a CPKS solve use it so that they read the same rounded
    /// integrals as the SCF whose [`RiJPrecision`] they follow. f32 is the
    /// unscreened packed f32 tier (one rounding to nearest of each integral of
    /// the f64 packed tier); when it does not fit, the same values are rounded
    /// from the f64 tier as they are read. No f64 exit pass is enabled.
    pub fn new_with_precision(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        precision: RiJPrecision,
    ) -> Result<Self, FerricError> {
        Self::new_with_precision_on(None, op, obs, dfbs, budget_bytes, precision)
    }

    /// [`DfJ::new_with_precision`] whose f32 decision the ranks of `ctx`
    /// agree on (`None`: this rank's alone, exactly `new_with_precision`), and
    /// whose outcome they agree on after it (a rank that fails fails every rank).
    /// Every rank builds the whole tensor against its own budget. One that
    /// cannot hold the f32 tensor makes every rank read the rounded values from
    /// its f64 source; one that meets a value beyond the f32 range keeps every
    /// rank's f64. Either way a response J that the ranks combine
    /// reads one set of integrals. Collective over `ctx` when f32 is
    /// asked for: every rank calls it, at the same point.
    pub fn new_with_precision_on(
        ctx: Option<&ParallelContext>,
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        precision: RiJPrecision,
    ) -> Result<Self, FerricError> {
        if !dfj_f32_wanted(precision) {
            return Self::new(op, obs, dfbs, budget_bytes);
        }
        let naux = dfbs.nbasis();
        let built = ThreeIndexSource::build_ri_j_f32_voted(
            op,
            (obs, dfbs),
            budget_bytes,
            (0, naux),
            None,
            f32_rounding(),
            (jk_storage(), &crate::rank_agree::f32_vote(ctx)),
        );
        // The rank-local rest (the metric and its factor, or the f64 build)
        // is agreed: the caller's next collective (a CPHF J/K reduction)
        // must find every rank. A build that failed here has already cast
        // its vote (`voted`), so its error is not returned at once: it goes
        // into the agreement the other ranks reach after their fallback.
        let rest = match built {
            Err(e) => Err(e),
            Ok(Ok(source)) => coulomb_metric_2c(op, dfbs)
                .and_then(|v| Self::from_source_and_metric(source, v, budget_bytes, None)),
            Ok(Err(why)) if why.is_placement() => {
                ThreeIndexSource::build_band(op, obs, dfbs, budget_bytes, 0, naux).and_then(|s| {
                    note_f32_streamed(&why, &s);
                    let v = coulomb_metric_2c(op, dfbs)?;
                    let s = s.read_as_ri_j_f32(None, f32_rounding());
                    Self::from_source_and_metric(s, v, budget_bytes, None)
                })
            }
            Ok(Err(why)) => {
                note_f32_declined(&why);
                Self::new(op, obs, dfbs, budget_bytes)
            }
        };
        crate::rank_agree::agree_on(ctx, rest, "RI-J response set-up")
    }

    /// The precision of the integrals this builder reads.
    pub fn precision(&self) -> RiJPrecision {
        if self.source.is_ri_j_f32() {
            RiJPrecision::F32
        } else {
            RiJPrecision::F64
        }
    }

    /// Build the DF-J cache, striping the aux band across the MPI ranks of `ctx`.
    /// When `ctx` is `None` or `ctx.size == 1`, this is exactly [`DfJ::new`]
    /// (full band, no reduction). Otherwise this rank builds/holds only its band
    /// `ctx.aux_band(naux)`, and `build` all_reduces the intermediates + result.
    pub fn new_banded(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        ctx: Option<&'a ParallelContext>,
    ) -> Result<Self, FerricError> {
        let naux = dfbs.nbasis();
        let (p0, p1) = match ctx {
            Some(c) => c.aux_band(naux),
            None => (0, naux),
        };
        let source = ThreeIndexSource::build_band(op, obs, dfbs, budget_bytes, p0, p1)?;
        // Always f64: `new`/`new_banded` serve the response and gradient J
        // builds, which `dfj-f32` does not cover (it is an SCF-path storage).
        let v = coulomb_metric_2c(op, dfbs)?;
        Self::from_source_and_metric(source, v, budget_bytes, ctx)
    }

    /// Same as [`DfJ::new_banded`] but places the raw tensor by the effective
    /// `[scf] jk_storage` policy (memory, disk spill or recompute), which
    /// needs the molecule to re-prepare the bases for the recompute backend.
    ///
    /// `pair_thresh > 0` keeps only the AO pairs whose rows can exceed it
    /// (Schwarz, see [`PairScreen`]); `<= 0` keeps every pair and is
    /// byte-identical to the unscreened build, as is a screen that would drop
    /// nothing (small molecules). J is the screened tensor's on every tier and
    /// on the device: the compressed tensor when it fits in core, else a tensor
    /// that holds every pair and leaves the dropped ones out of both passes. An
    /// operator without a Schwarz table keeps every pair.
    ///
    /// With `precision` f32 ([`dfj_f32_wanted`]) the tensor is built
    /// straight into the f32 tier (pair-screened when the screen drops pairs,
    /// else packed; the device path is then not used), sized at 4 bytes per element, and the f64 exit pass is
    /// enabled. When the f32 tensor does not fit, the f64 placement below is
    /// read through the same rounding and screen (the J of the f32 tensor, bit
    /// for bit). Under `jk_storage` `disk`/`direct` the request is reported
    /// (stderr and provenance fallback count) and the f64 values are used.
    ///
    /// `site` is the SCF's RI-J site ([`ResolvedRiJPrecision::site`]): the
    /// f64 tier stores every pair only when the device gate takes J on it, and
    /// the device build is gated on it ([`DfJ::route_device_by`]).
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_jk(
        op: Operator,
        mol: &ferric_core::mol::Molecule,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        ctx: Option<&'a ParallelContext>,
        pair_thresh: f64,
        precision: RiJPrecision,
        site: DeviceSite,
    ) -> Result<Self, FerricError> {
        let bases = (mol, obs, dfbs);
        let place = (budget_bytes, jk_storage());
        Self::new_for_jk_stored(op, bases, place, ctx, pair_thresh, precision, site)
    }

    /// [`DfJ::new_for_jk`] under the run's own storage policy: `place` is the
    /// budget and that policy.
    pub(crate) fn new_for_jk_stored(
        op: Operator,
        (mol, obs, dfbs): (&ferric_core::mol::Molecule, &PreparedBasis, &PreparedBasis),
        place: (usize, JkStorage),
        ctx: Option<&'a ParallelContext>,
        pair_thresh: f64,
        precision: RiJPrecision,
        site: DeviceSite,
    ) -> Result<Self, FerricError> {
        let budget_bytes = place.0;
        let naux = dfbs.nbasis();
        let band = match ctx {
            Some(c) => c.aux_band(naux),
            None => (0, naux),
        };
        // Agreed before the f32 vote below: a rank whose metric failed
        // returning here would meet the others' f32 vote with its caller's
        // set-up vote (one collective each, mis-paired). Every rank now
        // issues the same collectives whether its metric built or not.
        let stage = crate::rank_agree::stage::RI_J_METRIC;
        let v = crate::rank_agree::fault_point(stage).and_then(|()| coulomb_metric_2c(op, dfbs));
        let mut v = crate::rank_agree::agree_on(ctx, v, stage)?;
        if dfj_f32_wanted(precision) {
            let bases = (mol, obs, dfbs);
            match Self::try_new_f32(op, bases, place, band, ctx, pair_thresh, v)? {
                // The f32 tensor never goes to the device: no site to route by.
                Ok(me) => return Ok(me),
                Err(back) => v = back,
            }
        }
        let q_aux_max = aux_schwarz_max(&v);
        let screen = pair_screen_with(op, obs, q_aux_max, pair_thresh);
        // The device upload reads the full triangle.
        let device = device_may_take_j(site.with_f64_tensor());
        let stored = screen.clone().filter(|_| !device);
        let t = Stage::start("dfj:f64-tensor");
        let source = jk_source(op, (mol, obs, dfbs), place, band, stored)?;
        t.end();
        let mut me = Self::from_source_and_metric(source, v, budget_bytes, ctx)?;
        me.leave_out_dropped(screen.as_deref());
        me.route_device_by(site);
        Ok(me)
    }

    /// Does each of `rooms`, `(budget, pool_free)` bytes, hold the tensor of
    /// [`new_for_jk`](Self::new_for_jk) (single rank, full aux range) in any
    /// memory tier of the f64 tensor (pair-screened, packed or dense)? A
    /// `pool_free` of `usize::MAX`
    /// asks the budget alone. `screen` is what the pair screen needs
    /// (the threshold, the SCF's RI-J site and the operator's aux metric, as
    /// for `new_for_jk`), `None` for a tensor that keeps every pair.
    pub(crate) fn stored_fits<const N: usize>(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        rooms: [(usize, usize); N],
        screen: Option<(f64, DeviceSite, &Array2<f64>)>,
    ) -> [bool; N] {
        let (nao, rows) = (obs.nbasis(), dfbs.nbasis());
        let s = screen.and_then(|(t, site, v)| pair_screen_for(op, obs, v, t, site));
        rooms.map(|room| ThreeIndexSource::ri_j_fits(nao, rows, s.as_deref(), room))
    }

    /// The `dfj-f32` build of [`new_for_jk`](Self::new_for_jk): the tensor built
    /// straight into f32, or, where it does not fit, the f64 source read
    /// through the same rounding and screen. The metric is handed back
    /// (`Err`, counted, with a notice) when the values cannot be f32, so the caller
    /// builds the f64 tensor without recomputing or copying the metric.
    fn try_new_f32(
        op: Operator,
        (mol, obs, dfbs): (&ferric_core::mol::Molecule, &PreparedBasis, &PreparedBasis),
        (budget_bytes, policy): (usize, JkStorage),
        band: (usize, usize),
        ctx: Option<&'a ParallelContext>,
        pair_thresh: f64,
        v: Array2<f64>,
    ) -> Result<Result<Self, Array2<f64>>, FerricError> {
        let screen = pair_screen_with(op, obs, aux_schwarz_max(&v), pair_thresh);
        // Agreed over the ranks before anything is charged or built: with one
        // short rank every rank rounds its rows as it reads them.
        let t = Stage::start("dfj:f32-tensor");
        let built = ThreeIndexSource::build_ri_j_f32_voted(
            op,
            (obs, dfbs),
            budget_bytes,
            band,
            screen.clone(),
            f32_rounding(),
            (policy, &crate::rank_agree::f32_vote(ctx)),
        )?;
        t.end();
        match built {
            Ok(source) => Self::from_source_and_metric(source, v, budget_bytes, ctx).map(Ok),
            Err(why) if why.is_placement() => {
                let place = (budget_bytes, policy);
                let s = jk_source(op, (mol, obs, dfbs), place, band, screen.clone())?;
                note_f32_streamed(&why, &s);
                let s = s.read_as_ri_j_f32(screen, f32_rounding());
                Self::from_source_and_metric(s, v, budget_bytes, ctx).map(Ok)
            }
            Err(why) => {
                note_f32_declined(&why);
                Ok(Err(v))
            }
        }
    }

    /// Same as [`DfJ::new_banded`] but adopts an ALREADY-BUILT raw `(P|μν)`
    /// source instead of generating one.
    ///
    /// Exists so a DF-JK run generates the raw 3-index tensor ONCE. `DfJ` and
    /// `DfK` were otherwise independent and each called into
    /// `ThreeIndexSource`, computing the identical ~95.6M integrals twice
    /// (~600 ms per build at benzene/aug-cc-pVTZ). `DfK` only needs the raw
    /// tensor transiently (it keeps the V^{-1/2}-dressed copy), so the shared
    /// flow is: build raw once, dress DfK from `&mut raw`, then move raw here.
    ///
    /// `source` MUST cover exactly this rank's aux band, i.e. what
    /// `build_band(.., p0, p1)` would have produced — `build` reports GLOBAL aux
    /// indices and indexes the full-metric `c_P` with them, so a mismatched band would silently
    /// contract the wrong rows. Single-rank (`ctx` None or size 1) is the only
    /// case where DfJ's band and DfK's full range coincide; `build_df_jk` gates
    /// the sharing on exactly that.
    ///
    /// With `precision` f32 the adopted f64 tensor is converted to the f32
    /// tier (`ThreeIndexSource::into_ri_j_f32`) and dropped; where the f32
    /// tensor does not fit beside it, it is kept and read through the same
    /// rounding.
    pub fn from_source(
        source: ThreeIndexSource,
        op: Operator,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        ctx: Option<&'a ParallelContext>,
        precision: RiJPrecision,
    ) -> Result<Self, FerricError> {
        Self::from_source_beside(source, op, dfbs, (budget_bytes, 0), ctx, precision)
    }

    /// [`DfJ::from_source`] when the caller already holds `beside_bytes`
    /// (the dressed DF-K band of a shared RI-JK set-up): an f32 tensor is
    /// held only when it fits the budget left beside them.
    pub(crate) fn from_source_beside(
        source: ThreeIndexSource,
        op: Operator,
        dfbs: &PreparedBasis,
        (budget_bytes, beside_bytes): (usize, usize),
        ctx: Option<&'a ParallelContext>,
        precision: RiJPrecision,
    ) -> Result<Self, FerricError> {
        let source = if dfj_f32_wanted(precision) {
            // Agreed over the ranks (each holds one band of the tensor).
            let (s, declined) = source.into_ri_j_f32_beside_voted(
                (budget_bytes, beside_bytes),
                f32_rounding(),
                &crate::rank_agree::f32_vote(ctx),
            )?;
            match declined {
                Some(why) if why.is_placement() => {
                    note_f32_streamed(&why, &s);
                    s.read_as_ri_j_f32(None, f32_rounding())
                }
                Some(why) => {
                    note_f32_declined(&why);
                    s
                }
                None => s,
            }
        } else {
            source
        };
        let v = coulomb_metric_2c(op, dfbs)?;
        Self::from_source_and_metric(source, v, budget_bytes, ctx)
    }

    /// [`DfJ::from_source`] for a raw tensor NOT held in memory (spilled or
    /// recomputed, e.g. the dress-first raw of a shared RI-JK setup): its f32
    /// tier built by one streamed pass when `precision` asks for f32 and that
    /// tensor fits the budget left beside `beside_bytes` already held (the
    /// dressed DF-K band) and the pool. Otherwise `source` is handed back
    /// unchanged (`Ok(Err(source))`) and nothing is reported: the caller then
    /// hands it to [`DfJ::from_source`], which reads it through the rounding.
    ///
    /// The values are those of [`DfJ::from_source`] on a resident tensor (the
    /// rounding of the same integrals), so J is too.
    ///
    /// Single rank only (the shared aux-major raw tensor is): whether the raw
    /// tensor is resident is this rank's pool's answer, so it takes no vote.
    pub(crate) fn from_streamed_source_f32(
        source: ThreeIndexSource,
        op: Operator,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        beside_bytes: usize,
        ctx: Option<&'a ParallelContext>,
        precision: RiJPrecision,
    ) -> Result<Result<Self, ThreeIndexSource>, FerricError> {
        if source.is_resident() || !dfj_f32_wanted(precision) {
            return Ok(Err(source));
        }
        // The fit is checked against what is left beside the resident band:
        // without a global pool nothing else would stop both being held over
        // budget. The constructed DfJ keeps the full budget for its own blocking.
        let (source, declined) =
            source.into_ri_j_f32_beside((budget_bytes, beside_bytes), f32_rounding())?;
        if declined.is_some() {
            return Ok(Err(source));
        }
        let v = coulomb_metric_2c(op, dfbs)?;
        Self::from_source_and_metric(source, v, budget_bytes, ctx).map(Ok)
    }

    /// [`DfJ::from_source`] with the `(naux, naux)` metric `v` already built.
    fn from_source_and_metric(
        source: ThreeIndexSource,
        v: Array2<f64>,
        budget_bytes: usize,
        ctx: Option<&'a ParallelContext>,
    ) -> Result<Self, FerricError> {
        // Cholesky (dpotrf), NOT the LU inverse this used to form: see the
        // `v_chol` field doc for why an explicit inverse is numerically wrong
        // here. (The old LU path's "dgetrf_parallel crash" at >1 BLAS thread
        // was a 2 MiB thread stack, not LU itself; `init_threading` now gives
        // every thread enough stack — see ferric_core::blas_threads.) A metric
        // that is not numerically positive definite is a hard error, never a
        // silently garbage inverse.
        if FAIL_SET_UP.with(std::cell::Cell::get) {
            return Err(FerricError::General(
                "RI-J set-up: injected failure (fail_ri_j_set_up_for_test)".into(),
            ));
        }
        let q_aux_max = aux_schwarz_max(&v);
        let t = Stage::start("dfj:metric-cholesky");
        let v_chol = v.factorizec(UPLO::Lower).map_err(|e| {
            FerricError::Lapack(format!(
                "Cholesky of the DF-J Coulomb metric failed (V is not numerically \
                 positive definite: the auxiliary basis is linearly dependent): {e}"
            ))
        })?;
        t.end();
        // An unpacked in-core tensor is packed here, once: every f64 tier then
        // contracts the same packed rows in the same chunks, so J has the same
        // bits wherever the tensor fits, over half the columns.
        let source = source.into_packed(budget_bytes)?;
        // Store ctx only when it actually implies a reduction (>1 rank); a size-1
        // ctx behaves exactly like None (full band, no all_reduce).
        let ctx = ctx.filter(|c| c.size > 1);
        Ok(DfJ {
            source,
            dropped: Vec::new(),
            q_aux_max,
            v_chol,
            ctx,
            budget_bytes,
            #[cfg(feature = "gpu")]
            device: crate::df_j_gpu::DeviceSlot::default(),
            #[cfg(feature = "gpu")]
            k_reserve_bytes: 0,
            #[cfg(feature = "gpu")]
            device_site: None,
        })
    }

    /// Keep only the pairs of the shell-pair screen of [`Self::new_for_jk`] at
    /// `pair_thresh`, for a tensor built elsewhere (the raw tensor shared with
    /// DF-K, which holds every pair): J is then the screened tensor's.
    pub(crate) fn screen_pairs(&mut self, op: Operator, obs: &PreparedBasis, pair_thresh: f64) {
        let screen = pair_screen_with(op, obs, self.q_aux_max, pair_thresh);
        self.leave_out_dropped(screen.as_deref());
    }

    /// Leave the pairs `screen` drops out of both passes, unless the tensor
    /// already holds the kept ones only.
    fn leave_out_dropped(&mut self, screen: Option<&PairScreen>) {
        let held = self.source.pair_screened().is_some() || self.source.ri_j_f32_screen().is_some();
        self.dropped = match screen {
            Some(s) if !held => s.dropped_cols(),
            _ => Vec::new(),
        };
    }

    /// Gate the device build on `site` (the SCF's, from
    /// [`ResolvedRiJPrecision::site`]) instead of a site with no J || XC
    /// overlap. A no-op without the `gpu` feature.
    pub fn route_device_by(&mut self, site: DeviceSite) {
        #[cfg(feature = "gpu")]
        {
            self.device_site = Some(site);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = site;
    }

    /// Would the next [`JBuilder::build`] try the device? `false` without the
    /// `gpu` feature.
    fn device_wants_j(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            crate::df_j_gpu::wants_j(&self.device, self.j_site())
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// The site the device gate is asked with: the SCF's, else this tensor's.
    #[cfg(feature = "gpu")]
    fn j_site(&self) -> DeviceSite {
        self.device_site
            .unwrap_or_else(|| DeviceSite::f64_tensor(self.source.nao()))
    }

    /// Leave `bytes` of the device pool free when the RI-J tensor is uploaded
    /// (the DF-K footprint of the same SCF, see
    /// [`DfK::device_footprint_bytes`](crate::df_k::DfK::device_footprint_bytes)).
    /// If J and K together do not fit, J stays on the CPU and K gets the card.
    #[cfg(feature = "gpu")]
    pub fn reserve_device_for_k(&mut self, bytes: usize) {
        self.k_reserve_bytes = bytes;
    }

    /// The raw packed band as `(naux, n(n+1)/2)`; `None` unless the packed
    /// in-core tier. Test hook.
    #[cfg(feature = "gpu")]
    #[doc(hidden)]
    pub fn packed_incore_for_test(&self) -> Option<ndarray::ArrayView2<'_, f64>> {
        self.source.packed_flat()
    }

    /// `V⁻¹ d` through the stored Cholesky factor (the solve `build` uses). Test hook.
    #[doc(hidden)]
    pub fn solve_metric_for_test(&self, d_p: &Array1<f64>) -> Result<Array1<f64>, FerricError> {
        self.solve_metric(d_p)
    }

    /// Does this builder currently hold its raw tensor on the device? Test hook.
    #[cfg(feature = "gpu")]
    #[doc(hidden)]
    pub fn device_resident_for_test(&self) -> bool {
        matches!(self.device, crate::df_j_gpu::DeviceSlot::Ready(_))
    }
}

impl DfJ<'_> {
    /// `c = V^{-1} d` by a backward-stable Cholesky solve against the stored
    /// factor (see the `v_chol` field doc).
    fn solve_metric(&self, d_p: &Array1<f64>) -> Result<Array1<f64>, FerricError> {
        self.v_chol
            .solvec(d_p)
            .map_err(|e| FerricError::Lapack(format!("DF-J metric solve failed: {e}")))
    }
}

/// The f64 raw tensor `new_for_jk` holds: the pair-screened in-core tier when
/// `screen` drops pairs and the compressed band fits, otherwise the full
/// tensor under the storage policy `policy`.
fn jk_source(
    op: Operator,
    (mol, obs, dfbs): (&ferric_core::mol::Molecule, &PreparedBasis, &PreparedBasis),
    (budget_bytes, policy): (usize, JkStorage),
    band: (usize, usize),
    screen: Option<std::sync::Arc<PairScreen>>,
) -> Result<ThreeIndexSource, FerricError> {
    if let Some(screen) = screen {
        let built = ThreeIndexSource::build_pair_screened_for_jk(
            op,
            obs,
            dfbs,
            budget_bytes,
            band,
            screen,
            policy,
        )?;
        if let Some(source) = built {
            return Ok(source);
        }
    }
    let place = JkPlacement {
        policy,
        dressed_for_k: false,
        dressed_beside: 0,
    };
    ThreeIndexSource::build_for_jk_placed(op, mol, (obs, dfbs), budget_bytes, band, place)
}

/// The pair screen the f64 tensor is STORED under, `None` for one that holds
/// every pair: [`pair_screen_with`], or a device path that may take J on
/// `site` with the f64 tensor (its upload reads the full triangle; the dropped
/// pairs are then left out of the passes). `v` is the operator's own aux
/// metric.
fn pair_screen_for(
    op: Operator,
    obs: &PreparedBasis,
    v: &Array2<f64>,
    pair_thresh: f64,
    site: DeviceSite,
) -> Option<std::sync::Arc<PairScreen>> {
    if device_may_take_j(site.with_f64_tensor()) {
        return None;
    }
    pair_screen_with(op, obs, aux_schwarz_max(v), pair_thresh)
}

/// The RI-J pair screen at `pair_thresh`, the same whatever holds the tensor
/// or builds J; `None` when it keeps every pair: `pair_thresh <= 0`, nothing
/// dropped, or an operator with no Schwarz table. `q_aux_max` is `max_P
/// sqrt((P|P))` of the operator's own aux metric. The gradient applies it too.
pub(crate) fn pair_screen_with(
    op: Operator,
    obs: &PreparedBasis,
    q_aux_max: f64,
    pair_thresh: f64,
) -> Option<std::sync::Arc<PairScreen>> {
    if pair_thresh <= 0.0 {
        return None;
    }
    let t = Stage::start("dfj:pair-screen");
    let screen = PairScreen::schwarz(op, obs, q_aux_max, pair_thresh)
        .ok()
        // Nothing dropped: keep the packed tier, whose bits every other tier
        // reproduces, rather than the same values in a different column order.
        .filter(|s| s.ncols() < s.total_pairs())
        .map(std::sync::Arc::new);
    t.end();
    screen
}

/// The pair screen [`DfJ::new_for_jk`] stores its f64 tensor under for a
/// Hartree-Fock or global-hybrid site, from the same metric and
/// `pair_screen_for` it uses; `None` when it keeps every pair. Test hook: lets
/// a memory-plan test size the RI-J plane without building it.
#[doc(hidden)]
pub fn ri_j_pair_screen_for_test(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    pair_thresh: f64,
) -> Result<Option<std::sync::Arc<PairScreen>>, FerricError> {
    ri_j_pair_screen_on_site_for_test(op, obs, dfbs, pair_thresh, DeviceSite::plain(obs.nbasis()))
}

/// [`ri_j_pair_screen_for_test`] on `site`. Test hook.
#[doc(hidden)]
pub fn ri_j_pair_screen_on_site_for_test(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    pair_thresh: f64,
    site: DeviceSite,
) -> Result<Option<std::sync::Arc<PairScreen>>, FerricError> {
    let v = coulomb_metric_2c(op, dfbs)?;
    Ok(pair_screen_for(op, obs, &v, pair_thresh, site))
}

/// Could the device path build this J on `site`? Its upload reads the full
/// packed triangle, so a pair-screened source would only make it decline.
/// `auto` answers by the size gate and the functional class
/// ([`ferric_core::gpu::routes_to_device`]); the pair screen asks with the
/// SCF's site and the f64 threshold ([`DeviceSite::with_f64_tensor`]); only
/// the f64 tier consults it.
fn device_may_take_j(site: DeviceSite) -> bool {
    #[cfg(feature = "gpu")]
    {
        ferric_core::gpu::routes_to_device(
            ferric_core::gpu::settings().mode,
            ferric_core::gpu::AutoPath::RiJ,
            site,
        )
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = site;
        false
    }
}

/// Is a usable device forced for this process (`[gpu] mode` on and the device
/// probed Ready)? The device RI-J and XC-grid paths decline on a rayon worker,
/// so the SCF's J ∥ XC overlap (both stages inside one `rayon::join`) would
/// keep them on the CPU every iteration, silently. The SCF skips the overlap
/// when this is true. Under `auto` the overlap stays: a pure functional's J
/// build is not taken to the device ([`ferric_core::gpu::routes_to_device`]),
/// so there is nothing for the overlap to block.
pub(crate) fn device_ready_for_scf() -> bool {
    #[cfg(feature = "gpu")]
    {
        ferric_core::gpu::settings().mode == ferric_core::gpu::GpuMode::On
            && matches!(
                ferric_core::gpu::status(),
                ferric_core::gpu::GpuStatus::Ready(_)
            )
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Aux-chunk width for one block's rayon fan-out. Mirrors DF-K's sizing
/// (`4096 / n`, clamped to [4, 64]): wide enough that each chunk's GEMV runs a
/// non-trivial contraction even for small n, capped so per-chunk scratch stays
/// modest for large n.
fn chunk_width(n: usize) -> usize {
    ferric_integrals::three_index_source::df_chunk_width(n)
}

/// Partials pass 2 keeps at once: what the band budget affords, at most
/// [`crate::reduce::MAX_FOLD_PARTIALS`]. Sized with `n²` per partial on the packed
/// path as well, which is only cautious. A result cannot depend on it.
fn pass2_band(n: usize, budget_bytes: usize) -> usize {
    pass2_band_for_bytes(n, crate::reduce::resolve_band_bytes(budget_bytes))
}

fn pass2_band_for_bytes(n: usize, band_bytes: usize) -> usize {
    crate::reduce::band_width(n, band_bytes).min(crate::reduce::MAX_FOLD_PARTIALS)
}

/// `acc += flat^T c` for one block, one fixed-width aux chunk at a time. Chunk
/// edges depend only on the block height and `chunk`.
fn pass2_block(
    acc: &mut [f64],
    flat: ndarray::ArrayView2<'_, f64>,
    c: ndarray::ArrayView1<'_, f64>,
    chunk: usize,
    band: usize,
    scratch: &mut Vec<Vec<f64>>,
) {
    let b = flat.nrows();
    crate::reduce::grouped_deterministic_fold_columns(
        acc,
        b.div_ceil(chunk),
        band,
        scratch,
        |ci, y| {
            let q0 = ci * chunk;
            let q1 = (q0 + chunk).min(b);
            let sub = flat.slice(ndarray::s![q0..q1, ..]);
            let c_sub = c.slice(ndarray::s![q0..q1]);
            // contrib[μν] = Σ_{P in chunk} B[P,μν] c_P, as `sub.t().dot(&c_sub)`
            // computes it. beta = 0, so `y`'s old contents are not read.
            let mut y = ndarray::ArrayViewMut1::from(y);
            general_mat_vec_mul(1.0, &sub.t(), &c_sub, 0.0, &mut y);
        },
    );
}

/// Weights `w` such that `Σ_{μν} B[μν] D[μν] = Σ_k Bp[k] w[k]` for any
/// μν-symmetric `B` stored as its packed lower triangle `Bp` in `(μ, ν≤μ)`
/// row-major order: `w[μμ] = D[μμ]` and `w[μν] = D[μν] + D[νμ]` off the
/// diagonal. This is the symmetrised density `(D + Dᵀ)/2` with the off-diagonal
/// doubled, written without the intermediate halving, so a non-symmetric `D`
/// gives exactly the contraction the unpacked path computes.
pub(crate) fn packed_density_weights(d: &Array2<f64>, n: usize) -> Array1<f64> {
    let mut w = Array1::<f64>::zeros(packed_len(n));
    let mut k = 0usize;
    for mu in 0..n {
        for nu in 0..mu {
            w[k] = d[(mu, nu)] + d[(nu, mu)];
            k += 1;
        }
        w[k] = d[(mu, mu)];
        k += 1;
    }
    w
}

/// [`packed_density_weights`] at the stored columns of a pair-screened tensor:
/// `w[k] = D[μμ]` on a diagonal pair, `D[μν] + D[νμ]` off it, for
/// `cols[k] = (μ, ν)`.
fn pair_density_weights(d: &Array2<f64>, cols: &[(u32, u32)]) -> Array1<f64> {
    cols.iter()
        .map(|&(mu, nu)| {
            let (mu, nu) = (mu as usize, nu as usize);
            if mu == nu {
                d[(mu, mu)]
            } else {
                d[(mu, nu)] + d[(nu, mu)]
            }
        })
        .collect()
}

/// Write the per-column accumulator of a pair-screened J into the full
/// symmetric `j`; every pair the screen dropped is zero.
fn scatter_pair_cols(acc: &[f64], cols: &[(u32, u32)], j: &mut Array2<f64>) {
    j.fill(0.0);
    for (&v, &(mu, nu)) in acc.iter().zip(cols) {
        let (mu, nu) = (mu as usize, nu as usize);
        j[(mu, nu)] = v;
        j[(nu, mu)] = v;
    }
}

/// Zero both triangles' elements of `pairs` in `m`.
fn zero_pairs(pairs: &[(u32, u32)], m: &mut Array2<f64>) {
    for &(mu, nu) in pairs {
        m[(mu as usize, nu as usize)] = 0.0;
        m[(nu as usize, mu as usize)] = 0.0;
    }
}

/// Expand a packed lower triangle into the full symmetric matrix `j`.
pub(crate) fn unpack_symmetric(packed: &[f64], n: usize, j: &mut Array2<f64>) {
    let mut k = 0usize;
    for mu in 0..n {
        for nu in 0..=mu {
            j[(mu, nu)] = packed[k];
            j[(nu, mu)] = packed[k];
            k += 1;
        }
    }
}

impl DfJ<'_> {
    /// [`packed_density_weights`] with the dropped pairs' weights zero.
    fn packed_weights(&self, d: &Array2<f64>) -> Array1<f64> {
        let mut w = packed_density_weights(d, self.source.nao());
        for &(mu, nu) in &self.dropped {
            let mu = mu as usize;
            w[mu * (mu + 1) / 2 + nu as usize] = 0.0;
        }
        w
    }

    /// [`unpack_symmetric`] with the dropped pairs' J zero.
    fn unpack_kept(&self, acc: &[f64], j: &mut Array2<f64>) {
        unpack_symmetric(acc, self.source.nao(), j);
        zero_pairs(&self.dropped, j);
    }

    /// Two-pass J over the packed rows of every unscreened f64 tier (in core,
    /// spilled, recomputed).
    ///
    /// Pass 1: disjoint per-chunk GEMV slices of `d_P`; pass 2: the ordered
    /// fold of the same fixed chunks. Every GEMV runs over `n(n+1)/2` columns,
    /// each off-diagonal pair once with `D[μν] + D[νμ]`: half the terms, and so
    /// half the rounding bound, of a sum over all `n²`. Chunk edges depend only
    /// on the band height and `n`, never on the tier or the thread count.
    fn build_packed(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<(), FerricError> {
        let naux = self.source.naux();
        let n = self.source.nao();
        let chunk = chunk_width(n);
        let w = self.packed_weights(d);
        let pair = packed_len(n);

        let mut d_p = Array1::<f64>::zeros(naux);
        let pass1 = self.source.for_each_packed_block(chunk, |blk| {
            let b = blk.data.nrows();
            let parts: Vec<Array1<f64>> = (0..b.div_ceil(chunk))
                .into_par_iter()
                .map(|ci| {
                    let q0 = ci * chunk;
                    let q1 = (q0 + chunk).min(b);
                    blk.data.slice(ndarray::s![q0..q1, ..]).dot(&w)
                })
                .collect();
            for (ci, part) in parts.iter().enumerate() {
                let q0 = blk.p0 + ci * chunk;
                d_p.slice_mut(ndarray::s![q0..q0 + part.len()]).assign(part);
            }
            Ok(())
        });
        let d_p = self.settle_d_p(pass1.map(|()| d_p))?;
        let pass2 = self.solve_metric(&d_p).and_then(|c_p| {
            let mut acc = vec![0.0_f64; pair];
            let band = pass2_band(n, self.budget_bytes);
            let mut scratch = Vec::new();
            self.source.for_each_packed_block(chunk, |blk| {
                let c_blk = c_p.slice(ndarray::s![blk.p0..blk.p0 + blk.data.nrows()]);
                pass2_block(&mut acc, blk.data, c_blk, chunk, band, &mut scratch);
                Ok(())
            })?;
            self.unpack_kept(&acc, j);
            Ok(())
        });
        self.settle_j(pass2, j)
    }

    /// Two-pass J over the pair-screened in-core tensor (see [`PairScreen`]).
    ///
    /// [`Self::build_packed`] restricted to the stored columns: pass 1 dots
    /// each fixed aux chunk with the packed density weights gathered at the
    /// kept pairs (disjoint `d_P` slices), pass 2 folds the same chunks into
    /// one accumulator per kept pair. Chunk edges depend only on the band
    /// height and `n`, so the bits are thread-count independent. A dropped
    /// pair's J is zero; its true magnitude is at most
    /// `thresh · Σ_P |c_P| · Q_P / max_P Q_P` (the `pair_screen` module doc).
    fn build_pair_screened(&self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<(), FerricError> {
        let source = self
            .source
            .pair_screened()
            .ok_or_else(|| FerricError::General("DF-J: source is not pair-screened".into()));
        let (naux, n, p0) = (self.source.naux(), self.source.nao(), self.source.band().0);
        let chunk = chunk_width(n);
        let pass1 = source.map(|(data, screen)| {
            let w = pair_density_weights(d, screen.cols());
            let b = data.nrows();
            let parts: Vec<Array1<f64>> = (0..b.div_ceil(chunk))
                .into_par_iter()
                .map(|ci| {
                    let q1 = ((ci + 1) * chunk).min(b);
                    data.slice(ndarray::s![ci * chunk..q1, ..]).dot(&w)
                })
                .collect();
            let mut d_p = Array1::<f64>::zeros(naux);
            for (ci, part) in parts.iter().enumerate() {
                let q0 = p0 + ci * chunk;
                d_p.slice_mut(ndarray::s![q0..q0 + part.len()]).assign(part);
            }
            d_p
        });
        let d_p = self.settle_d_p(pass1)?;
        let (data, screen) = self
            .source
            .pair_screened()
            .expect("the pair-screened source of pass 1, which every rank passed");
        let pass2 = self.solve_metric(&d_p).map(|c_p| {
            let mut acc = vec![0.0_f64; screen.ncols()];
            let band = pass2_band(n, self.budget_bytes);
            let c_blk = c_p.slice(ndarray::s![p0..p0 + data.nrows()]);
            pass2_block(&mut acc, data, c_blk, chunk, band, &mut Vec::new());
            scatter_pair_cols(&acc, screen.cols(), j);
        });
        self.settle_j(pass2, j)
    }

    /// Pass 1 over the f32 rows: `d_P = Σ_k f64(B̂_Pk) w_k` for this rank's
    /// band, written at the GLOBAL aux index into a zero `naux` vector (no
    /// reduction yet). One fixed-order dot per row, so the bits depend on
    /// neither the thread count nor how the source cuts its blocks.
    fn f32_pass1(&mut self, w: &[f64]) -> Result<Array1<f64>, FerricError> {
        let chunk = chunk_width(self.source.nao());
        let mut d_p = Array1::<f64>::zeros(self.source.naux());
        self.source.for_each_ri_j_f32_block(chunk, |p0, rows| {
            let part: Vec<f64> = rows
                .par_chunks(w.len().max(1))
                .with_min_len(chunk)
                .map(|row| dot_f32_f64(row, w))
                .collect();
            d_p.slice_mut(ndarray::s![p0..p0 + part.len()])
                .assign(&Array1::from(part));
            Ok(())
        })?;
        Ok(d_p)
    }

    /// Pass 2 over the f32 rows: `acc_k = Σ_P f64(B̂_Pk) c_P` over this rank's
    /// band (`c` is the FULL `naux` vector, `cols` the stored columns), in the
    /// fixed aux chunks of the f64 tiers through the ordered column fold
    /// (deterministic; a block holds whole chunks).
    fn f32_pass2(&mut self, c: &Array1<f64>, cols: usize) -> Result<Vec<f64>, FerricError> {
        let c = c
            .as_slice()
            .ok_or_else(|| FerricError::General("DF-J c not contiguous".into()))?;
        let n = self.source.nao();
        let (chunk, band) = (chunk_width(n), pass2_band(n, self.budget_bytes));
        let mut acc = vec![0.0_f64; cols];
        let mut scratch = Vec::new();
        self.source.for_each_ri_j_f32_block(chunk, |p0, rows| {
            let b = rows.len() / cols.max(1);
            let c_blk = &c[p0..p0 + b];
            crate::reduce::grouped_deterministic_fold_columns(
                &mut acc,
                b.div_ceil(chunk),
                band,
                &mut scratch,
                |ci, y| {
                    let q0 = ci * chunk;
                    let q1 = (q0 + chunk).min(b);
                    f32_rows_t_dot(&rows[q0 * cols..q1 * cols], cols, &c_blk[q0..q1], y);
                },
            );
            Ok(())
        })?;
        Ok(acc)
    }

    /// The packed or pair weights of `d` for the f32 columns.
    fn f32_weights(&self, d: &Array2<f64>) -> Vec<f64> {
        match self.source.ri_j_f32_screen() {
            None => self.packed_weights(d),
            Some(s) => pair_density_weights(d, s.cols()),
        }
        .to_vec()
    }

    /// Write the f32 per-column accumulator into the full `j`.
    fn f32_scatter(&self, acc: &[f64], j: &mut Array2<f64>) {
        match self.source.ri_j_f32_screen() {
            None => self.unpack_kept(acc, j),
            Some(s) => scatter_pair_cols(acc, s.cols(), j),
        }
    }

    /// Two-pass J over the f32 tensor (module docs, "f32 tensor storage"): the
    /// same structure as the packed and pair-screened f64 builds, f32 entries,
    /// f64 vectors and accumulation. Counts one mixed `dfj-f32` call.
    fn build_f32(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<(), FerricError> {
        let w = self.f32_weights(d);
        let pass1 = self.f32_pass1(&w);
        let d_p = self.settle_d_p(pass1)?;
        let pass2 = self
            .solve_metric(&d_p)
            .and_then(|c_p| self.f32_pass2(&c_p, w.len()))
            .map(|acc| self.f32_scatter(&acc, j));
        self.settle_j(pass2, j)?;
        note_kernel_mixed(MixedKernel::DfjF32);
        Ok(())
    }

    /// Does J read the integrals rounded to f32 (`dfj-f32`), from the f32
    /// tensor or from an f64 one through the same rounding?
    pub fn is_f32_storage(&self) -> bool {
        self.source.is_ri_j_f32()
    }

    /// Bytes of the raw tensor when it is held whole, unscreened and in f64
    /// ([`ThreeIndexSource::resident_f64_bytes`]); `None` otherwise.
    pub fn resident_f64_bytes(&self) -> Option<usize> {
        self.source.resident_f64_bytes()
    }

    /// Bytes of the raw tensor when it is an f64 tensor a gradient can read:
    /// held whole, or pair-screened ([`ThreeIndexSource::kept_f64_bytes`]).
    pub fn kept_f64_bytes(&self) -> Option<usize> {
        self.source.kept_f64_bytes()
    }

    /// Bytes of the raw tensor this builder keeps resident, in whatever tier
    /// holds it (0 when spilled or recomputed).
    pub fn resident_tensor_bytes(&self) -> usize {
        self.source.tensor_resident_bytes()
    }

    /// Is the raw tensor the pair-screened tier?
    pub fn is_pair_screened(&self) -> bool {
        self.source.pair_screened().is_some()
    }

    /// Is the raw tensor the packed f64 in-core tier (read by unpacking)?
    pub fn is_packed_raw(&self) -> bool {
        self.source.packed_flat().is_some()
    }

    /// GLOBAL number of auxiliary functions.
    pub fn naux(&self) -> usize {
        self.source.naux()
    }

    /// Give up the raw tensor (and its memory-pool charge), dropping the
    /// metric factor and any device copy: the SCF hands it to its gradient
    /// (`crate::raw_handoff`).
    pub(crate) fn into_source(self) -> ThreeIndexSource {
        self.source
    }

    /// The raw tensor, for a gradient pass that reads it in place of
    /// recomputing it (`crate::response_jk`).
    pub(crate) fn source(&self) -> &ThreeIndexSource {
        &self.source
    }

    /// The raw source. Test hook (tier, charged bytes, stored rows).
    #[doc(hidden)]
    pub fn source_mut_for_test(&mut self) -> &mut ThreeIndexSource {
        &mut self.source
    }

    /// The production f32 passes for a test: pass 1 on the weights of `d`
    /// (`d_P` before any cross-rank reduction, zero outside this rank's band) and
    /// pass 2 on the GIVEN full `c`, scattered into the full `J`. Test hook.
    #[doc(hidden)]
    pub fn f32_passes_for_test(
        &mut self,
        d: &Array2<f64>,
        c: &Array1<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>), FerricError> {
        let w = self.f32_weights(d);
        let d_p = self.f32_pass1(&w)?;
        let acc = self.f32_pass2(c, w.len())?;
        let n = self.source.nao();
        let mut j = Array2::<f64>::zeros((n, n));
        self.f32_scatter(&acc, &mut j);
        Ok((d_p, j))
    }

    /// MPI: sum the per-rank partial `d_P` (disjoint bands, zero elsewhere) so
    /// every rank holds the FULL `d_P` before the global V^{-1} coupling.
    ///
    /// Settled ([`crate::rank_agree::settled_sum_array_on`]): pass 1's
    /// outcome on this rank rides the reduction, so a rank whose pass 1
    /// failed still enters it (with a zero `d_P`) and every rank returns an
    /// error. The build's first collective.
    fn settle_d_p(
        &self,
        pass1: Result<Array1<f64>, FerricError>,
    ) -> Result<Array1<f64>, FerricError> {
        let (mut d_p, local) = match pass1 {
            Ok(v) => (v, Ok(())),
            Err(e) => (Array1::zeros(self.source.naux()), Err(e)),
        };
        crate::rank_agree::settled_sum_array_on(
            self.ctx,
            local,
            &mut d_p,
            crate::rank_agree::stage::RI_J_D_P,
        )?;
        Ok(d_p)
    }

    /// MPI: sum the per-rank partial J matrices into the full J on every
    /// rank, settling `pass2` (the steps since [`Self::settle_d_p`]) in the
    /// same reduction. The build's last collective; nothing fallible follows
    /// it, so a caller may `?` the build on every rank alike.
    fn settle_j(
        &self,
        pass2: Result<(), FerricError>,
        j: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        crate::rank_agree::settled_sum_array_on(
            self.ctx,
            pass2,
            j,
            crate::rank_agree::stage::RI_J_J,
        )
    }
}

impl JBuilder for DfJ<'_> {
    fn build(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<usize, FerricError> {
        // f32-stored tensor (`dfj-f32`): a CPU kernel, never the device (whose
        // upload would need the f64 tensor this source no longer holds).
        if self.source.is_ri_j_f32() {
            self.build_f32(d, j)?;
            return Ok(0);
        }
        // Device-resident path (opt-in `gpu` feature, `[gpu] mode` != off). It
        // declines to the host path below for every reason it cannot run.
        #[cfg(feature = "gpu")]
        {
            let site = self.j_site();
            // The device holds every pair: the dropped ones leave D and J.
            let kept = (!self.dropped.is_empty()).then(|| {
                let mut kept = d.clone();
                zero_pairs(&self.dropped, &mut kept);
                kept
            });
            let v_chol = &self.v_chol;
            let solve = |d_p: &Array1<f64>| {
                v_chol
                    .solvec(d_p)
                    .map_err(|e| FerricError::Lapack(format!("DF-J metric solve failed: {e}")))
            };
            if crate::df_j_gpu::try_build(
                &mut self.device,
                &mut self.source,
                (self.ctx, self.k_reserve_bytes, site),
                kept.as_ref().unwrap_or(d),
                j,
                solve,
            )? {
                zero_pairs(&self.dropped, j);
                return Ok(0);
            }
        }
        if self.source.pair_screened().is_some() {
            self.build_pair_screened(d, j)?;
            return Ok(0);
        }
        self.build_packed(d, j)?;
        Ok(0)
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct_j::DirectJ;
    use crate::screening::SchwarzBounds;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ndarray::Array2;

    /// The streamed f32 RI-J tensor is declined when it does not fit in the
    /// budget left beside what is already held (the dressed DF-K band), and
    /// built when it does. Without a global pool nothing else stops both
    /// being resident over budget (CodeRabbit, PR #631).
    #[test]
    fn streamed_f32_ri_j_fits_beside_the_resident_band() {
        use ferric_integrals::three_index_source::ThreeIndexSource;
        let mol =
            Molecule::parse_xyz("3\n\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let budget = 1usize << 30;
        let need = ThreeIndexSource::ri_j_f32_bytes(dfbs.nbasis(), packed_len(obs.nbasis()));
        let stream =
            || ThreeIndexSource::build_dress_stream(op, &mol, &obs, &dfbs, budget).unwrap();
        assert!(
            !stream().is_resident(),
            "fixture: the dress stream must not be resident"
        );
        let try_build = |beside: usize| {
            DfJ::from_streamed_source_f32(
                stream(),
                op,
                &dfbs,
                budget,
                beside,
                None,
                RiJPrecision::F32,
            )
            .unwrap()
            .is_ok()
        };
        assert!(try_build(0), "fits alone: must be built");
        assert!(
            try_build(budget - need),
            "fits exactly beside: must be built"
        );
        assert!(
            !try_build(budget - need + 1),
            "one byte over beside the band: must be declined"
        );
    }

    /// Pass 2 has the bits of the accumulator it replaced (`grouped_deterministic_sum`
    /// over `dot`), at any thread count and band, from a dirty scratch, over several
    /// aux chunks. The tensor is synthetic, with no μν symmetry and a wide range of
    /// sizes, so that a transposed result or a reordered sum would show.
    #[test]
    fn pass2_has_the_bits_of_the_grouped_sum_over_dot() {
        let (n, naux) = (23usize, 611usize);
        let chunk = chunk_width(n);
        assert!(naux > 4 * chunk, "too few aux functions for several chunks");
        let flat = Array2::from_shape_fn((naux, n * n), |(p, k)| {
            let x = ((p * 13 + k * 7) % 29) as f64 - 14.0;
            x * 10.0_f64.powi(((p + 2 * k) % 13) as i32 - 6) / (1.3 + k as f64)
        });
        let c = Array1::from_shape_fn(naux, |p| ((p * 5 % 17) as f64 - 8.0) * 0.37);
        let mut reference = Array2::<f64>::zeros((n, n));
        crate::reduce::grouped_deterministic_sum(
            &mut reference,
            naux.div_ceil(chunk),
            n,
            1 << 30,
            |ci| {
                let q0 = ci * chunk;
                let q1 = (q0 + chunk).min(naux);
                let sub = flat.slice(ndarray::s![q0..q1, ..]);
                let part = sub.t().dot(&c.slice(ndarray::s![q0..q1]));
                Ok(part.into_shape_with_order((n, n)).unwrap())
            },
        )
        .unwrap();
        let expected: Vec<u64> = reference.iter().map(|x| x.to_bits()).collect();
        for threads in [1usize, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for band in [1usize, 5, crate::reduce::MAX_FOLD_PARTIALS] {
                let mut acc = vec![0.0_f64; n * n];
                let mut scratch = vec![vec![f64::NAN; n * n]; band];
                pool.install(|| {
                    pass2_block(&mut acc, flat.view(), c.view(), chunk, band, &mut scratch);
                });
                let got: Vec<u64> = acc.iter().map(|x| x.to_bits()).collect();
                assert!(got == expected, "threads {threads} band {band}");
            }
        }
    }

    /// J places a block by its global aux index. An in-core band starting past
    /// zero is the case where getting that wrong shows, in pass 1 and in pass 2: without a reduction, this J is exactly the band's own contribution.
    #[test]
    fn j_uses_the_global_aux_index_of_a_band() {
        let mol = alkane(2);
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let (n, naux) = (obs.nbasis(), dfbs.nbasis());
        let p0 = naux / 3;
        assert!(p0 > 0);
        let d = dense_density(n, false);

        let mut full = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        let mut b = Array2::<f64>::zeros((naux, n * n));
        full.source
            .for_each_block(|blk| {
                for (i, slab) in blk.data.outer_iter().enumerate() {
                    let row = slab.as_standard_layout().to_owned();
                    let row = row.into_shape_with_order(n * n).unwrap();
                    b.row_mut(blk.p0 + i).assign(&row);
                }
                Ok(())
            })
            .unwrap();

        let d_flat = d.view().into_shape_with_order(n * n).unwrap();
        let mut d_p = Array1::<f64>::zeros(naux);
        for p in p0..naux {
            d_p[p] = b.row(p).dot(&d_flat);
        }
        let c = full.solve_metric(&d_p).unwrap();
        let mut expected = Array1::<f64>::zeros(n * n);
        for p in p0..naux {
            expected.scaled_add(c[p], &b.row(p));
        }

        let src = ThreeIndexSource::build_band(op, &obs, &dfbs, usize::MAX, p0, naux).unwrap();
        assert!(src.is_incore());
        let mut band =
            DfJ::from_source(src, op, &dfbs, usize::MAX, None, RiJPrecision::F64).unwrap();
        let mut j = Array2::<f64>::zeros((n, n));
        band.build(&d, &mut j).unwrap();
        let worst = j
            .iter()
            .zip(expected.iter())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f64::max);
        // Relative: the band's d_P makes c large, and its solve carries that rounding.
        let scale = expected.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(scale > 1e-3, "a vacuous J");
        assert!(
            worst < 1e-8 * scale,
            "band J differs by {worst:e} of {scale:e}"
        );
    }

    /// The band can never pass the fixed cap or the budget's share, and it does not
    /// read the thread count.
    #[test]
    fn pass2_band_is_capped_and_ignores_the_pool() {
        // Takes the bytes directly: `resolve_band_bytes` reads an env var other tests
        // set, and this test is about what happens after it.
        let gib = 1usize << 30;
        for threads in [1usize, 2, 12] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(
                    pass2_band_for_bytes(490, gib),
                    crate::reduce::MAX_FOLD_PARTIALS
                );
                assert_eq!(pass2_band_for_bytes(490, 490 * 490 * 8 * 3), 3);
                assert_eq!(pass2_band_for_bytes(490, 1), 1);
            });
        }
    }

    #[test]
    fn df_j_matches_direct_j_within_fit_error() {
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs_set = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();

        let op = Operator::coulomb();
        let n = obs.nbasis();

        // Make a representative non-trivial density (approximate; just for J-build comparison).
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n.min(5) {
            d[(i, i)] = 2.0;
        }

        let mut j_direct = Array2::zeros((n, n));
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let ctx = ParallelContext::default();
        let mut dj = DirectJ::new(&ctx, &obs, &bounds, 1e-12, usize::MAX);
        <DirectJ as JBuilder>::build(&mut dj, &d, &mut j_direct).unwrap();

        let mut j_df = Array2::zeros((n, n));
        let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        dfj.build(&d, &mut j_df).unwrap();

        let max_diff: f64 = (&j_df - &j_direct)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        // RI-fit basis is tuned for correlation, not J — accept ~1e-3 Ha-scale error.
        assert!(
            max_diff < 5e-3,
            "DF-J vs direct-J max diff = {} too large",
            max_diff
        );
    }

    #[test]
    fn df_j_source_backed_matches_incore() {
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n.min(5) {
            d[(i, i)] = 2.0;
        }

        // huge budget = in-core path
        let mut j_big = Array2::zeros((n, n));
        let mut dfj_big = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        dfj_big.build(&d, &mut j_big).unwrap();

        // tiny budget = spill path; must be bit-identical
        let tiny = n * n * 8 * 3;
        let mut j_small = Array2::zeros((n, n));
        let mut dfj_small = DfJ::new(op, &obs, &dfbs, tiny).unwrap();
        dfj_small.build(&d, &mut j_small).unwrap();

        let maxdiff = (&j_big - &j_small)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(maxdiff < 1e-10, "spill J != in-core J, maxdiff={maxdiff}");
    }

    #[test]
    fn df_j_chunked_matches_naive_contraction() {
        // Implementation-equivalence test for the rayon-chunked restructure:
        // the chunked GEMV contraction in `build` must reproduce the naive
        // per-block (unchunked) two-pass contraction over the SAME raw B
        // tensor and metric solve to machine precision. A dense symmetric density
        // exercises every (P,μν) coupling, unlike the diagonal-D accuracy
        // test above (which measures RI fitting error vs direct J and cannot
        // separate algebra bugs from fitting error). Mirrors
        // `df_k_wide_gemm_matches_naive_contraction`.
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();

        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.02 * (((i * j + 3) % 11) as f64);
            }
            d[(i, i)] += 1.0;
        }

        let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        let naux = dfj.source.naux();

        // Reference: naive per-block, unchunked two-pass contraction (the
        // pre-restructure algorithm) over the same raw source and metric.
        let d_flat = d.view().into_shape_with_order(n * n).unwrap();
        let mut d_p_ref = ndarray::Array1::<f64>::zeros(naux);
        dfj.source
            .for_each_block(|blk| {
                let b = blk.data.shape()[0];
                let flat = blk.data.into_shape_with_order((b, n * n)).unwrap();
                let part = flat.dot(&d_flat);
                d_p_ref
                    .slice_mut(ndarray::s![blk.p0..blk.p0 + b])
                    .assign(&part);
                Ok(())
            })
            .unwrap();
        let c_p_ref = dfj.solve_metric(&d_p_ref).unwrap();
        let mut j_ref = Array2::<f64>::zeros((n, n));
        {
            let mut j_flat = j_ref.view_mut().into_shape_with_order(n * n).unwrap();
            dfj.source
                .for_each_block(|blk| {
                    let b = blk.data.shape()[0];
                    let flat = blk.data.into_shape_with_order((b, n * n)).unwrap();
                    let c_blk = c_p_ref.slice(ndarray::s![blk.p0..blk.p0 + b]);
                    let contrib = flat.t().dot(&c_blk);
                    j_flat += &contrib;
                    Ok(())
                })
                .unwrap();
        }

        let mut j_df = Array2::zeros((n, n));
        dfj.build(&d, &mut j_df).unwrap();

        let max_diff: f64 = (&j_df - &j_ref).iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(
            max_diff < 1e-10,
            "chunked DF-J vs naive per-block contraction max diff = {} too large",
            max_diff
        );
    }

    /// A zig-zag alkane CnH(2n+2) with approximate geometry; the numbers only
    /// need to be non-degenerate, not relaxed.
    fn alkane(nc: usize) -> Molecule {
        let mut atoms: Vec<(&str, f64, f64, f64)> = Vec::new();
        for i in 0..nc {
            let x = 1.27 * i as f64;
            let y = if i % 2 == 0 { 0.0 } else { 0.5 };
            atoms.push(("C", x, y, 0.0));
            let s = if i % 2 == 0 { -1.0 } else { 1.0 };
            atoms.push(("H", x, y + s * 0.65, 0.9));
            atoms.push(("H", x, y + s * 0.65, -0.9));
        }
        atoms.push(("H", -1.0, 0.0, 0.0));
        atoms.push((
            "H",
            1.27 * (nc - 1) as f64 + 1.0,
            0.5 * ((nc - 1) % 2) as f64,
            0.0,
        ));
        let mut xyz = format!("{}\nalkane\n", atoms.len());
        for (e, x, y, z) in atoms {
            xyz.push_str(&format!("{e} {x} {y} {z}\n"));
        }
        Molecule::parse_xyz(&xyz, 0, 1).unwrap()
    }

    /// A budget that forces the packed in-core tier: above the packed footprint
    /// plus a scratch row, below the unpacked one.
    fn packed_tier_budget(obs: &PreparedBasis, dfbs: &PreparedBasis) -> usize {
        let (n, naux) = (obs.nbasis(), dfbs.nbasis());
        let unpacked = naux * n * n * 8;
        let packed = naux * (n * (n + 1) / 2) * 8;
        (unpacked + packed) / 2
    }

    fn dense_density(n: usize, symmetric: bool) -> Array2<f64> {
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * ((i * 7 + j * 3) % 11) as f64;
            }
        }
        if symmetric {
            d = 0.5 * (&d + &d.t());
        }
        d
    }

    /// J over all `n²` columns in the same aux chunks: the order a tensor held
    /// unpacked used to be contracted in.
    fn j_over_square_rows(dfj: &DfJ<'_>, raw: &ThreeIndexSource, d: &Array2<f64>) -> Array2<f64> {
        let (n, naux) = (raw.nao(), raw.naux());
        assert!(raw.is_incore());
        let chunk = chunk_width(n);
        let flat = raw.incore_flat().unwrap();
        let w = Array1::from_iter(d.iter().copied());
        let mut d_p = Array1::<f64>::zeros(naux);
        for q0 in (0..naux).step_by(chunk) {
            let at = ndarray::s![q0..(q0 + chunk).min(naux), ..];
            let part = flat.slice(at).dot(&w);
            d_p.slice_mut(ndarray::s![q0..q0 + part.len()])
                .assign(&part);
        }
        let c = dfj.solve_metric(&d_p).unwrap();
        let mut acc = vec![0.0_f64; n * n];
        pass2_block(&mut acc, flat, c.view(), chunk, 4, &mut Vec::new());
        Array2::from_shape_vec((n, n), acc).unwrap()
    }

    /// The tier of a raw tensor (unpacked, packed, spilled) does not move a bit
    /// of J, for one density and for several, while the sum over all `n²`
    /// columns that the unpacked tier used to take does move it. J itself has
    /// one budget throughout: only the tensor's sets the tier.
    #[test]
    fn j_has_the_same_bits_whether_the_tensor_was_built_unpacked_packed_or_spilled() {
        let mol = alkane(3);
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();
        // No short mantissas: a density of few bits sums exactly in any order.
        let ds: Vec<Array2<f64>> = (0..3)
            .map(|k| {
                Array2::from_shape_fn((n, n), |(a, b)| ((a * 7 + b * 3 + k) as f64 * 0.37).sin())
            })
            .collect();
        let refs: Vec<&Array2<f64>> = ds.iter().collect();
        let bits = |j: &Array2<f64>| j.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        let mut seen = Vec::new();
        let mut out = Vec::new();
        for budget in [usize::MAX, packed_tier_budget(&obs, &dfbs), n * n * 8 * 40] {
            let raw = ThreeIndexSource::build(op, &obs, &dfbs, budget).unwrap();
            seen.push((
                raw.is_incore(),
                raw.is_packed_incore_for_test(),
                raw.is_spilled_for_test(),
            ));
            let mut dfj =
                DfJ::from_source(raw, op, &dfbs, 1 << 30, None, RiJPrecision::F64).unwrap();
            let mut one = Array2::zeros((n, n));
            dfj.build(&ds[0], &mut one).unwrap();
            let many = dfj.build_many(&refs).unwrap();
            out.push((bits(&one), many.iter().map(bits).collect::<Vec<_>>()));
        }
        assert_eq!(
            seen,
            [
                (true, false, false),
                (false, true, false),
                (false, false, true)
            ],
            "every tier must be reached"
        );
        assert!(out[0] == out[1], "unpacked and packed tiers differ");
        assert!(out[0] == out[2], "in-core and spilled tiers differ");

        let raw = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        let dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        let square = j_over_square_rows(&dfj, &raw, &ds[0]);
        assert!(
            bits(&square) != out[0].0,
            "vacuous: the sum over n² columns has the same bits"
        );
    }

    /// Packed J vs J over the square rows of the same raw tensor.
    ///
    /// Tolerance: the two paths differ only in summation order. A dot product
    /// of m terms of size |B||D| carries a rounding error of at most
    /// ~m*eps*sum|B||D|; with m = pair ~ 1e3..1e4 and the aux sum on top, that
    /// bounds the entrywise difference well under 1e-11 for the unit-scale
    /// densities used here, which `assert_packed_matches` checks relative to
    /// max|J|.
    fn assert_packed_matches(mol: &Molecule, orb: &str, aux: &str, symmetric: bool) -> f64 {
        let obs = PreparedBasis::new(mol, &basis::bundled(orb).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(mol, &basis::bundled(aux).unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();
        let d = dense_density(n, symmetric);
        let raw = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        let mut j_packed = Array2::zeros((n, n));
        let budget = packed_tier_budget(&obs, &dfbs);
        let mut pj = DfJ::new(op, &obs, &dfbs, budget).unwrap();
        assert!(pj.source.is_packed_incore_for_test(), "must be packed tier");
        pj.build(&d, &mut j_packed).unwrap();
        let j_ref = j_over_square_rows(&pj, &raw, &d);
        let scale = j_ref.iter().fold(1.0_f64, |a, v| a.max(v.abs()));
        let diff = (&j_packed - &j_ref)
            .iter()
            .fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            diff < 1e-11 * scale,
            "packed vs unpacked max|dJ|={diff} scale={scale}"
        );
        assert_eq!(j_packed, j_packed.t(), "packed J must be exactly symmetric");
        diff
    }

    #[test]
    fn packed_j_matches_unpacked_propane_symmetric_and_nonsymmetric_density() {
        let mol = alkane(3);
        assert_packed_matches(&mol, "def2-svp", "def2-universal-jkfit", true);
        // The unpacked path contracts the raw D; the symmetric B makes the
        // antisymmetric part of D drop out of J, which the packed weights
        // D[μν]+D[νμ] must reproduce.
        assert_packed_matches(&mol, "def2-svp", "def2-universal-jkfit", false);
    }

    #[test]
    fn packed_j_matches_unpacked_c4_and_twenty_atom_alkane() {
        let d4 = assert_packed_matches(&alkane(4), "def2-svp", "def2-universal-jkfit", true);
        // C6H14 has 20 atoms.
        let d6 = assert_packed_matches(&alkane(6), "def2-svp", "def2-universal-jkfit", false);
        println!("packed vs unpacked max|dJ|: C4 {d4:e}, C6H14 {d6:e}");
    }

    #[test]
    fn packed_j_is_bit_identical_across_packed_spilled_and_recompute_sources() {
        // The packed streaming API hands out blocks whose row counts are
        // multiples of the chunk width, so the fixed chunks and their ascending
        // fold are the same for every backend: exact equality, not a tolerance.
        let mol = alkane(3);
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();
        let d = dense_density(n, false);

        let mut j_packed = Array2::zeros((n, n));
        let mut pj = DfJ::new(op, &obs, &dfbs, packed_tier_budget(&obs, &dfbs)).unwrap();
        assert!(pj.source.is_packed_incore_for_test());
        pj.build(&d, &mut j_packed).unwrap();

        // A budget below the packed footprint forces the spill backend.
        let tiny = n * n * 8 * 40;
        let mut j_spill = Array2::zeros((n, n));
        let mut sj = DfJ::new(op, &obs, &dfbs, tiny).unwrap();
        assert!(sj.source.is_spilled_for_test());
        sj.build(&d, &mut j_spill).unwrap();
        assert_eq!(j_packed, j_spill, "spilled packed J != packed in-core J");

        let src = ferric_integrals::three_index_source::ThreeIndexSource::build_recomputing(
            op,
            std::sync::Arc::new(
                PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap(),
            ),
            std::sync::Arc::new(
                PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap(),
            ),
            tiny,
        )
        .unwrap();
        assert!(src.is_recompute_for_test());
        let mut rj = DfJ::from_source(src, op, &dfbs, tiny, None, RiJPrecision::F64).unwrap();
        let mut j_re = Array2::zeros((n, n));
        rj.build(&d, &mut j_re).unwrap();
        assert_eq!(j_packed, j_re, "recompute packed J != packed in-core J");
    }

    #[test]
    fn packed_j_bit_identical_across_worker_counts() {
        let mol = alkane(3);
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();
        let d = dense_density(n, false);
        let budget = packed_tier_budget(&obs, &dfbs);
        let build_j = |threads: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut j = Array2::zeros((n, n));
                let mut dfj = DfJ::new(op, &obs, &dfbs, budget).unwrap();
                assert!(dfj.source.is_packed_incore_for_test());
                dfj.build(&d, &mut j).unwrap();
                j
            })
        };
        assert_eq!(
            build_j(1),
            build_j(4),
            "packed DfJ must be bit-identical across worker counts"
        );
    }

    #[test]
    fn df_j_bit_identical_across_thread_counts() {
        // Regression guard mirroring df_k_bit_identical_across_thread_counts:
        // Pass 1's chunked GEMV writes disjoint slices of d_p (no reduction),
        // and Pass 2's chunked GEMV reduction goes through
        // grouped_deterministic_sum, so the J matrix (and hence the SCF
        // energy) must be bit-identical regardless of RAYON_NUM_THREADS.
        // Uses several heavy atoms so the aux dimension spans multiple
        // chunks (making order actually matter).
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();

        // Dense symmetric density that couples every (P,μν) pair.
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * ((i * 7 + j * 3) % 11) as f64;
            }
        }
        let d = 0.5 * (&d + &d.t());

        let build_j = |threads: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut j = Array2::zeros((n, n));
                let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
                dfj.build(&d, &mut j).unwrap();
                j
            })
        };

        let j1 = build_j(1);
        let j4 = build_j(4);
        // Bit-identical: exact equality, not a tolerance.
        assert_eq!(
            j1, j4,
            "DfJ build must be bit-identical across thread counts (rayon reduction order leak)"
        );
    }

    #[test]
    fn df_j_bit_identical_across_threads_with_narrow_bands() {
        // Same guarantee as above, but with a deliberately tiny reduce-band
        // budget so the two-level grouped_deterministic_sum path actually
        // splits the aux chunks across several bands in Pass 2. The banding
        // must not perturb the ascending-chunk fold order, so J stays
        // bit-identical at 1/2/8 threads.
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();

        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * ((i * 7 + j * 3) % 11) as f64;
            }
        }
        let d = 0.5 * (&d + &d.t());

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_REDUCE_BAND_BYTES", "4096") };
        let build_j = |threads: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut j = Array2::zeros((n, n));
                let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
                dfj.build(&d, &mut j).unwrap();
                j
            })
        };
        let j1 = build_j(1);
        let j2 = build_j(2);
        let j8 = build_j(8);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_REDUCE_BAND_BYTES") };
        assert_eq!(
            j1, j2,
            "narrow-band DfJ must be bit-identical at 1 vs 2 threads"
        );
        assert_eq!(
            j1, j8,
            "narrow-band DfJ must be bit-identical at 1 vs 8 threads"
        );
    }

    /// E_J(D) = ½ Σ D∘J(D) is an exact quadratic in D, and J(D) exactly
    /// linear, so along a line D(t) = D + t·X a quadratic (resp. linear) fit
    /// must leave only rounding-level residuals. This is the property the old
    /// explicit-inverse metric (`v.inv()` + GEMV) violated: with cond(V) ~
    /// 7e8 its forward error is not a smooth function of D.
    ///
    /// MEASURED on exactly this fixture (numpy replica, same B/V/D/X, 21
    /// points): explicit inverse → E residual 1.2e-5 Ha, J residual 7.8e-7;
    /// Cholesky solve → E 2.8e-13, J 5.7e-14 (eigh: J 6.4e-14). The bars
    /// below sit ~4 orders from each side. In the SCF this jitter made the
    /// benzene/STO-3G energy wander ±1e-5 Ha with D fixed to 1e-9 (HF and
    /// PBE alike), floored the commutator at ~1e-7, and made a 71-atom
    /// "converged" PBE energy move 3.6e-4 Ha under a bit-level V_xc change.
    ///
    /// Artifact check: the fit is exact in exact arithmetic (orthogonal
    /// polynomial projection on a symmetric grid), so a large residual cannot
    /// come from the fit itself; the J-linearity half is independent of the
    /// energy contraction.
    #[test]
    fn df_j_energy_is_smooth_in_the_density() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();

        let mut d = Array2::<f64>::zeros((n, n));
        let mut x = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.02 * (((i * j + 3) % 11) as f64);
                x[(i, j)] = 1e-6 * ((((i * 7 + j * 3) % 13) as f64) - 6.0);
            }
            d[(i, i)] += 1.0;
        }
        let d = 0.5 * (&d + &d.t());
        let x = 0.5 * (&x + &x.t());

        let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        let npt = 21usize;
        let ts: Vec<f64> = (0..npt)
            .map(|k| -1.0 + 2.0 * k as f64 / (npt - 1) as f64)
            .collect();
        let mut es = Vec::with_capacity(npt);
        let mut js = Vec::with_capacity(npt);
        for &t in &ts {
            let dt = &d + &(t * &x);
            let mut j = Array2::zeros((n, n));
            dfj.build(&dt, &mut j).unwrap();
            es.push(0.5 * (&dt * &j).sum());
            js.push(j);
        }

        // Orthogonal polynomials on the symmetric grid: 1, t, t² − <t²>.
        let m2 = ts.iter().map(|t| t * t).sum::<f64>() / npt as f64;
        let basis_fns: [Box<dyn Fn(f64) -> f64>; 3] = [
            Box::new(|_| 1.0),
            Box::new(|t| t),
            Box::new(move |t| t * t - m2),
        ];
        let fit_resid = |ys: &[f64], deg: usize| -> f64 {
            let mut r = ys.to_vec();
            for p in basis_fns.iter().take(deg + 1) {
                let num: f64 = ts.iter().zip(ys).map(|(&t, &y)| p(t) * y).sum();
                let den: f64 = ts.iter().map(|&t| p(t) * p(t)).sum();
                let c = num / den;
                for (k, &t) in ts.iter().enumerate() {
                    r[k] -= c * p(t);
                }
            }
            r.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
        };

        let e_resid = fit_resid(&es, 2);
        let mut j_resid = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let col: Vec<f64> = js.iter().map(|j| j[(mu, nu)]).collect();
                j_resid = j_resid.max(fit_resid(&col, 1));
            }
        }
        assert!(
            e_resid < 1e-9,
            "E_J(D + tX) departs from a quadratic by {e_resid:.3e} Ha: the metric solve \
             is not backward stable (explicit-inverse regression?)"
        );
        assert!(
            j_resid < 1e-10,
            "J(D + tX) departs from linear by {j_resid:.3e}: the metric solve is not \
             backward stable (explicit-inverse regression?)"
        );
    }

    /// Timing demo, run explicitly:
    ///   cargo test -p ferric-scf --lib \
    ///     df_j_timing_chunked_vs_naive_demo -- --ignored --nocapture
    /// Min-of-3 wall time for the rayon-chunked `build` vs a naive per-block
    /// unchunked two-pass contraction (the pre-restructure algorithm, same
    /// code path exercised for correctness by
    /// `df_j_chunked_matches_naive_contraction`) on benzene/cc-pVDZ with
    /// cc-pVDZ-RI aux — large enough (na=132, naux~450) that the aux
    /// dimension spans several rayon chunks, unlike the 24-bf water fixture
    /// used by the other unit tests.
    #[test]
    #[ignore]
    fn df_j_timing_chunked_vs_naive_demo() {
        use std::time::Instant;
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = obs.nbasis();

        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                d[(i, j)] = 0.01 * (((i * 7 + j * 3) % 11) as f64);
            }
        }
        let d = 0.5 * (&d + &d.t());

        let mut dfj = DfJ::new(op, &obs, &dfbs, usize::MAX).unwrap();
        let naux = dfj.source.naux();
        println!("benzene/cc-pVDZ: nbf={n}, naux={naux}");

        // "After": current rayon-chunked build.
        let mut best_after = f64::MAX;
        for _ in 0..3 {
            let mut j = Array2::zeros((n, n));
            let t0 = Instant::now();
            dfj.build(&d, &mut j).unwrap();
            best_after = best_after.min(t0.elapsed().as_secs_f64());
        }

        // "Before": naive per-block, unchunked two-pass contraction (the
        // pre-restructure serial GEMV chain this task replaced).
        let d_flat = d.view().into_shape_with_order(n * n).unwrap();
        let mut best_before = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut d_p_ref = ndarray::Array1::<f64>::zeros(naux);
            dfj.source
                .for_each_block(|blk| {
                    let b = blk.data.shape()[0];
                    let flat = blk.data.into_shape_with_order((b, n * n)).unwrap();
                    let part = flat.dot(&d_flat);
                    d_p_ref
                        .slice_mut(ndarray::s![blk.p0..blk.p0 + b])
                        .assign(&part);
                    Ok(())
                })
                .unwrap();
            let c_p_ref = dfj.solve_metric(&d_p_ref).unwrap();
            let mut j_ref = Array2::<f64>::zeros((n, n));
            {
                let mut j_flat = j_ref.view_mut().into_shape_with_order(n * n).unwrap();
                dfj.source
                    .for_each_block(|blk| {
                        let b = blk.data.shape()[0];
                        let flat = blk.data.into_shape_with_order((b, n * n)).unwrap();
                        let c_blk = c_p_ref.slice(ndarray::s![blk.p0..blk.p0 + b]);
                        let contrib = flat.t().dot(&c_blk);
                        j_flat += &contrib;
                        Ok(())
                    })
                    .unwrap();
            }
            best_before = best_before.min(t0.elapsed().as_secs_f64());
        }

        println!(
            "DF-J build, benzene/cc-pVDZ (min-of-3): naive={:.4}s  chunked={:.4}s  speedup={:.2}x",
            best_before,
            best_after,
            best_before / best_after
        );
    }

    /// Pair-screened DF-J fixture: a six-carbon chain in def2-SVP with the JK-fit
    /// aux basis, screened at `thresh` (loose enough that pairs ARE dropped).
    struct PairFixture {
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        mol: Molecule,
        op: Operator,
    }

    fn pair_fixture() -> PairFixture {
        let mol = alkane(6);
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        PairFixture {
            obs,
            dfbs,
            mol,
            op: Operator::coulomb(),
        }
    }

    impl PairFixture {
        fn dfj(&self, budget: usize, thresh: f64) -> DfJ<'static> {
            DfJ::new_for_jk(
                self.op,
                &self.mol,
                &self.obs,
                &self.dfbs,
                budget,
                None,
                thresh,
                RiJPrecision::F64,
                DeviceSite::plain(self.obs.nbasis()),
            )
            .unwrap()
        }
    }

    /// `kept[μ][ν]` for the screen's stored pairs, symmetric.
    fn kept_mask(screen: &PairScreen, n: usize) -> Array2<bool> {
        let mut m = Array2::from_elem((n, n), false);
        for &(mu, nu) in screen.cols() {
            m[(mu as usize, nu as usize)] = true;
            m[(nu as usize, mu as usize)] = true;
        }
        m
    }

    /// Dense RI-J from the one-shot `eri3_tensor`, over the pairs `mask` admits:
    /// `d_P = Σ B[P,μν] D[μν]`, `c = V⁻¹ d`, `J = Σ_P B[P] c_P`. Returns `(J, c)`.
    fn dense_rij(
        dfj: &DfJ<'_>,
        b: &ndarray::Array3<f64>,
        d: &Array2<f64>,
        mask: &Array2<bool>,
    ) -> (Array2<f64>, Array1<f64>) {
        let (naux, n, _) = b.dim();
        let dm = Array2::from_shape_fn((n, n), |(i, k)| if mask[(i, k)] { d[(i, k)] } else { 0.0 });
        let d_p = Array1::from_shape_fn(naux, |p| (&b.index_axis(ndarray::Axis(0), p) * &dm).sum());
        let c = dfj.solve_metric(&d_p).unwrap();
        let mut j = Array2::<f64>::zeros((n, n));
        for p in 0..naux {
            j.scaled_add(c[p], &b.index_axis(ndarray::Axis(0), p));
        }
        j.zip_mut_with(mask, |x, &k| {
            if !k {
                *x = 0.0;
            }
        });
        (j, c)
    }

    /// The stored rows are the unscreened integrals, bit for bit, at exactly
    /// `ncols · naux · 8` bytes, and J is the dense contraction restricted to
    /// the kept pairs (to summation-order rounding).
    #[test]
    fn pair_screened_j_is_the_dense_contraction_over_the_kept_pairs() {
        let f = pair_fixture();
        let mut dfj = f.dfj(usize::MAX, 1e-6);
        let n = f.obs.nbasis();
        let b = ferric_integrals::threeindex::eri3_tensor(f.op, &f.obs, &f.dfbs).unwrap();
        let (data, screen) = dfj.source.pair_screened().expect("pair-screened tier");
        assert!(
            screen.ncols() < screen.total_pairs(),
            "nothing dropped: a vacuous fixture"
        );
        assert_eq!(
            data.len() * 8,
            ThreeIndexSource::pair_screened_bytes(f.dfbs.nbasis(), screen)
        );
        for (k, &(mu, nu)) in screen.cols().iter().enumerate() {
            for p in 0..f.dfbs.nbasis() {
                assert_eq!(
                    data[(p, k)].to_bits(),
                    b[(p, mu as usize, nu as usize)].to_bits(),
                    "stored (P={p}|{mu},{nu}) differs from the unscreened integral"
                );
            }
        }
        let mask = kept_mask(screen, n);
        let d = dense_density(n, false);
        let (j_ref, _) = dense_rij(&dfj, &b, &d, &mask);
        let mut j = Array2::<f64>::zeros((n, n));
        dfj.build(&d, &mut j).unwrap();
        let scale = j_ref.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let err = (&j - &j_ref).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(
            err <= 1e-12 * scale,
            "max |J - J_ref| = {err:e} (scale {scale:e})"
        );
        assert!(mask.iter().zip(j.iter()).all(|(&k, &x)| k || x == 0.0));
    }

    /// Every dropped pair's unscreened J obeys the documented bound
    /// `|J_μν| <= thresh · Σ_P |c_P| · Q_P / max_P Q_P`.
    #[test]
    fn dropped_pairs_obey_the_schwarz_bound() {
        let f = pair_fixture();
        let thresh = 1e-6;
        let dfj = f.dfj(usize::MAX, thresh);
        let n = f.obs.nbasis();
        let b = ferric_integrals::threeindex::eri3_tensor(f.op, &f.obs, &f.dfbs).unwrap();
        let (_, screen) = dfj.source.pair_screened().expect("pair-screened tier");
        let kept = kept_mask(screen, n);
        let all = Array2::from_elem((n, n), true);
        let d = dense_density(n, true);
        let (j_full, c) = dense_rij(&dfj, &b, &d, &all);
        let q = coulomb_metric_2c(f.op, &f.dfbs)
            .unwrap()
            .diag()
            .mapv(|x| x.abs().sqrt());
        let q_max = q.iter().fold(0.0_f64, |m, &x| m.max(x));
        let bound = thresh
            * c.iter()
                .zip(&q)
                .map(|(c, q)| c.abs() * q / q_max)
                .sum::<f64>();
        let mut worst = 0.0_f64;
        for ((i, k), &x) in j_full.indexed_iter() {
            if !kept[(i, k)] {
                worst = worst.max(x.abs());
            }
        }
        assert!(
            worst > 0.0,
            "no dropped pair carries any J: a vacuous check"
        );
        assert!(
            worst <= bound,
            "dropped |J| {worst:e} exceeds the bound {bound:e}"
        );
    }

    /// `pair_thresh <= 0` keeps every pair and gives the unscreened build's bits.
    #[test]
    fn zero_pair_threshold_is_byte_identical_to_the_unscreened_build() {
        let f = pair_fixture();
        let n = f.obs.nbasis();
        let d = dense_density(n, false);
        let mut off = f.dfj(usize::MAX, 0.0);
        assert!(off.source.pair_screened().is_none());
        let mut plain = DfJ::new(f.op, &f.obs, &f.dfbs, usize::MAX).unwrap();
        let (mut a, mut z) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        off.build(&d, &mut a).unwrap();
        plain.build(&d, &mut z).unwrap();
        assert!(a
            .iter()
            .zip(z.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// The in-core decision is made on the COMPRESSED size: a budget between
    /// the compressed and the packed footprint keeps the screened tensor in
    /// core, while the unscreened one cannot stay there.
    #[test]
    fn in_core_decision_uses_the_compressed_size() {
        let f = pair_fixture();
        let (naux, n) = (f.dfbs.nbasis(), f.obs.nbasis());
        let screen = f
            .dfj(usize::MAX, 1e-6)
            .source
            .pair_screened()
            .unwrap()
            .1
            .clone();
        let compressed = ThreeIndexSource::pair_screened_bytes(naux, &screen);
        let packed = naux * n * (n + 1) / 2 * 8;
        assert!(compressed < packed);
        let budget = (compressed + packed) / 2;
        let screened = f.dfj(budget, 1e-6);
        assert!(
            screened.source.pair_screened().is_some(),
            "compressed tensor left core"
        );
        let unscreened = f.dfj(budget, 0.0);
        assert!(unscreened.source.pair_screened().is_none());
        assert!(
            !unscreened.source.is_incore() && !unscreened.source.is_packed_incore_for_test(),
            "the full tensor should not fit this budget"
        );
    }

    /// Catches: the CPU f32 error factors drifting from the device kernel's
    /// (`dfj-pack`, the same f32-matrix f64-vector model).
    #[cfg(feature = "gpu")]
    #[test]
    fn f32_error_factors_are_the_device_kernels() {
        for k in [1usize, 300, 6555, 262_450] {
            assert_eq!(
                dfj_f32_d_error_factor(k),
                crate::df_j_gpu::d_error_factor_mixed(k)
            );
            assert_eq!(
                dfj_f32_j_error_factor(k),
                crate::df_j_gpu::j_error_factor_mixed(k)
            );
        }
    }

    /// Catches: a pass-2 tile loop that skips or repeats a column, reads `y`'s
    /// old contents, or reorders the rows of an element's sum (the result must
    /// be the sequential row-ascending f64 sum, bit for bit).
    #[test]
    fn f32_rows_t_dot_is_the_sequential_row_sum() {
        let (rows, cols) = (5usize, 2 * F32_PASS2_TILE + 37);
        let b: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 1.0e-3)
            .collect();
        let c: Vec<f64> = (0..rows).map(|r| 0.3 - 0.17 * r as f64).collect();
        let mut y = vec![f64::NAN; cols];
        f32_rows_t_dot(&b, cols, &c, &mut y);
        for (k, got) in y.iter().enumerate() {
            let mut want = f64::from(b[k]) * c[0];
            for (r, &cr) in c.iter().enumerate().skip(1) {
                want += f64::from(b[r * cols + k]) * cr;
            }
            assert_eq!(got.to_bits(), want.to_bits(), "column {k}");
        }
        let mut y0 = vec![f64::NAN; cols];
        f32_rows_t_dot(&[], cols, &[], &mut y0);
        assert!(y0.iter().all(|&v| v == 0.0), "an empty chunk must zero y");
    }
}
