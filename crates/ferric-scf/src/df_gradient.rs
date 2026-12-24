//! Nuclear gradients of density-fitted (RI) Coulomb and exchange energies.
//!
//! The SCF builds J with [`crate::df_j::DfJ`] (RI-J by default in every KS-DFT
//! run), ω = 0 exchange with [`crate::df_k::DfK`] when `df_k_aux` resolves to
//! a basis, and range-separated exchange ALWAYS through an erfc/erf `DfK`
//! pair. The energy those builders produce is a different function of the
//! nuclear coordinates than the exact four-centre energy, so its gradient
//! must differentiate the fitted integrals, the auxiliary basis centres and
//! the fitting metric. Pairing an RI energy with the exact four-centre
//! gradient (what every gradient entry point did before this module) leaves
//! the optimizer converging to a point that is not stationary on the energy
//! it reports.
//!
//! ## Energies differentiated
//!
//! With `(P|μν)` the raw three-centre integrals and `V_PQ = (P|Q)` the
//! two-centre metric of the SAME operator the energy used:
//!
//! * RI-J (Coulomb metric, full Cholesky inverse, as in `DfJ`):
//!   `E_J = ½ dᵀ V⁻¹ d`, `d_P = Σ_μν (P|μν) D_μν`. With `c = V⁻¹ d`,
//!   `∂E_J = Σ_P c_P Σ_μν D_μν ∂(P|μν) − ½ cᵀ ∂V c`.
//! * RI-K, one channel per density `D_s = X_s X_sᵀ` with energy weight `α_s`
//!   (`α = −c_K/4` for a closed-shell total density, `−c_K/2` per spin for
//!   UHF/ROHF): `E_K = Σ_s α_s Σ_ij L^s_ij · M L^s_ij`,
//!   `L^s_{P,ij} = Σ_μν X_μi (P|μν) X_νj`, `M` the metric (pseudo-)inverse
//!   `DfK` applies (`MᵀM` of its dressing factor: `V⁻¹` through Cholesky
//!   when no mode is cut, else `V^{-1/2}·V^{-1/2}` with its eigenvalue cut). The
//!   three-centre weight is `2 α_s X_s Γ^s_P X_sᵀ`, `Γ^s = M L^s`; the
//!   two-centre weight is the derivative of `M` contracted with
//!   `Y = Σ_s α_s Σ_ij L^s_ij L^s_ijᵀ`.
//!
//! These are the standard DF-SCF gradient expressions (Eichkorn, Treutler, Öhm,
//! Häser & Ahlrichs, Chem. Phys. Lett. 240, 283 (1995) for RI-J; Weigend, Kattannek
//! & Ahlrichs, J. Chem. Phys. 130, 164106 (2009) for RI-K), the orbital
//! response being carried as usual by the energy-weighted density in the
//! one-electron Pulay term. A numpy prototype of exactly these contractions
//! reproduces `pyscf.df.grad.rhf`/`uhf` to 2e-11 / 1.4e-10 Ha/Bohr.
//!
//! ## The truncated exchange metric
//!
//! When a mode would be cut, `DfK` builds `V^{-1/2}` from `eigh(V)` (its
//! Cholesky route is taken only when it certifies that no mode is cut, and
//! then fits the same `V⁻¹`) and DROPS modes with eigenvalue
//! below the cut of `crate::df_k::metric_lindep_cut` (nominally 1e-10, moved
//! into a spectral gap when an eigenvalue lies within rounding of it; this
//! gradient applies the same rule to the same `eigh`); the long-range erf metric
//! with a JK-fit basis always has such modes (17 of 113 for water /
//! def2-universal-jkfit at ω = 0.3). The energy is then `E(M)` with the
//! spectral function `M = f(V)`, `f(λ) = 1/λ` above the cut, `0` below. Its
//! exact derivative is the Daleckii–Krein formula
//! `∂M = U (F ∘ Uᵀ ∂V U) Uᵀ` with the divided differences
//! `F_kl = (f(λ_k) − f(λ_l)) / (λ_k − λ_l)` (`−1/(λ_k λ_l)` when both modes are
//! kept, which reduces to the familiar `−M ∂V M`), i.e. it includes the
//! rotation of kept modes into dropped ones, which the plain `−M ∂V M` misses.
//! Prototype, water/6-31G, fixed density, with a threshold that sits in a
//! clean spectral gap: Daleckii–Krein matches finite differences to 2e-8,
//! the plain formula is 5e-5 off.
//!
//! In floating point, however, modes whose eigenvalue sits just above the
//! cut are noise-dominated: `Γ_k = (Uᵀ L)_k / λ_k` carries the integrals'
//! absolute error divided by λ_k (1e-14 / 1e-10 at libint's precision), so an
//! exactly-evaluated derivative of the 1e-10-truncated energy is off by ~5e-6
//! Ha/Bohr (prototype, erf ω = 0.3, water 6-31G and cc-pVDZ) even though the
//! ENERGY is smooth to ~1e-10 Ha, because those modes carry almost no energy
//! (the whole [1e-10, 1e-7) band holds 1.0e-9 Ha there). The gradient
//! therefore applies the Daleckii–Krein formula with a noise floor
//! `DFK_GRADIENT_NOISE_FLOOR` (1e-7): modes the energy kept below that floor
//! are differentiated as if dropped. The residual is exactly the derivative
//! of the energy held in that band. MEASURED (prototype, central FD of the
//! 1e-10-truncated energy): floor 1e-10 → 5.0e-6 / 4.1e-6, floor 1e-7 →
//! 1.2e-8 / 2.7e-9 Ha/Bohr (6-31G / cc-pVDZ). The band energy is computed on
//! every call and a warning is printed when it exceeds
//! `NOISE_BAND_ENERGY_WARN`, so a system where the band is NOT negligible
//! cannot pass silently. The Coulomb and erfc metrics of these systems have
//! no eigenvalue below ~1e-5, so for them the floor changes nothing and the
//! formula is the exact `−M ∂V M` one.
//!
//! RI-J uses the full Cholesky inverse (no truncation), exactly as `DfJ`.
//!
//! ## Memory
//!
//! The raw `(P|μν)` tensor is read once, so it is never stored: it is
//! computed one aux-shell-aligned block at a time (at most
//! [`GRADIENT_3C_BLOCK_CAP_BYTES`]
//! and a quarter of the budget), contracted into `d_P` / `L^s`, and freed.
//! Resident beside that block: the `(naux, m_s²)` exchange intermediates per
//! channel (`m_s` = density rank, i.e. the occupied count), a handful of
//! `(naux, naux)` metric matrices, and per rayon worker one `(n_P, nao, nao)`
//! weight slab for the current auxiliary shell. All are charged to the global
//! memory pool before allocation.
//!
//! ## MPI
//!
//! The SCF stripes the aux band of `DfJ`/`DfK` across ranks; this gradient
//! does NOT. Every rank computes the full, identical gradient from the full
//! aux range (a gradient is evaluated once per geometry, not per SCF
//! iteration), so it is correct under MPI but its memory does not shrink with
//! rank count.

mod deriv3c;

use crate::df_j::RiJPrecision;
use crate::df_k::metric_lindep_cut;
use crate::raw_handoff::KeptRaw;
use crate::result::DfJkRoute;
use crate::screening::SchwarzBounds;
use ferric_core::linalg::par_gemm;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::pair_screen::aux_schwarz_max;
use ferric_integrals::three_index_source::{PairScreen, ThreeIndexSource};
use ferric_integrals::threeindex::coulomb_metric_2c;
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis};
use ndarray_linalg::cholesky::{FactorizeC, SolveC};
use ndarray_linalg::{Eigh, UPLO};
use rayon::prelude::*;

/// Metric eigenvalue below which the exchange GRADIENT treats a mode as
/// dropped, even when the energy (cut by `crate::df_k::metric_lindep_cut`) kept it. See
/// the module doc: the modes in `[1e-10, 1e-7)` are noise-dominated in the
/// derivative but hold ~1e-9 Ha of energy.
pub const DFK_GRADIENT_NOISE_FLOOR: f64 = 1e-7;

/// Warn when the exchange energy held by metric modes in the noise band
/// `[energy cut, DFK_GRADIENT_NOISE_FLOOR)` exceeds this (Ha): the
/// gradient's residual against the energy is the derivative of that band.
pub const NOISE_BAND_ENERGY_WARN: f64 = 1e-6;

/// Relative cut on the eigenvalues of an AO density when factoring it as
/// `D = X Xᵀ` (a density from an SCF is `C n Cᵀ` with `n ≥ 0`).
const DENSITY_FACTOR_REL_CUT: f64 = 1e-12;

/// One density-fitted exchange channel: an AO density `D_s` and the weight
/// `α_s` of `Σ_μνλσ D_μν D_λσ (μλ|νσ)_fit` in the energy.
pub struct DfKChannel<'a> {
    /// The AO density `D_s`, `nao x nao`; must be positive semidefinite.
    pub density: &'a Array2<f64>,
    /// The channel weight `α_s` in the energy expression above.
    pub alpha: f64,
}

/// Factor a positive-semidefinite AO density as `D = X Xᵀ`.
///
/// Works for any SCF density (`C n Cᵀ`, `n ≥ 0`), including fractional
/// (smeared) occupations, where the occupied MOs alone would not reproduce
/// `D`. A clearly negative eigenvalue means `D` is not an SCF density and is a
/// hard error rather than a silently wrong exchange gradient.
pub(crate) fn density_factor(d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let n = d.nrows();
    let (evals, evecs) = d
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("DF-K gradient: density eigh failed: {e}")))?;
    let scale = evals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if scale == 0.0 {
        return Ok(Array2::zeros((n, 0)));
    }
    let cut = DENSITY_FACTOR_REL_CUT * scale;
    if let Some(&neg) = evals.iter().find(|&&v| v < -1e-8 * scale) {
        return Err(FerricError::General(format!(
            "DF-K gradient: density has eigenvalue {neg:.3e} (max |λ| {scale:.3e}); \
             an SCF density is positive semidefinite"
        )));
    }
    let keep: Vec<usize> = (0..evals.len()).filter(|&k| evals[k] > cut).collect();
    let mut x = Array2::<f64>::zeros((n, keep.len()));
    for (col, &k) in keep.iter().enumerate() {
        let s = evals[k].sqrt();
        for r in 0..n {
            x[(r, col)] = evecs[(r, k)] * s;
        }
    }
    Ok(x)
}

/// Gradient of `½ Tr[D K_fit(D)]` at fixed D for ANY symmetric `d`, under
/// the fit [`df_jk_gradient`] differentiates.
///
/// The exchange channels need positive-semidefinite densities (they are
/// factored as `X Xᵀ`); a response or Z-vector density is indefinite. With
/// the eigen-split `d = P − N` (`P, N ⪰ 0`) and `Q` the quadratic form,
/// `Q(P − N) = 2Q(P) + 2Q(N) − Q(P + N)`, and `P`, `N`, `P + N = |d|` are
/// all PSD, so the energy is three channels with weights `1, 1, −½`. A PSD
/// `d` (no eigenvalue below `−1e-8·max|λ|`, the factorization's own
/// tolerance) stays the single channel `(d, ½)`, bit-identical to calling
/// [`df_jk_gradient`] with it.
pub fn df_k_gradient_any(
    natoms: usize,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    d: &Array2<f64>,
    budget_bytes: usize,
) -> Result<Array2<f64>, FerricError> {
    let (evals, evecs) = d
        .eigh(UPLO::Upper)
        .map_err(|e| FerricError::Lapack(format!("DF-K gradient: density eigh failed: {e}")))?;
    let scale = evals.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if evals.iter().all(|&v| v >= -1e-8 * scale) {
        let ch = [DfKChannel {
            density: d,
            alpha: 0.5,
        }];
        return df_jk_gradient(natoms, obs, dfbs, op, None, &ch, budget_bytes);
    }
    let part = |keep: &dyn Fn(f64) -> bool| -> Array2<f64> {
        let mut m = Array2::<f64>::zeros(d.dim());
        for (k, &lam) in evals.iter().enumerate() {
            if keep(lam) {
                let v = evecs.column(k);
                let vv = v.insert_axis(ndarray::Axis(1));
                m.scaled_add(lam.abs(), &vv.dot(&vv.t()));
            }
        }
        m
    };
    let (p, n) = (part(&|l| l > 0.0), part(&|l| l < 0.0));
    let abs = &p + &n;
    let ch = [
        DfKChannel {
            density: &p,
            alpha: 1.0,
        },
        DfKChannel {
            density: &n,
            alpha: 1.0,
        },
        DfKChannel {
            density: &abs,
            alpha: -0.5,
        },
    ];
    df_jk_gradient(natoms, obs, dfbs, op, None, &ch, budget_bytes)
}

/// Largest raw `(P|μν)` block the gradient's one-pass contraction holds.
///
/// The block is transient (computed, contracted, freed), so width only trades
/// load balance across the aux shells of one `eri3_block` call against
/// memory; the values do not depend on it. 512 MiB is 127 aux rows at
/// nao = 724.
pub const GRADIENT_3C_BLOCK_CAP_BYTES: usize = 512 * 1024 * 1024;

/// Aux rows per one-pass block: [`GRADIENT_3C_BLOCK_CAP_BYTES`] or a quarter
/// of the budget, whichever is smaller, and at least one row (a whole shell
/// is always admitted by [`aux_shell_blocks`]).
fn gradient_block_rows(nao: usize, budget_bytes: usize) -> usize {
    let row = nao.saturating_mul(nao).saturating_mul(8).max(1);
    ((budget_bytes / 4).min(GRADIENT_3C_BLOCK_CAP_BYTES) / row).max(1)
}

/// Split the aux functions into contiguous `[p0, p1)` blocks of whole shells,
/// each at most `max_rows` rows unless a single shell is wider. Never splitting
/// a shell keeps `eri3_block` from computing a straddling shell twice.
fn aux_shell_blocks(offsets: &[usize], dims: &[usize], max_rows: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut start: Option<usize> = None;
    let mut end = 0;
    for (&off, &dim) in offsets.iter().zip(dims) {
        match start {
            Some(p0) if off + dim - p0 > max_rows => {
                blocks.push((p0, end));
                start = Some(off);
            }
            None => start = Some(off),
            _ => {}
        }
        end = off + dim;
    }
    if let Some(p0) = start {
        blocks.push((p0, end));
    }
    blocks
}

/// The `[p0, p1)` aux blocks of the one pass under `budget_bytes`.
fn pass_blocks(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    budget_bytes: usize,
) -> Vec<(usize, usize)> {
    aux_shell_blocks(
        dfbs.shell_offsets(),
        dfbs.shell_dims(),
        gradient_block_rows(obs.nbasis(), budget_bytes),
    )
}

/// Bytes of the widest unpacked `(b, nao, nao)` block of the one pass: what
/// it holds while computing a block, or while unpacking a packed kept tensor.
#[doc(hidden)]
pub fn pass_block_bytes(obs: &PreparedBasis, dfbs: &PreparedBasis, budget_bytes: usize) -> usize {
    let n = obs.nbasis();
    pass_blocks(obs, dfbs, budget_bytes)
        .iter()
        .map(|&(p0, p1)| p1 - p0)
        .max()
        .unwrap_or(0)
        .saturating_mul(n)
        .saturating_mul(n)
        .saturating_mul(8)
}

/// An upper bound on [`pass_block_bytes`] from the shapes alone (a block can
/// exceed its row target by less than one aux shell, < 32 functions).
pub(crate) fn pass_block_bytes_upper_bound(nao: usize, naux: usize, budget_bytes: usize) -> usize {
    (gradient_block_rows(nao, budget_bytes) + 32)
        .min(naux)
        .saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(8)
}

/// Debit the memory pool for the gradient's intermediates (`bytes`) and,
/// when a kept tensor is read by unpacking (`unpack_block` > 0), its one
/// unpacked block. With a kept tensor held, a pool that cannot take both
/// beside it gets the tensor back first (dropped, so the pass recomputes and
/// reserves its block itself, exactly as without it); otherwise this is the
/// hard reservation it always was. Returns whether the block is covered.
fn charge_intermediates<'s>(
    bytes: usize,
    unpack_block: usize,
    raw: Option<RawRead<'s>>,
) -> Result<(ferric_core::memory::pool::Reservation, Option<RawRead<'s>>), FerricError> {
    const LABEL: &str = "DF-JK gradient metric + exchange intermediates";
    if let Some(kept) = raw {
        let with_block = bytes.saturating_add(unpack_block);
        if let Some(r) = ferric_core::memory::pool::try_reserve_global(LABEL, with_block) {
            return Ok((r, Some(kept)));
        }
        drop(kept);
        crate::raw_handoff::note(
            "kept tensor not read: the pool cannot hold the gradient intermediates beside it",
        );
    }
    Ok((
        ferric_core::memory::pool::reserve_global(LABEL, bytes)?,
        None,
    ))
}

/// The raw `(P|μν)` a gradient pass reads instead of recomputing it: a
/// tensor the SCF kept ([`crate::raw_handoff`], owned and freed with the
/// pass), or one a live RI-J builder holds (borrowed: the J/K response of a
/// correlated gradient, [`crate::response_jk`]). Either holds exactly the
/// `eri3_block` values for the pass's bases and operator.
// One short-lived value per gradient pass; boxing would add an allocation
// at every construction site for no gain.
#[allow(clippy::large_enum_variant)]
pub(crate) enum RawRead<'a> {
    Kept(KeptRaw),
    Held(&'a ThreeIndexSource),
}

impl RawRead<'_> {
    fn source(&self) -> &ThreeIndexSource {
        match self {
            RawRead::Kept(k) => k.source(),
            RawRead::Held(s) => s,
        }
    }
}

thread_local! {
    /// `eri3_block` calls made by `dfg:3c-pass` on this thread (test observable).
    static DFG_3C_BLOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Metric `eigh`s computed by the DF-K gradient on this thread (test observable).
    static DFG_METRIC_EIGHS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// DF-K gradient passes that took the full-rank Cholesky route on this
    /// thread (test observable).
    static DFG_CHOLESKY_ROUTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test override: build the DF-K metric weights in the eigenbasis even
    /// when no mode is dropped (the reference the Cholesky route is checked
    /// against).
    static DFG_FORCE_EIGEN_ROUTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test hook: solve the full-rank route's `V Γ = L` with the replaced
    /// `dpotrs` schedule (`CholeskyFactor::solve_by_dpotrs`), the oracle of
    /// the in-place blocked solve.
    static DFG_DPOTRS_SOLVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Metric `eigh`s the DF-K gradient skipped on this thread because the
    /// shifted Cholesky test certified the metric (test observable).
    static DFG_METRIC_CERTIFIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The RI-J half of the 3-center derivative pass, `Σ_P c_P Σ_μν D_μν ∂(P|μν)`,
/// under the process pool. Test hook: its admission is tested in a binary of
/// its own, because the test installs that pool.
#[doc(hidden)]
pub fn dfg_3c_j_pass_for_test(
    natoms: usize,
    ints: (&PreparedBasis, &PreparedBasis, Operator),
    c: &ndarray::Array1<f64>,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let w = deriv3c::SlabWeights {
        j: Some((c, d)),
        factors: &[],
        gammas: &[],
    };
    deriv3c::three_center_deriv_pass(natoms, ints, &w)
}

/// How many DF-K gradient passes took the full-rank Cholesky route on this
/// thread so far. Test hook.
#[doc(hidden)]
pub fn dfg_cholesky_routes_for_test() -> usize {
    DFG_CHOLESKY_ROUTES.with(std::cell::Cell::get)
}

/// Run `f` with every DF-K gradient pass on this thread building its metric
/// weights in the eigenbasis (the route kept for dropped modes), whether or
/// not a mode is dropped. Test hook: the reference of the Cholesky route.
#[doc(hidden)]
pub fn with_dfg_eigen_route_for_test<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DFG_FORCE_EIGEN_ROUTE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(DFG_FORCE_EIGEN_ROUTE.with(|c| c.replace(true)));
    f()
}

fn dfg_force_eigen_route() -> bool {
    DFG_FORCE_EIGEN_ROUTE.with(std::cell::Cell::get)
}

/// Run `f` with the full-rank route's metric solve done by the replaced
/// `dpotrs` schedule (a transposed copy, `dpotrs_` at the serial-section BLAS
/// count, a copy back) on this thread: the oracle the in-place blocked solve
/// is tested against. Test hook.
#[doc(hidden)]
pub fn with_dfg_dpotrs_solve_for_test<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DFG_DPOTRS_SOLVE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(DFG_DPOTRS_SOLVE.with(|c| c.replace(true)));
    f()
}

/// Does every eigenvalue of `v` lie at or above [`DFK_GRADIENT_NOISE_FLOOR`],
/// so that the gradient drops no metric mode, decided without `eigh`?
///
/// The energy's cut never exceeds `LINDEP_CUT_WINDOW · DFK_LINDEP_THRESH`
/// (1e-8, `crate::df_k::metric_lindep_cut`), so the gradient's own floor
/// `τ_g = max(cut, 1e-7)` is always `1e-7`. By Sylvester's law of inertia
/// `V − sI` is positive definite iff `λ_min(V) > s`; `dpotrf` succeeding on
/// it shows that for `V − sI + E` with `‖E‖ ≲ c · n · ε · ‖V‖`. With
/// `s = crate::df_k::certified_eigenvalue_floor(τ_g, n, ‖V‖_∞)` (the factor-2,
/// `(100 + n) ε ‖V‖_∞` margin of DF-K's own Cholesky certificate) a success
/// implies `λ_min ≥ τ_g` far outside that rounding. A metric with a mode in
/// `[τ_g, s)` fails the test and takes `eigh` as before (only slower).
/// MEASURED cost: one `dpotrf` (`n³/3` flops) against `dsyevd`.
pub(crate) fn gradient_metric_full_rank(v: &Array2<f64>) -> bool {
    const _: () = assert!(
        crate::df_k::LINDEP_CUT_WINDOW * crate::df_k::DFK_LINDEP_THRESH <= DFK_GRADIENT_NOISE_FLOOR
    );
    let n = v.nrows();
    let v_inf = v
        .rows()
        .into_iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0f64, f64::max);
    if !v_inf.is_finite() || n == 0 {
        return false;
    }
    let shift = crate::df_k::certified_eigenvalue_floor(DFK_GRADIENT_NOISE_FLOOR, n, v_inf);
    let mut shifted = v.clone();
    for k in 0..n {
        shifted[(k, k)] -= shift;
    }
    with_blas_threads(opt_in_blas_threads(), || {
        shifted.factorizec(UPLO::Lower).is_ok()
    })
}

/// Metric `eigh`s skipped because [`gradient_metric_full_rank`] certified
/// the metric on this thread (test observable).
#[doc(hidden)]
pub fn dfg_metric_certified_for_test() -> usize {
    DFG_METRIC_CERTIFIED.with(std::cell::Cell::get)
}

/// `S += α A Aᵀ` for a row-major `(n, k)` `A`, on the LOWER triangle of the
/// row-major `(n, n)` `s` (the upper triangle is not written), by one `dsyrk`
/// at the serial-section BLAS thread count.
fn syrk_lower_accumulate(alpha: f64, a: &Array2<f64>, s: &mut Array2<f64>) {
    // A row-major (n, k) buffer is the column-major (k, n) matrix Aᵀ, lda = k.
    // dsyrk 'T' on it forms (Aᵀ)ᵀ Aᵀ = A Aᵀ.
    let (n, k) = a.dim();
    assert_eq!(s.dim(), (n, n), "syrk_lower_accumulate: output shape");
    if n == 0 || k == 0 {
        return;
    }
    let a = a.as_standard_layout();
    let a_slice = a.as_slice().expect("standard layout is contiguous");
    let s_slice = s
        .as_slice_mut()
        .expect("syrk_lower_accumulate: output must be row-major contiguous");
    let (n_i, k_i, lda) = (n as i32, k as i32, k as i32);
    let beta = 1.0f64;
    // Column-major 'U' of C is its row-major lower triangle.
    with_blas_threads(opt_in_blas_threads(), || {
        // SAFETY: `a_slice` holds n·k f64 (column-major k × n, lda = k);
        // `s_slice` holds n·n (ldc = n); no aliasing; every dimension fits
        // i32 for any auxiliary basis and exchange rank (naux, m² < 2³¹).
        unsafe {
            ferric_core::blas_ffi::dsyrk_(
                c"U".as_ptr().cast::<u8>(),
                c"T".as_ptr().cast::<u8>(),
                &n_i,
                &k_i,
                &alpha,
                a_slice.as_ptr(),
                &lda,
                &beta,
                s_slice.as_mut_ptr(),
                &n_i,
            );
        }
    });
}

/// How many auxiliary-metric `eigh`s the DF-K gradient has computed on this
/// thread so far (0 added by a pass that reused the SCF's). Test hook.
#[doc(hidden)]
pub fn dfg_metric_eighs_computed_for_test() -> usize {
    DFG_METRIC_EIGHS.with(std::cell::Cell::get)
}

/// How many raw `(P|μν)` blocks the DF gradient's one pass has COMPUTED on
/// this thread so far (0 added by a pass that read a kept tensor). Test hook.
#[doc(hidden)]
pub fn dfg_3c_blocks_computed_for_test() -> usize {
    DFG_3C_BLOCKS.with(std::cell::Cell::get)
}

/// `d̃_P = Σ_{(μν) kept} (P|μν) D_μν` over the stored columns of a
/// pair-screened tensor (`data`: `(naux, screen.ncols())`, the full aux
/// range): the same `d_P` the SCF's J pass formed, a dropped pair
/// contributing zero. An off-diagonal column stands for `(μν)` and `(νμ)`,
/// so its weight is `D_μν + D_νμ`.
fn screened_d_p(data: ArrayView2<'_, f64>, screen: &PairScreen, d: &Array2<f64>) -> Array1<f64> {
    let w: Vec<f64> = screen
        .cols()
        .iter()
        .map(|&(mu, nu)| {
            let (mu, nu) = (mu as usize, nu as usize);
            if mu == nu {
                d[(mu, mu)]
            } else {
                d[(mu, nu)] + d[(nu, mu)]
            }
        })
        .collect();
    let vals: Vec<f64> = (0..data.nrows())
        .into_par_iter()
        .map(|q| {
            data.row(q)
                .iter()
                .zip(w.iter())
                .map(|(a, c)| a * c)
                .sum::<f64>()
        })
        .collect();
    Array1::from(vals)
}

/// `d` with every pair the screen dropped set to zero (both triangles). The
/// three-centre derivative pass contracts this density, so it differentiates
/// exactly the integrals the screened energy kept.
fn density_on_kept_pairs(d: &Array2<f64>, screen: &PairScreen) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros(d.dim());
    for &(mu, nu) in screen.cols() {
        let (mu, nu) = (mu as usize, nu as usize);
        out[(mu, nu)] = d[(mu, nu)];
        out[(nu, mu)] = d[(nu, mu)];
    }
    out
}

/// `d` on the pairs the SCF energy kept: those of the kept tensor's own screen,
/// else of the same screen built here from the metric `v`. `None` when every
/// pair was kept.
fn energy_density(
    d: &Array2<f64>,
    raw: Option<&RawRead<'_>>,
    (op, obs, v): (Operator, &PreparedBasis, &Array2<f64>),
    j_pair_thresh: f64,
) -> Option<Array2<f64>> {
    if let Some((_, screen)) = raw.and_then(|k| k.source().pair_screened()) {
        return Some(density_on_kept_pairs(d, screen));
    }
    crate::df_j::pair_screen_with(op, obs, aux_schwarz_max(v), j_pair_thresh)
        .map(|screen| density_on_kept_pairs(d, &screen))
}

/// The one pass over the raw `(P|μν)`: `d_P = Σ (P|μν) D_μν` for J (`j`:
/// the density and whether the SCF's RI-J tensor was f32) and `L^s_P = Xᵀ
/// (P|··) X` per exchange factor.
///
/// The rows come from `kept` (the SCF's tensor) when given, else they are
/// computed one aux-shell-aligned block at a time and never stored: storing
/// them here (the old `ThreeIndexSource`, in core when it fit the budget)
/// cost the same integrals plus a resident copy of the whole tensor — 7.6 GB
/// packed for danuglipron/def2-SVP (nao 724, naux 3635), the job's peak.
/// Each row's values are the same `eri3_block` writes (write-once per
/// element; the kept tiers hold exactly those), and every row is contracted
/// independently, so the result depends neither on the blocking nor on
/// where the rows came from.
///
/// A kept tensor's unpack block (packed tier) was charged with the
/// intermediates ([`charge_intermediates`]); a computed block is charged here.
fn three_center_pass(
    (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    j: Option<(&Array2<f64>, bool)>,
    factors: &[(Array2<f64>, f64)],
    budget_bytes: usize,
    kept: Option<&ThreeIndexSource>,
) -> Result<(Array1<f64>, Vec<Array2<f64>>), FerricError> {
    let naux = dfbs.nbasis();
    let blocks = pass_blocks(obs, dfbs, budget_bytes);
    // (A recompute is reported where the tensor was not kept or not used.)
    if let Some(s) = kept {
        crate::raw_handoff::note(&format!(
            "dfg:3c-pass reads the SCF's raw tensor ({:.2} GB{})",
            s.kept_f64_bytes().unwrap_or(0) as f64 / 1e9,
            if s.pair_screened().is_some() {
                ", pair-screened"
            } else {
                ""
            }
        ));
        if let Some((data, screen)) = s.pair_screened() {
            let Some((dj, false)) = j else {
                return Err(FerricError::General(
                    "DF gradient: a pair-screened kept tensor serves an f64 J-only pass".into(),
                ));
            };
            if !factors.is_empty() {
                return Err(FerricError::General(
                    "DF gradient: a pair-screened kept tensor cannot feed an exchange pass".into(),
                ));
            }
            return Ok((screened_d_p(data, screen, dj), Vec::new()));
        }
    }
    let block_bytes = if kept.is_some() {
        0
    } else {
        pass_block_bytes(obs, dfbs, budget_bytes)
    };
    let _block_charge = ferric_core::memory::pool::reserve_global(
        "DF-JK gradient 3-index block (computed once, not stored)",
        block_bytes,
    )?;
    let mut d_p = Array1::<f64>::zeros(naux);
    let mut ls: Vec<Array2<f64>> = factors
        .iter()
        .map(|(x, _)| Array2::<f64>::zeros((naux, x.ncols() * x.ncols())))
        .collect();
    let mut scratch = Array3::<f64>::zeros((0, 0, 0));
    for &(p0, p1) in &blocks {
        let computed;
        let data = match kept {
            Some(s) => s.rows_f64(p0, p1, &mut scratch)?,
            None => {
                computed = ferric_integrals::threeindex::eri3_block(op, obs, dfbs, p0, p1)?;
                DFG_3C_BLOCKS.with(|c| c.set(c.get() + 1));
                computed.view()
            }
        };
        let b = p1 - p0;
        if let Some((dj, j_f32)) = j {
            // Disjoint writes per aux row: order-independent, bit-identical.
            let vals: Vec<f64> = (0..b)
                .into_par_iter()
                .map(|q| {
                    let row = data.index_axis(Axis(0), q);
                    if j_f32 {
                        row.iter()
                            .zip(dj.iter())
                            .map(|(&a, c)| f64::from(a as f32) * c)
                            .sum::<f64>()
                    } else {
                        row.iter().zip(dj.iter()).map(|(a, c)| a * c).sum::<f64>()
                    }
                })
                .collect();
            for (q, val) in vals.into_iter().enumerate() {
                d_p[p0 + q] = val;
            }
        }
        for ((x, _), l) in factors.iter().zip(ls.iter_mut()) {
            // L_P = Xᵀ (P|··) X, one (m, m) matrix per aux row.
            let rows: Vec<Array2<f64>> = (0..b)
                .into_par_iter()
                .map(|q| {
                    let bp = data.index_axis(Axis(0), q);
                    let t = bp.dot(x);
                    x.t().dot(&t)
                })
                .collect();
            for (q, lpq) in rows.into_iter().enumerate() {
                // `iter()` is logical (row-major) order whatever the memory
                // layout `dot` produced.
                for (dst, src) in l.row_mut(p0 + q).iter_mut().zip(lpq.iter()) {
                    *dst = *src;
                }
            }
        }
    }
    Ok((d_p, ls))
}

/// Divided difference of the truncated inverse `f(λ) = 1/λ` (λ kept), `0`
/// (dropped) — the Daleckii–Krein kernel of `∂M` (see the module doc).
#[inline]
fn truncated_inverse_divided_difference(lk: f64, kk: bool, ll: f64, kl: bool) -> f64 {
    match (kk, kl) {
        (true, true) => -1.0 / (lk * ll),
        (true, false) => 1.0 / (lk * (lk - ll)),
        (false, true) => 1.0 / (ll * (ll - lk)),
        (false, false) => 0.0,
    }
}

/// Gradient of `E_J^DF(D_J) + Σ_s α_s E_K^DF(D_s)` with respect to the nuclei,
/// at FIXED AO densities (the orbital response is the caller's Pulay term).
///
/// `op` must be the operator the energy's fit used, for both the three-centre
/// integrals and the metric (Coulomb for RI-J; erfc/erf for RSH exchange).
/// `j_density` is the TOTAL density for RI-J, or `None`; channels with
/// `alpha == 0` are skipped. Returns `(natoms, 3)`.
///
/// Deterministic: both derivative passes map over auxiliary shells, collect in
/// shell order, and fold serially, so the result is bit-identical across
/// thread counts.
///
/// The RI-J fitted density `d_P` is formed from f64 integrals: the gradient of
/// an SCF whose RI-J tensor was f64 ([`df_jk_gradient_at_precision`] with
/// `RiJPrecision::F64`, bit-identical).
#[allow(clippy::too_many_arguments)]
pub fn df_jk_gradient(
    natoms: usize,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    j_density: Option<&Array2<f64>>,
    k_channels: &[DfKChannel<'_>],
    budget_bytes: usize,
) -> Result<Array2<f64>, FerricError> {
    df_jk_gradient_at_precision(
        natoms,
        obs,
        dfbs,
        op,
        j_density,
        k_channels,
        budget_bytes,
        RiJPrecision::F64,
    )
}

/// [`df_jk_gradient`] for an SCF whose RI-J tensor was stored at
/// `j_precision`. With f32 the RI-J fitted density `d̂_P = Σ f64(fl32(B))·D`
/// is formed from the SAME rounded integrals the SCF's `DfJ` stored (each
/// f64 integral rounded to nearest, then contracted in f64), so `ĉ = V⁻¹d̂`
/// is the SCF's own fit coefficient vector and the gradient is that of the
/// rounded-B functional `E'_J = ½d̂ᵀV⁻¹d̂` the SCF minimised (derivative
/// integrals and the metric derivative stay f64: `fl32(B(R))` is treated as
/// `B(R)(1+δ)` with `δ` fixed, so its derivative is `∂B` to `u32` relative).
/// Exchange channels are unaffected (DF-K is always f64). Every shell pair is
/// kept; the gradient of an SCF leaves out the pairs its RI-J dropped
/// ([`routed_two_electron_gradient`]).
#[allow(clippy::too_many_arguments)]
pub fn df_jk_gradient_at_precision(
    natoms: usize,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    j_density: Option<&Array2<f64>>,
    k_channels: &[DfKChannel<'_>],
    budget_bytes: usize,
    j_precision: RiJPrecision,
) -> Result<Array2<f64>, FerricError> {
    df_jk_gradient_core(
        natoms,
        (obs, dfbs, op),
        j_density,
        k_channels,
        budget_bytes,
        (j_precision, 0.0),
        None,
    )
}

/// [`df_jk_gradient_at_precision`] reading the raw `(P|μν)` from `raw`, the
/// tensor the SCF kept ([`crate::raw_handoff`]), instead of regenerating it in
/// the `dfg:3c-pass` stage. `raw` is used only when it was built for `aux`
/// (the name of `dfbs`), `op`, `mol` and `obs` ([`KeptRaw::check`]) and the
/// gradient's intermediates fit the memory pool beside it; otherwise it is
/// dropped and the integrals are recomputed as without it, which
/// `FERRIC_TIMING` reports. Either way the result equals the recomputed
/// gradient to rounding: the kept values are `eri3_block`'s (the unpacked
/// tier holds them, the packed tier their exactly symmetric lower triangle),
/// and each aux row is contracted independently of the blocking.
///
/// Takes `raw` by value so a tensor that does not fit beside the
/// intermediates is freed before they are allocated.
#[allow(clippy::too_many_arguments)]
pub fn df_jk_gradient_with_raw(
    mol: &Molecule,
    (obs, dfbs, aux): (&PreparedBasis, &PreparedBasis, &str),
    op: Operator,
    j_density: Option<&Array2<f64>>,
    k_channels: &[DfKChannel<'_>],
    budget_bytes: usize,
    j_precision: RiJPrecision,
    raw: Option<KeptRaw>,
) -> Result<Array2<f64>, FerricError> {
    let raw = checked_raw(mol, (obs, dfbs, aux, op), raw);
    df_jk_gradient_core(
        mol.atoms.len(),
        (obs, dfbs, op),
        j_density,
        k_channels,
        budget_bytes,
        (j_precision, 0.0),
        raw.map(RawRead::Kept),
    )
}

/// `raw`, when it was built for this molecule, bases and operator.
fn checked_raw(
    mol: &Molecule,
    (obs, dfbs, aux, op): (&PreparedBasis, &PreparedBasis, &str, Operator),
    raw: Option<KeptRaw>,
) -> Option<KeptRaw> {
    raw.and_then(|k| match k.check(mol, obs, dfbs, aux, op) {
        Ok(()) => Some(k),
        Err(why) => {
            crate::raw_handoff::note(&format!("kept tensor not used ({why}): recomputing"));
            None
        }
    })
}

/// The RI-J gradient of the energy `route` records, with the exchange
/// channels fitted on the same auxiliary basis (none for a J-only pass): the
/// RI-J precision and pair screen are the SCF's, whether the integrals come
/// from the tensor it kept ([`crate::raw_handoff::with_kept_raw`]) or are
/// recomputed.
fn route_j_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    (route, aux): (&DfJkRoute, &crate::FitBasis),
    d: &Array2<f64>,
    k_channels: &[DfKChannel<'_>],
) -> Result<Array2<f64>, FerricError> {
    let dfbs = aux.prepare(mol)?;
    let raw = crate::raw_handoff::take_active(mol, prep, &dfbs, aux.label(), route.op);
    df_jk_gradient_core(
        mol.atoms.len(),
        (prep, &dfbs, route.op),
        Some(d),
        k_channels,
        route.budget_bytes,
        (route.ri_j_precision, route.j_pair_thresh),
        raw.map(RawRead::Kept),
    )
}

/// [`df_jk_gradient_at_precision`] reading the raw `(P|μν)` from `held`, the
/// f64 tensor a live RI-J builder on `obs`/`dfbs`/`op` holds (the caller
/// vouches for the bases and operator; the shape, full aux range and f64
/// storage are checked here and anything else is recomputed). The result
/// equals the recomputed gradient to rounding, as for
/// [`df_jk_gradient_with_raw`].
pub(crate) fn df_jk_gradient_reading(
    natoms: usize,
    (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    j_density: Option<&Array2<f64>>,
    k_channels: &[DfKChannel<'_>],
    budget_bytes: usize,
    j_precision: RiJPrecision,
    held: Option<&ThreeIndexSource>,
) -> Result<Array2<f64>, FerricError> {
    let held = held.filter(|s| {
        let ok = s.kept_f64_bytes().is_some()
            && s.nao() == obs.nbasis()
            && s.naux() == dfbs.nbasis()
            && s.band() == (0, dfbs.nbasis());
        if !ok {
            crate::raw_handoff::note("held RI-J tensor not read (shape or storage): recomputing");
        }
        ok
    });
    df_jk_gradient_core(
        natoms,
        (obs, dfbs, op),
        j_density,
        k_channels,
        budget_bytes,
        (j_precision, 0.0),
        held.map(RawRead::Held),
    )
}

/// Body of [`df_jk_gradient_at_precision`] / [`df_jk_gradient_with_raw`];
/// `raw` has already been checked against the bases, operator and geometry.
/// `j_pair_thresh` is the shell-pair screen of the RI-J energy (0: none).
fn df_jk_gradient_core(
    natoms: usize,
    (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
    j_density: Option<&Array2<f64>>,
    k_channels: &[DfKChannel<'_>],
    budget_bytes: usize,
    (j_precision, j_pair_thresh): (RiJPrecision, f64),
    raw: Option<RawRead<'_>>,
) -> Result<Array2<f64>, FerricError> {
    let naux = dfbs.nbasis();
    let mut grad = Array2::<f64>::zeros((natoms, 3));

    let factors: Vec<(Array2<f64>, f64)> = k_channels
        .iter()
        .filter(|c| c.alpha != 0.0)
        .map(|c| Ok((density_factor(c.density)?, c.alpha)))
        .collect::<Result<Vec<_>, FerricError>>()?
        .into_iter()
        .filter(|(x, _)| x.ncols() > 0)
        .collect();
    if j_density.is_none() && factors.is_empty() {
        return Ok(grad);
    }
    // Only a J-only pass in f64 can read a pair-screened tensor.
    let raw = raw.filter(|k| {
        let ok = k.source().pair_screened().is_none()
            || (factors.is_empty() && j_density.is_some() && j_precision == RiJPrecision::F64);
        if !ok {
            crate::raw_handoff::note(
                "kept pair-screened tensor not used (not a J-only f64 pass): recomputing",
            );
        }
        ok
    });

    // --- memory plane: everything resident beyond the budget-bounded source.
    // (naux, m²) per channel for L/Lt and then Γ (two live at a time), plus
    // five (naux, naux) metric matrices (V, U, Ỹ, H and one GEMM temporary).
    let k_bytes: usize = factors
        .iter()
        .map(|(x, _)| 2 * naux * x.ncols() * x.ncols() * 8)
        .sum();
    // An unpacked kept tensor is viewed in place; a packed one is unpacked
    // one block at a time.
    let unpack_block = match raw.as_ref() {
        Some(k) if k.source().packed_flat().is_some() => pass_block_bytes(obs, dfbs, budget_bytes),
        _ => 0,
    };
    // The SCF's kept `eigh` of this metric, taken before the plane below is
    // reserved: its evictable charge is credited here and the plane's
    // `(naux, naux)` matrices include `U`, so the bytes are counted once.
    let kept_metric = if factors.is_empty() {
        None
    } else {
        crate::raw_handoff::take_active_metric(op, &dfbs.basis_set().name)
    };
    let (_charge, raw) = charge_intermediates(
        k_bytes.saturating_add(5 * naux * naux * 8),
        unpack_block,
        raw,
    )?;

    let t_st = ferric_core::timing::Stage::start("dfg:metric2c");
    let v = coulomb_metric_2c(op, dfbs)?;
    t_st.end();

    // The pairs the SCF energy dropped contribute zero to `d_P` and, through
    // this density, to the derivative pass too: the pairs of the kept tensor's
    // own screen, else those of the same screen built here, so the gradient
    // does not depend on whether memory kept the tensor.
    let screened_density =
        j_density.and_then(|d| energy_density(d, raw.as_ref(), (op, obs, &v), j_pair_thresh));
    let j_density = screened_density.as_ref().or(j_density);

    let t_st = ferric_core::timing::Stage::start("dfg:3c-pass");
    let (d_p, mut ls) = three_center_pass(
        (obs, dfbs, op),
        j_density.map(|d| (d, j_precision == RiJPrecision::F32)),
        &factors,
        budget_bytes,
        raw.as_ref().map(RawRead::source),
    )?;
    drop(raw);
    t_st.end();
    let t_st = ferric_core::timing::Stage::start("dfg:metric-weights");

    // ---- two-centre weight H (Σ_PQ H_PQ ∂V_PQ) and J coefficients ----
    let mut h2 = Array2::<f64>::zeros((naux, naux));
    let c_j: Option<Array1<f64>> = if j_density.is_some() {
        // Same Cholesky solve as DfJ: the energy used the exact inverse.
        let chol = v.factorizec(UPLO::Lower).map_err(|e| {
            FerricError::Lapack(format!(
                "DF-J gradient: Cholesky of the Coulomb metric failed (V is not \
                 numerically positive definite): {e}"
            ))
        })?;
        let c = chol
            .solvec(&d_p)
            .map_err(|e| FerricError::Lapack(format!("DF-J gradient: metric solve failed: {e}")))?;
        for p in 0..naux {
            for q in 0..naux {
                h2[(p, q)] -= 0.5 * c[p] * c[q];
            }
        }
        Some(c)
    } else {
        None
    };

    // Exchange: Γ^s (naux, m²) in the ORIGINAL aux basis, plus the metric term.
    let mut gammas: Vec<Array2<f64>> = Vec::with_capacity(factors.len());
    if !factors.is_empty() {
        // Divide and conquer (`dsyevd`), the same solver as DfK's
        // `v_inv_sqrt_lindep` (`dsyev` MEASURED 3.5 s on one core against
        // 0.65 s for this call at naux = 1538, sulfamethoxazole,
        // def2-universal-jkfit). The gradient depends on the eigenbasis only
        // through which modes sit above or below the energy's cut /
        // DFK_GRADIENT_NOISE_FLOOR, and the energy's cut (at most
        // LINDEP_CUT_WINDOW · 1e-10 = 1e-8, below the floor) enters the
        // gradient only through the band-energy diagnostic.
        //
        // The SCF's DF-K diagonalised this same metric with this same routine
        // (`v_inv_sqrt_lindep`); a geometry task keeps that `eigh` for here
        // (`kept_metric` above), used only when `v` is bit-identical to the
        // matrix it decomposed.
        //
        // Without a kept `eigh`, a metric the shifted Cholesky test certifies
        // full rank (`gradient_metric_full_rank`, under the same gate DF-K
        // uses for its own Cholesky route) needs no `eigh` at all: every mode
        // is kept by both the energy and the gradient, so the route below is
        // the full-rank one.
        let t_e = ferric_core::timing::Stage::start("dfg:metric-eigh");
        let compute_eigh = || {
            DFG_METRIC_EIGHS.with(|c| c.set(c.get() + 1));
            with_blas_threads(opt_in_blas_threads(), || {
                ferric_core::linalg::eigh_dc(&v, ferric_core::linalg::Uplo::Upper)
            })
            .map_err(|e| FerricError::Lapack(format!("DF-K gradient: V eigh failed: {e}")))
        };
        let eig = match kept_metric.and_then(|k| k.accept(dfbs, &v)) {
            Some(kept) => Some(kept),
            None if !dfg_force_eigen_route()
                && crate::df_k::gradient_may_skip_metric_eigh(op)
                && gradient_metric_full_rank(&v) =>
            {
                DFG_METRIC_CERTIFIED.with(|c| c.set(c.get() + 1));
                None
            }
            None => Some(compute_eigh()?),
        };
        t_e.end();
        let t_e = ferric_core::timing::Stage::start("dfg:metric-gemms");
        // No mode dropped (every w_k = 1/λ_k, every F_kl = −1/(λ_k λ_l)):
        // the eigenbasis route below forms Γ = U Λ⁻¹ Uᵀ L = V⁻¹ L and
        // H_K = U (F ∘ Ỹ) Uᵀ = −Σ α Γ Γᵀ. Solving V Γ = L with a Cholesky
        // factor is two TRSMs and one SYRK per channel, instead of three
        // GEMMs per channel and two naux³ products. SOLVE, never multiply by
        // an explicit V⁻¹: that rounds to ~κ(V) ε |V⁻¹| |L| (L lies in the
        // large metric modes), noise that does not vary smoothly with the
        // geometry. MEASURED 2026-12-06: the explicit inverse moved the CH2 /
        // NH2 STO-3G def2-universal-jkfit UHF gradients by 6e-11 (κ ≈ 3e7)
        // and the own-gradient FD Hessians by 5e-8 (df_hessian_uhf); the
        // solve agrees with the eigenbasis route to 1e-14.
        let keeps_every_mode = match &eig {
            None => true,
            Some((lam, _)) => {
                let tau_g = metric_lindep_cut(lam).cut.max(DFK_GRADIENT_NOISE_FLOOR);
                lam.iter().all(|&l| l >= tau_g)
            }
        };
        let t_f = ferric_core::timing::Stage::start("dfg:metric-chol-factor");
        let full_rank_factor = if keeps_every_mode && !dfg_force_eigen_route() {
            with_blas_threads(opt_in_blas_threads(), || {
                ferric_core::linalg::CholeskyFactor::new(&v)
            })
            .ok()
        } else {
            None
        };
        t_f.end();
        if let Some(chol) = full_rank_factor {
            DFG_CHOLESKY_ROUTES.with(|c| c.set(c.get() + 1));
            let mut s = Array2::<f64>::zeros((naux, naux));
            for ((_, alpha), l) in factors.iter().zip(ls.drain(..)) {
                if ferric_core::timing::enabled() {
                    eprintln!(
                        "[timing] dfg:metric-solve dims naux {} rhs {} channels {} serial-blas {}",
                        l.nrows(),
                        l.ncols(),
                        factors.len(),
                        with_blas_threads(opt_in_blas_threads(), || {
                            ferric_core::blas_threads::current_blas_threads()
                        })
                    );
                }
                let t_s = ferric_core::timing::Stage::start("dfg:metric-solve");
                // Γ = V⁻¹ L, overwriting L (blocked dtrsm on the rayon pool).
                let gam = if DFG_DPOTRS_SOLVE.with(std::cell::Cell::get) {
                    with_blas_threads(opt_in_blas_threads(), || chol.solve_by_dpotrs(l))
                } else {
                    let mut gam = l;
                    chol.solve_in_place(gam.view_mut()).map(|()| gam)
                }
                .map_err(|e| {
                    FerricError::Lapack(format!("DF-K gradient: metric solve failed: {e}"))
                })?;
                t_s.end();
                // S += α Γ Γᵀ (lower triangle).
                let t_s = ferric_core::timing::Stage::start("dfg:metric-syrk");
                syrk_lower_accumulate(*alpha, &gam, &mut s);
                t_s.end();
                gammas.push(gam);
            }
            for k in 0..naux {
                for l in 0..=k {
                    h2[(k, l)] -= s[(k, l)];
                    if l != k {
                        h2[(l, k)] -= s[(k, l)];
                    }
                }
            }
            t_e.end();
        } else {
            // A certified metric whose plain Cholesky `dpotrf` then failed
            // (not reached in practice: `V` is more definite than the shifted
            // matrix that factored) still gets its `eigh`.
            let (lam, u) = match eig {
                Some(e) => e,
                None => compute_eigh()?,
            };
            // The energy's cut, by the rule DfK applies (`metric_lindep_cut`).
            let cut_e = metric_lindep_cut(&lam);
            let tau_g = cut_e.cut.max(DFK_GRADIENT_NOISE_FLOOR);
            let keep_e: Vec<bool> = lam.iter().map(|&l| cut_e.keeps(l)).collect();
            let keep_g: Vec<bool> = lam.iter().map(|&l| l >= tau_g).collect();
            // These four products are O(naux² m²) and O(naux³) (~76 GFLOP for a
            // 28-atom def2-SVP hybrid) and run outside any rayon region, so they
            // are column-blocked over the rayon pool (`par_gemm`), one-thread BLAS
            // per block.
            let mut y_t = Array2::<f64>::zeros((naux, naux));
            let mut band_energy = 0.0f64;
            for ((_, alpha), l) in factors.iter().zip(ls.drain(..)) {
                // Lt = Uᵀ L: the fitted integrals in the metric eigenbasis.
                let mut lt = Array2::<f64>::zeros(l.dim());
                par_gemm(1.0, &u.t(), &l.view(), 0.0, &mut lt);
                drop(l);
                for k in 0..naux {
                    if keep_e[k] && !keep_g[k] {
                        band_energy +=
                            alpha * lt.row(k).iter().map(|v| v * v).sum::<f64>() / lam[k];
                    }
                }
                // Ỹ += α Lt Ltᵀ
                par_gemm(*alpha, &lt.view(), &lt.t(), 1.0, &mut y_t);
                // Γ = U diag(w) Lt, w_k = 1/λ_k on gradient-kept modes, else 0.
                let mut wlt = lt;
                for k in 0..naux {
                    let w = if keep_g[k] { 1.0 / lam[k] } else { 0.0 };
                    wlt.row_mut(k).mapv_inplace(|v| v * w);
                }
                let mut gam = Array2::<f64>::zeros(wlt.dim());
                par_gemm(1.0, &u.view(), &wlt.view(), 0.0, &mut gam);
                gammas.push(gam);
            }
            if band_energy.abs() > NOISE_BAND_ENERGY_WARN {
                eprintln!(
                "[ferric] warning: DF-K gradient: {band_energy:.3e} Ha of fitted exchange sits in \
                 auxiliary-metric modes with eigenvalue in [{:.2e}, \
                 {DFK_GRADIENT_NOISE_FLOOR:.0e}); the gradient treats them as dropped, so it \
                 differs from the derivative of the reported energy by the derivative of that \
                 band",
                cut_e.cut
            );
            }
            // H_K = U (F ∘ Ỹ) Uᵀ
            for k in 0..naux {
                for l in 0..naux {
                    y_t[(k, l)] *=
                        truncated_inverse_divided_difference(lam[k], keep_g[k], lam[l], keep_g[l]);
                }
            }
            let mut uy = Array2::<f64>::zeros((naux, naux));
            par_gemm(1.0, &u.view(), &y_t.view(), 0.0, &mut uy);
            drop(y_t);
            // h2 += (U F̃) Uᵀ, accumulated in place.
            par_gemm(1.0, &uy.view(), &u.t(), 1.0, &mut h2);
            t_e.end();
        }
    }

    t_st.end();
    let t_st = ferric_core::timing::Stage::start("dfg:3c-deriv-pass");
    // ---- three-centre derivative pass, one auxiliary shell per task ----
    let weights = deriv3c::SlabWeights {
        j: c_j.as_ref().zip(j_density),
        factors: &factors,
        gammas: &gammas,
    };
    grad += &deriv3c::three_center_deriv_pass(natoms, (obs, dfbs, op), &weights)?;
    t_st.end();
    let nsh_df = dfbs.nshells();
    let dims_df = dfbs.shell_dims();
    let offs_df = dfbs.shell_offsets();
    let sh2at_df = dfbs.shell_to_atom();
    let t_st = ferric_core::timing::Stage::start("dfg:2c-deriv-pass");

    // ---- two-centre metric derivative pass ----
    Engine::new_2center_deriv(op, dfbs, ferric_integrals::engine_pool::DF_ERI_PRECISION)?;
    let partials: Vec<Array2<f64>> = (0..nsh_df)
        .into_par_iter()
        .map_init(
            || {
                Engine::new_2center_deriv(op, dfbs, ferric_integrals::engine_pool::DF_ERI_PRECISION)
                    .expect("2-center deriv engine (pre-validated)")
            },
            |eng, sp| {
                let mut local = Array2::<f64>::zeros((natoms, 3));
                for sq in 0..=sp {
                    let Some(deriv) = eng.compute_eri2_deriv(dfbs, sp, sq) else {
                        continue;
                    };
                    let np = dims_df[sp];
                    let nq = dims_df[sq];
                    let block_sz = np * nq;
                    let sym = sp != sq;
                    let atom_p = sh2at_df[sp];
                    let atom_q = sh2at_df[sq];
                    for p in 0..np {
                        let pf = offs_df[sp] + p;
                        for q in 0..nq {
                            let qf = offs_df[sq] + q;
                            let idx = p * nq + q;
                            let gval = if sym {
                                h2[(pf, qf)] + h2[(qf, pf)]
                            } else {
                                h2[(pf, qf)]
                            };
                            // 6 blocks: [dP_xyz, dQ_xyz].
                            for coord in 0..3 {
                                local[(atom_p, coord)] += gval * deriv[coord * block_sz + idx];
                                local[(atom_q, coord)] +=
                                    gval * deriv[(3 + coord) * block_sz + idx];
                            }
                        }
                    }
                }
                local
            },
        )
        .collect();
    for p in &partials {
        grad += p;
    }
    t_st.end();
    Ok(grad)
}

/// The densities entering the two-electron energy.
#[derive(Clone, Copy)]
pub enum TwoElectronDensity<'a> {
    /// Closed shell: the TOTAL density `D = 2 C_occ C_occᵀ`.
    Closed(&'a Array2<f64>),
    /// Open shell (UHF/ROHF/UKS/ROKS): per-spin densities.
    Open {
        /// AO α density.
        alpha: &'a Array2<f64>,
        /// AO β density.
        beta: &'a Array2<f64>,
    },
}

/// Exact-exchange content of the energy: `c_k` scales ω = 0 exchange; `rsh =
/// Some((c_sr, c_lr, ω))` replaces it with `c_sr·K[erfc(ω)] + c_lr·K[erf(ω)]`.
#[derive(Clone, Copy, Debug)]
pub struct ExchangeMix {
    /// Fraction of full-range (ω = 0) exact exchange; used when `rsh` is
    /// `None`.
    pub c_k: f64,
    /// `(c_sr, c_lr, ω)` for range-separated exchange, ω in Bohr⁻¹.
    pub rsh: Option<(f64, f64, f64)>,
}

impl ExchangeMix {
    /// Hartree-Fock: full ω = 0 exchange.
    pub fn hartree_fock() -> Self {
        ExchangeMix {
            c_k: 1.0,
            rsh: None,
        }
    }
    /// From a functional's exchange mix (same convention as the SCF's F assembly).
    pub fn from_k_mix(k_mix: &ferric_dft::xc_trait::KMix) -> Self {
        ExchangeMix {
            c_k: k_mix.sr,
            rsh: (k_mix.omega > 0.0).then_some((k_mix.sr, k_mix.lr, k_mix.omega)),
        }
    }
}

/// Exchange channels of the SCF energy convention: a closed-shell total
/// density carries `−c/4 Σ D D (μλ|νσ)`, each open-shell spin density
/// `−c/2 Σ D_σ D_σ (μλ|νσ)` (the Γ of the four-centre loops, exactly).
fn exchange_channels<'a>(dens: TwoElectronDensity<'a>, scale: f64) -> Vec<DfKChannel<'a>> {
    match dens {
        TwoElectronDensity::Closed(d) => vec![DfKChannel {
            density: d,
            alpha: -0.25 * scale,
        }],
        TwoElectronDensity::Open { alpha, beta } => vec![
            DfKChannel {
                density: alpha,
                alpha: -0.5 * scale,
            },
            DfKChannel {
                density: beta,
                alpha: -0.5 * scale,
            },
        ],
    }
}

/// RI-J gradient `∂E_J^DF(D)/∂R` alone, with the aux basis, operator and
/// budget the SCF recorded in `route` — the Coulomb half of a RIJCOSX
/// gradient (exchange from COSX, see `crate::cosx_gradient`). Errors if the
/// route has no RI-J (the caller must then use the four-centre J gradient).
pub(crate) fn df_j_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    route: &DfJkRoute,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let ja = route.j_aux.as_ref().ok_or_else(|| {
        FerricError::General("df_j_gradient: the SCF route has no RI-J aux basis".into())
    })?;
    route_j_gradient(mol, prep, (route, ja), d, &[])
}

/// Two-electron (J + exact-exchange) gradient of the energy an SCF computed,
/// routed by the builders it recorded in [`crate::result::ScfResult::df_jk`].
///
/// Every term that was density-fitted is differentiated through
/// [`df_jk_gradient`] with the recorded aux basis, operator and (for RSH) ω;
/// every term that was exact goes through the existing four-centre
/// derivative loops. Only called when a route is present: an all-exact SCF
/// keeps its gradient's original code path untouched.
#[allow(clippy::too_many_arguments)]
pub fn routed_two_electron_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    dens: TwoElectronDensity<'_>,
    route: &DfJkRoute,
    mix: ExchangeMix,
) -> Result<Array2<f64>, FerricError> {
    use crate::ks_gradient::{
        twoelectron_gradient_scaled_k, twoelectron_gradient_uhf_scaled_k, twoelectron_k_gradient,
        twoelectron_k_gradient_uhf,
    };
    let natoms = mol.atoms.len();
    let d_total: Array2<f64> = match dens {
        TwoElectronDensity::Closed(d) => d.clone(),
        TwoElectronDensity::Open { alpha, beta } => alpha + beta,
    };
    let channels = |scale: f64| exchange_channels(dens, scale);
    // Exact four-centre J (+ c·K) and K-only pieces, same Γ as before.
    let exact_jk = |c: f64| -> Result<Array2<f64>, FerricError> {
        match dens {
            TwoElectronDensity::Closed(d) => twoelectron_gradient_scaled_k(prep, op, bounds, d, c),
            TwoElectronDensity::Open { alpha, beta } => {
                twoelectron_gradient_uhf_scaled_k(prep, op, bounds, &d_total, alpha, beta, c)
            }
        }
    };
    let exact_k = |kop: Operator, c: f64| -> Result<Array2<f64>, FerricError> {
        match dens {
            TwoElectronDensity::Closed(d) => twoelectron_k_gradient(prep, kop, bounds, d, c),
            TwoElectronDensity::Open { alpha, beta } => {
                twoelectron_k_gradient_uhf(prep, kop, bounds, alpha, beta, c)
            }
        }
    };

    let j_df = route.j_aux.as_ref();
    let k0_needed = mix.rsh.is_none() && mix.c_k != 0.0;
    let k0_df = if k0_needed {
        route.k_aux.as_ref()
    } else {
        None
    };
    let k0_exact = k0_needed && k0_df.is_none();

    let mut grad = Array2::<f64>::zeros((natoms, 3));
    match (j_df.is_some(), k0_exact) {
        (false, true) => grad += &exact_jk(mix.c_k)?,
        (false, false) => grad += &exact_jk(0.0)?,
        (true, true) => grad += &exact_k(op, mix.c_k)?,
        (true, false) => {}
    }

    // ω = 0 fitted pieces; one pass when J and K share the aux basis.
    let budget = route.budget_bytes;
    match (j_df, k0_df) {
        (Some(ja), Some(ka)) if ja == ka => {
            grad += &route_j_gradient(mol, prep, (route, ja), &d_total, &channels(mix.c_k))?;
        }
        _ => {
            if let Some(ja) = j_df {
                grad += &route_j_gradient(mol, prep, (route, ja), &d_total, &[])?;
            }
            if let Some(ka) = k0_df {
                let dfbs = ka.prepare(mol)?;
                grad += &df_jk_gradient(
                    natoms,
                    prep,
                    &dfbs,
                    route.op,
                    None,
                    &channels(mix.c_k),
                    budget,
                )?;
            }
        }
    }

    // Range-separated exchange: fitted with the SCF's own aux basis and ω,
    // except a band the SCF built exactly (no fitter at all, or SR under
    // `rsh_sr_exchange = "link"`).
    if let Some((c_sr, c_lr, omega)) = mix.rsh {
        let fit = route.rsh_k.as_ref();
        let omega = fit.map_or(omega, |(_, w)| *w);
        let dfbs = fit.map(|(aux, _)| aux.prepare(mol)).transpose()?;
        let bands = [
            (Operator::erfc(omega), c_sr, route.rsh_sr_exact),
            (Operator::erf(omega), c_lr, false),
        ];
        for (op, c, exact) in bands {
            grad += &match dfbs.as_ref().filter(|_| !exact) {
                Some(b) => df_jk_gradient(natoms, prep, b, op, None, &channels(c), budget)?,
                None => exact_k(op, c)?,
            };
        }
    }
    Ok(grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `D = X Xᵀ` must hold for a rank-deficient PSD density (the RHF case).
    /// FAILS if the factor drops or mis-scales occupied directions.
    #[test]
    fn density_factor_reproduces_density() {
        let c = ndarray::array![[0.8, 0.1], [0.3, -0.5], [0.2, 0.7], [-0.4, 0.2]];
        let d = 2.0 * c.dot(&c.t());
        let x = density_factor(&d).unwrap();
        assert_eq!(x.ncols(), 2, "rank-2 density must give a rank-2 factor");
        let err = (&x.dot(&x.t()) - &d)
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(err < 1e-13, "X Xᵀ − D = {err:.3e}");
    }

    #[test]
    fn density_factor_rejects_indefinite_matrix() {
        let d = ndarray::array![[1.0, 0.0], [0.0, -0.5]];
        assert!(density_factor(&d).is_err());
    }

    /// The shifted Cholesky test certifies a metric full rank exactly when
    /// its smallest eigenvalue clears the factor-2 margin over the gradient
    /// floor: a planted mode at 1.5e-7 (above the 1e-7 floor, inside the
    /// margin) and one at 5e-8 (below the floor) both go to `eigh`; 5e-7 and a
    /// well-conditioned spectrum are certified. FAILS if the shift is dropped
    /// (5e-8 and 1.5e-7 pass) or loses its factor 2 (1.5e-7 passes).
    #[test]
    fn full_rank_test_certifies_only_above_the_margin() {
        let n = 60;
        let mut seed = 11u64;
        let mut lcg = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let a = Array2::from_shape_fn((n, n), |_| lcg());
        let (_, q) = (&a + &a.t()).eigh(UPLO::Upper).unwrap();
        let metric = |lam_min: f64| {
            let lam: Vec<f64> = (0..n)
                .map(|k| {
                    if k == 0 {
                        lam_min
                    } else {
                        1e-3 * 1.2f64.powi(k as i32)
                    }
                })
                .collect();
            let mut ql = q.clone();
            for (k, l) in lam.iter().enumerate() {
                ql.column_mut(k).mapv_inplace(|x| x * l);
            }
            let v = ql.dot(&q.t());
            0.5 * &(&v + &v.t())
        };
        assert!(gradient_metric_full_rank(&metric(1e-3)));
        assert!(gradient_metric_full_rank(&metric(5e-7)));
        assert!(!gradient_metric_full_rank(&metric(1.5e-7)));
        assert!(!gradient_metric_full_rank(&metric(5e-8)));
        assert!(!gradient_metric_full_rank(&metric(-1e-3)));
    }

    /// With every mode kept the kernel is `−1/(λ_k λ_l)`, i.e. `∂M = −M ∂V M`.
    /// FAILS if the kept/kept branch is replaced by the rotation form.
    #[test]
    fn divided_difference_reduces_to_minus_m_dv_m_when_nothing_dropped() {
        let v = truncated_inverse_divided_difference(2.0, true, 0.5, true);
        assert!((v - (-1.0)).abs() < 1e-15);
        // Kept/dropped: (1/λk − 0)/(λk − λl).
        let v = truncated_inverse_divided_difference(2.0, true, 0.5, false);
        assert!((v - 1.0 / (2.0 * 1.5)).abs() < 1e-15);
        assert_eq!(
            truncated_inverse_divided_difference(1.0, false, 2.0, false),
            0.0
        );
    }

    /// Blocks tile `[0, naux)` exactly, in order, never split a shell, and stay
    /// within `max_rows` except for a single shell wider than it. FAILS if a
    /// boundary row is dropped or duplicated (the gradient would then miss or
    /// double-count `d_P` rows) or if a shell is split.
    #[test]
    fn aux_shell_blocks_tile_whole_shells() {
        let dims = [1usize, 3, 5, 1, 7, 9, 3, 1];
        let offsets: Vec<usize> = dims
            .iter()
            .scan(0, |acc, &d| {
                let o = *acc;
                *acc += d;
                Some(o)
            })
            .collect();
        let naux: usize = dims.iter().sum();
        for max_rows in [1, 4, 8, 9, 10, 16, naux, usize::MAX] {
            let blocks = aux_shell_blocks(&offsets, &dims, max_rows);
            assert_eq!(blocks.first().unwrap().0, 0, "max_rows {max_rows}");
            assert_eq!(blocks.last().unwrap().1, naux, "max_rows {max_rows}");
            for w in blocks.windows(2) {
                assert_eq!(w[0].1, w[1].0, "gap/overlap at max_rows {max_rows}");
            }
            for &(p0, p1) in &blocks {
                assert!(offsets.contains(&p0), "block starts mid-shell");
                assert!(p1 == naux || offsets.contains(&p1), "block ends mid-shell");
                let one_shell = offsets.iter().filter(|&&o| o >= p0 && o < p1).count() == 1;
                assert!(p1 - p0 <= max_rows || one_shell, "oversized block");
            }
        }
        assert_eq!(
            aux_shell_blocks(&offsets, &dims, usize::MAX),
            vec![(0, naux)]
        );
        assert!(aux_shell_blocks(&[], &[], 4).is_empty());
    }
}
