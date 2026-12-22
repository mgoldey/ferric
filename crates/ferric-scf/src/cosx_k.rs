//! COSX (chain-of-spheres) seminumerical exchange builder.
//!
//! Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009); overlap fit
//! from Izsák & Neese, JCP 135, 144105 (2011). A faithful port of the
//! validated Stage 0 prototype `scripts/cosx_proto.py`, whose working
//! equations are the spec for the numerics:
//!
//! ```text
//!     X_{mu,g}   = sqrt(w_g) chi_mu(r_g)                    (nbf, npts)
//!     F_{lam,g}  = (D X)_{lam,g}                            half transform
//!     A^g        = [ \int chi_mu chi_lam / |r - r_g| ]      per grid point
//!     G_{nu,g}   = sum_lam A^g_{nu,lam} F_{lam,g}
//!     Ktilde     = X G^T
//!     K_plain    = 0.5 (Ktilde + Ktilde^T)                  REQUIRED
//!     K_fit      = 0.5 (Q Ktilde + (Q Ktilde)^T),  Q = S S_num^{-1},
//!                  S_num = X X^T  (density-independent; Cholesky, never inv)
//! ```
//!
//! The `A^g` blocks come from one of two backends (`CosxConfig::backend`):
//!
//! * `CosxBackend::Md3c1e` (default): `ferric_integrals::md3c1e`, a batched
//!   McMurchie–Davidson 3c1e kernel. Per sub-batch of `COSX_SUB_BATCH_POINTS`
//!   points it sweeps shell pairs `s1 >= s2` ONCE and the contraction
//!   `G = A^g F` is accumulated straight from each `[nf1][nf2][g]` block —
//!   `G[o1+i][g] += blk[i][j][g] F[o2+j][g]` plus the `s1 != s2` mirror
//!   `G[o2+j][g] += blk[i][j][g] F[o1+i][g]` — so no `A^g` matrix is ever
//!   materialized. Exact vs the libint2 path to round-off (anchored).
//! * `CosxBackend::CosxA`: `ferric_integrals::cosx_a` (libint2
//!   nuclear-attraction engine with a unit probe charge, sign already flipped
//!   to the repulsive `+1/|r-r_g|` COSX needs), one dense `A^g` per point then
//!   a GEMV. Measured 3.2–3.5x slower per point; kept as the cross-check.
//!
//! # Grid, blocking, determinism
//!
//! The builder owns its OWN Becke–Lebedev grid (`CosxConfig::grid`, default
//! the pruned sgx (35,194) grid plus a final pass on sgx (50,434); see
//! `CosxConfig::grid` for the measurement. Among FLAT grids, the
//! composed-budget audit found grids coarser than (50,110) fail the 0.1
//! kcal/mol isodesmic reaction-energy bar, and at (50,110) the overlap fit took
//! that error from 0.2068 to 0.0190 kcal/mol, so the fit defaults ON). Points are processed
//! in fixed blocks of `COSX_BLOCK_POINTS` points; per block the three `(nbf, B)`
//! planes `X`, `F`, `G` are resident. The A-build inside a block is parallel
//! over points (cosx_a: one libint2 engine per rayon worker) or over fixed
//! sub-batches of `COSX_SUB_BATCH_POINTS` points (md3c1e: one kernel scratch
//! per worker). Every parallel write is to its own columns of `G`, the
//! accumulation order within a column is the fixed shell-pair order, and the
//! two GEMMs per block run in block order, so the result is bit-identical
//! across thread counts (block and sub-batch partitions are pure functions of
//! the point count).
//!
//! # Sparse half transforms
//!
//! Measured on main (`scripts/queue/out/cosx_scaling_results.md`, def2-SVP
//! alkanes, one thread): with the density-driven screen the A-build is
//! N^1.54 but the full K is N^2.16, because the two dense block GEMMs
//! `F = D X` and `Ktilde += X G^T` (nbf x nbf x B each) are 32% of the build
//! at C20. `CosxHalfTransform::Sparse` (default) makes them shell-sparse per
//! block, the standard COSX/sn-LinK structure:
//!
//! ```text
//!     A = { shells s : max_{mu in s, g in block} |X_{mu g}| >= eps_ao }   (X is local to the block)
//!     Λ = { shells l : max_{s in A} max|D_{l s}| >= eps_d }               (D decays with distance)
//!     F[Λ, blk] = D[Λ, A] X[A, blk],   F[not Λ] = 0 exactly
//!     B = shells touched by the kernel's surviving pairs (G[not B] = 0 exactly)
//!     Ktilde[A, B] += X[A, blk] G[B, blk]^T
//!     S_num[A, A]  += X[A, blk] X[A, blk]^T
//! ```
//!
//! Both GEMMs become `|A| x |B| x B` with `|A|, |B| -> O(1)` as the molecule
//! outgrows the AO reach (~12 Bohr at 1e-10 for def2-SVP) and the density
//! decay length (~30 Bohr for alkanes). Both thresholds compare with `>=`,
//! so `eps = 0` is the vacuous mask and reproduces `Dense` bit-for-bit; the
//! defaults come from an error model, not a sweep (`COSX_DEFAULT_EPS_AO`).
//! `Dense` is the pre-sparse builder and the cross-check
//! (`tests/cosx_sparse_anchors.rs`). ferric-dft's KS path has no AO-on-grid
//! screening to share (its density loop is a dense `D chi`), so the mask
//! machinery lives here.
//!
//! # Contraction rotation
//!
//! A correlation-consistent basis stores its contraction columns as separate
//! segmented shells over one exponent list (cc-pVDZ C: s columns of 9, 9 and
//! 1 primitives), so the kernel recomputed the shared primitive pairs per
//! column. With `CosxConfig::gc_rotation` (default: `FERRIC_GC_ROTATE`, then
//! `auto`; in an SCF the recorded `[scf] gc_rotation`) the md3c1e kernel runs
//! on the rotated shells of `ferric_integrals::contraction_rotation` (cc-pVDZ
//! C: s 7, 7, 1 and p 3, 1), `χ = T χ'`, and the identity
//! `A^g = T A'^g Tᵀ` gives, per block,
//!
//! ```text
//!     F' = Tᵀ F,    G' = A' F' (kernel, screened on the rotated shells),    G = T G'
//! ```
//!
//! Only the kernel sees the rotated shells: `X`, the masks, `Ktilde`, `S_num`
//! and the fit stay on the parent AOs. Unscreened this is the parent build to
//! round-off. Screened, the pair screen runs on the rotated shells at
//! `COSX_ROT_SCREEN_FACTOR · t / ||T||_inf` (`||T||_inf = max_k Σ_m |T_km|`,
//! the most `G = T G'` can amplify a dropped block; the pair bound is built
//! on the renormalized rotated contractions, `PairBounds::build_renormalized`).
//! The kept set differs from the parent's, so the result agrees with the
//! parent build to the screen's precision, not bitwise; the factor makes the
//! rotated screen no looser than the parent one on every system measured
//! (`COSX_ROT_SCREEN_FACTOR`). Both transforms are fixed serial
//! loops (bitwise across pool sizes); a basis with nothing to rotate keeps
//! the parent kernel bit for bit.
//!
//! # Scope
//!
//! Reached via `k_builder = "cosx"` from `solve_rhf`, `solve_uhf` and
//! `solve_rohf` alike (until 2026-09-08 the open-shell solvers never read
//! `k_builder`). The open-shell path drives ONE instance for both spins: this
//! builder holds no density-dependent state (`update_density` is a no-op) and
//! its `S_num` overlap-fit factor is geometry-only, so K(D_α) is unaffected by
//! an interleaved K(D_β) build — anchored in `tests/k_builder_open_shell.rs`.
//! `CosxConfig::operator` builds the exchange of the range-separated kernels
//! `erf(ωr)/r` / `erfc(ωr)/r` instead (md3c1e backend, f64; only `A^g`
//! changes), for callers that drive `CosxK` directly (the Python
//! `AoIntegrals.cosx_k(operator=...)`); the SCF drivers and the COSX gradient
//! accept the Coulomb operator only.
//! Single MPI rank only — a multi-rank
//! `ParallelContext` is refused at construction rather than silently
//! computing the full K on every rank. Weights enter as `sqrt(|w|)`, as in
//! the prototype (Becke weights are non-negative in practice).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::timing::{PhaseAccumulator, PhaseToken};
use ferric_core::FerricError;
use ferric_dft::grid::{build_atomic_grid_pruned, AtomicGridConfig};
use ferric_dft::xc_batch::partition_points;
use ferric_integrals::ao_grid::AoEvalPlan;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::contraction_rotation::RotatedBasis;
use ferric_integrals::cosx_a::{a_matrix_at_point_with, CosxScreen};
use ferric_integrals::cosx_screen::CoarseBounds;
use ferric_integrals::engine::Engine;
use ferric_integrals::ffi;
use ferric_integrals::md3c1e::{Md3c1e, Md3c1eScratch, PointKernel, PrimPairSum, MAX_LTOT};
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::Triangle;
use ndarray::Array2;
use ndarray_linalg::{Cholesky, Diag, SolveTriangular, UPLO};
use rayon::prelude::*;

use crate::direct_jk::GcRotate;
use crate::fock::KBuilder;

/// Grid points per block. Fixed (not budget-derived) so the floating-point
/// association of the per-block GEMM accumulation — and hence the K matrix —
/// does not depend on the memory budget. 1024 points × 3 planes × nbf × 8 B
/// is ~300 MB at nbf = 12 800 (320 atoms / TZVP).
pub const COSX_BLOCK_POINTS: usize = 1024;

/// Grid points per md3c1e kernel call inside a block. Measured (butane,
/// def2-SVP/TZVP/QZVP, `scripts/queue/out/md3c1e_results.md`): the per-batch
/// primitive-pair setup is amortized by 256 points (B=64 -> 256 gained 7-14%,
/// 256 -> 1024 was flat), so 256 is where the kernel saturates. Fixed, not
/// budget-derived, for the same reason as `COSX_BLOCK_POINTS`.
pub const COSX_SUB_BATCH_POINTS: usize = 256;

/// AO-evaluation chunk inside a block (parallel over chunks).
const AO_EVAL_CHUNK: usize = 64;

/// Which 3c1e kernel supplies the `A^g` blocks (see the module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CosxBackend {
    /// Batched McMurchie–Davidson kernel (`ferric_integrals::md3c1e`). Default.
    #[default]
    Md3c1e,
    /// libint2 nuclear-attraction engine, one dense `A^g` per point
    /// (`ferric_integrals::cosx_a`). Slower; the cross-check backend.
    CosxA,
}

impl CosxBackend {
    /// Strict config-string parser: `"md3c1e"` or `"cosx-a"`; anything else is
    /// an error (never a silent default), per the config-honesty convention.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "md3c1e" => Ok(Self::Md3c1e),
            "cosx-a" => Ok(Self::CosxA),
            other => Err(FerricError::General(format!(
                "unknown cosx_backend '{other}': valid options are 'md3c1e' (default) and 'cosx-a'"
            ))),
        }
    }

    /// The config-string spelling of this backend (inverse of `parse_config_str`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Md3c1e => "md3c1e",
            Self::CosxA => "cosx-a",
        }
    }
}

/// How the per-block half transforms `F = D X`, `Ktilde += X G^T` and the
/// fit's `S_num += X X^T` are evaluated (see the module doc, "Sparse half
/// transforms").
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CosxHalfTransform {
    /// Dense `nbf x nbf x B` GEMMs on the full block planes — the pre-sparse
    /// builder, byte-identical to it, kept as the cross-check path.
    Dense,
    /// Shell-sparse: per block, `A` = shells with `max |X| >= eps_ao`,
    /// `Λ` = shells with `max_{s in A} max|D_{Λ s}| >= eps_d`, `B` = shells
    /// touched by the kernel's surviving pairs; then `F[Λ] = D[Λ,A] X[A]`,
    /// `Ktilde[A,B] += X[A] G[B]^T`, `S_num[A,A] += X[A] X[A]^T`. Both `eps`
    /// compare with `>=`, so `0.0` keeps every shell (exact zeros included)
    /// and reproduces `Dense` bit-for-bit (anchored).
    Sparse {
        /// Active-AO threshold on `|X| = sqrt(w) |chi|` over the block.
        eps_ao: f64,
        /// Output-row threshold on the shell-block maxima of `|D|`.
        eps_d: f64,
    },
}

/// Default active-AO threshold (`CosxHalfTransform::Sparse::eps_ao`), from
/// the error model in `scripts/queue/out/cosx_sparse_prereg.md` (NOT tuned to
/// a measurement): the worst-case `Ktilde` perturbation from dropping
/// `|X| < eps_ao` rows is `~ sqrt(npts) ||A^g||_inf ||D||_inf eps_ao ~ 1e4 eps_ao`,
/// so 1e-10 puts the 1e-6 accuracy bar 1e2 away at the bound; the AO reach
/// only grows as `sqrt(ln(1/eps))`, so 1e-10 vs 1e-8 costs ~12% reach.
pub const COSX_DEFAULT_EPS_AO: f64 = 1e-10;

/// Default output-row threshold on `|D|` (`CosxHalfTransform::Sparse::eps_d`);
/// same error model and the same value as `COSX_DEFAULT_EPS_AO`.
pub const COSX_DEFAULT_EPS_D: f64 = 1e-10;

impl CosxHalfTransform {
    /// The sparse path at the pre-registered default thresholds.
    pub const SPARSE_DEFAULT: Self = Self::Sparse {
        eps_ao: COSX_DEFAULT_EPS_AO,
        eps_d: COSX_DEFAULT_EPS_D,
    };

    /// Strict config-string parser: `"sparse"` (default thresholds) or
    /// `"dense"`; anything else is an error, never a silent default.
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "sparse" => Ok(Self::SPARSE_DEFAULT),
            "dense" => Ok(Self::Dense),
            other => Err(FerricError::General(format!(
                "unknown cosx_half_transform '{other}': valid options are 'sparse' (default) and 'dense'"
            ))),
        }
    }

    /// The config-string spelling (`"sparse"` for any thresholds).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Sparse { .. } => "sparse",
        }
    }
}

/// Lebedev orders a COSX grid accepts: every tabulated order except the
/// three rules with negative weights (74, 230, 266), because the exchange
/// build factors each grid weight as `sqrt(|w|)`.
/// `ferric_quadrature::lebedev::lebedev` PANICS on an untabulated order, so
/// a grid config is validated against this list up front and rejected with a
/// typed error instead.
pub const SUPPORTED_ANGULAR_ORDERS: [usize; 29] =
    ferric_quadrature::lebedev::POSITIVE_WEIGHT_ORDERS;

/// Validate a COSX grid config: positive radial count, a tabulated Lebedev
/// order, and — when pruned — a peak order the scheme has a region table for.
pub fn validate_grid(grid: &AtomicGridConfig) -> Result<(), FerricError> {
    if grid.n_radial == 0 {
        return Err(FerricError::General(
            "cosx grid: radial point count must be > 0".into(),
        ));
    }
    if !SUPPORTED_ANGULAR_ORDERS.contains(&grid.n_angular) {
        return Err(FerricError::General(format!(
            "cosx grid: angular order {} is not a positive-weight Lebedev rule \
             (supported: {:?})",
            grid.n_angular, SUPPORTED_ANGULAR_ORDERS
        )));
    }
    match grid.prune {
        None => {}
        Some(ferric_dft::prune::PruneScheme::Sgx) => {
            ferric_dft::prune::sgx_region_orders(grid.n_angular)
                .map_err(|e| FerricError::General(format!("cosx grid: {e}")))?;
        }
        Some(
            ferric_dft::prune::PruneScheme::NwchemLike
            | ferric_dft::prune::PruneScheme::NwchemRadial,
        ) => {
            ferric_dft::prune::region_orders(grid.n_angular)
                .map_err(|e| FerricError::General(format!("cosx grid: {e}")))?;
        }
        Some(ferric_dft::prune::PruneScheme::DefGrid(_)) => {
            return Err(FerricError::General(
                "cosx grid: 'defgrid1/2/3' is an XC grid scheme; use 'sgx', 'nwchem' or 'none'"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// A COSX grid from its user-facing parts: radial count, peak Lebedev order
/// and a prune spelling (`None` / `"none"` = flat; `"sgx"` = the pruned COSX
/// scheme; `"nwchem"` = the XC grids' NWChem-like scheme). Strict: unknown
/// spellings and orders the scheme has no table for are errors.
pub fn grid_from_parts(
    n_radial: usize,
    n_angular: usize,
    prune: Option<&str>,
) -> Result<AtomicGridConfig, FerricError> {
    let prune = match prune {
        None => None,
        Some(s) => ferric_dft::prune::PruneScheme::parse_config_str(s)?,
    };
    let grid = AtomicGridConfig {
        n_radial,
        n_angular,
        prune,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    };
    validate_grid(&grid)?;
    Ok(grid)
}

/// Apply the grid / final-pass knobs (CLI `[scf] cosx_grid`,
/// `cosx_final_pass`, `cosx_final_grid`; the same Python kwargs) to `cfg`.
///
/// * `grid`: replaces the SCF grid.
/// * `final_pass = Some(false)`: no final pass (an explicit `final_grid` with
///   it is a contradiction and an error).
/// * `final_pass = Some(true)`: final pass on `final_grid`, or on
///   [`COSX_DEFAULT_FINAL_GRID`] when none is given.
/// * `final_pass = None`: a given `final_grid` turns the pass on; otherwise
///   the default (`cfg.final_grid` as it came in) is kept.
pub fn apply_grid_knobs(
    cfg: &mut CosxConfig,
    grid: Option<AtomicGridConfig>,
    final_pass: Option<bool>,
    final_grid: Option<AtomicGridConfig>,
) -> Result<(), FerricError> {
    if let Some(g) = grid {
        validate_grid(&g)?;
        cfg.grid = g;
    }
    match (final_pass, final_grid) {
        (Some(false), Some(_)) => {
            return Err(FerricError::General(
                "cosx_final_pass = false contradicts an explicit cosx_final_grid; drop one".into(),
            ))
        }
        (Some(false), None) => {
            cfg.final_grid = None;
            cfg.final_pass_explicit = false;
        }
        (_, Some(g)) => {
            validate_grid(&g)?;
            cfg.final_grid = Some(g);
            cfg.final_pass_explicit = true;
        }
        (Some(true), None) => {
            if cfg.final_grid.is_none() {
                cfg.final_grid = Some(default_final_grid());
            }
            cfg.final_pass_explicit = true;
        }
        (None, None) => {}
    }
    Ok(())
}

/// The final grid [`apply_grid_knobs`] uses for `final_pass = true` without an
/// explicit grid: [`COSX_DEFAULT_FINAL_GRID`] as an `AtomicGridConfig`.
pub fn default_final_grid() -> AtomicGridConfig {
    let (n_radial, n_angular, prune) = COSX_DEFAULT_FINAL_GRID;
    AtomicGridConfig {
        n_radial,
        n_angular,
        prune,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    }
}

/// `(radial, peak angular, prune)` of the final grid a bare
/// `cosx_final_pass = true` selects. See `site/src/methods/scf.md`
/// ("Choosing how exchange is built") for the measurement behind it.
pub const COSX_DEFAULT_FINAL_GRID: (usize, usize, Option<ferric_dft::prune::PruneScheme>) =
    (50, 434, Some(ferric_dft::prune::PruneScheme::Sgx));

/// `(radial, peak angular, prune)` of the default COSX SCF grid. See
/// [`CosxConfig::grid`] for the measurement behind it.
pub const COSX_DEFAULT_GRID: (usize, usize, Option<ferric_dft::prune::PruneScheme>) =
    (35, 194, Some(ferric_dft::prune::PruneScheme::Sgx));

/// User-facing COSX knobs. Carried in `RhfConfig::cosx`.
#[derive(Debug, Clone)]
pub struct CosxConfig {
    /// The exchange (SCF) grid. Default: the pruned `sgx` (35,194) grid
    /// ([`COSX_DEFAULT_GRID`]), together with a final-grid pass on sgx
    /// (50,434) ([`CosxConfig::final_grid`]).
    ///
    /// Measured against exact exchange on eight molecules
    /// (`scripts/cosx_grid_sweep.py`, table in `site/src/methods/scf.md`):
    /// the SCF grid alone is more accurate than flat (50,110) on seven of
    /// the eight, 1.15x worse on methane/cc-pVDZ (9.2e-6 vs 8.0e-6 Ha); geometry
    /// drivers run without the final pass (it is energy-only), so their
    /// energies and gradients use it alone. The final pass decides the
    /// reported energy, and its error is that of the final grid's angular
    /// order (radial 50 -> 75 changed nothing): the worst per-atom HF error
    /// on the eight molecules is 2.5 uHa at a 302 peak (butane/def2-SVP,
    /// -3.4e-5 Ha), 0.44 uHa at 434 (-6.1e-6 Ha) and 0.16 uHa at 590, for
    /// +7-9% and +20% whole-SCF wall time over 302 (butane/def2-SVP HF,
    /// (H2O)16 PBE0/def2-SVP RIJCOSX; 2026-12-19). 434 is the default.
    /// [`CosxConfig::flat_reference`] is the flat (50,110) grid with no final
    /// pass.
    pub grid: AtomicGridConfig,
    /// Overlap fitting `K = 0.5(S S_num^{-1} Ktilde + h.c.)`. Default `true`.
    /// Measured to be net-negative on grids coarser than (50,110) and a ~10x
    /// reaction-energy improvement at (50,110) (water-favourable in that
    /// audit); disable to get the plain symmetrized Ktilde.
    pub overlap_fit: bool,
    /// DENSITY-DRIVEN shell-pair screen threshold for the A-build (md3c1e
    /// backend). Per sub-batch of `COSX_SUB_BATCH_POINTS` points, with
    /// `F = D X` already in hand, pair `(s1, s2)` is evaluated iff
    ///
    /// ```text
    ///     bound_A(s1, s2, batch) * max(fmax[s1], fmax[s2]) >= t,
    ///     fmax[s] = max_{mu in s, g in batch} |F_{mu,g}|,
    /// ```
    ///
    /// where `bound_A` is the Hölder pair bound of `ferric_integrals::cosx_screen`
    /// (`CoarseBounds::coarse_estimate_sphere` over the batch's bounding sphere;
    /// never underestimates `max|A^g_{mu,nu}|`, anchored there over all
    /// `(la, lb)` to `(4, 4)`). The `max` over BOTH shells is required because
    /// the block feeds `G_{s1} += A F_{s2}` AND the mirror `G_{s2} += A F_{s1}`;
    /// each dropped block perturbs a `G` element by `< t` per component it
    /// contributes, so one element's error is bounded by `t` times the number
    /// of dropped partner blocks feeding it, not by `t` itself. This is
    /// the Neese (2009) S-junction / sn-LinK `eps^K` idea: an integral-only
    /// screen keeps every significant pair at every point (kept fraction ~1 on
    /// small molecules, ~N^1 per point on alkanes — the A-build stays O(N^2)),
    /// while `F` is local to the point and is what makes the kept work O(N).
    ///
    /// `None` = unscreened (no pair bounds built at all). `Some(0.0)` is the
    /// screen's trivial limit and reproduces `None` bit-for-bit (anchored: the
    /// same blocks in the same order). The cosx_a backend has no batched
    /// screen; `Some(t > 0)` with `CosxBackend::CosxA` is refused.
    ///
    /// History: the first screen (2026-09-06) bounded a pair by
    /// `sqrt(max|S_block|)/d` from the SIGNED overlap, which is exactly zero
    /// for same-centre pairs whose overlap vanishes by symmetry (s–p, px–py)
    /// while their `A^g` is O(1) — water/cc-pVDZ at `t = 1e-7` gave
    /// `max|K_scr - K_unscr| = 0.71`. `t > 0` was refused until the bound was
    /// replaced (2026-09-07); `cosx_screened_k_matches_unscreened_below_grid_error`
    /// in `tests/cosx_k_anchors.rs` now pins the positive result.
    pub screen_thresh: Option<f64>,
    /// Which 3c1e kernel builds the `A^g` blocks. Default `Md3c1e`; `CosxA`
    /// is the slower libint2 path, kept so the two stay cross-checkable
    /// (`cosx_k_md3c1e_matches_cosx_a_backend` in `tests/cosx_k_anchors.rs`).
    pub backend: CosxBackend,
    /// Dense or shell-sparse block half transforms. Default
    /// `CosxHalfTransform::SPARSE_DEFAULT`; `Dense` is the byte-identical
    /// pre-sparse builder (`tests/cosx_sparse_anchors.rs`).
    pub half_transform: CosxHalfTransform,
    /// Points per group in the SCREENING decision (md3c1e backend). The
    /// kernel's `COSX_SUB_BATCH_POINTS` blocking is NOT affected — this splits
    /// only the bound test, and a pair kept by ANY group is evaluated for the
    /// whole sub-batch, so correctness is preserved by construction.
    ///
    /// `0` (the default) means one group per sub-batch, i.e. the unsplit
    /// screen, reproduced BITWISE (`tests/cosx_group_screen_anchors.rs`).
    ///
    /// # Why this knob exists, and why its default is `0`
    ///
    /// A 256-point Becke sub-batch is ~2.3 whole Lebedev spheres of one atom
    /// (the grid is emitted atom-major / radial-major / angular-minor), so its
    /// enclosing region is spatially large and `R_c` clamps to 0: the bound
    /// degenerates to its distance-free value on 68-80% of (pair, batch)
    /// decisions (`scripts/queue/out/snlink_python_results.md` §4.1). Splitting
    /// the bound test into contiguous groups shrinks the region and was
    /// expected to recover that.
    ///
    /// MEASURED (2026-09-09, butane/def2-SVP, (50,110)+fit, `t = 1e-7`, counts
    /// so exact rather than indicative): it does not pay.
    ///
    /// ```text
    ///   group | degenerate |     kept | bound evals
    ///       0 |     0.6515 | 0.791577 |     446 985   (unsplit)
    ///      64 |     0.6419 | 0.790572 |     756 377   (1.69x)
    ///      32 |     0.6441 | 0.790601 |   1 168 970   (2.62x)
    ///      16 |     0.6465 | 0.790603 |   1 994 693   (4.46x)
    ///       8 |     0.6423 | 0.790411 |   3 651 199   (8.17x)
    /// ```
    ///
    /// Kept work falls 0.12 PERCENTAGE POINTS for 8.2x the bound evaluations,
    /// and the degenerate fraction barely moves and not monotonically. The
    /// mechanism is live, not inert — forcing every group back to the whole
    /// sub-batch's region freezes `kept` at exactly the unsplit 90 512 912,
    /// where the real code reaches 90 379 536.
    ///
    /// `tests/cosx_region_diagnostics.rs` says why, and the reason is
    /// structural: only 33.6% of the degeneracy is the REGION reaching the pair
    /// midpoint (the part grouping can fix — it moves that 33.6% -> 24.2%),
    /// while 30.4% is `|AB|/2` eating the distance, which grouping cannot touch
    /// at all and whose share GROWS to 35.3% as the region shrinks. The screen
    /// is blind on most decisions because of the SHELL PAIRS, not because of
    /// the batch geometry — so a tighter enclosing volume is the wrong lever.
    ///
    /// CONFIRMED PAST THE LOCALITY ONSET (2026-09-09, size axis C4 -> C16, the
    /// last at 38.7 Bohr): the region term does not grow with molecular size,
    /// it COLLAPSES (37.9% -> 15.9% of the degeneracy) while `|AB|/2` stays
    /// dominant, because a Becke sub-batch is atom-local — its median extent is
    /// 2.028 Bohr at EVERY size while the diameter grows 3.70x. Adding carbons
    /// adds more sub-batches (301 -> 1075), not bigger ones. Butane was
    /// grouping's most favourable case, not its least.
    ///
    /// And the COST side degrades with size: the grouping multiplier is ~2x
    /// steeper at C8 than at C4 at every matched group size (17.49x vs 8.17x at
    /// G=8), because a lower kept fraction makes the first-group early-out fire
    /// less often. Benefit stays flat at 0.1-0.3 pp. So grouping gets worse with
    /// size on both sides of the trade.
    ///
    /// None of this is a criticism of the screen itself, which scales well
    /// unscreened-to-screened: kept work falls 0.792 (C4) -> 0.486 (C8) ->
    /// 0.307 (C12) at `screen_group = 0`. It is the ADDITION that does not pay.
    ///
    /// The knob is kept so the measurement stays reproducible, and its default
    /// is `0`. A non-zero value is NOT recommended. Pinned by
    /// `tests/cosx_group_screen_anchors.rs`, which is written to FAIL if this
    /// verdict is ever overturned.
    ///
    /// # If you make grouping pay, re-mutate anchor (b) FIRST
    ///
    /// `grouped_screen_k_matches_unscreened_below_grid_error` verifies that K
    /// is CORRECT. It does NOT verify that each group's bound is applied to
    /// that group's own points: two misalignment mutations were applied and
    /// both left it green, because at G=8 the union drops only 0.12 pp more
    /// work and a misassigned bound therefore cannot move K. Its green is not
    /// coverage of alignment, and it must be re-mutated before being trusted as
    /// such. See its doc comment and `scripts/queue/out/cosx_subbatch_bound_results.md` §5.1.
    pub screen_group: usize,
    /// fp64 threshold multiplier of the precision router (Laqua, Kussmann &
    /// Ochsenfeld, JCP 154, 214116 (2021), Sec. IV A: theta^fp64 = multiplier
    /// x theta; their recommended value is 1e5, VERIFIED). A kept (pair,
    /// sub-batch) unit is classified [`Route::F32`] iff its Hölder K-element
    /// bound `max_q est_q * fmax_q` is below `tau = fp64_multiplier *
    /// screen_thresh`, else [`Route::F64`]. `0.0` (the default and every f64
    /// run) disables the router: every kept pair is `F64`. This build
    /// classifies and counts (`CosxTimings::route_*`); every pair is still
    /// computed in f64 (K is bit-identical for every multiplier) unless the
    /// `f32_route` test seam is set. Requires
    /// the md3c1e backend and `screen_thresh > 0` when nonzero.
    pub fp64_multiplier: f64,
    /// Test seam for the unshipped `cosx-kern` kernel: `Some(sum)` computes
    /// the units the router classifies [`Route::F32`] with the f32 block
    /// (`Md3c1e::pair_block_f32`, primitive-pair sum `sum`); `None` (the
    /// default, and the only value any shipped path sets) computes every kept
    /// unit in f64, so K is bit-identical for every multiplier. Needs
    /// `fp64_multiplier > 0`. The fold stays f64 either way. HIDDEN AND
    /// TEST-ONLY: no shipped path (CLI, Python) sets it and the library does
    /// not consult `[gpu] mixed_kernels`; wiring it behind
    /// `GpuSettings::mixed_allows(MixedKernel::CosxKern)` is Task D6, in the
    /// commit that adds `cosx-kern` to `MixedKernelSet::SHIPPED`.
    #[doc(hidden)]
    pub f32_route: Option<PrimPairSum>,
    /// FINAL-GRID PASS (Psi4 `COSX_*_FINAL` + `COSX_MAXITER_FINAL = 1`; ORCA
    /// `UseFinalGridX`): after the SCF converges on [`CosxConfig::grid`], the
    /// exchange energy is evaluated ONCE more on this larger grid with the
    /// converged density, and the run reports
    ///
    /// ```text
    ///   E_final = E_scf + sum_s c_s ( tr[D_s K_final(D_s)] - tr[D_s K_scf(D_s)] )
    ///                   [ + dE_J, RI-J only: see CosxConfig::final_exact_j ]
    /// ```
    ///
    /// (`c = -c_x/4` for the closed-shell total density, `-c_x/2` per spin).
    /// Non-self-consistent: the orbitals stay those of the SCF grid. Every
    /// other knob (fit, screens, backend) is shared with the SCF grid. `None`
    /// = no final pass. The record is [`CosxFinalPass`] on
    /// `ScfResult::cosx_final`; analytic gradients differentiate the SCF-grid
    /// energy and the geometry drivers run without the pass (see
    /// [`CosxFinalPass`]). With `final_grid == grid` and no exact-J term (exact J,
    /// or `final_exact_j = false`) the pass reproduces `E_scf` bit for bit
    /// (anchored).
    pub final_grid: Option<AtomicGridConfig>,
    /// `true` when the final pass was asked for explicitly (CLI
    /// `cosx_final_pass` / `cosx_final_grid`, Python `cosx_final_pass=` /
    /// `cosx_final_grid=`, via [`apply_grid_knobs`]) rather than coming from
    /// [`Default`]. ROHF/ROKS has no final pass: an explicit request there is
    /// an error, the default one is dropped with a note.
    pub final_pass_explicit: bool,
    /// EXACT-J half of the final pass (RIJCOSX only): when the SCF fitted J
    /// (RI-J) and a final pass runs ([`CosxConfig::final_grid`] is `Some`),
    /// the pass also replaces the fitted Coulomb energy by the four-centre
    /// one on the converged density,
    ///
    /// ```text
    ///   dE_J = 1/2 ( tr[D J_exact(D)] - tr[D J_scf(D)] )
    /// ```
    ///
    /// (`D` the total density, `J_scf` the SCF's own fitted J, so the f32
    /// RI-J rounding is removed with the fit error). One J-only direct build
    /// ([`crate::direct_j::DirectJ`] at `integral_thresh`). Non-self-consistent
    /// and energy-only, like the grid half: gradients and geometry drivers
    /// are unchanged. Default `true`.
    ///
    /// MEASURED (2026-12-19, PBE0/def2-SVP water chains, 2.85 A spacing,
    /// `def2-universal-jkfit`, against exact J + exact K): the RIJCOSX error
    /// was -26.3 uHa per water, of which COSX itself (exact J, default
    /// grids) was +0.03 uHa per water; the rest is the RI-J fit (Coulomb
    /// metric, so always negative) and f32 RI-J rounding. With this term the
    /// error is the COSX error alone, for one J build (about 3% of the
    /// (H2O)16 SCF). Without RI-J (exact J already) it is skipped.
    pub final_exact_j: bool,
    /// Optional SCF grid SCHEDULE (ORCA style): early iterations on
    /// [`crate::cosx_schedule::CosxGridSchedule::coarse_grid`], then
    /// [`CosxConfig::grid`] once the incoming `max|ΔD|` falls below its
    /// `switch_dp_max`; the converged energy is defined by `grid` only (see
    /// [`crate::cosx_schedule`]). The final pass is unchanged. `None` (the
    /// default) = every iteration on `grid`, bit-identical to no schedule
    /// support. RHF/RKS and UHF/UKS only; ROHF/ROKS refuses it.
    pub schedule: Option<crate::cosx_schedule::CosxGridSchedule>,
    /// Contraction rotation of the md3c1e KERNEL's shells (module doc,
    /// "Contraction rotation"): `Some(mode)` = `mode`; `None` (the default)
    /// = `FERRIC_GC_ROTATE`, then `auto` ([`GcRotate::resolve`], the
    /// `[scf] gc_rotation` resolution). Exact in exact arithmetic (`G = T A'
    /// Tᵀ F`); the screens then run on the rotated shells, so the result
    /// agrees with `Off` to the screen's precision, not bitwise. A basis with
    /// nothing to rotate (def2, Pople, pcseg) and the cosx-a backend run the
    /// parent shells bit for bit under every value.
    pub gc_rotation: Option<GcRotate>,
    /// The two-electron kernel the exchange is built for: `Operator::coulomb()`
    /// (the default), `Operator::erf(ω)` or `Operator::erfc(ω)`. Only the
    /// point-charge potential `A^g` changes (`ferric_integrals::md3c1e`,
    /// "Range-separated kernels"); `X`, the masks and the overlap fit
    /// (geometry-only) are operator-independent. The screen keeps the
    /// Coulomb pair bound for erf (valid: `0 <= erf/r <= 1/r`) and uses the
    /// erfc-attenuated one for erfc (`PairBounds::attenuate_erfc`). md3c1e backend
    /// and f64 only: an attenuated operator with `CosxBackend::CosxA` or
    /// `fp64_multiplier > 0` is refused. The SCF drivers and the COSX
    /// gradient still refuse anything but Coulomb.
    pub operator: Operator,
    /// Reorder the grid so that every `COSX_BLOCK_POINTS` block, and every
    /// kernel sub-batch inside it, is spatially compact (recursive bisection,
    /// `ferric_dft::xc_batch::partition_points`). `false` (the default) keeps
    /// the grid's atom order, whose blocks straddle atoms: a compact block
    /// reaches fewer AOs, so the sparse half transforms and `K` products are
    /// smaller. Same points and weights, so `K` differs from the atom-ordered
    /// one by the screens' error (which blocks and sub-batches a shell is
    /// dropped from) and by rounding. The order depends on the coordinates
    /// only. Applies to every grid built from this config (SCF, coarse
    /// schedule, final pass). The COSX gradient builds its own atom-ordered
    /// grid with owners and weight derivatives and does not read this.
    pub spatial_blocks: bool,
}

/// The record of a COSX final-grid pass ([`CosxConfig::final_grid`]).
///
/// What the GRADIENT differentiates: the SCF-grid energy `e_scf_grid`, never
/// `e_final`. `e_final` is not variational in the orbitals (they were
/// converged on the SCF grid), so its exact gradient would need an orbital
/// response on top of the final-grid derivative; ORCA's final-grid gradient
/// omits that response. ferric keeps the gradient exact for the energy it
/// differentiates, and the geometry drivers (optimize, finite-difference
/// frequencies) therefore run WITHOUT the final pass so that energy and
/// gradient belong to one surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosxFinalPass {
    /// The SCF energy on the SCF grid (`ScfResult::energy` without the pass).
    pub e_scf_grid: f64,
    /// `e_scf_grid` plus the final-grid exchange correction and, under RI-J,
    /// the exact-J correction (`delta_k + delta_j`); this is what
    /// `ScfResult::energy` reports.
    pub e_final: f64,
    /// Exchange-grid points of the SCF grid.
    pub npts_scf: usize,
    /// Exchange-grid points of the final grid.
    pub npts_final: usize,
    /// The final-grid exchange correction, `sum_s c_s (tr[D_s K_final] -
    /// tr[D_s K_scf])`.
    pub delta_k: f64,
    /// The exact-J correction `1/2 (tr[D J_exact] - tr[D J_scf])`
    /// ([`CosxConfig::final_exact_j`]); `None` when J was not fitted or the
    /// term is off. `e_final = e_scf_grid + delta_k + delta_j`.
    pub delta_j: Option<f64>,
}

/// The exact-J half of a final pass ([`CosxConfig::final_exact_j`]): the
/// total density, the J the SCF built from it (its fitted RI-J) and what a
/// four-centre J-only build needs.
pub struct FinalPassJ<'x> {
    /// The converged total density (`D_alpha + D_beta`).
    pub d_total: &'x Array2<f64>,
    /// `J_scf(d_total)`: the SCF's last J, built from `d_total`.
    pub j_scf: &'x Array2<f64>,
    /// Schwarz bounds of the SCF (the direct builders' screen).
    pub bounds: &'x crate::screening::SchwarzBounds,
    /// The SCF's `integral_thresh`.
    pub thresh: f64,
}

/// `1/2 (tr[D J_exact(D)] - tr[D J_scf])` for [`FinalPassJ`]: one J-only
/// direct build. The two traces are accumulated in the same element order.
pub fn final_pass_exact_j_delta(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    mem_budget: usize,
    xj: &FinalPassJ<'_>,
) -> Result<f64, FerricError> {
    let n = prep.nbasis();
    let mut j = Array2::<f64>::zeros((n, n));
    let mut dj = crate::direct_j::DirectJ::new(ctx, prep, xj.bounds, xj.thresh, mem_budget);
    crate::fock::JBuilder::build(&mut dj, xj.d_total, &mut j)?;
    // A SIGINT leaves DirectJ's walk partial but `Ok`: refuse the partial J
    // rather than report an energy built from it.
    ctx.check_interrupted()?;
    let te: f64 = (xj.d_total * &j).sum();
    let ts: f64 = (xj.d_total * xj.j_scf).sum();
    Ok(0.5 * (te - ts))
}

/// Run the final-grid pass for converged densities.
///
/// `terms` lists `(D_s, K_scf(D_s), c_s)`: each density, the exchange matrix
/// the SCF grid produced FROM THAT DENSITY (the solver's last K, so the SCF
/// grid is not rebuilt), and its coefficient in the energy. Returns
/// `(delta, npts_final)` with `delta = sum_s c_s (tr[D_s K_final] - tr[D_s
/// K_scf])`. The two traces are accumulated in the same element order, so a
/// final grid identical to the SCF grid gives `delta == 0.0` exactly.
pub fn final_pass_delta(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    cfg: &CosxConfig,
    final_grid: &AtomicGridConfig,
    mem_budget: usize,
    terms: &[(&Array2<f64>, &Array2<f64>, f64)],
) -> Result<(f64, usize), FerricError> {
    let fcfg = CosxConfig {
        grid: final_grid.clone(),
        final_grid: None,
        ..cfg.clone()
    };
    let mut fb = CosxK::new(ctx, mol, prep, fcfg, mem_budget)?;
    let n = prep.nbasis();
    let mut kf = Array2::<f64>::zeros((n, n));
    let mut delta = 0.0;
    for &(d, ks, c) in terms {
        kf.fill(0.0);
        fb.build(d, &mut kf)?;
        let tf: f64 = (d * &kf).sum();
        let ts: f64 = (d * ks).sum();
        delta += c * (tf - ts);
    }
    Ok((delta, fb.npts()))
}

/// [`final_pass_delta`] plus the bookkeeping every solver needs: point
/// counts, the [`CosxFinalPass`] record and one printed line naming both
/// energies (`e_scf` is the converged SCF-grid energy).
#[allow(clippy::too_many_arguments)]
pub fn run_final_pass(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    cfg: &CosxConfig,
    final_grid: &AtomicGridConfig,
    mem_budget: usize,
    e_scf: f64,
    terms: &[(&Array2<f64>, &Array2<f64>, f64)],
    exact_j: Option<FinalPassJ<'_>>,
) -> Result<CosxFinalPass, FerricError> {
    let (delta_k, npts_final) =
        final_pass_delta(ctx, mol, prep, cfg, final_grid, mem_budget, terms)?;
    let delta_j = final_pass_j_term(ctx, prep, cfg, mem_budget, exact_j.as_ref())?;
    let npts_scf = ferric_dft::grid::atomic_grid_point_count(mol, &cfg.grid, cfg.grid.prune)?;
    let rec = CosxFinalPass {
        e_scf_grid: e_scf,
        e_final: e_scf + delta_k + delta_j.unwrap_or(0.0),
        npts_scf,
        npts_final,
        delta_k,
        delta_j,
    };
    report_final_pass(&rec);
    Ok(rec)
}

/// The exact-J term of [`run_final_pass`]: `Some` when the solver passed one
/// (J was fitted) and [`CosxConfig::final_exact_j`] is on.
fn final_pass_j_term(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    cfg: &CosxConfig,
    mem_budget: usize,
    exact_j: Option<&FinalPassJ<'_>>,
) -> Result<Option<f64>, FerricError> {
    exact_j
        .filter(|_| cfg.final_exact_j)
        .map(|xj| final_pass_exact_j_delta(ctx, prep, mem_budget, xj))
        .transpose()
}

/// The printed lines of a final pass: the grid half, then the exact-J half
/// when it ran.
fn report_final_pass(rec: &CosxFinalPass) {
    eprintln!(
        "[ferric] COSX final grid: E(SCF grid, {} pts) = {:.10}  E(final grid, {} pts) = {:.10}  \
         dE = {:+.3e} Ha (non-self-consistent; reported energy = final)",
        rec.npts_scf,
        rec.e_scf_grid,
        rec.npts_final,
        rec.e_scf_grid + rec.delta_k,
        rec.delta_k
    );
    if let Some(dj) = rec.delta_j {
        eprintln!(
            "[ferric] RIJCOSX exact J: fitted J replaced by four-centre J on the converged \
             density, dE = {dj:+.3e} Ha; reported energy = {:.10}",
            rec.e_final
        );
    }
}

/// Default density-driven screen threshold (`CosxConfig::screen_thresh`).
/// Measured 2026-09-07 (`tests/cosx_screen_sweep.rs`, (50,110)+fit, one
/// thread, `max|K_scr - K_unscr|` vs the grid error against the direct K):
///
/// ```text
///   water/cc-pVDZ   grid err 5.6e-5 | t=1e-6: 3.1e-8 | t=1e-7: 1.6e-10 | t=1e-8: 2.9e-12
///   butane/def2-SVP grid err 2.9e-4 | t=1e-6: 1.3e-5 | t=1e-7: 7.6e-7  | t=1e-8: 7.4e-8
/// ```
///
/// 1e-7 is the loosest value that keeps the screen error below 1e-6 on both
/// (2.6e-3 of the butane grid error); 1e-6 breaks the bar on butane.
pub const COSX_DEFAULT_SCREEN_THRESH: f64 = 1e-7;

/// Extra factor on the pair-screen threshold when the kernel runs on
/// contraction-rotated shells (module doc, "Contraction rotation"): the
/// kernel screens at `COSX_ROT_SCREEN_FACTOR · t / ||T||_inf`.
///
/// EMPIRICAL: the largest factor tested that passes, on seven systems.
/// Why a measured factor and not a derived one: dividing by `||T||_inf`
/// already gives each `G` element the parent's worst-case bound (`t` per
/// dropped partner block); what differs is how tight the Hölder bound is on
/// the rotated shells (fewer primitives), so the rotated screen drops more
/// blocks near the threshold, and the exchange energy, a signed sum over
/// all of them, can be looser while every `max|ΔK|` is tighter. The factor
/// is the largest of the sweep (1, 0.3, 0.1, 0.03, 0.01) that is no looser
/// than the parent screen at `t = 1e-7` in BOTH `max|ΔK|` and `|ΔE_K|` on
/// every system measured (2026-12-06, `tests/cosx_gc_rotation.rs`
/// `rotated_screen_validation_sweep`, converged RIJCOSX densities, errors
/// against the unscreened build; `max|ΔK|` / `ΔE_K` in Ha):
///
/// | system / basis | parent | factor 1 | factor 0.3 | factor 0.03 |
/// |---|---:|---:|---:|---:|
/// | butane / cc-pVDZ | 2.0e-7 / −1.3e-9 | 3.9e-7 / +5.2e-8 | 9.1e-8 / +1.7e-8 | 6.9e-9 / +2.4e-10 |
/// | benzene / cc-pVDZ | 5.2e-7 / −9.5e-9 | 7.1e-7 / −4.2e-8 | 1.3e-7 / −3.8e-8 | 1.1e-8 / −2.1e-10 |
/// | naphthalene / cc-pVDZ | 1.1e-6 / −2.9e-8 | 7.2e-7 / +9.7e-8 | 3.8e-7 / −3.1e-8 | 4.1e-8 / −2.6e-9 |
/// | (H2O)6 / cc-pVDZ | 1.1e-6 / +6.3e-9 | 7.0e-7 / +5.9e-8 | 2.3e-7 / −5.3e-9 | 1.2e-8 / −3.9e-10 |
/// | CCl4 / cc-pVDZ | 6.2e-8 / −4.0e-9 | 9.7e-8 / −2.3e-8 | 4.0e-8 / −5.4e-10 | 8.1e-9 / +3.1e-10 |
/// | acetate⁻ / cc-pVDZ | 1.1e-7 / −7.6e-10 | 1.4e-7 / −6.2e-10 | 4.4e-8 / +8.6e-9 | 3.4e-9 / −1.6e-10 |
/// | acetate⁻ / aug-cc-pVDZ | 1.2e-7 / +7.7e-10 | 1.4e-7 / −6.3e-10 | 4.4e-8 / +8.9e-9 | 3.4e-9 / −7.5e-11 |
/// | acetate⁻ / cc-pVTZ | 3.9e-7 / +3.1e-9 | 2.4e-7 / −4.5e-9 | 4.4e-8 / +6.5e-10 | 4.8e-9 / +7.9e-11 |
/// | benzene / cc-pVTZ | 8.5e-7 / +4.3e-8 | 5.0e-7 / +1.8e-7 | 2.2e-7 / +1.0e-8 | 8.9e-9 / −4.4e-11 |
///
/// 0.3 (the first calibration, on alkanes only) was looser in `ΔE_K` on
/// five cc-pVDZ rows and 0.1 still on two (butane, acetate). The SCF energy
/// error equals `ΔE_K` to three digits where both were measured. At 0.03
/// the rotated kernel still keeps fewer pairs than the parent on every row.
/// Pinned on butane and acetate⁻ (cc-pVDZ) by
/// `rotated_screen_error_stays_below_the_screen_bar`; seen to fail there at
/// factors 1 and 0.3.
pub const COSX_ROT_SCREEN_FACTOR: f64 = 0.03;

/// Default `CosxConfig::fp64_multiplier` when the CLI enables the router
/// (`[gpu] precision = "mixed"` with `cosx-kern` allowed). Source: Laqua,
/// Kussmann & Ochsenfeld, JCP 154, 214116 (2021), Sec. IV A: "a fp64 threshold
/// multiplier of 10^5" (VERIFIED, plan section 3.2 V2). A SEED: the shipped
/// default is decided by Task D2's two-sided sweep, not by this constant.
/// The library default (`CosxConfig::default`) stays `0.0` (router off).
pub const COSX_DEFAULT_FP64_MULTIPLIER: f64 = 1e5;

impl Default for CosxConfig {
    fn default() -> Self {
        let (n_radial, n_angular, prune) = COSX_DEFAULT_GRID;
        Self {
            grid: AtomicGridConfig {
                n_radial,
                n_angular,
                prune,
                weight_cut: None,
                partition: ferric_dft::becke::PartitionScheme::Becke,
            },
            final_grid: Some(default_final_grid()),
            final_pass_explicit: false,
            ..Self::flat_reference()
        }
    }
}

impl CosxConfig {
    /// The flat (50,110) grid with no final pass, and every other knob at its
    /// default. The grid many COSX accuracy and screening measurements in
    /// this crate's tests were taken on; tests that measure against it pin it
    /// here rather than through `Default`.
    pub fn flat_reference() -> Self {
        Self {
            grid: AtomicGridConfig {
                n_radial: 50,
                n_angular: 110,
                prune: None,
                weight_cut: None,
                partition: ferric_dft::becke::PartitionScheme::Becke,
            },
            overlap_fit: true,
            screen_thresh: Some(COSX_DEFAULT_SCREEN_THRESH),
            backend: CosxBackend::Md3c1e,
            half_transform: CosxHalfTransform::SPARSE_DEFAULT,
            screen_group: 0,
            fp64_multiplier: 0.0,
            f32_route: None,
            final_grid: None,
            final_pass_explicit: false,
            final_exact_j: true,
            schedule: None,
            gc_rotation: None,
            operator: Operator::coulomb(),
            spatial_blocks: false,
        }
    }
}

/// Wall-time split of the most recent `build`, for measurement. Seconds are
/// summed over all worker threads for the A-build segments (`a_build_s`,
/// `contract_s`), i.e. they equal wall time only on one thread.
#[derive(Debug, Clone, Copy, Default)]
pub struct CosxTimings {
    /// AO values on the grid (`X = sqrt(w) chi`), all blocks.
    pub ao_eval_s: f64,
    /// `A^g` construction, summed over threads: the libint2 per-point sweep
    /// (cosx_a) or the md3c1e kernel time with the callback time subtracted.
    pub a_build_s: f64,
    /// The `G = A^g F` contraction, summed over threads: per-point GEMVs
    /// (cosx_a) or the in-callback block accumulation (md3c1e).
    pub contract_s: f64,
    /// Block GEMMs: `F = D X` (or `C (C^T X)`), `Ktilde += X G^T`, `S_num += X X^T`
    /// (`= half_s + ktilde_s + snum_s`; sparse: including their gathers/scatters).
    pub blas_s: f64,
    /// The `F` half transform alone (sparse: `D[Λ,A]` gather + GEMM + row scatter).
    pub half_s: f64,
    /// `Ktilde += X G^T` alone (sparse: `G[B]` gather + GEMM + scatter-add).
    pub ktilde_s: f64,
    /// `S_num += X X^T` alone (first build with the fit only).
    pub snum_s: f64,
    /// Sparse only: mask construction (`A` from `X`, `Λ` from the shell-block
    /// maxima of `D`) plus the `X[A]` gather. 0 on the dense path.
    pub gather_s: f64,
    /// Mean over blocks of `|A| / nbf` (active AOs; 1.0 on the dense path).
    pub active_ao_frac: f64,
    /// Smallest per-block `|A| / nbf`.
    pub active_ao_frac_min: f64,
    /// Largest per-block `|A| / nbf`.
    pub active_ao_frac_max: f64,
    /// Mean over blocks of `|Λ| / nbf` (rows of `F` computed; 1.0 dense).
    pub lambda_frac: f64,
    /// Mean over blocks of `|B| / nbf` (columns of `Ktilde` accumulated; 1.0
    /// dense, and 1.0 for the cosx_a backend which reports no touched shells).
    pub out_ao_frac: f64,
    /// Blocks processed (the denominator of the three means).
    pub n_blocks: usize,
    /// Overlap-fit finalization (Cholesky on first build + two triangular solves + `S Z`).
    pub fit_s: f64,
    /// Whole `build` call, wall.
    pub total_s: f64,
    /// Shell pairs evaluated after screening, summed over points.
    pub pairs_kept: usize,
    /// Shell pairs that pass the GEOMETRY-ONLY part of the screen
    /// (`bound_A >= t`, i.e. what an integral-magnitude screen would keep),
    /// summed over points. Equals `pairs_total` when unscreened;
    /// `pairs_kept <= pairs_kept_geom` always. Diagnostic only — it is what
    /// lets the density-driven screen be compared against an integral-only
    /// one without a second mode.
    pub pairs_kept_geom: usize,
    /// Shell pairs considered, summed over points.
    pub pairs_total: usize,
    /// Region-bound evaluations performed by the screen, summed over points.
    /// The COST side of `CosxConfig::screen_group`: grouping by `G` multiplies
    /// this by up to `G` (less, because the scan stops at the first group that
    /// keeps the pair). 0 when unscreened.
    pub bound_evals: usize,
    /// Of `bound_evals`, how many returned the bound's distance-free `R = 0`
    /// value — the screen running blind. This is the fraction the sub-batched
    /// screen exists to move; see `CosxConfig::screen_group` for what it was
    /// measured to do.
    pub screen_degenerate: usize,
    /// Kept (shell pair, sub-batch) units the router classified (unscaled by
    /// the sub-batch's point count, unlike `pairs_kept`). Without a screen
    /// (`screen_thresh = None`) every pair is kept, so every pair-sub-batch
    /// unit is tallied as `Route::F64` (the router itself is refused there);
    /// 0 only for the cosx-a backend, which has no routing.
    pub route_units: usize,
    /// Sum over kept units of the sub-batch's point count; equals `pairs_kept`
    /// exactly (both count kept units x points).
    pub route_points: usize,
    /// Of `route_units`, the units classified [`Route::F32`].
    pub route_f32_units: usize,
    /// Flop-weighted F32 share: `sum_F32 pair_flops * points / sum_kept
    /// pair_flops * points` (`Md3c1e::pair_flops_per_point`); 0.0 when the
    /// router is off or nothing is kept.
    pub route_f32_flop_share: f64,
    /// Numerator of `route_f32_flop_share`: flops per point x points, summed
    /// over F32 units (0 when the router is off; the flop table is only built
    /// for a nonzero multiplier).
    pub route_f32_flops: u64,
    /// Denominator of `route_f32_flop_share`: the same sum over all kept
    /// units (0 when the router is off).
    pub route_flops: u64,
    /// Units actually computed by the f32 block (`CosxConfig::f32_route`).
    pub f32_blocks: usize,
    /// `F32` units recomputed in f64 after a non-finite f32 element.
    pub f32_fallbacks: usize,
    /// `tau = fp64_multiplier * screen_thresh` in force (0.0 = router off).
    pub fp64_tau: f64,
    /// Contraction columns the kernel's shells were rotated by
    /// ([`CosxConfig::gc_rotation`]); 0 = the parent shells.
    pub gc_rotated_columns: usize,
}

/// One `T` per rayon worker (plus a spare for non-pool threads) — same
/// rationale as `ferric_integrals::engine_pool`, which only builds 2e
/// engines. Holds libint2 nuclear engines (cosx_a) or kernel scratch (md3c1e).
struct ThreadSlots<T> {
    slots: Vec<Mutex<T>>,
}

impl<T> ThreadSlots<T> {
    fn new(mut make: impl FnMut() -> Result<T, FerricError>) -> Result<Self, FerricError> {
        let n = rayon::current_num_threads().max(1) + 1;
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(Mutex::new(make()?));
        }
        Ok(Self { slots })
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let idx = rayon::current_thread_index().unwrap_or(self.slots.len() - 1);
        let slot = idx.min(self.slots.len() - 1);
        let mut v = self.slots[slot].lock().unwrap();
        f(&mut v)
    }
}

/// Backend-specific per-worker state, created on the first `build` (the slot
/// count follows the rayon pool the build runs in).
enum Workers {
    CosxA(ThreadSlots<Engine>),
    Md3c1e(ThreadSlots<Md3c1eScratch>),
}

/// Cached Cholesky factor of `S_num = X X^T` (lower `L` and its transpose,
/// both in standard layout for the LAPACK triangular solves).
struct SnumFactor {
    l: Array2<f64>,
    lt: Array2<f64>,
}

/// COSX exchange builder. See the module doc.
pub struct CosxK<'a> {
    ctx: &'a ParallelContext,
    mol: &'a Molecule,
    prep: &'a PreparedBasis,
    cfg: CosxConfig,
    points: Vec<[f64; 3]>,
    sqrt_w: Vec<f64>,
    /// The pair screen's data, one record per shell pair (md3c1e with a
    /// `screen_thresh`; the cosx_a backend runs unscreened).
    bounds: Option<CoarseBounds>,
    /// Analytic AO overlap `S`, only when `overlap_fit`.
    s_ao: Option<Array2<f64>>,
    /// Geometry-only; built during the first `build` and reused.
    snum: Option<SnumFactor>,
    /// md3c1e kernel state (`Some` iff `cfg.backend == Md3c1e`); geometry-only.
    /// Built on the ROTATED shells when `rot` is set (so are `bounds`).
    kernel: Option<Md3c1e>,
    /// The kernel's contraction rotation (`None`: parent shells).
    rot: Option<RotatedBasis>,
    /// Multiplier of the kernel's screen thresholds: `COSX_ROT_SCREEN_FACTOR
    /// / ||T||_inf` with `rot` (`||T||_inf = max_k sum_m |T_km|`, the
    /// back-transform's amplification), 1.0 without one.
    rot_screen_scale: f64,
    /// Per-pair flops per point (`Md3c1e::pair_flops_table`); empty unless the
    /// router is on (`fp64_multiplier > 0`).
    pair_flops: Vec<u64>,
    workers: Option<Workers>,
    /// AO offset of every shell (libint2 order; the sparse masks are shell-granular).
    shell_off: Vec<usize>,
    /// Functions per shell.
    shell_dim: Vec<usize>,
    last: CosxTimings,
    /// Density-independent per-block data of the sparse path kept between
    /// builds ([`CosxK::set_basis_cache_bytes`]); empty and inert by default.
    xcache: Mutex<XCache>,
    /// Grid blocks whose kernel sub-batches share one parallel region
    /// ([`block_group_len`]). Scheduling only: `K` does not depend on it.
    block_group: usize,
    /// `FERRIC_TIMING` phase table over every build of this builder, printed
    /// on drop (inert when timing is off). A `Mutex` only because the kernel
    /// closures borrow `self` across threads; it is locked at phase
    /// boundaries, never inside a parallel region.
    phases: Mutex<PhaseAccumulator>,
    /// `FERRIC_TIMING` sub-batch balance over every build (see [`SubBatchStats`]).
    sub_stats: Mutex<SubBatchStats>,
    /// `FERRIC_TIMING` kernel profile per `L = l_1 + l_2` over every build.
    class_stats: Mutex<[ClassStat; MAX_LTOT + 1]>,
}

/// Kernel work of one angular class `L = l_1 + l_2` (`FERRIC_TIMING` only):
/// kept units, their primitive pairs (non-zero coefficients only) and the
/// kernel's block time, all summed over sub-batch points.
#[derive(Debug, Default, Clone, Copy)]
struct ClassStat {
    /// Kept shell pairs x points.
    pair_pts: u64,
    /// Primitive pairs of those units x points.
    prim_pts: u64,
    /// Kernel time of those units (route decision to fold callback), ns,
    /// summed over threads.
    ns: u64,
}

/// Kernel load balance, summed over every kernel region of every build: the
/// busy time of each md3c1e sub-batch task and, per region, the slowest one.
/// A region ends at a join, so `sum / max_sum` is the most cores the kernel
/// phase can keep busy whatever the pool size.
#[derive(Debug, Default, Clone, Copy)]
struct SubBatchStats {
    /// Sub-batch tasks run.
    n: usize,
    /// Kernel regions run (one per block group).
    blocks: usize,
    /// Sum over tasks of their wall time, seconds.
    sum_s: f64,
    /// Sum over regions of the slowest task's wall time, seconds.
    max_sum_s: f64,
}

impl<'a> std::fmt::Debug for CosxK<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CosxK")
            .field("cfg", &self.cfg)
            .field("npts", &self.points.len())
            .finish_non_exhaustive()
    }
}

impl<'a> CosxK<'a> {
    /// Build the grid (and pair bounds / overlap if configured) for `mol`.
    ///
    /// `mem_budget` is the resolved byte budget (0 = resolve via
    /// `ferric_core::memory::resolve_budget_bytes`); construction fails fast
    /// if one block's scratch plus the per-thread `A^g` matrices exceed it.
    pub fn new(
        ctx: &'a ParallelContext,
        mol: &'a Molecule,
        prep: &'a PreparedBasis,
        cfg: CosxConfig,
        mem_budget: usize,
    ) -> Result<Self, FerricError> {
        if ctx.size > 1 {
            return Err(FerricError::General(format!(
                "CosxK: MPI striping is not implemented (world size {}); run COSX on a single rank",
                ctx.size
            )));
        }
        validate_grid(&cfg.grid)?;
        let point_kernel = PointKernel::from_operator(&cfg.operator)
            .map_err(|e| FerricError::General(format!("CosxK: {e}")))?;
        if point_kernel != PointKernel::Coulomb {
            if cfg.backend != CosxBackend::Md3c1e {
                return Err(FerricError::General(
                    "CosxK: an erf/erfc operator is implemented for the md3c1e backend only \
                     (the cosx-a backend is libint2's Coulomb nuclear engine)"
                        .into(),
                ));
            }
            if cfg.fp64_multiplier > 0.0 {
                return Err(FerricError::General(
                    "CosxK: fp64_multiplier > 0 (the f32 router) is Coulomb-only; use 0 with an \
                     erf/erfc operator"
                        .into(),
                ));
            }
        }
        let mut phases = PhaseAccumulator::new();
        let tok = phases.begin("cosx:grid+bounds (new)");
        let grid = build_atomic_grid_pruned(mol, &cfg.grid, cfg.grid.prune)?;
        if grid.is_empty() {
            return Err(FerricError::General("CosxK: empty exchange grid".into()));
        }
        let mut points: Vec<[f64; 3]> = grid.iter().map(|p| p.xyz).collect();
        let mut sqrt_w: Vec<f64> = grid.iter().map(|p| p.weight.abs().sqrt()).collect();
        if cfg.spatial_blocks {
            // Everything later built per point (`X`, `F`, `G`, the AO cache)
            // is computed from these two in their order.
            let order = spatial_order(&points);
            points = order.iter().map(|&i| points[i as usize]).collect();
            sqrt_w = order.iter().map(|&i| sqrt_w[i as usize]).collect();
        }
        // The kernel shells are the parent's, rotated or not: same count.
        let bounds_bytes = if screens_pairs(&cfg) {
            CoarseBounds::bytes_for(prep.nshells())
        } else {
            0
        };
        let block_group = check_budget(
            prep.nbasis(),
            cfg.backend,
            cfg.half_transform,
            bounds_bytes,
            mem_budget,
        )?;
        if let CosxHalfTransform::Sparse { eps_ao, eps_d } = cfg.half_transform {
            if !(eps_ao >= 0.0 && eps_ao.is_finite() && eps_d >= 0.0 && eps_d.is_finite()) {
                return Err(FerricError::General(format!(
                    "CosxK: sparse half-transform thresholds must be finite and >= 0 (eps_ao = {eps_ao}, eps_d = {eps_d}); 0 is the dense limit"
                )));
            }
        }
        let rot = match (cfg.backend, GcRotate::resolve(cfg.gc_rotation)?.level()) {
            (CosxBackend::Md3c1e, Some(level)) => RotatedBasis::detect_prepared(prep, level)?,
            _ => None,
        };
        let kprep: &PreparedBasis = rot.as_ref().map_or(prep, |r| &r.prep);
        // The rotated contractions are raw (libint renormalizes them; `T` is
        // defined against the normalized functions), the parent ones are
        // normalized at load time and used as stored (bitwise).
        let rotated = rot.is_some();
        let make_kernel = |p| {
            if rotated {
                Md3c1e::new_renormalized(p)
            } else {
                Md3c1e::new(p)
            }
        };
        let kernel = match cfg.backend {
            CosxBackend::Md3c1e => Some(
                make_kernel(kprep)
                    .map_err(|e| {
                        FerricError::General(format!(
                            "CosxK: the md3c1e backend cannot handle this basis ({e}); select cosx_backend = \"cosx-a\""
                        ))
                    })?
                    .with_point_kernel(point_kernel)?,
            ),
            CosxBackend::CosxA => None,
        };

        if cfg.backend == CosxBackend::CosxA && matches!(cfg.screen_thresh, Some(t) if t > 0.0) {
            return Err(FerricError::General(
                "CosxK: screen_thresh > 0 is implemented for the md3c1e backend only (density-driven, per \
                 sub-batch); the cosx-a cross-check backend runs unscreened. Use backend Md3c1e, or set \
                 screen_thresh to None / Some(0.0) with CosxA (the CLI does this for cosx_backend = \"cosx-a\")"
                    .into(),
            ));
        }
        check_router(&cfg)?;
        let pair_flops = match (&kernel, cfg.fp64_multiplier > 0.0) {
            (Some(k), true) => k.pair_flops_table(),
            _ => Vec::new(),
        };
        // The short-range kernel decays as a Gaussian beyond ~1/ω: bound it
        // so (the Coulomb 1/R bound is valid but keeps pairs erfc kills).
        let erfc_omega = match point_kernel {
            PointKernel::Erfc { omega } => Some(omega),
            _ => None,
        };
        let bounds = screens_pairs(&cfg)
            .then(|| CoarseBounds::build(kprep, rotated, erfc_omega))
            .transpose()?;
        let s_ao = cfg
            .overlap_fit
            .then(|| ferric_integrals::oneelectron::overlap(prep));
        phases.stop(tok);

        Ok(Self {
            ctx,
            mol,
            prep,
            cfg,
            points,
            sqrt_w,
            bounds,
            s_ao,
            snum: None,
            pair_flops,
            kernel,
            rot_screen_scale: rot.as_ref().map_or(1.0, |r| {
                let amp = (0..prep.nshells())
                    .map(|k| r.row(k).iter().map(|(_, t)| t.abs()).sum::<f64>())
                    .fold(1.0_f64, f64::max);
                COSX_ROT_SCREEN_FACTOR / amp
            }),
            rot,
            workers: None,
            shell_off: prep.shell_offsets()[..prep.nshells()].to_vec(),
            shell_dim: prep.shell_dims().to_vec(),
            last: CosxTimings::default(),
            xcache: Mutex::new(XCache::default()),
            block_group,
            phases: Mutex::new(phases),
            sub_stats: Mutex::new(SubBatchStats::default()),
            class_stats: Mutex::new([ClassStat::default(); MAX_LTOT + 1]),
        })
    }

    /// Open a `FERRIC_TIMING` phase (`None`, no clock read, when timing is off).
    fn tbegin(&self, label: &'static str) -> Option<PhaseToken> {
        if !ferric_core::timing::enabled() {
            return None;
        }
        self.phases.lock().expect("phase table lock").begin(label)
    }

    /// Close a phase opened by [`CosxK::tbegin`].
    fn tstop(&self, tok: Option<PhaseToken>) {
        if tok.is_some() {
            self.phases.lock().expect("phase table lock").stop(tok);
        }
    }

    /// Override the number of grid blocks per kernel region (default:
    /// [`block_group_len`]). Test hook for the scheduling anchor: `K` must not
    /// depend on it.
    #[doc(hidden)]
    pub fn set_block_group(&mut self, blocks: usize) {
        self.block_group = blocks.max(1);
    }

    /// Grid blocks per kernel region in force.
    #[doc(hidden)]
    pub fn block_group(&self) -> usize {
        self.block_group
    }

    /// The pair-screen threshold the kernel runs at: `screen_thresh`, times
    /// `COSX_ROT_SCREEN_FACTOR / ||T||_inf` on rotated shells (module doc,
    /// "Contraction rotation"); `None` when unscreened.
    #[doc(hidden)]
    pub fn kernel_screen_thresh(&self) -> Option<f64> {
        self.cfg.screen_thresh.map(|t| t * self.rot_screen_scale)
    }

    /// Number of grid points in the exchange grid.
    pub fn npts(&self) -> usize {
        self.points.len()
    }

    /// Timing split of the most recent `build` / `build_from_occ`.
    pub fn last_timings(&self) -> &CosxTimings {
        &self.last
    }

    /// The configuration this builder was constructed with.
    pub fn config(&self) -> &CosxConfig {
        &self.cfg
    }

    /// `X_blk = sqrt(w) chi` for one block of points, `(nbf, B)`.
    ///
    /// Through [`AoEvalPlan`] (values bit-identical to `eval_basis_on_points`).
    /// On the sparse half transform, a shell whose `|sqrt(w) chi|` provably
    /// stays below `eps_ao` over the WHOLE block ([`AoEvalPlan::screen_values`]
    /// on all of `pts`, scaled by the block's max `sqrt(w)`) is not evaluated
    /// and its rows stay exactly zero: it fails the per-block
    /// `max |X| >= eps_ao` active-shell test with either value, so the mask
    /// and every row that survives it are bit-identical. Screening per
    /// sub-chunk instead would zero sub-`eps_ao` rows of shells that are
    /// active elsewhere in the block (measured: ~1e-11 Ha on C12/cc-pVDZ).
    /// The dense transform evaluates every shell.
    fn eval_x_block(&self, pts: &[[f64; 3]], sw: &[f64]) -> Result<Array2<f64>, FerricError> {
        let err = |e| FerricError::General(format!("CosxK AO eval: {e:?}"));
        let plan = AoEvalPlan::from_molecule(self.mol, self.prep.basis_set()).map_err(err)?;
        let skip_below = match self.cfg.half_transform {
            CosxHalfTransform::Sparse { eps_ao, .. } => eps_ao,
            CosxHalfTransform::Dense => 0.0,
        };
        let npts = pts.len();
        let mut x = Array2::<f64>::zeros((plan.nbasis(), npts));
        let x_addr = x.as_mut_ptr() as usize;
        let smax = sw.iter().fold(0.0_f64, |m, &s| m.max(s.abs()));
        let active = plan.screen_values(pts, smax, skip_below);
        pts.par_chunks(AO_EVAL_CHUNK)
            .zip(sw.par_chunks(AO_EVAL_CHUNK))
            .enumerate()
            .try_for_each(|(c, (cp, cw))| {
                plan.eval_values(&active, cp, |k, g, v| {
                    let row0 = plan.offset(active[k] as usize);
                    let col = c * AO_EVAL_CHUNK + g;
                    for (i, &val) in v.iter().enumerate() {
                        // SAFETY: `row0 + i < nbf` and `col < npts`; column
                        // `col` belongs to this chunk alone.
                        unsafe {
                            *(x_addr as *mut f64).add((row0 + i) * npts + col) = val * cw[g];
                        }
                    }
                })
            })
            .map_err(err)?;
        Ok(x)
    }

    /// cosx_a backend: per-point dense `A^g` then a GEMV, parallel over
    /// points; each point owns one contiguous row of `G^T` `(B, nbf)`, returned
    /// transposed as a `(nbf, B)` view of the same memory (so the block GEMM
    /// sees exactly the layout it always did).
    fn contract_block_cosx_a(
        &self,
        engines: &ThreadSlots<Engine>,
        pts: &[[f64; 3]],
        f: &Array2<f64>,
        acc: &BlockCounters,
    ) -> Result<Array2<f64>, FerricError> {
        let nbf = self.prep.nbasis();
        let prep = self.prep;
        let mut gt = Array2::<f64>::zeros((pts.len(), nbf));
        let rows = gt
            .as_slice_mut()
            .expect("freshly allocated standard layout");
        rows.par_chunks_mut(nbf).enumerate().try_for_each(
            |(g, row)| -> Result<(), FerricError> {
                let t0 = Instant::now();
                let pt = engines.with(|eng| {
                    a_matrix_at_point_with(eng, prep, &pts[g], None, CosxScreen::none())
                })?;
                let t1 = Instant::now();
                let col = pt.a.dot(&f.column(g));
                row.copy_from_slice(col.as_slice().expect("dot result contiguous"));
                acc.a_ns
                    .fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
                acc.c_ns
                    .fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
                acc.kept.fetch_add(pt.pairs_kept, Ordering::Relaxed);
                acc.total.fetch_add(pt.pairs_total, Ordering::Relaxed);
                Ok(())
            },
        )?;
        Ok(gt.reversed_axes())
    }

    /// `G` for every block of a group, `(nbf, B)` each, in item order.
    ///
    /// md3c1e: the fixed `COSX_SUB_BATCH_POINTS` sub-batches of ALL the
    /// group's blocks run in ONE parallel region. A 1024-point block alone
    /// holds only four sub-batches, so a per-block region can never keep more
    /// than four cores busy. Each sub-batch builds its density-driven pair
    /// screen from its own columns of `F`, sweeps the surviving shell pairs
    /// once and writes its own columns of its own block's `G` (see
    /// `accumulate_pair`), so `G` does not depend on the grouping or the pool
    /// size. The second value is the set of shells whose rows of `G` were
    /// written (both shells of every surviving pair, union over the block's
    /// sub-batches; rows outside it are exactly zero). `pairs_*` are scaled by
    /// the sub-batch size so they stay "summed over points" like the cosx_a
    /// path. The screen setup time is counted as A-build time.
    ///
    /// cosx_a: one block at a time, each already parallel over its points;
    /// the shell set is `None` (every row is built).
    fn contract_group(
        &self,
        workers: &Workers,
        items: &[(&[[f64; 3]], &Array2<f64>)],
        acc: &BlockCounters,
    ) -> Result<Vec<(Array2<f64>, Option<Vec<bool>>)>, FerricError> {
        let scratch = match workers {
            Workers::CosxA(engines) => {
                let tok = self.tbegin("cosx:kernel (parallel)");
                let out = items
                    .iter()
                    .map(|&(pts, f)| Ok((self.contract_block_cosx_a(engines, pts, f, acc)?, None)))
                    .collect::<Result<Vec<_>, FerricError>>();
                self.tstop(tok);
                return out;
            }
            Workers::Md3c1e(scratch) => scratch,
        };
        let kern = self
            .kernel
            .as_ref()
            .expect("md3c1e kernel built in new() for this backend");
        let nbf = self.prep.nbasis();
        let nsh = kern.nshells();
        let tok = self.tbegin("cosx:kernel (parallel)");
        let f_std: Vec<ndarray::CowArray<'_, f64, ndarray::Ix2>> = match &self.rot {
            None => items.iter().map(|(_, f)| f.as_standard_layout()).collect(),
            Some(r) => items
                .iter()
                .map(|(_, f)| {
                    rot_forward_rows(r, &self.shell_off, &self.shell_dim, &f.view()).into()
                })
                .collect(),
        };
        let tasks: Vec<(usize, usize)> = items
            .iter()
            .enumerate()
            .flat_map(|(b, (pts, _))| {
                (0..pts.len().div_ceil(COSX_SUB_BATCH_POINTS)).map(move |c| (b, c))
            })
            .collect();
        let ys: Vec<SubBatchOut> = tasks
            .par_iter()
            .map(|&(b, c)| {
                let pts = items[b].0;
                let c0 = c * COSX_SUB_BATCH_POINTS;
                let sub = &pts[c0..(c0 + COSX_SUB_BATCH_POINTS).min(pts.len())];
                self.sub_batch(kern, scratch, sub, &f_std[b].view(), c0, acc)
            })
            .collect::<Result<_, _>>()?;
        self.tstop(tok);
        if ferric_core::timing::enabled() {
            let mut st = self.sub_stats.lock().expect("sub-batch stats lock");
            st.n += ys.len();
            st.blocks += 1;
            st.sum_s += ys.iter().map(|y| y.ns).sum::<u64>() as f64 * 1e-9;
            st.max_sum_s += ys.iter().map(|y| y.ns).max().unwrap_or(0) as f64 * 1e-9;
        }
        let tok = self.tbegin("cosx:g_merge");
        let mut out: Vec<(Array2<f64>, Option<Vec<bool>>)> = items
            .iter()
            .map(|(pts, _)| {
                (
                    Array2::<f64>::zeros((nbf, pts.len())),
                    Some(vec![false; nsh]),
                )
            })
            .collect();
        for (&(b, c), y) in tasks.iter().zip(&ys) {
            let c0 = c * COSX_SUB_BATCH_POINTS;
            let n = y.y.len() / nbf;
            let (g, touched) = &mut out[b];
            for (mu, row) in y.y.chunks_exact(n).enumerate() {
                g.slice_mut(ndarray::s![mu, c0..c0 + n])
                    .as_slice_mut()
                    .expect("row segment of a standard-layout matrix is contiguous")
                    .copy_from_slice(row);
            }
            let touched = touched.as_mut().expect("md3c1e reports touched shells");
            for (t, &v) in touched.iter_mut().zip(&y.touched) {
                *t |= v;
            }
        }
        if let Some(r) = &self.rot {
            for (g, touched) in out.iter_mut() {
                let t = touched.as_mut().expect("md3c1e reports touched shells");
                let (gb, tb) = rot_back_rows(r, &self.shell_off, &self.shell_dim, g, t);
                *g = gb;
                *t = tb;
            }
        }
        self.tstop(tok);
        Ok(out)
    }

    /// One md3c1e sub-batch: its columns `c0..c0 + sub.len()` of its block's
    /// `G`, as an `(nbf, n)` row-major buffer.
    fn sub_batch(
        &self,
        kern: &Md3c1e,
        scratch: &ThreadSlots<Md3c1eScratch>,
        sub: &[[f64; 3]],
        f_std: &ndarray::ArrayView2<f64>,
        c0: usize,
        acc: &BlockCounters,
    ) -> Result<SubBatchOut, FerricError> {
        let nbf = self.prep.nbasis();
        let nsh = kern.nshells();
        let n = sub.len();
        let fsub = copy_columns(f_std, c0, n);
        let mut y = vec![0.0_f64; nbf * n];
        let mut touched = vec![false; nsh];
        let mut c_ns = 0u64;
        let t0 = Instant::now();
        let mut screen = self.batch_screen(kern, sub, &fsub, n);
        let mut tally = RouteTally::default();
        let sum = self.cfg.f32_route.unwrap_or(PrimPairSum::F64);
        // FERRIC_TIMING only: per-L kernel time, measured from the route
        // decision of a kept unit to its fold callback (the kernel block).
        let prof = ferric_core::timing::enabled();
        let unit_t0: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
        let mut cls = [ClassStat::default(); MAX_LTOT + 1];
        let counts = scratch.with(|scr| {
            kern.for_each_pair_routed(
                sub,
                |s1, s2| {
                    let r = self.route_unit(&mut screen, &mut tally, s1, s2, n);
                    if prof && r != Route::Drop {
                        unit_t0.set(Some(Instant::now()));
                    }
                    r
                },
                sum,
                scr,
                |s1, s2, blk| {
                    let t = Instant::now();
                    if let Some(t0) = unit_t0.take() {
                        let c = &mut cls[kern.shell_l(s1) + kern.shell_l(s2)];
                        c.ns += (t - t0).as_nanos() as u64;
                        c.pair_pts += n as u64;
                        c.prim_pts += (kern.shell_nprim(s1) * kern.shell_nprim(s2) * n) as u64;
                    }
                    accumulate_pair(kern, s1, s2, n, blk, &fsub, &mut y);
                    touched[s1] = true;
                    touched[s2] = true;
                    c_ns += t.elapsed().as_nanos() as u64;
                },
            )
        })?;
        if prof {
            let mut all = self.class_stats.lock().expect("class stats lock");
            for (a, c) in all.iter_mut().zip(&cls) {
                a.ns += c.ns;
                a.pair_pts += c.pair_pts;
                a.prim_pts += c.prim_pts;
            }
        }
        let (kept, total) = (counts.kept, counts.total);
        tally.f32_blocks = counts.f32_blocks;
        tally.f32_fallbacks = counts.f32_fallbacks;
        tally.flush(acc);
        let geom = screen.as_ref().map_or(total, |sc| sc.geom_kept);
        let (bev, deg) = screen
            .as_ref()
            .map_or((0, 0), |sc| (sc.bound_evals, sc.degenerate));
        let all_ns = t0.elapsed().as_nanos() as u64;
        acc.a_ns
            .fetch_add(all_ns.saturating_sub(c_ns), Ordering::Relaxed);
        acc.c_ns.fetch_add(c_ns, Ordering::Relaxed);
        acc.kept.fetch_add(kept * n, Ordering::Relaxed);
        acc.kept_geom.fetch_add(geom * n, Ordering::Relaxed);
        acc.total.fetch_add(total * n, Ordering::Relaxed);
        acc.bound_evals.fetch_add(bev, Ordering::Relaxed);
        acc.degenerate.fetch_add(deg, Ordering::Relaxed);
        Ok(SubBatchOut {
            y,
            touched,
            ns: all_ns,
        })
    }

    /// The exchange grid points (error-law diagnostics).
    #[doc(hidden)]
    pub fn grid_points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Entrywise a-priori bound on `|K_f32route - K_f64|` (post-fit) for the
    /// density `d`: per routed `F32` unit the f32 block's element bound
    /// (`Md3c1e::pair_block_f32_bound`, primitive-pair sum `sum`) times
    /// `|F|`, summed into `|dG|`, `|dK~| <= |X| |dG|^T`, then through the fit
    /// `K = sym(S S_num^-1 K~)` as `0.5 (|Q| B + (|Q| B)^T)`, `|Q| =
    /// |S S_num^-1|` (the inverse formed in f64). Uses the DENSE half
    /// transform (`F = D X`, so the bound is exact for the dense path and an
    /// estimate for a sparse one), the same sub-batches, screen and router as
    /// `build`. Needs the md3c1e backend, the router on and, with the overlap
    /// fit, a previous `build` (for the cached `S_num` factor). Not on any
    /// production path.
    #[doc(hidden)]
    pub fn f32_k_bound(
        &self,
        d: &Array2<f64>,
        sum: PrimPairSum,
    ) -> Result<Array2<f64>, FerricError> {
        let kern = self.kernel.as_ref().ok_or_else(|| {
            FerricError::General("CosxK::f32_k_bound: md3c1e backend only".into())
        })?;
        if self.fp64_tau() <= 0.0 {
            return Err(FerricError::General(
                "CosxK::f32_k_bound: the router is off (fp64_multiplier = 0)".into(),
            ));
        }
        if self.rot.is_some() {
            return Err(FerricError::General(
                "CosxK::f32_k_bound: the bound is for the parent shells; set gc_rotation = Some(Off)".into(),
            ));
        }
        let nbf = self.prep.nbasis();
        let mut kb = Array2::<f64>::zeros((nbf, nbf));
        for (pts, sw) in self
            .points
            .chunks(COSX_BLOCK_POINTS)
            .zip(self.sqrt_w.chunks(COSX_BLOCK_POINTS))
        {
            let x = self.eval_x_block(pts, sw)?;
            let f = d.dot(&x);
            let gb = self.bound_block(kern, pts, &f, sum)?;
            kb += &x.mapv(f64::abs).dot(&gb.t());
        }
        if !self.cfg.overlap_fit {
            let mut out = kb.clone();
            out += &kb.t();
            out *= 0.5;
            return Ok(out);
        }
        let fac = self.snum.as_ref().ok_or_else(|| {
            FerricError::General("CosxK::f32_k_bound: call build() first (S_num factor)".into())
        })?;
        let s_ao = self.s_ao.as_ref().expect("overlap present when fitting");
        let eye = Array2::<f64>::eye(nbf);
        let mut sinv = Array2::<f64>::zeros((nbf, nbf));
        finalize_fitted_inverse(fac, &eye, &mut sinv)?;
        let q = s_ao.dot(&sinv).mapv(f64::abs);
        let m = q.dot(&kb);
        let mut out = m.clone();
        out += &m.t();
        out *= 0.5;
        Ok(out)
    }

    /// `|dG|` bound `(nbf, B)` of one block: the F32-routed units' element
    /// bounds times `|F|`, folded like `accumulate_pair`.
    fn bound_block(
        &self,
        kern: &Md3c1e,
        pts: &[[f64; 3]],
        f: &Array2<f64>,
        sum: PrimPairSum,
    ) -> Result<Array2<f64>, FerricError> {
        let nbf = self.prep.nbasis();
        let f_std = f.as_standard_layout();
        let ys: Vec<Vec<f64>> = pts
            .par_chunks(COSX_SUB_BATCH_POINTS)
            .enumerate()
            .map(|(c, sub)| -> Result<Vec<f64>, FerricError> {
                let n = sub.len();
                let fsub = copy_columns(&f_std.view(), c * COSX_SUB_BATCH_POINTS, n);
                let fabs: Vec<f64> = fsub.iter().map(|v| v.abs()).collect();
                let mut y = vec![0.0_f64; nbf * n];
                let mut screen = self.batch_screen(kern, sub, &fsub, n);
                let mut scr = kern.scratch();
                let mut blk = Vec::new();
                let mut sab = Vec::new();
                for (s1, s2) in Triangle::Lower.pairs(kern.nshells()) {
                    let r = screen.as_mut().map(|sc| sc.classify(s1, s2));
                    if r != Some(Route::F32) {
                        continue;
                    }
                    let need = kern.shell_dim(s1) * kern.shell_dim(s2) * n;
                    blk.resize(need, 0.0);
                    sab.resize(need, 0.0);
                    kern.pair_block_f32_bound(s1, s2, sub, &mut scr, sum, &mut blk, &mut sab)?;
                    accumulate_pair(kern, s1, s2, n, &blk, &fabs, &mut y);
                }
                Ok(y)
            })
            .collect::<Result<_, _>>()?;
        let mut g = Array2::<f64>::zeros((nbf, pts.len()));
        for (c, y) in ys.iter().enumerate() {
            let c0 = c * COSX_SUB_BATCH_POINTS;
            let n = y.len() / nbf;
            for (mu, row) in y.chunks_exact(n).enumerate() {
                g.slice_mut(ndarray::s![mu, c0..c0 + n])
                    .as_slice_mut()
                    .expect("row segment of a standard-layout matrix is contiguous")
                    .copy_from_slice(row);
            }
        }
        Ok(g)
    }

    /// `fp64_multiplier * screen_thresh` (0.0 = router off).
    fn fp64_tau(&self) -> f64 {
        match self.cfg.screen_thresh {
            Some(t) if self.cfg.fp64_multiplier > 0.0 && t > 0.0 => self.cfg.fp64_multiplier * t,
            _ => 0.0,
        }
    }

    /// Route one unit (no screen: kept, F64), tally the CLASSIFIED route and
    /// return the route the kernel computes: an `F32` classification is
    /// computed in f64 unless `CosxConfig::f32_route` is set.
    #[inline]
    fn route_unit(
        &self,
        screen: &mut Option<BatchScreen<'_>>,
        tally: &mut RouteTally,
        s1: usize,
        s2: usize,
        n: usize,
    ) -> Route {
        let route = screen.as_mut().map_or(Route::F64, |sc| sc.classify(s1, s2));
        tally.note(route, self.unit_flops(s1, s2, n), n);
        match route {
            Route::F32 if self.cfg.f32_route.is_none() => Route::F64,
            r => r,
        }
    }

    /// Flops of the unit `(s1, s2)` over a sub-batch of `n` points; 0 when the
    /// router is off (the table is only built for a nonzero multiplier).
    #[inline]
    fn unit_flops(&self, s1: usize, s2: usize, n: usize) -> u64 {
        self.pair_flops
            .get(ferric_integrals::shell_pairs::packed_index(s1, s2))
            .map_or(0, |&f| f * n as u64)
    }

    /// The density-driven screen for one sub-batch (`None` when
    /// `screen_thresh` is `None`): one [`Region`] and one `fmax` vector per
    /// contiguous group of `CosxConfig::screen_group` points (`0` = one group
    /// covering the whole sub-batch). See `CosxConfig::screen_thresh` and
    /// `CosxConfig::screen_group`.
    fn batch_screen<'b>(
        &'b self,
        kern: &Md3c1e,
        pts: &[[f64; 3]],
        f: &[f64],
        n: usize,
    ) -> Option<BatchScreen<'b>> {
        // On rotated shells a dropped block perturbs `G'`, and `G = T G'`
        // amplifies that by at most `||T||_inf`: the threshold is divided by
        // it, so each `G` element keeps the parent's `t`-per-dropped-block bound.
        let thresh = self.kernel_screen_thresh()?;
        let bounds = self.bounds.as_ref()?;
        let nsh = kern.nshells();
        // `0` and anything >= the sub-batch size are the same single group.
        let g = if self.cfg.screen_group == 0 {
            n
        } else {
            self.cfg.screen_group.min(n)
        }
        .max(1);
        let mut regions = Vec::with_capacity(n.div_ceil(g));
        let mut fmax = Vec::with_capacity(n.div_ceil(g) * nsh);
        for (q, grp) in pts.chunks(g).enumerate() {
            regions.push(Region::of(grp));
            let g0 = q * g;
            fmax.extend(shell_fmax_range(kern, f, n, g0, g0 + grp.len()));
        }
        Some(BatchScreen {
            bounds,
            thresh,
            tau: self.fp64_tau() * self.rot_screen_scale,
            regions,
            fmax,
            nsh,
            geom_kept: 0,
            bound_evals: 0,
            degenerate: 0,
        })
    }

    /// Shared driver for `build` / `build_from_occ`. The dense path maps
    /// `X_blk` to `F_blk` as `D X` or `C (C^T X)`; the sparse path always
    /// works from `D` (forming `C C^T` once for `Occ` — canonical MOs are
    /// delocalized, so only `D` carries the row sparsity `Λ` needs).
    fn build_with(
        &mut self,
        src: HalfSource<'_>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        let t_start = Instant::now();
        self.ctx.check_interrupted()?;
        if self.workers.is_none() {
            self.workers = Some(self.make_workers()?);
        }
        let nbf = self.prep.nbasis();
        let need_snum = self.cfg.overlap_fit && self.snum.is_none();
        let mut ktilde = Array2::<f64>::zeros((nbf, nbf));
        let mut snum = need_snum.then(|| Array2::<f64>::zeros((nbf, nbf)));
        let acc = BlockCounters::default();
        let mut t = CosxTimings::default();

        let workers = self.workers.as_ref().expect("workers initialized above");
        match self.cfg.half_transform {
            CosxHalfTransform::Dense => {
                let ct;
                let half: Box<dyn Fn(&Array2<f64>) -> Array2<f64> + Sync> = match src {
                    HalfSource::Density(d) => Box::new(move |x| d.dot(x)),
                    HalfSource::Occ(c) => {
                        ct = c.t().to_owned();
                        Box::new(move |x| c.dot(&ct.dot(x)))
                    }
                };
                self.blocks_dense(&half, workers, &acc, &mut t, &mut ktilde, snum.as_mut())?;
            }
            CosxHalfTransform::Sparse { eps_ao, eps_d } => {
                let d_occ;
                let d = match src {
                    HalfSource::Density(d) => d,
                    HalfSource::Occ(c) => {
                        let tok = self.tbegin("cosx:occ->D (C.C^T)");
                        d_occ = c.dot(&c.t());
                        self.tstop(tok);
                        &d_occ
                    }
                };
                self.blocks_sparse(
                    d,
                    eps_ao,
                    eps_d,
                    workers,
                    &acc,
                    &mut t,
                    &mut ktilde,
                    snum.as_mut(),
                )?;
            }
        }
        t.blas_s = t.half_s + t.ktilde_s + t.snum_s;

        let t0 = Instant::now();
        let tok = self.tbegin("cosx:fit");
        if self.cfg.overlap_fit {
            if let Some(s) = snum {
                self.snum = Some(factorize_snum(&s)?);
            }
            let fac = self
                .snum
                .as_ref()
                .expect("S_num factor present when fitting");
            let s_ao = self.s_ao.as_ref().expect("overlap present when fitting");
            finalize_fitted(fac, s_ao, &ktilde, k)?;
        } else {
            finalize_plain(&ktilde, k);
        }
        self.tstop(tok);
        t.fit_s = t0.elapsed().as_secs_f64();

        t.a_build_s = acc.a_ns.load(Ordering::Relaxed) as f64 * 1e-9;
        t.contract_s = acc.c_ns.load(Ordering::Relaxed) as f64 * 1e-9;
        t.pairs_kept = acc.kept.load(Ordering::Relaxed);
        t.pairs_kept_geom = acc.kept_geom.load(Ordering::Relaxed);
        t.pairs_total = acc.total.load(Ordering::Relaxed);
        t.bound_evals = acc.bound_evals.load(Ordering::Relaxed);
        t.screen_degenerate = acc.degenerate.load(Ordering::Relaxed);
        t.route_units = acc.route_units.load(Ordering::Relaxed);
        t.route_points = acc.route_points.load(Ordering::Relaxed);
        t.f32_blocks = acc.f32_blocks.load(Ordering::Relaxed);
        t.f32_fallbacks = acc.f32_fallbacks.load(Ordering::Relaxed);
        note_cosx_precision(t.f32_blocks, t.f32_fallbacks);
        t.route_f32_units = acc.route_f32_units.load(Ordering::Relaxed);
        let (fl, fl32) = (
            acc.route_flops.load(Ordering::Relaxed),
            acc.route_f32_flops.load(Ordering::Relaxed),
        );
        t.route_flops = fl;
        t.route_f32_flops = fl32;
        t.route_f32_flop_share = if fl == 0 {
            0.0
        } else {
            fl32 as f64 / fl as f64
        };
        t.fp64_tau = self.fp64_tau();
        t.gc_rotated_columns = self.rot.as_ref().map_or(0, |r| r.n_rotated_columns);
        t.total_s = t_start.elapsed().as_secs_f64();
        self.last = t;
        // No shell quartets are computed by this builder; the work counter the
        // SCF reports as `computed_quartets` gets 0 (see `last_timings` for pairs).
        Ok(0)
    }

    /// Index of the grid block whose points are `pts` (a chunk of `self.points`).
    fn block_index(&self, pts: &[[f64; 3]]) -> usize {
        let off = pts.as_ptr() as usize - self.points.as_ptr() as usize;
        off / (std::mem::size_of::<[f64; 3]>() * COSX_BLOCK_POINTS)
    }

    fn xcache_get(&self, blk: usize) -> Option<Arc<XBlock>> {
        let c = self.xcache.lock().unwrap_or_else(|e| e.into_inner());
        c.blocks.get(blk).and_then(Clone::clone)
    }

    /// Keep `xb` for the next build when the cap allows (a no-op at cap 0).
    fn xcache_put(&self, blk: usize, xb: &Arc<XBlock>) {
        let mut c = self.xcache.lock().unwrap_or_else(|e| e.into_inner());
        let n = xb.bytes();
        if c.cap_bytes == 0 || c.bytes + n > c.cap_bytes {
            return;
        }
        if c.blocks.len() <= blk {
            c.blocks.resize(blk + 1, None);
        }
        if c.blocks[blk].is_none() {
            c.bytes += n;
            c.blocks[blk] = Some(Arc::clone(xb));
        }
    }

    /// Let the SPARSE path keep up to `bytes` of density-independent block
    /// data (`X[A]`, the active-shell masks: the AO values on the grid) between
    /// builds, so a later build skips their evaluation. `0` (the default)
    /// keeps nothing and drops what is held; a cap below the bytes already held
    /// drops them too (the cache then refills up to the new cap). Blocks fill in grid order on the
    /// builds that meet them; one that would pass the cap is recomputed every
    /// time, so the cap bounds memory, never correctness: `K` is bitwise the
    /// same with and without the cache. The dense half transform
    /// ([`CosxHalfTransform::Dense`]) holds nothing. Thread count and block
    /// partition do not matter: an entry depends on its block alone.
    pub fn set_basis_cache_bytes(&mut self, bytes: usize) {
        let c = self.xcache.get_mut().unwrap_or_else(|e| e.into_inner());
        c.cap_bytes = bytes;
        if bytes == 0 || c.bytes > bytes {
            c.bytes = 0;
            c.blocks = Vec::new();
        }
    }

    /// Bytes of block data currently held ([`CosxK::set_basis_cache_bytes`]).
    pub fn basis_cache_bytes(&self) -> usize {
        self.xcache.lock().unwrap_or_else(|e| e.into_inner()).bytes
    }

    /// `K[D]` with the density's own magnitude factored out: builds
    /// `max|D| * K[D / max|D|]`, so every absolute threshold (the pair screen
    /// `screen_thresh`, the sparse masks `eps_ao`/`eps_d`) is applied to a
    /// density whose largest element is 1, whatever `D` is.
    ///
    /// [`KBuilder::build`] screens at an absolute scale, which makes `K`
    /// nonlinear in `D`: for a difference density `P = D - D_ref` with
    /// `max|P| ~ 1e-4` nearly every pair is screened out relative to what
    /// `P` itself deserves, and `K[D + P] - K[D] - K[P]` is of order the
    /// screen error (measured 1.9e-7 on C8, grid (10, 14), for a perturbation
    /// with a 7e-5 response). This entry point makes the map homogeneous,
    /// `K[c D] = c K[D]` to rounding for every `c` (the same unit scaling
    /// `link_k` applies), so `K[D] - K[D_ref]` can be taken as `K[D - D_ref]`
    /// with the screen error of the difference, not of the density. Additivity
    /// in the direction is NOT exact (a fixed density-dependent screen would
    /// be needed); it holds to the screen's own error on the scale of the
    /// operands: ~`screen_thresh * max|D|` per element, the bar the unscaled
    /// build meets at `max|D| ~ 1`.
    ///
    /// `D` must be finite; a zero density gives `K = 0` without a build.
    /// The SCF drivers keep calling [`KBuilder::build`] (their `max|D|` is
    /// O(1) and their energies are unchanged by this).
    pub fn build_unit_scaled(
        &mut self,
        d: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        if d.iter().any(|x| !x.is_finite()) {
            return Err(FerricError::General(
                "CosxK::build_unit_scaled: the density has a non-finite entry".into(),
            ));
        }
        let s = d.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if s == 0.0 {
            k.fill(0.0);
            return Ok(0);
        }
        let n = self.build(&(d / s), k)?;
        k.mapv_inplace(|v| v * s);
        Ok(n)
    }

    /// The grid blocks, in grid order, in groups of `block_group`.
    fn block_groups(&self) -> Vec<Vec<(&[[f64; 3]], &[f64])>> {
        let blocks: Vec<(&[[f64; 3]], &[f64])> = self
            .points
            .chunks(COSX_BLOCK_POINTS)
            .zip(self.sqrt_w.chunks(COSX_BLOCK_POINTS))
            .collect();
        blocks
            .chunks(self.block_group.max(1))
            .map(<[_]>::to_vec)
            .collect()
    }

    /// The DENSE block loop. Per group of blocks: `X`, `S_num`'s term and
    /// `F = half(X)` for each block in parallel, one kernel region over the
    /// group, the `X G^T` products in parallel, then both folds into
    /// `S_num` and `Ktilde` serially in grid order. Every GEMM is the call
    /// the one-block-at-a-time loop made, on equal inputs, and the folds add
    /// the same matrices in the same order, so `K` does not depend on the
    /// group size or the pool (anchored bitwise).
    #[allow(clippy::too_many_arguments)]
    fn blocks_dense(
        &self,
        half: &(dyn Fn(&Array2<f64>) -> Array2<f64> + Sync),
        workers: &Workers,
        acc: &BlockCounters,
        t: &mut CosxTimings,
        ktilde: &mut Array2<f64>,
        mut snum: Option<&mut Array2<f64>>,
    ) -> Result<(), FerricError> {
        let want_snum = snum.is_some();
        for group in self.block_groups() {
            self.ctx.check_interrupted()?;
            let tok = self.tbegin("cosx:prep (ao_eval+half, parallel)");
            let preps: Vec<DensePrep> = group
                .par_iter()
                .map(|&(pts, sw)| {
                    let t0 = Instant::now();
                    let x = self.eval_x_block(pts, sw)?;
                    let ao = t0.elapsed().as_secs_f64();
                    let t0 = Instant::now();
                    let s_xx = want_snum.then(|| x.dot(&x.t()));
                    let sn = t0.elapsed().as_secs_f64();
                    let t0 = Instant::now();
                    let f = half(&x);
                    let hf = t0.elapsed().as_secs_f64();
                    Ok(DensePrep {
                        x,
                        f,
                        s_xx,
                        secs: [ao, sn, hf],
                    })
                })
                .collect::<Result<_, FerricError>>()?;
            self.tstop(tok);
            let tok = self.tbegin("cosx:snum fold");
            for p in &preps {
                t.ao_eval_s += p.secs[0];
                t.snum_s += p.secs[1];
                t.half_s += p.secs[2];
                if let (Some(s), Some(sxx)) = (snum.as_deref_mut(), p.s_xx.as_ref()) {
                    *s += sxx;
                }
            }
            self.tstop(tok);

            let items: Vec<(&[[f64; 3]], &Array2<f64>)> = group
                .iter()
                .zip(&preps)
                .map(|(&(pts, _), p)| (pts, &p.f))
                .collect();
            let gs = self.contract_group(workers, &items, acc)?;

            let tok = self.tbegin("cosx:ktilde X.G^T (parallel)");
            let prods: Vec<(Array2<f64>, f64)> = preps
                .par_iter()
                .zip(gs.par_iter())
                .map(|(p, (g, _))| {
                    let t0 = Instant::now();
                    let prod = p.x.dot(&g.t());
                    (prod, t0.elapsed().as_secs_f64())
                })
                .collect();
            self.tstop(tok);
            let tok = self.tbegin("cosx:ktilde fold");
            for (prod, secs) in &prods {
                *ktilde += prod;
                t.ktilde_s += secs;
                t.n_blocks += 1;
            }
            self.tstop(tok);
        }
        // Honest counters: the dense path uses every row and column.
        t.active_ao_frac = 1.0;
        t.active_ao_frac_min = 1.0;
        t.active_ao_frac_max = 1.0;
        t.lambda_frac = 1.0;
        t.out_ao_frac = 1.0;
        Ok(())
    }

    /// The SPARSE block loop (`CosxHalfTransform::Sparse`; module doc
    /// "Sparse half transforms"). Per block: `A` from `X`, `Λ` from the
    /// shell-block maxima of `D` (built once here), `F[Λ] = D[Λ,A] X[A]` with
    /// the other rows exactly zero, the kernel's fold as before, `B` = the
    /// shells it touched, `Ktilde[A,B] += X[A] G[B]^T`, `S_num[A,A] += X[A] X[A]^T`.
    /// Gathers preserve each operand's memory orientation and the scatters
    /// are one addition per element, so with every shell active this is the
    /// dense loop's dgemm calls on equal inputs (bitwise, anchored).
    ///
    /// Blocks run in groups as in [`CosxK::blocks_dense`]: the per-block
    /// work and the products are parallel over the group's blocks, the
    /// scatter-adds into `S_num` and `Ktilde` stay serial in grid order.
    #[allow(clippy::too_many_arguments)]
    fn blocks_sparse(
        &self,
        d: &Array2<f64>,
        eps_ao: f64,
        eps_d: f64,
        workers: &Workers,
        acc: &BlockCounters,
        t: &mut CosxTimings,
        ktilde: &mut Array2<f64>,
        mut snum: Option<&mut Array2<f64>>,
    ) -> Result<(), FerricError> {
        let nbf = self.prep.nbasis();
        let t0 = Instant::now();
        let tok = self.tbegin("cosx:masks (D shell maxima)");
        let dmax = shell_block_max(d, &self.shell_off, &self.shell_dim);
        self.tstop(tok);
        t.gather_s += t0.elapsed().as_secs_f64();
        t.active_ao_frac_min = f64::INFINITY;
        t.active_ao_frac_max = 0.0;
        let want_snum = snum.is_some();
        for group in self.block_groups() {
            self.ctx.check_interrupted()?;
            let tok = self.tbegin("cosx:prep (ao_eval+masks+half, parallel)");
            let preps: Vec<SparsePrep> = group
                .par_iter()
                .map(|&(pts, sw)| self.prep_sparse(pts, sw, d, &dmax, eps_ao, eps_d, want_snum))
                .collect::<Result<_, FerricError>>()?;
            self.tstop(tok);
            let tok = self.tbegin("cosx:snum fold");
            for p in &preps {
                t.ao_eval_s += p.secs[0];
                t.gather_s += p.secs[1];
                t.snum_s += p.secs[2];
                t.half_s += p.secs[3];
                let fa = p.xb.a.aos.len() as f64 / nbf as f64;
                t.n_blocks += 1;
                t.active_ao_frac += fa;
                t.active_ao_frac_min = t.active_ao_frac_min.min(fa);
                t.active_ao_frac_max = t.active_ao_frac_max.max(fa);
                t.lambda_frac += p.lam_aos as f64 / nbf as f64;
                if let (Some(s), Some(s_aa)) = (snum.as_deref_mut(), p.s_aa.as_ref()) {
                    scatter_add(s, &p.xb.a.aos, &p.xb.a.aos, s_aa);
                }
            }
            self.tstop(tok);

            // Blocks with F == 0 (every |X| below eps_ao, or Λ empty) add
            // nothing to G or Ktilde; neither is reached at eps = 0.
            let live: Vec<usize> = (0..preps.len()).filter(|&i| preps[i].f.is_some()).collect();
            let items: Vec<(&[[f64; 3]], &Array2<f64>)> = live
                .iter()
                .map(|&i| (group[i].0, preps[i].f.as_ref().expect("live block has F")))
                .collect();
            let gs = self.contract_group(workers, &items, acc)?;

            let tok = self.tbegin("cosx:ktilde X.G^T (parallel)");
            let prods: Vec<(Vec<usize>, Option<Array2<f64>>, f64)> = live
                .par_iter()
                .zip(gs.par_iter())
                .map(|(&i, (g, touched))| {
                    let t0 = Instant::now();
                    let b_aos: Vec<usize> = match touched {
                        None => (0..nbf).collect(),
                        Some(tch) => aos_of_shells(
                            tch.iter().enumerate().filter(|(_, &v)| v).map(|(s, _)| s),
                            &self.shell_off,
                            &self.shell_dim,
                        ),
                    };
                    let prod = (!b_aos.is_empty()).then(|| {
                        let g_b = gather_rows_same_layout(g, &b_aos);
                        preps[i].xb.x_a.dot(&g_b.t())
                    });
                    (b_aos, prod, t0.elapsed().as_secs_f64())
                })
                .collect();
            self.tstop(tok);
            let tok = self.tbegin("cosx:ktilde fold");
            for (&i, (b_aos, prod, secs)) in live.iter().zip(&prods) {
                t.out_ao_frac += b_aos.len() as f64 / nbf as f64;
                if let Some(prod) = prod {
                    scatter_add(ktilde, &preps[i].xb.a.aos, b_aos, prod);
                }
                t.ktilde_s += secs;
            }
            self.tstop(tok);
        }
        let nb = t.n_blocks.max(1) as f64;
        t.active_ao_frac /= nb;
        t.lambda_frac /= nb;
        t.out_ao_frac /= nb;
        if t.n_blocks == 0 {
            t.active_ao_frac_min = 0.0;
        }
        Ok(())
    }

    /// One block of the sparse loop up to the kernel: `X`, the masks `A`
    /// and `Λ`, `X[A]`, `S_num`'s term and `F` (`None` when `F == 0`).
    #[allow(clippy::too_many_arguments)]
    fn prep_sparse(
        &self,
        pts: &[[f64; 3]],
        sw: &[f64],
        d: &Array2<f64>,
        dmax: &[f64],
        eps_ao: f64,
        eps_d: f64,
        want_snum: bool,
    ) -> Result<SparsePrep, FerricError> {
        let nbf = self.prep.nbasis();
        let mut secs = [0.0; 4];
        let t0 = Instant::now();
        let blk = self.block_index(pts);
        let cached = self.xcache_get(blk);
        let xb = match cached {
            Some(xb) => xb,
            None => {
                let x = self.eval_x_block(pts, sw)?;
                secs[0] = t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let a = active_shells(&x, eps_ao, &self.shell_off, &self.shell_dim);
                let x_a = gather_rows(&x, &a.aos);
                drop(x);
                secs[1] = t0.elapsed().as_secs_f64();
                let xb = Arc::new(XBlock { a, x_a });
                self.xcache_put(blk, &xb);
                xb
            }
        };
        let t0 = Instant::now();
        let a = &xb.a;
        let lam = lambda_shells(dmax, &a.shells, eps_d, &self.shell_off, &self.shell_dim);
        secs[1] += t0.elapsed().as_secs_f64();
        let lam_aos = lam.aos.len();
        if a.aos.is_empty() {
            return Ok(SparsePrep {
                xb,
                lam_aos,
                f: None,
                s_aa: None,
                secs,
            });
        }

        let t0 = Instant::now();
        let s_aa = want_snum.then(|| xb.x_a.dot(&xb.x_a.t()));
        secs[2] = t0.elapsed().as_secs_f64();
        if lam.aos.is_empty() {
            return Ok(SparsePrep {
                xb,
                lam_aos,
                f: None,
                s_aa,
                secs,
            });
        }

        let t0 = Instant::now();
        let d_la = gather_block(d, &lam.aos, &a.aos);
        let f_la = d_la.dot(&xb.x_a);
        let mut f = Array2::<f64>::zeros((nbf, pts.len()));
        for (i, &lambda) in lam.aos.iter().enumerate() {
            f.row_mut(lambda).assign(&f_la.row(i));
        }
        secs[3] = t0.elapsed().as_secs_f64();
        Ok(SparsePrep {
            xb,
            lam_aos,
            f: Some(f),
            s_aa,
            secs,
        })
    }

    /// Per-worker state for the configured backend.
    fn make_workers(&self) -> Result<Workers, FerricError> {
        Ok(match self.cfg.backend {
            CosxBackend::CosxA => Workers::CosxA(ThreadSlots::new(|| {
                Engine::new_1e(ffi::OP_NUCLEAR, self.prep, 1e-14)
            })?),
            CosxBackend::Md3c1e => {
                let kern = self
                    .kernel
                    .as_ref()
                    .expect("md3c1e kernel built in new() for this backend");
                Workers::Md3c1e(ThreadSlots::new(|| Ok(kern.scratch()))?)
            }
        })
    }
}

/// One md3c1e sub-batch's output (see [`CosxK::sub_batch`]).
struct SubBatchOut {
    /// `(nbf, n)` row-major columns of `G`.
    y: Vec<f64>,
    /// Shells whose rows of `y` were written.
    touched: Vec<bool>,
    /// Task wall time, ns (the balance statistic).
    ns: u64,
}

/// One block of the dense loop up to the kernel.
struct DensePrep {
    x: Array2<f64>,
    f: Array2<f64>,
    /// `X X^T` (first build with the fit only).
    s_xx: Option<Array2<f64>>,
    /// AO evaluation, `S_num` term, half transform; seconds on one thread.
    secs: [f64; 3],
}

/// One block of the sparse loop up to the kernel.
struct SparsePrep {
    /// The block's active shells and `X[A]` (shared with the build cache).
    xb: Arc<XBlock>,
    /// `|Λ|` in AOs.
    lam_aos: usize,
    /// `F` with rows outside `Λ` zero; `None` when `F == 0`.
    f: Option<Array2<f64>>,
    /// `X[A] X[A]^T` (first build with the fit only).
    s_aa: Option<Array2<f64>>,
    /// AO evaluation, masks + gather, `S_num` term, half transform.
    secs: [f64; 4],
}

/// The density-independent part of one sparse block: the active shells `A`
/// and `X[A]` (`sqrt(w) chi` on the block's points, rows of `A` only). A
/// function of the grid block and `eps_ao` alone, so it can be kept between
/// builds ([`CosxK::set_basis_cache_bytes`]).
struct XBlock {
    a: ShellMask,
    x_a: Array2<f64>,
}

impl XBlock {
    fn bytes(&self) -> usize {
        8 * self.x_a.len() + 8 * self.a.aos.len() + 8 * self.a.shells.len()
    }
}

/// Per-block [`XBlock`] cache of one builder, filled in grid order up to a
/// byte cap (a block that would pass it is recomputed on every build).
#[derive(Default)]
struct XCache {
    cap_bytes: usize,
    bytes: usize,
    blocks: Vec<Option<Arc<XBlock>>>,
}

/// What a `build_with` call transforms: the density itself, or the occupied
/// coefficients it factorizes (`D = C C^T`).
enum HalfSource<'h> {
    Density(&'h Array2<f64>),
    Occ(&'h Array2<f64>),
}

/// A shell-granular AO subset: the shells (ascending) and the AO indices
/// they cover (ascending, concatenated shell ranges).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShellMask {
    shells: Vec<usize>,
    aos: Vec<usize>,
}

/// AO indices covered by `shells` (each shell contributes its full range).
fn aos_of_shells(shells: impl Iterator<Item = usize>, off: &[usize], dim: &[usize]) -> Vec<usize> {
    shells.flat_map(|s| off[s]..off[s] + dim[s]).collect()
}

/// `A` for one block: shells with `max_{mu in s, g} |x[mu, g]| >= eps`
/// (`>=`, so `eps = 0` keeps every shell — the vacuous mask).
fn active_shells(x: &Array2<f64>, eps: f64, off: &[usize], dim: &[usize]) -> ShellMask {
    let shells: Vec<usize> = (0..off.len())
        .filter(|&s| {
            let m = x
                .slice(ndarray::s![off[s]..off[s] + dim[s], ..])
                .iter()
                .fold(0.0_f64, |m, &v| m.max(v.abs()));
            m >= eps
        })
        .collect();
    let aos = aos_of_shells(shells.iter().copied(), off, dim);
    ShellMask { shells, aos }
}

/// `dmax[l * nsh + s] = max |d[mu, nu]|` over `mu in shell l, nu in shell s`.
fn shell_block_max(d: &Array2<f64>, off: &[usize], dim: &[usize]) -> Vec<f64> {
    let nsh = off.len();
    let mut out = vec![0.0_f64; nsh * nsh];
    for l in 0..nsh {
        for s in 0..nsh {
            out[l * nsh + s] = d
                .slice(ndarray::s![
                    off[l]..off[l] + dim[l],
                    off[s]..off[s] + dim[s]
                ])
                .iter()
                .fold(0.0_f64, |m, &v| m.max(v.abs()));
        }
    }
    out
}

/// `Λ` for one block: shells `l` with `max_{s in A} dmax[l][s] >= eps`
/// (`>=`: `eps = 0` keeps every shell whenever `A` is non-empty).
fn lambda_shells(
    dmax: &[f64],
    a_shells: &[usize],
    eps: f64,
    off: &[usize],
    dim: &[usize],
) -> ShellMask {
    let nsh = off.len();
    let shells: Vec<usize> = (0..nsh)
        .filter(|&l| a_shells.iter().any(|&s| dmax[l * nsh + s] >= eps))
        .collect();
    let aos = aos_of_shells(shells.iter().copied(), off, dim);
    ShellMask { shells, aos }
}

/// `m[rows, ..]` as a fresh standard-layout `(rows.len(), ncols)` matrix.
fn gather_rows(m: &Array2<f64>, rows: &[usize]) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows.len(), m.ncols()));
    for (i, &r) in rows.iter().enumerate() {
        out.row_mut(i).assign(&m.row(r));
    }
    out
}

/// `m[rows, ..]` in the SAME memory orientation as `m`: standard layout when
/// `m` is standard; otherwise (a transposed view of standard memory, which is
/// how the cosx_a backend hands `G` over) the transpose of a standard
/// `(ncols, rows.len())` buffer. This keeps the stride pattern the block GEMM
/// sees identical to the dense path's, so the vacuous mask is bitwise.
fn gather_rows_same_layout(m: &Array2<f64>, rows: &[usize]) -> Array2<f64> {
    if m.is_standard_layout() || !m.t().is_standard_layout() {
        gather_rows(m, rows)
    } else {
        let mut out = Array2::<f64>::zeros((m.ncols(), rows.len()));
        for (i, &r) in rows.iter().enumerate() {
            out.column_mut(i).assign(&m.row(r));
        }
        out.reversed_axes()
    }
}

/// `m[rows, cols]` as a fresh standard-layout matrix.
fn gather_block(m: &Array2<f64>, rows: &[usize], cols: &[usize]) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows.len(), cols.len()));
    for (i, &r) in rows.iter().enumerate() {
        let src = m.row(r);
        for (j, &c) in cols.iter().enumerate() {
            out[(i, j)] = src[c];
        }
    }
    out
}

/// `k[rows[i], cols[j]] += v[i, j]` — one addition per element, exactly the
/// elementwise `k += v` of the dense path when the maps are the identity.
fn scatter_add(k: &mut Array2<f64>, rows: &[usize], cols: &[usize], v: &Array2<f64>) {
    debug_assert_eq!(v.dim(), (rows.len(), cols.len()));
    for (i, &r) in rows.iter().enumerate() {
        for (j, &c) in cols.iter().enumerate() {
            k[(r, c)] += v[(i, j)];
        }
    }
}

/// `F[.., c0..c0+n]` as a contiguous `(nbf, n)` row-major buffer.
fn copy_columns(f: &ndarray::ArrayView2<f64>, c0: usize, n: usize) -> Vec<f64> {
    let nbf = f.nrows();
    let mut out = vec![0.0_f64; nbf * n];
    for (mu, dst) in out.chunks_exact_mut(n).enumerate() {
        for (d, &v) in dst
            .iter_mut()
            .zip(f.slice(ndarray::s![mu, c0..c0 + n]).iter())
        {
            *d = v;
        }
    }
    out
}

/// `y += a * b` elementwise over one sub-batch row (length `n`).
#[inline(always)]
fn axpy_rows(a: &[f64], b: &[f64], y: &mut [f64]) {
    for ((y, &a), &b) in y.iter_mut().zip(a).zip(b) {
        *y += a * b;
    }
}

/// `F' = Tᵀ F` over rows (`χ = T χ'`): rotated AO `o_m + i` receives
/// `Σ_k T_km F[o_k + i]` for every parent shell `k` whose row of `T` holds
/// `m` (module doc, "Contraction rotation"). Rows of a shell nothing rotates
/// are copied through `0 + 1.0 x`, i.e. bitwise.
fn rot_forward_rows(
    r: &RotatedBasis,
    off: &[usize],
    dim: &[usize],
    f: &ndarray::ArrayView2<f64>,
) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros(f.dim());
    for k in 0..off.len() {
        for &(m, t) in r.row(k) {
            for i in 0..dim[k] {
                out.row_mut(off[m] + i).scaled_add(t, &f.row(off[k] + i));
            }
        }
    }
    out
}

/// `G = T G'` over rows: parent AO `o_k + i` is `Σ_m T_km G'[o_m + i]`.
/// Returns the parent shells whose rows can be non-zero (a parent shell is
/// touched iff its row of `T` reaches a touched rotated shell), so the rows
/// outside that set stay exactly zero as the sparse loop requires.
fn rot_back_rows(
    r: &RotatedBasis,
    off: &[usize],
    dim: &[usize],
    g: &Array2<f64>,
    touched: &[bool],
) -> (Array2<f64>, Vec<bool>) {
    let mut out = Array2::<f64>::zeros(g.dim());
    let mut tk = vec![false; off.len()];
    for k in 0..off.len() {
        for &(m, t) in r.row(k) {
            if !touched[m] {
                continue;
            }
            tk[k] = true;
            for i in 0..dim[k] {
                out.row_mut(off[k] + i).scaled_add(t, &g.row(off[m] + i));
            }
        }
    }
    (out, tk)
}

/// Fold one kernel block into `Y = G` for the sub-batch (`n` points, all
/// buffers `(nbf, n)` row-major): `Y[o1+i] += blk[i][j] F[o2+j]` and, for
/// `s1 != s2`, the mirror `Y[o2+j] += blk[i][j] F[o1+i]` (the kernel emits
/// only `s1 >= s2`; the diagonal block is already the full `nf x nf` square).
/// The kernel's sign is already `+1/|r-r_g|` — nothing is negated here.
#[inline]
fn accumulate_pair(
    kern: &Md3c1e,
    s1: usize,
    s2: usize,
    n: usize,
    blk: &[f64],
    f: &[f64],
    y: &mut [f64],
) {
    let (o1, o2) = (kern.shell_offset(s1), kern.shell_offset(s2));
    let (nf1, nf2) = (kern.shell_dim(s1), kern.shell_dim(s2));
    for i in 0..nf1 {
        let r1 = o1 + i;
        for j in 0..nf2 {
            let r2 = o2 + j;
            let b = &blk[(i * nf2 + j) * n..(i * nf2 + j + 1) * n];
            axpy_rows(b, &f[r2 * n..(r2 + 1) * n], &mut y[r1 * n..(r1 + 1) * n]);
            if s1 != s2 {
                axpy_rows(b, &f[r1 * n..(r1 + 1) * n], &mut y[r2 * n..(r2 + 1) * n]);
            }
        }
    }
}

#[derive(Default)]
struct BlockCounters {
    a_ns: AtomicU64,
    c_ns: AtomicU64,
    kept: AtomicUsize,
    kept_geom: AtomicUsize,
    total: AtomicUsize,
    bound_evals: AtomicUsize,
    degenerate: AtomicUsize,
    route_units: AtomicUsize,
    route_points: AtomicUsize,
    f32_blocks: AtomicUsize,
    f32_fallbacks: AtomicUsize,
    route_f32_units: AtomicUsize,
    /// Flops (per point) x points, summed over kept units / over F32 units.
    route_flops: AtomicU64,
    route_f32_flops: AtomicU64,
}

/// Precision route of one (shell pair, sub-batch) unit: `Drop` (the screen
/// drops the pair), `F64` (kept, f64) or `F32` (kept, with a bound below
/// `fp64_multiplier * screen_thresh`: eligible for the f32 block, computed
/// there only when [`CosxConfig::f32_route`] is set, else counted only).
pub use ferric_integrals::md3c1e::PairRoute as Route;

/// Per-sub-batch router bookkeeping, kept out of `contract_block_md3c1e`.
#[derive(Default)]
struct RouteTally {
    units: usize,
    points: usize,
    f32_units: usize,
    flops: u64,
    f32_flops: u64,
    f32_blocks: usize,
    f32_fallbacks: usize,
}

impl RouteTally {
    /// Record one classified unit of `flops` (per-point flops x points).
    #[inline]
    fn note(&mut self, route: Route, flops: u64, points: usize) {
        if route == Route::Drop {
            return;
        }
        self.units += 1;
        self.points += points;
        self.flops += flops;
        if route == Route::F32 {
            self.f32_units += 1;
            self.f32_flops += flops;
        }
    }

    fn flush(&self, acc: &BlockCounters) {
        acc.route_units.fetch_add(self.units, Ordering::Relaxed);
        acc.route_points.fetch_add(self.points, Ordering::Relaxed);
        acc.route_f32_units
            .fetch_add(self.f32_units, Ordering::Relaxed);
        acc.route_flops.fetch_add(self.flops, Ordering::Relaxed);
        acc.route_f32_flops
            .fetch_add(self.f32_flops, Ordering::Relaxed);
        acc.f32_blocks.fetch_add(self.f32_blocks, Ordering::Relaxed);
        acc.f32_fallbacks
            .fetch_add(self.f32_fallbacks, Ordering::Relaxed);
    }
}

/// One screening region: a contiguous group of the sub-batch's points,
/// described by BOTH its centroid ball and its axis-aligned box.
///
/// Both enclose the group's points, so both bounds are valid and so is their
/// `min` — which is what [`Region::bound`] returns. Neither dominates the
/// other: for a Lebedev arc the box's corners stick out of the centroid ball
/// and the ball's caps stick out of the box (measured, `cosx_screen_box_anchors.rs`:
/// on butane/def2-SVP the box is tighter on 8.8% of queries and the sphere on
/// 14.3%), so taking the `min` is strictly better than either alone at the
/// cost of one extra clamped-difference evaluation.
#[derive(Clone, Copy)]
struct Region {
    centre: [f64; 3],
    radius: f64,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Region {
    /// Centroid ball + AABB of `pts`. Empty input gives a degenerate region at
    /// the origin, which is never reached (groups are non-empty).
    fn of(pts: &[[f64; 3]]) -> Self {
        let n = pts.len().max(1) as f64;
        let mut c = [0.0_f64; 3];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in pts {
            for d in 0..3 {
                c[d] += p[d];
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        for v in &mut c {
            *v /= n;
        }
        if pts.is_empty() {
            (lo, hi) = ([0.0; 3], [0.0; 3]);
        }
        let r2 = pts
            .iter()
            .map(|p| (0..3).map(|d| (p[d] - c[d]) * (p[d] - c[d])).sum::<f64>())
            .fold(0.0_f64, f64::max);
        Self {
            centre: c,
            radius: r2.sqrt(),
            lo,
            hi,
        }
    }

    /// The tightest valid geometric bound for this region: the smaller of the
    /// ball and the box bounds, both of which hold over every point in it.
    #[inline]
    fn bound(&self, bounds: &CoarseBounds, s1: usize, s2: usize) -> f64 {
        let sph = bounds.coarse_estimate_sphere(s1, s2, &self.centre, self.radius);
        let bx = bounds.coarse_estimate_box(s1, s2, &self.lo, &self.hi);
        sph.min(bx)
    }
}

/// Density-driven pair screen for ONE sub-batch (see `CosxConfig::screen_thresh`).
///
/// The sub-batch's points are partitioned into contiguous GROUPS
/// (`CosxConfig::screen_group`) and each group carries its own [`Region`] and
/// its own `fmax`. A pair is evaluated for the whole sub-batch iff SOME group
/// keeps it, so the kernel's 256-point blocking is untouched and correctness
/// is preserved by construction: every group's bound is applied only to points
/// in that group, and the union is what survives.
struct BatchScreen<'b> {
    bounds: &'b CoarseBounds,
    thresh: f64,
    /// Router threshold `fp64_multiplier * thresh`; `0.0` = router off.
    tau: f64,
    /// One region per group, in point order.
    regions: Vec<Region>,
    /// `fmax[grp][s] = max_{mu in s, g in group} |F_{mu,g}|`, flattened
    /// `grp * nsh + s`.
    fmax: Vec<f64>,
    nsh: usize,
    /// Pairs some SCANNED group's geometry-only bound reached (diagnostic).
    /// With more than one group the scan stops at the first group that keeps
    /// the pair, so this is a LOWER bound on "some group's geometry-only bound
    /// reached `thresh`" — exact at one group, which is the configuration the
    /// existing anchors compare against.
    geom_kept: usize,
    /// Region-bound evaluations performed (cost counter: grouping by `G`
    /// multiplies this by up to `G`, early-outs aside).
    bound_evals: usize,
    /// Of those, how many returned the distance-free `R = 0` value — the
    /// measurement the sub-batched screen exists to move.
    degenerate: usize,
}

impl BatchScreen<'_> {
    /// Route `(s1, s2)`: [`Route::Drop`] unless SOME group `q` has
    /// `min(ball, box)_q(s1, s2) * max(fmax_q[s1], fmax_q[s2]) >= thresh`
    /// (the screen); a kept pair is [`Route::F32`] iff `tau > 0` and the
    /// MAXIMUM of that same product over all groups is `< tau`, else
    /// [`Route::F64`]. With `tau = 0` (router off) every kept pair is `F64`
    /// and the scan is exactly the old `keep` rule, so `keep == classify !=
    /// Drop` bitwise, counters included.
    ///
    /// With one group covering the whole sub-batch this is exactly the old
    /// single-region rule (bar the `min` with the box, which can only tighten
    /// it), which is the trivial limit `screen_group = 0` reproduces bitwise.
    /// For `thresh <= 0` the first group already keeps everything (every
    /// factor is `>= 0`). The `max` over both shells covers both orderings of
    /// the mirror fold. The scan stops at the first keeping group unless the
    /// router is on, in which case the remaining groups are scanned for the
    /// maximum only (their bound evaluations are not added to the diagnostic
    /// counters, which therefore do not depend on `tau`).
    #[inline]
    fn classify(&mut self, s1: usize, s2: usize) -> Route {
        let mut kept = false;
        let mut geom = false;
        let mut max_p = 0.0_f64;
        // `f64::max` swallows NaN, so a NaN product is tracked on its own.
        let mut nonfinite = false;
        let mut scanned = 0;
        for (q, reg) in self.regions.iter().enumerate() {
            let f = self.fmax[q * self.nsh + s1].max(self.fmax[q * self.nsh + s2]);
            let est = reg.bound(self.bounds, s1, s2);
            self.bound_evals += 1;
            scanned = q + 1;
            if est >= self.bounds.max_estimate(s1, s2) {
                self.degenerate += 1;
            }
            if est >= self.thresh {
                geom = true;
            }
            max_p = max_p.max(est * f);
            nonfinite |= (est * f).is_nan();
            if est * f >= self.thresh {
                kept = true;
                break;
            }
        }
        if geom {
            self.geom_kept += 1;
        }
        if !kept {
            return Route::Drop;
        }
        if self.tau > 0.0 {
            for (q, reg) in self.regions.iter().enumerate().skip(scanned) {
                let f = self.fmax[q * self.nsh + s1].max(self.fmax[q * self.nsh + s2]);
                let p = reg.bound(self.bounds, s1, s2) * f;
                max_p = max_p.max(p);
                nonfinite |= p.is_nan();
            }
            // A non-finite bound proves nothing: such a unit stays F64.
            if !nonfinite && max_p.is_finite() && max_p < self.tau {
                return Route::F32;
            }
        }
        Route::F64
    }

    /// The pre-router keep rule (`classify != Drop`).
    #[cfg(test)]
    fn keep(&mut self, s1: usize, s2: usize) -> bool {
        self.classify(s1, s2) != Route::Drop
    }
}

/// Precision provenance of one K build: a build that computed any unit with
/// the f32 block counts as one mixed `cosx-kern` call; its non-finite f32
/// units (recomputed in f64) count as `f32_range` fallbacks.
fn note_cosx_precision(f32_blocks: usize, f32_fallbacks: usize) {
    use ferric_core::gpu::stats::{note_kernel_mixed, note_mixed_fallbacks, MixedFallback};
    use ferric_core::gpu::MixedKernel;
    if f32_blocks > 0 {
        note_kernel_mixed(MixedKernel::CosxKern);
    }
    if f32_fallbacks > 0 {
        note_mixed_fallbacks(
            MixedKernel::CosxKern,
            MixedFallback::F32Range,
            f32_fallbacks as u64,
        );
    }
}

/// The grid order of [`CosxConfig::spatial_blocks`]: `points` bisected into
/// blocks of `COSX_BLOCK_POINTS`, and each block into kernel sub-batches of
/// `COSX_SUB_BATCH_POINTS`. Every part but the last is full, so the fixed
/// chunking of the build loops lands exactly on the parts. A function of the
/// coordinates alone.
fn spatial_order(points: &[[f64; 3]]) -> Vec<u32> {
    let mut order = Vec::with_capacity(points.len());
    for block in partition_points(points, COSX_BLOCK_POINTS) {
        let xyz: Vec<[f64; 3]> = block.iter().map(|&i| points[i as usize]).collect();
        for sub in partition_points(&xyz, COSX_SUB_BATCH_POINTS) {
            order.extend(sub.iter().map(|&k| block[k as usize]));
        }
    }
    order
}

/// Whether `cfg` screens shell pairs per sub-batch (and so holds pair bounds):
/// the md3c1e backend with a `screen_thresh`; cosx_a refuses a positive one.
fn screens_pairs(cfg: &CosxConfig) -> bool {
    cfg.backend == CosxBackend::Md3c1e && cfg.screen_thresh.is_some()
}

/// Refuse a router multiplier that cannot act (the repo's dead-knob rule).
fn check_router(cfg: &CosxConfig) -> Result<(), FerricError> {
    let m = cfg.fp64_multiplier;
    if m.is_nan() || m < 0.0 {
        return Err(FerricError::General(format!(
            "CosxK: fp64_multiplier must be >= 0 (got {m}); 0 disables the precision router"
        )));
    }
    if m > 0.0 && cfg.backend != CosxBackend::Md3c1e {
        return Err(FerricError::General(
            "CosxK: fp64_multiplier > 0 is implemented for the md3c1e backend only".into(),
        ));
    }
    if cfg.f32_route.is_some() && m <= 0.0 {
        return Err(FerricError::General(
            "CosxK: f32_route needs fp64_multiplier > 0 (it computes the router's F32 units)"
                .into(),
        ));
    }
    if m > 0.0 && !matches!(cfg.screen_thresh, Some(t) if t > 0.0) {
        return Err(FerricError::General(
            "CosxK: fp64_multiplier > 0 needs screen_thresh > 0 (the router classifies by the \
             screen's own bound)"
                .into(),
        ));
    }
    Ok(())
}

/// `fmax[s] = max_{mu in shell s, g in [g0, g1)} |f[mu * n + g]|` for `f` in
/// the `(nbf, n)` row-major sub-batch layout. `g0 = 0, g1 = n` is the whole
/// sub-batch (the unsplit screen); a narrower range is one screening group.
fn shell_fmax_range(kern: &Md3c1e, f: &[f64], n: usize, g0: usize, g1: usize) -> Vec<f64> {
    (0..kern.nshells())
        .map(|s| {
            let (o, nf) = (kern.shell_offset(s), kern.shell_dim(s));
            (o..o + nf)
                .flat_map(|mu| f[mu * n + g0..mu * n + g1].iter())
                .fold(0.0_f64, |m, &v| m.max(v.abs()))
        })
        .collect()
}

/// Fail fast if one block's scratch does not fit the budget. The per-thread
/// footprint is one dense `A^g` (nbf^2) for cosx_a, or `Y` + `F` sub-batch
/// planes (2 nbf x `COSX_SUB_BATCH_POINTS`) for md3c1e. The sparse half
/// transform adds, at its dense worst case, two more planes (`X[A]`, `G[B]`)
/// and two squares (`D[Λ,A]`, `D_occ`); its gathered products are bounded by
/// the planes already counted. `bounds_bytes` is what the pair screen keeps.
fn check_budget(
    nbf: usize,
    backend: CosxBackend,
    half: CosxHalfTransform,
    bounds_bytes: usize,
    mem_budget: usize,
) -> Result<usize, FerricError> {
    let budget = if mem_budget == 0 {
        ferric_core::memory::resolve_budget_bytes(None)
    } else {
        mem_budget
    };
    let threads = rayon::current_num_threads().max(1) + 1;
    let (n_planes, n_squares) = match half {
        CosxHalfTransform::Dense => (3usize, 5usize),
        CosxHalfTransform::Sparse { .. } => (5, 7),
    };
    let planes = n_planes
        .saturating_mul(COSX_BLOCK_POINTS)
        .saturating_mul(nbf)
        .saturating_mul(8);
    let per_thread = match backend {
        CosxBackend::CosxA => nbf.saturating_mul(nbf).saturating_mul(8),
        CosxBackend::Md3c1e => 2usize
            .saturating_mul(nbf)
            .saturating_mul(COSX_SUB_BATCH_POINTS)
            .saturating_mul(8),
    };
    // Ktilde + S_num + S + L + L^T (+ D[Λ,A] + D_occ when sparse)
    let squares = n_squares
        .saturating_mul(nbf)
        .saturating_mul(nbf)
        .saturating_mul(8);
    let needed = planes
        .saturating_add(squares)
        .saturating_add(bounds_bytes)
        .saturating_add(threads.saturating_mul(per_thread));
    if needed > budget {
        return Err(FerricError::General(format!(
            "CosxK: one grid block needs {:.2} GB (nbf={nbf}, {COSX_BLOCK_POINTS} pts x {n_planes} planes + {threads} per-thread {} buffers + {:.2} GB pair bounds) \
             but the memory budget is {:.2} GB — raise [memory] budget_gb / FERRIC_MEM_BUDGET_GB or use fewer threads",
            needed as f64 / 1e9,
            backend.as_str(),
            bounds_bytes as f64 / 1e9,
            budget as f64 / 1e9
        )));
    }
    // Each further block in a group holds its planes plus two nbf^2 products
    // (`S_num`'s term and `X G^T`) until the serial fold.
    let per_block = planes.saturating_add(
        2usize
            .saturating_mul(nbf)
            .saturating_mul(nbf)
            .saturating_mul(8),
    );
    let fit = 1 + (budget - needed) / per_block.max(1);
    let full = block_group_len(rayon::current_num_threads());
    if fit == 1 && full > 1 {
        ferric_core::memory::warn_width_collapsed(
            "COSX grid-block group",
            1,
            full,
            budget,
            "one grid block per kernel region, so at most four cores busy",
        );
    }
    Ok(full.min(fit))
}

/// Kernel tasks wanted per rayon thread in one region: enough that the
/// region's slowest task is a small share of it (sub-batch times vary with
/// how many pairs their screen keeps).
const COSX_TASKS_PER_THREAD: usize = 8;

/// Grid blocks per kernel region for a pool of `threads`: one block holds
/// `COSX_BLOCK_POINTS / COSX_SUB_BATCH_POINTS` (= 4) sub-batch tasks, so a
/// region of one block can keep at most four cores busy.
/// `check_budget` caps it by memory. Scheduling only: `K` is the same for
/// every value (anchored bitwise).
pub fn block_group_len(threads: usize) -> usize {
    let per_block = COSX_BLOCK_POINTS / COSX_SUB_BATCH_POINTS;
    (threads.max(1) * COSX_TASKS_PER_THREAD).div_ceil(per_block)
}

/// `K = 0.5 (Ktilde + Ktilde^T)`.
fn finalize_plain(ktilde: &Array2<f64>, k: &mut Array2<f64>) {
    k.assign(ktilde);
    *k += &ktilde.t();
    *k *= 0.5;
}

/// Cholesky-factorize `S_num`; a non-positive-definite Gram matrix is a hard
/// error (never a pseudo-inverse fallback, which would hide a rank-deficient grid).
fn factorize_snum(snum: &Array2<f64>) -> Result<SnumFactor, FerricError> {
    let l = snum.cholesky(UPLO::Lower).map_err(|e| {
        FerricError::General(format!(
            "CosxK overlap fit: S_num = X X^T is not positive definite on this grid ({e}); \
             use a finer cosx grid or disable the overlap fit"
        ))
    })?;
    let lt = l.t().to_owned();
    Ok(SnumFactor { l, lt })
}

/// `out = S_num^{-1} b` via the two triangular solves against the cached factor.
fn finalize_fitted_inverse(
    fac: &SnumFactor,
    b: &Array2<f64>,
    out: &mut Array2<f64>,
) -> Result<(), FerricError> {
    let y = fac
        .l
        .solve_triangular(UPLO::Lower, Diag::NonUnit, b)
        .map_err(|e| {
            FerricError::General(format!("CosxK overlap fit: forward solve failed: {e}"))
        })?;
    let z = fac
        .lt
        .solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
        .map_err(|e| FerricError::General(format!("CosxK overlap fit: back solve failed: {e}")))?;
    out.assign(&z);
    Ok(())
}

/// `K = 0.5 (Q Ktilde + (Q Ktilde)^T)` with `Q Ktilde = S (S_num^{-1} Ktilde)`
/// via two triangular solves against the cached factor.
fn finalize_fitted(
    fac: &SnumFactor,
    s_ao: &Array2<f64>,
    ktilde: &Array2<f64>,
    k: &mut Array2<f64>,
) -> Result<(), FerricError> {
    let y = fac
        .l
        .solve_triangular(UPLO::Lower, Diag::NonUnit, ktilde)
        .map_err(|e| {
            FerricError::General(format!("CosxK overlap fit: forward solve failed: {e}"))
        })?;
    let z = fac
        .lt
        .solve_triangular(UPLO::Upper, Diag::NonUnit, &y)
        .map_err(|e| FerricError::General(format!("CosxK overlap fit: back solve failed: {e}")))?;
    let qk = s_ao.dot(&z);
    k.assign(&qk);
    *k += &qk.t();
    *k *= 0.5;
    Ok(())
}

impl<'a> Drop for CosxK<'a> {
    /// `FERRIC_TIMING` only: the phase table over every build of this
    /// builder, then the kernel's sub-batch balance.
    fn drop(&mut self) {
        if !ferric_core::timing::enabled() {
            return;
        }
        let title = format!(
            "COSX ({} pts, {} threads)",
            self.points.len(),
            rayon::current_num_threads()
        );
        if let Ok(p) = self.phases.lock() {
            p.report(&title);
        }
        if let Ok(st) = self.sub_stats.lock() {
            if st.blocks > 0 && st.max_sum_s > 0.0 {
                eprintln!(
                    "[timing]   cosx kernel balance: {} regions, {} sub-batches ({:.2}/region), task sum {:.3} s, \
                     sum of per-region max {:.3} s, sum/max = {:.2} cores at most",
                    st.blocks,
                    st.n,
                    st.n as f64 / st.blocks as f64,
                    st.sum_s,
                    st.max_sum_s,
                    st.sum_s / st.max_sum_s
                );
            }
        }
        if let Ok(cs) = self.class_stats.lock() {
            let tot: u64 = cs.iter().map(|c| c.ns).sum();
            if tot > 0 {
                eprintln!(
                    "[timing]   cosx kernel by L = l1+l2 (thread-summed): L  pair-pts  prim-pts  prim/pair  sec  share  ns/prim-pt"
                );
                for (l, c) in cs.iter().enumerate().filter(|(_, c)| c.pair_pts > 0) {
                    eprintln!(
                        "[timing]     {l} {:>12} {:>13} {:>6.2} {:>9.3} {:>6.1}% {:>7.2}",
                        c.pair_pts,
                        c.prim_pts,
                        c.prim_pts as f64 / c.pair_pts as f64,
                        c.ns as f64 * 1e-9,
                        100.0 * c.ns as f64 / tot as f64,
                        c.ns as f64 / c.prim_pts.max(1) as f64
                    );
                }
            }
        }
    }
}

impl<'a> KBuilder for CosxK<'a> {
    /// K from a raw density — the mandatory path (iteration 1, Fermi smearing
    /// and fractional occupations supply no `C_occ`).
    fn build(&mut self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError> {
        self.build_with(HalfSource::Density(d), k)
    }

    /// K for `D = C_occ C_occ^T`. Dense path: the cheaper half transform
    /// `F = C (C^T X)`, identical to `build(C C^T)` to round-off (anchored).
    /// Sparse path: forms `C C^T` once and takes the density path (bitwise
    /// `build(C C^T)`, anchored) — the row mask needs the decaying `D`, not
    /// the delocalized `C`.
    fn build_from_occ(
        &mut self,
        c_occ: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        self.build_with(HalfSource::Occ(c_occ), k)
    }

    /// No density-dependent state (no pair lists): nothing to update.
    fn update_density(&mut self, _d: &Array2<f64>) {}

    fn exchange_grid_npts(&self) -> Option<usize> {
        Some(self.npts())
    }

    /// No density-dependent state to drop. The grid, pair bounds and the
    /// `S_num` factor are geometry-only and are kept.
    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_grid_is_the_measured_operating_point() {
        let c = CosxConfig::default();
        assert_eq!((c.grid.n_radial, c.grid.n_angular), (35, 194));
        assert_eq!(c.grid.prune, Some(ferric_dft::prune::PruneScheme::Sgx));
        let f = c.final_grid.as_ref().expect("final pass on by default");
        assert_eq!((f.n_radial, f.n_angular), (50, 434));
        assert_eq!(f.prune, Some(ferric_dft::prune::PruneScheme::Sgx));
        assert!(!c.final_pass_explicit);
        let flat = CosxConfig::flat_reference();
        assert_eq!((flat.grid.n_radial, flat.grid.n_angular), (50, 110));
        assert_eq!(flat.grid.prune, None);
        assert!(flat.final_grid.is_none());
        assert!(c.overlap_fit);
        assert_eq!(c.screen_thresh, Some(COSX_DEFAULT_SCREEN_THRESH));
        assert_eq!(COSX_DEFAULT_SCREEN_THRESH, 1e-7);
        assert_eq!(c.backend, CosxBackend::Md3c1e);
        assert_eq!(
            c.half_transform,
            CosxHalfTransform::Sparse {
                eps_ao: 1e-10,
                eps_d: 1e-10
            }
        );
    }

    #[test]
    fn half_transform_parser_is_strict_and_round_trips() {
        assert_eq!(
            CosxHalfTransform::parse_config_str("dense").unwrap(),
            CosxHalfTransform::Dense
        );
        assert_eq!(
            CosxHalfTransform::parse_config_str("sparse").unwrap(),
            CosxHalfTransform::SPARSE_DEFAULT
        );
        assert!(CosxHalfTransform::parse_config_str("Sparse").is_err());
        assert!(CosxHalfTransform::parse_config_str("").is_err());
        assert_eq!(CosxHalfTransform::Dense.as_str(), "dense");
        assert_eq!(
            CosxHalfTransform::Sparse {
                eps_ao: 1.0,
                eps_d: 1.0
            }
            .as_str(),
            "sparse"
        );
    }

    /// Masks on a toy layout: three shells of dims 1, 3, 1 (AOs 0 | 1..4 | 4).
    #[test]
    fn masks_keep_everything_at_zero_and_are_shell_granular() {
        let off = [0usize, 1, 4];
        let dim = [1usize, 3, 1];
        // x rows: shell 0 = 0.5; shell 1 = (0, 1e-12, 0); shell 2 = exactly 0.
        let mut x = Array2::<f64>::zeros((5, 2));
        x[(0, 1)] = 0.5;
        x[(2, 0)] = 1e-12;
        let all = active_shells(&x, 0.0, &off, &dim);
        assert_eq!(
            all,
            ShellMask {
                shells: vec![0, 1, 2],
                aos: vec![0, 1, 2, 3, 4]
            },
            "eps = 0 must keep exact zeros"
        );
        let a = active_shells(&x, 1e-10, &off, &dim);
        assert_eq!(
            a,
            ShellMask {
                shells: vec![0],
                aos: vec![0]
            }
        );
        let a = active_shells(&x, 1e-12, &off, &dim);
        assert_eq!(
            a.shells,
            vec![0, 1],
            ">= at the threshold keeps the shell (whole shell, not one AO)"
        );
        assert_eq!(a.aos, vec![0, 1, 2, 3]);

        // D: shell block (2,0) large, (1,0) tiny, everything else 0.
        let mut d = Array2::<f64>::zeros((5, 5));
        d[(4, 0)] = 0.3;
        d[(2, 0)] = 1e-11;
        let dmax = shell_block_max(&d, &off, &dim);
        assert_eq!(dmax[2 * 3], 0.3);
        assert_eq!(dmax[3], 1e-11);
        let lam = lambda_shells(&dmax, &[0], 1e-10, &off, &dim);
        assert_eq!(lam.shells, vec![2]);
        let lam = lambda_shells(&dmax, &[0], 0.0, &off, &dim);
        assert_eq!(lam.shells, vec![0, 1, 2], "eps_d = 0 keeps every row");
        let lam = lambda_shells(&dmax, &[], 0.0, &off, &dim);
        assert!(lam.shells.is_empty(), "empty A gives empty Λ");
    }

    #[test]
    fn gathers_preserve_orientation_and_scatter_is_one_add() {
        let m = ndarray::arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        let g = gather_rows(&m, &[2, 0]);
        assert_eq!(g, ndarray::arr2(&[[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]]));
        assert!(g.is_standard_layout());
        let gs = gather_rows_same_layout(&m, &[2, 0]);
        assert_eq!(gs, g);
        assert!(gs.is_standard_layout());
        // A transposed view (the cosx_a G layout): the gather must come back transposed too.
        let mt = m.clone().reversed_axes();
        assert!(!mt.is_standard_layout());
        let gt = gather_rows_same_layout(&mt, &[1, 2]);
        assert_eq!(gt, ndarray::arr2(&[[2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]));
        assert!(!gt.is_standard_layout() && gt.t().is_standard_layout());
        assert_eq!(
            gather_block(&m, &[0, 2], &[1]),
            ndarray::arr2(&[[2.0], [8.0]])
        );
        let mut k = Array2::<f64>::ones((3, 3));
        scatter_add(&mut k, &[2, 0], &[1], &ndarray::arr2(&[[10.0], [20.0]]));
        assert_eq!(
            k,
            ndarray::arr2(&[[1.0, 21.0, 1.0], [1.0, 1.0, 1.0], [1.0, 11.0, 1.0]])
        );
    }

    #[test]
    fn batch_screen_keep_covers_both_orderings_and_is_vacuous_at_zero() {
        // Two-shell toy: bounds from a real (tiny) basis; fmax asymmetric.
        let mol =
            ferric_core::mol::Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = CoarseBounds::build(&prep, false, None).unwrap();
        // A single-group screen over a small ball, built from the points whose
        // Region reproduces the old (centre, radius) pair exactly.
        let pts = [[0.0, 0.0, 0.2], [0.0, 0.0, 1.2]];
        let region = Region::of(&pts);
        assert_eq!(region.centre, [0.0, 0.0, 0.7]);
        assert!((region.radius - 0.5).abs() < 1e-15);
        let est = region.bound(&bounds, 1, 0);
        assert!(est > 0.0);
        let mk = |fmax: Vec<f64>, thresh: f64| BatchScreen {
            bounds: &bounds,
            thresh,
            tau: 0.0,
            regions: vec![region],
            fmax,
            nsh: 2,
            geom_kept: 0,
            bound_evals: 0,
            degenerate: 0,
        };
        // Only shell 1 has a large F: pair (1,0) must still be kept (mirror
        // G_0 += A F_1), so the keep rule must use max(fmax[1], fmax[0]).
        let t = 0.5 * est;
        assert!(mk(vec![0.0, 1.0], t).keep(1, 0));
        assert!(mk(vec![1.0, 0.0], t).keep(1, 0));
        assert!(
            !mk(vec![0.0, 0.0], t).keep(1, 0),
            "zero F on both shells must drop the pair"
        );
        assert!(
            !mk(vec![1e-3, 1e-3], est).keep(1, 0),
            "est * 1e-3 < est must drop"
        );
        // Trivial limit: threshold 0 keeps everything, even with F == 0.
        assert!(mk(vec![0.0, 0.0], 0.0).keep(1, 0));
        // The geometry-only counter ignores F.
        let mut sc = mk(vec![0.0, 0.0], t);
        sc.keep(1, 0);
        assert_eq!(sc.geom_kept, 1);
    }

    /// The router's contract on a toy: Drop iff the old rule drops; F32 iff
    /// `tau > 0` and the MAX over groups (including groups scanned after the
    /// first keeping one) is below `tau`; `keep` == `classify != Drop` and the
    /// diagnostic counters do not depend on `tau`.
    #[test]
    fn classify_routes_by_the_max_over_all_groups() {
        let mol =
            ferric_core::mol::Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = CoarseBounds::build(&prep, false, None).unwrap();
        let region = Region::of(&[[0.0, 0.0, 0.2], [0.0, 0.0, 1.2]]);
        let est = region.bound(&bounds, 1, 0);
        // Two identical regions; group 0 has p0 = 0.5 est, group 1 p1 = 3 est
        // (fmax rows are [shell0, shell1] per group, flattened).
        let mk = |tau: f64| BatchScreen {
            bounds: &bounds,
            thresh: 0.1 * est,
            tau,
            regions: vec![region, region],
            fmax: vec![0.0, 0.5, 0.0, 3.0],
            nsh: 2,
            geom_kept: 0,
            bound_evals: 0,
            degenerate: 0,
        };
        // Router off: kept pairs are F64.
        assert_eq!(mk(0.0).classify(1, 0), Route::F64);
        // The scan stops at group 0 (kept), but p1 = 3 est >= tau = est: F64.
        assert_eq!(mk(est).classify(1, 0), Route::F64);
        // tau above the max over both groups: F32.
        assert_eq!(mk(5.0 * est).classify(1, 0), Route::F32);
        // tau exactly equal to the max is NOT below it.
        assert_eq!(mk(3.0 * est).classify(1, 0), Route::F64);
        // A NaN fmax in a later group must not be swallowed by `f64::max`:
        // the unit stays F64 whatever tau is (NaN guard).
        let mut nan = mk(f64::INFINITY);
        nan.fmax = vec![0.0, 0.5, f64::NAN, f64::NAN];
        assert_eq!(nan.classify(1, 0), Route::F64);
        let mut inf = mk(f64::INFINITY);
        inf.fmax = vec![0.0, 0.5, 0.0, f64::INFINITY];
        assert_eq!(inf.classify(1, 0), Route::F64);
        // Dropped by the screen whatever tau is: both groups below thresh.
        let mut dropped = mk(5.0 * est);
        dropped.fmax = vec![0.0; 4];
        assert_eq!(dropped.classify(1, 0), Route::Drop);
        // keep == classify != Drop, and the counters ignore tau.
        let (mut a, mut b) = (mk(0.0), mk(5.0 * est));
        assert_eq!(a.keep(1, 0), b.classify(1, 0) != Route::Drop);
        assert_eq!(
            (a.geom_kept, a.bound_evals, a.degenerate),
            (b.geom_kept, b.bound_evals, b.degenerate)
        );
    }

    #[test]
    fn shell_fmax_range_and_region_toy() {
        let mol =
            ferric_core::mol::Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let kern = Md3c1e::new(&prep).unwrap();
        // nbf = 2, n = 3: row 0 = [1, -4, 2], row 1 = [0.5, 0, -0.25]
        let f = vec![1.0, -4.0, 2.0, 0.5, 0.0, -0.25];
        // Whole sub-batch (the unsplit screen).
        assert_eq!(shell_fmax_range(&kern, &f, 3, 0, 3), vec![4.0, 0.5]);
        // Groups: [0,2) sees the -4 and the 0.5; [2,3) sees the 2 and the -0.25.
        assert_eq!(shell_fmax_range(&kern, &f, 3, 0, 2), vec![4.0, 0.5]);
        assert_eq!(shell_fmax_range(&kern, &f, 3, 2, 3), vec![2.0, 0.25]);
        // Region: centroid ball as before, plus the AABB of the same points.
        let r = Region::of(&[
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
        ]);
        assert_eq!(r.centre, [1.0, 0.0, 0.0]);
        assert!((r.radius - 1.0).abs() < 1e-15);
        assert_eq!(r.lo, [0.0, -1.0, 0.0]);
        assert_eq!(r.hi, [2.0, 1.0, 0.0]);
    }

    #[test]
    fn backend_parser_is_strict_and_round_trips() {
        for b in [CosxBackend::Md3c1e, CosxBackend::CosxA] {
            assert_eq!(CosxBackend::parse_config_str(b.as_str()).unwrap(), b);
        }
        assert!(CosxBackend::parse_config_str("libint").is_err());
        assert!(
            CosxBackend::parse_config_str("MD3C1E").is_err(),
            "case-sensitive: no silent coercion"
        );
        assert!(CosxBackend::parse_config_str("").is_err());
    }

    /// The fold must reproduce the dense `A F` product on a toy layout: two
    /// shells (dims 1 and 2), three points, a hand-built symmetric A.
    #[test]
    fn accumulate_pair_matches_dense_product_on_toy_layout() {
        // Use a real kernel only for offsets/dims: water/STO-3G has 5 shells;
        // exercise shells 0 (s, dim 1) and 2 (p, dim 3).
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\nw\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let kern = Md3c1e::new(&prep).unwrap();
        let nbf = kern.nbasis();
        let n = 3usize;
        let (s1, s2) = (2usize, 0usize);
        let (nf1, nf2) = (kern.shell_dim(s1), kern.shell_dim(s2));
        let (o1, o2) = (kern.shell_offset(s1), kern.shell_offset(s2));
        // blk[i][j][g] = 1 + i + 10 j + 100 g ; F[mu][g] = mu + 0.5 g
        let blk: Vec<f64> = (0..nf1 * nf2 * n)
            .map(|k| {
                let (ij, g) = (k / n, k % n);
                1.0 + (ij / nf2) as f64 + 10.0 * (ij % nf2) as f64 + 100.0 * g as f64
            })
            .collect();
        let f: Vec<f64> = (0..nbf * n)
            .map(|k| (k / n) as f64 + 0.5 * (k % n) as f64)
            .collect();
        let mut y = vec![0.0; nbf * n];
        accumulate_pair(&kern, s1, s2, n, &blk, &f, &mut y);
        // Dense reference: A has the block at (o1.., o2..) and its transpose.
        let mut a = Array2::<f64>::zeros((nbf, nbf));
        for g in 0..n {
            for i in 0..nf1 {
                for j in 0..nf2 {
                    let v = blk[(i * nf2 + j) * n + g];
                    a[(o1 + i, o2 + j)] = v;
                    a[(o2 + j, o1 + i)] = v;
                }
            }
            for mu in 0..nbf {
                let want: f64 = (0..nbf).map(|lam| a[(mu, lam)] * f[lam * n + g]).sum();
                assert!(
                    (y[mu * n + g] - want).abs() < 1e-12,
                    "mu={mu} g={g}: {} vs {want}",
                    y[mu * n + g]
                );
            }
        }
    }

    #[test]
    fn finalize_plain_symmetrizes() {
        let kt = ndarray::arr2(&[[1.0, 2.0], [4.0, 3.0]]);
        let mut k = Array2::zeros((2, 2));
        finalize_plain(&kt, &mut k);
        assert_eq!(k, ndarray::arr2(&[[1.0, 3.0], [3.0, 3.0]]));
    }

    #[test]
    fn grid_validation_rejects_untabulated_orders_and_accepts_tabulated() {
        let ok = AtomicGridConfig {
            n_radial: 50,
            n_angular: 110,
            ..Default::default()
        };
        assert!(validate_grid(&ok).is_ok());
        for (n_angular, why) in [
            (147, "147 is not tabulated and must be refused, not panic"),
            (
                230,
                "230 has negative weights, which sqrt(|w|) would corrupt",
            ),
        ] {
            let bad_ang = AtomicGridConfig {
                n_radial: 50,
                n_angular,
                ..Default::default()
            };
            assert!(validate_grid(&bad_ang).is_err(), "{why}");
        }
        assert!(validate_grid(&AtomicGridConfig {
            n_radial: 50,
            n_angular: 146,
            ..Default::default()
        })
        .is_ok());
        // 194 is tabulated; as an sgx peak it is valid, as a 26-point sgx peak not.
        let sgx = AtomicGridConfig {
            n_radial: 35,
            n_angular: 194,
            prune: Some(ferric_dft::prune::PruneScheme::Sgx),
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        };
        assert!(validate_grid(&sgx).is_ok());
        assert!(validate_grid(&AtomicGridConfig {
            n_angular: 26,
            ..sgx
        })
        .is_err());
        let bad_rad = AtomicGridConfig {
            n_radial: 0,
            n_angular: 110,
            ..Default::default()
        };
        assert!(validate_grid(&bad_rad).is_err());
    }

    /// The reordered grid is the same set of points, and the build loops'
    /// fixed chunks are the compact parts: far smaller than the input order's.
    #[test]
    fn spatial_order_permutes_and_fills_the_fixed_chunks_compactly() {
        // Two interleaved clouds 40 Bohr apart: any input-order chunk spans both.
        let pts: Vec<[f64; 3]> = (0..4 * COSX_BLOCK_POINTS)
            .map(|i| {
                let t = i as f64;
                let c = if i % 2 == 0 { 0.0 } else { 40.0 };
                [
                    c + 3.0 * (1.7 * t).sin(),
                    3.0 * (2.3 * t).sin(),
                    3.0 * (3.1 * t).sin(),
                ]
            })
            .collect();
        let order = spatial_order(&pts);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..pts.len() as u32));
        let q: Vec<[f64; 3]> = order.iter().map(|&i| pts[i as usize]).collect();
        let mean_radius = |p: &[[f64; 3]], m: usize| {
            let r: Vec<f64> = p.chunks(m).map(|c| Region::of(c).radius).collect();
            r.iter().sum::<f64>() / r.len() as f64
        };
        for m in [COSX_BLOCK_POINTS, COSX_SUB_BATCH_POINTS] {
            assert!(mean_radius(&pts, m) > 19.0);
            assert!(mean_radius(&q, m) < 6.0, "{m}: {}", mean_radius(&q, m));
        }
    }

    #[test]
    fn budget_check_errors_when_too_small_and_passes_when_ample() {
        for b in [CosxBackend::Md3c1e, CosxBackend::CosxA] {
            for h in [CosxHalfTransform::Dense, CosxHalfTransform::SPARSE_DEFAULT] {
                assert!(check_budget(100, b, h, 0, 1).is_err());
                assert!(check_budget(100, b, h, 0, usize::MAX).is_ok());
                // What the pair screen keeps counts against the budget.
                assert!(check_budget(100, b, h, 1 << 30, 1 << 30).is_err());
                assert!(check_budget(100, b, h, 0, 1 << 30).is_ok());
            }
        }
    }

    /// The smallest budget that admits one grid block leaves no room for a
    /// second, so the group collapses to one block and says so.
    #[test]
    fn a_budget_with_room_for_one_block_reports_the_collapsed_group() {
        let (b, h) = (CosxBackend::CosxA, CosxHalfTransform::Dense);
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("pool")
            .install(|| {
                let (mut lo, mut hi) = (1usize, 1usize << 40);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if check_budget(100, b, h, 0, mid).is_ok() {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                assert_eq!(check_budget(100, b, h, 0, lo).ok(), Some(1));
            });
        assert!(ferric_core::memory::width_collapse_was_reported(
            "COSX grid-block group"
        ));
    }
}
