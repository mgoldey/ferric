//! Analytical nuclear gradient of the semilocal XC energy on a Becke-Lebedev grid.
//!
//! The LDA, GGA and meta-GGA gradients (closed shell and UKS) include the grid
//! response, following PySCF's `grid_response=True` convention: the Becke
//! weight derivatives and the translation of each grid point with its home
//! atom. They match PySCF to ≤6.2e-9 Ha/Bohr
//! (`crates/ferric-scf/tests/validation_mgga_gradients.rs`). The VV10
//! nonlocal gradient differentiates its moving NLC grid the same way, plus the
//! pair-distance term of its double sum ([`vv10_gradient_from_density`]).
//!
//! Closed-shell LDA gradient per atom A:
//!
//! ```text
//!     ∂E_xc/∂R_A,axis = -2 · Σ_g w_g · v_ρ(r_g) ·
//!                       Σ_ν χ_ν(r_g) · Σ_{μ ∈ A} D_μν · ∂_axis χ_μ(r_g)
//! ```
//!
//! (The factor of 2 accounts for the symmetric μ↔ν pair: when μ ∈ A we get
//! one contribution; when ν ∈ A the symmetric one. D is symmetric, so these
//! are equal — hence the 2.)

use crate::ao_grid::AoGridKind;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::NOMINAL_BUDGET_BYTES;
use ferric_core::mol::Molecule;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ndarray::{Array2, Array3, ArrayView1, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::density_on_grid::{eval_density_closed, eval_density_uks, eval_tau_closed};
use crate::grid::{build_atomic_grid_with_response, grid_response_bytes, AtomicGridConfig};
use crate::libxc::{xc_def_from_name, xc_def_from_name_nspin, FunctionalFamily, LibxcError, XcDef};

mod screened;
use screened::{screened_xc_gradient, ClosedKind, SpinDensity};
pub use screened::{GradScreenConfig, DEFAULT_GRAD_SCREEN_THRESH};

/// Total element-count (`nbf·npts`) below which the row/column contractions stay
/// serial — rayon spawn/join overhead dwarfs the reduction on tiny grids (the
/// free-atom SCF case). Mirrors the `PAR_MIN_PTS` guard in `vv10`/`ao_grid`.
const PAR_MIN_ELEMS: usize = 128 * 128;

/// Row-wise contraction `out[μ] = Σ_g a[μ,g] · b[μ,g]` over two `(nbf, npts)`
/// operands sharing the row index μ.
///
/// This is the diagonal of `a · bᵀ`; forming the full GEMM would compute `nbf×`
/// too much work (the off-diagonal μ≠ν terms are never used), so we fuse the
/// element-wise product and the row reduction into one contiguous pass instead.
/// The μ rows are fanned out over rayon — disjoint reads, one output slot per
/// row, each row a fixed-order left-to-right fold — so the result is
/// bit-identical to the serial reduction regardless of thread count.
#[inline]
fn row_dot(a: &ArrayView2<'_, f64>, b: &ArrayView2<'_, f64>) -> ndarray::Array1<f64> {
    row_dot_p(a, b, true)
}

/// [`row_dot`] with the rayon fan-out made explicit: `par = false` always runs
/// the serial fold (bit-identical to the parallel one — every row is its own
/// fixed-order reduction). The screened gradient calls this from inside its own
/// per-batch rayon workers, where a nested fan-out only adds overhead.
#[inline]
fn row_dot_p(a: &ArrayView2<'_, f64>, b: &ArrayView2<'_, f64>, par: bool) -> ndarray::Array1<f64> {
    debug_assert_eq!(a.dim(), b.dim());
    let (nbf, npts) = a.dim();
    // Per-row deterministic left-to-right fold: row μ of `a` · row μ of `b`.
    // Each row is a fully independent reduction, so parallel and serial paths
    // give bit-identical results.
    let reduce = |mu: usize| -> f64 {
        let ar = a.row(mu);
        let br = b.row(mu);
        Zip::from(ar)
            .and(br)
            .fold(0.0_f64, |acc, &x, &y| acc + x * y)
    };
    let out: Vec<f64> = if par && nbf.saturating_mul(npts) >= PAR_MIN_ELEMS {
        (0..nbf).into_par_iter().map(reduce).collect()
    } else {
        (0..nbf).map(reduce).collect()
    };
    ndarray::Array1::from_vec(out)
}

/// Column-wise contraction `out[g] = Σ_μ a[μ,g] · b[μ,g]` over two `(nbf, npts)`
/// operands sharing the row index μ, reducing along μ to a length-`npts` vector.
///
/// Used by the GGA grid-response path to form ∂²ρ on the grid. Fans out over
/// grid-point columns; each column's μ-reduction is an independent, fixed-order
/// left-to-right fold, so the output is bit-identical across thread counts.
fn col_dot(a: &ArrayView2<'_, f64>, b: &ArrayView2<'_, f64>) -> ndarray::Array1<f64> {
    col_dot_p(a, b, true)
}

/// [`col_dot`] with the rayon fan-out made explicit (see [`row_dot_p`]).
fn col_dot_p(a: &ArrayView2<'_, f64>, b: &ArrayView2<'_, f64>, par: bool) -> ndarray::Array1<f64> {
    debug_assert_eq!(a.dim(), b.dim());
    let (nbf, npts) = a.dim();
    let mut out = ndarray::Array1::<f64>::zeros(npts);
    let reduce = |g: usize| -> f64 {
        let mut acc = 0.0_f64;
        for mu in 0..nbf {
            acc += a[(mu, g)] * b[(mu, g)];
        }
        acc
    };
    if par && nbf.saturating_mul(npts) >= PAR_MIN_ELEMS {
        out.as_slice_mut()
            .expect("contiguous")
            .par_iter_mut()
            .enumerate()
            .for_each(|(g, o)| *o = reduce(g));
    } else {
        for g in 0..npts {
            out[g] = reduce(g);
        }
    }
    out
}

/// Scatter per-basis-function, per-axis partial sums into the `(natoms, 3)`
/// gradient: `grad[atom(μ), axis] -= 2 · partial[axis][μ]`.
///
/// `partial[axis]` has length nbf. The scatter itself is a short serial pass
/// (nbf ≪ the npts contraction it follows), and keeping it serial preserves a
/// fixed summation order over μ so the result is thread-count independent.
fn scatter_partials(
    partials: &[ndarray::Array1<f64>; 3],
    bf_to_atom_map: &[usize],
    grad: &mut Array2<f64>,
) {
    let nbf = partials[0].len();
    for (axis, part) in partials.iter().enumerate() {
        for mu in 0..nbf {
            let atom = bf_to_atom_map[mu];
            grad[(atom, axis)] -= 2.0 * part[mu];
        }
    }
}

/// `out[(μ, g)] = a[(μ, g)] · s[g]` — fused row-major column scaling into a
/// fresh array. (The gradient sites' analogue of `vxc::scale_columns_into`, but
/// allocating since the operands are reused unscaled elsewhere.)
#[inline]
fn scale_cols(a: &ArrayView2<'_, f64>, s: &ArrayView1<'_, f64>) -> Array2<f64> {
    let mut out = a.to_owned();
    Zip::from(out.rows_mut()).for_each(|mut row| {
        Zip::from(&mut row).and(s).for_each(|v, &sg| *v *= sg);
    });
    out
}

/// Assemble the per-axis, per-μ AO-derivative partial sums for a GGA-form
/// gradient (closed shell, or one UKS spin channel).
///
/// Computes, for each Cartesian `axis` and basis function μ:
/// ```text
///   partial[axis][μ] = Σ_g [ t_rho[g] · m[μ,g] · ∂_axis χ[μ,g]
///     + Σ_b c[b,g] · ( ∂_axis χ[μ,g] · mdchi[b,μ,g]
///                     + ∂²_{axis,b} χ[μ,g] · m[μ,g] ) ]
/// ```
/// where `c[b,g]` is the caller-supplied per-direction GGA weight column
/// (closed shell: `t_sig[g]·∇ρ_b[g]`; UKS: the mixed `G^σ_b(g)`).
///
/// Each term is a row-wise contraction (see [`row_dot`]) of two pre-scaled
/// `(nbf, npts)` operands; the μ-row reductions fan out over rayon. The caller
/// scatters the result via [`scatter_partials`].
fn gga_ao_partials(
    m: &Array2<f64>,
    mdchi: &Array3<f64>,
    dchi: &Array3<f64>,
    ddchi: &ndarray::Array4<f64>,
    c: &Array2<f64>, // (3, npts) per-direction GGA weight column
    t_rho: &[f64],
    par: bool,
) -> [ndarray::Array1<f64>; 3] {
    let t_rho_v = ArrayView1::from(t_rho);
    // LDA-like operand: mt[μ,g] = m[μ,g] · t_rho[g].
    let mt = scale_cols(&m.view(), &t_rho_v);
    std::array::from_fn(|axis| {
        let dchi_axis = dchi.index_axis(Axis(0), axis);
        // LDA piece.
        let mut partial = row_dot_p(&mt.view(), &dchi_axis, par);
        for b in 0..3 {
            let cb_v = c.index_axis(Axis(0), b);
            // term1: ∂_axis χ · (mdchi_b · c_b)
            let mdchi_b_scaled = scale_cols(&mdchi.index_axis(Axis(0), b), &cb_v);
            partial = partial + row_dot_p(&dchi_axis, &mdchi_b_scaled.view(), par);
            // term2: ∂²_{axis,b} χ · (m · c_b)
            let m_scaled = scale_cols(&m.view(), &cb_v);
            let ddchi_a = ddchi.index_axis(Axis(0), axis);
            let ddchi_ab = ddchi_a.index_axis(Axis(0), b);
            partial = partial + row_dot_p(&ddchi_ab, &m_scaled.view(), par);
        }
        partial
    })
}

/// Build the closed-shell GGA weight columns `c[b,g] = t_sig[g] · ∇ρ_b[g]`.
fn gga_weight_columns(t_sig: &[f64], grad_rho: &Array2<f64>) -> Array2<f64> {
    let t_sig_v = ArrayView1::from(t_sig);
    let mut c = Array2::<f64>::zeros((3, grad_rho.ncols()));
    for b in 0..3 {
        Zip::from(&mut c.index_axis_mut(Axis(0), b))
            .and(&t_sig_v)
            .and(&grad_rho.index_axis(Axis(0), b))
            .for_each(|o, &t, &gr| *o = t * gr);
    }
    c
}

/// Meta-GGA τ contribution to the per-μ, per-axis AO-derivative partial sums.
///
/// Derivation (closed shell; one spin channel behaves identically with D → D_σ
/// and τ → τ_σ). The kinetic-energy density is
///
/// ```text
///   τ(r) = ½ Σ_b Σ_{μν} D_μν ∂_b χ_μ(r) ∂_b χ_ν(r)
/// ```
///
/// Translating nucleus A moves only the AOs centred on A, and for those
/// `∂χ_μ/∂R_{A,α} = −∂_α χ_μ` (χ_μ depends on r − R_A). Differentiating τ at
/// fixed D and fixed grid therefore hits **one** of the two ∂_b χ factors per
/// term:
///
/// ```text
///   ∂τ/∂R_{A,α} = ½ Σ_b Σ_{μν} D_μν [ (−∂²_{αb} χ_μ)·∂_b χ_ν  (μ ∈ A)
///                                    + ∂_b χ_μ·(−∂²_{αb} χ_ν) (ν ∈ A) ]
/// ```
///
/// D is symmetric and the two bracket terms map onto each other under μ↔ν, so
/// they are equal and the ½ cancels:
///
/// ```text
///   ∂τ/∂R_{A,α} = − Σ_b Σ_{μ∈A, ν} D_μν ∂²_{αb} χ_μ ∂_b χ_ν
///               = − Σ_b Σ_{μ∈A} ∂²_{αb} χ_μ · (D ∂_b χ)_μ
/// ```
///
/// and the energy contribution is `Σ_g w_g v_τ(g) ∂τ/∂R_{A,α}`.
///
/// [`scatter_partials`] applies `grad[atom(μ), axis] -= 2 · partial[axis][μ]`,
/// so this routine returns **half** the μ-resolved sum:
///
/// ```text
///   partial[α][μ] = ½ Σ_g (w_g v_τ(g)) Σ_b ∂²_{αb} χ_μ(g) · (D ∂_b χ)_μ(g)
/// ```
///
/// Cross-check against the Fock-matrix analogue in `vxc.rs`
/// (`V^τ_μν = ½ Σ_g w_g v_τ Σ_b ∂_b χ_μ ∂_b χ_ν`): contracting `V^τ` with the
/// AO-derivative of D reproduces exactly the expression above, including the
/// cancelled ½ — the factor lives in the μ↔ν doubling, not in the τ definition.
fn mgga_tau_partials(
    mdchi: &Array3<f64>,          // (3, nbf, npts): (D ∂_b χ)_μ
    ddchi: &ndarray::Array4<f64>, // (3, 3, nbf, npts)
    t_tau: &[f64],                // w_g · v_τ(g)
    par: bool,
) -> [ndarray::Array1<f64>; 3] {
    let t_tau_v = ArrayView1::from(t_tau);
    std::array::from_fn(|axis| {
        let ddchi_a = ddchi.index_axis(Axis(0), axis);
        let mut partial: Option<ndarray::Array1<f64>> = None;
        for b in 0..3 {
            let mdchi_b_scaled = scale_cols(&mdchi.index_axis(Axis(0), b), &t_tau_v);
            let ddchi_ab = ddchi_a.index_axis(Axis(0), b);
            let term = row_dot_p(&ddchi_ab, &mdchi_b_scaled.view(), par);
            partial = Some(match partial {
                None => term,
                Some(p) => p + term,
            });
        }
        let mut p = partial.expect("3 axes");
        p.mapv_inplace(|v| 0.5 * v);
        p
    })
}

/// Electron-coordinate gradient of τ on the grid: `∂_α τ(r_g)` for each axis.
///
/// ```text
///   ∂_α τ = ½ Σ_b Σ_{μν} D_μν [∂²_{αb} χ_μ ∂_b χ_ν + ∂_b χ_μ ∂²_{αb} χ_ν]
///         = Σ_b Σ_μ ∂²_{αb} χ_μ · (D ∂_b χ)_μ
/// ```
///
/// (Same μ↔ν doubling as [`mgga_tau_partials`], hence no residual ½.) Needed by
/// the grid-response "home-translation" correction, which differentiates the
/// integrand with respect to the grid point itself.
fn tau_spatial_grad(
    mdchi: &Array3<f64>,
    ddchi: &ndarray::Array4<f64>,
    par: bool,
) -> [ndarray::Array1<f64>; 3] {
    std::array::from_fn(|axis| {
        let ddchi_a = ddchi.index_axis(Axis(0), axis);
        let mut acc: Option<ndarray::Array1<f64>> = None;
        for b in 0..3 {
            let mdchi_b = mdchi.index_axis(Axis(0), b);
            let ddchi_ab = ddchi_a.index_axis(Axis(0), b);
            let term = col_dot_p(&ddchi_ab, &mdchi_b, par);
            acc = Some(match acc {
                None => term,
                Some(a) => a + term,
            });
        }
        acc.expect("3 axes")
    })
}

/// `Mdχ[b, μ, g] = Σ_ν D_μν ∂_b χ_ν(r_g)` — one GEMM per Cartesian direction.
fn build_mdchi(d: &Array2<f64>, dchi: &Array3<f64>) -> Array3<f64> {
    let (_, nbf, npts) = dchi.dim();
    let mut mdchi = Array3::<f64>::zeros((3, nbf, npts));
    for b in 0..3 {
        let slice = dchi.index_axis(Axis(0), b);
        let prod: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d.dot(&slice));
        mdchi.index_axis_mut(Axis(0), b).assign(&prod);
    }
    mdchi
}

/// Second spatial derivatives of a density on the grid,
/// `hess[α][b][g] = ∂²_{αb} ρ(r_g)`, from `m = D·χ` and `mdchi = D·∂χ`:
///
/// ```text
///   ∂²_{αb} ρ = 2 Σ_μ [ ∂_α χ_μ · (D ∂_b χ)_μ + (D χ)_μ · ∂²_{αb} χ_μ ]
/// ```
///
/// (factor 2 from the μ↔ν symmetry of D). Each column is a μ-reduction that
/// fans out over grid points. Used by every grid-response home term: the
/// σ = |∇ρ|² piece needs `∂_α σ = 2 Σ_b ∂_b ρ · ∂²_{αb} ρ`. For one UKS spin
/// pass that spin's `D_σ·χ` and `D_σ·∂χ`.
fn density_hessian_cols(
    m: &Array2<f64>,
    mdchi: &Array3<f64>,
    dchi: &Array3<f64>,
    ddchi: &ndarray::Array4<f64>,
) -> [[ndarray::Array1<f64>; 3]; 3] {
    std::array::from_fn(|axis| {
        let dchi_axis = dchi.index_axis(Axis(0), axis);
        let ddchi_a = ddchi.index_axis(Axis(0), axis);
        std::array::from_fn(|b| {
            let mdchi_b = mdchi.index_axis(Axis(0), b);
            let ddchi_ab = ddchi_a.index_axis(Axis(0), b);
            let mut hb = col_dot(&dchi_axis, &mdchi_b);
            hb += &col_dot(&m.view(), &ddchi_ab);
            hb.mapv_inplace(|v| 2.0 * v);
            hb
        })
    })
}

/// The grid-weight response `grad[B, α] += Σ_g weight1[g_off + g][B][α] · f(g)`
/// over the `npts` points of one batch, where `f(g) = ∂E/∂w_g` (ε·ρ for a
/// semilocal functional, ρ(β + f) for VV10).
///
/// `weight1` is indexed by the ABSOLUTE grid index, so a batch offsets into it
/// by `g_off`. Its rows sum to zero over atoms for every point
/// (`build_atomic_grid_with_response`), so this term never moves the net force.
fn add_weight_response(
    grad: &mut Array2<f64>,
    weight1: &[Vec<[f64; 3]>],
    g_off: usize,
    npts: usize,
    f: impl Fn(usize) -> f64,
) {
    let natoms = grad.nrows();
    for g in 0..npts {
        let fg = f(g);
        let w1 = &weight1[g_off + g];
        for b in 0..natoms {
            grad[(b, 0)] += w1[b][0] * fg;
            grad[(b, 1)] += w1[b][1] * fg;
            grad[(b, 2)] += w1[b][2] * fg;
        }
    }
}

/// The GGA-form home term of the grid response: every point rides its home
/// atom, so the integrand moves under it,
///
/// ```text
///   grad[home(g), α] += w_g · [ v_ρ · ∂_α ρ + v_σ · ∂_α σ ],
///   ∂_α σ = 2 Σ_b ∂_b ρ · ∂²_{αb} ρ,
/// ```
///
/// over the points `keep(g)` accepts. `hess` is [`density_hessian_cols`].
/// Shared by the semilocal GGA gradient (libxc potentials) and the VV10
/// gradient (pair-sum potentials).
fn add_gga_home_response(
    grad: &mut Array2<f64>,
    grid: &[crate::grid::GridPoint],
    grad_rho: &Array2<f64>,
    hess: &[[ndarray::Array1<f64>; 3]; 3],
    vrho: &[f64],
    vsig: &[f64],
    keep: impl Fn(usize) -> bool,
) {
    for (gi, gp) in grid.iter().enumerate() {
        if !keep(gi) {
            continue;
        }
        let a = gp.home_atom;
        let w = gp.weight;
        let vr = vrho[gi];
        let vs = vsig[gi];
        for k in 0..3 {
            grad[(a, k)] += w * vr * grad_rho[(k, gi)];
        }
        for axis in 0..3 {
            let mut sum_b = 0.0_f64;
            for b in 0..3 {
                sum_b += grad_rho[(b, gi)] * hess[axis][b][gi];
            }
            grad[(a, axis)] += w * 2.0 * vs * sum_b;
        }
    }
}

/// Errors from the KS-DFT nuclear gradient path.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum KsGradError {
    /// A component functional's family is not handled by the selected
    /// gradient routine (e.g. a GGA passed to the LDA-only path).
    #[error("XC family {0:?} not supported in this gradient path")]
    UnsupportedFamily(FunctionalFamily),
    /// Resolving the functional through libxc failed.
    #[error("libxc resolver failed: {0}")]
    Libxc(LibxcError),
    /// Evaluating basis functions or their derivatives on the grid failed.
    #[error("AO eval failed: {0:?}")]
    AoEval(crate::ao_grid::GtoEvalError),
    /// The gradient's declared working set does not fit the memory budget.
    /// Carries the per-term breakdown from [`MemoryPlan::check`], so the
    /// message names which tensor blew up rather than only the total.
    #[error("{0}")]
    OverBudget(ferric_core::error::FerricError),
}

impl From<ferric_core::error::FerricError> for KsGradError {
    fn from(e: ferric_core::error::FerricError) -> Self {
        Self::OverBudget(e)
    }
}

/// Declare the full working set of a KS-DFT XC nuclear-gradient path.
///
/// # Why this exists
///
/// `ao_grid::check_ao_grid_budget(ValueGradHess, …)` correctly approves the 13
/// `(nbf, npts)` planes of χ + ∇χ + ∇∇χ that
/// `eval_basis_grad_hess_on_points` allocates — and then every function in this
/// module allocates *more*, after that check has already returned `Ok`. The
/// UKS meta-GGA path peaks around 24 planes against a gate that approved 13,
/// and there was no `check_alloc` anywhere in this file to catch the
/// difference. This plan is the missing gate: it is built and checked **before
/// the AO evaluation**, and it declares everything, not just the AO tensors.
///
/// # The plane census, by allocation site
///
/// Resident for the whole call:
///
/// | planes | what | site |
/// |---|---|---|
/// | `kind.planes()` | χ (+ ∇χ, + ∇∇χ) | `ao_grid::eval_basis_grad_hess_on_points` |
/// | 1 (×2 UKS) | `m` = `D·χ` | `let m = d.dot(&chi)` in every path |
/// | 3 (×2 UKS) | `mdchi` = `D·∂χ` | `build_mdchi`, and its open-coded twins |
///
/// Largest transient stage (these do not coexist — each is dropped before the
/// next allocates):
///
/// | planes | what | site |
/// |---|---|---|
/// | 3 | `mt`, `mdchi_b_scaled`, `m_scaled` | `gga_ao_partials` |
/// | 3 | `psi[0..3]` | `eval_tau_closed`, meta-GGA only |
/// | 2 | `pa`/`pb` per direction | the UKS `mdchi_a`/`mdchi_b` build loop |
/// | 1 (×2 UKS) | `phi` = `D·χ` | `eval_density_closed`/`_uks` |
///
/// so 3 covers all of them. The screened production path
/// (`screened::fused_xc_reductions`) builds the AO-derivative term and the
/// grid-coordinate response from one integrand with `O(nb)` row scratch and
/// no `(nact, nb)` temporary; its largest transient is the single `D·∂_bχ`
/// product plane of `d_dot_planes`, so for it the 3 is an upper bound. The
/// whole-grid `*_dense` / `_batched` references still allocate all 3, and they
/// share this plan, so the figure is kept.
///
/// # Where this is deliberately conservative
///
/// `xc_gradient_uks_from_density` builds one spin's `m`/`mdchi` at a time in
/// its AO-derivative phase (4 planes + 3 transient). Its Hessian phase holds
/// both spins' `m` but only one spin's `mdchi` at a time (`uks_gga_batch`
/// drops `mdchi_a` before allocating `mdchi_b`): 2 + 3 planes + 1 transient.
/// So its true peak is the AO-derivative phase, 13 + 7 = 20 planes, not the 24
/// declared here. That slack is worth not making the caller reason about which
/// phase it is in — but it is slack, not an unaccounted term, and it is stated
/// so nobody "fixes" it by shaving the real terms.
///
/// `natoms` is only used for the grid-response `weight1` term; pass
/// `with_grid_response = false` only for a plan that builds no `weight1`
/// (the per-point probe).
#[allow(clippy::too_many_arguments)]
fn xc_gradient_plan(
    label: &'static str,
    nbf: usize,
    npts: usize,
    grid_npts: usize,
    natoms: usize,
    kind: AoGridKind,
    is_uks: bool,
    with_grid_response: bool,
) -> MemoryPlan {
    let plane = nbf.saturating_mul(npts);
    // `from_global_pool`, not `resolve`: `resolve` hands this plan the WHOLE
    // ceiling no matter what else the process is already holding, which is
    // precisely the double-spend `memory::pool` exists to stop. A geometry
    // optimization runs this path with a DF 3-index tensor and an SCF grid
    // cache still resident from the energy step; against `resolve` every one
    // of them independently "fits" the same bytes. Against the pool, whichever
    // asks second sees only what the first left.
    //
    // With no pool installed this is exactly `MemoryPlan::resolve(None, label)`
    // — the trivial limit, pinned by
    // `mwe_gradient_pool_is_inert_without_a_pool.rs`.
    let mut plan = MemoryPlan::from_global_pool(None, label);

    // Already allocated by the time this runs (the grid is built first, since
    // it is what determines `npts`) — declared so the AO tensors are sized
    // against what is left, not against an empty budget.
    // Sized by `grid_npts` (the WHOLE grid), not by `npts` (which is one
    // batch on the batched paths): the grid and `weight1` are built before any
    // AO plane exists, are indexed by absolute grid index, and outlive every
    // batch — they are the one term batching cannot shrink.
    plan.reserve_sized(
        if with_grid_response {
            "grid + weight1 dw/dR (whole grid, already resident, not batchable)"
        } else {
            "grid points (whole grid, already resident, not batchable)"
        },
        grid_resident_bytes(grid_npts, natoms, with_grid_response),
        1,
        Lifetime::Resident,
        1,
    );

    plan.reserve(
        match kind {
            AoGridKind::ValueOnly => "chi",
            AoGridKind::ValueAndGrad => "chi + dchi",
            AoGridKind::ValueGradHess => "chi + dchi + ddchi",
            AoGridKind::Third => "third AO derivatives",
        },
        kind.planes().saturating_mul(plane),
        Lifetime::Resident,
    );

    // m = D·chi (1) and mdchi = D·dchi (3), per spin.
    let spins: usize = if is_uks { 2 } else { 1 };
    plan.reserve(
        if is_uks {
            "M = D_s·chi and Mdchi = D_s·dchi (both spins)"
        } else {
            "M = D·chi and Mdchi = D·dchi"
        },
        spins.saturating_mul(4).saturating_mul(plane),
        Lifetime::Resident,
    );

    // Largest transient stage — see the census above.
    plan.reserve(
        "AO-partial scratch (scale_cols / psi)",
        3usize.saturating_mul(plane),
        Lifetime::Transient,
    );

    // O(npts) companion vectors: the libxc in/out buffers, the pre-scaled
    // per-point coefficients, ρ/∇ρ/σ (and τ), the GGA weight columns, and the
    // `pts`/`weights` copies of the grid. Counted the same way as `ks.rs`'s
    // `batch_point_doubles` — negligible against a plane at production `nbf`,
    // but not at small-basis/large-grid shapes, where they would otherwise be
    // the whole unaccounted difference.
    plan.reserve(
        "per-grid-point work vectors",
        (if is_uks { 48usize } else { 24 }).saturating_mul(npts),
        Lifetime::Resident,
    );

    plan
}

/// Bytes the grid itself leaves resident for the whole call, batched or not.
///
/// This is the one term batching CANNOT shrink: `build_atomic_grid_with_response`
/// materializes `grid` and `weight1` before any AO plane exists, both are
/// indexed by absolute grid index by the weight-response scatter, and both
/// outlive every batch. Split out of [`xc_gradient_plan`] so the batched
/// sizing can subtract it once and then size the batch against what is
/// genuinely left.
fn grid_resident_bytes(npts: usize, natoms: usize, with_grid_response: bool) -> usize {
    if with_grid_response {
        grid_response_bytes(npts, natoms)
    } else {
        npts.saturating_mul(std::mem::size_of::<crate::grid::GridPoint>())
    }
}

/// `f64`s per grid point that one batch of the XC-gradient working set costs,
/// planes and O(npts) companion vectors together.
///
/// Derived from the SAME census [`xc_gradient_plan`] declares — deliberately,
/// so there is one table to keep honest rather than two that drift. Read it
/// off the plan rather than re-listing the terms: build the plan at
/// `npts = 1` with no grid term (the grid is not batchable, so it must not be
/// charged per point), and its peak IS the per-point cost.
///
/// `natoms` is irrelevant at `npts = 1` with `with_grid_response = false`, so
/// it is not a parameter: the weight1 term is exactly the piece being excluded.
fn grad_batch_point_elems(nbf: usize, kind: AoGridKind, is_uks: bool) -> usize {
    // `grid_npts = 0` zeroes the non-batchable grid term, so what is left IS
    // the per-point cost of one batch point.
    let plan = xc_gradient_plan("per-point probe", nbf, 1, 0, 0, kind, is_uks, false);
    let per_point_bytes = plan.peak_bytes();
    per_point_bytes.div_ceil(std::mem::size_of::<f64>())
}

/// The working budget the XC-gradient batch sizes itself against.
///
/// # Why this is the pool ledger and not live RSS
///
/// Batch boundaries fix which grid points land in which `row_dot` reduction,
/// and `row_dot` is a sum over g — so the batch width sets a floating-point
/// accumulation order, and therefore the gradient. `ks.rs` learned this the
/// expensive way on the SCF side: its width came from `available_budget_now`,
/// which subtracts this process's LIVE RSS, and the same terpinyl-cation input
/// gave -390.3794282913 and -390.3794337741 Ha on two runs of the same binary
/// (see `ks::grid_working_budget`). RSS is not even a configuration.
///
/// So: when a pool is installed, the figure is the pool's ledger —
/// `available_bytes()`, which is capacity minus what THIS job has reserved, a
/// deterministic function of which planes are held, capped by a SET budget
/// (explicit or environment). An auto-detected budget is a live
/// `MemAvailable` reading, and so is the capacity of the pool installed from
/// it: with no set budget the ceiling is [`NOMINAL_BUDGET_BYTES`] in a pool,
/// and the fixed [`UNBUDGETED_GRAD_CEILING_BYTES`] without one. A pool with
/// less than its ceiling left still narrows the batch, and the run says so
/// ([`running_grad_batch_size`]).
fn grad_working_budget() -> usize {
    grad_working_budget_from(
        ferric_core::memory::resolve_budget(None),
        ferric_core::memory::pool::global().map(|p| p.available_bytes()),
    )
}

/// The XC-gradient batch ceiling when neither a pool nor a set budget gives
/// one: a configuration constant. 256 MiB of planes is tens of thousands of
/// points per batch at production basis sizes, wide enough for the GEMMs, and
/// small enough to sit below the live budget on any machine that can run the
/// job, so the allocation gate (which still reads the live budget) does not
/// refuse a width this constant chose.
const UNBUDGETED_GRAD_CEILING_BYTES: usize = 256 << 20;

/// [`grad_working_budget`] for a resolved budget `res` and the pool's
/// available bytes (`None`: no pool).
fn grad_working_budget_from(
    res: ferric_core::memory::BudgetResolution,
    pool_available: Option<usize>,
) -> usize {
    match (pool_available, res.explicit_bytes()) {
        (Some(free), Some(set)) => free.min(set),
        (Some(free), None) => free.min(NOMINAL_BUDGET_BYTES),
        (None, Some(set)) => set,
        (None, None) => UNBUDGETED_GRAD_CEILING_BYTES,
    }
}

/// Resolve the batch width (grid points per batch) for a batched XC-gradient
/// path.
///
/// A pure function of `(nbf, npts, natoms, kind, is_uks, with_grid_response,
/// budget)` — NEVER of thread count, and never of live RSS (see
/// [`grad_working_budget`]). That matters for the same reason it matters in
/// `ks.rs`: the width sets which points share a `row_dot` reduction, hence the
/// accumulation order, hence the gradient's last few ulps.
///
/// Sizing: subtract the non-batchable grid/`weight1` term from the budget,
/// then fit as many points as the remainder holds, clamped to `[1, npts]`.
/// `fit_width`'s worker count is pinned to 1 because the batch loop is serial
/// across batches — only the work *inside* a batch fans out over rayon — so
/// there is never more than one batch's planes live, and admitting a thread
/// count here would make the gradient depend on it.
///
/// Returning `npts` means "one batch", which is the whole grid: the trivial
/// limit, and bit-identical to the pre-batching code (pinned by
/// `a_full_width_batch_is_bit_identical_to_the_unbatched_gradient`).
#[allow(clippy::too_many_arguments)]
fn resolve_grad_batch_size(
    nbf: usize,
    npts: usize,
    natoms: usize,
    kind: AoGridKind,
    is_uks: bool,
    with_grid_response: bool,
    budget: usize,
) -> usize {
    let grid_bytes = grid_resident_bytes(npts, natoms, with_grid_response);
    let left = budget.saturating_sub(grid_bytes);
    let plan = MemoryPlan::with_budget_bytes(left, "KS-DFT batched XC gradient");
    let width = plan.fit_width(grad_batch_point_elems(nbf, kind, is_uks), 1);
    width.min(npts.max(1)).max(1)
}

/// [`resolve_grad_batch_size`] for a whole-grid gradient about to run at the
/// width (Hessian-level AO planes, grid response on) against
/// [`grad_working_budget`]. A width that the pool made narrower than the
/// numeric budget's is recorded
/// ([`ferric_core::memory::choices::record_short`]); one collapsed to one point is reported
/// ([`ferric_core::memory::warn_width_collapsed`]).
fn running_grad_batch_size(nbf: usize, npts: usize, natoms: usize, is_uks: bool) -> usize {
    use ferric_core::memory::{choices, pool, resolve_numeric_budget};
    let budget = grad_working_budget();
    let at = |bytes: usize| {
        let kind = AoGridKind::ValueGradHess;
        resolve_grad_batch_size(nbf, npts, natoms, kind, is_uks, true, bytes)
    };
    let width = at(budget);
    if pool::global().is_some() {
        const SITE: &str = "xc-gradient-batch";
        let numeric = resolve_numeric_budget(None);
        let want = at(numeric.bytes);
        let chosen = format!("{width} of {npts} grid points per batch");
        if width < want {
            choices::record_short(SITE, chosen, numeric, &format!("batches of {want}"));
        } else {
            choices::record(SITE, chosen, numeric);
        }
    }
    if width == 1 && npts > 1 {
        ferric_core::memory::warn_width_collapsed(
            "KS-DFT XC-gradient grid batch",
            width,
            npts,
            budget,
            "one grid point per batch",
        );
    }
    width
}

/// The grid batch width the closed-shell GGA/meta-GGA XC gradient would pick
/// for this shape, against the budget the pool ledger currently reports.
///
/// Test hook. A test that cannot see WHICH width production chose cannot tell
/// a width pinned by the pool ledger from one drifting with resident memory,
/// and the width fixes the `row_dot` accumulation order — so it is load-bearing
/// for the gradient. (Its former SCF-energy twin, `KsXc::batch_pts_for_test`,
/// no longer reports a width: the SCF grid's batch boundaries are now fixed by
/// the grid alone, and that hook reports only the resident/recompute storage
/// mode, which cannot move the energy.) Returns `npts` when the whole grid
/// fits, i.e. "one batch".
#[doc(hidden)]
pub fn grad_batch_pts_for_test(nbf: usize, npts: usize, natoms: usize, is_uks: bool) -> usize {
    resolve_grad_batch_size(
        nbf,
        npts,
        natoms,
        AoGridKind::ValueGradHess,
        is_uks,
        true,
        grad_working_budget(),
    )
}

/// One contiguous slice of the grid, with the absolute offset the
/// weight-response scatter needs.
///
/// The weight-response term reads `weight1[g][atom][axis]` at the ABSOLUTE
/// grid index, so a batch cannot just be handed `&grid[g0..g1]` and forget
/// where it came from — `g0` travels with it.
struct GradBatch<'a> {
    /// Absolute index of this batch's first point in the full grid.
    g0: usize,
    /// This batch's grid points.
    grid: &'a [crate::grid::GridPoint],
}

/// Walk `grid` in contiguous `batch_pts`-sized ranges, ascending, calling
/// `f` once per batch and summing its `(natoms, 3)` contributions.
///
/// Batches are visited in ascending order and their contributions added to
/// `grad` one at a time, before the next batch runs — so the inter-batch
/// accumulation order is fixed by `batch_pts` alone, which
/// [`resolve_grad_batch_size`] makes a deterministic function of the shape and
/// the pool ledger.
///
/// The result is NOT expected to be bit-identical to the single-batch path at
/// widths below `npts`: `row_dot` reduces over grid points, so splitting the
/// range re-associates that sum. That is a floating-point reordering of the
/// same terms, not a different quantity — see
/// `batched_gradient_matches_the_unbatched_one_to_the_reassociation_floor`,
/// which measures the size of the reordering rather than assuming it is zero.
fn for_each_grad_batch<F>(
    grid: &[crate::grid::GridPoint],
    batch_pts: usize,
    natoms: usize,
    mut f: F,
) -> Result<Array2<f64>, KsGradError>
where
    F: FnMut(GradBatch<'_>) -> Result<Array2<f64>, KsGradError>,
{
    let npts = grid.len();
    let batch_pts = batch_pts.max(1);
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let mut g0 = 0usize;
    while g0 < npts {
        let g1 = (g0 + batch_pts).min(npts);
        let part = f(GradBatch {
            g0,
            grid: &grid[g0..g1],
        })?;
        grad += &part;
        g0 = g1;
    }
    Ok(grad)
}

impl From<LibxcError> for KsGradError {
    fn from(e: LibxcError) -> Self {
        Self::Libxc(e)
    }
}
impl From<crate::ao_grid::GtoEvalError> for KsGradError {
    fn from(e: crate::ao_grid::GtoEvalError) -> Self {
        Self::AoEval(e)
    }
}

impl From<KsGradError> for ferric_core::error::FerricError {
    fn from(e: KsGradError) -> Self {
        Self::General(e.to_string())
    }
}

/// AO → atom map from the `PreparedBasis` shell tables
/// ([`ferric_core::layout::expand_labels`]); the offsets must be the
/// contiguous prefix sums of `shell_dims`, as `PreparedBasis` lays them out.
fn ao_atom_map(
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Vec<usize> {
    debug_assert!(
        shell_dims
            .iter()
            .scan(0usize, |acc, &d| {
                let o = *acc;
                *acc += d;
                Some(o)
            })
            .zip(shell_offsets)
            .all(|(want, &got)| want == got),
        "shell offsets are not the prefix sums of the shell sizes"
    );
    ferric_core::layout::expand_labels(shell_to_atom, shell_dims)
}

/// Compute the closed-shell semilocal XC nuclear gradient.
///
/// LDA-family functionals only; GGA and meta-GGA gradients go through
/// [`xc_gradient_closed_gga_from_density`] and [`xc_gradient_closed_mgga_from_density`].
///
/// Arguments:
/// - `mol`: molecule (used for `natoms`)
/// - `d_total`: closed-shell total density matrix (= 2·D_α)
/// - `xc_name`: functional name (must be LDA-family)
/// - `dft_grid`: main grid spec
/// - `bf_to_atom_map`: precomputed AO→atom mapping (length nbf)
/// - `chi`: AO values on the grid, shape `(nbf, npts)`
/// - `dchi`: AO gradients on the grid, shape `(3, nbf, npts)`
///
/// Returns the XC contribution to the gradient as a `(natoms, 3)` array.
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_lda(
    mol: &Molecule,
    d_total: &Array2<f64>,
    xc_name: &str,
    bf_to_atom_map: &[usize],
    chi: &Array2<f64>,
    dchi: &Array3<f64>,
    grid_weights: &[f64],
) -> Result<Array2<f64>, KsGradError> {
    let xc: XcDef = xc_def_from_name(xc_name)?;
    // Ensure all component functionals are LDA family.
    for f in &xc.funcs {
        if !matches!(f.family(), FunctionalFamily::Lda) {
            return Err(KsGradError::UnsupportedFamily(f.family()));
        }
    }

    let (nbf, npts) = chi.dim();
    debug_assert_eq!(dchi.dim(), (3, nbf, npts));
    debug_assert_eq!(d_total.dim(), (nbf, nbf));
    debug_assert_eq!(grid_weights.len(), npts);
    debug_assert_eq!(bf_to_atom_map.len(), nbf);

    // Evaluate ρ and v_ρ on the grid (D_total → ρ via the closed-shell eval).
    let dens = eval_density_closed(d_total, chi, dchi);

    let rho_slice = dens.rho.as_slice().expect("rho is contiguous");

    // Accumulate v_ρ across all component functionals.
    let mut vrho_total = vec![0.0_f64; npts];
    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; npts];
        func.eval_lda_unpolarized(rho_slice, &mut exc, &mut vrho);
        for g in 0..npts {
            vrho_total[g] += w_i * vrho[g];
        }
    }

    // Build per-grid-point pre-scaled coefficient: t_g = w_g · v_ρ(r_g).
    let mut t = vec![0.0_f64; npts];
    for g in 0..npts {
        t[g] = grid_weights[g] * vrho_total[g];
    }

    // ∂E_xc/∂R_A,axis = -2 Σ_g t_g · M_μ(g) · ∂χ_μ/∂x_axis(g)  for μ ∈ A
    //
    // where:
    //   t_g     = w_g · v_ρ(r_g)
    //   M_μ(g)  = Σ_ν D_μν · χ_ν(r_g)
    //   dchi    = ∂χ/∂x (electron-position gradient; ∂χ/∂R_A = -∂χ/∂x for μ ∈ A)
    //
    // Derivation:
    //   ∂ρ/∂R_A,axis = -2 · Σ_{μ∈A, ν} D_μν · ∂_axis χ_μ · χ_ν
    //   ∂E_xc/∂R_A   = Σ_g w_g · v_ρ · ∂ρ/∂R_A
    //                = -2 · Σ_g w_g · v_ρ · Σ_{μ∈A, ν} D_μν · ∂_axis χ_μ · χ_ν
    //
    // M = D · χ as a matrix product (D is (nbf, nbf), χ is (nbf, npts)). FD-verified
    // against H2/STO-3G LDA — see tests/dft_gradient_lda.rs. Runs before the
    // rayon-gated row_dot contraction below starts. Opt-in BLAS raise via
    // FERRIC_BLAS_THREADS (default: the rayon pool size; 1 on a rayon worker).
    let m: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_total.dot(chi));

    let natoms = mol.atoms.len();
    let mut grad = Array2::<f64>::zeros((natoms, 3));

    // Pre-scale M by the per-point coefficient t once (fused, reused across the
    // three axes): mt[μ,g] = m[μ,g] · t[g]. Then each axis is a row-wise
    // contraction Σ_g mt[μ,g] · ∂_axis χ[μ,g].
    let mt = scale_cols(&m.view(), &ArrayView1::from(&t[..]));
    let partials: [ndarray::Array1<f64>; 3] =
        std::array::from_fn(|axis| row_dot(&mt.view(), &dchi.index_axis(Axis(0), axis)));
    scatter_partials(&partials, bf_to_atom_map, &mut grad);

    Ok(grad)
}

/// Convenience wrapper: build the molecular grid, evaluate AOs, then call
/// `xc_gradient_closed_lda`. Used by ferric-scf's KS gradient driver. Adds
/// the Becke partition-weight grid-response correction (P2.1, PySCF
/// convention) automatically.
// Eight args carry the molecule, density, XC choice, grid config, and the
// shell-decomposition arrays the caller already has; bundling them into a struct
// would only move the boilerplate to the call site.
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_lda_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    xc_gradient_screened_with(
        mol,
        bs,
        d_total,
        None,
        xc_name,
        XcGradPath::ClosedLda,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        GradScreenConfig::default(),
    )
}

/// The whole-grid (unbatched, unscreened) LDA gradient — the pre-screening
/// production path, kept as the reference the screened path is anchored to.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_lda_from_density_dense(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    let nbf = d_total.nrows();
    let (grid, weight1) = build_atomic_grid_with_response(mol, grid_cfg)?;
    // Gate the AO tensors (and everything allocated on top of them) against
    // what the grid + weight1 already left resident — see `xc_gradient_plan`.
    // The LDA path needs only χ + ∇χ, and never builds `mdchi`, but declaring
    // the shared shape keeps one census for the whole module.
    // `commit()`, not `check()`: `check()` only compares the projected peak
    // against a ceiling and then FORGETS, so two gradient paths (or a gradient
    // and the DF tensor an optimizer still holds) each see the same headroom.
    // `commit()` checks AND DEBITS, handing back an RAII guard.
    //
    // The guard is bound to a named local, NOT dropped as a temporary: the
    // bytes must stay debited for as long as chi/dchi/ddchi are resident, and
    // a `let _ = ...` (or a bare `;`) would credit them back immediately —
    // the exact defect the `_charge` field pattern exists to prevent. `_charge`
    // rather than `charge` because nothing reads it; dropping at end of scope
    // IS its only job.
    let _charge = xc_gradient_plan(
        "KS-DFT LDA XC gradient",
        nbf,
        // Not batched: this path's peak is 4 planes (LDA) or the VV10 pair sum
        // that needs the whole NLC grid resident anyway, so batch width ==
        // grid width and the two `npts` arguments coincide.
        grid.len(),
        grid.len(),
        mol.atoms.len(),
        crate::ao_grid::AoGridKind::ValueAndGrad,
        false,
        true,
    )
    .commit()?;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    let (chi, dchi) = crate::ao_grid::eval_basis_and_grad_on_points(mol, bs, &pts)?;
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();
    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);
    let mut grad = xc_gradient_closed_lda(mol, d_total, xc_name, &map, &chi, &dchi, &weights)?;

    // Grid-response correction (PySCF grids_response_cc convention). Two
    // pieces sum to translational invariance against the existing AO-derivative
    // term in `xc_gradient_closed_lda`:
    //
    //   (1) Weight response (all atoms B):
    //         Δgrad[B,α] += Σ_g weight1[g,B,α] · ε_xc(r_g) · ρ(r_g)
    //   (2) Grid-coord response (B = home(g) only):
    //         Δgrad[A,α] += Σ_{g: home=A} w_g · v_ρ(r_g) · ∂ρ/∂r^α(r_g)
    //
    // weight1 here already includes the home-translation ∇_r piece needed for
    // exact Σ_B weight1[g,B,α] = 0 (see build_atomic_grid_with_response).
    let xc: XcDef = xc_def_from_name(xc_name)?;
    let dens = eval_density_closed(d_total, &chi, &dchi);
    let rho_slice = dens.rho.as_slice().expect("rho is contiguous");
    let npts = rho_slice.len();
    let mut eps_total = vec![0.0_f64; npts];
    let mut vrho_total = vec![0.0_f64; npts];
    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; npts];
        func.eval_lda_unpolarized(rho_slice, &mut exc, &mut vrho);
        for g in 0..npts {
            eps_total[g] += w_i * exc[g];
            vrho_total[g] += w_i * vrho[g];
        }
    }
    // (1) weight response.
    add_weight_response(&mut grad, &weight1, 0, npts, |g| {
        eps_total[g] * rho_slice[g]
    });
    // (2) grid-coordinate response (home atom of each grid point).
    for (gi, gp) in grid.iter().enumerate() {
        let a = gp.home_atom;
        let w = gp.weight;
        let vr = vrho_total[gi];
        grad[(a, 0)] += w * vr * dens.grad[(0, gi)];
        grad[(a, 1)] += w * vr * dens.grad[(1, gi)];
        grad[(a, 2)] += w * vr * dens.grad[(2, gi)];
    }

    Ok(grad)
}

/// Low-level GGA-form AO-derivative gradient assembly from precomputed
/// per-grid-point potentials; the VV10 gradient's AO term (v_ρ, v_σ from the
/// VV10 pair sum).
///
/// Formula (closed shell, AO basis derivative only — the grid held fixed in
/// space):
/// ```text
///   ∂E/∂R_A,axis = -2 Σ_g · Σ_{μ∈A, ν} D_μν · [
///       w·v_ρ · ∂_axis χ_μ · χ_ν
///     + Σ_b w·2·v_σ·∇ρ_b · (∂_axis χ_μ · ∂_b χ_ν + ∂²_{axis,b} χ_μ · χ_ν)
///   ]
/// ```
/// where v_ρ and v_σ are the input potentials supplied per grid point, and
/// `m = D·χ`, `mdchi = D·∂χ` are supplied by the caller (who reuses them for
/// the grid-response terms).
#[allow(clippy::too_many_arguments)]
pub fn gga_gradient_from_potentials(
    natoms: usize,
    m: &Array2<f64>,
    mdchi: &Array3<f64>,
    dchi: &Array3<f64>,
    ddchi: &ndarray::Array4<f64>,
    grad_rho: &Array2<f64>, // shape (3, npts) — ∇ρ on the grid
    weights: &[f64],
    vrho: &[f64],
    vsig: &[f64],
    bf_to_atom_map: &[usize],
    rho_floor: f64,
    rho: &[f64],
) -> Array2<f64> {
    let (nbf, npts) = m.dim();
    debug_assert_eq!(mdchi.dim(), (3, nbf, npts));
    debug_assert_eq!(dchi.dim(), (3, nbf, npts));
    debug_assert_eq!(ddchi.dim(), (3, 3, nbf, npts));
    debug_assert_eq!(weights.len(), npts);
    debug_assert_eq!(vrho.len(), npts);
    debug_assert_eq!(vsig.len(), npts);
    debug_assert_eq!(rho.len(), npts);
    debug_assert_eq!(bf_to_atom_map.len(), nbf);

    // Precompute per-point pre-scaled coefficients (zero out low-ρ points).
    let mut t_rho = vec![0.0_f64; npts];
    let mut t_sig = vec![0.0_f64; npts];
    for g in 0..npts {
        if rho[g] > rho_floor {
            t_rho[g] = weights[g] * vrho[g];
            t_sig[g] = weights[g] * 2.0 * vsig[g];
        }
    }

    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let c = gga_weight_columns(&t_sig, grad_rho);
    let partials = gga_ao_partials(m, mdchi, dchi, ddchi, &c, &t_rho, true);
    scatter_partials(&partials, bf_to_atom_map, &mut grad);
    grad
}

/// Density floor of the VV10 gradient's AO and home terms. The pair sum
/// already zeroes v_ρ, v_σ, ∂E/∂W and ∂f/∂r below its own `ρ < 1e-8` skip,
/// so this floor only drops points that contribute nothing.
const VV10_GRAD_RHO_FLOOR: f64 = 1e-10;

/// VV10 nuclear gradient (closed shell, or the total density of an open
/// shell): the exact derivative of the moving-grid VV10 energy at fixed D.
///
/// The NLC grid rides the nuclei, so `dE_nl/dR = G^AO + G^home + G^ker +
/// G^wt` (`book/src/14-derivatives/03-xc-gradient.md#xc-gradient-vv10`):
///
/// - `G^AO`: the AOs move under fixed points
///   ([`gga_gradient_from_potentials`] with the VV10 v_ρ, v_σ);
/// - `G^home`: each point rides its home atom, so ρ and σ under it change by
///   their spatial gradients (the semilocal home term, same helper);
/// - `G^ker`: a point riding C moves relative to every partner, which changes
///   the pair kernel, `Σ_{i: home(i)=C} W_i ρ_i ∂f_i/∂r_i`;
/// - `G^wt`: the Becke weights move, `Σ_i ρ_i (β + f_i) ∂W_i/∂R_C` with the
///   same `weight1` derivative as the semilocal grid response.
///
/// The NLC grid is rebuilt from the configuration the SCF used (it is not
/// stored on the result). The forces sum to zero to rounding.
#[allow(clippy::too_many_arguments)]
pub fn vv10_gradient_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    params: &crate::libxc::Vv10Params,
    nlc_grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    let nbf = d_total.nrows();
    let natoms = mol.atoms.len();
    // The same points (honouring `prune` and `weight_cut`) as the
    // `build_atomic_grid_pruned` grid the SCF's VV10 energy used, plus the
    // Becke weight derivative `weight1`.
    let (grid, weight1) = build_atomic_grid_with_response(mol, nlc_grid_cfg)?;
    // Held for the life of the AO tensors — see the LDA path for why this is
    // a bound local and not a temporary.
    let _charge = xc_gradient_plan(
        "VV10 nonlocal gradient",
        nbf,
        // NOT batched, and cannot be: VV10 is an O(npts²) pair sum over the
        // NLC grid (see `vv10.rs`), so the whole grid has to be resident at
        // once no matter how the AO planes are evaluated. Batch width == grid
        // width, hence the two `npts` arguments coincide.
        grid.len(),
        grid.len(),
        natoms,
        crate::ao_grid::AoGridKind::ValueGradHess,
        false,
        true,
    )
    .commit()?;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    // KNOWN, PRE-EXISTING, and deliberately left alone here: this is the
    // CHECKED evaluator, whose `check_ao_grid_budget` debits the pool for the
    // same 13 AO planes the plan above already declares — so this path (and
    // the LDA one) is charged ~2x for its AO tensors while they are resident.
    // The batched GGA/meta-GGA/UKS paths dropped that double charge by moving
    // to `_unchecked`, which is what took benzene/cc-pVDZ from 3.033 GB of
    // ample-pool demand to 1.860 GB. Doing the same here is a safe follow-up,
    // but it is an ACCOUNTING fix with no batching component, so it is not
    // folded into the batching change: it would make the two effects
    // impossible to attribute separately in the peak table.
    let (chi, dchi, ddchi) = crate::ao_grid::eval_basis_grad_hess_on_points(mol, bs, &pts)?;

    // Density on the NLC grid.
    let dens = crate::density_on_grid::eval_density_closed(d_total, &chi, &dchi);

    // VV10 potentials, ∂E/∂W and ∂f/∂r from the pair sums.
    let vv = crate::vv10::compute_vv10_gradient_pieces(&grid, &dens, params);

    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);
    // G^AO + G^home: the AOs move under the points, the points ride their atoms.
    let mut grad = vv10_ao_and_home_terms(
        natoms, d_total, &grid, &map, &chi, &dchi, &ddchi, &dens, &vv,
    );
    // G^ker: the pair distance to every partner changes.
    add_vv10_kernel_term(&mut grad, &grid, &dens, &vv.df_dr);
    // G^wt: the Becke weights move.
    add_weight_response(&mut grad, &weight1, 0, grid.len(), |g| vv.de_dw[g]);
    Ok(grad)
}

/// `G^AO + G^home` of the VV10 gradient: the AOs move under fixed points
/// ([`gga_gradient_from_potentials`]), then ρ and σ change under a point
/// that rides its home atom ([`add_gga_home_response`]), both with the VV10
/// v_ρ, v_σ.
#[allow(clippy::too_many_arguments)]
fn vv10_ao_and_home_terms(
    natoms: usize,
    d_total: &Array2<f64>,
    grid: &[crate::grid::GridPoint],
    map: &[usize],
    chi: &Array2<f64>,
    dchi: &Array3<f64>,
    ddchi: &ndarray::Array4<f64>,
    dens: &crate::density_on_grid::DensityGrid,
    vv: &crate::vv10::Vv10GradPieces,
) -> Array2<f64> {
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();
    let rho: Vec<f64> = dens.rho.iter().copied().collect();
    let m: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_total.dot(chi));
    let mdchi = build_mdchi(d_total, dchi);
    let mut grad = gga_gradient_from_potentials(
        natoms,
        &m,
        &mdchi,
        dchi,
        ddchi,
        &dens.grad,
        &weights,
        &vv.vrho,
        &vv.vsig,
        map,
        VV10_GRAD_RHO_FLOOR,
        &rho,
    );
    let hess = density_hessian_cols(&m, &mdchi, dchi, ddchi);
    add_gga_home_response(
        &mut grad,
        grid,
        &dens.grad,
        &hess,
        &vv.vrho,
        &vv.vsig,
        |g| rho[g] > VV10_GRAD_RHO_FLOOR,
    );
    grad
}

/// `G^ker` of the VV10 gradient: `grad[home(i)] += W_i ρ_i ∂f_i/∂r_i`.
/// Partners on the same atom as `i` move rigidly with it; their terms cancel
/// in the sum over that atom's points.
fn add_vv10_kernel_term(
    grad: &mut Array2<f64>,
    grid: &[crate::grid::GridPoint],
    dens: &crate::density_on_grid::DensityGrid,
    df_dr: &Array2<f64>,
) {
    for (i, gp) in grid.iter().enumerate() {
        let wr = gp.weight * dens.rho[i];
        for k in 0..3 {
            grad[(gp.home_atom, k)] += wr * df_dr[(i, k)];
        }
    }
}

/// GGA gradient (closed shell). Requires AO Hessians; currently only supports
/// s and p shells. Caller is expected to validate the functional family.
///
/// Formula:
/// ```text
///   ∂E_xc/∂R_A,axis = -2 Σ_g · Σ_{μ∈A, ν} D_μν · [
///       w·v_ρ · ∂_axis χ_μ · χ_ν
///     + Σ_b w·2·v_σ·∇ρ_b · (∂_axis χ_μ · ∂_b χ_ν + ∂²_{axis,b} χ_μ · χ_ν)
///   ]
/// ```
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_gga_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    xc_gradient_screened_with(
        mol,
        bs,
        d_total,
        None,
        xc_name,
        XcGradPath::ClosedGga,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        GradScreenConfig::default(),
    )
}

/// The whole-grid GGA gradient (the pre-screening production path) with the
/// contiguous grid batch width forced — the reference the screened
/// [`xc_gradient_closed_gga_from_density`] is anchored to.
///
/// `batch_pts = None` sizes the width
/// [`resolve_grad_batch_size`] against the pool ledger. `Some(w)` pins it.
///
/// # Why this hook exists
///
/// The batch width sets which grid points share a `row_dot` reduction, hence
/// the floating-point accumulation order, hence the gradient's last ulps. A
/// test that cannot SET the width cannot separate "batching is exact at full
/// width" from "batching re-associates by this much at width w" — and those
/// are two different claims, one of which is an exactness anchor and the
/// other a measurement. Both are asserted in
/// `crates/ferric-scf/tests/ks_gradient_batching.rs`.
///
/// `Some(w)` with `w >= npts` is the trivial limit: exactly one batch, which
/// is the pre-batching code path, bit-identical.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_gga_from_density_batched(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
    batch_pts_override: Option<usize>,
) -> Result<Array2<f64>, KsGradError> {
    let xc: XcDef = xc_def_from_name(xc_name)?;
    // Accept all families: caller handles the exact-exchange piece (via
    // ks_gradient_closed's K-gradient calls); the semilocal piece is what
    // we compute here, which works the same way for plain GGA, hybrid GGA,
    // and range-separated GGA. (VV10 nonlocal piece is NOT computed here.)
    // LDA family also accepted — falls back to vsigma=0.

    let nbf = d_total.nrows();
    let t_ = ferric_core::timing::Stage::start("xcg:grid+weight1");
    let (grid, weight1) = build_atomic_grid_with_response(mol, grid_cfg)?;
    t_.end();
    let natoms = mol.atoms.len();
    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);

    // Size the batch BEFORE charging anything: `grad_working_budget` reads the
    // pool ledger, and the whole point is to charge only one batch's planes
    // rather than the whole grid's. See `resolve_grad_batch_size`.
    let batch_pts = batch_pts_override
        .map(|w| w.max(1))
        .unwrap_or_else(|| running_grad_batch_size(nbf, grid.len(), natoms, false));

    // Gate the resident working set — the non-batchable grid/weight1 plus ONE
    // batch's 13 AO planes and the m/mdchi planes allocated on top of them.
    // Held for the life of the loop: each batch's tensors are freed at the end
    // of its iteration, so one batch's charge covers every batch.
    let _charge = xc_gradient_plan(
        "KS-DFT GGA XC gradient",
        nbf,
        batch_pts,
        grid.len(),
        natoms,
        crate::ao_grid::AoGridKind::ValueGradHess,
        false,
        true,
    )
    .commit()?;

    let shells = crate::ao_grid::collect_shells(mol, bs)?;

    for_each_grad_batch(&grid, batch_pts, natoms, |batch| {
        gga_closed_batch(&xc, d_total, &map, natoms, nbf, &shells, &weight1, batch)
    })
}

/// One batch of [`xc_gradient_closed_gga_from_density`].
///
/// Evaluates χ/∇χ/∇∇χ for this batch's points ONLY, and returns this batch's
/// `(natoms, 3)` contribution. Everything below is point-local or a reduction
/// over this batch's points, so the whole-grid version is the `batch_pts =
/// npts` special case of this function — which is what the exactness anchor
/// asserts.
#[allow(clippy::too_many_arguments)]
fn gga_closed_batch(
    xc: &XcDef,
    d_total: &Array2<f64>,
    map: &[usize],
    natoms: usize,
    nbf: usize,
    shells: &[ferric_integrals::ao_grid::LocatedShell<'_>],
    weight1: &[Vec<[f64; 3]>],
    batch: GradBatch<'_>,
) -> Result<Array2<f64>, KsGradError> {
    let grid = batch.grid;
    let g_off = batch.g0;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    // `_unchecked`: the caller already resolved the budget ONCE and sized
    // `batch_pts` against it, then COMMITTED that charge. Re-resolving here
    // would read a ceiling that has moved since, which protects nothing — the
    // same argument `ks.rs`'s batched V_xc makes for its own `_unchecked` call.
    let t_ = ferric_core::timing::Stage::start("xcg:ao-eval(hess)");
    let (chi, dchi, ddchi) =
        crate::ao_grid::eval_basis_grad_hess_on_points_unchecked(shells, nbf, &pts)?;
    t_.end();
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();

    let npts = chi.ncols();
    debug_assert_eq!(dchi.dim(), (3, nbf, npts));
    debug_assert_eq!(ddchi.dim(), (3, 3, nbf, npts));

    // Evaluate ρ, ∇ρ, σ, then v_ρ and v_σ per grid point.
    let t_ = ferric_core::timing::Stage::start("xcg:density");
    let dens = crate::density_on_grid::eval_density_closed(d_total, &chi, &dchi);
    t_.end();
    let t_ = ferric_core::timing::Stage::start("xcg:libxc");
    let rho_slice = dens.rho.as_slice().expect("rho is contiguous");
    let sigma_slice = dens.sigma.as_slice().expect("sigma is contiguous");

    // Accumulate ε_xc(r_g) along with v_ρ and v_σ for the grid-response piece.
    let mut eps_total = vec![0.0_f64; npts];
    let mut vrho_total = vec![0.0_f64; npts];
    let mut vsigma_total = vec![0.0_f64; npts];
    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; npts];
        match func.family() {
            FunctionalFamily::Lda => {
                func.eval_lda_unpolarized(rho_slice, &mut exc, &mut vrho);
            }
            _ => {
                let mut vsigma = vec![0.0_f64; npts];
                func.eval_gga_unpolarized(rho_slice, sigma_slice, &mut exc, &mut vrho, &mut vsigma);
                for g in 0..npts {
                    vsigma_total[g] += w_i * vsigma[g];
                }
            }
        }
        for g in 0..npts {
            eps_total[g] += w_i * exc[g];
            vrho_total[g] += w_i * vrho[g];
        }
    }

    t_.end();
    // Pre-scale per-point quantities for tight inner loops.
    //   t_rho[g]  = w_g · v_ρ
    //   t_sig[g]  = w_g · 2 · v_σ          (multiplied by ∇ρ at inner-loop time)
    let mut t_rho = vec![0.0_f64; npts];
    let mut t_sig = vec![0.0_f64; npts];
    let floor = crate::vxc::DensityFloor::for_xc(xc);
    for g in 0..npts {
        if crate::vxc::above_density_floor(dens.rho[g], floor) {
            t_rho[g] = weights[g] * vrho_total[g];
            t_sig[g] = weights[g] * 2.0 * vsigma_total[g];
        }
    }

    // Precompute Σ_ν D_μν · χ_ν (= M_μ) and Σ_ν D_μν · ∂_b χ_ν (= Mdχ[b, μ, g])
    // via matrix products. Both run before the rayon-gated ao-partial
    // reductions below start. Opt-in BLAS raise via FERRIC_BLAS_THREADS
    // (default: the rayon pool size; 1 on a rayon worker).
    let t_ = ferric_core::timing::Stage::start("xcg:gemm D.chi/D.dchi");
    let m: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_total.dot(&chi)); // (nbf, npts)
    let mut mdchi = ndarray::Array3::<f64>::zeros((3, nbf, npts));
    for b in 0..3 {
        let slice = dchi.index_axis(ndarray::Axis(0), b); // (nbf, npts)
        let prod: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_total.dot(&slice));
        mdchi.index_axis_mut(ndarray::Axis(0), b).assign(&prod);
    }
    t_.end();

    let mut grad = Array2::<f64>::zeros((natoms, 3));

    let t_ = ferric_core::timing::Stage::start("xcg:ao-partials");
    let c = gga_weight_columns(&t_sig, &dens.grad);
    let partials = gga_ao_partials(&m, &mdchi, &dchi, &ddchi, &c, &t_rho, true);
    scatter_partials(&partials, map, &mut grad);
    t_.end();
    let t_ = ferric_core::timing::Stage::start("xcg:weight-response");

    // ── Grid-response correction (P2.1, PySCF convention) ──
    //
    // (1) Weight response: Σ_g weight1[g, B, α] · ε_xc · ρ for every atom B.
    // (2) Grid-coord response for B = home(g):
    //       w_g · [v_ρ · ∂_α ρ + 2 v_σ · Σ_b ∇ρ_b · ∂²_{αb} ρ]
    //
    // For the GGA piece we need ∂²_{αb} ρ on the grid, derived from D, χ,
    // ∇χ, and the AO Hessian we already evaluated for the AO-gradient sum:
    //   ∂²_{αb} ρ = 2 Σ_μν D · [∂_α χ_μ · ∂_b χ_ν + χ_ν · ∂²_{αb} χ_μ]
    //             = 2 Σ_μ ∂_α χ_μ · (D · ∂_b χ)_μ
    //             + 2 Σ_μ m_μ · ∂²_{αb} χ_μ
    //
    // `weight1` is indexed by the ABSOLUTE grid index, so a batch offsets into
    // it by `g_off` — the one place batching has to remember where it came
    // from (see `GradBatch`).
    add_weight_response(&mut grad, weight1, g_off, npts, |g| {
        eps_total[g] * rho_slice[g]
    });
    t_.end();
    let t_ = ferric_core::timing::Stage::start("xcg:grid-coord-response");
    let hess_col = density_hessian_cols(&m, &mdchi, &dchi, &ddchi);
    add_gga_home_response(
        &mut grad,
        grid,
        &dens.grad,
        &hess_col,
        &vrho_total,
        &vsigma_total,
        |g| crate::vxc::above_density_floor(dens.rho[g], floor),
    );
    t_.end();

    Ok(grad)
}

/// Meta-GGA gradient (closed shell). SCAN / r2SCAN / TPSS — τ-dependent, no
/// density Laplacian (matching the SCF energy path, which passes a zero `lapl`
/// buffer and discards `vlapl`).
///
/// Extends [`xc_gradient_closed_gga_from_density`] with the two τ terms:
///
/// ```text
///   AO-derivative:   ∂E/∂R_{A,α} += −Σ_g w_g v_τ Σ_b Σ_{μ∈A} ∂²_{αb} χ_μ (D ∂_b χ)_μ
///   grid response:   ∂E/∂R_{A,α} += Σ_{g: home=A} w_g v_τ ∂_α τ(r_g)
/// ```
///
/// See `mgga_tau_partials` for the derivation of the first (including why the
/// ½ in τ's definition cancels against the μ↔ν doubling) and
/// `tau_spatial_grad` for the second.
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_mgga_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    xc_gradient_screened_with(
        mol,
        bs,
        d_total,
        None,
        xc_name,
        XcGradPath::ClosedMgga,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        GradScreenConfig::default(),
    )
}

/// The whole-grid meta-GGA gradient (the pre-screening production path), kept
/// as the reference the screened path is anchored to.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_closed_mgga_from_density_dense(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_total: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    let xc: XcDef = xc_def_from_name(xc_name)?;

    let nbf = d_total.nrows();
    let (grid, weight1) = build_atomic_grid_with_response(mol, grid_cfg)?;
    let natoms = mol.atoms.len();
    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);

    // Size the batch BEFORE charging anything — see `resolve_grad_batch_size`.
    let batch_pts = running_grad_batch_size(nbf, grid.len(), natoms, false);

    // Charge the non-batchable grid/weight1 plus ONE batch's planes. Each
    // batch's tensors are freed at the end of its iteration, so one batch's
    // charge covers the whole loop.
    let _charge = xc_gradient_plan(
        "KS-DFT meta-GGA XC gradient",
        nbf,
        batch_pts,
        grid.len(),
        natoms,
        crate::ao_grid::AoGridKind::ValueGradHess,
        false,
        true,
    )
    .commit()?;

    let shells = crate::ao_grid::collect_shells(mol, bs)?;

    for_each_grad_batch(&grid, batch_pts, natoms, |batch| {
        mgga_closed_batch(&xc, d_total, &map, natoms, nbf, &shells, &weight1, batch)
    })
}

/// One batch of [`xc_gradient_closed_mgga_from_density`].
///
/// Evaluates χ/∇χ/∇∇χ for this batch's points ONLY and returns this batch's
/// `(natoms, 3)` contribution. Every term below is point-local or a reduction
/// over this batch's points, so the whole-grid version is the
/// `batch_pts = npts` special case — which is what the exactness anchor
/// asserts.
#[allow(clippy::too_many_arguments)]
fn mgga_closed_batch(
    xc: &XcDef,
    d_total: &Array2<f64>,
    map: &[usize],
    natoms: usize,
    nbf: usize,
    shells: &[ferric_integrals::ao_grid::LocatedShell<'_>],
    weight1: &[Vec<[f64; 3]>],
    batch: GradBatch<'_>,
) -> Result<Array2<f64>, KsGradError> {
    let grid = batch.grid;
    let g_off = batch.g0;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    // `_unchecked`: the caller already resolved the budget ONCE, sized
    // `batch_pts` against it and COMMITTED that charge. Re-resolving here
    // would read a ceiling that has moved since — the same argument `ks.rs`'s
    // batched V_xc makes for its own `_unchecked` call.
    let (chi, dchi, ddchi) =
        crate::ao_grid::eval_basis_grad_hess_on_points_unchecked(shells, nbf, &pts)?;
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();

    let npts = chi.ncols();
    debug_assert_eq!(dchi.dim(), (3, nbf, npts));
    debug_assert_eq!(ddchi.dim(), (3, 3, nbf, npts));

    // ρ, ∇ρ, σ and τ on the grid. `eval_tau_closed` fed the TOTAL D returns the
    // total τ, which is the unpolarized libxc convention (τ = τ_α + τ_β) — the
    // same call the SCF energy path makes.
    let dens = eval_density_closed(d_total, &chi, &dchi);
    let tau = eval_tau_closed(d_total, &dchi);
    let rho_slice = dens.rho.as_slice().expect("rho is contiguous");
    let sigma_slice = dens.sigma.as_slice().expect("sigma is contiguous");
    let tau_slice = tau.as_slice().expect("tau is contiguous");

    let mut eps_total = vec![0.0_f64; npts];
    let mut vrho_total = vec![0.0_f64; npts];
    let mut vsigma_total = vec![0.0_f64; npts];
    let mut vtau_total = vec![0.0_f64; npts];
    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; npts];
        match func.family() {
            FunctionalFamily::Lda => {
                func.eval_lda_unpolarized(rho_slice, &mut exc, &mut vrho);
            }
            FunctionalFamily::MetaGga => {
                let mut vsigma = vec![0.0_f64; npts];
                let mut vtau = vec![0.0_f64; npts];
                func.eval_mgga_unpolarized(
                    rho_slice,
                    sigma_slice,
                    tau_slice,
                    &mut exc,
                    &mut vrho,
                    &mut vsigma,
                    &mut vtau,
                );
                for g in 0..npts {
                    vsigma_total[g] += w_i * vsigma[g];
                    vtau_total[g] += w_i * vtau[g];
                }
            }
            _ => {
                let mut vsigma = vec![0.0_f64; npts];
                func.eval_gga_unpolarized(rho_slice, sigma_slice, &mut exc, &mut vrho, &mut vsigma);
                for g in 0..npts {
                    vsigma_total[g] += w_i * vsigma[g];
                }
            }
        }
        for g in 0..npts {
            eps_total[g] += w_i * exc[g];
            vrho_total[g] += w_i * vrho[g];
        }
    }

    let floor = crate::vxc::DensityFloor::for_xc(xc);
    let mut t_rho = vec![0.0_f64; npts];
    let mut t_sig = vec![0.0_f64; npts];
    let mut t_tau = vec![0.0_f64; npts];
    for g in 0..npts {
        if crate::vxc::above_density_floor(dens.rho[g], floor) {
            t_rho[g] = weights[g] * vrho_total[g];
            t_sig[g] = weights[g] * 2.0 * vsigma_total[g];
            t_tau[g] = weights[g] * vtau_total[g];
        }
    }

    let m: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_total.dot(&chi));
    let mdchi = build_mdchi(d_total, &dchi);

    let mut grad = Array2::<f64>::zeros((natoms, 3));

    // ρ + σ AO-derivative terms (identical to the GGA path).
    let c = gga_weight_columns(&t_sig, &dens.grad);
    let partials = gga_ao_partials(&m, &mdchi, &dchi, &ddchi, &c, &t_rho, true);
    scatter_partials(&partials, map, &mut grad);
    // τ AO-derivative term.
    let tau_partials = mgga_tau_partials(&mdchi, &ddchi, &t_tau, true);
    scatter_partials(&tau_partials, map, &mut grad);

    // ── Grid-response correction (same convention as the GGA path) ──
    // (1) weight response.
    add_weight_response(&mut grad, weight1, g_off, npts, |g| {
        eps_total[g] * rho_slice[g]
    });
    // (2) home-translation of the integrand: ρ, σ and τ pieces.
    let hess_col = density_hessian_cols(&m, &mdchi, &dchi, &ddchi);
    let dtau = tau_spatial_grad(&mdchi, &ddchi, true);
    for (gi, gp) in grid.iter().enumerate() {
        if !crate::vxc::above_density_floor(dens.rho[gi], floor) {
            continue;
        }
        let a = gp.home_atom;
        let w = gp.weight;
        let vr = vrho_total[gi];
        let vs = vsigma_total[gi];
        let vt = vtau_total[gi];
        for k in 0..3 {
            grad[(a, k)] += w * vr * dens.grad[(k, gi)];
        }
        for axis in 0..3 {
            let mut sum_b = 0.0_f64;
            for b in 0..3 {
                sum_b += dens.grad[(b, gi)] * hess_col[axis][b][gi];
            }
            grad[(a, axis)] += w * 2.0 * vs * sum_b;
            grad[(a, axis)] += w * vt * dtau[axis][gi];
        }
    }

    Ok(grad)
}

/// Spin-polarized (UKS) analytic XC gradient.
///
/// Per-spin gradient. The AO-derivative term is
/// ```text
///   ∂E_xc/∂R_A,axis = -2 Σ_σ Σ_g Σ_{μ∈A, ν} D_σ_μν · [
///       w · v_ρσ · ∂_axis χ_μ · χ_ν
///     + Σ_b w · G^σ_b · (∂_axis χ_μ · ∂_b χ_ν + ∂²_{axis,b} χ_μ · χ_ν)
///   ]
/// ```
/// where
///   `G^α_b = 2 v_σαα · ∇ρ_α_b + v_σαβ · ∇ρ_β_b`
///   `G^β_b = 2 v_σββ · ∇ρ_β_b + v_σαβ · ∇ρ_α_b`
///
/// On top of it the grid response (PySCF `grid_response=True`) is applied: the
/// Becke-weight derivative term and the home-atom translation of each grid
/// point, as in the closed-shell gradient.
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_uks_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    xc_gradient_screened_with(
        mol,
        bs,
        d_a,
        Some(d_b),
        xc_name,
        XcGradPath::Uks,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        GradScreenConfig::default(),
    )
}

/// The whole-grid UKS gradient (the pre-screening production path), kept as
/// the reference the screened path is anchored to.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_uks_from_density_dense(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    let xc: XcDef = xc_def_from_name_nspin(xc_name, 2)?;

    let nbf = d_a.nrows();
    let (grid, weight1) = build_atomic_grid_with_response(mol, grid_cfg)?;
    let natoms = mol.atoms.len();
    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);

    // Size the batch BEFORE charging anything — see `resolve_grad_batch_size`.
    let batch_pts = running_grad_batch_size(nbf, grid.len(), natoms, true);

    // Charge the non-batchable grid/weight1 plus ONE batch's planes. Each
    // batch's tensors are freed at the end of its iteration, so one batch's
    // charge covers the whole loop.
    let _charge = xc_gradient_plan(
        "KS-DFT UKS GGA XC gradient",
        nbf,
        batch_pts,
        grid.len(),
        natoms,
        crate::ao_grid::AoGridKind::ValueGradHess,
        true,
        true,
    )
    .commit()?;

    let shells = crate::ao_grid::collect_shells(mol, bs)?;

    for_each_grad_batch(&grid, batch_pts, natoms, |batch| {
        uks_gga_batch(&xc, d_a, d_b, &map, natoms, nbf, &shells, &weight1, batch)
    })
}

/// One batch of [`xc_gradient_uks_from_density`].
///
/// Evaluates χ/∇χ/∇∇χ for this batch's points ONLY and returns this batch's
/// `(natoms, 3)` contribution. Every term below is point-local or a reduction
/// over this batch's points, so the whole-grid version is the
/// `batch_pts = npts` special case — which is what the exactness anchor
/// asserts.
#[allow(clippy::too_many_arguments)]
fn uks_gga_batch(
    xc: &XcDef,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    map: &[usize],
    natoms: usize,
    nbf: usize,
    shells: &[ferric_integrals::ao_grid::LocatedShell<'_>],
    weight1: &[Vec<[f64; 3]>],
    batch: GradBatch<'_>,
) -> Result<Array2<f64>, KsGradError> {
    let grid = batch.grid;
    let g_off = batch.g0;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    // `_unchecked`: the caller already resolved the budget ONCE, sized
    // `batch_pts` against it and COMMITTED that charge. Re-resolving here
    // would read a ceiling that has moved since — the same argument `ks.rs`'s
    // batched V_xc makes for its own `_unchecked` call.
    let (chi, dchi, ddchi) =
        crate::ao_grid::eval_basis_grad_hess_on_points_unchecked(shells, nbf, &pts)?;
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();
    let npts = chi.ncols();

    // Polarized densities.
    let dens = eval_density_uks(d_a, d_b, &chi, &dchi);

    // Build interleaved libxc input.
    let mut rho_in = vec![0.0_f64; 2 * npts];
    let mut sigma_in = vec![0.0_f64; 3 * npts];
    for g in 0..npts {
        rho_in[2 * g + 0] = dens.rho_a[g];
        rho_in[2 * g + 1] = dens.rho_b[g];
        sigma_in[3 * g + 0] = dens.sigma[(0, g)];
        sigma_in[3 * g + 1] = dens.sigma[(1, g)];
        sigma_in[3 * g + 2] = dens.sigma[(2, g)];
    }

    let mut eps_total = vec![0.0_f64; npts];
    let mut vrho_a = vec![0.0_f64; npts];
    let mut vrho_b = vec![0.0_f64; npts];
    let mut vsig_aa = vec![0.0_f64; npts];
    let mut vsig_ab = vec![0.0_f64; npts];
    let mut vsig_bb = vec![0.0_f64; npts];

    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; 2 * npts];
        match func.family() {
            FunctionalFamily::Lda => {
                func.eval_lda_polarized(&rho_in, &mut exc, &mut vrho);
            }
            _ => {
                let mut vsig = vec![0.0_f64; 3 * npts];
                func.eval_gga_polarized(&rho_in, &sigma_in, &mut exc, &mut vrho, &mut vsig);
                for g in 0..npts {
                    vsig_aa[g] += w_i * vsig[3 * g + 0];
                    vsig_ab[g] += w_i * vsig[3 * g + 1];
                    vsig_bb[g] += w_i * vsig[3 * g + 2];
                }
            }
        }
        for g in 0..npts {
            eps_total[g] += w_i * exc[g];
            vrho_a[g] += w_i * vrho[2 * g + 0];
            vrho_b[g] += w_i * vrho[2 * g + 1];
        }
    }

    let floor = crate::vxc::DensityFloor::for_xc(xc);
    let mut grad = Array2::<f64>::zeros((natoms, 3));

    // Inner kernel per spin σ.
    let add_spin_contribution = |d_sigma: &Array2<f64>,
                                 vrho_sigma: &[f64],
                                 vsig_same: &[f64],
                                 vsig_cross: &[f64],
                                 grad_same: &Array2<f64>,
                                 grad_cross: &Array2<f64>,
                                 rho_sigma: &ndarray::Array1<f64>,
                                 grad_out: &mut Array2<f64>| {
        let mut t_rho = vec![0.0_f64; npts];
        // c[b,g] = G^σ_b(g) = w_g · (2 v_σ(σσ) · ∇ρ_σ_b + v_σ(αβ) · ∇ρ_other_b).
        // (For UKS the weight w and the factor 2 are folded into c directly, so
        // the LDA weight t_rho carries no extra factor — matching the original.)
        let mut c = Array2::<f64>::zeros((3, npts));
        for g in 0..npts {
            if crate::vxc::above_density_floor(rho_sigma[g], floor) {
                t_rho[g] = weights[g] * vrho_sigma[g];
                let w = weights[g];
                for b in 0..3 {
                    c[(b, g)] = w
                        * (2.0 * vsig_same[g] * grad_same[(b, g)]
                            + vsig_cross[g] * grad_cross[(b, g)]);
                }
            }
        }
        // Both GEMMs run before the rayon-gated ao-partial reductions below
        // start; add_spin_contribution itself is called sequentially (twice),
        // never from inside rayon. Opt-in BLAS raise via FERRIC_BLAS_THREADS
        // (default: the rayon pool size; 1 on a rayon worker).
        let m: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || d_sigma.dot(&chi));
        let mut mdchi = ndarray::Array3::<f64>::zeros((3, nbf, npts));
        for b in 0..3 {
            let slice = dchi.index_axis(ndarray::Axis(0), b);
            let prod: Array2<f64> =
                with_blas_threads(opt_in_blas_threads(), || d_sigma.dot(&slice));
            mdchi.index_axis_mut(ndarray::Axis(0), b).assign(&prod);
        }
        let partials = gga_ao_partials(&m, &mdchi, &dchi, &ddchi, &c, &t_rho, true);
        scatter_partials(&partials, map, grad_out);
    };

    add_spin_contribution(
        d_a,
        &vrho_a,
        &vsig_aa,
        &vsig_ab,
        &dens.grad_a,
        &dens.grad_b,
        &dens.rho_a,
        &mut grad,
    );
    add_spin_contribution(
        d_b,
        &vrho_b,
        &vsig_bb,
        &vsig_ab,
        &dens.grad_b,
        &dens.grad_a,
        &dens.rho_b,
        &mut grad,
    );

    // ── Grid-response correction (P2.1, PySCF convention) ──
    //
    // (1) Weight response: Σ_g weight1[g, B, α] · ε_xc · ρ_tot for every atom B.
    //     ε_xc is the polarized exchange-correlation energy density (libxc-returned).
    //     ρ_tot = ρ_α + ρ_β.
    //
    // (2) Grid-coord response for B = home(g): the total derivative of the
    //     polarized integrand under r_g translation.
    //       ∂(ε_xc ρ)/∂r^α
    //         = v_{ρα} · ∂_α ρ_α + v_{ρβ} · ∂_α ρ_β
    //         + 2 v_{σαα} · Σ_b ∇ρ_α_b · ∂²_{αb} ρ_α
    //         + 2 v_{σββ} · Σ_b ∇ρ_β_b · ∂²_{αb} ρ_β
    //         + v_{σαβ} · Σ_b (∇ρ_α_b · ∂²_{αb} ρ_β + ∇ρ_β_b · ∂²_{αb} ρ_α)
    //
    // The mixed second derivative ∂²_{αb} ρ_σ is reconstructed from D_σ, χ,
    // ∇χ, and the AO Hessian (which the AO-derivative path already uses).
    //
    // Translational invariance is exact: Σ_b weight1[g,b,α] = 0 by
    // construction (lab-fixed ∂w/∂R sums to zero across atoms plus
    // the ∇_r piece reattributed to home), and the AO-derivative term
    // implements the lab-fixed-r path so the home-translation correction
    // exactly closes the chain rule.

    // Precompute per-spin (D · χ) and (D · ∂χ). Runs before the rayon-gated
    // hess_col reduction below starts. Opt-in BLAS raise via
    // FERRIC_BLAS_THREADS (default: the rayon pool size; 1 on a rayon worker).
    let (m_a, m_b): (Array2<f64>, Array2<f64>) =
        with_blas_threads(opt_in_blas_threads(), || (d_a.dot(&chi), d_b.dot(&chi)));

    // One spin's mdchi at a time: build mdchi_a, reduce it into hess_a and
    // drop it before mdchi_b is allocated. Neither is read after its
    // hess_cols call, so this halves the batch's mdchi peak (3 planes, not 6).
    // Each D_σ·∂χ product and each hess_cols reduction sees the same inputs as
    // before; only independent GEMMs are reordered, so the gradient should be
    // bit-identical (not yet verified by a test run).
    let mdchi_a = build_mdchi(d_a, &dchi);

    // ∂²_{αb} ρ_σ(r_g) = 2 Σ_μ [ ∂_α χ_μ · (D_σ ∂_b χ)_μ + (D_σ χ)_μ · ∂²_{αb} χ_μ ].
    // (Factor 2 from the μ↔ν symmetry of the per-spin density; see the original
    // derivation comment retained here.) Precompute the full per-spin, per-(axis,b)
    // column over the grid via a μ-reduction so the per-point scatter is cheap.
    let hess_cols = |m_s: &Array2<f64>, mdchi_s: &Array3<f64>| {
        density_hessian_cols(m_s, mdchi_s, &dchi, &ddchi)
    };
    let hess_a = hess_cols(&m_a, &mdchi_a);
    drop(mdchi_a);

    let mdchi_b = build_mdchi(d_b, &dchi);
    let hess_b = hess_cols(&m_b, &mdchi_b);

    // (1) weight response.
    add_weight_response(&mut grad, weight1, g_off, npts, |g| {
        eps_total[g] * (dens.rho_a[g] + dens.rho_b[g])
    });
    // (2) home-translation of the integrand.
    for (gi, gp) in grid.iter().enumerate() {
        if !crate::vxc::above_density_floor(dens.rho_a[gi] + dens.rho_b[gi], floor) {
            continue;
        }
        let a = gp.home_atom;
        let w = gp.weight;
        let vra = vrho_a[gi];
        let vrb = vrho_b[gi];
        let vsaa = vsig_aa[gi];
        let vsbb = vsig_bb[gi];
        let vsab = vsig_ab[gi];
        for axis in 0..3 {
            // ρ-derivative piece.
            let rho_piece = vra * dens.grad_a[(axis, gi)] + vrb * dens.grad_b[(axis, gi)];
            // σ-derivative piece.
            let mut sig_piece = 0.0_f64;
            for b in 0..3 {
                let gba = dens.grad_a[(b, gi)];
                let gbb = dens.grad_b[(b, gi)];
                let h_aa = hess_a[axis][b][gi];
                let h_bb = hess_b[axis][b][gi];
                sig_piece += 2.0 * vsaa * gba * h_aa
                    + 2.0 * vsbb * gbb * h_bb
                    + vsab * (gba * h_bb + gbb * h_aa);
            }
            grad[(a, axis)] += w * (rho_piece + sig_piece);
        }
    }

    Ok(grad)
}

/// Spin-polarized (UKS / ROKS) meta-GGA analytic XC gradient.
///
/// Extends [`xc_gradient_uks_from_density`] with the per-spin τ terms. Each spin
/// channel contributes independently — the polarized meta-GGA kernel returns a
/// separate `v_τσ`, and τ_σ depends only on `D_σ`, so there is no cross-spin τ
/// coupling to worry about (unlike σ, which carries the αβ cross term):
///
/// ```text
///   AO-derivative:  ∂E/∂R_{A,α} += −Σ_σ Σ_g w_g v_τσ Σ_b Σ_{μ∈A} ∂²_{αb} χ_μ (D_σ ∂_b χ)_μ
///   grid response:  ∂E/∂R_{A,α} += Σ_σ Σ_{g: home=A} w_g v_τσ ∂_α τ_σ(r_g)
/// ```
///
/// See `mgga_tau_partials` for the derivation (with D → D_σ, τ → τ_σ).
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_uks_mgga_from_density(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    xc_gradient_screened_with(
        mol,
        bs,
        d_a,
        Some(d_b),
        xc_name,
        XcGradPath::UksMgga,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        GradScreenConfig::default(),
    )
}

/// The whole-grid UKS meta-GGA gradient (the pre-screening production path),
/// kept as the reference the screened path is anchored to.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_uks_mgga_from_density_dense(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    xc_name: &str,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
) -> Result<Array2<f64>, KsGradError> {
    let xc: XcDef = xc_def_from_name_nspin(xc_name, 2)?;

    let nbf = d_a.nrows();
    let (grid, weight1) = build_atomic_grid_with_response(mol, grid_cfg)?;
    let natoms = mol.atoms.len();
    let map = ao_atom_map(shell_to_atom, shell_offsets, shell_dims);

    // Size the batch BEFORE charging anything — see `resolve_grad_batch_size`.
    let batch_pts = running_grad_batch_size(nbf, grid.len(), natoms, true);

    // Charge the non-batchable grid/weight1 plus ONE batch's planes. Each
    // batch's tensors are freed at the end of its iteration, so one batch's
    // charge covers the whole loop.
    let _charge = xc_gradient_plan(
        "KS-DFT UKS meta-GGA XC gradient",
        nbf,
        batch_pts,
        grid.len(),
        natoms,
        crate::ao_grid::AoGridKind::ValueGradHess,
        true,
        true,
    )
    .commit()?;

    let shells = crate::ao_grid::collect_shells(mol, bs)?;

    for_each_grad_batch(&grid, batch_pts, natoms, |batch| {
        uks_mgga_batch(&xc, d_a, d_b, &map, natoms, nbf, &shells, &weight1, batch)
    })
}

/// One batch of [`xc_gradient_uks_mgga_from_density`].
///
/// Evaluates χ/∇χ/∇∇χ for this batch's points ONLY and returns this batch's
/// `(natoms, 3)` contribution. Every term below is point-local or a reduction
/// over this batch's points, so the whole-grid version is the
/// `batch_pts = npts` special case — which is what the exactness anchor
/// asserts.
#[allow(clippy::too_many_arguments)]
fn uks_mgga_batch(
    xc: &XcDef,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    map: &[usize],
    natoms: usize,
    nbf: usize,
    shells: &[ferric_integrals::ao_grid::LocatedShell<'_>],
    weight1: &[Vec<[f64; 3]>],
    batch: GradBatch<'_>,
) -> Result<Array2<f64>, KsGradError> {
    let grid = batch.grid;
    let g_off = batch.g0;
    let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    // `_unchecked`: the caller already resolved the budget ONCE, sized
    // `batch_pts` against it and COMMITTED that charge. Re-resolving here
    // would read a ceiling that has moved since — the same argument `ks.rs`'s
    // batched V_xc makes for its own `_unchecked` call.
    let (chi, dchi, ddchi) =
        crate::ao_grid::eval_basis_grad_hess_on_points_unchecked(shells, nbf, &pts)?;
    let weights: Vec<f64> = grid.iter().map(|g| g.weight).collect();
    let npts = chi.ncols();

    let dens = eval_density_uks(d_a, d_b, &chi, &dchi);
    let (tau_a, tau_b) = crate::density_on_grid::eval_tau_uks(d_a, d_b, &dchi);

    // Interleaved libxc input (per-spin components adjacent per point).
    let mut rho_in = vec![0.0_f64; 2 * npts];
    let mut sigma_in = vec![0.0_f64; 3 * npts];
    let mut tau_in = vec![0.0_f64; 2 * npts];
    for g in 0..npts {
        rho_in[2 * g] = dens.rho_a[g];
        rho_in[2 * g + 1] = dens.rho_b[g];
        sigma_in[3 * g] = dens.sigma[(0, g)];
        sigma_in[3 * g + 1] = dens.sigma[(1, g)];
        sigma_in[3 * g + 2] = dens.sigma[(2, g)];
        tau_in[2 * g] = tau_a[g];
        tau_in[2 * g + 1] = tau_b[g];
    }

    let mut eps_total = vec![0.0_f64; npts];
    let mut vrho_a = vec![0.0_f64; npts];
    let mut vrho_b = vec![0.0_f64; npts];
    let mut vsig_aa = vec![0.0_f64; npts];
    let mut vsig_ab = vec![0.0_f64; npts];
    let mut vsig_bb = vec![0.0_f64; npts];
    let mut vtau_a = vec![0.0_f64; npts];
    let mut vtau_b = vec![0.0_f64; npts];

    for (i, func) in xc.funcs.iter().enumerate() {
        let w_i = xc.weights.as_ref().map_or(1.0, |ws| ws[i]);
        let mut exc = vec![0.0_f64; npts];
        let mut vrho = vec![0.0_f64; 2 * npts];
        match func.family() {
            FunctionalFamily::Lda => {
                func.eval_lda_polarized(&rho_in, &mut exc, &mut vrho);
            }
            FunctionalFamily::MetaGga => {
                let mut vsig = vec![0.0_f64; 3 * npts];
                let mut vtau = vec![0.0_f64; 2 * npts];
                func.eval_mgga_polarized(
                    &rho_in, &sigma_in, &tau_in, &mut exc, &mut vrho, &mut vsig, &mut vtau,
                );
                for g in 0..npts {
                    vsig_aa[g] += w_i * vsig[3 * g];
                    vsig_ab[g] += w_i * vsig[3 * g + 1];
                    vsig_bb[g] += w_i * vsig[3 * g + 2];
                    vtau_a[g] += w_i * vtau[2 * g];
                    vtau_b[g] += w_i * vtau[2 * g + 1];
                }
            }
            _ => {
                let mut vsig = vec![0.0_f64; 3 * npts];
                func.eval_gga_polarized(&rho_in, &sigma_in, &mut exc, &mut vrho, &mut vsig);
                for g in 0..npts {
                    vsig_aa[g] += w_i * vsig[3 * g];
                    vsig_ab[g] += w_i * vsig[3 * g + 1];
                    vsig_bb[g] += w_i * vsig[3 * g + 2];
                }
            }
        }
        for g in 0..npts {
            eps_total[g] += w_i * exc[g];
            vrho_a[g] += w_i * vrho[2 * g];
            vrho_b[g] += w_i * vrho[2 * g + 1];
        }
    }

    let floor = crate::vxc::DensityFloor::for_xc(xc);
    let mut grad = Array2::<f64>::zeros((natoms, 3));

    // Per-spin (D_σ χ) and (D_σ ∂_b χ), reused by both the AO-derivative sum and
    // the grid-response second-derivative columns below.
    let (m_a, m_b): (Array2<f64>, Array2<f64>) =
        with_blas_threads(opt_in_blas_threads(), || (d_a.dot(&chi), d_b.dot(&chi)));
    let mdchi_a = build_mdchi(d_a, &dchi);
    let mdchi_b = build_mdchi(d_b, &dchi);

    // ── AO-derivative term, per spin ──
    let add_spin = |m_s: &Array2<f64>,
                    mdchi_s: &Array3<f64>,
                    vrho_sigma: &[f64],
                    vsig_same: &[f64],
                    vsig_cross: &[f64],
                    vtau_sigma: &[f64],
                    grad_same: &Array2<f64>,
                    grad_cross: &Array2<f64>,
                    rho_sigma: &ndarray::Array1<f64>,
                    grad_out: &mut Array2<f64>| {
        let mut t_rho = vec![0.0_f64; npts];
        let mut t_tau = vec![0.0_f64; npts];
        let mut c = Array2::<f64>::zeros((3, npts));
        for g in 0..npts {
            if crate::vxc::above_density_floor(rho_sigma[g], floor) {
                let w = weights[g];
                t_rho[g] = w * vrho_sigma[g];
                t_tau[g] = w * vtau_sigma[g];
                for b in 0..3 {
                    c[(b, g)] = w
                        * (2.0 * vsig_same[g] * grad_same[(b, g)]
                            + vsig_cross[g] * grad_cross[(b, g)]);
                }
            }
        }
        let partials = gga_ao_partials(m_s, mdchi_s, &dchi, &ddchi, &c, &t_rho, true);
        scatter_partials(&partials, map, grad_out);
        let tau_partials = mgga_tau_partials(mdchi_s, &ddchi, &t_tau, true);
        scatter_partials(&tau_partials, map, grad_out);
    };

    add_spin(
        &m_a,
        &mdchi_a,
        &vrho_a,
        &vsig_aa,
        &vsig_ab,
        &vtau_a,
        &dens.grad_a,
        &dens.grad_b,
        &dens.rho_a,
        &mut grad,
    );
    add_spin(
        &m_b,
        &mdchi_b,
        &vrho_b,
        &vsig_bb,
        &vsig_ab,
        &vtau_b,
        &dens.grad_b,
        &dens.grad_a,
        &dens.rho_b,
        &mut grad,
    );

    // ── Grid-response correction ──
    // (1) weight response.
    add_weight_response(&mut grad, weight1, g_off, npts, |g| {
        eps_total[g] * (dens.rho_a[g] + dens.rho_b[g])
    });

    // ∂²_{αb} ρ_σ columns, and ∂_α τ_σ columns.
    let hess_cols = |m_s: &Array2<f64>, mdchi_s: &Array3<f64>| {
        density_hessian_cols(m_s, mdchi_s, &dchi, &ddchi)
    };
    let hess_a = hess_cols(&m_a, &mdchi_a);
    let hess_b = hess_cols(&m_b, &mdchi_b);
    let dtau_a = tau_spatial_grad(&mdchi_a, &ddchi, true);
    let dtau_b = tau_spatial_grad(&mdchi_b, &ddchi, true);

    // (2) home-translation of the integrand.
    for (gi, gp) in grid.iter().enumerate() {
        if !crate::vxc::above_density_floor(dens.rho_a[gi] + dens.rho_b[gi], floor) {
            continue;
        }
        let a = gp.home_atom;
        let w = gp.weight;
        let vra = vrho_a[gi];
        let vrb = vrho_b[gi];
        let vsaa = vsig_aa[gi];
        let vsbb = vsig_bb[gi];
        let vsab = vsig_ab[gi];
        let vta = vtau_a[gi];
        let vtb = vtau_b[gi];
        for axis in 0..3 {
            let rho_piece = vra * dens.grad_a[(axis, gi)] + vrb * dens.grad_b[(axis, gi)];
            let mut sig_piece = 0.0_f64;
            for b in 0..3 {
                let gba = dens.grad_a[(b, gi)];
                let gbb = dens.grad_b[(b, gi)];
                let h_aa = hess_a[axis][b][gi];
                let h_bb = hess_b[axis][b][gi];
                sig_piece += 2.0 * vsaa * gba * h_aa
                    + 2.0 * vsbb * gbb * h_bb
                    + vsab * (gba * h_bb + gbb * h_aa);
            }
            let tau_piece = vta * dtau_a[axis][gi] + vtb * dtau_b[axis][gi];
            grad[(a, axis)] += w * (rho_piece + sig_piece + tau_piece);
        }
    }

    Ok(grad)
}

/// Which XC-gradient formula a call evaluates — the dispatch
/// `ferric_scf::ks_gradient` makes on the functional family and spin.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XcGradPath {
    /// [`xc_gradient_closed_lda_from_density`] (LDA components only).
    ClosedLda,
    /// [`xc_gradient_closed_gga_from_density`].
    ClosedGga,
    /// [`xc_gradient_closed_mgga_from_density`].
    ClosedMgga,
    /// [`xc_gradient_uks_from_density`].
    Uks,
    /// [`xc_gradient_uks_mgga_from_density`].
    UksMgga,
}

/// Every production `xc_gradient_*_from_density` entry point, with the screen
/// (threshold, batch size) exposed. `d_b` is `Some` exactly for the open-shell
/// paths. Production passes [`GradScreenConfig::default`]; tests pin
/// `screen_thresh = 0.0` (every shell kept) for the exactness anchor.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn xc_gradient_screened_with(
    mol: &Molecule,
    bs: &ferric_core::basis::BasisSet,
    d_a: &Array2<f64>,
    d_b: Option<&Array2<f64>>,
    xc_name: &str,
    path: XcGradPath,
    grid_cfg: &AtomicGridConfig,
    shell_to_atom: &[usize],
    shell_offsets: &[usize],
    shell_dims: &[usize],
    cfg: GradScreenConfig,
) -> Result<Array2<f64>, KsGradError> {
    let open = |mgga: bool| -> Result<(XcDef, SpinDensity<'_>), KsGradError> {
        let d_b = d_b.expect("an open-shell XC gradient needs D_beta");
        Ok((
            xc_def_from_name_nspin(xc_name, 2)?,
            SpinDensity::Open(d_a, d_b, mgga),
        ))
    };
    let (label, (xc, dens)) = match path {
        XcGradPath::ClosedLda => {
            let xc = xc_def_from_name(xc_name)?;
            for f in &xc.funcs {
                if !matches!(f.family(), FunctionalFamily::Lda) {
                    return Err(KsGradError::UnsupportedFamily(f.family()));
                }
            }
            (
                "KS-DFT LDA XC gradient",
                (xc, SpinDensity::Closed(d_a, ClosedKind::Lda)),
            )
        }
        XcGradPath::ClosedGga => (
            "KS-DFT GGA XC gradient",
            (
                xc_def_from_name(xc_name)?,
                SpinDensity::Closed(d_a, ClosedKind::Gga),
            ),
        ),
        XcGradPath::ClosedMgga => (
            "KS-DFT meta-GGA XC gradient",
            (
                xc_def_from_name(xc_name)?,
                SpinDensity::Closed(d_a, ClosedKind::Mgga),
            ),
        ),
        XcGradPath::Uks => ("KS-DFT UKS GGA XC gradient", open(false)?),
        XcGradPath::UksMgga => ("KS-DFT UKS meta-GGA XC gradient", open(true)?),
    };
    screened_xc_gradient(
        label,
        mol,
        bs,
        dens,
        &xc,
        grid_cfg,
        shell_to_atom,
        shell_offsets,
        shell_dims,
        cfg,
    )
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    // FERRIC_MEM_BUDGET_GB is process-global; serialize every test that sets
    // it against the crate-wide lock (same convention as ks.rs / ao_grid.rs).
    use crate::TEST_BUDGET_ENV_LOCK as ENV_LOCK;
    const VAR: &str = ferric_core::memory::ENV_UNIFIED;

    /// A shape whose declared working set exceeds the budget must be refused
    /// **before** the AO Hessian is allocated, and the message must name the
    /// term that dominates — a bare total is what made the historical
    /// incidents slow to diagnose.
    #[test]
    fn the_gate_rejects_an_over_budget_shape_and_names_the_largest_term() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "1") }; // 1 GiB

        // 2000 basis functions on a 500k-point grid: the AO tensors alone are
        // 13 · 2000 · 500_000 · 8 = 104 TB. Nothing subtle about this one.
        let plan = xc_gradient_plan(
            "KS-DFT UKS meta-GGA XC gradient",
            2000,
            500_000,
            500_000,
            50,
            AoGridKind::ValueGradHess,
            true,
            true,
        );
        let err = plan.check().unwrap_err().to_string();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(VAR) };

        assert!(err.contains("KS-DFT UKS meta-GGA XC gradient"), "{err}");
        assert!(
            err.contains("chi + dchi + ddchi"),
            "breakdown must name the AO term: {err}"
        );
        // Largest contributor sorts first, so it is the first row of the table.
        let ao = err.find("chi + dchi + ddchi").expect("AO term present");
        let md = err.find("Mdchi").expect("m/mdchi term present");
        assert!(ao < md, "largest term must sort first:\n{err}");
    }

    /// An auto-detected budget (a live `MemAvailable` reading) never sizes
    /// the width: two very different readings, with or without a pool, give the
    /// same fixed ceiling. A
    /// set budget and the pool's ledger still do.
    #[test]
    fn an_unset_budget_never_sizes_the_gradient_width_from_live_memory() {
        use ferric_core::memory::{BudgetResolution, BudgetSource};
        let r = |bytes, source| BudgetResolution { bytes, source };
        let fixed = UNBUDGETED_GRAD_CEILING_BYTES;
        for source in [BudgetSource::AutoDetected, BudgetSource::Fallback] {
            assert_eq!(grad_working_budget_from(r(1 << 20, source), None), fixed);
            assert_eq!(grad_working_budget_from(r(1 << 40, source), None), fixed);
            let in_pool = |free| grad_working_budget_from(r(1 << 20, source), Some(free));
            assert_eq!(in_pool(5000), 5000);
            assert_eq!(in_pool(1 << 40), NOMINAL_BUDGET_BYTES);
            assert_eq!(in_pool(1 << 41), NOMINAL_BUDGET_BYTES);
        }
        assert_eq!(
            grad_working_budget_from(r(123, BudgetSource::Explicit), None),
            123
        );
        assert_eq!(
            grad_working_budget_from(r(123, BudgetSource::UnifiedEnv), Some(100)),
            100
        );
        assert_eq!(
            grad_working_budget_from(r(123, BudgetSource::UnifiedEnv), Some(900)),
            123
        );
    }

    /// A gradient whose budget forces one grid point per batch says so.
    #[test]
    fn a_gradient_width_collapsed_to_one_point_is_reported() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "0.000001") }; // ~1 KB: below one point's planes
        let width = running_grad_batch_size(200, 10_000, 3, false);
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(VAR) };
        assert_eq!(width, 1, "the fixture must force the collapse");
        assert!(ferric_core::memory::width_collapse_was_reported(
            "KS-DFT XC-gradient grid batch"
        ));
    }

    /// The UKS peak really is larger than the closed-shell one, and both are
    /// larger than the 13 planes `check_ao_grid_budget` approves on its own —
    /// which is the entire bug this gate closes.
    #[test]
    fn the_declared_peak_exceeds_what_check_ao_grid_budget_alone_approves() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "1024") }; // large, so check() is not the subject here

        let (nbf, npts, natoms) = (300usize, 200_000usize, 20usize);
        let plane_bytes = nbf * npts * 8;
        let ao_only = AoGridKind::ValueGradHess.planes() * plane_bytes;

        let closed = xc_gradient_plan(
            "closed",
            nbf,
            npts,
            npts,
            natoms,
            AoGridKind::ValueGradHess,
            false,
            true,
        );
        let uks = xc_gradient_plan(
            "uks",
            nbf,
            npts,
            npts,
            natoms,
            AoGridKind::ValueGradHess,
            true,
            true,
        );
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(VAR) };

        // Closed shell: 13 AO + 4 (m, mdchi) resident + 3 transient = 20 planes.
        assert!(
            closed.peak_bytes() >= ao_only + 7 * plane_bytes,
            "closed peak {} must exceed the AO-only gate {} by >= 7 planes",
            closed.peak_bytes(),
            ao_only,
        );
        // UKS: 13 + 8 + 3 = 24 planes.
        assert!(
            uks.peak_bytes() >= ao_only + 11 * plane_bytes,
            "UKS peak {} must exceed the AO-only gate {} by >= 11 planes",
            uks.peak_bytes(),
            ao_only,
        );
        assert!(
            uks.peak_bytes() > closed.peak_bytes(),
            "UKS holds two spins' m/mdchi"
        );
    }

    /// An over-estimating guard is also a bug: a budget that genuinely fits the
    /// declared peak must pass, and a real (small) molecular shape must not be
    /// refused under an ordinary budget.
    #[test]
    fn an_ample_budget_still_passes_the_gate() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "8") }; // 8 GiB — an unremarkable desktop budget

        // H2O-sized: nbf 25, a default 75x302 grid over 3 atoms ~ 68k points.
        for &(kind, uks) in &[
            (AoGridKind::ValueAndGrad, false),
            (AoGridKind::ValueGradHess, false),
            (AoGridKind::ValueGradHess, true),
        ] {
            let plan = xc_gradient_plan("t", 25, 68_000, 68_000, 3, kind, uks, true);
            assert!(
                plan.check().is_ok(),
                "a 25-function, 68k-point gradient must fit 8 GiB:\n{}",
                plan.report(),
            );
        }

        // And a mid-size one: 300 functions, 200k points, 20 atoms — 24 planes
        // is ~11.5 GB, so it must NOT fit 8 GiB, but must fit 32.
        let plan = xc_gradient_plan(
            "t",
            300,
            200_000,
            200_000,
            20,
            AoGridKind::ValueGradHess,
            true,
            true,
        );
        assert!(
            plan.check().is_err(),
            "24 planes of 300x200k does not fit 8 GiB"
        );
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "32") };
        let plan = xc_gradient_plan(
            "t",
            300,
            200_000,
            200_000,
            20,
            AoGridKind::ValueGradHess,
            true,
            true,
        );
        assert!(
            plan.check().is_ok(),
            "...but it does fit 32 GiB:\n{}",
            plan.report()
        );

        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(VAR) };
    }

    /// `weight1` scales as `npts × natoms`, and the gate must see that: the
    /// same grid on ten times the atoms must cost about ten times as much.
    #[test]
    fn the_weight1_term_scales_with_both_npts_and_natoms() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var(VAR, "1024") };
        let small = crate::grid::grid_response_plan(100_000, 5).peak_bytes();
        let many_atoms = crate::grid::grid_response_plan(100_000, 50).peak_bytes();
        let many_pts = crate::grid::grid_response_plan(1_000_000, 5).peak_bytes();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var(VAR) };

        assert!(many_atoms > 5 * small, "{many_atoms} vs {small}");
        assert!(many_pts > 9 * small, "{many_pts} vs {small}");
    }
}
