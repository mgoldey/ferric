//! Block Davidson for the Casida response problem.
//!
//! `(A+B)(X+Y) = Ω (X−Y)`, `(A−B)(X−Y) = Ω (X+Y)`, both `A ± B` symmetric and
//! `A − B` positive definite for a stable reference. One subspace `V` serves
//! both vectors. With `M± = Vᵀ (A±B) V`, the Galerkin conditions
//! `M+ u = Ω v`, `M− v = Ω u` give `M− M+ u = Ω² u`; with `L = M−^½` and
//! `u = L z`, that is the symmetric `L M+ L z = Ω² z`, the subspace image of
//! the dense `(A−B)^½ (A+B) (A−B)^½` problem. For unit `z`,
//! `u = Ω^{-½} L z` carries `(X+Y)·(X−Y) = 1`, the dense normalization.
//! Residuals `r+ = (A+B)(X+Y) − Ω (X−Y)` and `r− = (A−B)(X−Y) − Ω (X+Y)`;
//! the corrections solve the diagonal model `[[D, −Ω], [−Ω, D]] δ = −r`
//! per element with Olsen's projection, and both `δ+` and `δ−` join the
//! subspace.
//!
//! The reported residual is `√((‖r+‖² + ‖r−‖²)/2)`: the residual of the full
//! `[[A, B], [B, A]] [X; Y] = Ω [X; −Y]` problem in the `|X|² − |Y|² = 1`
//! normalization (`r_X = (r+ + r−)/2`, `r_Y = (r+ − r−)/2`).
//!
//! Targets are the lowest Ritz values above [`POSITIVE_ROOT`]. A negative `Ω²`
//! or an `A − B` that is not positive definite is an instability of the
//! reference, and an error.

use crate::basis::{apply, orthonormalize, start_vectors, Basis};
use crate::davidson::{ConvergedBy, NullDirection, Outcome, RitzPairs, Stall, Unconverged};
use crate::operator::{columns_to_vecs, MatrixOperator};
use crate::precond::PRECOND_FLOOR;
use crate::vecops::zip_apply;
use ferric_core::davidson::{
    guess_indices, guess_vectors, negative_omega_sq_error, resolve_space, DavidsonOutcome,
    DavidsonSettings, NEGATIVE_OMEGA_SQ, POSITIVE_ROOT,
};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier};
use ndarray::{s, Array1, Array2};

const WHO: &str = "Casida Davidson";

const NULL: NullDirection = NullDirection::Relative(1e-10);

/// The Ritz pairs of the projected problem, as subspace coefficients.
struct Ritz {
    omega: Vec<f64>,
    /// `u` (of `X+Y`), one column per root.
    sum: Array2<f64>,
    /// `v` (of `X−Y`).
    difference: Array2<f64>,
    /// `(A−B)^½ z` of the lowest eigenvectors, positive or not.
    lowest: Array2<f64>,
}

/// Eigenpairs of the symmetric part of `m`.
fn symmetric_eigh(m: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    eigh_dc(&(0.5 * (m + &m.t())), Uplo::Upper)
        .map_err(|e| FerricError::Lapack(format!("{WHO}: subspace diagonalization failed: {e}")))
}

/// The first `n_roots` positive roots of the projected problem and its lowest
/// `n_low` directions.
fn casida_ritz(
    plus: &Array2<f64>,
    minus: &Array2<f64>,
    n_roots: usize,
    n_low: usize,
) -> Result<Ritz, FerricError> {
    let (lambda, w) = symmetric_eigh(minus)?;
    if let Some(&bad) = lambda.iter().find(|&&l| l <= 0.0) {
        return Err(FerricError::General(format!(
            "TDDFT: (A-B) has a non-positive eigenvalue {bad:.6e} on the Davidson subspace \
             — RPA instability"
        )));
    }
    let mut scaled = w.clone();
    for (mut col, &l) in scaled.columns_mut().into_iter().zip(&lambda) {
        col *= l.sqrt();
    }
    let half = scaled.dot(&w.t());
    let (omega_sq, z) = symmetric_eigh(&half.dot(plus).dot(&half))?;
    // A negative subspace Ω² means Vᵀ(A+B)V, hence A+B, is indefinite.
    if let Some(&w2) = omega_sq.iter().find(|&&w| w < -NEGATIVE_OMEGA_SQ) {
        return Err(negative_omega_sq_error(w2));
    }
    let picks: Vec<usize> = (0..omega_sq.len())
        .filter(|&k| omega_sq[k] > POSITIVE_ROOT)
        .take(n_roots)
        .collect();
    let m = plus.nrows();
    let mut sum = Array2::zeros((m, picks.len()));
    let mut difference = Array2::zeros((m, picks.len()));
    let mut omega = Vec::with_capacity(picks.len());
    for (k, &j) in picks.iter().enumerate() {
        let om = omega_sq[j].sqrt();
        let u = half.dot(&z.column(j)) / om.sqrt();
        let v = plus.dot(&u) / om;
        sum.column_mut(k).assign(&u);
        difference.column_mut(k).assign(&v);
        omega.push(om);
    }
    Ok(Ritz {
        omega,
        sum,
        difference,
        lowest: half.dot(&z.slice(s![.., ..n_low.min(m)])),
    })
}

/// `K⁻¹ (a, b)` in place for the per-element model `K = [[D, −Ω], [−Ω, D]]`,
/// `|det|` floored at [`PRECOND_FLOOR`].
fn model_solve(a: &mut [f64], b: &mut [f64], omega: f64, diag: &[f64]) {
    for ((a, b), &d) in a.iter_mut().zip(b).zip(diag) {
        let det = d * d - omega * omega;
        let det = if det.abs() < PRECOND_FLOOR {
            PRECOND_FLOOR.copysign(det)
        } else {
            det
        };
        (*a, *b) = ((d * *a + omega * *b) / det, (omega * *a + d * *b) / det);
    }
}

/// Olsen's correction for the Casida model, in place of the residual
/// `(r+, r−)`: `δ = −K⁻¹ r + ε K⁻¹ q`, with `q = (X−Y, X+Y)` (the metric partner
/// of the current `(X+Y, X−Y)`, so `H z = Ω q` at convergence) and
/// `ε = qᵀ K⁻¹ r / qᵀ K⁻¹ q`, which makes `qᵀ δ = 0`. As for a symmetric operator
/// ([`Olsen`](crate::Olsen)), the plain `−K⁻¹ r` stalls on a root whose
/// eigenvector sits on a block of equal orbital differences equal to `Ω`.
/// `ε` is skipped when `qᵀ K⁻¹ q` is not finite or vanishes.
fn casida_correction(
    r: (&mut [f64], &mut [f64]),
    (sum, difference): (&[f64], &[f64]),
    omega: f64,
    diag: &[f64],
) {
    let (rp, rm) = r;
    model_solve(rp, rm, omega, diag);
    let (mut qp, mut qm) = (difference.to_vec(), sum.to_vec());
    model_solve(&mut qp, &mut qm, omega, diag);
    let along = |p: &[f64], m: &[f64]| LaneDot::dot(difference, p) + LaneDot::dot(sum, m);
    let den = along(&qp, &qm);
    let eps = along(rp, rm) / den;
    let eps = if den.is_finite() && den != 0.0 && eps.is_finite() {
        eps
    } else {
        0.0
    };
    zip_apply(rp, &qp, |r, q| *r = -*r + eps * q);
    zip_apply(rm, &qm, |r, q| *r = -*r + eps * q);
}

/// The lowest `n_roots` positive Casida roots of `apply_pm`, which maps the
/// columns of its argument to the columns of `((A+B) x, (A−B) x)`, started from
/// the lowest elements of `diag` (each start vector with a small dense part, so
/// the subspace reaches every symmetry block) and preconditioned by it. The
/// vectors are `X+Y` with `(X+Y)·(X−Y) = 1`.
///
/// Memory: `V`, `(A+B) V` and `(A−B) V` at `tier`,
/// [`workspace_columns`](ferric_core::davidson::workspace_columns) vectors
/// each, plus, in memory, up to six vectors per root.
///
/// # Errors
///
/// An instability (module docs); a failed or non-finite product; a failed
/// LAPACK call or scratch file; an empty problem. Not converging is an
/// [`Outcome`].
pub fn casida_roots<F>(
    apply_pm: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
    tier: Tier,
) -> Result<Outcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
{
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    if n_roots == 0 {
        return Err(FerricError::General(format!(
            "{WHO}: no root asked for, or an empty problem"
        )));
    }
    let guess = guess_indices(diag, n_roots);
    let max_space = resolve_space(settings, guess.len(), n_roots, dim);
    let diag = diag.as_standard_layout();
    let diag = diag.as_slice().expect("standard layout");
    let start = columns_to_vecs(&guess_vectors(dim, &guess));
    let opts = CasidaOptions {
        n_roots,
        conv_tol: settings.conv_tol,
        max_iter: settings.max_iter,
        max_space,
        tier,
    };
    // A restart may leave `max_space` vectors, and two corrections per root
    // still follow it.
    let limits = Limits {
        keep: max_space,
        capacity: max_space.saturating_add(2 * n_roots).min(dim),
    };
    Ok(iterate(apply_pm, diag, start, &opts, limits)?.outcome)
}

/// Settings of [`casida_roots_from`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasidaOptions {
    /// Positive roots wanted, between 1 and the dimension.
    pub n_roots: usize,
    /// Converged when every residual norm (module docs) is at or below this.
    pub conv_tol: f64,
    /// Rayleigh–Ritz steps at most (0 is read as 1).
    pub max_iter: usize,
    /// Vectors the subspace never exceeds, capped at the dimension. A solve
    /// needs room for the sums and differences of its roots and for new
    /// directions; below about four per root it can stall.
    pub max_space: usize,
    /// Where the subspace and its images live; the same bits either way.
    pub tier: Tier,
}

/// What [`casida_roots_from`] ended with.
#[derive(Debug, Clone)]
pub struct CasidaSolve {
    /// The roots, their vectors `X+Y`.
    pub outcome: Outcome,
    /// `X−Y` of each root in `outcome`, converged or not.
    pub differences: Vec<Vec<f64>>,
}

/// [`casida_roots`] from the span of `start` (any non-zero vectors, those that
/// do not fit the subspace left out) in a subspace that never exceeds
/// [`CasidaOptions::max_space`], returning `X−Y` as well. The roots are the
/// lowest the subspace reaches: a start inside an invariant subspace never
/// leaves it.
///
/// # Errors
///
/// As [`casida_roots`], and unusable start vectors.
pub fn casida_roots_from<F>(
    apply_pm: F,
    diag: &[f64],
    start: Vec<Vec<f64>>,
    opts: &CasidaOptions,
) -> Result<CasidaSolve, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
{
    let dim = diag.len();
    if opts.n_roots == 0 || opts.n_roots > dim {
        return Err(FerricError::General(format!(
            "{WHO}: {} roots asked for of a problem of {dim}",
            opts.n_roots
        )));
    }
    let capacity = opts.max_space.clamp(1, dim);
    let start = start_vectors(WHO, start, dim, capacity)?;
    let limits = Limits {
        // Room for one new direction per root.
        keep: capacity.saturating_sub(opts.n_roots).max(opts.n_roots),
        capacity,
    };
    let opts = CasidaOptions {
        max_space: capacity,
        ..*opts
    };
    iterate(apply_pm, diag, start, &opts, limits)
}

/// Sizes of the subspace of [`iterate`].
struct Limits {
    /// Vectors a restart leaves at most.
    keep: usize,
    /// Vectors held at most.
    capacity: usize,
}

/// The iteration from the orthonormal vectors `new`. A restart comes before
/// corrections that would take the subspace past `opts.max_space`.
fn iterate<F>(
    mut apply_pm: F,
    diag: &[f64],
    mut new: Vec<Vec<f64>>,
    opts: &CasidaOptions,
    limits: Limits,
) -> Result<CasidaSolve, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
{
    let (dim, n_roots, n_low) = (diag.len(), opts.n_roots, new.len());
    let mut basis = Basis::new(WHO, limits.capacity, dim, 2, opts.tier)?;
    let (mut iterations, mut products, mut restarts) = (0, 0, 0);
    loop {
        products += new.len();
        let mut second = None;
        let plus = apply(
            WHO,
            &mut MatrixOperator::new(|x: &Array2<f64>| {
                let (p, m) = apply_pm(x)?;
                second = Some(columns_to_vecs(&m));
                Ok(p)
            }),
            &new,
        )?;
        basis.extend(&new, &[plus, second.unwrap_or_default()])?;
        iterations += 1;

        let r = casida_ritz(basis.projected(0), basis.projected(1), n_roots, n_low)?;
        let found = r.omega.len();
        let sums = basis.combine(r.sum.view())?;
        let differences = basis.combine(r.difference.view())?;
        let mut rp = basis.combine_image(0, r.sum.view())?;
        let mut rm = basis.combine_image(1, r.difference.view())?;
        let mut residuals = Vec::with_capacity(found);
        let mut corrections = Vec::new();
        for (k, &omega) in r.omega.iter().enumerate() {
            let (sum, difference) = (&sums[k], &differences[k]);
            let (mut p, mut m) = (std::mem::take(&mut rp[k]), std::mem::take(&mut rm[k]));
            zip_apply(&mut p, difference, |r, x| *r -= omega * x);
            zip_apply(&mut m, sum, |r, x| *r -= omega * x);
            let size = (0.5 * (LaneDot::dot(&p, &p) + LaneDot::dot(&m, &m))).sqrt();
            residuals.push(size);
            // Written so that a NaN norm is not converged.
            if !(size <= opts.conv_tol) {
                casida_correction((&mut p, &mut m), (sum, difference), omega, diag);
                corrections.extend([p, m]);
            }
        }
        let pairs = RitzPairs {
            eigenvalues: r.omega,
            below_floor: Vec::new(),
            vectors: sums,
            residuals,
            iterations,
            products,
            restarts,
            extended: false,
        };
        if found == n_roots && corrections.is_empty() {
            return Ok(CasidaSolve {
                outcome: Outcome::Converged(pairs, ConvergedBy::Residual),
                differences,
            });
        }
        let stopped = |reason| {
            Ok(CasidaSolve {
                outcome: Outcome::Unconverged(Unconverged {
                    reason,
                    best: pairs,
                    conv_tol: opts.conv_tol,
                }),
                differences,
            })
        };
        if iterations >= opts.max_iter {
            return stopped(Stall::MaxIterations);
        }
        if basis.len() + corrections.len() > opts.max_space {
            // Onto span{X+Y, X−Y} of the targets plus the lowest directions,
            // as many as there were start vectors. The latter matter: neither
            // the products nor the preconditioner mix point-group irreps, so a
            // root whose Ritz value is not yet among the targets at a restart
            // (it sits above a faster-converging one) would otherwise lose its
            // irrep for good and be skipped while every returned root converges
            // (benzene/6-31G r2SCAN triplet, `validation_tddft_rsh.rs`, returned
            // the sixth root in place of the fifth).
            let kept: Vec<Vec<f64>> = [&r.sum, &r.difference, &r.lowest]
                .into_iter()
                .flat_map(columns_to_vecs)
                .collect();
            basis.collapse(&orthonormalize(None, kept, NULL, limits.keep)?)?;
            restarts += 1;
        }
        new = basis.orthonormalize(corrections, NULL, basis.room())?;
        if new.is_empty() {
            return stopped(if found < n_roots {
                Stall::TooFewRoots {
                    found,
                    wanted: n_roots,
                }
            } else {
                Stall::NoNewDirection {
                    space: basis.len(),
                    dim,
                }
            });
        }
    }
}

/// [`casida_roots`] in memory, for the response drivers: not converging is an
/// error.
///
/// # Errors
///
/// As [`casida_roots`], and an unconverged root.
pub fn davidson_casida<F>(
    apply_pm: F,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
) -> Result<DavidsonOutcome, FerricError>
where
    F: FnMut(&Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), FerricError>,
{
    Ok(
        casida_roots(apply_pm, diag, n_roots, settings, Tier::Memory)?
            .converged("Casida")?
            .into_response_outcome(diag.len()),
    )
}
