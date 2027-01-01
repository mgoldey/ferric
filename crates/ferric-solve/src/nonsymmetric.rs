//! Block Davidson for the lowest right eigenpairs of a real non-symmetric
//! operator (EOM-CCSD's similarity-transformed Hamiltonian).
//!
//! Rayleigh–Ritz on an orthonormal subspace `V`: `G = Vᵀ A V` is a general
//! real matrix, diagonalized by LAPACK `dgeev`. A target `(θ, y)` gives the
//! unit vector `x ∝ V y`, the residual `r = A x − θ x` and
//! [`Olsen`](crate::Olsen)'s correction. A full subspace is collapsed onto the
//! span of its lowest Ritz vectors, reusing their images.
//!
//! The eigenvalue error of a pair is first order in its residual,
//! `|Δθ| ≲ ‖r‖ ‖l‖ / |lᵀx|` with `l` the left eigenvector, not second order as
//! for a symmetric operator: `conv_tol` bounds the error up to that factor.
//!
//! A target with an imaginary part (a complex pair of the projected matrix)
//! counts as unconverged, with an infinite residual, and both its real and its
//! imaginary Ritz vector join the subspace.

use crate::basis::{apply, orthonormalize, start_vectors, Basis};
use crate::davidson::{ConvergedBy, NullDirection, Outcome, RitzPairs, Stall, Unconverged};
use crate::operator::{columns_to_vecs, to_columns, BlockOperator};
use crate::precond::{Olsen, Preconditioner};
use crate::vecops::{divide, norm, zip_apply};
use ferric_core::davidson::{
    guess_count, guess_floor, guess_indices, guess_vectors, resolve_space, DavidsonSettings,
    POSITIVE_ROOT,
};
use ferric_core::FerricError;
use ferric_tensors::store::Tier;
use ndarray::{Array1, Array2, ArrayView1};
use ndarray_linalg::{c64, Eig};

const WHO: &str = "nonsymmetric Davidson";

/// A Ritz value is complex when `|Im θ|` exceeds this times `max(1, |Re θ|)`.
const COMPLEX_REL: f64 = 1e-10;

const NULL: NullDirection = NullDirection::Relative(1e-10);

/// Vectors the subspace of a solve started from `n_guess` vectors holds at
/// most: [`resolve_space`]'s cap, with room for the two directions a complex
/// pair adds per root.
pub fn nonsymmetric_space(
    settings: &DavidsonSettings,
    n_guess: usize,
    n_roots: usize,
    dim: usize,
) -> usize {
    resolve_space(settings, n_guess, n_roots, dim)
        .max(n_guess.saturating_add(n_roots.saturating_mul(2)))
        .min(dim)
}

/// [`nonsymmetric_space`] of a solve for `n_roots` roots of the operator with
/// diagonal `diag`, its guess vectors (ties at the cut included) counted from
/// it: what a caller that charges memory for the subspace charges.
pub fn nonsymmetric_space_for(
    settings: &DavidsonSettings,
    diag: &Array1<f64>,
    n_roots: usize,
) -> usize {
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    nonsymmetric_space(settings, guess_count(diag, n_roots), n_roots, dim)
}

/// [`nonsymmetric_space_for`] before the diagonal is known: exact unless the
/// diagonal has ties at the edge of the guess set (then
/// [`nonsymmetric_space_for`] is larger). `dim` may be `usize::MAX` when the
/// dimension is not known yet either.
pub fn nonsymmetric_space_floor(settings: &DavidsonSettings, n_roots: usize, dim: usize) -> usize {
    let n_roots = n_roots.min(dim);
    nonsymmetric_space(settings, guess_floor(n_roots, dim), n_roots, dim)
}

/// Vectors [`davidson_nonsymmetric`] holds in memory at most beside its subspace
/// and the scratch of a product: the block being multiplied with its images, or
/// the Ritz vectors with their corrections while the subspace is collapsed, and
/// the diagonal. `n_guess` vectors start the solve (at least two per root, or
/// the whole space).
///
/// For an operator that takes the block as it is ([`FnOperator`](crate::FnOperator));
/// [`MatrixOperator`](crate::MatrixOperator) copies it and its images once more.
pub fn nonsymmetric_work_vectors(n_guess: usize, n_roots: usize) -> usize {
    n_guess
        .saturating_mul(2)
        .saturating_add(n_roots)
        .saturating_add(1)
}

/// One Ritz pair of the projected matrix: the real part of its coefficients
/// and, for a complex value, the imaginary part.
struct Ritz {
    theta: f64,
    re: Vec<f64>,
    im: Option<Vec<f64>>,
}

/// The Ritz pairs of `g` above `floor`, ordered by real part. Of a
/// conjugate pair only the member with `Im θ > 0` is listed: its vector carries
/// both real directions.
fn ritz_pairs(g: &Array2<f64>, floor: Option<f64>) -> Result<Vec<Ritz>, FerricError> {
    let (w, y) = g
        .eig()
        .map_err(|e| FerricError::Lapack(format!("{WHO}: subspace diagonalization failed: {e}")))?;
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[a].re.total_cmp(&w[b].re).then(a.cmp(&b)));
    let complex = |k: usize| w[k].im.abs() > COMPLEX_REL * w[k].re.abs().max(1.0);
    Ok(order
        .into_iter()
        .filter(|&k| floor.is_none_or(|f| w[k].re > f) && !(complex(k) && w[k].im < 0.0))
        .map(|k| ritz_of(w[k], y.column(k), complex(k)))
        .collect())
}

/// The Ritz pair of one listed eigenvalue `theta` and its eigenvector.
///
/// A conjugate pair whose imaginary part is rounding (a degenerate real
/// eigenvalue) is two roots: the real part of the shared vector for one, its
/// imaginary part for the other. Taking the real part for both would return
/// one vector twice.
fn ritz_of(theta: c64, column: ArrayView1<c64>, complex: bool) -> Ritz {
    let other_half = !complex && theta.im < 0.0;
    let real_parts = column.iter().map(|c| c.re);
    let imaginary_parts = column.iter().map(|c| c.im);
    Ritz {
        theta: theta.re,
        re: if other_half {
            imaginary_parts.clone().collect()
        } else {
            real_parts.collect()
        },
        im: complex.then(|| imaginary_parts.collect()),
    }
}

/// The targets of one step and the directions their residuals ask for.
struct Step {
    x: Vec<Vec<f64>>,
    norms: Vec<f64>,
    corrections: Vec<Vec<f64>>,
}

fn step(
    basis: &Basis,
    targets: &[Ritz],
    precond: &impl Preconditioner,
    conv_tol: f64,
) -> Result<Step, FerricError> {
    let m = basis.len();
    let re: Vec<&[f64]> = targets.iter().map(|p| p.re.as_slice()).collect();
    let im: Vec<&[f64]> = targets.iter().filter_map(|p| p.im.as_deref()).collect();
    let y = to_columns(m, &re);
    let mut x = basis.combine(y.view())?;
    let residuals = basis.combine_image(0, y.view())?;
    let mut imaginary = basis.combine(to_columns(m, &im).view())?.into_iter();
    let mut norms = Vec::with_capacity(targets.len());
    let mut corrections = Vec::new();
    for ((p, x), mut r) in targets.iter().zip(&mut x).zip(residuals) {
        let length = norm(x);
        divide(x, length);
        divide(&mut r, length);
        zip_apply(&mut r, x, |ax, x| *ax -= p.theta * x);
        let size = if p.im.is_some() {
            corrections.extend(imaginary.next());
            f64::INFINITY
        } else {
            norm(&r)
        };
        norms.push(size);
        // Written so that a NaN norm is not converged.
        if !(size <= conv_tol) {
            precond.correct(p.theta, x, &mut r);
            corrections.push(r);
        }
    }
    Ok(Step {
        x,
        norms,
        corrections,
    })
}

/// Collapse `basis` onto the lowest `keep` Ritz vectors (two directions for a
/// complex one). `incoming` directions are about to be added; only complex
/// pairs can leave too little room for them.
fn collapse(
    basis: &mut Basis,
    ritz: Vec<Ritz>,
    keep: usize,
    incoming: usize,
) -> Result<(), FerricError> {
    let capacity = basis.len() + basis.room();
    let lowest: Vec<Vec<f64>> = ritz
        .into_iter()
        .take(keep)
        .flat_map(|p| std::iter::once(p.re).chain(p.im))
        .collect();
    let limit = if lowest.len() > keep {
        capacity.saturating_sub(incoming).max(1)
    } else {
        capacity
    };
    basis.collapse(&orthonormalize(None, lowest, NULL, limit)?)
}

/// The lowest `n_roots` right eigenpairs of `op`, by real part and above
/// [`POSITIVE_ROOT`], started from the lowest elements of its diagonal `diag`
/// (each start vector with a small dense part, so the subspace reaches every
/// symmetry block) and preconditioned by it. The vectors have unit length and
/// are not orthogonal to each other.
///
/// Memory: `V` and `A V` at `tier`, [`nonsymmetric_space`] vectors each, plus,
/// in memory, [`nonsymmetric_work_vectors`].
///
/// # Errors
///
/// A failed or non-finite product, a failed LAPACK call or scratch file, an
/// empty problem. Not converging is an [`Outcome`], not an error.
pub fn davidson_nonsymmetric<O: BlockOperator + ?Sized>(
    op: &mut O,
    diag: &Array1<f64>,
    n_roots: usize,
    settings: &DavidsonSettings,
    tier: Tier,
) -> Result<Outcome, FerricError> {
    let dim = diag.len();
    let n_roots = n_roots.min(dim);
    if n_roots == 0 {
        return Err(FerricError::General(format!(
            "{WHO}: no root asked for, or an empty problem"
        )));
    }
    let guess = guess_indices(diag, n_roots);
    let opts = NonsymmetricOptions {
        n_roots,
        conv_tol: settings.conv_tol,
        max_iter: settings.max_iter,
        max_space: nonsymmetric_space(settings, guess.len(), n_roots, dim),
        keep: guess.len(),
        root_floor: Some(POSITIVE_ROOT),
        tier,
    };
    let diag = diag.as_standard_layout();
    let precond = Olsen(diag.as_slice().expect("standard layout"));
    let start = columns_to_vecs(&guess_vectors(dim, &guess));
    iterate(op, &precond, start, &opts)
}

/// Settings of [`davidson_nonsymmetric_from`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonsymmetricOptions {
    /// Eigenpairs wanted, between 1 and the dimension.
    pub n_roots: usize,
    /// Converged when every residual norm is at or below this.
    pub conv_tol: f64,
    /// Rayleigh–Ritz steps at most (0 is read as 1).
    pub max_iter: usize,
    /// Vectors the subspace never exceeds, capped at the dimension. A complex
    /// pair adds two directions per root, so below `keep + 2 n_roots` one can
    /// stall the solve.
    pub max_space: usize,
    /// Lowest Ritz vectors kept by a restart, at least 1.
    pub keep: usize,
    /// Only Ritz values with a real part above this are roots. `None`: all are.
    pub root_floor: Option<f64>,
    /// Where the subspace and its images live; the same bits either way.
    pub tier: Tier,
}

/// [`davidson_nonsymmetric`] from the span of `start` (any non-zero vectors,
/// those that do not fit the subspace left out), with the caller's
/// preconditioner and range of roots.
///
/// # Errors
///
/// As [`davidson_nonsymmetric`], and unusable start vectors.
pub fn davidson_nonsymmetric_from<O, P>(
    op: &mut O,
    precond: &P,
    start: Vec<Vec<f64>>,
    opts: &NonsymmetricOptions,
) -> Result<Outcome, FerricError>
where
    O: BlockOperator + ?Sized,
    P: Preconditioner,
{
    let dim = start.first().map_or(0, Vec::len);
    if opts.n_roots == 0 || opts.n_roots > dim {
        return Err(FerricError::General(format!(
            "{WHO}: {} roots asked for of a problem of {dim}",
            opts.n_roots
        )));
    }
    let opts = NonsymmetricOptions {
        max_space: opts.max_space.clamp(1, dim),
        keep: opts.keep.max(1),
        ..*opts
    };
    let start = start_vectors(WHO, start, dim, opts.max_space)?;
    iterate(op, precond, start, &opts)
}

/// The iteration from the orthonormal vectors `new`.
fn iterate<O: BlockOperator + ?Sized>(
    op: &mut O,
    precond: &impl Preconditioner,
    mut new: Vec<Vec<f64>>,
    opts: &NonsymmetricOptions,
) -> Result<Outcome, FerricError> {
    let dim = new.first().map_or(0, Vec::len);
    let n_roots = opts.n_roots;
    let mut basis = Basis::new(WHO, opts.max_space, dim, 1, opts.tier)?;
    let (mut iterations, mut products, mut restarts) = (0, 0, 0);
    loop {
        products += new.len();
        let images = apply(WHO, op, &new)?;
        basis.extend(&new, &[images])?;
        new.clear();
        iterations += 1;

        let ritz = ritz_pairs(basis.projected(0), opts.root_floor)?;
        let targets = &ritz[..ritz.len().min(n_roots)];
        let found = targets.len();
        let now = step(&basis, targets, precond, opts.conv_tol)?;
        let pairs = RitzPairs {
            eigenvalues: targets.iter().map(|p| p.theta).collect(),
            below_floor: Vec::new(),
            vectors: now.x,
            residuals: now.norms,
            iterations,
            products,
            restarts,
            extended: false,
        };
        if found == n_roots && now.corrections.is_empty() {
            return Ok(Outcome::Converged(pairs, ConvergedBy::Residual));
        }
        let stopped = |reason| {
            Ok(Outcome::Unconverged(Unconverged {
                reason,
                best: pairs,
                conv_tol: opts.conv_tol,
            }))
        };
        if iterations >= opts.max_iter {
            return stopped(Stall::MaxIterations);
        }
        if now.corrections.len() > basis.room() {
            let incoming = now.corrections.len();
            collapse(&mut basis, ritz, opts.keep, incoming)?;
            restarts += 1;
        }
        new = basis.orthonormalize(now.corrections, NULL, basis.room())?;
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
