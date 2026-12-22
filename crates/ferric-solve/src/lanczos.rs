//! Block Lanczos with full reorthogonalization, for the eigenpairs of a
//! symmetric operator that lie farthest from a reference value.
//!
//! The Krylov basis `V = [V₀ V₁ …]` grows by the part of `A V_k` outside it, so
//! `T = Vᵀ A V` is block tridiagonal: `V_kᵀ A V_k` on the diagonal and
//! `B_k = V_{k+1}ᵀ A V_k` beside it. For a Ritz pair `(θ, V y)` the residual is
//! `V_{k+1} B_k y_k`, with `y_k` the part of `y` on the last block: its norm
//! `‖B_k y_k‖` costs no product and no long vector, and the images `A V` are not
//! kept.
//!
//! Directions already spanned are dropped from a block, so blocks shrink when
//! the start vectors are dependent, when some of them have reached an invariant
//! subspace, and when the basis is about to fill the space. A block whose
//! dependent columns were replaced by arbitrary ones would lose orthogonality
//! and with it the residual formula.
//!
//! Each block of images is projected against the whole basis twice, by GEMMs
//! over the widest panel of basis vectors [`LanczosOptions::panel_bytes`] holds
//! ([`VecHistory::project_out`]); only the few vectors of a block are
//! orthogonalized against each other one at a time.
//!
//! **Rounding.** The loop this replaced (PDEP-RPA's) subtracted the two previous
//! blocks first, then projected twice against the whole basis with one GEMM
//! each, then factored what was left by Householder QR. Here the three-term step
//! is part of the first projection; the inner products are sums over fixed
//! tiles of the vectors; with more than one panel, each sees what the panels
//! before it left; and Gram–Schmidt within the block follows each projection
//! instead of the QR at the end. Eigenvalues and residuals agree to a modest
//! multiple of `ε ‖A‖`, except where a block is nearly dependent on the basis:
//! the QR normalized its rounding error into `V`, which lost orthogonality. The
//! bits depend on the problem and on `panel_bytes`, not on the tier or the
//! threads.

use crate::basis::{apply, not_finite, orthonormalize, orthonormalize_block};
use crate::davidson::{ConvergedBy, NullDirection, Outcome, RitzPairs, Stall, Unconverged};
use crate::dense::WholeSpace;
use crate::operator::{to_columns, BlockOperator};
use crate::vecops::norm;
use crate::Wanted;
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};
use ndarray::{s, Array1, Array2, ArrayView1};

const WHO: &str = "block Lanczos";

/// What two Gram–Schmidt passes leave of a spanned image is about 1e-16 of it.
const NULL: NullDirection = NullDirection::Relative(1e-13);

/// Settings of [`lanczos`](fn@lanczos).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LanczosOptions {
    /// Which eigenpairs.
    pub wanted: Wanted,
    /// Converged when the residual norm of every wanted pair is at or below
    /// this.
    pub conv_tol: f64,
    /// Block products at most (0 is read as 1).
    pub max_iter: usize,
    /// Where the Krylov basis lives; the same bits either way.
    pub tier: Tier,
    /// Memory for the panel of basis vectors one projection works on, which on
    /// disk is a buffer and in memory a view. A method passes a share of its
    /// memory budget, not of the free memory: it decides the rounding.
    /// [`DEFAULT_PANEL_BYTES`] suits a caller without one.
    pub panel_bytes: usize,
}

/// 1 GiB: a thousand vectors of 1.3e5.
pub const DEFAULT_PANEL_BYTES: usize = 1 << 30;

impl LanczosOptions {
    /// Vectors of length `dim` the Krylov basis of a solve started from `block`
    /// vectors holds at most.
    pub fn space(&self, block: usize, dim: usize) -> usize {
        block.saturating_mul(self.max_iter.max(1)).min(dim)
    }

    /// Whether a basis of `space` vectors that gives `found` pairs is large
    /// enough to stop on. For [`Wanted::Beyond`] the number of pairs is not
    /// known, so a margin over those found, and a second block, are asked for.
    fn enough(&self, found: usize, space: usize, block: usize) -> bool {
        match self.wanted {
            Wanted::Farthest { count, .. } => found == count,
            Wanted::Beyond { .. } => found > 0 && space >= (3 * found / 2).max(2 * block),
        }
    }

    /// The error an unconverged solve amounts to, naming what fell short.
    pub fn error(&self, u: &Unconverged) -> FerricError {
        let (found, tol) = (u.best.eigenvalues.len(), u.conv_tol);
        let asked = match self.wanted {
            Wanted::Farthest { count, .. } => format!(" of the {count} pairs asked for"),
            Wanted::Beyond { .. } => " pairs so far".to_string(),
        };
        if matches!(u.reason, Stall::TooFewRoots { .. }) {
            return FerricError::Convergence(format!(
                "{WHO}: the start vectors reach an invariant subspace with only {found}{asked}; \
                 start from more or other vectors"
            ));
        }
        let worst = u.best.residuals.iter().fold(0.0, |a: f64, &r| {
            if a.is_nan() || r.is_nan() {
                f64::NAN
            } else {
                a.max(r)
            }
        });
        let short = if worst <= tol {
            "the residuals are fine, more iterations are needed for the count"
        } else {
            "the residual is above the tolerance"
        };
        FerricError::Convergence(format!(
            "{WHO} did not converge in {} block iterations: {found}{asked}, worst residual \
             {worst:.2e} against {tol:e}; {short}",
            u.best.iterations
        ))
    }
}

/// The eigenpairs `opts.wanted` of the symmetric `op`, farthest first, from the
/// Krylov space of the vectors `start`.
///
/// Only eigenvectors with a component in `start` are found, and of an
/// eigenvalue more degenerate than the block is wide only as many copies as the
/// block has vectors. When the basis fills the space the pairs are exact
/// ([`ConvergedBy::FullSpace`]). When it stops growing earlier, in an invariant
/// subspace, its pairs are exact too, and holding fewer than were asked for is
/// [`Stall::TooFewRoots`].
///
/// **Every pair.** [`Wanted::Farthest`] with `count ≥ dim` is not iterated: the
/// matrix is assembled from `dim` products, as many vectors at once as `start`
/// has, and diagonalized densely ([`ConvergedBy::FullSpace`], with the true
/// residuals). `start` decides nothing else then, so no part of the space can
/// be missed. Memory: [`whole_space_peak_elems`](crate::whole_space_peak_elems)
/// at any tier, in place of the basis. For a large fraction of the pairs
/// [`dense_from_operator`](crate::dense_from_operator) is usually better too:
/// the basis must hold more vectors than pairs are wanted, each orthogonalized
/// against all before it. That choice is left to the caller.
///
/// Memory otherwise: [`LanczosOptions::space`] vectors at `opts.tier`, four blocks, and on
/// disk a panel of at most [`LanczosOptions::panel_bytes`] (at least one vector).
///
/// # Errors
///
/// A failed or non-finite product; start vectors that are all zero or differ in
/// length; a failed LAPACK call or scratch file. Not converging is an
/// [`Outcome`].
pub fn lanczos<O: BlockOperator + ?Sized>(
    op: &mut O,
    start: Vec<Vec<f64>>,
    opts: &LanczosOptions,
) -> Result<Outcome, FerricError> {
    let dim = start.first().map_or(0, Vec::len);
    if start.iter().any(|x| x.len() != dim) {
        return Err(FerricError::General(format!(
            "{WHO}: the start vectors differ in length"
        )));
    }
    match opts.wanted {
        Wanted::Farthest { count, .. } if dim > 0 && count >= dim => {
            let all = WholeSpace::solve(WHO, op, dim, start.len())?;
            let picks = opts.wanted.pick(&all.values);
            let pairs = all.into_pairs(&picks, |_, r| norm(r));
            return Ok(Outcome::Converged(pairs, ConvergedBy::FullSpace));
        }
        _ => {}
    }
    let mut new = orthonormalize(None, start, NULL, dim)?;
    let block = new.len();
    if block == 0 {
        return Err(FerricError::General(format!(
            "{WHO}: no start vector, or only zero ones"
        )));
    }
    let mut v = VecHistory::new(opts.space(block, dim), dim, "Lanczos basis", opts.tier)?;
    let panel = v.panel_entries(opts.panel_bytes);
    let mut t = Array2::<f64>::zeros((0, 0));
    // `B` of the previous block: how the new vectors couple to it.
    let mut coupling = Array2::<f64>::zeros((block, 0));
    let (mut iterations, mut products) = (0, 0);
    loop {
        let images = apply(WHO, op, &new)?;
        iterations += 1;
        products += new.len();
        let old = v.len();
        for x in &new {
            v.push(x)?;
        }
        let space = v.len();
        t = extend(&t, &coupling, &overlap(&new, &images));
        if t.iter().any(|x| !x.is_finite()) {
            return Err(not_finite(WHO));
        }
        let next = orthonormalize_block(&v, panel, &images, NULL, dim - space)?;
        coupling = overlap(&next, &images);

        let (theta, y) = eigh_dc(&t, Uplo::Upper).map_err(|e| {
            FerricError::Lapack(format!("{WHO}: subspace diagonalization failed: {e}"))
        })?;
        let picks = opts.wanted.pick(&theta);
        let residuals: Vec<f64> = picks
            .iter()
            .map(|&k| length(coupling.dot(&y.slice(s![old.., k])).view()))
            .collect();

        let enough = opts.enough(picks.len(), space, block);
        let exhausted = next.is_empty();
        let met = enough && residuals.iter().all(|&r| r <= opts.conv_tol);
        if !(met || exhausted || iterations >= opts.max_iter) {
            new = next;
            continue;
        }
        let coefficients: Vec<Vec<f64>> = picks.iter().map(|&k| y.column(k).to_vec()).collect();
        let slots: Vec<usize> = (0..space).collect();
        let mut vectors = vec![vec![0.0; dim]; picks.len()];
        v.combine_block(
            to_columns(space, &coefficients).view(),
            &slots,
            &mut vectors,
        )?;
        let pairs = RitzPairs {
            eigenvalues: picks.iter().map(|&k| theta[k]).collect(),
            vectors,
            residuals,
            iterations,
            products,
            restarts: 0,
            extended: false,
        };
        let reason = match opts.wanted {
            _ if space == dim => {
                return Ok(Outcome::Converged(pairs, ConvergedBy::FullSpace));
            }
            _ if met => return Ok(Outcome::Converged(pairs, ConvergedBy::Residual)),
            Wanted::Beyond { .. } if exhausted => {
                return Ok(Outcome::Converged(pairs, ConvergedBy::Residual));
            }
            Wanted::Farthest { count, .. } if exhausted => Stall::TooFewRoots {
                found: picks.len(),
                wanted: count,
            },
            _ => Stall::MaxIterations,
        };
        return Ok(Outcome::Unconverged(Unconverged {
            reason,
            best: pairs,
            conv_tol: opts.conv_tol,
        }));
    }
}

/// `x_i · y_j`.
fn overlap(x: &[Vec<f64>], y: &[Vec<f64>]) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), y.len()), |(i, j)| LaneDot::dot(&x[i], &y[j]))
}

fn length(x: ArrayView1<'_, f64>) -> f64 {
    let x: Array1<f64> = x.to_owned();
    x.dot(&x).sqrt()
}

/// `T` with one more block: `diagonal` (taken by its symmetric part), coupled by
/// `coupling` to the columns just before it.
fn extend(t: &Array2<f64>, coupling: &Array2<f64>, diagonal: &Array2<f64>) -> Array2<f64> {
    let old = t.nrows();
    let m = old + diagonal.nrows();
    let previous = old - coupling.ncols()..old;
    let mut next = Array2::zeros((m, m));
    next.slice_mut(s![..old, ..old]).assign(t);
    next.slice_mut(s![old.., old..])
        .assign(&(0.5 * (diagonal + &diagonal.t())));
    next.slice_mut(s![old.., previous.clone()]).assign(coupling);
    next.slice_mut(s![previous, old..]).assign(&coupling.t());
    next
}
