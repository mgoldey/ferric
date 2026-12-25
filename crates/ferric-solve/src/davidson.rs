//! Block Davidson for the lowest eigenpairs of a real symmetric operator.
//!
//! Rayleigh–Ritz on an orthonormal subspace `V`: `G = Vᵀ A V`, `G y = θ y`,
//! `x = V y`, `r = A x − θ x`. Each unconverged tracked root contributes one
//! preconditioned correction, orthogonalized against `V`; a full subspace is
//! collapsed onto its lowest Ritz vectors, reusing their images, so a restart
//! costs no product.
//!
//! The error of a converged Ritz value is second order in its residual,
//! `≲ ‖r‖² / gap`. A small residual says the pair is an eigenpair, not that it
//! is the lowest one: an operator that is block diagonal by symmetry never
//! leaves the blocks its start vectors touch. Start vectors with a component
//! everywhere, and tracking more roots than are wanted
//! ([`SymmetricOptions::n_track`]), are the guards.

use crate::dense::WholeSpace;
use crate::operator::SymmetricOperator;
use crate::precond::Preconditioner;
use crate::subspace::{Ritz, Subspace};
use crate::vecops::zip_apply;
use ferric_core::davidson::{stalled_error, unconverged_error};
use ferric_core::FerricError;
use ferric_tensors::store::{Tier, VecHistory};
use ndarray::Axis;

/// When the subspace is collapsed onto [`SymmetricOptions::keep`] Ritz vectors.
///
/// All three are the same method; they differ in what the first correction
/// after a restart is orthogonal to and in whether the restart takes an
/// iteration of its own, so each changes the iteration count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restart {
    /// When the corrections do not all fit: collapse, then orthogonalize them
    /// against the collapsed subspace (TDA, BSE, ADC(2)).
    CollapseThenExpand,
    /// When the corrections do not all fit: they stay orthogonal to the full
    /// old subspace, which is collapsed around them (CI, one root).
    ExpandThenCollapse,
    /// Fill the subspace to its cap with as many corrections as fit; once full,
    /// collapse it and count that as an iteration (orbital Hessians).
    FillThenCollapse,
}

/// Which tracked roots contribute a correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expand {
    /// Those above the tolerance.
    Unconverged,
    /// All of them while any is above the tolerance.
    Tracked,
}

/// When what Gram–Schmidt leaves of a correction counts as already spanned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NullDirection {
    /// Below this fraction of its length before. Works at any residual: two
    /// passes leave a spanned vector at about 1e-16 relative.
    Relative(f64),
    /// Below this length. A correction is about as long as its residual, so
    /// this also stops a root from adding directions once its residual is near
    /// the cut, and a tolerance below the cut can end in a stall.
    Absolute(f64),
}

impl NullDirection {
    pub(crate) fn is_new(self, before: f64, after: f64) -> bool {
        match self {
            NullDirection::Relative(f) => after > f * before,
            NullDirection::Absolute(a) => after > a,
        }
    }
}

/// Settings of [`davidson_symmetric`].
///
/// The callers' choices, where they differ:
///
/// | | response ([`crate::response`]) | CI | orbital Hessian |
/// |---|---|---|---|
/// | start | `max(2n, n+8)` lowest diagonals, each with a dense part | lowest diagonal, or the caller's vector; again with one dense vector | one dense vector, then `n_seed` lowest diagonals |
/// | `n_roots` / `n_track` | n / n | 1 / 1; again 1 / 2, the second to a looser `guard_tol` | 1 / `n_block` |
/// | preconditioner | [`Olsen`](crate::Olsen) | [`Jacobi`](crate::Jacobi) | [`Jacobi`](crate::Jacobi) |
/// | `restart`, `keep` | [`CollapseThenExpand`](Restart::CollapseThenExpand), the start count | [`ExpandThenCollapse`](Restart::ExpandThenCollapse), `n_track` | [`FillThenCollapse`](Restart::FillThenCollapse), `n_block` |
/// | `expand` | unconverged | unconverged | tracked |
/// | `null_direction` | relative 1e-10 | relative 1e-10 | absolute 1e-8 |
/// | `root_floor` | 1e-10 (excitation energies) | none | none |
/// | `accept_full_space` | no | no | yes |
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricOptions {
    /// Eigenpairs returned (at most the dimension). At the dimension or above
    /// there is no iteration, see [`davidson_symmetric`].
    pub n_roots: usize,
    /// Ritz pairs followed and converged together, at least `n_roots`. A root
    /// missed below the tracked ones keeps one of their residuals large.
    pub n_track: usize,
    /// Converged when every tracked residual norm is at or below this.
    pub conv_tol: f64,
    /// A looser tolerance for the tracked roots past `n_roots`, which are not
    /// returned: they only have to show that no lower root was missed. `None`:
    /// `conv_tol`; a value below `conv_tol` is read as `conv_tol`.
    pub guard_tol: Option<f64>,
    /// Rayleigh–Ritz steps at most (0 is read as 1).
    pub max_iter: usize,
    /// Vectors the subspace holds at most. Raised to `keep + 1` and capped at
    /// the dimension. Derive it from shape and budget, never from the thread
    /// count.
    pub max_space: usize,
    /// Lowest Ritz vectors kept by a restart.
    pub keep: usize,
    /// When to restart.
    pub restart: Restart,
    /// Which roots add corrections.
    pub expand: Expand,
    /// When a correction is dropped.
    pub null_direction: NullDirection,
    /// Only Ritz values above this are roots. `None`: all are.
    pub root_floor: Option<f64>,
    /// Accept the roots when the subspace is the whole space, where the Ritz
    /// values are the eigenvalues up to rounding and to the operator's own
    /// asymmetry, whatever the residuals ([`ConvergedBy::FullSpace`]).
    pub accept_full_space: bool,
    /// Where the subspace and its images live; the same bits either way.
    pub tier: Tier,
}

impl SymmetricOptions {
    /// The residual norm the tracked root `k` has to reach.
    fn tol(&self, k: usize) -> f64 {
        match self.guard_tol {
            Some(guard) if k >= self.n_roots => guard.max(self.conv_tol),
            _ => self.conv_tol,
        }
    }

    /// `keep` and `max_space` as a problem of `dim` uses them: a restart
    /// leaves room for at least one correction.
    fn sizes(&self, dim: usize) -> (usize, usize) {
        let max_space = self.max_space.max(self.keep.saturating_add(1)).min(dim);
        let keep = self.keep.clamp(1, max_space.saturating_sub(1).max(1));
        (keep, max_space)
    }
}

/// Limits a solve goes on with, once, when it reaches
/// [`SymmetricOptions::max_iter`] unconverged ([`davidson_symmetric_extended`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extension {
    /// Rayleigh–Ritz steps at most, counted from the start of the solve.
    pub max_iter: usize,
    /// Vectors the subspace holds at most from then on, capped at the
    /// dimension; no larger than before leaves the subspace as it is. From
    /// shape and budget, as [`SymmetricOptions::max_space`].
    pub max_space: usize,
}

impl Extension {
    /// Elements an extended solve of `opts` on a problem of `dim` holds at its
    /// largest: `V` and `A V` at the larger size, beside one of them at the
    /// former size while it is copied, and the tracked pairs.
    pub fn peak_elems(&self, opts: &SymmetricOptions, dim: usize) -> usize {
        let (_, before) = opts.sizes(dim);
        let after = self.max_space.min(dim).max(before);
        let held = |cap| VecHistory::capacity_elems(cap, dim);
        let copied = if after > before { held(before) } else { 0 };
        let tracked = dim.saturating_mul(2 * opts.n_track.min(dim) + 1);
        held(after)
            .saturating_mul(2)
            .saturating_add(copied)
            .saturating_add(tracked)
    }
}

/// Ritz pairs and how they were reached.
#[derive(Debug, Clone)]
pub struct RitzPairs {
    /// The lowest roots found, ascending: `n_roots` of them, or fewer only in
    /// an [`Unconverged`] outcome.
    pub eigenvalues: Vec<f64>,
    /// Ritz values at or below [`SymmetricOptions::root_floor`], ascending: not
    /// roots, not converged, and empty without a floor. Each is an upper bound
    /// on the eigenvalue of its rank, so there are at least this many
    /// eigenvalues there.
    pub below_floor: Vec<f64>,
    /// The unit vector of each root.
    pub vectors: Vec<Vec<f64>>,
    /// The residual norm of every tracked root; the first
    /// `eigenvalues.len()` belong to the pairs above.
    pub residuals: Vec<f64>,
    /// Rayleigh–Ritz steps taken.
    pub iterations: usize,
    /// Vectors the operator was applied to.
    pub products: usize,
    /// Collapses of the subspace.
    pub restarts: usize,
    /// The solve reached its iteration cap and went on with the larger limits
    /// of an [`Extension`].
    pub extended: bool,
}

/// Why a converged solve stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergedBy {
    /// Every tracked residual met the tolerance.
    Residual,
    /// The subspace is the whole space
    /// ([`SymmetricOptions::accept_full_space`]), or every pair was asked for and
    /// one dense solve gave them.
    FullSpace,
}

/// Why an unconverged solve stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stall {
    /// The iteration cap.
    MaxIterations,
    /// Every correction is already spanned by the subspace.
    NoNewDirection {
        /// Vectors in the subspace.
        space: usize,
        /// Dimension of the problem.
        dim: usize,
    },
    /// Fewer Ritz values above [`SymmetricOptions::root_floor`] than roots
    /// wanted, and nothing left to expand with.
    TooFewRoots {
        /// Roots found.
        found: usize,
        /// Roots asked for.
        wanted: usize,
    },
}

/// The best pairs of a solve that did not converge.
#[derive(Debug, Clone)]
pub struct Unconverged {
    /// Why it stopped.
    pub reason: Stall,
    /// The pairs of the last Rayleigh–Ritz step. Each value is still an upper
    /// bound on the eigenvalue of its rank when no `root_floor` is set.
    pub best: RitzPairs,
    /// The tolerance missed.
    pub conv_tol: f64,
}

impl Unconverged {
    /// The error this outcome amounts to, naming the solve as `kind`.
    pub fn into_error(self, kind: &str) -> FerricError {
        let (r, tol) = (&self.best.residuals, self.conv_tol);
        match self.reason {
            Stall::MaxIterations => unconverged_error(kind, self.best.iterations, r, tol),
            Stall::NoNewDirection { space, dim } => stalled_error(kind, space, dim, r, tol),
            Stall::TooFewRoots { found, wanted } => FerricError::General(format!(
                "{kind} Davidson: only {found} of {wanted} roots lie in the allowed range"
            )),
        }
    }
}

/// What a solve ended with. The pairs of an unconverged solve can only be
/// reached through the [`Unconverged`](Outcome::Unconverged) variant.
#[derive(Debug, Clone)]
#[must_use = "an unconverged solve is reported here, not as an error"]
pub enum Outcome {
    /// Converged pairs, `n_roots` of them.
    Converged(RitzPairs, ConvergedBy),
    /// It stopped short.
    Unconverged(Unconverged),
}

impl Outcome {
    /// The converged pairs, or the unconverged solve as an error naming it as
    /// `kind`.
    ///
    /// # Errors
    ///
    /// The solve did not converge.
    pub fn converged(self, kind: &str) -> Result<RitzPairs, FerricError> {
        match self {
            Outcome::Converged(pairs, _) => Ok(pairs),
            Outcome::Unconverged(u) => Err(u.into_error(kind)),
        }
    }
}

/// The ascending `values` that `floor` drops, which come first.
fn below(values: &[f64], floor: Option<f64>) -> Vec<f64> {
    let dropped = |v: &f64| floor.is_some_and(|f| *v <= f);
    values.iter().copied().take_while(dropped).collect()
}

/// The tracked Ritz pairs of one step.
struct Tracked {
    theta: Vec<f64>,
    below_floor: Vec<f64>,
    x: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    norms: Vec<f64>,
}

impl Tracked {
    fn form<O: SymmetricOperator + ?Sized>(
        op: &O,
        sub: &Subspace,
        ritz: &Ritz,
        n_track: usize,
        floor: Option<f64>,
    ) -> Result<Self, FerricError> {
        let picks: Vec<usize> = (0..ritz.values.len())
            .filter(|&k| floor.is_none_or(|f| ritz.values[k] > f))
            .take(n_track)
            .collect();
        let theta: Vec<f64> = picks.iter().map(|&k| ritz.values[k]).collect();
        let (x, mut r) = sub.combine(ritz.vectors.select(Axis(1), &picks).view())?;
        let mut norms = Vec::with_capacity(theta.len());
        for ((&t, x), r) in theta.iter().zip(&x).zip(&mut r) {
            zip_apply(r, x, |ax, x| *ax -= t * x);
            norms.push(op.residual_norm(t, r));
        }
        Ok(Self {
            theta,
            below_floor: below(&ritz.values, floor),
            x,
            r,
            norms,
        })
    }

    /// The corrections of the roots `expand` selects, made from the residuals.
    fn corrections<P: Preconditioner + ?Sized>(
        &mut self,
        precond: &P,
        opts: &SymmetricOptions,
    ) -> Vec<Vec<f64>> {
        let r = std::mem::take(&mut self.r);
        let mut out = Vec::with_capacity(r.len());
        for (k, mut t) in r.into_iter().enumerate() {
            if opts.expand == Expand::Tracked || !(self.norms[k] <= opts.tol(k)) {
                precond.correct(self.theta[k], &self.x[k], &mut t);
                out.push(t);
            }
        }
        out
    }

    /// The lowest `n_roots` pairs.
    fn into_pairs(mut self, n_roots: usize, count: Counters) -> RitzPairs {
        self.theta.truncate(n_roots);
        self.x.truncate(n_roots);
        RitzPairs {
            eigenvalues: self.theta,
            below_floor: self.below_floor,
            vectors: self.x,
            residuals: self.norms,
            iterations: count.iterations,
            products: count.products,
            restarts: count.restarts,
            extended: count.extended,
        }
    }

    /// The outcome of a solve that stops at these roots.
    fn stopped(self, reason: Stall, n_roots: usize, count: Counters, conv_tol: f64) -> Outcome {
        Outcome::Unconverged(Unconverged {
            reason,
            best: self.into_pairs(n_roots, count),
            conv_tol,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Counters {
    iterations: usize,
    products: usize,
    restarts: usize,
    extended: bool,
}

/// A fixed pseudo-random vector with entries in `[-1, 1)`: the same for every
/// call of one `dim`, thread count and machine.
///
/// A symmetric operator is block diagonal in its symmetries and Davidson never
/// leaves the blocks its start vectors lie in. A unit vector lies in one block,
/// this vector in every block, so as a start vector it makes every root
/// reachable.
pub fn dense_start(dim: usize) -> Vec<f64> {
    // xorshift64
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// The common length of the start vectors.
fn dimension(start: &[Vec<f64>]) -> Result<usize, FerricError> {
    let dim = start.first().map_or(0, Vec::len);
    if dim == 0 {
        return Err(FerricError::General(
            "Davidson: no start vector, or an empty problem".into(),
        ));
    }
    if start.iter().any(|v| v.len() != dim) {
        return Err(FerricError::General(
            "Davidson: the start vectors differ in length".into(),
        ));
    }
    Ok(dim)
}

/// The lowest eigenpairs of the symmetric operator `op`, from the span of
/// `start` (any non-zero vectors; they are orthonormalized here, and those that
/// do not fit the subspace are left out).
///
/// The operator is symmetric to rounding, or to the accuracy of its own inner
/// iteration: only one triangle of the projected matrix is formed. The
/// convergence test uses the true residual either way.
///
/// Memory: `V` and `A V` at `opts.tier`, `max_space` vectors each
/// ([`VecHistory::capacity_elems`]),
/// plus, in memory, two vectors per tracked root and one for the projection,
/// or `keep` vectors during a restart in place of the projection.
///
/// **Every pair.** `n_roots ≥ dim` is not iterated: the matrix is assembled from
/// `dim` products, as many vectors at once as `start` has, and diagonalized
/// densely. `start` decides nothing else then, so a symmetry block it misses is
/// found all the same; the preconditioner and the subspace settings are unused.
/// The residuals are the true ones and count as in an iterated solve that filled
/// the space: above the tolerance they are accepted only with
/// [`accept_full_space`](SymmetricOptions::accept_full_space). Memory:
/// [`whole_space_peak_elems`](crate::whole_space_peak_elems), at any tier. A
/// large fraction of the pairs is usually better dense as well
/// ([`dense_from_operator`](crate::dense_from_operator)); that is the caller's
/// choice.
///
/// # Errors
///
/// A failed or non-finite product, a refusal by
/// [`check_ritz`](SymmetricOperator::check_ritz), a failed LAPACK call or
/// scratch file, and unusable start vectors. Not converging is an
/// [`Outcome`], not an error.
pub fn davidson_symmetric<O, P>(
    op: &mut O,
    precond: &P,
    start: Vec<Vec<f64>>,
    opts: &SymmetricOptions,
) -> Result<Outcome, FerricError>
where
    O: SymmetricOperator + ?Sized,
    P: Preconditioner + ?Sized,
{
    solve(op, precond, start, opts, None)
}

/// [`davidson_symmetric`] that goes on, once, with the limits `extension`
/// instead of stopping at the iteration cap: the same solve on the same
/// subspace, so nothing computed is lost. A solve that converges or stalls
/// within the first limits is [`davidson_symmetric`]'s bit for bit. Larger
/// limits do not help the other stalls, which end the solve as before.
/// [`RitzPairs::extended`] says whether the extension was used.
///
/// Memory: at most [`Extension::peak_elems`], which the caller checks against
/// its budget.
///
/// # Errors
///
/// As [`davidson_symmetric`].
pub fn davidson_symmetric_extended<O, P>(
    op: &mut O,
    precond: &P,
    start: Vec<Vec<f64>>,
    opts: &SymmetricOptions,
    extension: Extension,
) -> Result<Outcome, FerricError>
where
    O: SymmetricOperator + ?Sized,
    P: Preconditioner + ?Sized,
{
    solve(op, precond, start, opts, Some(extension))
}

/// All `dim` roots, from one dense solve.
fn every_root<O: SymmetricOperator + ?Sized>(
    op: &mut O,
    dim: usize,
    block: usize,
    opts: &SymmetricOptions,
) -> Result<Outcome, FerricError> {
    let all = WholeSpace::solve("Davidson", op, dim, block)?;
    op.check_ritz(&all.values)?;
    let picks: Vec<usize> = (0..dim)
        .filter(|&k| opts.root_floor.is_none_or(|f| all.values[k] > f))
        .collect();
    let below_floor = below(&all.values, opts.root_floor);
    let pairs = RitzPairs {
        below_floor,
        ..all.into_pairs(&picks, |t, r| op.residual_norm(t, r))
    };
    let reason = if picks.len() < dim {
        Stall::TooFewRoots {
            found: picks.len(),
            wanted: dim,
        }
    } else if opts.accept_full_space || pairs.residuals.iter().all(|&n| n <= opts.conv_tol) {
        return Ok(Outcome::Converged(pairs, ConvergedBy::FullSpace));
    } else {
        Stall::NoNewDirection { space: dim, dim }
    };
    Ok(Outcome::Unconverged(Unconverged {
        reason,
        best: pairs,
        conv_tol: opts.conv_tol,
    }))
}

fn solve<O, P>(
    op: &mut O,
    precond: &P,
    start: Vec<Vec<f64>>,
    opts: &SymmetricOptions,
    mut extension: Option<Extension>,
) -> Result<Outcome, FerricError>
where
    O: SymmetricOperator + ?Sized,
    P: Preconditioner + ?Sized,
{
    let dim = dimension(&start)?;
    if opts.n_roots >= dim {
        return every_root(op, dim, start.len(), opts);
    }
    let n_roots = opts.n_roots;
    let n_track = opts.n_track.clamp(n_roots, dim);
    let (keep, mut max_space) = opts.sizes(dim);
    let mut max_iter = opts.max_iter;

    let mut sub = Subspace::new(max_space, dim, opts.tier)?;
    let seed = sub.orthonormalize(start, opts.null_direction, max_space)?;
    if seed.is_empty() {
        return Err(FerricError::General(
            "Davidson: the start vectors are zero or not finite".into(),
        ));
    }
    let mut count = Counters {
        products: seed.len(),
        ..Counters::default()
    };
    sub.extend(op, seed)?;

    loop {
        count.iterations += 1;
        let ritz = sub.ritz()?;
        op.check_ritz(&ritz.values)?;
        let mut roots = Tracked::form(op, &sub, &ritz, n_track, opts.root_floor)?;
        let space = sub.len();
        let found = roots.theta.len();
        if found >= n_roots {
            // Written so that a NaN norm is not converged.
            let by_residual = (0..found).all(|k| roots.norms[k] <= opts.tol(k));
            let by = if by_residual {
                Some(ConvergedBy::Residual)
            } else if opts.accept_full_space && space == dim {
                Some(ConvergedBy::FullSpace)
            } else {
                None
            };
            if let Some(by) = by {
                return Ok(Outcome::Converged(roots.into_pairs(n_roots, count), by));
            }
        }
        if count.iterations >= max_iter {
            if let Some(more) = extension.take() {
                max_iter = more.max_iter;
                if more.max_space.min(dim) > max_space {
                    max_space = more.max_space.min(dim);
                    sub.grow(max_space)?;
                }
                count.extended = true;
            }
        }
        if count.iterations >= max_iter {
            return Ok(roots.stopped(Stall::MaxIterations, n_roots, count, opts.conv_tol));
        }
        if opts.restart == Restart::FillThenCollapse && space >= max_space && space < dim {
            sub.collapse(&ritz, keep)?;
            count.restarts += 1;
            continue;
        }

        let corrections = roots.corrections(precond, opts);
        let overflow = space + corrections.len() > max_space && space < dim;
        if opts.restart == Restart::CollapseThenExpand && overflow {
            sub.collapse(&ritz, keep.min(space))?;
            count.restarts += 1;
        }
        let room = match opts.restart {
            Restart::ExpandThenCollapse => max_space - keep.min(space),
            _ => max_space - sub.len(),
        };
        let new = sub.orthonormalize(corrections, opts.null_direction, room)?;
        if new.is_empty() {
            let reason = if found < n_roots {
                Stall::TooFewRoots {
                    found,
                    wanted: n_roots,
                }
            } else {
                Stall::NoNewDirection {
                    space: sub.len(),
                    dim,
                }
            };
            return Ok(roots.stopped(reason, n_roots, count, opts.conv_tol));
        }
        if sub.len() + new.len() > max_space {
            sub.collapse(&ritz, keep.min(space))?;
            count.restarts += 1;
        }
        count.products += new.len();
        sub.extend(op, new)?;
    }
}
