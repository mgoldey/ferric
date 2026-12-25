//! The orthonormal basis `V` of a subspace solver with the images of its
//! vectors under any number of operators, and the projected matrices
//! `Vᵀ A V`. The solvers whose operator is not symmetric, or that need two
//! images per vector, are built on it.

use crate::davidson::NullDirection;
use crate::operator::{to_columns, BlockOperator};
use crate::vecops::{axpy, divide, norm};
use crate::RitzPairs;
use ferric_core::davidson::DavidsonOutcome;
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};
use ndarray::{s, Array1, Array2, ArrayView2};

/// `V` and its images as [`VecHistory`]s: slot `k` of each belongs to vector
/// `k`, the capacity is never exceeded, and a collapse rewrites all of them
/// from slot 0.
pub(crate) struct Basis {
    who: &'static str,
    v: VecHistory,
    images: Vec<VecHistory>,
    /// `Vᵀ A V` in full (no symmetry assumed), one per image.
    projected: Vec<Array2<f64>>,
}

impl Basis {
    /// An empty basis for `who` (named in its errors) with `n_images` images
    /// per vector.
    pub fn new(
        who: &'static str,
        capacity: usize,
        dim: usize,
        n_images: usize,
        tier: Tier,
    ) -> Result<Self, FerricError> {
        let history = |what: &str| VecHistory::new(capacity, dim, &format!("{who} {what}"), tier);
        Ok(Self {
            who,
            v: history("subspace")?,
            images: (0..n_images)
                .map(|_| history("products"))
                .collect::<Result<_, _>>()?,
            projected: vec![Array2::zeros((0, 0)); n_images],
        })
    }

    pub fn len(&self) -> usize {
        self.v.len()
    }

    /// Vectors that still fit.
    pub fn room(&self) -> usize {
        self.v.capacity() - self.len()
    }

    /// `Vᵀ A V` for image `i`.
    pub fn projected(&self, i: usize) -> &Array2<f64> {
        &self.projected[i]
    }

    /// Append the orthonormal vectors `new`; `images[i]` holds their images
    /// under operator `i`.
    pub fn extend(
        &mut self,
        new: &[Vec<f64>],
        images: &[Vec<Vec<f64>>],
    ) -> Result<(), FerricError> {
        if new.len() > self.room() || images.len() != self.images.len() {
            return Err(FerricError::General(format!(
                "{}: {} vectors with {} sets of products do not fit a subspace of {} holding {} \
                 with {} sets",
                self.who,
                new.len(),
                images.len(),
                self.v.capacity(),
                self.len(),
                self.images.len()
            )));
        }
        let old = self.len();
        for v in new {
            self.v.push(v)?;
        }
        for (h, block) in self.images.iter_mut().zip(images) {
            check_images(self.who, block, new.len(), h.dim())?;
            for a in block {
                h.push(a)?;
            }
        }
        self.project(old)
    }

    /// Extend the projected matrices from `old` vectors to all of them.
    fn project(&mut self, old: usize) -> Result<(), FerricError> {
        let m = self.len();
        let all: Vec<usize> = (0..m).collect();
        let mut buf = vec![0.0; self.v.dim()];
        for (h, g) in self.images.iter().zip(&mut self.projected) {
            let mut next = Array2::<f64>::zeros((m, m));
            next.slice_mut(s![..old, ..old])
                .assign(&g.slice(s![..old, ..old]));
            for j in old..m {
                h.read(j, &mut buf)?;
                let col = Array1::from(self.v.dots_with(&all, &buf)?);
                next.column_mut(j).assign(&col);
            }
            for i in old..m {
                self.v.read(i, &mut buf)?;
                let row = Array1::from(h.dots_with(&all[..old], &buf)?);
                next.slice_mut(s![i, ..old]).assign(&row);
            }
            if next.iter().any(|x| !x.is_finite()) {
                return Err(not_finite(self.who));
            }
            *g = next;
        }
        Ok(())
    }

    /// `V y` for the columns `y`.
    pub fn combine(&self, y: ArrayView2<'_, f64>) -> Result<Vec<Vec<f64>>, FerricError> {
        combine(&self.v, y)
    }

    /// `A V y` for image `i` and the columns `y`.
    pub fn combine_image(
        &self,
        i: usize,
        y: ArrayView2<'_, f64>,
    ) -> Result<Vec<Vec<f64>>, FerricError> {
        combine(&self.images[i], y)
    }

    /// `v_i · x` for the vectors `from..`.
    pub fn dots_from(&self, from: usize, x: &[f64]) -> Result<Vec<f64>, FerricError> {
        let slots: Vec<usize> = (from..self.len()).collect();
        self.v.dots_with(&slots, x)
    }

    /// Replace the basis by the combinations `coefficients`, each a column of
    /// orthonormal coefficients. The images are the same combinations of the
    /// stored ones, so this costs no product.
    pub fn collapse(&mut self, coefficients: &[Vec<f64>]) -> Result<(), FerricError> {
        let y = to_columns(self.len(), coefficients);
        for h in std::iter::once(&mut self.v).chain(&mut self.images) {
            let out = combine(h, y.view())?;
            h.clear();
            for x in &out {
                h.push(x)?;
            }
        }
        self.project(0)
    }

    /// [`orthonormalize`] against this basis.
    pub fn orthonormalize(
        &self,
        candidates: impl IntoIterator<Item = Vec<f64>>,
        null: NullDirection,
        limit: usize,
    ) -> Result<Vec<Vec<f64>>, FerricError> {
        orthonormalize(Some(&self.v), candidates, null, limit)
    }
}

/// The combinations of the vectors in `h` with the coefficients in the columns
/// of `y`.
pub(crate) fn combine(
    h: &VecHistory,
    y: ArrayView2<'_, f64>,
) -> Result<Vec<Vec<f64>>, FerricError> {
    let slots: Vec<usize> = (0..h.len()).collect();
    let mut out = vec![vec![0.0; h.dim()]; y.ncols()];
    h.combine_block(y, &slots, &mut out)?;
    Ok(out)
}

/// The first `limit` new directions among `candidates`: each is normalized
/// after two Gram–Schmidt passes against `basis` and the directions already
/// taken, and dropped when `null` calls what is left spanned.
pub(crate) fn orthonormalize(
    basis: Option<&VecHistory>,
    candidates: impl IntoIterator<Item = Vec<f64>>,
    null: NullDirection,
    limit: usize,
) -> Result<Vec<Vec<f64>>, FerricError> {
    let basis = basis.filter(|v| !v.is_empty());
    let slots: Vec<usize> = (0..basis.map_or(0, VecHistory::len)).collect();
    let mut projection = vec![0.0; basis.map_or(0, VecHistory::dim)];
    let mut kept: Vec<Vec<f64>> = Vec::new();
    for mut c in candidates {
        if kept.len() == limit {
            break;
        }
        let before = norm(&c);
        if !(before.is_finite() && before > 0.0) {
            continue;
        }
        for _ in 0..2 {
            if let Some(v) = basis {
                let p = v.dots_with(&slots, &c)?;
                v.combine(&p, &slots, &mut projection)?;
                axpy(-1.0, &projection, &mut c);
            }
            for k in &kept {
                let p = LaneDot::dot(k, &c);
                axpy(-p, k, &mut c);
            }
        }
        let after = norm(&c);
        if null.is_new(before, after) {
            divide(&mut c, after);
            kept.push(c);
        }
    }
    Ok(kept)
}

/// The caller's `start` vectors of length `dim` made orthonormal, at most
/// `limit` of them; an error when none is usable.
pub(crate) fn start_vectors(
    who: &str,
    start: Vec<Vec<f64>>,
    dim: usize,
    limit: usize,
) -> Result<Vec<Vec<f64>>, FerricError> {
    if start.iter().any(|v| v.len() != dim) {
        return Err(FerricError::General(format!(
            "{who}: a start vector does not have the problem's length {dim}"
        )));
    }
    let start = orthonormalize(None, start, NullDirection::Relative(1e-10), limit)?;
    if start.is_empty() {
        return Err(FerricError::General(format!(
            "{who}: the start vectors are zero or not finite"
        )));
    }
    Ok(start)
}

/// [`orthonormalize`] against `basis` for a whole block at once: the new
/// directions among `candidates` (finite), at most `limit`.
///
/// Twice, the block is projected against the basis by GEMMs over `panel` basis
/// vectors ([`VecHistory::project_out`]), and then its vectors against each
/// other, one by one, and normalized. A vector is dropped when `null` calls what
/// both rounds leave of it spanned. The second round is what makes a direction
/// orthogonal to the basis when the first left little of it inside its block.
pub(crate) fn orthonormalize_block(
    basis: &VecHistory,
    panel: usize,
    candidates: &[Vec<f64>],
    null: NullDirection,
    limit: usize,
) -> Result<Vec<Vec<f64>>, FerricError> {
    let dim = basis.dim();
    let mut x = Vec::with_capacity(candidates.len() * dim);
    // Per row of `x`: the candidate's length, and the part of it the rounds so
    // far have left.
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for c in candidates {
        let before = norm(c);
        if before > 0.0 {
            x.extend_from_slice(c);
            kept.push((before, 1.0));
        }
    }
    for _ in 0..2 {
        basis.project_out(panel, &mut x)?;
        let rows = std::mem::take(&mut kept);
        for (i, (before, left)) in rows.into_iter().enumerate() {
            let k = kept.len();
            if k == limit {
                break;
            }
            x.copy_within(i * dim..(i + 1) * dim, k * dim);
            let (done, rest) = x.split_at_mut(k * dim);
            let c = &mut rest[..dim];
            for q in done.chunks_exact(dim) {
                let p = LaneDot::dot(q, c);
                axpy(-p, q, c);
            }
            let length = norm(c);
            let left = left * length;
            if null.is_new(before, left) {
                divide(c, length);
                kept.push((before, left));
            }
        }
        x.truncate(kept.len() * dim);
    }
    Ok(x.chunks_exact(dim.max(1)).map(<[f64]>::to_vec).collect())
}

/// Apply `op` to `x`, checking what comes back.
pub(crate) fn apply<O: BlockOperator + ?Sized>(
    who: &str,
    op: &mut O,
    x: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, FerricError> {
    let refs: Vec<&[f64]> = x.iter().map(Vec::as_slice).collect();
    let out = op.apply(&refs)?;
    check_images(who, &out, x.len(), x.first().map_or(0, Vec::len))?;
    Ok(out)
}

fn check_images(
    who: &str,
    images: &[Vec<f64>],
    count: usize,
    dim: usize,
) -> Result<(), FerricError> {
    if images.len() != count || images.iter().any(|a| a.len() != dim) {
        return Err(FerricError::General(format!(
            "{who}: the operator returned {} images (lengths {:?}) for {count} vectors of {dim}",
            images.len(),
            images.iter().map(Vec::len).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

pub(crate) fn not_finite(who: &str) -> FerricError {
    FerricError::General(format!(
        "{who}: the operator returned a vector that is not finite"
    ))
}

impl RitzPairs {
    /// The vectors, each of length `dim`, as the columns of a matrix.
    pub fn columns(&self, dim: usize) -> Array2<f64> {
        to_columns(dim, &self.vectors)
    }

    /// The record the response drivers use, with the vectors as columns.
    pub fn into_response_outcome(self, dim: usize) -> DavidsonOutcome {
        DavidsonOutcome {
            vectors: self.columns(dim),
            eigenvalues: Array1::from(self.eigenvalues),
            nonpositive: self.below_floor,
            residuals: self.residuals,
            iterations: self.iterations,
            products: self.products,
        }
    }
}
