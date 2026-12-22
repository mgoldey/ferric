//! The orthonormal subspace `V` of a symmetric solve, its images `A V` and the
//! projected matrix `G = Vᵀ A V`.

use crate::davidson::NullDirection;
use crate::operator::BlockOperator;
use crate::vecops::{axpy, divide, norm};
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};
use ndarray::{s, Array2, ArrayView2};

/// `V` and `A V` as two [`VecHistory`]s (slot `k` holds vector `k`; the capacity
/// is never exceeded and a collapse rewrites both from slot 0), and `G`.
pub(crate) struct Subspace {
    v: VecHistory,
    av: VecHistory,
    /// Column `j` holds `v_i · A v_j` for `i ≤ j`: `A` is symmetric, so one
    /// triangle is all of `G`.
    g: Vec<Vec<f64>>,
}

/// The eigenpairs of `G`: values ascending, coefficients in the columns.
pub(crate) struct Ritz {
    pub values: Vec<f64>,
    pub vectors: Array2<f64>,
}

const V: &str = "Davidson subspace V";
const AV: &str = "Davidson products AV";

impl Subspace {
    pub fn new(capacity: usize, dim: usize, tier: Tier) -> Result<Self, FerricError> {
        Ok(Self {
            v: VecHistory::new(capacity, dim, V, tier)?,
            av: VecHistory::new(capacity, dim, AV, tier)?,
            g: Vec::new(),
        })
    }

    /// Room for `capacity` vectors, keeping those held. One history at a time,
    /// so the copy beside the larger pair is never more than one of the former
    /// size.
    pub fn grow(&mut self, capacity: usize) -> Result<(), FerricError> {
        let mut x = vec![0.0; self.v.dim()];
        for (h, what) in [(&mut self.v, V), (&mut self.av, AV)] {
            let mut larger = VecHistory::new(capacity, h.dim(), what, h.tier())?;
            for k in 0..h.len() {
                h.read(k, &mut x)?;
                larger.push(&x)?;
            }
            *h = larger;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.v.len()
    }

    fn slots(&self) -> Vec<usize> {
        (0..self.len()).collect()
    }

    /// Apply `op` to the orthonormal vectors `new` and append them with their
    /// images.
    pub fn extend<O: BlockOperator + ?Sized>(
        &mut self,
        op: &mut O,
        new: Vec<Vec<f64>>,
    ) -> Result<(), FerricError> {
        if self.len() + new.len() > self.v.capacity() {
            return Err(FerricError::General(format!(
                "Davidson: {} vectors do not fit a subspace of {} holding {}",
                new.len(),
                self.v.capacity(),
                self.len()
            )));
        }
        let refs: Vec<&[f64]> = new.iter().map(Vec::as_slice).collect();
        let images = op.apply(&refs)?;
        drop(refs);
        if images.len() != new.len() || images.iter().any(|a| a.len() != self.v.dim()) {
            return Err(FerricError::General(format!(
                "Davidson: the operator returned {} images (lengths {:?}) for {} vectors of {}",
                images.len(),
                images.iter().map(Vec::len).collect::<Vec<_>>(),
                new.len(),
                self.v.dim()
            )));
        }
        for (v, av) in new.into_iter().zip(images) {
            self.v.push(&v)?;
            self.project_image(&av)?;
            self.av.push(&av)?;
        }
        Ok(())
    }

    /// The next column of `G`, from the image of its vector (already in `V`).
    fn project_image(&mut self, av: &[f64]) -> Result<(), FerricError> {
        let upto: Vec<usize> = (0..=self.g.len()).collect();
        let col = self.v.dots_with(&upto, av)?;
        if col.iter().any(|x| !x.is_finite()) {
            return Err(FerricError::General(
                "Davidson: the operator returned a vector that is not finite".into(),
            ));
        }
        self.g.push(col);
        Ok(())
    }

    /// Rayleigh–Ritz on the subspace.
    pub fn ritz(&self) -> Result<Ritz, FerricError> {
        let m = self.g.len();
        let g = Array2::from_shape_fn((m, m), |(i, j)| self.g[i.max(j)][i.min(j)]);
        let (values, vectors) = eigh_dc(&g, Uplo::Upper).map_err(|e| {
            FerricError::Lapack(format!("Davidson: subspace diagonalization failed: {e}"))
        })?;
        Ok(Ritz { values, vectors })
    }

    /// `(V y, A V y)` for the columns `y`.
    pub fn combine(
        &self,
        y: ArrayView2<'_, f64>,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), FerricError> {
        let slots = self.slots();
        let of = |h: &VecHistory| -> Result<Vec<Vec<f64>>, FerricError> {
            let mut out = vec![vec![0.0; h.dim()]; y.ncols()];
            h.combine_block(y, &slots, &mut out)?;
            Ok(out)
        };
        Ok((of(&self.v)?, of(&self.av)?))
    }

    /// Replace the subspace by its lowest `keep` Ritz vectors (orthonormal,
    /// since the coefficients are). Their images are the same combinations of
    /// the stored ones, so this costs no product.
    pub fn collapse(&mut self, ritz: &Ritz, keep: usize) -> Result<(), FerricError> {
        let y = ritz.vectors.slice(s![.., ..keep]);
        let slots = self.slots();
        for h in [&mut self.v, &mut self.av] {
            let mut out = vec![vec![0.0; h.dim()]; keep];
            h.combine_block(y, &slots, &mut out)?;
            h.clear();
            for x in out {
                h.push(&x)?;
            }
        }
        self.g.clear();
        let mut av = vec![0.0; self.av.dim()];
        for k in 0..keep {
            self.av.read(k, &mut av)?;
            self.project_image(&av)?;
        }
        Ok(())
    }

    /// The first `limit` new directions among `candidates`: each is normalized
    /// after two Gram–Schmidt passes against the subspace and the directions
    /// already taken, and dropped when `null` calls what is left spanned.
    pub fn orthonormalize(
        &self,
        candidates: Vec<Vec<f64>>,
        null: NullDirection,
        limit: usize,
    ) -> Result<Vec<Vec<f64>>, FerricError> {
        let slots = self.slots();
        let mut kept: Vec<Vec<f64>> = Vec::new();
        let mut projection = vec![0.0; if slots.is_empty() { 0 } else { self.v.dim() }];
        for mut c in candidates {
            if kept.len() == limit {
                break;
            }
            let before = norm(&c);
            if !(before.is_finite() && before > 0.0) {
                continue;
            }
            for _ in 0..2 {
                if !slots.is_empty() {
                    let p = self.v.dots_with(&slots, &c)?;
                    self.v.combine(&p, &slots, &mut projection)?;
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
}
