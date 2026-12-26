//! The incomplete pivoted Cholesky decomposition behind the sets this crate
//! derives from other sets ([`super::acd`], [`super::shell_choice`]): one
//! residual diagonal, one vector per function taken into the space.

/// Pivots within this relative distance of the largest are ties; the first
/// one wins, so rounding does not choose.
const TIE: f64 = 1e-10;

/// A residual below this fraction of its starting value is rounding: the
/// function is already in the space.
pub(super) const DEPENDENT: f64 = 1e-13;

/// The first index whose value is the largest up to [`TIE`], and that value.
/// `None` when no value is positive.
pub(super) fn first_largest(values: impl Iterator<Item = f64> + Clone) -> Option<(usize, f64)> {
    let max = values.clone().fold(0.0, f64::max);
    values
        .enumerate()
        .find(|&(_, v)| max > 0.0 && v >= max * (1.0 - TIE))
}

/// The decomposition of a positive semidefinite matrix, a pivot at a time.
pub(super) struct Residual {
    initial: Vec<f64>,
    /// The diagonal of what the space taken so far leaves.
    pub(super) diagonal: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

impl Residual {
    /// Nothing taken yet; `diagonal` is that of the matrix.
    pub(super) fn new(diagonal: Vec<f64>) -> Self {
        Self {
            initial: diagonal.clone(),
            diagonal,
            vectors: Vec::new(),
        }
    }

    /// Take function `k`, whose column of the matrix is `column()`, into the
    /// space. A function the space already holds adds nothing.
    pub(super) fn eliminate(&mut self, k: usize, column: impl FnOnce() -> Vec<f64>) {
        if self.diagonal[k] <= DEPENDENT * self.initial[k] {
            return;
        }
        let mut v = column();
        for u in &self.vectors {
            let f = u[k];
            v.iter_mut().zip(u).for_each(|(x, y)| *x -= f * y);
        }
        let scale = 1.0 / self.diagonal[k].sqrt();
        for (x, d) in v.iter_mut().zip(&mut self.diagonal) {
            *x *= scale;
            *d = (*d - *x * *x).max(0.0);
        }
        self.vectors.push(v);
    }
}
