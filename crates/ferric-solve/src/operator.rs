//! What a solver asks of the linear operator.

use crate::vecops::norm;
use ferric_core::FerricError;
use ndarray::Array2;

/// A linear operator applied to a block of vectors at a time, so that one whose
/// cost is a shared pass (integrals, a grid) pays it once per block.
pub trait BlockOperator {
    /// The image of every vector of `x`, in order.
    ///
    /// # Errors
    ///
    /// Whatever the product fails with; the solver stops and returns it.
    fn apply(&mut self, x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>;
}

/// A symmetric operator, with the two things a symmetric eigenproblem may
/// define for itself. Both have defaults.
pub trait SymmetricOperator: BlockOperator {
    /// The norm in which the residual `r = A x − θ x` is reported and converged.
    fn residual_norm(&self, theta: f64, r: &[f64]) -> f64 {
        let _ = theta;
        norm(r)
    }

    /// Refuse a spectrum: called with every Ritz value (ascending) of each
    /// iteration.
    ///
    /// # Errors
    ///
    /// The refusal, which the solver returns.
    fn check_ritz(&self, theta: &[f64]) -> Result<(), FerricError> {
        let _ = theta;
        Ok(())
    }
}

/// A closure over slices as an operator.
pub struct FnOperator<F>(F);

impl<F> FnOperator<F>
where
    F: FnMut(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>,
{
    /// Wrap `f`, which returns one image per vector.
    pub fn new(f: F) -> Self {
        Self(f)
    }
}

impl<F> BlockOperator for FnOperator<F>
where
    F: FnMut(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>,
{
    fn apply(&mut self, x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
        (self.0)(x)
    }
}

impl<F> SymmetricOperator for FnOperator<F> where
    F: FnMut(&[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError>
{
}

/// A closure from the columns of a matrix to the columns of its product as an
/// operator.
pub struct MatrixOperator<F>(F);

impl<F> MatrixOperator<F>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    /// Wrap `f`, which returns a matrix of its argument's shape.
    pub fn new(f: F) -> Self {
        Self(f)
    }
}

impl<F> BlockOperator for MatrixOperator<F>
where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    fn apply(&mut self, x: &[&[f64]]) -> Result<Vec<Vec<f64>>, FerricError> {
        let dim = x.first().map_or(0, |v| v.len());
        Ok(columns_to_vecs(&(self.0)(&to_columns(dim, x))?))
    }
}

impl<F> SymmetricOperator for MatrixOperator<F> where
    F: FnMut(&Array2<f64>) -> Result<Array2<f64>, FerricError>
{
}

/// The vectors, all of length `dim`, as the columns of a matrix.
pub(crate) fn to_columns<V: AsRef<[f64]>>(dim: usize, x: &[V]) -> Array2<f64> {
    let mut m = Array2::zeros((dim, x.len()));
    for (mut col, v) in m.columns_mut().into_iter().zip(x) {
        for (a, &b) in col.iter_mut().zip(v.as_ref()) {
            *a = b;
        }
    }
    m
}

/// The columns of `m`, one vector each.
pub(crate) fn columns_to_vecs(m: &Array2<f64>) -> Vec<Vec<f64>> {
    m.columns().into_iter().map(|c| c.to_vec()).collect()
}
