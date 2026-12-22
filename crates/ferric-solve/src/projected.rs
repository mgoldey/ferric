//! Rayleigh–Ritz for a symmetric operator that can only be projected: the
//! caller gives `Vᵀ A V`, never `A V`.
//!
//! Then the residual `A x − θ x` cannot be formed. Its part inside the
//! subspace is zero for every Ritz pair of every subspace, so it says nothing,
//! and there is no correction to expand with. The pairs are eigenpairs only
//! when the subspace is the whole space, and only that is reported as such.

use crate::basis::orthonormalize;
use crate::operator::{columns_to_vecs, to_columns};
use crate::{dense_symmetric, DensePairs, NullDirection, Wanted};
use ferric_core::FerricError;
use ndarray::Array2;

/// What [`rayleigh_ritz`] ended with.
#[derive(Debug, Clone)]
#[must_use = "a truncated subspace gives Ritz pairs, not eigenpairs"]
pub enum Projected {
    /// The subspace was the whole space: these are the eigenpairs.
    Whole(DensePairs),
    /// The subspace was smaller: Ritz pairs of unknown error.
    Truncated {
        /// The Ritz pairs.
        pairs: DensePairs,
        /// Vectors in the subspace.
        space: usize,
        /// Dimension of the problem.
        dim: usize,
    },
}

/// The `wanted` Ritz pairs of the `dim`-dimensional operator whose projection
/// `Vᵀ A V` onto orthonormal columns `V` is `project`, on a subspace of `space`
/// vectors.
///
/// For `space ≥ dim` the subspace is the identity and `start` is not called.
/// Otherwise it is spanned by the columns `start` returns, completed with unit
/// vectors.
///
/// # Errors
///
/// A failed `start` or `project`, one of the wrong shape, a failed LAPACK call.
pub fn rayleigh_ritz<S, P>(
    dim: usize,
    space: usize,
    wanted: Wanted,
    start: S,
    project: P,
) -> Result<Projected, FerricError>
where
    S: FnOnce() -> Result<Array2<f64>, FerricError>,
    P: FnOnce(&Array2<f64>) -> Result<Array2<f64>, FerricError>,
{
    if space >= dim {
        let g = checked(project(&Array2::eye(dim))?, dim, dim, "projection")?;
        return Ok(Projected::Whole(dense_symmetric(g, wanted)?));
    }
    let start = start()?;
    let columns = start.ncols();
    let start = columns_to_vecs(&checked(start, dim, columns, "start")?);
    let unit = |i: usize| {
        let mut e = vec![0.0; dim];
        e[i] = 1.0;
        e
    };
    // Lazily: only as many unit vectors are made as it takes to fill the space.
    let candidates = start.into_iter().chain((0..dim).map(unit));
    let v = to_columns(
        dim,
        &orthonormalize(None, candidates, NullDirection::Relative(1e-10), space)?,
    );
    let g = checked(project(&v)?, v.ncols(), v.ncols(), "projection")?;
    let ritz = dense_symmetric(g, wanted)?;
    Ok(Projected::Truncated {
        pairs: DensePairs {
            vectors: v.dot(&ritz.vectors),
            eigenvalues: ritz.eigenvalues,
        },
        space: v.ncols(),
        dim,
    })
}

fn checked(
    m: Array2<f64>,
    rows: usize,
    columns: usize,
    what: &str,
) -> Result<Array2<f64>, FerricError> {
    if m.dim() != (rows, columns) {
        return Err(FerricError::General(format!(
            "Rayleigh-Ritz: the {what} is {:?}, not {:?}",
            m.dim(),
            (rows, columns)
        )));
    }
    Ok(m)
}
