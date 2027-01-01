//! Greedy pivoted Cholesky, and the non-iterative Cholesky localization of
//! Aquilante, Pedersen, Sánchez de Merás and Koch (2006).

use ferric_core::FerricError;
use ndarray::{s, Array2};

/// Relative width inside which residual diagonals count as TIED in
/// [`pivoted_cholesky_order`]. Symmetry-equivalent candidates tie exactly in
/// exact arithmetic but differ in the last bits under any change of
/// summation order (e.g. the Stage-B1 Cholesky vs LU solve); without a
/// tolerance the pivot then follows rounding noise.
pub const PIVOT_TIE_RTOL: f64 = 1e-12;

/// Index of the pivot: the LOWEST index whose residual diagonal is within
/// [`PIVOT_TIE_RTOL`] (relative) of the maximum, so near-ties are broken
/// deterministically by position rather than by rounding.
pub fn select_pivot(d: &[f64]) -> (usize, f64) {
    assert!(
        d.iter().all(|x| !x.is_nan()),
        "NaN in pivoted Cholesky diagonal"
    );
    let dmax = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let floor = dmax - PIVOT_TIE_RTOL * dmax.abs();
    let j = d.iter().position(|&x| x >= floor).expect("empty diagonal");
    (j, d[j])
}

/// Greedy pivoted Cholesky of a PSD matrix to `rank` columns: the pivot
/// indices and `Lᵀ`, shape `(rank, n)`, with `L Lᵀ ≈ m`. Near-ties (within
/// [`PIVOT_TIE_RTOL`] relative) go to the lowest index.
pub fn pivoted_cholesky(
    m: &Array2<f64>,
    rank: usize,
) -> Result<(Vec<usize>, Array2<f64>), FerricError> {
    let n = m.nrows();
    let mut d: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
    let mut l = Array2::<f64>::zeros((rank, n));
    let mut piv = Vec::with_capacity(rank);
    for k in 0..rank {
        let (j, dj) = select_pivot(&d);
        if dj <= 0.0 {
            return Err(FerricError::General(format!(
                "pivoted Cholesky broke down at k={k}"
            )));
        }
        piv.push(j);
        let ljk_prev = l.slice(s![..k, j]).to_owned();
        let mrow = m.row(j).to_owned();
        let proj = l.slice(s![..k, ..]).t().dot(&ljk_prev);
        let scale = 1.0 / dj.sqrt();
        for c in 0..n {
            l[(k, c)] = (mrow[c] - proj[c]) * scale;
        }
        for c in 0..n {
            d[c] -= l[(k, c)] * l[(k, c)];
        }
        for &p in &piv {
            d[p] = f64::NEG_INFINITY;
        }
    }
    Ok((piv, l))
}

/// The pivot indices of [`pivoted_cholesky`].
pub fn pivoted_cholesky_order(m: &Array2<f64>, rank: usize) -> Result<Vec<usize>, FerricError> {
    Ok(pivoted_cholesky(m, rank)?.0)
}

/// Cholesky orbitals of the space spanned by the orthonormal columns of `c`:
/// the pivoted Cholesky factor of the density `C Cᵀ`. `L = C Q` with `Q`
/// orthogonal, so the orbitals are orthonormal and span the same space.
pub fn cholesky_localize(c: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    if c.ncols() == 0 {
        return Ok(c.clone());
    }
    let (_, lt) = pivoted_cholesky(&c.dot(&c.t()), c.ncols())?;
    Ok(lt.t().as_standard_layout().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_orbitals_are_a_rotation_of_the_input() {
        let a = Array2::from_shape_fn((7, 3), |(i, j)| (((i * i + 1) * (j + 1)) as f64).cos());
        // Gram-Schmidt: orthonormal columns
        let mut c = a.clone();
        for j in 0..3 {
            for k in 0..j {
                let p = c.column(k).dot(&c.column(j));
                let ck = c.column(k).to_owned();
                c.column_mut(j).scaled_add(-p, &ck);
            }
            let n = c.column(j).dot(&c.column(j)).sqrt();
            c.column_mut(j).mapv_inplace(|x| x / n);
        }
        let dev = |m: Array2<f64>| m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(dev(c.t().dot(&c) - Array2::<f64>::eye(3)) < 1e-12);
        let l = cholesky_localize(&c).unwrap();
        let q = c.t().dot(&l);
        assert!(dev(q.t().dot(&q) - Array2::<f64>::eye(3)) < 1e-12);
        assert!(dev(c.dot(&q) - l) < 1e-12);
    }
}
