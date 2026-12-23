//! Element-wise passes over long vectors. Each element is computed on its own,
//! so the split over threads cannot change a result.

use ferric_tensors::store::LaneDot;
use rayon::prelude::*;

/// Elements per task; a shorter vector runs on the calling thread.
const TILE: usize = 1 << 15;

/// `f(&mut y_i, x_i)` for every element.
pub(crate) fn zip_apply(y: &mut [f64], x: &[f64], f: impl Fn(&mut f64, f64) + Sync) {
    debug_assert_eq!(y.len(), x.len());
    let tile = |(yc, xc): (&mut [f64], &[f64])| {
        for (a, &b) in yc.iter_mut().zip(xc) {
            f(a, b);
        }
    };
    if y.len() <= TILE {
        tile((y, x));
    } else {
        y.par_chunks_mut(TILE)
            .zip(x.par_chunks(TILE))
            .for_each(tile);
    }
}

/// `y += alpha x`.
pub(crate) fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    zip_apply(y, x, |a, b| *a += alpha * b);
}

/// `y /= s`.
pub(crate) fn divide(y: &mut [f64], s: f64) {
    let tile = |yc: &mut [f64]| yc.iter_mut().for_each(|a| *a /= s);
    if y.len() <= TILE {
        tile(y);
    } else {
        y.par_chunks_mut(TILE).for_each(tile);
    }
}

/// `‖x‖₂`.
pub(crate) fn norm(x: &[f64]) -> f64 {
    LaneDot::dot(x, x).sqrt()
}
