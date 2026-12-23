//! The inner solve of the second-order SCF steps, `H κ = −g`.

use ferric_core::FerricError;
use ferric_solve::space::{divide_blocks, max_abs_blocks, Blocks};
use ferric_solve::{pcg, LinearOutcome, Residual, Rules};
use ndarray::Array2;

/// Conjugate gradients for `H κ = −g` over `N` rotation blocks from `start`,
/// preconditioned with the gaps `diag`, until `max|r| < conv`.
///
/// The step is an inexact Newton step: the caller decides what a capped solve
/// or a direction refused by `curvature` (`pᵀ H p` → whether to step along `p`)
/// means for it. The SCF's own convergence test never reads this residual.
pub(crate) fn solve_newton_system<const N: usize>(
    mut hvp: impl FnMut(&[Array2<f64>; N]) -> Result<[Array2<f64>; N], FerricError>,
    g: [&Array2<f64>; N],
    diag: [&Array2<f64>; N],
    start: [Array2<f64>; N],
    (max_iter, conv): (usize, f64),
    curvature: impl Fn(f64) -> bool,
) -> Result<LinearOutcome<[Array2<f64>; N]>, FerricError> {
    pcg(
        &Blocks::new(),
        |p: &[Array2<f64>; N], hp: &mut [Array2<f64>; N]| {
            *hp = hvp(p)?;
            Ok(())
        },
        |r: &[Array2<f64>; N], z: &mut [Array2<f64>; N]| divide_blocks(r, &diag, z),
        g.map(|g| -g),
        Some(start),
        Rules {
            max_iter,
            stop: |r: &[Array2<f64>; N], _| {
                let size = max_abs_blocks(r);
                Residual {
                    size,
                    met: size < conv,
                }
            },
            curvature: |_: &[Array2<f64>; N], _: &[Array2<f64>; N], php| curvature(php),
        },
    )
}
