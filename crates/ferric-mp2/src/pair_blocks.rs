//! Blocks of `(ia|jb)` from occupied-virtual factors, `g_i = B_iᵀ B`, on one
//! grid of right orbitals so that panels change no bit.

use ferric_tensors::grid::Grid;
use ndarray::Array2;

/// A signed RI factor of an interaction kernel that is not positive definite:
/// `K = B₊ᵀ B₊ − B₋ᵀ B₋`, i.e. the stacked factor `[B₊; B₋]` with the
/// signature `diag(+1, −1)`.
///
/// The terf kernel is the case in point. Its Fourier transform carries
/// `cos(k r0)` and is negative near `k r0 = π`, so its metric `(P|terf|Q)` is
/// indefinite and has no inverse square root ([`crate::metric::metric_inverse_sqrt`] refuses
/// it). Its fitted integrals are instead Coulomb RI minus terfc RI,
/// `(ia|terf|jb) ≈ (B_Cᵀ B_C − B_sᵀ B_s)_{ia,jb}`: `pos` is the Coulomb
/// `b_ov`, `neg` the terfc `b_ov`, both dressed by the Cholesky factor of their
/// own positive definite metric. The two may have different row counts but
/// must share the column layout `(i·nvir + a)`.
#[derive(Clone, Copy, Debug)]
pub struct SignedBOv<'a> {
    /// Factor entering with `+1`, shape `(naux₊, nocc·nvir)`.
    pub pos: &'a Array2<f64>,
    /// Factor entering with `−1`, shape `(naux₋, nocc·nvir)`.
    pub neg: &'a Array2<f64>,
}

/// Fewest columns of a pair-energy GEMM.
const PAIR_COLUMNS: usize = 256;

/// The blocks of right occupied orbitals (`nvir` columns each) the pair loops
/// form `g_i` in: whole orbitals, at least [`PAIR_COLUMNS`] columns, a multiple
/// of the dressing's blocks. The orbitals held at once (all, or a panel off
/// memory) then change no GEMM.
pub(crate) fn pair_grid(nocc: usize, nvir: usize) -> Grid {
    Grid::of_items(nocc, nvir, PAIR_COLUMNS)
}

/// `g = β g + α b_iᵀ b_r`, one GEMM per block of [`pair_grid`]: `b_r` holds
/// the columns of the right orbitals from `j0` on, `nvr` each.
pub(crate) fn pair_gemm(
    alpha: f64,
    b_i: &ndarray::ArrayView2<'_, f64>,
    b_r: &ndarray::ArrayView2<'_, f64>,
    (j0, nvr): (usize, usize),
    beta: f64,
    g: &mut ndarray::ArrayViewMut2<'_, f64>,
) {
    let j1 = j0 + b_r.ncols().checked_div(nvr).unwrap_or(0);
    for (a, b) in pair_grid(j1, nvr).within(j0, j1) {
        let cols = ndarray::s![.., (a - j0) * nvr..(b - j0) * nvr];
        ferric_core::linalg::gemm(
            alpha,
            &b_i.t(),
            &b_r.slice(cols),
            beta,
            &mut g.slice_mut(cols),
        );
    }
}

/// `b_iᵀ b_r` by [`pair_gemm`].
pub(crate) fn pair_block(
    b_i: &ndarray::ArrayView2<'_, f64>,
    b_r: &ndarray::ArrayView2<'_, f64>,
    right: (usize, usize),
) -> Array2<f64> {
    let mut g = Array2::zeros((b_i.ncols(), b_r.ncols()));
    pair_gemm(1.0, b_i, b_r, right, 0.0, &mut g.view_mut());
    g
}

/// One block of the signed interaction between two signed factors:
/// `left.pos[:, lcols]ᵀ right.pos[:, rcols] − left.neg[:, lcols]ᵀ right.neg[:, rcols]`
/// with `rcols = j0·nvr..` (`nvr` columns per right orbital).
///
/// With `left = right`, `lcols = i·nvir..(i+1)·nvir` and `j0 = i`,
/// this is the `g_i[a, (j−i)·nvir + b] = (ia|jb)` block the RI-MP2 pair loop
/// reads; with the alpha and beta factors it is the opposite-spin block
/// `(ia|JB)`. Two GEMMs where a single factor needs one.
pub fn signed_pair_block(
    left: SignedBOv,
    lcols: std::ops::Range<usize>,
    right: SignedBOv,
    (j0, nvr): (usize, usize),
) -> Array2<f64> {
    let lp = left.pos.slice(ndarray::s![.., lcols.clone()]);
    let rp = right.pos.slice(ndarray::s![.., j0 * nvr..]);
    let mut g = pair_block(&lp, &rp, (j0, nvr));
    let ln = left.neg.slice(ndarray::s![.., lcols]);
    let rn = right.neg.slice(ndarray::s![.., j0 * nvr..]);
    pair_gemm(-1.0, &ln, &rn, (j0, nvr), 1.0, &mut g.view_mut());
    g
}
