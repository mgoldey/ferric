//! The ladder's gather reads a transposed amplitude block in place.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_mp2::cutoff::Cutoff;
use ferric_mp2::near_levels::NearLevels;
use ferric_mp2::ragged::{gather_into, pair_blocks_screened, PairBlock};
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

/// Without this the transposed source of every ordered pair was copied, one block
/// a worker that no memory count had.
#[test]
fn a_transposed_source_is_not_copied() {
    const N: usize = 96;
    let e: Vec<f64> = (0..N).map(|a| 0.5 + 0.02 * a as f64).collect();
    let g = Array2::from_shape_fn((N, N), |(a, b)| ((3 * a + 5 * b) as f64).sin() + 2.0);
    let block = |cand: &[usize]| -> PairBlock {
        let g = g
            .select(ndarray::Axis(0), cand)
            .select(ndarray::Axis(1), cand);
        let (near, cut) = (NearLevels::default(), Cutoff::from(1e-9));
        let f_vv = Array2::from_diag(&ndarray::Array1::from(e.clone()));
        let fo = [-1.0, -0.8];
        let made = pair_blocks_screened(0, 1, &g, cand, N, &f_vv, &fo, &e, cut, None, &near, None);
        made.into_iter().next().expect("every element is kept")
    };
    let all: Vec<usize> = (0..N).collect();
    let src = block(&all);
    // gaps in the columns: runs of three
    let dst = block(
        &all.iter()
            .copied()
            .filter(|a| a % 4 != 1)
            .collect::<Vec<_>>(),
    );
    let t = Array2::from_shape_fn((N, N), |(a, b)| ((7 * a + b) as f64).cos());
    let gathered = |copy: bool| {
        let mut out = Array2::<f64>::zeros((dst.da.len(), dst.db.len()));
        let owned = t.t().as_standard_layout().into_owned();
        let (peak, ()) = peak_of(|| match copy {
            true => gather_into(&mut out, &src, &dst, 0.7, &owned, &mut 0),
            false => gather_into(&mut out, &src, &dst, 0.7, &t.t(), &mut 0),
        });
        (peak, out)
    };
    let ((_, want), (peak, got)) = (gathered(true), gathered(false));
    assert!(want
        .iter()
        .zip(&got)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    assert!(want.iter().any(|x| *x != 0.0));
    assert!(
        peak < 8 * N * N / 4,
        "{peak} B beside a block of {} B",
        8 * N * N
    );
}
