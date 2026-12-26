//! The memory of [`CrossDressing::from_matrices`], on the heap: beside its two
//! arguments a strip of columns, until one of the two is given back; so never
//! three square planes, also when the rows are laid out anew and a zero row is
//! added for a sign that does not occur.
//!
//! The count is process-wide: one test in this binary.

use ferric_integrals::operator::Operator;
use ferric_mo::metric_factor::CrossDressing;
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn a_third_square_plane_is_never_held() {
    const N: usize = 400;
    let plane = 8 * N * N;
    // A whitening and a kernel metric with positive eigenvalues only.
    let near = |i: usize, j: usize| 1.0 / (1.0 + i.abs_diff(j) as f64).powi(2);
    let w = Array2::from_shape_fn((N, N), |(i, j)| near(i, j));
    let v = Array2::eye(N);
    let (peak, made) = peak_of(|| CrossDressing::from_matrices(Operator::coulomb(), w, v));
    let made = made.unwrap();
    println!(
        "beside the two arguments: {:.3} planes",
        peak as f64 / plane as f64
    );
    assert_eq!((made.n_pos(), made.matrix().nrows()), (N, N + 1));
    assert!(
        2 * plane + peak <= CrossDressing::build_bytes(N) + plane / 20,
        "{peak} B beside the two arguments"
    );
}
