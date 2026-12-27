//! What a pair holds while its elements are chosen, against the count of the
//! memory pre-flight ([`gate_squares`]). The gates are averaged over orbitals close
//! in energy, so every average has its temporaries.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::lmp2_direct::gate_squares;
use ferric_mp2::near_levels::NearLevels;
use ferric_mp2::ragged::pair_blocks_screened;
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn the_gates_of_a_pair_hold_no_more_squares_than_counted() {
    const N: usize = 96;
    let e: Vec<f64> = (0..N).map(|a| 0.5 + 0.02 * a as f64).collect();
    let atoms: Vec<usize> = (0..N).map(|a| a / 4).collect();
    let near = NearLevels::new(&atoms, &e);
    assert!(!near.is_trivial());
    let f_vv = Array2::from_shape_fn((N, N), |(a, b)| match a == b {
        true => e[a],
        false => 0.01 / (1.0 + a.abs_diff(b) as f64),
    });
    let g = Array2::from_shape_fn((N, N), |(a, b)| 1e-3 * ((3 * a + 5 * b) as f64).sin());
    let cand: Vec<usize> = (0..N).collect();
    // above every gate: no block is built, and the gates are all there is
    let cut = Cutoff {
        eps: 1.0,
        ratio: SWITCH_RATIO_DEFAULT,
    };
    let square = 8 * N * N;
    for screen in [None, Some(1.0)] {
        let (peak, blocks) = peak_of(|| {
            let occupied = screen.map(|_| g.t().to_owned());
            pair_blocks_screened(
                0,
                1,
                &g,
                &cand,
                N,
                &f_vv,
                &[-1.0, -0.8],
                &e,
                cut,
                screen,
                &near,
                occupied,
            )
        });
        assert!(blocks.is_empty());
        let counted = gate_squares(cut.eps, screen.is_some()) * square;
        eprintln!("screen {screen:?}: held {peak} B, counted {counted} B");
        // index lists: less than a third of a square
        assert!(peak <= counted + square / 3, "{peak} B over {counted} B");
        assert!(peak > counted - square, "the count is not tight: {peak} B");
    }
}
