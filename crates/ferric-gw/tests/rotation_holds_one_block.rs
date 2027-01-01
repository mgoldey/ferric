//! Turning `b_full` from one set of modes to the next (every evGW iteration)
//! holds the one block it is charged for. The `naux²` overlap of the two sets,
//! `V₀ᵀ·V`, used to be a matrix of its own that no charge covered. Its own
//! binary for the counting allocator.

use ferric_gw::mo_b::MoB;
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::{Array2, Array3};
use ndarray_linalg::{Eigh, UPLO};

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn a_second_rotation_holds_one_block() {
    let (naux, n_act) = (128usize, 32usize);
    let wave = |k: usize| ((k * 7919 % 100_003) as f64 * 0.37).sin();
    let modes = |seed: usize| {
        let a = Array2::from_shape_fn((naux, naux), |(p, q)| wave(seed + p * naux + q));
        (&a + &a.t()).eigh(UPLO::Lower).unwrap().1
    };
    let b = Array3::from_shape_fn((naux, n_act, n_act), |(p, r, n)| {
        wave((p * n_act + r) * n_act + n)
    });
    let (first, second) = (modes(1), modes(50_000));
    let eps = vec![0.0; n_act];
    let mut mob = MoB::from_parts(b.clone(), Array2::eye(naux), naux, n_act, 0, 3, eps).unwrap();
    assert!(mob.rotate_to(&first).unwrap());
    let (peak, turned) = peak_of(|| mob.rotate_to(&second).unwrap());
    assert!(turned && mob.is_rotated_to(&second));

    // One block is one GEMM column block, 128 columns: naux². The overlap would
    // add naux² to it. The half left over is 64 KiB, for what rayon allocates at
    // a moment of its own choosing (up to 35 KiB seen).
    let square = 8 * naux * naux;
    assert!(peak >= square, "vacuous: {peak} B");
    assert!(
        peak < square + square / 2,
        "{peak} B for a block of {square} B"
    );

    // And it is the rotation: Bᵀ B is unchanged, b_full is Vᵀ·B.
    let flat = b.into_shape_with_order((naux, n_act * n_act)).unwrap();
    let want = second.t().dot(&flat);
    let worst = mob
        .b_full
        .iter()
        .zip(&want)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    assert!(worst < 1e-12, "{worst:e}");
}
