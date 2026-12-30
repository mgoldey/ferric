//! What the occupied gate holds while its weights are made, against the bytes that the
//! direct path counts for it, with tiles that stay and tiles that do not. The integrals
//! are faded, as they are at the ends of the virtual domains.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::near_levels::NearLevels;
use ferric_mp2::occupied_weights::{virtual_blocks, FactorTiles, GateInput, Tiles};
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn the_occupied_gate_holds_no_more_than_counted() {
    wide_tiles();
    narrow_tiles();
}

/// With few virtuals a block the part of the Fock matrix that a worker copies is larger than
/// its integrals. What all workers hold more than one is counted.
fn narrow_tiles() {
    const NO: usize = 128;
    const NV: usize = 4;
    let b = Array2::from_shape_fn((3, NO * NV), |(p, x)| ((3 * p + 7 * x) as f64).sin());
    let source = FactorTiles {
        b: b.view(),
        nv: NV,
        scale: 1.0,
    };
    let f_oo = Array2::from_shape_fn((NO, NO), |(i, k)| if i == k { -1.0 } else { 0.1 });
    let (fo, fv) = (vec![-1.0; NO], vec![0.5, 1.0, 1.5, 2.0]);
    let near = NearLevels::new(&[0; NV], &fv);
    let pairs: Vec<(usize, usize)> = (0..NO).flat_map(|i| (i..NO).map(move |j| (i, j))).collect();
    let input = GateInput {
        f_oo: &f_oo,
        energies: (&fo, &fv),
        near: &near,
        // the bound of the couplings reaches it, the couplings do not: no weight hides them
        cut: Cutoff {
            eps: 5.0,
            ratio: SWITCH_RATIO_DEFAULT,
        },
        kappa: 1.0,
        pairs: &pairs,
        reach: None,
        ranks: None,
    };
    let run = || {
        let blocks = (0..NV / 2).map(|x| vec![2 * x, 2 * x + 1]).collect();
        let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 4);
        let (peak, w) = peak_of(|| input.weights(&mut tiles, 0));
        (peak, w.unwrap().peak_bytes(&tiles))
    };
    // Both cases on explicit pools: the global one has the thread count of the machine and of
    // RAYON_NUM_THREADS, one worker on some, which would leave the multiworker case out.
    let on = |workers: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers);
        pool.build().unwrap().install(run)
    };
    const WORKERS: usize = 4;
    let ((one, counted), (all, counted_all)) = (on(1), on(WORKERS));
    let (more, counted) = (all.saturating_sub(one), counted_all - counted);
    let workers = WORKERS;
    assert!(counted > 0, "the extra workers hold nothing counted");
    eprintln!("narrow: {one} B, {workers} workers hold {more} B more, counted {counted} B");
    // and the index lists of a worker
    assert!(
        more <= counted + workers * 16 * 1024,
        "{more} B over {counted} B"
    );
}

fn wide_tiles() {
    const NO: usize = 12;
    const NV: usize = 192;
    let b = Array2::from_shape_fn((20, NO * NV), |(p, x)| ((3 * p + 7 * x) as f64).sin());
    let source = FactorTiles {
        b: b.view(),
        nv: NV,
        scale: 1.0,
    };
    let f_oo = Array2::from_shape_fn((NO, NO), |(i, k)| match i == k {
        true => -1.0 + 0.01 * i as f64,
        false => 0.1,
    });
    let fo: Vec<f64> = f_oo.diag().to_vec();
    let fv: Vec<f64> = (0..NV).map(|a| 0.5 + 0.2 * a as f64).collect();
    let near = NearLevels::new(&vec![0; NV], &fv);
    let reach = Array2::from_elem((NO, NV), 0.5);
    let pairs: Vec<(usize, usize)> = (0..NO).flat_map(|i| (i..NO).map(move |j| (i, j))).collect();
    let input = GateInput {
        f_oo: &f_oo,
        energies: (&fo, &fv),
        near: &near,
        // low enough that nearly every weight is stored
        cut: Cutoff {
            eps: 1e-6,
            ratio: SWITCH_RATIO_DEFAULT,
        },
        kappa: 1.0,
        pairs: &pairs,
        reach: Some(&reach),
        ranks: None,
    };
    for keep in [0, 2, 6] {
        let blocks = virtual_blocks(&near, (NO * NO, NV), |_| 0, usize::MAX);
        let mut tiles = Tiles::new(&source, blocks, (NO, NO * NO), 4);
        assert_eq!(tiles.n_tiles(), 6);
        let (peak, w) = peak_of(|| input.weights(&mut tiles, keep));
        let w = w.unwrap();
        let counted = w.peak_bytes(&tiles);
        let (tile, stored) = (8 * (64 * NO).pow(2), w.bytes());
        eprintln!("{keep} kept: held {peak} B, counted {counted} B, weights {stored} B");
        assert!(stored > tile, "the weights are too few to be seen");
        // the largest pair while its list grows, index lists
        assert!(peak <= counted + tile / 4, "{peak} B over {counted} B");
        assert!(
            peak > counted / 10 * 7,
            "{counted} B are not held, {peak} B"
        );
    }
}
