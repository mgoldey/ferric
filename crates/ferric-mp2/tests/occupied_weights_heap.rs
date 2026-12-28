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
