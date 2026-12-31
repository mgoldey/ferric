//! What the local fits and the integrals of a pair hold, against the bytes that the
//! direct path charges for them.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_mp2::occupied_weights::{Copies, TileSource};
use ferric_mp2::robust_fit::sketch::{PairSketch, SketchCut};
use ferric_mp2::robust_fit::{
    fit_domains, least_pair_bytes, DenseInputs, FitFrame, FitStore, FitTiles, FitWindow,
};
use ferric_tensors::store::Tier;
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::Array2;

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn a_fit_and_a_pair_hold_no_more_than_counted() {
    const SHELLS: usize = 90;
    const DIM: usize = 5;
    const NO: usize = 3;
    const NV: usize = 150;
    let n = SHELLS * DIM;
    let dims = vec![DIM; SHELLS];
    let offsets: Vec<usize> = (0..SHELLS).map(|p| DIM * p).collect();
    let v = Array2::from_shape_fn((n, n), |(p, q)| match p == q {
        true => 8.0,
        false => (-0.3 * p.abs_diff(q) as f64).exp(),
    });
    let b = Array2::from_shape_fn((n, NO * NV), |(p, x)| ((3 * p + 7 * x) as f64).sin());
    let inputs = DenseInputs {
        dims: &dims,
        offsets: &offsets,
        v: v.view(),
        b: b.view(),
        nv: NV,
    };
    let points: Vec<[f64; 3]> = (0..SHELLS).map(|p| [p as f64, 0.0, 0.0]).collect();
    let centres = [20.0, 45.0, 70.0].map(|x| [x, 0.0, 0.0]);
    let window = FitWindow {
        inner: 20.0,
        outer: 26.0,
    };
    let domains = fit_domains(&centres, &points, window);
    // the shells of the later occupieds and of k itself
    let later = |k: usize| -> Vec<usize> {
        let has = |p: &usize| domains[k..].iter().any(|d| d.shells.contains(p));
        (0..SHELLS).filter(has).collect()
    };
    let frames = || -> Vec<FitFrame> {
        let of = |k: usize| {
            let mut rest = later(k);
            rest.retain(|p| !domains[k].shells.contains(p));
            FitFrame::new(&inputs, k, domains[k].clone(), (0..NV).collect(), rest).unwrap()
        };
        (0..NO).map(of).collect()
    };
    // index lists and the panels the factorization keeps for itself
    let near = |what: &str, peak: usize, counted: usize| {
        eprintln!("{what}: held {peak} B, counted {counted} B");
        assert!(
            peak <= counted + counted / 50 + 65536,
            "{what}: {peak} B over {counted} B"
        );
        assert!(
            peak > counted / 2,
            "{what}: {counted} B are not what is held, {peak} B"
        );
    };
    let frame = &frames()[0];
    let mut out = vec![0.0; frame.elements()];
    let (peak, r) = peak_of(|| frame.fit(&inputs, &mut out));
    r.unwrap();
    near("one fit", peak, frame.scratch_bytes(&dims));

    let kept = FitStore::new(inputs, frames(), Tier::Memory, 1 << 30).unwrap();
    let tiles = FitTiles {
        inputs: &inputs,
        fits: &kept,
        scale: 1.0,
    };
    let some: Vec<usize> = (0..48).map(|a| 3 * a).collect();
    let (peak, row) = peak_of(|| tiles.row(0, 0..NO, (&some, &some)));
    row.unwrap();
    near("a row of tiles", peak, tiles.row_bytes(NO, some.len()));

    // a whole pair whose virtuals are not side by side: the coefficients are copied
    // Shells of one function: the products of the residuals are then the smaller ones.
    let some: Vec<usize> = (0..NV).step_by(2).collect();
    let (ones, each) = (vec![1; n], (0..n).collect::<Vec<_>>());
    let single = DenseInputs {
        dims: &ones,
        offsets: &each,
        ..inputs
    };
    let points: Vec<[f64; 3]> = (0..n).map(|p| [(p / DIM) as f64, 0.0, 0.0]).collect();
    let near_to = fit_domains(&centres, &points, window);
    let of = |k: usize| {
        let (own, all) = (near_to[k].clone(), (0..NV).collect());
        let rest = (0..n).filter(|p| !own.shells.contains(p)).collect();
        FitFrame::new(&single, k, own, all, rest).unwrap()
    };
    let wide = FitStore::new(single, (0..NO).map(of).collect(), Tier::Memory, 1 << 30).unwrap();
    let whole = FitTiles {
        inputs: &single,
        fits: &wide,
        scale: 1.0,
    };
    let (peak, row) = peak_of(|| whole.row(0, 1..2, (&some, &some)));
    row.unwrap();
    let one = whole.pair_bytes((0, 1..2), &some, some.len());
    near("a pair on scattered virtuals", peak, one.held);

    // one pair whose fits are made for it alone
    let made = FitStore::new(inputs, frames(), Tier::Recompute, 0).unwrap();
    let tiles = FitTiles {
        inputs: &inputs,
        fits: &made,
        scale: 1.0,
    };
    let all: Vec<usize> = (0..NV).collect();
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (peak, row) = peak_of(|| {
            let pair = tiles.gathered((&[i], &[j]), &all, Copies::OffMemory)?;
            pair.unwrap().row(i, j..j + 1, (&all, &all))
        });
        row.unwrap();
        let counted = least_pair_bytes(&dims, (&domains[i], &domains[j]), &later(i), NV);
        near(&format!("pair ({i}, {j})"), peak, counted);
        let one = tiles.pair_bytes((i, j..j + 1), &all, NV);
        near(&format!("pair ({i}, {j}) of the fits"), peak, one.held);
        let refused_for = one.refused_for;
        assert!(refused_for <= counted, "{refused_for} B over {counted} B");
    }

    // the estimates of the integrals of all pairs
    let later: Vec<Vec<usize>> = (0..NO).map(|k| (k..NO).collect()).collect();
    for (fits, at_once) in [(&made, 1), (&made, NO), (&kept, NO)] {
        let tiles = FitTiles {
            inputs: &inputs,
            fits,
            scale: 1.0,
        };
        let sketch = PairSketch {
            tiles: &tiles,
            later: &later,
            near: &|_, _| true,
            cut: SketchCut {
                row: 1e-3,
                pair: 4e-3,
            },
            at_once,
            room: 0,
        };
        let (peak, r) = peak_of(|| sketch.kept());
        let what = format!("estimates, {at_once} at once, {:?}", fits.tier());
        near(&what, peak, r.unwrap().1);
    }

    // few virtuals, one of each block of columns that are solved together
    let few = [0, 70, 140];
    let (peak, row) = peak_of(|| {
        let pair = tiles.gathered((&[0], &[1]), &few, Copies::OffMemory)?;
        pair.unwrap().row(0, 1..2, (&few, &few))
    });
    row.unwrap();
    let one = tiles.pair_bytes((0, 1..2), &few, few.len());
    near("a pair on few virtuals", peak, one.held);
}
