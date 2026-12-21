//! The Gamma-point XC (`PeriodicXc::eval` / `eval_polarized`) runs its grid
//! chunks in parallel and sums them in ascending chunk order
//! (`ferric_pbc::xc_fold`). Anchor: `(E_xc, V_xc)` are BITWISE the serial
//! chunk loop's (the former code path, `set_serial_reduction(true)`, run on a
//! non-rayon thread so its chunk GEMMs take the serial-section BLAS width as
//! before) at 1, 2 and 6 rayon threads.
//!
//! Artifact hypothesis: an ordered fold is bitwise by construction only if
//! each chunk's kernel does not depend on where it runs; a chunk kernel whose
//! BLAS split changed the bits (6 BLAS threads serially vs 1 on a worker)
//! would show here as a last-bit miss, as would a fold that adds the chunk
//! results out of order.
//!
//! Mutation (2026-12-05): the fold adds each window's results in reverse
//! order -> this test FAILS on the bits assert.

mod common;

use common::*;
use ferric_pbc::dft::{PeriodicGrid, PeriodicGridConfig, PeriodicXc, PeriodicXcConfig};
use ndarray::Array2;

fn psd(nbf: usize, seed: f64) -> Array2<f64> {
    let x: Vec<f64> = (0..nbf)
        .map(|i| 0.4 + 0.3 * ((i as f64 + 1.0) * seed).sin())
        .collect();
    Array2::from_shape_fn((nbf, nbf), |(i, j)| x[i] * x[j])
}

fn same_bits(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.dim() == b.dim()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn parallel_chunk_fold_is_bitwise_the_serial_chunk_loop() {
    let cell = h2_cell(4.0);
    let bs = pyscf_631g_h();
    let grid = PeriodicGrid::build(&cell, &PeriodicGridConfig::with_size(30, 110)).unwrap();
    let cfg = PeriodicXcConfig::default();
    for (f, mgga) in [("PBE", false), ("SCAN", true)] {
        let mut xc = if mgga {
            PeriodicXc::new_open_mgga(&cell, &bs, f, &grid, &cfg).unwrap()
        } else {
            PeriodicXc::new(&cell, &bs, f, &grid, &cfg).unwrap()
        };
        let n = xc.nbasis();
        let (da, db) = (psd(n, 0.7), psd(n, 1.9));
        let d = &da + &db;
        assert!(
            xc.npoints() > 4 * 512,
            "too few chunks to exercise the fold"
        );

        xc.set_serial_reduction(true);
        let (e0, v0) = xc.eval(&d).unwrap();
        let (p0, va0, vb0) = xc.eval_polarized(&da, &db).unwrap();
        xc.set_serial_reduction(false);

        for threads in [1, 2, 6] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (e, v) = pool.install(|| xc.eval(&d)).unwrap();
            assert_eq!(
                e.to_bits(),
                e0.to_bits(),
                "{f} closed E_xc, {threads} threads: {e} vs {e0}"
            );
            assert!(
                same_bits(&v, &v0),
                "{f} closed V_xc not bitwise, {threads} threads"
            );
            let (p, va, vb) = pool.install(|| xc.eval_polarized(&da, &db)).unwrap();
            assert_eq!(
                p.to_bits(),
                p0.to_bits(),
                "{f} polarized E_xc, {threads} threads"
            );
            assert!(
                same_bits(&va, &va0) && same_bits(&vb, &vb0),
                "{f} polarized V not bitwise, {threads} threads"
            );
        }
    }
}
