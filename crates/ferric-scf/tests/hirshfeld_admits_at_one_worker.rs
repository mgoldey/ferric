//! The Hirshfeld volume gradient and density derivative are admitted with ONE
//! chunk (group) of scratch in flight and widen into what the pool has left.
//!
//! Catches: the scratch charged per thread, which refused at eight threads a
//! pool that ran at one. The results have the same bits at every width: the
//! chunks are folded in a fixed order.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::FerricError;
use ferric_dft::grid::{atomic_grid_point_count, response_grid_bytes};
use ferric_scf::properties::{
    estimate_hirshfeld_volume_gradient_bytes, hirshfeld_volume_density_derivative,
    hirshfeld_volume_gradient, hirshfeld_volume_grid_config, HIRSHFELD_GRAD_CHUNK_POINTS,
};
use ferric_testkit::pool::CleanSlot;
use ndarray::Array2;

/// `f` under a pool of `capacity` bytes on `threads` threads; `None` when
/// refused.
fn at(
    threads: usize,
    capacity: usize,
    f: impl Fn() -> Result<Array2<f64>, FerricError> + Sync,
) -> Option<Array2<f64>> {
    install_global(MemoryPool::with_capacity_bytes(capacity));
    let r = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(&f);
    clear_global();
    r.ok()
}

/// One verdict and one set of bits at 1 and 8 threads: refused a byte below
/// `resident + one`, run at that capacity and with room for three of eight.
fn check(resident: usize, one: usize, f: impl Fn() -> Result<Array2<f64>, FerricError> + Sync) {
    let ample = at(1, usize::MAX, &f).expect("ample pool");
    assert!(ample.iter().any(|x| x.abs() > 1e-6), "vacuous result");
    for threads in [1, 8] {
        assert!(at(threads, resident + one - 1, &f).is_none(), "{threads}");
        for capacity in [resident + one, resident + 3 * one] {
            let got = at(threads, capacity, &f);
            assert_eq!(got.as_ref(), Some(&ample), "{threads} threads, {capacity}");
        }
    }
}

#[test]
fn the_verdict_does_not_read_the_thread_count() {
    let _slot = CleanSlot::acquire();
    let mol = ferric_testkit::molecules::water_xyz();
    let bs = basis::bundled("sto-3g").unwrap();
    let (nbf, natoms) = (7, mol.atoms.len());
    let npts = atomic_grid_point_count(&mol, &hirshfeld_volume_grid_config(), None).unwrap();
    let chunk = HIRSHFELD_GRAD_CHUNK_POINTS;
    let n_chunks = npts.div_ceil(chunk);
    assert!(n_chunks > 8, "vacuous: {n_chunks} chunks for eight threads");
    let d = Array2::from_shape_fn((nbf, nbf), |(i, j)| 1.0 / (1.0 + i.abs_diff(j) as f64));
    let c = [0.7, -0.4, 1.1];

    let bytes = |w| {
        estimate_hirshfeld_volume_gradient_bytes(nbf, natoms, chunk, n_chunks, w)
            + response_grid_bytes(npts, natoms)
    };
    check(bytes(0), bytes(1) - bytes(0), || {
        hirshfeld_volume_gradient(&mol, &bs, &d, None, &c)
    });
    // One group: two (nbf, chunk) planes and an nbf² GEMM temporary; held for
    // the call: 16 group accumulators and the output.
    check(
        17 * nbf * nbf * 8,
        (2 * nbf * chunk + nbf * nbf) * 8,
        || hirshfeld_volume_density_derivative(&mol, &bs, None, &c),
    );
}
