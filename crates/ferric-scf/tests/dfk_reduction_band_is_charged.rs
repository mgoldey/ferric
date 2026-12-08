//! DF-K's chunk reduction (the band of collected `n×n` partials plus every
//! worker's scratch) is charged to the shared memory pool while K is built,
//! and a pool too full for the default band narrows the band instead of
//! holding memory outside the ledger.
//!
//! # Artifact hypothesis
//!
//! If the charge is real, the pool's peak rises by at least one partial
//! during a K build on a builder whose own tensors predate the pool (so they
//! are not in its ledger). If the charge were missing, that peak is zero.
//! Narrowing must not move a bit: the fold order is the ascending chunk order
//! at every band width, so K under a pool with room for one partial equals K
//! with no pool, bit for bit, on the occupied AND the density path.
//!
//! Own binary: it installs the process-global pool. Worker count pinned.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_k::{set_dfk_square_for_test, DfK};
use ferric_scf::fock::KBuilder;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";

fn pinned<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(f)
}

/// A symmetric "density" and an occupied factor with the shapes of water.
fn inputs(n: usize) -> (Array2<f64>, Array2<f64>) {
    let c = Array2::from_shape_fn((n, 5), |(i, j)| ((i * 7 + j * 3) as f64 * 0.37).sin() * 0.3);
    let d = c.dot(&c.t()) * 2.0;
    (d, c)
}

#[test]
fn the_dfk_reduction_band_is_charged_and_narrowing_moves_no_bit() {
    // Packed (default) and square dressed layouts: each has its own band site.
    for square in [false, true] {
        set_dfk_square_for_test(square);
        check_layout(|obs, dfbs| DfK::new(Operator::coulomb(), obs, dfbs, 1 << 30).unwrap());
    }
    set_dfk_square_for_test(false);
    // The pair-major tensor shared with RI-J: its occupied path reduces in
    // a band of its own (`PairMajor::build_k_occ_banded`). The warm-up build
    // below runs before the pool, so the half-transform buffer (charged when
    // first allocated) is not what the peak sees.
    let _pair = ferric_scf::df_pair::override_pair_layout_for_test(true);
    check_layout(|obs, dfbs| {
        DfK::pair_major_for_test(Operator::coulomb(), (obs, dfbs), 1e-12)
            .unwrap()
            .expect("the pair-major route declined")
    });
}

fn check_layout(make: impl for<'b> Fn(&'b PreparedBasis, &'b PreparedBasis) -> DfK<'static>) {
    clear_global();
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let n = obs.nbasis();
    let (d, c) = inputs(n);
    let mut dfk = make(&obs, &dfbs);
    let k_of = |dfk: &mut DfK, occ: bool| {
        let mut k = Array2::<f64>::zeros((n, n));
        pinned(|| {
            if occ {
                dfk.build_from_occ(&c, &mut k)
            } else {
                dfk.build(&d, &mut k)
            }
        })
        .unwrap();
        k
    };
    // No pool: the reference K, and nothing to charge.
    let ref_occ = k_of(&mut dfk, true);
    let ref_den = k_of(&mut dfk, false);

    for occ in [true, false] {
        // Ample pool: the band is charged (the tensors predate the pool, so
        // the peak is the band's alone).
        install_global(MemoryPool::with_capacity_bytes(1 << 30));
        let k = k_of(&mut dfk, occ);
        let peak = global().unwrap().peak_bytes();
        let after = global().unwrap().outstanding_bytes();
        clear_global();
        assert!(
            peak >= n * n * 8,
            "occ={occ}: the K build charged {peak} B, less than one {n}x{n} partial"
        );
        assert_eq!(
            after, 0,
            "occ={occ}: the band charge must end with the build"
        );
        let reference = if occ { &ref_occ } else { &ref_den };
        assert!(
            k.iter()
                .zip(reference.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "occ={occ}: K under an ample pool differs from K with none"
        );

        // A pool with room for one partial: width 1, the same bits.
        install_global(MemoryPool::with_capacity_bytes(n * n * 8 + 1));
        let k = k_of(&mut dfk, occ);
        clear_global();
        assert!(
            k.iter()
                .zip(reference.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "occ={occ}: K at the narrowest band differs from K at the default band"
        );
    }
}
