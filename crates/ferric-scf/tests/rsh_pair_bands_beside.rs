//! The range-separated DF-K pair (`build_rsh_dfk_pair`) keeps both dressed
//! bands in core whenever the budget holds the two packed bands beside one
//! packed raw tensor, and K is bitwise the ample-budget K.
//!
//! The defect this pins (C24/def2-SVP CAM-B3LYP at the auto budget): the SR
//! raw tensor was held UNPACKED beside its band, so the packed band did not
//! fit and the band was spilled; the LR fitter was then admitted against the
//! full budget beside the SR band, and its band was spilled too. Both bands
//! were re-read from disk on every SCF iteration (417 s of Fock assembly
//! against 45 s for the whole RHF).
//!
//! # Budget band and artifact hypothesis
//!
//! With `P` the packed band and `S` the dressing's recompute stream, the test
//! budget `B` lies in `[2P + S, full + P)`: the SR raw tensor fits unpacked
//! alone, but not beside its band (`full + P > B`), while packed raw and band
//! do (`2P <= B`); the LR fitter, built against `B - P`, cannot hold a raw
//! tensor beside its band (`2P > B - P`) but can recompute raw once to dress
//! it (`P + S <= B - P`). Under a pool of `B`:
//!  * fixed: both bands packed in core (`P` each), LR dressed first (counted);
//!  * raw unpacked beside the band (the defect): SR's band does not fit the
//!    pool beside it and is spilled or held square;
//!  * LR against the full budget, or no dress-first: LR's packed band does
//!    not fit the pool beside the SR band and its raw tensor, and is spilled.
//!
//! K must be bitwise the ample run's: packed raw, recomputed raw and unpacked
//! raw dress the band with the same GEMMs at one BLAS thread
//! (`tests/dfk_dress_first.rs` pins the dressing itself).
//!
//! Own binary: it installs the process-global pool.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_scf::df_k::{DfK, RiKPrecision};
use ferric_scf::fock::KBuilder;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";
const OMEGA: f64 = 0.33;

fn k_bits(dfk: &mut DfK<'_>, c: &Array2<f64>) -> (Vec<u64>, Vec<u64>) {
    let n = c.nrows();
    let d = c.dot(&c.t());
    let mut k_occ = Array2::<f64>::zeros((n, n));
    dfk.build_from_occ(c, &mut k_occ).unwrap();
    let mut k_den = Array2::<f64>::zeros((n, n));
    dfk.build(&d, &mut k_den).unwrap();
    let bits = |k: &Array2<f64>| k.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    (bits(&k_occ), bits(&k_den))
}

#[test]
fn rsh_bands_stay_in_core_beside_each_other_and_k_is_the_ample_k() {
    assert_eq!(
        std::env::var("OPENBLAS_NUM_THREADS").as_deref(),
        Ok("1"),
        "bit-identity holds at one BLAS thread; run with OPENBLAS_NUM_THREADS=1"
    );
    clear_global();
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/alkane_8.xyz",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let (nao, naux) = (prep.nbasis(), aux.nbasis());
    let p = DfK::packed_band_bytes(naux, nao, RiKPrecision::F64);
    let s = ThreeIndexSource::dress_stream_bytes_for(nao, naux);
    let full = naux * nao * nao * 8;
    let budget = 2 * p + s + (p - s) / 2;
    assert!(
        s < p && budget < full + p,
        "no budget band at this size: P {p}, S {s}, full {full}"
    );

    let c = Array2::from_shape_fn((nao, 29), |(i, j)| {
        ((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45
    });
    let ctx = ParallelContext::default();
    let pair = |budget: usize| {
        ferric_scf::build_rsh_dfk_pair(
            &ctx,
            &mol,
            &prep,
            &ferric_scf::FitBasis::bundled(AUX).unwrap(),
            OMEGA,
            budget,
            RiKPrecision::F64,
        )
        .unwrap()
    };

    let (mut sr, mut lr) = pair(usize::MAX / 4);
    assert!(
        sr.is_packed() && lr.is_packed(),
        "ample budget: packed bands"
    );
    let reference = (k_bits(&mut sr, &c), k_bits(&mut lr, &c));
    drop((sr, lr));

    install_global(MemoryPool::with_capacity_bytes(budget));
    let before = ferric_scf::rsh_dress_first_count_for_test();
    let (mut sr, mut lr) = pair(budget);
    for (name, dfk) in [("SR", &sr), ("LR", &lr)] {
        assert!(
            dfk.is_packed() && dfk.resident_tensor_bytes() == p,
            "{name}: band not held packed in core ({} B resident, packed {p} B, budget {budget} B)",
            dfk.resident_tensor_bytes()
        );
    }
    assert_eq!(
        ferric_scf::rsh_dress_first_count_for_test(),
        before + 1,
        "the LR fitter was not dressed first"
    );
    let tight = (k_bits(&mut sr, &c), k_bits(&mut lr, &c));
    drop((sr, lr));
    clear_global();
    assert!(reference.0 .0 == tight.0 .0, "SR occupied-path K differs");
    assert!(reference.0 .1 == tight.0 .1, "SR density-path K differs");
    assert!(reference.1 .0 == tight.1 .0, "LR occupied-path K differs");
    assert!(reference.1 .1 == tight.1 .1, "LR density-path K differs");
}
