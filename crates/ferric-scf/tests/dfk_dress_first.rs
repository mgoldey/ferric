//! Dress-first RI-JK (`ferric_integrals::three_index_source::ThreeIndexSource::
//! dress_first_wanted`): when the shared raw `(P|μν)` tensor and DF-K's packed
//! dressed band do not fit the budget together, raw is recomputed in one
//! streamed pass to dress K and is never held.
//!
//! WHAT IS PINNED (one BLAS thread, as in production's parallel regions):
//!  * The packed f64 band dressed from a STREAMED raw (recomputed or spilled)
//!    is bitwise the band dressed from a resident raw (unpacked or packed),
//!    for the full band and for a sub-band: the streamed route issues the same
//!    per-tile GEMMs on the same Q grid.
//!  * End to end: an RHF RI-JK SCF whose budget takes the route converges in
//!    the same iterations to the same energy bits as the ample-budget run
//!    (K bitwise; J is RI-J's f32 tensor in both, the rounding of the same
//!    integrals).
//!
//! These live in `ferric-scf` because its test binary links OpenBLAS; the
//! `cblas_dgemm` reference makes this file fail to LINK without it.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::{
    set_jk_storage, DressedLayout, DressedRows, F32Rounding, JkStorage, PackedDressOutcome,
    ThreeIndexSource,
};
use ferric_scf::df_j::RiJPrecision;
use ferric_scf::df_k::{DfK, RiKPrecision};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use std::sync::{Mutex, MutexGuard};

unsafe extern "C" {
    fn cblas_dgemm();
}

static SLOT: Mutex<()> = Mutex::new(());
const AUX: &str = "def2-universal-jkfit";

fn slot() -> MutexGuard<'static, ()> {
    let g = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    assert_ne!(cblas_dgemm as *const () as usize, 0);
    assert_eq!(
        std::env::var("OPENBLAS_NUM_THREADS").as_deref(),
        Ok("1"),
        "bit-identity holds at one BLAS thread; run with OPENBLAS_NUM_THREADS=1"
    );
    g
}

fn mol(name: &str) -> Molecule {
    Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// A dense, well-conditioned stand-in for V^{-1/2} (the dressing is linear in
/// it; a full matrix makes every Q contribute to every P).
fn metric(naux: usize) -> Array2<f64> {
    Array2::from_shape_fn((naux, naux), |(i, j)| {
        if i == j {
            1.5
        } else {
            0.01 / ((i as f64 - j as f64).abs() + 1.0)
        }
    })
}

fn packed_bits(raw: &mut ThreeIndexSource, m: &Array2<f64>, band: (usize, usize)) -> Vec<u64> {
    let out = ThreeIndexSource::build_dressed_band_packed(
        raw,
        m,
        usize::MAX / 4,
        band,
        DressedLayout::PackedF64,
        F32Rounding::Nearest,
    )
    .unwrap();
    let PackedDressOutcome::Built(src) = out else {
        panic!(
            "the packed f64 band was not built (raw spilled: {})",
            raw.is_spilled_for_test()
        );
    };
    match src.dressed_packed() {
        Some(DressedRows::F64(rows)) => rows.iter().map(|x| x.to_bits()).collect(),
        _ => panic!("not a packed f64 band"),
    }
}

/// Odd nao (the triangle does not split evenly), naux past two Q blocks.
#[test]
fn streamed_raw_dresses_the_packed_band_bitwise() {
    let _s = slot();
    let mol = mol("alkane_3.xyz");
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let (naux, nao) = (aux.nbasis(), obs.nbasis());
    assert_eq!(nao % 2, 1, "fixture must have an odd nao");
    assert!(
        naux > 2 * 128,
        "fixture must cross the Q grid twice: naux {naux}"
    );
    let op = Operator::coulomb();
    let m = metric(naux);
    let ample = usize::MAX / 4;
    let packed_budget = naux * nao * (nao + 1) / 2 * 8 + 64 * nao * nao * 8;
    for band in [(0, naux), (37, naux - 11)] {
        let mut dense = ThreeIndexSource::build(op, &obs, &aux, ample).unwrap();
        assert!(dense.is_incore());
        let reference = packed_bits(&mut dense, &m, band);
        let mut packed = ThreeIndexSource::build(op, &obs, &aux, packed_budget).unwrap();
        assert!(packed.is_packed_incore_for_test());
        assert!(
            reference == packed_bits(&mut packed, &m, band),
            "{band:?}: packed raw"
        );
        let mut stream = ThreeIndexSource::build_dress_stream(op, &mol, &obs, &aux, ample).unwrap();
        assert!(!stream.is_resident());
        assert!(
            reference == packed_bits(&mut stream, &m, band),
            "{band:?}: recomputed raw"
        );
        set_jk_storage(Some(JkStorage::Disk));
        let spilled = ThreeIndexSource::build_for_jk(op, &mol, &obs, &aux, ample, (0, naux), true);
        set_jk_storage(None);
        let mut spilled = spilled.unwrap();
        assert!(spilled.is_spilled_for_test());
        assert!(
            reference == packed_bits(&mut spilled, &m, band),
            "{band:?}: spilled raw"
        );
    }
}

/// Catches: the f32 band admitted beside one 512-column tile per THREAD, so
/// that the same budget kept f32 at one thread and fell back to the f64 square
/// at eight, moving the SCF energy at the f32 storage level.
#[test]
fn the_f32_band_is_kept_at_the_same_budget_on_any_pool() {
    let _s = slot();
    let mol = mol("alkane_3.xyz");
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let (naux, nao) = (aux.nbasis(), obs.nbasis());
    let m = metric(naux);
    let mut raw = ThreeIndexSource::build(Operator::coulomb(), &obs, &aux, usize::MAX / 4).unwrap();
    assert!(raw.is_incore());
    let band = ThreeIndexSource::dressed_band_bytes(naux, nao, DressedLayout::PackedF32);
    // One worker: the f64 tile and the gathered Q panel of a dense raw, 512
    // packed columns each.
    let one = 2 * naux * 512 * 8;
    let tiles = (nao * (nao + 1) / 2).div_ceil(512);
    assert!(
        tiles > 3,
        "vacuous: {tiles} tiles never need more than three workers"
    );
    let mut at = |threads: usize, budget: usize| -> Option<Vec<u32>> {
        let out = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                ThreeIndexSource::build_dressed_band_packed(
                    &mut raw,
                    &m,
                    budget,
                    (0, naux),
                    DressedLayout::PackedF32,
                    F32Rounding::Nearest,
                )
            })
            .unwrap();
        match out {
            PackedDressOutcome::Built(src) => match src.dressed_packed() {
                Some(DressedRows::F32(rows)) => Some(rows.iter().map(|x| x.to_bits()).collect()),
                _ => panic!("not a packed f32 band"),
            },
            _ => None,
        }
    };
    for threads in [1, 8] {
        assert!(at(threads, band + one - 1).is_none(), "{threads} threads");
    }
    let reference = at(1, band + one).expect("one worker fits");
    for budget in [band + one, band + 3 * one, usize::MAX / 4] {
        assert!(at(8, budget).as_ref() == Some(&reference), "{budget} bytes");
    }
}

/// End to end in the route's budget band, against the ample-budget run.
#[test]
fn dress_first_scf_is_bitwise_the_resident_run() {
    let _s = slot();
    let mol = mol("alkane_6.xyz");
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let (naux, nao) = (aux.nbasis(), obs.nbasis());
    let dressed = DfK::packed_band_bytes(naux, nao, RiKPrecision::F64);
    let stream = ThreeIndexSource::dress_stream_bytes_for(nao, naux);
    assert!(stream < dressed, "no budget band at this size");
    let budget = dressed + stream + (dressed - stream) / 2;
    assert!(ThreeIndexSource::dress_first_wanted(
        nao, naux, budget, dressed
    ));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let run = |budget: usize| {
        // Dress-first is a placement of the aux-major tensors.
        let _aux = ferric_scf::df_pair::override_pair_layout_for_test(false);
        let mut cfg = RhfConfig::default()
            .with_energy_conv(1e-3)
            .with_density_conv(1e-8)
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_ri_j_precision(RiJPrecision::F32);
        cfg.three_index_budget_bytes = budget;
        cfg.ri_k_precision = Some(RiKPrecision::F64);
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap()
    };
    let before = ferric_scf::dress_first_count_for_test();
    let resident = run(usize::MAX / 4);
    assert_eq!(ferric_scf::dress_first_count_for_test(), before);
    let streamed = run(budget);
    assert_eq!(
        ferric_scf::dress_first_count_for_test(),
        before + 1,
        "the budget did not take the route"
    );
    assert!(resident.converged && streamed.converged);
    assert_eq!(resident.iterations, streamed.iterations);
    assert_eq!(
        resident.energy.to_bits(),
        streamed.energy.to_bits(),
        "{} vs {}",
        resident.energy,
        streamed.energy
    );
    let route = streamed.df_jk.as_ref().unwrap();
    assert_eq!(route.ri_j_precision, RiJPrecision::F32);
    assert_eq!(route.ri_k_precision, RiKPrecision::F64);
}
