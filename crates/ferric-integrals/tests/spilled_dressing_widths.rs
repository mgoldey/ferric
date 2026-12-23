//! The GEMM height of a spilled RI-K dressing: from the shape and the numeric
//! budget, the same bits from a raw tensor in memory, on disk and recomputed at
//! each height, its accumulator charged, and a height that free memory lowered
//! is recorded as changed.
//!
//! Own binary, one test: the counting allocator, the pool and the storage
//! policy are process-wide.

use std::sync::Arc;

use ferric_core::basis;
use ferric_core::memory::choices::{snapshot, Choice};
use ferric_core::memory::pool::{clear_global, install_resolved_global, reserve_global};
use ferric_core::memory::{BudgetResolution, BudgetSource};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::jk_storage::{set_jk_storage, JkStorage};
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

/// One number per tensor that changes with any bit of it.
fn fingerprint(src: &mut ThreeIndexSource) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    src.for_each_block(|blk| {
        for x in blk.data.iter() {
            h = (h ^ x.to_bits())
                .wrapping_mul(0x0100_0000_01b3)
                .rotate_left(5);
        }
        Ok(())
    })
    .unwrap();
    src.release_scratch();
    h
}

#[test]
fn a_spilled_dressing_has_one_height_per_budget_and_charges_it() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_12.xyz").unwrap();
    let prep = |b: &str| Arc::new(PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap());
    let (obs, dfbs) = (prep("6-31g"), prep("def2-universal-jkfit"));
    let op = Operator::coulomb();
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let pair_row = nao * (nao + 1) / 2 * 8;
    let needed = naux * nao * nao * 8;
    let m = ndarray::Array2::<f64>::from_shape_fn((naux, naux), |(i, j)| {
        1.0 / ((i as f64 - j as f64).abs() + 1.5)
    });

    clear_global();
    let mut memory = ThreeIndexSource::build(op, &obs, &dfbs, needed * 9 / 10).unwrap();
    assert!(memory.is_packed_incore_for_test());
    set_jk_storage(Some(JkStorage::Disk));
    let mut disk = ThreeIndexSource::build(op, &obs, &dfbs, needed / 4).unwrap();
    assert!(disk.is_spilled_for_test());
    set_jk_storage(None);
    let mut again =
        ThreeIndexSource::build_recomputing(op, obs.clone(), dfbs.clone(), needed / 4).unwrap();
    assert!(!again.is_spilled_for_test() && !again.is_incore());
    let in_core = {
        let mut d = ThreeIndexSource::build_dressed(&mut memory, &m, usize::MAX).unwrap();
        assert!(d.is_incore());
        fingerprint(&mut d)
    };

    // The dressing beside `budget - free` bytes held elsewhere: bits, heap, the
    // bytes charged, and the recorded choice.
    let run = |raw: &mut ThreeIndexSource, budget: usize, free: usize| {
        let (_, pool) = install_resolved_global(Some(budget));
        let held = (free < budget).then(|| reserve_global("elsewhere", budget - free).unwrap());
        let (heap, mut d) = peak_of(|| ThreeIndexSource::build_dressed(raw, &m, budget).unwrap());
        assert!(d.is_spilled_for_test());
        let charge = pool.peak_bytes() - (budget - free);
        let all = snapshot();
        let choice: Choice = all
            .into_iter()
            .find(|c| c.site == "ri-k-spilled-dressing")
            .expect("the height is recorded");
        let bits = fingerprint(&mut d);
        drop((d, held));
        clear_global();
        eprintln!("heap {heap} B, charge {charge} B: {}", choice.describe());
        // The raw stream's blocks and the per-worker products are not in it.
        let beside = 4 * 128 * pair_row + (4 << 20);
        assert!(naux * pair_row > 2 * beside, "vacuous");
        assert!(heap <= charge + beside, "heap {heap} B, charge {charge} B");
        (bits, heap, choice)
    };

    let whole = format!("products of {naux} of {naux} rows");
    let (ample, tight) = (8 * needed, needed * 95 / 100);
    let mut heaps = Vec::new();
    let mut narrow = None;
    for raw in [&mut memory, &mut disk, &mut again] {
        let (bits, high, c) = run(raw, ample, needed * 98 / 100);
        assert_eq!(
            (c.chosen.as_str(), &c.narrowed, &c.changed),
            (whole.as_str(), &None, &None)
        );
        assert_eq!(
            bits, in_core,
            "one product per band is the in-core dressing"
        );
        let (bits, low, c) = run(raw, tight, tight);
        assert!(
            c.chosen != whole && c.narrowed.is_some() && c.changed.is_none(),
            "{c:?}"
        );
        let want = narrow.get_or_insert((bits, c.chosen.clone()));
        assert_eq!(
            (bits, c.chosen),
            *want,
            "one budget, two heights or two results"
        );
        heaps.push((high, low));
    }
    // The wide accumulator is really there, and gone where the budget holds the
    // raw tensor too. With raw out of memory the free bytes take several
    // products per pass, of the height the budget chose all the same.
    let (high, low) = heaps[0];
    assert!(high > low + naux * pair_row / 2, "{high} B against {low} B");
    let (_, _, c) = run(&mut disk, ample, needed * 6 / 10);
    assert!(c.chosen != whole && c.changed.is_some(), "{c:?}");
    assert!(c.describe().contains("CHANGED BY LIVE MEMORY"));

    // A caller's own budget, smaller than the run's: the height is that
    // budget's, and free memory is not blamed for it.
    install_resolved_global(Some(ample));
    let numeric = BudgetResolution {
        bytes: tight,
        source: BudgetSource::Explicit,
    };
    let mut d =
        ThreeIndexSource::build_dressed_band_at(&mut memory, &m, (tight, numeric), (0, naux))
            .unwrap();
    assert!(d.is_spilled_for_test());
    let all = snapshot();
    clear_global();
    let c = all.iter().find(|c| c.site == "ri-k-spilled-dressing");
    let c = c.expect("the height is recorded");
    assert!(c.narrowed.is_some() && c.changed.is_none(), "{c:?}");
    assert_eq!((fingerprint(&mut d), c.chosen.clone()), narrow.unwrap());
}
