//! A spilled RI-K dressing has the bits of the in-core one at every budget and
//! with every amount of free memory, from a raw tensor in memory, on disk and
//! recomputed, and its accumulator is charged. Where the memory does not hold
//! one block of rows the GEMMs are half as tall, and the run record says so.
//!
//! Own binary, one test: the counting allocator, the pool and the storage
//! policy are process-wide.

use std::sync::Arc;

use ferric_core::basis;
use ferric_core::memory::choices::{snapshot, Choice};
use ferric_core::memory::pool::{clear_global, install_resolved_global, reserve_global};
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
fn a_spilled_dressing_has_the_in_core_bits_and_charges_its_accumulator() {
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

    // The dressing beside `budget - free` bytes held elsewhere: its heap, its
    // bits and its line in the run record.
    let run = |raw: &mut ThreeIndexSource, budget: usize, free: usize| {
        let (_, pool) = install_resolved_global(Some(budget));
        let held = (free < budget).then(|| reserve_global("elsewhere", budget - free).unwrap());
        let (heap, mut d) = peak_of(|| ThreeIndexSource::build_dressed(raw, &m, budget).unwrap());
        assert!(d.is_spilled_for_test());
        let charge = pool.peak_bytes() - (budget - free);
        let bits = fingerprint(&mut d);
        let mut noted = snapshot();
        noted.retain(|c| c.site == "ri-k-spilled-dressing");
        let noted: Choice = noted.pop().expect("the GEMM height is recorded");
        drop((d, held));
        clear_global();
        eprintln!("budget {budget} B, free {free} B: heap {heap} B, charge {charge} B");
        // The raw stream's blocks and the per-worker products are not in it.
        let beside = 4 * 128 * pair_row + (4 << 20);
        assert!(naux * pair_row > 2 * beside, "vacuous");
        assert!(heap <= charge + beside, "heap {heap} B, charge {charge} B");
        (heap, bits, noted)
    };
    let whole = |raw: &mut ThreeIndexSource, budget: usize, free: usize| {
        let (heap, bits, c) = run(raw, budget, free);
        assert_eq!(bits, in_core, "budget {budget}, free {free}");
        assert!(c.fitted.is_none() && c.changed.is_none(), "{c:?}");
        heap
    };

    let (ample, tight) = (8 * needed, needed * 95 / 100);
    let mut heaps = Vec::new();
    let mut half = Vec::new();
    for raw in [&mut memory, &mut disk, &mut again] {
        let high = whole(raw, ample, needed * 98 / 100);
        heaps.push((high, whole(raw, tight, tight)));
        whole(raw, ample, needed * 6 / 10);
        // Less than the metric, the raw stream and one block of rows take.
        half.push(run(raw, ample, needed / 5));
    }
    // The passes really differ: the accumulator holds the band at an ample
    // budget and a part of it where the raw tensor takes the room.
    let (high, low) = heaps[0];
    assert!(high > low + naux * pair_row / 2, "{high} B against {low} B");

    // The last resort: one height for every raw tier, and a neutral record.
    for (_, bits, c) in &half {
        assert_eq!(*bits, half[0].1, "{c:?}");
        assert_eq!(c.chosen, "products of 64 rows");
        assert!(c.fitted.is_some() && c.narrowed.is_none(), "{c:?}");
        assert!(!c.describe().contains("CHANGED BY LIVE MEMORY"), "{c:?}");
    }
}
