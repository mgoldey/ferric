//! The batch that builds GW's screened elements is charged to the memory pool
//! and holds no more than its charge. Its width comes from the shape alone, so
//! any pool that holds it gives the same bits; a pool that does not halves it, a
//! recorded change, down to one state.
//!
//! In its own binary: it installs the process memory pool and counts the heap.

use ferric_core::memory::choices;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::FerricError;
use ferric_gw::budget::screened_batch_bytes;
use ferric_gw::sigma::screened_elements_rows;
use ferric_testkit::heap::{peak_of, Counting};
use ndarray::{Array2, Array3};

#[global_allocator]
static HEAP: Counting = Counting;

const M: usize = 60;
const N_STATES: usize = 40;
const N_ACT: usize = 100;
const N_QUAD: usize = 3;
/// States per product at this shape: 2048 columns of 100, in a power of two.
const NORMAL: usize = 32;
const SITE: &str = "gw-screened-batch";

fn inputs() -> (Vec<usize>, Array3<f64>, Vec<Array2<f64>>) {
    let wave = |x: usize| (x as f64 * 0.7391).sin();
    let m_proj = Array3::from_shape_fn((M, N_STATES, N_ACT), |(a, r, n)| {
        wave(a * 7919 + r * 104_729 + n * 31)
    });
    let w = (0..N_QUAD)
        .map(|k| Array2::from_shape_fn((M, M), |(a, b)| wave(a * b + a + b + 17 * k)))
        .collect();
    ((0..N_STATES).collect(), m_proj, w)
}

fn bytes(states: usize) -> usize {
    screened_batch_bytes(M, states, N_ACT, N_QUAD)
}

#[test]
fn the_batch_holds_its_charge_and_halves_when_it_does_not_fit() {
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    let (rows, m_proj, w) = inputs();
    let result = N_STATES * N_ACT * N_QUAD * 8;
    // The run in a pool of `capacity` bytes, its heap peak and its record.
    let run = |capacity: usize| {
        install_global(MemoryPool::with_capacity_bytes(capacity));
        let (peak, out) = peak_of(|| screened_elements_rows(&rows, &m_proj, &w));
        // The record lives in the pool: read it before the pool goes.
        let taken = choices::snapshot().into_iter().find(|c| c.site == SITE);
        clear_global();
        (peak, out, taken)
    };
    let bits = |v: &[Array2<f64>]| -> Vec<u64> {
        v.iter()
            .flat_map(|a| a.iter().map(|x| x.to_bits()))
            .collect()
    };
    let unpooled = screened_elements_rows(&rows, &m_proj, &w).unwrap();
    // Small bookkeeping: the list of results, the GEMM's column blocks.
    let slack = 64 << 10;
    for (capacity, states) in [
        (1 << 30, NORMAL),
        (bytes(NORMAL), NORMAL),
        (bytes(NORMAL) - 1, NORMAL / 2),
        (bytes(5), 4),
        (bytes(1), 1),
    ] {
        let (peak, out, taken) = run(capacity);
        let out = out.unwrap();
        let taken = taken.expect("the width is in the run record");
        assert_eq!(taken.chosen, format!("{states} states per product"));
        let least = states < NORMAL;
        assert_eq!(taken.changed.is_some() || taken.narrowed.is_some(), least);
        let held = bytes(states) + result + slack;
        eprintln!("{states} states: heap {peak}, charge and result {held}");
        assert!(peak <= held, "{states} states: {peak} > {held}");
        assert!(peak >= bytes(states), "vacuous: {peak}");
        if !least {
            assert_eq!(bits(&out), bits(&unpooled), "same width, same bits");
        }
        for (a, b) in out.iter().zip(&unpooled) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-10, "{states} states: {x} vs {y}");
            }
        }
    }
    // One state is less than the three arrays the uncharged code held for it.
    assert!(bytes(1) < 3 * M * N_ACT * 8);
    match run(bytes(1) - 1).1 {
        Err(FerricError::MemoryExhausted(_)) => {}
        other => panic!("one byte short of one state: {:?}", other.map(|v| v.len())),
    }
}
