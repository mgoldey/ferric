//! A spilled 3-index source holds blocks of its tensor, not of its budget: under
//! a budget far above the tensor, with the disk tier forced by a full pool, the
//! heap stays within what the plan states. Own binary, one test: the counting
//! allocator and the pool are process-wide.

use ferric_core::basis;
use ferric_core::memory::pool::{install_global, MemoryPool};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::jk_storage::Tier;
use ferric_integrals::three_index_source::{planned_residency, ThreeIndexSource};
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

/// Integral engines, thread stacks' heads and the aligned I/O buffers' slack.
const ALLOWANCE: usize = 4 << 20;

/// Fails when the read-back block is sized by the budget alone (half of it).
#[test]
fn a_spilled_source_holds_blocks_of_its_tensor_not_of_its_budget() {
    let mol = ferric_testkit::molecules::water_xyz();
    let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
    let (obs, aux) = (prep("cc-pvqz"), prep("cc-pvqz-ri"));
    let (nao, naux) = (obs.nbasis(), aux.nbasis());
    let row = nao * nao * 8;
    let pair_row = nao * (nao + 1) / 2 * 8;
    const BUDGET: usize = 1 << 30;
    assert!(BUDGET / 2 > 4 * naux * row + ALLOWANCE, "vacuous budget");
    assert!(
        2 * naux * row > 2 * ALLOWANCE,
        "the allowance hides a block"
    );
    install_global(MemoryPool::with_capacity_bytes(1));
    let (tier, planned) = planned_residency(nao, naux, BUDGET);
    assert_eq!((tier, planned), (Tier::Spill, 2 * naux * row));

    let op = Operator::coulomb();
    let (built, src) = peak_of(|| ThreeIndexSource::build(op, &obs, &aux, BUDGET).unwrap());
    let mut src = src;
    assert!(src.is_spilled_for_test());
    assert!(built <= planned + ALLOWANCE, "build: {built} > {planned}");

    let mut rows = 0;
    let (read, _) = peak_of(|| {
        src.for_each_block(|b| {
            rows += b.data.shape()[0];
            Ok(())
        })
        .unwrap()
    });
    assert_eq!(rows, naux);
    let charge = naux * (row + pair_row);
    assert!(read <= charge + ALLOWANCE, "read back: {read} > {charge}");
    src.release_scratch();

    let mut largest = 0;
    let (packed, _) = peak_of(|| {
        src.for_each_packed_block(4, |b| {
            largest = largest.max(b.data.nrows());
            Ok(())
        })
        .unwrap()
    });
    let charge = 3 * largest * pair_row;
    assert!(packed <= charge + ALLOWANCE, "stream: {packed} > {charge}");
    eprintln!("nao {nao} naux {naux}: build {built}, read back {read}, packed stream {packed}");
}
