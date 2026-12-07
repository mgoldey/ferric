//! The unpacked in-core tier is hard-charged against the shared memory pool,
//! so it must be admitted against what the pool has FREE, as the packed tier
//! already is (`mwe_packed_tier_respects_pool.rs`).
//!
//! A raw tensor that fits `budget_bytes` unpacked, built while something else
//! holds part of the pool (RI-J's tensor on another aux basis), used to be
//! admitted unpacked and then refused by the
//! pool with `MemoryExhausted`, although a smaller budget (packed or spilled)
//! ran. Now it takes the packed tier when the pool can hold that, and spills
//! when it cannot.
//!
//! Own test binary: it installs the PROCESS-GLOBAL pool.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::jk_storage::{memory_tier_within, Tier};
use ferric_integrals::three_index_source::ThreeIndexSource;

fn fixture() -> (PreparedBasis, PreparedBasis) {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").expect("alkane_3.xyz");
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
    (obs, dfbs)
}

#[test]
fn an_unpacked_fit_beside_a_resident_plane_takes_a_smaller_tier_instead_of_failing() {
    let (obs, dfbs) = fixture();
    let op = Operator::coulomb();
    let (nao, naux) = (obs.nbasis(), dfbs.nbasis());
    let unpacked = naux * nao * nao * 8;
    let packed = naux * (nao * (nao + 1) / 2) * 8;
    let budget = unpacked; // the unpacked tensor fits the budget exactly
                           // Something else already holds 10% of the pool: unpacked no longer fits
                           // what is free, packed (plus its scratch headroom) still does.
    let held = budget / 10;
    assert!(
        packed + 64 * nao * nao * 8 <= budget - held,
        "fixture: packed must fit beside the held plane"
    );

    clear_global();
    install_global(MemoryPool::with_capacity_bytes(budget));
    let other = global().unwrap().reserve("resident plane", held).unwrap();
    let src = ThreeIndexSource::build(op, &obs, &dfbs, budget);
    let packed_taken = src.map(|s| s.is_packed_incore_for_test());
    drop(other);
    clear_global();
    assert!(
        matches!(packed_taken, Ok(true)),
        "an unpacked tensor the pool cannot hold must fall to the packed tier, not be \
         refused (got {:?})",
        packed_taken.map_err(|e| e.to_string())
    );

    // Trivial limit: an empty pool of the same size admits it unpacked, as
    // the budget alone did.
    install_global(MemoryPool::with_capacity_bytes(budget));
    let src = ThreeIndexSource::build(op, &obs, &dfbs, budget).unwrap();
    let unpacked_taken = src.is_incore();
    drop(src);
    clear_global();
    assert!(
        unpacked_taken,
        "with the pool free the unpacked tier is unchanged"
    );
}

/// The pure tier rule: monotone in the free pool and in the budget, and the
/// budget test alone when the pool is unlimited.
#[test]
fn memory_tier_is_monotone_in_budget_and_pool() {
    let (nao, band) = (60usize, 300usize);
    let rank = |t: Option<Tier>| match t {
        Some(Tier::InCore) => 2,
        Some(Tier::InCorePacked) => 1,
        _ => 0,
    };
    let unpacked = band * nao * nao * 8;
    let steps: Vec<usize> = (1..=40).map(|i| unpacked * i / 20).collect();
    for &b in &steps {
        let mut last = 0;
        for &free in &steps {
            let r = rank(memory_tier_within(nao, band, b, free));
            assert!(
                r >= last,
                "tier fell as the pool grew (budget {b}, free {free})"
            );
            last = r;
        }
        assert_eq!(
            memory_tier_within(nao, band, b, usize::MAX) == Some(Tier::InCore),
            unpacked <= b,
            "with no pool the unpacked test is the budget test"
        );
    }
    for &free in &steps {
        let mut last = 0;
        for &b in &steps {
            let r = rank(memory_tier_within(nao, band, b, free));
            assert!(
                r >= last,
                "tier fell as the budget grew (budget {b}, free {free})"
            );
            last = r;
        }
    }
}
