//! The lockstep block width of the Hessian's CPHF comes from the band bytes it
//! is given (the run's budget), capped at the coordinate count, narrowed to the
//! pool's free bytes with a reported collapse, and refused by name below one
//! coordinate. The former fixed 32 MiB would give 9 at the first bar.
//!
//! In its own binary: it installs the process memory pool, which every test of
//! one binary shares.

use ferric_core::basis;
use ferric_core::memory::pool::{
    clear_global, install_global, install_resolved_global, MemoryPool,
};
use ferric_core::memory::{
    choices, reset_width_collapse_warnings, width_collapse_was_reported, BudgetResolution,
    BudgetSource, NOMINAL_BUDGET_BYTES,
};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::hessian::{
    cphf_block_width_at_free_memory_for_test, cphf_block_width_for_test, rhf_hessian,
};
use ferric_scf::incore_jk::EriMode;
use ferric_scf::options::AuxBasis;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[test]
fn cphf_block_width_follows_the_band_bytes_and_the_pool() {
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    let (nbf, per, ncoord) = (10, 2, 9);
    let unit = 2 * per * nbf * nbf * 8;
    let plane = cphf_block_width_for_test((nbf, per, ncoord), 1).1;
    let width = |band: usize| cphf_block_width_for_test((nbf, per, ncoord), band).0;
    assert_eq!(width(4 * unit).unwrap(), 4, "band bytes set the width");
    assert_eq!(width(1 << 30).unwrap(), ncoord, "capped at the coordinates");
    assert_eq!(width(1).unwrap(), 1, "at least one coordinate");
    install_global(MemoryPool::with_capacity_bytes(2 * unit + 100));
    assert_eq!(width(1 << 30).unwrap(), 2, "narrowed to the pool");
    let recorded = || choices::snapshot().pop().expect("the width is recorded");
    assert!(recorded().changed.is_some(), "{:?}", recorded());
    clear_global();
    // A pool that is the set budget is as short at every run.
    install_resolved_global(Some(2 * unit + 100));
    assert_eq!(width(1 << 30).unwrap(), 2);
    let c = recorded();
    assert!(c.narrowed.is_some() && c.changed.is_none(), "{c:?}");
    clear_global();
    reset_width_collapse_warnings();
    install_global(MemoryPool::with_capacity_bytes(unit + 100));
    assert_eq!(width(1 << 30).unwrap(), 1);
    assert!(
        width_collapse_was_reported(plane),
        "a collapse to one coordinate must be reported"
    );
    clear_global();
    install_global(MemoryPool::with_capacity_bytes(unit / 2));
    match width(1 << 30) {
        Err(FerricError::MemoryExhausted(msg)) => assert!(msg.contains(plane), "{msg}"),
        other => panic!("expected a refusal naming the block, got {other:?}"),
    }
}

/// Without a set budget the width comes from the nominal one: free memory that
/// holds the block does not move it, and too little of it narrows the block. A
/// set budget never reads the free memory.
#[test]
fn free_memory_narrows_the_block_only_when_it_does_not_hold_it() {
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    // 32 MB a coordinate: 16 to the 512 MiB band, 1.02 GB of free memory.
    let shape = (1000, 2, 60);
    let unit = 2 * 2 * 1000 * 1000 * 8;
    let at = |bytes, source, live| {
        let numeric = BudgetResolution { bytes, source };
        cphf_block_width_at_free_memory_for_test(shape, numeric, live).unwrap()
    };
    let unset = |live| at(NOMINAL_BUDGET_BYTES, BudgetSource::Nominal, live);
    // A quarter of 1.1 GB, the former rule, holds 8 coordinates.
    assert_eq!(unset(1_100_000_000), 16);
    assert_eq!(unset(64_000_000_000), 16);
    assert_eq!(unset(2 * 5 * unit), 5, "narrowed to the free memory");
    assert_eq!(unset(0), 1, "at least one coordinate");
    assert_eq!(at(NOMINAL_BUDGET_BYTES, BudgetSource::Explicit, 0), 16);
}

/// The whole Hessian of a run without a set budget has the same bits in two
/// pools of different size that both hold it.
#[test]
fn two_ample_pools_give_the_same_hessian_bits() {
    if ferric_integrals::engine::libint_max_deriv_order() < 2 {
        eprintln!("SKIP: libint2 without second derivatives");
        return;
    }
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    let xyz = "3\nH2O\nO 0.01 -0.02 0.12\nH 0.03 0.77 -0.46\nH -0.02 -0.74 -0.49\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let (op, ctx) = (Operator::coulomb(), ParallelContext::default());
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_df_j_aux(AuxBasis::Off)
        .with_df_k_aux(AuxBasis::Off);
    cfg.eri = EriMode::Direct;
    let scf = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
    let bits = |capacity: usize| -> Vec<u64> {
        install_global(MemoryPool::with_capacity_bytes(capacity));
        let h = rhf_hessian(&ctx, &mol, &prep, op, &bounds, &scf, &cfg).unwrap();
        clear_global();
        h.iter().map(|x| x.to_bits()).collect()
    };
    assert_eq!(bits(1 << 30), bits(6 << 30));
}
