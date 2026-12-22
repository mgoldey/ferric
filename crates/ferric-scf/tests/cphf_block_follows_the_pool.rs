//! The lockstep block width of the Hessian's CPHF comes from the band bytes it
//! is given (the run's budget), capped at the coordinate count, narrowed to the
//! pool's free bytes with a reported collapse, and refused by name below one
//! coordinate. The former fixed 32 MiB would give 9 at the first bar.
//!
//! In its own binary: it installs the process memory pool, which every test of
//! one binary shares.

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::memory::{reset_width_collapse_warnings, width_collapse_was_reported};
use ferric_core::FerricError;
use ferric_scf::hessian::cphf_block_width_for_test;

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
