//! A reduction band the pool starves down to one partial is reported through
//! `warn_width_collapsed`, and a band the pool leaves room for is not.
//!
//! # Artifact hypothesis
//!
//! If the report is real, a pool whose free memory is below the workers'
//! scratch (the C12 CAM-B3LYP 1.24 GiB case: 84 MB free against six 37 MB
//! chunk scratches) records a collapse of the band's label; an ample pool
//! records none. A missing report leaves the record empty in both.
//!
//! Own binary: it installs the process-global pool.

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::memory::{reset_width_collapse_warnings, width_collapse_was_reported};
use ferric_scf::reduce::{charge_band, resolve_band_bytes};

const STARVED: &str = "test band (starved pool)";
const AMPLE: &str = "test band (ample pool)";

#[test]
fn a_pool_starved_band_reports_its_collapse() {
    reset_width_collapse_warnings();
    let nbf = 298;
    let per_worker = 4 * 13 * nbf * nbf; // the packed DF-K chunk scratch
    let workers = 6;
    let band = resolve_band_bytes(usize::MAX);

    install_global(MemoryPool::with_capacity_bytes(84_000_000));
    let starved = charge_band(STARVED, band, nbf, per_worker, workers);
    assert_eq!(
        starved.band_bytes, 0,
        "the scratch alone should exceed the free pool"
    );
    drop(starved);
    assert!(
        width_collapse_was_reported(STARVED),
        "a band collapsed to one partial by the pool was not reported"
    );

    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let ample = charge_band(AMPLE, band, nbf, per_worker, workers);
    assert!(ample.band_bytes > 0);
    drop(ample);
    assert!(
        !width_collapse_was_reported(AMPLE),
        "a band the pool leaves room for was reported as collapsed"
    );
    clear_global();
}
