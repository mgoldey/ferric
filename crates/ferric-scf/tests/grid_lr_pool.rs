//! `GridLrCoulomb` and the process memory pool, in a binary of its own: it
//! installs and clears the process-global pool, which would race with the
//! other grid tests' reservations if they shared a process.
//!
//! A Python caller installs one pool per call, so the pool that charged the
//! stored grids at construction is gone when `build` runs. Each build must
//! then charge those grids to its own pool as well as its scratch.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::grid_lr::GridLrCoulomb;
use ndarray::Array2;

#[test]
fn a_build_under_a_later_pool_charges_the_stored_grids_there() {
    let path = format!(
        "{}/../../testdata/molecules/alkane_2.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&path).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let d = Array2::<f64>::eye(prep.nbasis());

    let first = MemoryPool::with_capacity_bytes(1 << 34);
    install_global(first.clone());
    let g = GridLrCoulomb::new(&prep, 0.3, 1.0, 10.0, 1e-11, None).unwrap();
    let stored = g.memory_bytes();
    assert_eq!(first.outstanding_bytes(), stored);
    let setup_peak = first.peak_bytes();
    let scratch = g.build_bytes(rayon::current_num_threads().max(1));

    // A later pool with room for the scratch but not the stored grids too.
    clear_global();
    install_global(MemoryPool::with_capacity_bytes(scratch + stored - 1));
    let err = g.build(&d).unwrap_err();
    assert!(matches!(err, FerricError::MemoryExhausted(_)), "{err}");

    // Room for both: accepted, and everything is credited back afterwards.
    clear_global();
    let later = MemoryPool::with_capacity_bytes(scratch + stored);
    install_global(later.clone());
    g.build(&d).unwrap();
    assert_eq!(later.outstanding_bytes(), 0);
    assert_eq!(later.peak_bytes(), scratch + stored);

    // Under the construction pool only the scratch is charged again.
    clear_global();
    install_global(first.clone());
    g.build(&d).unwrap();
    // Stored + scratch, not twice the stored grids (the set-up peak may be higher).
    assert_eq!(first.peak_bytes(), setup_peak.max(stored + scratch));
    assert!(first.peak_bytes() < setup_peak.max(2 * stored + scratch));
    assert_eq!(first.outstanding_bytes(), stored);
    drop(g);
    assert_eq!(first.outstanding_bytes(), 0);
    clear_global();
}
