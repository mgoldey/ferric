//! `molecular_dynamic_polarizability_pdep` holds `B(P|ia)`, its projection and
//! one matrix for each frequency in flight. The pool must see them, and a pool
//! too small for them must not end a run that completed before it did. One
//! test, because the pool is process-global.
//!
//! Planted mistakes: count one matrix whatever the thread count (the peaks at
//! one and three threads agree); reserve in place of count (the small pool
//! refuses).

use ferric_core::basis;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig};
use ferric_rpa::properties::molecular_dynamic_polarizability_pdep;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[test]
fn the_polarizability_counts_each_frequency_in_flight() {
    let xyz = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let cfg = PdepRpaConfig {
        quadrature: QuadratureConfig {
            n_points: 6,
            ..Default::default()
        },
        trunc_thresh: 0.0,
        need_inv_dielectric_freq: true,
        ..Default::default()
    };
    let rpa = ferric_rpa::run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();

    let run = |capacity, threads| {
        let ledger = MemoryPool::with_capacity_bytes(capacity);
        pool::install_global(ledger.clone());
        let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        let alpha = workers.unwrap().install(|| {
            // The AO tensor stays on disk, so it is not what a small pool refuses.
            molecular_dynamic_polarizability_pdep(&rpa, &mol, &obs, &dfbs, &rhf, op, Some(1000))
        });
        pool::clear_global();
        assert_eq!(ledger.outstanding_bytes(), 0);
        (alpha.unwrap(), ledger)
    };
    let (naux, nov) = (dfbs.nbasis(), 5 * 2);
    let m = rpa.dressed_eigenvectors.ncols();
    let held = |threads: usize| 8 * ((naux + m) * nov + threads * m * m);
    let (alpha, one) = run(1 << 30, 1);
    let (_, three) = run(1 << 30, 3);
    assert_eq!(three.peak_bytes() - one.peak_bytes(), held(3) - held(1));
    assert_eq!(one.peak_bytes(), held(1));

    let (short, ledger) = run(held(1) / 2, 1);
    assert_eq!(short, alpha);
    assert_eq!(ledger.over_budget_bytes(), Some(held(1)));
}
