//! The local response (`lr_propagator`) holds the arrays it keeps in the memory pool before it
//! makes them and until its log-dets are done: the segment coefficients, the propagators of all
//! times and the sums of all times. One test in this file: it reads the global pool.

use ferric_core::basis;
use ferric_core::memory::pool::{self, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::BOHR_INV_PER_ANG_INV;
use ferric_integrals::operator::Operator;
use ferric_rpa::lr_local_fit::LrLocalFit;
use ferric_rpa::lr_local_response::LrLocalResponse;
use ferric_rpa::rs_mp2_rpa::{rs_mp2_lr_rpa_on, RsMp2RpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;

#[test]
fn the_response_holds_its_arrays_until_the_log_dets_are_done() {
    let path = format!(
        "{}/../../testdata/molecules/alkane_4.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let sys = PreparedSystem::new(
        Molecule::load_xyz(&path).unwrap(),
        &basis::bundled("def2-svp").unwrap(),
    )
    .unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let scf = solve_rhf(
        &ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default()
            .with_energy_conv(1e-10)
            .with_density_conv(1e-9),
    )
    .unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("def2-svp-rifit").unwrap())
        .unwrap();
    let cfg = RsMp2RpaConfig {
        omega: 0.673 * BOHR_INV_PER_ANG_INV,
        lr_aux_threshold: Some(1e-2),
        frozen_core: 4,
        lr_local_fit: Some(LrLocalFit {
            inner: 2.0,
            outer: 3.0,
            response: Some(LrLocalResponse {
                propagator: (2.0, 3.5),
            }),
        }),
        ..Default::default()
    };
    pool::install_global(MemoryPool::with_capacity_bytes(8 << 30));
    let r = rs_mp2_lr_rpa_on(&aux, &scf, &cfg);
    pool::clear_global();
    let r = r.unwrap();
    let counts = r.lr.local_response.expect("the local response ran");
    let naux = r.lr_aux.expect("the small set").functions;
    let (no, nv) = (13, sys.basis().nbasis() - 17);
    let expected = 8
        * (counts.fit_elements
            + counts.times * naux * naux
            + counts.times * (no * no + nv));
    assert_eq!(counts.held_bytes, expected, "bytes held while the log-dets run");
}
