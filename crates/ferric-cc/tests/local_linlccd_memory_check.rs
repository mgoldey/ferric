//! The shared early memory check (`ferric_mp2::local_memory`) on the local
//! LinLCCD driver: one byte under the reported minimum is refused by the
//! early check, before the localization and the integrals; a run at EXACTLY
//! the minimum is admitted by every later gate of the run (the ladder plan
//! commit included) and reproduces the unbudgeted energy.
//!
//! HOW THIS FAILS IF BROKEN: a ladder charge above the driver's own plan
//! fails the at-minimum run; a missing entry check lets the short run reach
//! the localization, so its refusal is not the early check's.
//!
//! Water/6-31G with cc-pVDZ-RI, frozen core 1: seconds.

use ferric_cc::linlccd::LadderVariant;
use ferric_cc::linlccd_amplitude::{
    amplitude_linlccd_on, AmplitudeLinLccdConfig, LocalLinLccdMemory,
};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_mp2::local_memory::{local_memory_minimum, LocalShapes};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;

const FC: usize = 1;

#[test]
fn local_linlccd_runs_at_its_minimum_and_not_below() {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/water.xyz",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    let shapes = LocalShapes::of_reference(sys.mol(), &rhf, aux.basis().nbasis(), FC).unwrap();
    for (variant, eps) in [(LadderVariant::Hh, 1e-4), (LadderVariant::Full, 0.0)] {
        let run = |b| {
            let cfg = AmplitudeLinLccdConfig {
                eps,
                frozen_core: FC,
                eri3_budget_bytes: b,
                ..Default::default()
            };
            amplitude_linlccd_on(&aux, &rhf, &cfg, variant).map(|r| r.e_corr)
        };
        let min = local_memory_minimum("t", &LocalLinLccdMemory { eps, variant }, &shapes);
        let free = run(None).unwrap();
        let at = run(Some(min)).unwrap_or_else(|e| panic!("{variant:?} at {min} B: {e}"));
        assert!((at - free).abs() < 1e-10, "{variant:?}: {at} vs {free}");
        let msg = run(Some(min - 1)).unwrap_err().to_string();
        assert!(
            msg.contains("refused before the localization and the integrals")
                && msg.contains(&format!("({min} bytes)")),
            "{variant:?}: not the early check's refusal: {msg}"
        );
    }
}
