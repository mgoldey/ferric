//! Coupled cluster on references it cannot use as they are: smeared
//! occupations, and a core hole under a frozen core.

#[path = "../../ferric-mp2/tests/common/held_states.rs"]
mod held_states;

use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::u_ccsd::u_ccsd;
use ferric_cc::CcConfig;
use ferric_integrals::operator::Operator;
use held_states::{refusal, water_core_hole, water_smeared};

fn frozen(frozen_core: usize) -> CcConfig {
    CcConfig {
        frozen_core,
        ..Default::default()
    }
}

#[test]
fn ccsd_refuses_a_smeared_reference() {
    let h = water_smeared();
    let op = Operator::coulomb();
    let why = refusal(
        "CCSD",
        ccsd_closed_shell(&h.mol, &h.obs, &h.aux, op, &h.scf, &frozen(0)),
    );
    assert!(why.contains("without Fermi smearing"), "{why}");
}

#[test]
fn uccsd_refuses_a_frozen_core_with_a_hole_in_it() {
    let h = water_core_hole();
    let op = Operator::coulomb();
    let why = refusal(
        "UCCSD",
        u_ccsd(&h.mol, &h.obs, &h.aux, op, &h.scf, &frozen(1)),
    );
    assert!(why.contains("Set frozen_core = 0"), "{why}");
}
