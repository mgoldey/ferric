//! RPA on references without a positive orbital-energy gap or without whole
//! occupations: its frequency integral has no value for either.

#[path = "../../ferric-mp2/tests/common/held_states.rs"]
mod held_states;

use ferric_integrals::operator::Operator;
use ferric_rpa::{run_pdep_rpa, run_u_pdep_rpa, PdepRpaConfig};
use held_states::{co_held_closed_shell, refusal, water_core_hole, water_smeared};

#[test]
fn open_shell_rpa_refuses_a_core_hole() {
    let h = water_core_hole();
    let (op, cfg) = (Operator::coulomb(), PdepRpaConfig::default());
    let why = refusal(
        "U-PDEP-RPA",
        run_u_pdep_rpa(&h.mol, &h.obs, &h.aux, op, &h.scf, &cfg),
    );
    assert!(
        why.contains("beta orbital energies are not gapped"),
        "{why}"
    );
}

#[test]
fn closed_shell_rpa_refuses_a_held_and_a_smeared_reference() {
    let (op, cfg) = (Operator::coulomb(), PdepRpaConfig::default());
    for (h, part) in [
        (co_held_closed_shell(), "not gapped"),
        (water_smeared(), "without Fermi smearing"),
    ] {
        let why = refusal(
            "PDEP-RPA",
            run_pdep_rpa(&h.mol, &h.obs, &h.aux, op, &h.scf, &cfg),
        );
        assert!(why.contains(part), "{why}");
    }
}
