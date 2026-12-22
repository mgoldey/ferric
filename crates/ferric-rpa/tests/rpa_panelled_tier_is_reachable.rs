//! The closed-shell PDEP-RPA pre-flight under an explicit budget.
//!
//! The frequency panel used to be sized against `budget - y` while the
//! pre-flight then charged the hard planes and the AO tensor on top, so every
//! run that needed a panel was refused: the panelled tier was unreachable
//! under an explicit budget. It is now sized beside those planes
//! (`budget::panel_budget_beside`). The properties pinned here, on the real
//! charge function of water/cc-pVDZ (aux-basis log-det route):
//!
//! 1. admission is monotone in the budget: admitted at `B` implies admitted at
//!    every `B' > B`;
//! 2. the charged total is `<= B` whenever the width-1 floor fits;
//! 3. a run at the smallest admitted budget actually takes the panelled tier
//!    (observed on a counter, since completion cannot tell) and its energy
//!    equals the unbudgeted full-width one to 1e-10 Ha.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::PdepRpaConfig;
use ferric_rpa::energy_route::{aux_route_charge_bytes, run_pdep_rpa_energy};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

fn water() -> (
    Molecule,
    PreparedBasis,
    PreparedBasis,
    ferric_scf::ScfResult,
) {
    let path = format!(
        "{}/../../testdata/molecules/water.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&path).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_density_conv(1e-9),
    )
    .unwrap();
    (mol, obs, dfbs, rhf)
}

fn cfg(budget: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        need_eigenvalues_freq: false,
        // Every mode kept: the aux-basis log-det route, whose charge
        // `aux_route_charge_bytes` reports.
        trunc_thresh: 0.0,
        memory_budget_bytes: budget,
        ..Default::default()
    }
}

#[test]
fn the_panelled_tier_is_reachable_and_admission_is_monotone() {
    let (mol, obs, dfbs, rhf) = water();
    let charge = |b: usize| aux_route_charge_bytes(&mol, &obs, &dfbs, &cfg(Some(b))).unwrap();
    // A 1-byte budget leaves no room beside the planes: the width-1 floor.
    let floor = charge(1);
    let full = charge(usize::MAX / 4);
    assert!(
        floor < full,
        "vacuous: no panelled tier between the floor {floor} and full width {full}"
    );

    // Property 2 on a sweep from the floor to beyond full width, and
    // property 1 (monotone admission) on the same sweep from below the floor.
    let mut admitted_once = false;
    let mut smallest = None;
    let steps = 400usize;
    for k in 0..=steps {
        let b = floor / 2 + (full + full / 4 - floor / 2) * k / steps;
        let total = charge(b);
        let admitted = total <= b;
        if b >= floor {
            assert!(admitted, "B = {b} >= floor {floor} but charged {total}");
        }
        if admitted_once {
            assert!(
                admitted,
                "admitted below B = {b} but refused at it ({total})"
            );
        }
        if admitted && !admitted_once {
            smallest = Some(b);
        }
        admitted_once |= admitted;
    }
    let b_min = smallest.expect("some budget is admitted");
    assert!(
        b_min < full,
        "the smallest admitted budget {b_min} takes full width"
    );

    // Property 3: run at it; the loop must panel and the energy must not move.
    let e_ref = run_pdep_rpa_energy(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &cfg(None))
        .unwrap()
        .e_rpa;
    let before = ferric_rpa::energy::panelled_frequency_loop_count();
    let e = run_pdep_rpa_energy(
        &mol,
        &obs,
        &dfbs,
        Operator::coulomb(),
        &rhf,
        &cfg(Some(b_min)),
    )
    .unwrap_or_else(|e| panic!("refused at the admitted budget {b_min}: {e}"))
    .e_rpa;
    assert!(
        ferric_rpa::energy::panelled_frequency_loop_count() > before,
        "the run at {b_min} B did not take the panelled tier"
    );
    assert!(
        (e - e_ref).abs() < 1e-10,
        "panelled E = {e:.14} vs full width {e_ref:.14}"
    );
}
