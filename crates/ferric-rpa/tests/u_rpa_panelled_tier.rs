//! The open-shell (U-PDEP-RPA) frequency loop under an explicit budget.
//!
//! The loop could panel since its projections were hoisted, but nothing
//! passed it a budget: `run_u_pdep_rpa` ran and charged it at full width
//! whatever `[memory] budget_gb` said. It is now sized beside both spins'
//! resident planes and the AO tensor (`budget::panel_budget_beside`) and
//! charged at the width it takes. Pinned on OH/cc-pVDZ (UHF):
//!
//! 1. at an ample explicit budget the loop runs at full width and the energy
//!    is the unbudgeted one BIT FOR BIT (no panelled loop is counted);
//! 2. admission is monotone in the budget and the charged figure is `<= B`
//!    from the smallest admitted budget up;
//! 3. a run at the smallest admitted budget takes the panelled tier
//!    (observed on the loop counter) and its energy equals the unbudgeted
//!    one to 1e-10 Ha (panelling re-associates the DSYRK accumulation).
//!
//! Artifact hypothesis: if the budget were still dropped on the way to the
//! loop, (3) would complete without counting a panelled loop; if the charge
//! were still full width, the smallest admitted budget would be the
//! full-width charge and (3)'s `b_min < full` would fail.
//!
//! Mutation (applied to `src/lib.rs`, run, restored): `u_pdep_rpa_core`
//! passing `PanelAllowance::Unbudgeted` instead of `freq` to the frequency
//! loop → FAILS (3) on the counter.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::PdepRpaConfig;
use ferric_rpa::{run_u_pdep_rpa, u_pdep_charge_bytes};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;

fn oh() -> (
    Molecule,
    PreparedBasis,
    PreparedBasis,
    ferric_scf::ScfResult,
) {
    let mol = Molecule::parse_xyz("2\nOH\nO 0 0 0\nH 0 0 0.97\n", 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        &bounds,
        &RhfConfig::default()
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9)
            .with_max_iter(300),
    )
    .unwrap();
    assert!(uhf.converged);
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    (mol, obs, dfbs, uhf)
}

fn cfg(budget: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        trunc_thresh: 0.0,
        memory_budget_bytes: budget,
        ..Default::default()
    }
}

#[test]
fn the_open_shell_loop_panels_under_a_budget_and_is_exact_at_an_ample_one() {
    let (mol, obs, dfbs, uhf) = oh();
    let op = Operator::coulomb();
    let run = |b: Option<usize>| run_u_pdep_rpa(&mol, &obs, &dfbs, op, &uhf, &cfg(b));
    let counter = ferric_rpa::energy::panelled_frequency_loop_count;

    let e_ref = run(None).unwrap().e_rpa;

    // (1) Ample explicit budget: full width, bit for bit.
    let before = counter();
    let e_ample = run(Some(64usize << 30)).unwrap().e_rpa;
    assert_eq!(counter(), before, "an ample budget must not panel");
    assert_eq!(
        e_ample.to_bits(),
        e_ref.to_bits(),
        "{e_ample:.17e} vs {e_ref:.17e}"
    );

    // (2) Admission on a sweep from below the floor to beyond full width.
    let charge = |b: usize| u_pdep_charge_bytes(&mol, &obs, &dfbs, &cfg(Some(b))).unwrap();
    let floor = charge(1);
    let full = charge(usize::MAX / 4);
    assert!(floor < full, "vacuous: floor {floor} vs full width {full}");
    let mut smallest = None;
    let steps = 400usize;
    for k in 0..=steps {
        let b = floor / 2 + (full + full / 4 - floor / 2) * k / steps;
        let admitted = charge(b) <= b;
        if smallest.is_some() {
            assert!(admitted, "admitted below B = {b} but refused at it");
        } else if admitted {
            smallest = Some(b);
        }
    }
    let b_min = smallest.expect("some budget is admitted");
    assert!(
        b_min < full,
        "the smallest admitted budget {b_min} takes full width {full}"
    );

    // (3) At it: the loop panels and the energy does not move.
    let before = counter();
    let e = run(Some(b_min))
        .unwrap_or_else(|e| panic!("refused at the admitted budget {b_min}: {e}"))
        .e_rpa;
    assert!(
        counter() > before,
        "the run at {b_min} B did not take the panelled tier"
    );
    assert!(
        (e - e_ref).abs() < 1e-10,
        "panelled E = {e:.14} vs full width {e_ref:.14}"
    );
}
