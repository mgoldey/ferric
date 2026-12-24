//! TDDFT excitation energies have the same bits with the AO 3-index source and
//! `B(P|ab)` in memory, on scratch disk and recomputed (`[memory] storage`),
//! and each run is checked to have put them there (`ferric_testkit::tiers`).
//!
//! * dense TDA and Casida, restricted and unrestricted, at an ample budget;
//! * CAM-B3LYP on both solvers: a second, erf-metric `B(P|ab)`;
//! * Davidson TDA under a budget `B(P|ab)` does not fit, so that it is read a
//!   few virtuals at a time: disk against recompute, and both against the
//!   in-memory energies.
//!
//! About 20 s (water and NH2 in 6-31G, water in cc-pVTZ).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};
use ferric_testkit::tiers::{assert_off_memory_tiers_agree, assert_tiers_agree, Moves, Tier};

/// Under the 7.5 MB of water/cc-pVTZ TDA with `B(P|ab)` in memory (its MO
/// chunk is as large again), with room for a few of its 53 virtuals.
const TIGHT: usize = 4_200_000;

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
/// The AO source has no recomputed tier here: it spills.
const AO_SOURCE: Moves<'static> = (AO_SPILL_LABEL, Tier::Disk);
const B_VV: Moves<'static> = ("B(P|ab) [b_vv]", Tier::Recompute);
const B_VV_ERF: Moves<'static> = ("B_erf(P|ab)", Tier::Recompute);
const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";

#[test]
fn excitation_energies_are_the_same_bits_on_every_tier() {
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    for (xyz, mult) in [(WATER, 1), (NH2, 2)] {
        let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let cfg = RhfConfig::default().with_max_iter(200);
        let scf = if mult == 1 {
            solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
        } else {
            solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
        }
        .unwrap();
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let cfg = TddftConfig {
                n_roots: 4,
                method,
                ..Default::default()
            };
            let what = format!("{method:?}, multiplicity {mult}");
            let e = assert_tiers_agree(&what, &[AO_SOURCE, B_VV], || {
                let r = run_tddft(&mol, &obs, &dfbs, &scf, &cfg).unwrap();
                r.excitation_energies
            });
            assert_eq!(e.len(), 4, "{what}: {e:?}");
        }
    }
}

/// Water with a converged RHF (`xc = None`) or RKS reference.
fn water(
    obs: &str,
    aux: &str,
    xc: Option<&str>,
) -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
    let op = Operator::coulomb();
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default();
    let cfg = match xc {
        Some(xc) => cfg.with_xc(xc).with_ks_fits(),
        None => cfg,
    };
    let scf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    (mol, obs, dfbs, scf)
}

#[test]
fn both_operators_of_a_range_separated_hybrid_leave_memory() {
    let (mol, obs, dfbs, scf) = water("6-31g", "cc-pvdz-ri", Some("HYB_GGA_XC_CAM_B3LYP"));
    for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
        let cfg = TddftConfig {
            n_roots: 2,
            xc: Some("HYB_GGA_XC_CAM_B3LYP".into()),
            solver,
            ..Default::default()
        };
        let what = format!("CAM-B3LYP, {solver:?}");
        assert_tiers_agree(&what, &[AO_SOURCE, B_VV, B_VV_ERF], || {
            let r = run_tddft(&mol, &obs, &dfbs, &scf, &cfg).unwrap();
            r.excitation_energies
        });
    }
}

/// `B(P|ab)` alone is 3.2 MB here. The panel height changes the GEMM shapes,
/// so the bits are compared between the two tiers, which share it; against
/// the in-memory run the roots agree to the Davidson residual, 1e-6, squared
/// (a Hermitian eigenvalue), with room for round-off.
#[test]
fn a_budget_below_b_vv_reads_it_in_panels() {
    let (mol, obs, dfbs, scf) = water("cc-pvtz", "cc-pvtz-ri", None);
    let run = |budget: Option<usize>| {
        let cfg = TddftConfig {
            n_roots: 2,
            method: TddftMethod::Tda,
            solver: TddftSolver::Davidson,
            memory_budget_bytes: budget,
            ..Default::default()
        };
        run_tddft(&mol, &obs, &dfbs, &scf, &cfg)
            .unwrap()
            .excitation_energies
    };
    let tight = assert_off_memory_tiers_agree("TDA in panels", &[B_VV], || run(Some(TIGHT)));
    for (t, w) in tight.iter().zip(run(None)) {
        assert!((t - w).abs() < 1e-9, "{t} in panels, {w} in memory");
    }
}
