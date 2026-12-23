//! The analytic Hessians have the same bits with their first-order AO
//! matrices (`∂S/∂x`, `∂F/∂x|_D`) in memory and on scratch disk (`[memory]
//! storage`), built whole or a few atoms at a time, and each run is checked to
//! have put them there (`ferric_testkit::tiers`). They have no recomputed
//! form: `storage = "recompute"` puts them on disk.
//!
//! The panel width cannot change a bit either (each element sees the same
//! additions in the same order), so the runs under a budget that forces
//! panels are compared with the ample ones exactly.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::hessian::rij_support::FIRST_ORDER_LABELS;
use ferric_scf::hessian::{rhf_hessian, rks_moving_grid_hessian, rohf_hessian, uhf_hessian};
use ferric_scf::options::AuxBasis;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, placed_under, policy_lock, Moves,
    StoragePolicy, Tier,
};

const WATER: &str = "3\nH2O\nO 0.01 -0.02 0.12\nH 0.03 0.77 -0.46\nH -0.02 -0.74 -0.49\n";
const NH2: &str = "3\nNH2\nN 0.01 0.00 0.150\nH 0.00 0.800 -0.450\nH 0.02 -0.780 -0.460\n";
const STORES: &[Moves<'static>] = &[
    (FIRST_ORDER_LABELS[0], Tier::Disk),
    (FIRST_ORDER_LABELS[1], Tier::Disk),
];

#[derive(Clone, Copy, Debug)]
enum Ref {
    Rhf,
    RhfRiJ,
    Uhf,
    Rohf,
    Rks,
}

struct Sys {
    kind: Ref,
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    scf: ScfResult,
    cfg: RhfConfig,
}

/// Water or the NH2 doublet in 6-31G with a converged reference.
fn system(kind: Ref) -> Sys {
    let mol = match kind {
        Ref::Uhf | Ref::Rohf => Molecule::parse_xyz(NH2, 0, 2),
        _ => Molecule::parse_xyz(WATER, 0, 1),
    }
    .unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let mut cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9)
        .with_df_j_aux(AuxBasis::Off)
        .with_df_k_aux(AuxBasis::Off);
    match kind {
        Ref::RhfRiJ => {
            cfg = cfg.with_df_j_aux(AuxBasis::parse("def2-universal-jkfit").unwrap());
        }
        // Any grid does: every tier runs the same one.
        Ref::Rks => {
            cfg = cfg.with_xc("PBE0").with_dft_grid(AtomicGridConfig {
                n_radial: 30,
                n_angular: 110,
                prune: None,
                weight_cut: None,
                partition: ferric_dft::becke::PartitionScheme::Becke,
            });
        }
        _ => {}
    }
    let scf = match kind {
        Ref::Uhf => solve_uhf(&ctx, &mol, &prep, &bounds, &cfg),
        Ref::Rohf => solve_rohf(&ctx, &mol, &prep, op, &bounds, &cfg),
        _ => solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg),
    }
    .unwrap();
    assert!(scf.converged, "{kind:?}");
    Sys {
        kind,
        mol,
        prep,
        bounds,
        scf,
        cfg,
    }
}

/// The Hessian's elements at the budget `bytes` (0: the default).
fn hessian(s: &Sys, bytes: usize) -> Vec<f64> {
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let mut cfg = s.cfg.clone();
    cfg.three_index_budget_bytes = bytes;
    let run = match s.kind {
        Ref::Uhf => uhf_hessian,
        Ref::Rohf => rohf_hessian,
        Ref::Rks => rks_moving_grid_hessian,
        Ref::Rhf | Ref::RhfRiJ => rhf_hessian,
    };
    run(&ctx, &s.mol, &s.prep, op, &s.bounds, &s.scf, &cfg)
        .unwrap()
        .iter()
        .copied()
        .collect()
}

fn no_second_derivatives() -> bool {
    let order = ferric_integrals::engine::libint_max_deriv_order();
    if order < 2 {
        eprintln!("SKIP: libint2 without second derivatives (order {order})");
    }
    order < 2
}

#[test]
fn every_hessian_has_the_same_bits_on_every_tier() {
    if no_second_derivatives() {
        return;
    }
    for kind in [Ref::Rhf, Ref::RhfRiJ, Ref::Uhf, Ref::Rohf, Ref::Rks] {
        let s = system(kind);
        let h = assert_tiers_agree(&format!("{kind:?} Hessian"), STORES, || {
            hessian(&s, 1 << 30)
        });
        assert!(h.iter().any(|x| x.abs() > 0.1), "{kind:?}: {h:?}");
    }
}

/// A budget of two and a half coordinate sets does not hold the matrices: the
/// run builds them one atom at a time on disk, by itself, with the ample
/// run's bits.
#[test]
fn a_tight_budget_builds_atom_panels_on_disk() {
    if no_second_derivatives() {
        return;
    }
    for kind in [Ref::Rhf, Ref::Uhf, Ref::Rohf] {
        let s = system(kind);
        let n = s.prep.nbasis();
        let tight = 8 * 9 * n * n * 5 / 2;
        let what = format!("{kind:?} Hessian at {tight} B");
        let cut = assert_off_memory_tiers_agree(&what, STORES, || hessian(&s, tight));
        let _g = policy_lock();
        let (auto, placed) = placed_under(StoragePolicy::Auto, || hessian(&s, tight));
        assert!(
            placed
                .iter()
                .any(|p| p.what == FIRST_ORDER_LABELS[0] && p.tier == Tier::Disk),
            "{what}: {placed:?}"
        );
        let (ample, placed) = placed_under(StoragePolicy::Auto, || hessian(&s, 1 << 30));
        assert!(placed.is_empty(), "{placed:?}");
        for (label, h) in [("disk", &cut), ("auto", &auto)] {
            assert!(
                h.iter()
                    .zip(&ample)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{what}, {label}: differs from the ample run"
            );
        }
    }
}
