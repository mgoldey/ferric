//! The analytic Hessians have the same bits with their first-order AO
//! matrices (`∂S/∂x`, `∂F/∂x|_D`) in memory and on scratch disk (`[memory]
//! storage`), built whole or a few atoms at a time, and each run is checked to
//! have put them there (`ferric_testkit::tiers`). They have no recomputed
//! form: `storage = "recompute"` puts them on disk. The Kohn-Sham Hessians add
//! the response's orbitals on the grid, which have one.
//!
//! The panel width cannot change a bit either (each element sees the same
//! additions in the same order), so the runs under a budget that forces
//! panels are compared with the ample ones exactly. A budget also sets how many
//! coordinates the CPHF solves in one block, and that width does move the J/K
//! rounding, so those runs pin the block; `a_tight_budget_moves_the_hessian_at_rounding_only`
//! leaves it to the budget and bounds what it does.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::hessian::rij_support::{FIRST_ORDER_LABELS, KS_RESPONSE_LABEL};
use ferric_scf::hessian::{
    rhf_hessian, rks_moving_grid_hessian, rohf_hessian, uhf_hessian, uks_moving_grid_hessian,
    with_cphf_block_for_test,
};
use ferric_scf::incore_jk::{store_for, EriMode};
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
    Uks,
}

struct Sys {
    kind: Ref,
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    scf: ScfResult,
    cfg: RhfConfig,
}

/// Water, or the NH2 doublet for the open-shell references.
fn molecule(kind: Ref) -> Molecule {
    match kind {
        Ref::Uhf | Ref::Rohf | Ref::Uks => Molecule::parse_xyz(NH2, 0, 2),
        _ => Molecule::parse_xyz(WATER, 0, 1),
    }
    .unwrap()
}

/// [`molecule`] in 6-31G with a converged reference.
fn system(kind: Ref) -> Sys {
    converged(kind, molecule(kind), EriMode::Auto)
}

/// `mol` in 6-31G with its converged reference, its exact J/K from `eri`.
fn converged(kind: Ref, mol: Molecule, eri: EriMode) -> Sys {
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
    cfg.eri = eri;
    match kind {
        Ref::RhfRiJ => {
            cfg = cfg.with_df_j_aux(AuxBasis::parse("def2-universal-jkfit").unwrap());
        }
        // Any grid does: every tier runs the same one.
        Ref::Rks | Ref::Uks => {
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
        Ref::Uhf | Ref::Uks => solve_uhf(&ctx, &mol, &prep, &bounds, &cfg),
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
        Ref::Uks => uks_moving_grid_hessian,
        Ref::Rhf | Ref::RhfRiJ => rhf_hessian,
    };
    run(&ctx, &s.mol, &s.prep, op, &s.bounds, &s.scf, &cfg)
        .unwrap()
        .iter()
        .copied()
        .collect()
}

/// A budget of two and a half coordinate sets of first-order matrices.
fn tight_bytes(s: &Sys) -> usize {
    let n = s.prep.nbasis();
    8 * 9 * n * n * 5 / 2
}

/// What the CPHF block may move an element of the Hessian by, Eh/bohr²: about
/// 20 times the largest difference measured on the route. In core: 5.6e-17 (RHF
/// water; 0 for UHF and ROHF NH2 and for butane). Direct: 2.0e-15 (butane, one
/// coordinate against 42; 7.7e-16 at the tight budget, 0 for the small
/// molecules). Were every element of butane off by the direct bar, a mode at
/// 100 cm⁻¹ with the mass of one proton would move by about 2e-7 cm⁻¹.
fn block_bar(eri: EriMode) -> f64 {
    match eri {
        EriMode::Incore => 1e-15,
        _ => 4e-14,
    }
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
/// run's bits. The CPHF block is pinned to all nine coordinates in both.
#[test]
fn a_tight_budget_builds_atom_panels_on_disk() {
    if no_second_derivatives() {
        return;
    }
    for kind in [Ref::Rhf, Ref::Uhf, Ref::Rohf] {
        let s = system(kind);
        let tight = tight_bytes(&s);
        let run = |bytes: usize| with_cphf_block_for_test(9, || hessian(&s, bytes));
        let what = format!("{kind:?} Hessian at {tight} B");
        let cut = assert_off_memory_tiers_agree(&what, STORES, || run(tight));
        let _g = policy_lock();
        let (auto, placed) = placed_under(StoragePolicy::Auto, || run(tight));
        assert!(
            placed
                .iter()
                .any(|p| p.what == FIRST_ORDER_LABELS[0] && p.tier == Tier::Disk),
            "{what}: {placed:?}"
        );
        let (ample, placed) = placed_under(StoragePolicy::Auto, || run(1 << 30));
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

/// The Kohn-Sham Hessians have the same bits with the response's orbitals on
/// the grid in memory, on disk and recomputed; and at a budget that holds only
/// a few point chunks of them, where the run takes panels by itself. The CPHF
/// block is pinned: its width moves the J/K rounding.
#[test]
fn the_ks_response_orbitals_have_the_same_bits_on_every_tier() {
    if no_second_derivatives() {
        return;
    }
    let moves = [STORES[0], STORES[1], (KS_RESPONSE_LABEL, Tier::Recompute)];
    for kind in [Ref::Rks, Ref::Uks] {
        let s = system(kind);
        let run = |bytes: usize| with_cphf_block_for_test(1, || hessian(&s, bytes));
        let what = format!("{kind:?} Hessian");
        let ample = assert_tiers_agree(&what, &moves, || run(1 << 30));
        // Two disk panels of two chunks are 4 x 4 planes x 13 MOs x 1024 points
        // x 8 bytes = 1.7 MB a spin, the whole table (10 chunks) 4.3 MB.
        let tight = 3 << 20;
        let _g = policy_lock();
        let (cut, placed) = placed_under(StoragePolicy::Auto, || run(tight));
        assert!(
            placed.iter().any(|p| p.what == KS_RESPONSE_LABEL
                && p.tier == Tier::Disk
                && p.panel_rows < p.rows),
            "{what} at {tight} B: {placed:?}"
        );
        assert!(
            cut.iter()
                .zip(&ample)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{what} at {tight} B: differs from the ample run"
        );
    }
}

/// Largest absolute difference of two Hessians, Eh/bohr^2.
fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

/// The two exact J/K routes of the CPHF. The in-core store screens nothing; the
/// direct pass screens the densities of a block together.
const ROUTES: [EriMode; 2] = [EriMode::Incore, EriMode::Direct];

/// The CPHF of `s` runs on `eri`: it uses the store its bounds carry.
fn assert_route(s: &Sys, eri: EriMode) {
    let stored = store_for(&s.bounds, &s.prep).unwrap().is_some();
    assert_eq!(stored, eri == EriMode::Incore, "{eri:?} was not taken");
}

/// The same tight budget with the CPHF block left to it: one coordinate per
/// J/K pass instead of nine, so the last digits of the response move.
#[test]
fn a_tight_budget_moves_the_hessian_at_rounding_only() {
    if no_second_derivatives() {
        return;
    }
    for eri in ROUTES {
        for kind in [Ref::Rhf, Ref::Uhf, Ref::Rohf] {
            let s = converged(kind, molecule(kind), eri);
            assert_route(&s, eri);
            let _g = policy_lock();
            let run = |bytes: usize| placed_under(StoragePolicy::Auto, || hessian(&s, bytes)).0;
            let diff = largest_difference(&run(tight_bytes(&s)), &run(1 << 30));
            eprintln!("{kind:?} {eri:?}: tight against ample budget {diff:.3e} Eh/bohr^2");
            assert!(
                diff <= block_bar(eri),
                "{kind:?} {eri:?}: {diff:e} Eh/bohr^2"
            );
        }
    }
}

/// The comparison of `a_tight_budget_moves_the_hessian_at_rounding_only` on
/// butane, where the screen drops quartets: the block of a tight budget and one
/// coordinate at a time, against all 42.
#[test]
#[ignore = "about a minute in release"]
fn the_cphf_block_moves_the_butane_hessian_at_rounding_only() {
    if no_second_derivatives() {
        return;
    }
    for eri in ROUTES {
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
        let s = converged(Ref::Rhf, mol, eri);
        assert_route(&s, eri);
        let _g = policy_lock();
        let run = |bytes: usize| placed_under(StoragePolicy::Auto, || hessian(&s, bytes)).0;
        let ample = run(1 << 30);
        let n = s.prep.nbasis();
        let tight = run(8 * 3 * s.mol.atoms.len() * n * n * 5 / 2);
        let one = with_cphf_block_for_test(1, || run(1 << 30));
        for (label, h) in [("tight budget", &tight), ("one coordinate", &one)] {
            let diff = largest_difference(h, &ample);
            eprintln!("butane {eri:?}, {n} functions, {label}: {diff:.3e} Eh/bohr^2");
            assert!(
                diff <= block_bar(eri),
                "{eri:?} {label}: {diff:e} Eh/bohr^2"
            );
        }
    }
}
