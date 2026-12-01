//! k-point range-separated hybrid (CAM-B3LYP, RKS) FORCE and STRESS on a RANGE-SPLIT RS-GDF build
//! on the non-TRIM 1x1x3 mesh (`KRsGdf::build_rsh` with `range_split`: the full-Coulomb fit runs the
//! split, the erf-attenuated fit has no short-range sum to move).
//!
//! PHYSICS hypothesis: the split partitions only the full-Coulomb fit; the attenuated fit's passes
//! are as they were, so the force and stress are the derivatives of the split energy. ARTIFACT
//! hypothesis: "passes because the split never reached the fit" -- the split-only mutants must
//! move the force and stress, and the energy is not the unsplit one bit for bit.

mod common;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod support;

use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::kgrad::KGradMutation;
use ferric_pbc::kstress::{KStressConfig, KStressMutation};
use ferric_pbc::kxcgrad::KXcGrid;
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use ferric_pbc::lattice::Cell;
use support::*;

const LINDEP: f64 = LINDEP_FD;
const X: ExxDiv = ExxDiv::Ewald;
const MESH3: [usize; 3] = [1, 1, 3];

fn cell(pos: &[[f64; 3]]) -> Cell {
    Cell::new(common::hydrogens(pos), common::cubic(4.0)).unwrap()
}

fn run(pos: &[[f64; 3]]) -> Ks {
    ks_run_mesh(cell(pos), CAM, Some(LINDEP), X, MESH3)
}

fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    cell.strained(&eps_at(i, j, h)).unwrap()
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn k_rks_cam_split_force_and_stress_match_fd_and_see_the_split_terms() {
    SPLIT.with(|s| s.set(None));
    let un = run(&H2_BIG);
    SPLIT.with(|s| s.set(Some(1.0)));
    let ks = run(&H2_BIG);
    let (e, eu) = (ks.res.scf.energy, un.res.scf.energy);
    eprintln!(
        "E split {e:.12} unsplit {eu:.12} diff {:.2e}",
        (e - eu).abs()
    );
    assert!((e - eu).abs() < 1e-9 && e.to_bits() != eu.to_bits());
    // Force vs FD of the split energy.
    let g = ks_force(&ks);
    let mk = |p: &[[f64; 3]]| cell(p);
    for (a, x) in [(0, 2), (1, 1)] {
        let d = {
            let e = |p: Vec<[f64; 3]>| {
                ks_run_mesh(mk(&p), CAM, Some(LINDEP), X, MESH3)
                    .res
                    .scf
                    .energy
            };
            let h = 1e-4;
            (e(moved(&H2_BIG, a, x, h)) - e(moved(&H2_BIG, a, x, -h))) / (2.0 * h)
        };
        let miss = (g.grad[(a, x)] - d).abs();
        eprintln!(
            "force ({a},{x}): analytic {:+.10e} FD {d:+.10e} miss {miss:.2e}",
            g.grad[(a, x)]
        );
        assert!(miss < 5e-8, "({a},{x}): {miss:e}");
    }
    let m = ks_force_m(&ks, Some(KGradMutation::SplitNoSmoothOverlap)).unwrap();
    let moved_by = diff(&m.grad, &g.grad);
    eprintln!("SplitNoSmoothOverlap moves the force by {moved_by:.2e}");
    assert!(moved_by > 1e-5, "{moved_by:e}");
    // Stress vs FD of the strained split energy.
    let aux = Some(&ks.sys.aux);
    let stress = |m: Option<KStressMutation>| {
        kpoint_rks_stress(
            &ks.sys.cell,
            &ks.sys.prep,
            &ks.sys.mesh,
            &ks.cfg.krhf.hcore,
            &ks.kept.hk,
            ks.kept.stress_jk(aux, &ks.cfg.krhf.rsgdf).unwrap(),
            &ks.res.scf,
            &ks.f,
            &KRksStressConfig {
                stress: KStressConfig {
                    budget_bytes: Some(AMPLE),
                    mutation: m,
                    ..Default::default()
                },
                grid: KXcGrid::Atom(grid_cfg()),
                exxdiv: Some(X),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let s = stress(None);
    for (i, j) in [(2, 2), (0, 2)] {
        let h = 2.5e-5;
        let en = |hh: f64| {
            let c = strained(&ks.sys.cell, i, j, hh);
            ks_run_mesh(c, CAM, Some(LINDEP), X, MESH3).res.scf.energy
        };
        let d = (en(h) - en(-h)) / (2.0 * h);
        let miss = (s.de_deps[i][j] - d).abs();
        eprintln!(
            "stress ({i},{j}): analytic {:+.10e} FD {d:+.10e} miss {miss:.2e}",
            s.de_deps[i][j]
        );
        assert!(miss < 3e-8, "({i},{j}): {miss:e}");
    }
    let t = stress(Some(KStressMutation::SplitNoSmoothOverlap));
    let moved_by = mdiff(&t.de_deps, &s.de_deps);
    eprintln!("SplitNoSmoothOverlap moves the stress by {moved_by:.2e}");
    assert!(moved_by > 1e-5, "{moved_by:e}");
}
