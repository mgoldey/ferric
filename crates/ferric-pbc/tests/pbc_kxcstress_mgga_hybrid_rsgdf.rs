//! Stress of the k-point closed-shell RKS energy for the global hybrid
//! meta-GGAs SCAN0 and TPSSh on the RS-GDF J/K (mgoldey/ferric#731).
//!
//! The dense-AFT stress is anchored in `pbc_kxcgrad_mgga_hybrid.rs`; the gate
//! used to refuse the RS-GDF J/K by name. As for the force
//! (`pbc_kxcgrad_mgga_hybrid_rsgdf.rs`) the code needed no change: the fit's
//! `a * K` strain (anchored for PBE0, `pbc_kxcstress_hybrid.rs`) composes with
//! the tau strain term (anchored for the pure SCAN / r2SCAN / TPSS on RS-GDF,
//! `pbc_kxcstress_mgga.rs`). The anchors are the independent ones:
//!
//! * the stress against the central difference of ferric's own RS-GDF SCF
//!   energy under cell strain (`exxdiv = ewald`, uniform 24^3 grid so the grid
//!   does not move with the cell and the FD is smooth), SCAN0 and TPSSh;
//! * two siblings that MUST differ: the dense-AFT stress of the same
//!   functional (the aux fit error) and the RS-GDF stress of the pure parent;
//! * mutants that delete the K strain piece (the exchange fraction, the fit's
//!   exchange pieces, the Madelung strain) or the tau strain piece must each
//!   miss the same FD.

mod common;
#[path = "kxcstress_mgga_support/mod.rs"]
mod support;

use ferric_pbc::kstress::KStressMutation;
use support::*;

const N: [usize; 3] = [1, 1, 3];

fn hybrid_stress(fx: &Fx, xm: Option<KXcStressMutation>, km: Option<KStressMutation>) -> Mat3 {
    let mut cfg = scfg(&fx.grid, xm);
    cfg.exxdiv = Some(fx.exxdiv);
    cfg.stress.mutation = km;
    stress_cfg(fx, &cfg).de_deps
}

fn fd_of(cell: &ferric_pbc::lattice::Cell, f: &str, grid: &KXcGrid, i: usize, j: usize) -> f64 {
    let e = |t: f64| {
        scf_on(
            &strained(cell, i, j, t * SCF_FD_H),
            N,
            f,
            Jk::Gdf,
            grid,
            ExxDiv::Ewald,
        )
        .scf
        .energy
    };
    (e(1.0) - e(-1.0)) / (2.0 * SCF_FD_H)
}

/// RS-GDF stress vs the central FD of the RS-GDF SCF energy, SCAN0 and TPSSh,
/// with the dense-AFT stress and the pure parent's RS-GDF stress as the
/// siblings that must differ.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_rsgdf_stress_matches_fd_of_the_scf_energy() {
    let grid = KXcGrid::Uniform([24, 24, 24]);
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let fx = fixture_exx(cell_of(&H2), N, f, Jk::Gdf, grid.clone(), ExxDiv::Ewald);
        let s = hybrid_stress(&fx, None, None);
        let mut worst = 0.0_f64;
        for (i, j) in [(0, 0), (2, 2)] {
            let fd = fd_of(&fx.cell, f, &grid, i, j);
            let r = (s[i][j] - fd).abs();
            eprintln!(
                "{f} RS-GDF dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
                s[i][j]
            );
            assert!(r.is_finite() && s[i][j].abs() > 1e-3, "{f}: ({i},{j})");
            worst = worst.max(r);
        }
        eprintln!("{f}: RS-GDF stress vs FD of the SCF energy worst {worst:.2e}");
        assert!(worst < SCF_FD_BAR, "{f}: {worst:e}");
        let fp = fixture_exx(
            cell_of(&H2),
            N,
            parent,
            Jk::Gdf,
            grid.clone(),
            ExxDiv::Ewald,
        );
        let sib = mdiff(&hybrid_stress(&fp, None, None), &s);
        eprintln!("{f}: RS-GDF stress vs {parent} differs by {sib:.2e}");
        assert!(sib > 1e-4, "{f}: parent sibling too close");
        let fdn = fixture_exx(cell_of(&H2), N, f, Jk::Dense, grid.clone(), ExxDiv::Ewald);
        let dense = mdiff(&hybrid_stress(&fdn, None, None), &s);
        eprintln!("{f}: RS-GDF stress vs the dense-AFT one differs by {dense:.2e}");
        assert!(dense > 1e-7, "{f}: dense sibling too close ({dense:e})");
    }
}

/// The mutants that delete the K strain piece or the tau strain piece of the
/// RS-GDF SCAN0 stress each miss the FD of the SCF energy.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_mgga_rsgdf_stress_mutants_miss_the_fd() {
    let grid = KXcGrid::Uniform([24, 24, 24]);
    let f = "SCAN0";
    let fx = fixture_exx(cell_of(&H2), N, f, Jk::Gdf, grid.clone(), ExxDiv::Ewald);
    let (i, j) = (2, 2);
    let fd = fd_of(&fx.cell, f, &grid, i, j);
    let base = hybrid_stress(&fx, None, None);
    assert!((base[i][j] - fd).abs() < SCF_FD_BAR);
    let mut cases: Vec<(String, Mat3)> = Vec::new();
    for m in [
        KXcStressMutation::ExchUnscaled,
        KXcStressMutation::ExchScaledTwice,
        KXcStressMutation::NoTauStrain,
        KXcStressMutation::TauDoubled,
        KXcStressMutation::TauNoVxc,
    ] {
        cases.push((format!("{m:?}"), hybrid_stress(&fx, Some(m), None)));
    }
    for m in [
        KStressMutation::MadelungUnscaled,
        KStressMutation::FitExchangeDropped,
    ] {
        cases.push((format!("{m:?}"), hybrid_stress(&fx, None, Some(m))));
    }
    for (name, s) in cases {
        let miss = (s[i][j] - fd).abs();
        eprintln!("{name}: FD miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{name} survives the FD: {miss:e}");
    }
    // The guard-skip control moves nothing.
    let g = hybrid_stress(&fx, Some(KXcStressMutation::GuardSkippedOnly), None);
    assert_eq!(mdiff(&g, &base), 0.0);
}
