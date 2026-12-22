//! Restricted-open-shell k-point meta-GGA (k-ROKS, SCAN / r2SCAN) on the
//! RS-GDF J/K: energy, nuclear force and stress (issue #492, item "ROKS
//! SCAN / r2SCAN on RS-GDF"). Until this file `solve_kroks`, `kpoint_roks_gradient`
//! and `kpoint_roks_stress` refused the combination by name ("nothing pins
//! it"); the UKS twin (`pbc_kuks_mgga_rsgdf.rs`) was validated first.
//!
//! What composes with what. A pure meta-GGA has no exact exchange, so the J/K
//! route enters only through the Coulomb matrix `J[D_a + D_b]`; the per-spin
//! tau path and the ROKS Roothaan coupling are the dense-AFT ones
//! (`pbc_kroks_mgga.rs`), and the RS-GDF open-shell J derivative is the one
//! the UKS / ROKS PBE and RSH RS-GDF force and stress already use. Nothing
//! new is derived: the tests check the composition.
//!
//! # Artifact hypothesis next to the physics hypothesis
//!
//! * Physics right: (1) at the exact-aux limit the RS-GDF k-ROKS energy
//!   equals the dense-AFT one and PySCF `KROKS` (FFTDF); (2) a singlet ROKS
//!   equals the closed-shell RS-GDF k-RKS (energy, force, stress); (3) the
//!   analytic force and stress equal the central FD of the converged RS-GDF
//!   ROKS SCF energy.
//! * Artifact: the route drops or double-counts a tau term, or the ROKS
//!   coupling, on RS-GDF only. The singlet anchor is blind to the alpha / beta
//!   exchange (`tau_a == tau_b`), so each spin defect must fail a POLARIZED
//!   pin (the PySCF energy, the FD).
//!
//! Heavier rows (every component against FD) are in
//! `validation_pbc_kroks_mgga_rsgdf.rs`.

mod common;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kroks_mgga_support/mod.rs"]
mod rsupport;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::kuks::KUksMggaMutation;
use ferric_pbc::kuxcgrad::KUSpinMutation;
use ferric_pbc::kuxcstress::KUStressMutation;
use ferric_pbc::kxcgrad::{KXcGrid, KXcMutation};
use ferric_pbc::kxcstress::KXcStressMutation;
use ro::*;
use support::*;

const FUNCTIONALS: [&str; 2] = ["SCAN", "R2SCAN"];
const ANCHOR_BAR: f64 = 1e-10;
const PIN_BAR: f64 = 1e-9;

fn rrun<'a>(
    bs: &'a ferric_core::basis::BasisSet,
    aux: Option<&'a ferric_integrals::basis_bridge::PreparedBasis>,
    n: [usize; 3],
    f: &'a str,
    grid: &'a KXcGrid,
) -> RRun<'a> {
    RRun {
        bs,
        aux,
        n,
        f,
        grid,
        defect: None,
    }
}

/// EXACTNESS ANCHOR plus the PySCF `KROKS` pin: with the exact pair-midpoint
/// aux the RS-GDF k-ROKS SCAN / r2SCAN energy equals the dense-AFT one and
/// the PySCF pin of `pbc_kroks_mgga.rs` (same cell, basis, grid). Negative
/// control: the on-site-only aux (an incomplete fit) must miss. The tau
/// defects on the RS-GDF route must miss the pin.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_mgga_rsgdf_equals_dense_and_pyscf_in_the_exact_aux_limit() {
    let cell = cube_cell(&H3, 2);
    let bs = single_s_h(ANCHOR_ALPHA);
    let full = midpoint_aux(&cell, true);
    let partial = midpoint_aux(&cell, false);
    let grid = KXcGrid::Uniform([PIN_GRID; 3]);
    for (n, tag) in [([1, 1, 1], "1x1x1"), ([1, 1, 3], "1x1x3")] {
        for f in FUNCTIONALS {
            let want = rsupport::pyscf_pin("e_tot", &rsupport::key(f, n));
            let d = kroks(&cell, &rrun(&bs, None, n, f, &grid));
            let g = kroks(&cell, &rrun(&bs, Some(&full), n, f, &grid));
            let p = kroks(&cell, &rrun(&bs, Some(&partial), n, f, &grid));
            eprintln!(
                "ROKS {f} {tag}: dense {:.12} RS-GDF {:.12} PySCF {want:.12}: dE(RS-GDF - dense) \
                 {:.2e}, dE(RS-GDF - PySCF) {:.2e}, dE_xc {:.2e}; incomplete aux {:.2e}",
                d.scf.energy,
                g.scf.energy,
                g.scf.energy - d.scf.energy,
                g.scf.energy - want,
                g.e_xc - d.e_xc,
                p.scf.energy - d.scf.energy,
            );
            assert!(
                (g.scf.energy - d.scf.energy).abs() < ANCHOR_BAR,
                "{f} {tag}"
            );
            assert!((g.scf.energy - want).abs() < PIN_BAR, "{f} {tag} PySCF");
            assert!(
                (p.scf.energy - d.scf.energy).abs() > 1e-5,
                "{f} {tag}: incomplete aux left the anchor green"
            );
            if tag == "1x1x1" {
                continue;
            }
            for m in [
                KUksMggaMutation::TauBetaFromAlpha,
                KUksMggaMutation::DropTau,
                KUksMggaMutation::SwapTau,
            ] {
                let mut r = rrun(&bs, Some(&full), n, f, &grid);
                r.defect = Some(RDefect::Tau(m));
                let bad = try_kroks(&cell, &r)
                    .map(|x| (x.scf.energy - want).abs())
                    .unwrap_or(f64::INFINITY);
                eprintln!("  {f} {tag} {m:?}: miss {bad:.2e}");
                assert!(bad > 10.0 * PIN_BAR, "{f} {m:?} survives the pin");
            }
        }
    }
}

/// Singlet k-ROKS == k-RKS SCAN on the RS-GDF J/K (H2, et-sp aux, atom grid).
fn singlet_case(n: [usize; 3]) {
    let fx = rfixture(h_cell(&H2), n, "SCAN", Jk::Gdf, atom_grid());
    let g = rforce(&fx, None, None);
    let s = rstress(&fx, None, None);
    let (e, rg, rs) = rks_twin_of(&fx);
    let rows = [
        ("energy", (fx.res.scf.energy - e).abs()),
        ("force", diff(&g.grad, &rg.grad)),
        ("force xc_ao", diff(&g.xc_ao, &rg.xc_ao)),
        ("stress", mdiff(&s.de_deps, &rs.de_deps)),
        ("stress xc_ao", mdiff(&s.xc_ao, &rs.xc_ao)),
    ];
    assert!(amax(&g.xc_ao) > 1e-3 && mmax(&s.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("SCAN RS-GDF singlet ROKS vs RKS: {name:<13} {d:.2e}");
        assert!(d < SINGLET_BAR, "{name}: {d:e}");
    }
    for (name, xm, sm) in [
        ("TauDropBeta", None, Some(KUSpinMutation::TauDropBeta)),
        ("TauDoubled", Some(KXcMutation::TauDoubled), None),
        ("PulayJOneSpin", None, Some(KUSpinMutation::PulayJOneSpin)),
    ] {
        let d = try_rforce(&fx, xm, sm)
            .map(|g| diff(&g.grad, &rg.grad))
            .unwrap_or(f64::INFINITY);
        eprintln!("  singlet force {name}: |ROKS - RKS| {d:.2e}");
        assert!(d > MUTANT_BAR, "{name} survives the singlet force: {d:e}");
    }
    for (name, xm, sm) in [
        ("TauDropBeta", None, Some(KUStressMutation::TauDropBeta)),
        ("TauDoubled", Some(KXcStressMutation::TauDoubled), None),
        ("PulayJOneSpin", None, Some(KUStressMutation::PulayJOneSpin)),
    ] {
        let d = try_rstress(&fx, xm, sm)
            .map(|s| mdiff(&s.de_deps, &rs.de_deps))
            .unwrap_or(f64::INFINITY);
        eprintln!("  singlet stress {name}: |ROKS - RKS| {d:.2e}");
        assert!(d > MUTANT_BAR, "{name} survives the singlet stress: {d:e}");
    }
}

/// The polarized H3 doublet on RS-GDF: force translation sum, force component
/// and zz strain against FD of the RS-GDF ROKS SCF energy, defects missing it.
fn polarized_case(n: [usize; 3]) {
    let fx = rfixture(h_cell(&H3), n, "SCAN", Jk::Gdf, atom_grid());
    assert!(rspin_asymmetry(&fx) > 0.1, "not polarized");
    let g = rforce(&fx, None, None);
    let sum = (0..3)
        .map(|x| g.grad.column(x).sum().abs())
        .fold(0.0, f64::max);
    assert!(amax(&g.grad) > 1e-3 && sum < 1e-10, "sum_A F_A = {sum:e}");
    let fc = [(1, 2)];
    let fdf = fd_roks_scf_force(&fx, &h_cell, &H3, 1e-4, &fc);
    let fmiss = force_miss(&g.grad, &fdf, &fc);
    let bad_f = try_rforce(&fx, None, Some(KUSpinMutation::RoWDropCross))
        .map(|g| force_miss(&g.grad, &fdf, &fc))
        .unwrap_or(f64::INFINITY);
    let comps = [(2, 2)];
    let fd = fd_roks_scf_stress(&fx, 1e-4, &comps);
    let ok = stress_miss(&rstress(&fx, None, None).de_deps, &fd, &comps);
    // A defective Fock may be refused by the stationarity guard: also a catch.
    let bad = try_rstress(&fx, None, Some(KUStressMutation::TauNoVxcBeta))
        .map(|s| stress_miss(&s.de_deps, &fd, &comps))
        .unwrap_or(f64::INFINITY);
    eprintln!(
        "SCAN RS-GDF polarized ROKS {n:?}: |sum_A F_A| {sum:.1e}; force (1,2) vs FD {fmiss:.2e} \
         (RoWDropCross {bad_f:.2e}); stress (2,2) vs FD {ok:.2e}; TauNoVxcBeta {bad:.2e}"
    );
    assert!(fmiss < 1e-7, "{fmiss:e}");
    assert!(
        bad_f > MUTANT_BAR,
        "RoWDropCross survives the FD force: {bad_f:e}"
    );
    assert!(ok < 5e-7, "{ok:e}");
    assert!(bad > MUTANT_BAR, "TauNoVxcBeta survives: {bad:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_roks_rsgdf_equals_rks_on_the_one_point_mesh() {
    singlet_case([1, 1, 1]);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_rsgdf_force_and_stress_canary_on_the_one_point_mesh() {
    polarized_case([1, 1, 1]);
}
