//! Closed-shell HYBRID meta-GGA (SCAN0, TPSSh) FORCE and STRESS on a
//! RANGE-SPLIT k-point RS-GDF build (mgoldey/ferric#731, item 4): the pair
//! `rsgdf::split_gate::check_range_split_deriv` refused as "no anchor".
//!
//! Each piece is anchored on its own: the split derivative of a global hybrid
//! GGA (PBE0 / B3LYP, `pbc_krsgdf_split.rs`), the split derivative of the pure
//! meta-GGAs (`pbc_kmgga_split.rs`) and, unsplit, the hybrid meta-GGA on
//! RS-GDF (`pbc_kxcgrad_mgga_hybrid_rsgdf.rs`). This file anchors the PRODUCT:
//!
//! PHYSICS hypothesis: the split enters the derivative only through the fit
//! (J AND the exchange K, whose `q != 0` blocks are where the split kernel
//! differs from Gamma's); tau enters only `V_xc` and the tau Pulay / strain
//! terms. So the split hybrid meta-GGA force and stress are the derivatives of
//! the split hybrid meta-GGA energy.
//!
//! ARTIFACT hypotheses, each with an anchor that can fail: (1) "the split path
//! never ran" -- the build is asserted to have moved primitives, and the
//! split-only force and stress mutants (each deletes one split term) must MOVE
//! the result, including `SplitGammaKernel`, which only the exchange K at
//! `q != 0` carries and which a pure meta-GGA is blind to; (2) "the FD agrees
//! because both sides ignore the split" -- the split energy is asserted to
//! differ from the unsplit one while the FD is of the split SCF.

mod common;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kstress::{KStressConfig, KStressMutation};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use support::*;

const FORCE_H: f64 = 1e-4;
const STRESS_H: f64 = 1e-4;
const FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 5e-7;
const MUTANT_BAR: f64 = 1e-5;

fn set_split(lambda: Option<f64>) {
    SPLIT.with(|s| s.set(lambda));
}

fn rks_scf(fx: &Fx, cell: &ferric_pbc::lattice::Cell) -> ferric_pbc::kdft::KRksResult {
    let prep = prep_for(cell, &pyscf_sto3g_h());
    let aux = prep_for(cell, &et_sp_aux());
    let mesh = ferric_pbc::kpts::KPointMesh::gamma_centred(cell, fx.n).unwrap();
    let cfg = krks_cfg(cell, &fx.f, Jk::Gdf, &fx.grid);
    let r = ferric_pbc::kdft::solve_krks(cell, &prep, Some(&aux), &mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    r
}

fn rks_force(
    fx: &Fx,
    r: &ferric_pbc::kdft::KRksResult,
    m: Option<KGradMutation>,
) -> ndarray::Array2<f64> {
    let h = ferric_pbc::hcore::PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    let cfg = KRksGradConfig {
        grad: KGradConfig {
            budget_bytes: Some(AMPLE),
            mutation: m,
            ..Default::default()
        },
        grid: fx.grid.clone(),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    };
    with_jk(fx, |g, _| {
        kpoint_rks_gradient(
            &fx.cell, &fx.prep, &fx.mesh, &h, &fx.hk, g, &r.scf, &fx.f, &cfg,
        )
    })
    .unwrap_or_else(|e| panic!("split RKS {} force {m:?}: {e}", fx.f))
    .grad
}

fn rks_stress(
    fx: &Fx,
    r: &ferric_pbc::kdft::KRksResult,
    m: Option<KStressMutation>,
) -> ferric_pbc::stress::Mat3 {
    let h = ferric_pbc::hcore::PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    let cfg = KRksStressConfig {
        stress: KStressConfig {
            budget_bytes: Some(AMPLE),
            mutation: m,
            ..Default::default()
        },
        grid: fx.grid.clone(),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    };
    with_jk(fx, |_, s| {
        kpoint_rks_stress(
            &fx.cell, &fx.prep, &fx.mesh, &h, &fx.hk, s, &r.scf, &fx.f, &cfg,
        )
    })
    .unwrap_or_else(|e| panic!("split RKS {} stress {m:?}: {e}", fx.f))
    .de_deps
}

/// The split build moved primitives (so the split path ran) on the fixture's
/// own cell and aux.
fn assert_split_ran(fx: &Fx) {
    let gdf = ferric_pbc::rsgdf::kpoint::KRsGdf::build(
        &fx.cell,
        &fx.prep,
        &fx.aux,
        &fx.mesh,
        &fx.hk.s,
        &rsgdf_cfg(),
    )
    .unwrap();
    let moved = |name: &str| {
        gdf.stats()
            .split_counters
            .iter()
            .find(|(c, _)| *c == name)
            .map_or(0, |&(_, v)| v)
    };
    let (o, a) = (
        moved("rsgdf split orbital prims smooth"),
        moved("rsgdf split aux prims smooth"),
    );
    eprintln!("split build: moved orbital {o}, aux {a}");
    assert!(o > 0 && a > 0, "split path did not move primitives");
}

fn case(f: &str, lambda: f64, mutants: bool) {
    set_split(None);
    let e_unsplit = fixture(h_cell(&H2), [1, 1, 2], f, Jk::Gdf, atom_grid())
        .res
        .scf
        .energy;
    set_split(Some(lambda));
    let fx = fixture(h_cell(&H2), [1, 1, 2], f, Jk::Gdf, atom_grid());
    assert_split_ran(&fx);
    let r = rks_scf(&fx, &fx.cell);
    let de = (r.scf.energy - e_unsplit).abs();
    eprintln!("RKS {f} lambda {lambda}: |E_split - E_unsplit| = {de:.2e}");
    assert!(de > 0.0 && de < 1e-6, "split energy vs unsplit: {de:e}");

    let g = rks_force(&fx, &r, None);
    let fcomps = [(0, 2), (1, 1)];
    let fd: Vec<f64> = fcomps
        .iter()
        .map(|&(a, x)| {
            let e = |h: f64| rks_scf(&fx, &h_cell(&moved(&H2, a, x, h))).scf.energy;
            (e(FORCE_H) - e(-FORCE_H)) / (2.0 * FORCE_H)
        })
        .collect();
    let miss = force_miss(&g, &fd, &fcomps);
    eprintln!("RKS {f} lambda {lambda} split force vs FD: {miss:.2e}");
    assert!(miss < FD_BAR, "split force: {miss:e}");

    let s = rks_stress(&fx, &r, None);
    let scomps = [(2, 2), (0, 1)];
    let fds: Vec<f64> = scomps
        .iter()
        .map(|&(i, j)| {
            let e = |h: f64| rks_scf(&fx, &strained(&fx.cell, i, j, h)).scf.energy;
            (e(STRESS_H) - e(-STRESS_H)) / (2.0 * STRESS_H)
        })
        .collect();
    let smiss = stress_miss(&s, &fds, &scomps);
    eprintln!("RKS {f} lambda {lambda} split stress vs FD: {smiss:.2e}");
    assert!(smiss < STRESS_FD_BAR, "split stress: {smiss:e}");

    if mutants {
        for m in [
            KGradMutation::SplitNoSmoothOverlap,
            KGradMutation::SplitFullG0,
            // Visible only because of the exchange K (q != 0).
            KGradMutation::SplitGammaKernel,
        ] {
            let d = diff(&rks_force(&fx, &r, Some(m)), &g);
            eprintln!("  split force {m:?}: moves the force by {d:.2e}");
            assert!(d > MUTANT_BAR, "{m:?} is invisible: {d:e}");
        }
        for m in [
            KStressMutation::SplitNoSrKernelStrain,
            KStressMutation::SplitNoSmoothPair,
            KStressMutation::SplitFullG0,
            KStressMutation::SplitNoSmoothOverlap,
            KStressMutation::SplitFlipSrSlope,
            KStressMutation::SplitNoSmoothVolume,
        ] {
            let d = mdiff(&rks_stress(&fx, &r, Some(m)), &s);
            eprintln!("  split stress {m:?}: moves de_deps by {d:.2e}");
            assert!(d > MUTANT_BAR, "{m:?} is invisible: {d:e}");
        }
    }
    set_split(None);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan0_split_matches_fd_and_sees_the_split_mutants_lambda_1() {
    case("SCAN0", 1.0, true);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_tpssh_split_matches_fd_above_lambda_one() {
    case("TPSSh", 2.0, false);
}

/// The library gate both bindings share: the closed-shell pair is admitted with
/// a split, an unvalidated meta-GGA (M06-2X, the range-separated LC-TMLYP) is
/// still refused with the split gate's wording.
#[test]
fn split_gate_admits_the_hybrid_meta_ggas_and_refuses_the_rest() {
    use ferric_pbc::kxcgrad::Deriv;
    use ferric_pbc::rsgdf::split_gate::{
        check_range_split_deriv, SplitDerivRequest, SplitDerivRoute,
    };
    let req = |f: &'static str| SplitDerivRequest {
        route: SplitDerivRoute::Rks,
        functional: Some(f),
        lambda: 1.0,
        gamma_point: false,
    };
    for f in ["SCAN0", "TPSSh", "SCAN"] {
        for d in [Deriv::Force, Deriv::Stress] {
            check_range_split_deriv(&req(f), &[d]).unwrap_or_else(|e| panic!("{f}: {e}"));
        }
    }
    for f in ["M06-2X", "r2SCAN0", "HYB_MGGA_XC_LC_TMLYP", "MGGA_X_TPSS"] {
        let e = check_range_split_deriv(&req(f), &[Deriv::Force])
            .expect_err(f)
            .to_string();
        assert!(e.contains(f) && e.contains("has no anchor"), "{f}: {e}");
    }
}
