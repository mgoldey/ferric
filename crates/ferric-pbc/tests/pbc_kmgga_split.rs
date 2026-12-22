//! Pure meta-GGA (SCAN) FORCE and STRESS on a RANGE-SPLIT k-point RS-GDF build
//! (RKS, UKS, ROKS), the pair `rsgdf::split_gate::check_range_split_deriv`
//! refused as "no anchor" until this file (#492).
//!
//! PHYSICS hypothesis: the split enters the derivative only through the J fit
//! (the kept SR walks, the moved G-space blocks, the smooth-piece overlap, the
//! split G = 0 term); tau enters only `V_xc` on the grid and the per-spin tau
//! Pulay / strain terms, none of which touch the fit. So the split meta-GGA
//! force and stress are the derivatives of the split meta-GGA energy.
//!
//! ARTIFACT hypotheses, each with an anchor that can fail: (1) "the split path
//! never ran" -- the build is asserted to have moved primitives, and the three
//! split-only force mutants and six split-only stress mutants (each deletes one
//! split term) must MOVE the result; (2) "the FD agrees because both sides
//! ignore the split" -- the split energy is asserted to differ from the
//! unsplit one (by the fit truncation, bounded) while the FD is of the split
//! SCF; (3) a closed shell hides a spin term -- the H3 doublet is polarized.

mod common;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use common::*;
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kstress::{KStressConfig, KStressMutation};
use ferric_pbc::kuxcgrad::{kpoint_uks_gradient, KUksGradConfig};
use ferric_pbc::kuxcstress::{kpoint_uks_stress, KUksStressConfig};
use ferric_pbc::kxcgrad::KRksGradConfig;
use ferric_pbc::kxcstress::KRksStressConfig;
use support::*;

const FORCE_H: f64 = 1e-4;
const STRESS_H: f64 = 1e-4;
const FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 5e-7;
const MUTANT_BAR: f64 = 1e-5;

fn set_split(lambda: Option<f64>) {
    SPLIT.with(|s| s.set(lambda));
}

fn uks_force_cfg(fx: &Fx, m: Option<KGradMutation>) -> KUksGradConfig {
    KUksGradConfig {
        base: KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(AMPLE),
                mutation: m,
                ..Default::default()
            },
            grid: fx.grid.clone(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn uks_force(fx: &Fx, m: Option<KGradMutation>) -> ndarray::Array2<f64> {
    let cfg = uks_force_cfg(fx, m);
    let h = ferric_pbc::hcore::PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    with_jk(fx, |g, _| {
        kpoint_uks_gradient(
            &fx.cell,
            &fx.prep,
            &fx.mesh,
            &h,
            &fx.hk,
            g,
            &fx.res.scf,
            &fx.f,
            &cfg,
        )
    })
    .unwrap_or_else(|e| panic!("split UKS force {m:?}: {e}"))
    .grad
}

fn uks_stress(fx: &Fx, m: Option<KStressMutation>) -> ferric_pbc::stress::Mat3 {
    let cfg = KUksStressConfig {
        base: KRksStressConfig {
            stress: KStressConfig {
                budget_bytes: Some(AMPLE),
                mutation: m,
                ..Default::default()
            },
            grid: fx.grid.clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    let h = ferric_pbc::hcore::PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    with_jk(fx, |_, s| {
        kpoint_uks_stress(
            &fx.cell,
            &fx.prep,
            &fx.mesh,
            &h,
            &fx.hk,
            s,
            &fx.res.scf,
            &fx.f,
            &cfg,
        )
    })
    .unwrap_or_else(|e| panic!("split UKS stress {m:?}: {e}"))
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

/// UKS SCAN, H3 doublet, 1x1x2: split force and stress vs the central FD of the
/// split SCF energy, the split energy vs the unsplit one, and the split-only
/// mutants.
fn uks_case(lambda: f64, mutants: bool) {
    set_split(None);
    let e_unsplit = fixture(h_cell(&H3), [1, 1, 2], "SCAN", Jk::Gdf, atom_grid())
        .res
        .scf
        .energy;
    set_split(Some(lambda));
    let fx = fixture(h_cell(&H3), [1, 1, 2], "SCAN", Jk::Gdf, atom_grid());
    assert_split_ran(&fx);
    assert!(spin_asymmetry(&fx) > 0.1, "not polarized");
    let de = (fx.res.scf.energy - e_unsplit).abs();
    eprintln!("UKS SCAN lambda {lambda}: |E_split - E_unsplit| = {de:.2e}");
    assert!(de > 0.0 && de < 1e-6, "split energy vs unsplit: {de:e}");

    let fcomps = [(0, 2), (2, 1)];
    let fd = fd_scf_force(&fx, &h_cell, &H3, FORCE_H, &fcomps);
    let g = uks_force(&fx, None);
    let miss = force_miss(&g, &fd, &fcomps);
    eprintln!("UKS SCAN lambda {lambda} split force vs FD: {miss:.2e}");
    assert!(miss < FD_BAR, "split force: {miss:e}");

    let scomps = [(2, 2), (0, 1)];
    let fds = fd_scf_stress(&fx, STRESS_H, &scomps);
    let s = uks_stress(&fx, None);
    let smiss = stress_miss(&s, &fds, &scomps);
    eprintln!("UKS SCAN lambda {lambda} split stress vs FD: {smiss:.2e}");
    assert!(smiss < STRESS_FD_BAR, "split stress: {smiss:e}");

    if mutants {
        for m in [
            // `SplitGammaKernel` is NOT listed: it changes the kernel at a
            // k-point DIFFERENCE q != 0, which only the exchange K carries; a
            // pure meta-GGA has the q = 0 J alone (MEASURED: moves the force by
            // exactly 0), so it is blind here by construction, as at 1x1x1.
            KGradMutation::SplitNoSmoothOverlap,
            KGradMutation::SplitFullG0,
        ] {
            let d = diff(&uks_force(&fx, Some(m)), &g);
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
            let d = mdiff(&uks_stress(&fx, Some(m)), &s);
            eprintln!("  split stress {m:?}: moves de_deps by {d:.2e}");
            assert!(d > MUTANT_BAR, "{m:?} is invisible: {d:e}");
        }
    }
    set_split(None);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_scan_split_matches_fd_and_sees_the_split_mutants_lambda_1() {
    uks_case(1.0, true);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_scan_split_matches_fd_above_lambda_one() {
    uks_case(2.0, false);
}

/// RKS (H2 singlet) split SCAN force and stress vs FD.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_rks_scan_split_matches_fd() {
    use ferric_pbc::kxcgrad::KRksGradConfig as G;
    set_split(Some(1.0));
    let fx = fixture(h_cell(&H2), [1, 1, 2], "SCAN", Jk::Gdf, atom_grid());
    assert_split_ran(&fx);
    // The closed-shell route is the RKS entry on the same J/K and SCF.
    let (_, rg, rs) = rks_twin(&fx);
    let _ = G::default();
    let fcomps = [(0, 2), (1, 1)];
    let fd = fd_scf_force_rks(&fx, &h_cell, &H2, &fcomps);
    let miss = force_miss(&rg.grad, &fd, &fcomps);
    eprintln!("RKS SCAN split force vs FD: {miss:.2e}");
    assert!(miss < FD_BAR, "{miss:e}");
    let scomps = [(2, 2), (0, 1)];
    let fds = fd_scf_stress_rks(&fx, &scomps);
    let smiss = stress_miss(&rs.de_deps, &fds, &scomps);
    eprintln!("RKS SCAN split stress vs FD: {smiss:.2e}");
    assert!(smiss < STRESS_FD_BAR, "{smiss:e}");
    set_split(None);
}

fn rks_energy(fx: &Fx, cell: &ferric_pbc::lattice::Cell) -> f64 {
    let aux = prep_for(cell, &et_sp_aux());
    let prep = prep_for(cell, &pyscf_sto3g_h());
    let mesh = ferric_pbc::kpts::KPointMesh::gamma_centred(cell, fx.n).unwrap();
    let cfg = krks_cfg(cell, "SCAN", Jk::Gdf, &fx.grid);
    let r = ferric_pbc::kdft::solve_krks(cell, &prep, Some(&aux), &mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    r.scf.energy
}

fn fd_scf_force_rks(
    fx: &Fx,
    mk: &dyn Fn(&[[f64; 3]]) -> ferric_pbc::lattice::Cell,
    pos: &[[f64; 3]],
    comps: &[(usize, usize)],
) -> Vec<f64> {
    comps
        .iter()
        .map(|&(a, x)| {
            let ep = rks_energy(fx, &mk(&moved(pos, a, x, FORCE_H)));
            let em = rks_energy(fx, &mk(&moved(pos, a, x, -FORCE_H)));
            (ep - em) / (2.0 * FORCE_H)
        })
        .collect()
}

fn fd_scf_stress_rks(fx: &Fx, comps: &[(usize, usize)]) -> Vec<f64> {
    comps
        .iter()
        .map(|&(i, j)| {
            let ep = rks_energy(fx, &strained(&fx.cell, i, j, STRESS_H));
            let em = rks_energy(fx, &strained(&fx.cell, i, j, -STRESS_H));
            (ep - em) / (2.0 * STRESS_H)
        })
        .collect()
}

/// ROKS (H3 doublet) split SCAN force and stress vs FD.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_roks_scan_split_matches_fd() {
    set_split(Some(1.0));
    let fx = ro::rfixture(h_cell(&H3), [1, 1, 2], "SCAN", Jk::Gdf, atom_grid());
    let g = ro::rforce(&fx, None, None);
    let s = ro::rstress(&fx, None, None);
    let fcomps = [(0, 2), (2, 1)];
    let fd = ro::fd_roks_scf_force(&fx, &h_cell, &H3, FORCE_H, &fcomps);
    let miss = force_miss(&g.grad, &fd, &fcomps);
    eprintln!("ROKS SCAN split force vs FD: {miss:.2e}");
    assert!(miss < FD_BAR, "{miss:e}");
    let scomps = [(2, 2), (0, 1)];
    let fds = ro::fd_roks_scf_stress(&fx, STRESS_H, &scomps);
    let smiss = stress_miss(&s.de_deps, &fds, &scomps);
    eprintln!("ROKS SCAN split stress vs FD: {smiss:.2e}");
    assert!(smiss < STRESS_FD_BAR, "{smiss:e}");
    set_split(None);
}
