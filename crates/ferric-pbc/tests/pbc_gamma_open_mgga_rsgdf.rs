//! Gamma-point OPEN-SHELL meta-GGA (UKS / ROKS SCAN, r2SCAN, TPSS) on the RS-GDF
//! J: the energy (`gamma_uks`, `gamma_roks` handed `GammaUhfIntegrals::RsGdf`)
//! and the routed force and stress (`ferric_pbc::gamma_mgga::
//! gamma_{uks,roks}_mgga_{gradient,stress}_jk` handed `GammaMggaJk::RsGdf`;
//! mgoldey/ferric#492). Until now the open-shell Gamma meta-GGA refused the
//! RS-GDF J/K by name (dense-AFT J only).
//!
//! The Gamma SCF runs on the Gamma RS-GDF J. The routed derivative rebuilds the
//! `k = 0` plain fit with the SAME aux basis and config and differentiates THAT
//! as the J, as the closed-shell route does (`pbc_gamma_mgga_rsgdf_derivs.rs`);
//! the routed Fock guard compares the rebuilt `h + J + V_xc` with the SCF's own
//! Fock, so a J that is not the SCF's is refused, not differentiated.
//!
//! Cell: the triclinic H3 doublet (`H3N`, off-axis so no force component is zero by
//! symmetry, in `TRI_A`), STO-3G, the
//! prototype's ET-sp aux, split omega0 = 1, metric cut 1e-6.
//!
//! Oracles (artifact hypothesis in each test doc):
//! 1. ENERGY: Gamma RS-GDF == an INDEPENDENT 1x1x1 k SCF on `KRsGdf` (complex
//!    Bloch AOs, its own hcore, J, grid and SCF); siblings that MUST differ: the
//!    dense-J Gamma energy (the fit error) and the GGA (PBE) energy;
//! 2. central FD of ferric's own Gamma RS-GDF energy (a fresh fit and SCF per
//!    displaced atom / strained cell): the independent oracle for force/strain;
//! 3. Gamma routed force and stress == the independent 1x1x1 RS-GDF derivative
//!    (a GLUE check: the derivative code is the k-point one);
//! 4. a J that is not the SCF's (dense J under RS-GDF, RS-GDF J under dense,
//!    another metric cut) is refused by the Fock guard; a hybrid meta-GGA stays refused on a split; the SCAN0 / TPSSh hybrids run on RS-GDF since #731 (LC-TMLYP stays refused);
//! 5. the routed J and 1x1x1 hcore are CHARGED to the derivative budget;
//! 6. the MUTATION LEDGER: tau / spin / weight / guard / routed-fit / hcore
//!    charge defects of the route each miss the FD (rows below).

mod common;
#[path = "grsh_rsgdf_support/mod.rs"]
mod gs;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;

use common::{prep_for, pyscf_sto3g_h};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::{DenseAftEri, ExxDiv, DEFAULT_DENSE_AFT_MAX_BYTES};
use ferric_pbc::dft::{gamma_uks, GammaUksConfig};
use ferric_pbc::gamma_mgga::{
    gamma_roks_mgga_gradient_jk, gamma_roks_mgga_stress_jk, gamma_uks_mgga_gradient_jk,
    gamma_uks_mgga_stress_jk, GammaMggaDerivConfig, GammaMggaJk,
};
use ferric_pbc::hcore::periodic_hcore;
use ferric_pbc::kdense_aft::KDenseAftConfig;
use ferric_pbc::kgrad::KGradConfig;
use ferric_pbc::kstress::KStressConfig;
use ferric_pbc::kuxcgrad::{
    kpoint_roks_gradient, kpoint_uks_gradient, KUksGradConfig, KUksGradient,
};
use ferric_pbc::kuxcstress::KUksStress;
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcGrid};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rohf::{gamma_roks, GammaRoksConfig};
use ferric_pbc::rsgdf::kpoint::KRsGdfConfig;
use ferric_pbc::rsgdf::RsGdf;
use ferric_pbc::uhf::GammaUhfIntegrals;
use gs::*;

const X: ExxDiv = ExxDiv::Ewald;
/// The open-shell H3 doublet: NOT collinear (`gs::H3D` is, which zeroes the x and
/// y force components by symmetry and so would not test them).
const H3N: [[f64; 3]; 3] = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5], [0.3, 1.9, 0.4]];
/// Gamma vs 1x1x1 ENERGY bar (the same fit, the same grid, the same SCF
/// floor; the closed-shell anchors reach ~1e-15).
const E_TOL: f64 = 1e-12;
/// Gamma vs 1x1x1 derivative bar (glue; two SCFs at the SCF floor).
const ANCHOR_TOL: f64 = 1e-9;
const FD_H: f64 = 1e-4;
/// Force / stress FD bars, those of the closed-shell routed meta-GGA anchors
/// (`pbc_gamma_mgga_rsgdf_derivs.rs`, `pbc_gamma_open_mgga_derivs.rs`).
const FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 5e-7;
/// The dense-J and GGA siblings must differ by far more than the bar.
const SIBLING_MIN: f64 = 1e-7;

fn jcfg() -> KRsGdfConfig {
    rs::gdf_cfg(LINDEP, X)
}

struct R {
    cell: Cell,
    prep: PreparedBasis,
    aux: PreparedBasis,
    sp: Sp,
    ucfg: GammaUksConfig,
    rcfg: GammaRoksConfig,
    scf: ferric_scf::result::ScfResult,
}

fn uks_cfg(f: &str) -> GammaUksConfig {
    let mut c = GammaUksConfig::new(f);
    c.grid = grid_cfg();
    c.exxdiv = X;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

fn roks_cfg(f: &str) -> GammaRoksConfig {
    let mut c = GammaRoksConfig::new(f);
    c.grid = grid_cfg();
    c.exxdiv = X;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c
}

fn run(sp: Sp, cell: Cell, prep: PreparedBasis, ints: GammaUhfIntegrals<'_>, f: &str) -> R {
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let (ucfg, rcfg) = (uks_cfg(f), roks_cfg(f));
    let scf = match sp {
        Sp::Uks => {
            gamma_uks(&cell, &prep, &hc, ints, &ucfg)
                .unwrap_or_else(|e| panic!("gamma_uks {f}: {e}"))
                .scf
        }
        Sp::Roks => {
            gamma_roks(&cell, &prep, &hc, ints, &rcfg)
                .unwrap_or_else(|e| panic!("gamma_roks {f}: {e}"))
                .scf
        }
        Sp::Rks => unreachable!("open shell only"),
    };
    assert!(scf.converged, "{sp:?} {f}");
    R {
        aux: PreparedBasis::new(cell.mol(), &rs::et_sp_aux()).unwrap(),
        cell,
        prep,
        sp,
        ucfg,
        rcfg,
        scf,
    }
}

/// A converged Gamma UKS / ROKS on the Gamma RS-GDF J built with `jc` (the
/// derivative is handed `jcfg()`; a different `jc` makes the J not the
/// derivative's).
fn gamma_on(cell: Cell, f: &str, sp: Sp, jc: ferric_pbc::rsgdf::RsGdfConfig) -> R {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let aux = PreparedBasis::new(cell.mol(), &rs::et_sp_aux()).unwrap();
    let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &jc).unwrap();
    run(sp, cell, prep, GammaUhfIntegrals::RsGdf(&gdf), f)
}

fn gamma(cell: Cell, f: &str, sp: Sp) -> R {
    gamma_on(cell, f, sp, jcfg().gdf)
}

/// The same Gamma SCF on the dense-AFT J (a sibling that must differ).
fn gamma_dense(cell: Cell, f: &str, sp: Sp) -> R {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let eri =
        DenseAftEri::build(&cell, &prep, &hc.s, X, 1e-12, DEFAULT_DENSE_AFT_MAX_BYTES).unwrap();
    run(sp, cell, prep, GammaUhfIntegrals::DenseAft(&eri), f)
}

fn energy(cell: Cell, f: &str, sp: Sp) -> f64 {
    gamma(cell, f, sp).scf.energy
}

fn k_energy(k: &K1) -> f64 {
    match &k.scf {
        KScf::R(r) => r.energy,
        KScf::U(r) => r.energy,
        KScf::Ro(r) => r.energy,
    }
}

fn dcfg(budget: Option<usize>) -> GammaMggaDerivConfig {
    GammaMggaDerivConfig {
        kdense: KDenseAftConfig {
            budget_bytes: Some(rs::AMPLE),
            ..Default::default()
        },
        grad: KGradConfig {
            budget_bytes: budget,
            ..Default::default()
        },
        stress: KStressConfig {
            budget_bytes: budget,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rsgdf_jk(r: &R) -> GammaMggaJk<'_> {
    GammaMggaJk::RsGdf {
        aux: &r.aux,
        cfg: jcfg(),
    }
}

fn force_with(
    r: &R,
    jk: GammaMggaJk<'_>,
    budget: Option<usize>,
) -> Result<KUksGradient, FerricError> {
    let c = dcfg(budget);
    let h = hcore_cfg();
    match r.sp {
        Sp::Uks => gamma_uks_mgga_gradient_jk(&r.cell, &r.prep, &h, &r.scf, &r.ucfg, jk, &c),
        _ => gamma_roks_mgga_gradient_jk(&r.cell, &r.prep, &h, &r.scf, &r.rcfg, jk, &c),
    }
}

fn stress_with(
    r: &R,
    jk: GammaMggaJk<'_>,
    budget: Option<usize>,
) -> Result<KUksStress, FerricError> {
    let c = dcfg(budget);
    let h = hcore_cfg();
    match r.sp {
        Sp::Uks => gamma_uks_mgga_stress_jk(&r.cell, &r.prep, &h, &r.scf, &r.ucfg, jk, &c),
        _ => gamma_roks_mgga_stress_jk(&r.cell, &r.prep, &h, &r.scf, &r.rcfg, jk, &c),
    }
}

fn force(r: &R) -> KUksGradient {
    force_with(r, rsgdf_jk(r), Some(rs::AMPLE)).expect("routed RS-GDF force")
}

fn stress(r: &R) -> KUksStress {
    stress_with(r, rsgdf_jk(r), Some(rs::AMPLE)).expect("routed RS-GDF stress")
}

fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    cell.strained(&eps_at(i, j, h)).unwrap()
}

/// (1) THE ENERGY: Gamma RS-GDF == the independent 1x1x1 RS-GDF k-point SCF,
/// UKS and ROKS, SCAN / r2SCAN / TPSS. Physics: the Gamma point IS the
/// 1x1x1 mesh and the Gamma RS-GDF J is the `k = 0` plain fit's J. Artifact: a
/// per-spin tau slip is the dense-J test's business; HERE a wrong J (the fit
/// not the SCF's, a dropped Madelung term) shows at the fit error 1e-5, so the
/// siblings pin that the anchor can fail: the dense-J Gamma energy differs
/// from the RS-GDF one by the fit error, and the GGA (PBE) energy by the
/// whole meta-GGA term.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_mgga_energy_is_the_one_point_rsgdf_energy() {
    for sp in [Sp::Uks, Sp::Roks] {
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            let g = gamma(cell_at(&H3N), f, sp);
            let k = k1_run(cell_at(&H3N), sp, f, X);
            let de = g.scf.energy - k_energy(&k);
            let dense = gamma_dense(cell_at(&H3N), f, sp).scf.energy - g.scf.energy;
            let pbe = gamma(cell_at(&H3N), "PBE", sp).scf.energy - g.scf.energy;
            eprintln!(
                "{sp:?} {f}: E {:.12} Gamma - 1x1x1 {de:.2e}; sibling dense-J {dense:.2e}; \
                 sibling PBE {pbe:.2e}",
                g.scf.energy
            );
            assert!(de.abs() < E_TOL, "{sp:?} {f}: {de:e}");
            assert!(dense.abs() > SIBLING_MIN, "dense J sibling: {dense:e}");
            assert!(pbe.abs() > 1e-3, "GGA sibling: {pbe:e}");
        }
    }
}

/// (2) GAMMA == 1x1x1 derivatives (force and all nine stress components).
/// Physics: the same density to the SCF floor and the same J. Artifact: a J
/// differentiated from another fit than the SCF's, a spin density or Fock
/// handed over swapped, fails the Fock guard or misses by >= 1e-5.
fn gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones_case(sp: Sp) {
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let g = gamma(cell_at(&H3N), f, sp);
        let k = k1_run(cell_at(&H3N), sp, f, X);
        let kf = k1_force(&k, f, X);
        let gf = force(&g);
        let d = diff(&gf.grad, &kf.grad);
        eprintln!(
            "{sp:?} {f}: Gamma RS-GDF vs 1x1x1 force {d:.2e} (|F| {:.2e})",
            max_abs(&gf.grad)
        );
        assert!(d < ANCHOR_TOL, "{sp:?} {f}: force {d:e}");
        assert!(max_abs(&gf.grad) > 1e-2, "a non-trivial force");
        let (gs_, ks_) = (stress(&g), k1_stress(&k, f, X));
        let ds = mdiff(&gs_.de_deps, &ks_.de_deps);
        eprintln!("{sp:?} {f}: Gamma RS-GDF vs 1x1x1 dE/deps {ds:.2e}");
        assert!(ds < ANCHOR_TOL, "{sp:?} {f}: stress {ds:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones_uks() {
    gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones_roks() {
    gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones_case(Sp::Roks);
}

/// (1b) THE HYBRID ENERGY (#731): the open-shell SCAN0 / TPSSh global hybrids
/// on the Gamma RS-GDF J/K (the shared fit gives J and `a K`) == the
/// independent 1x1x1 RS-GDF k-point SCF. Siblings that must differ: the
/// dense-AFT Gamma energy (the fit error) and the pure parent (SCAN / TPSS:
/// the whole exact-exchange term).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_hybrid_energy_is_the_one_point_rsgdf_energy() {
    for sp in [Sp::Uks, Sp::Roks] {
        for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
            let g = gamma(cell_at(&H3N), f, sp);
            let k = k1_run(cell_at(&H3N), sp, f, X);
            let de = g.scf.energy - k_energy(&k);
            let dense = gamma_dense(cell_at(&H3N), f, sp).scf.energy - g.scf.energy;
            let pure = gamma(cell_at(&H3N), parent, sp).scf.energy - g.scf.energy;
            eprintln!(
                "{sp:?} {f}: E {:.12} Gamma - 1x1x1 {de:.2e}; sibling dense-J {dense:.2e}; \
                 sibling {parent} {pure:.2e}",
                g.scf.energy
            );
            assert!(de.abs() < E_TOL, "{sp:?} {f}: {de:e}");
            assert!(dense.abs() > SIBLING_MIN, "dense J sibling: {dense:e}");
            assert!(pure.abs() > 1e-4, "pure parent sibling: {pure:e}");
        }
    }
}

/// (2b) GAMMA == 1x1x1 hybrid derivatives on the RS-GDF J (force and stress),
/// with the pure parent's force the sibling that must differ and the
/// exchange-dropped defect the mutant that must miss.
fn gamma_rsgdf_open_hybrid_derivatives_are_the_one_point_mesh_ones_case(sp: Sp) {
    for (f, parent) in [("SCAN0", "SCAN"), ("TPSSh", "TPSS")] {
        let g = gamma(cell_at(&H3N), f, sp);
        let k = k1_run(cell_at(&H3N), sp, f, X);
        let kf = k1_force(&k, f, X);
        let gf = force(&g);
        let d = diff(&gf.grad, &kf.grad);
        let (gs_, ks_) = (stress(&g), k1_stress(&k, f, X));
        let ds = mdiff(&gs_.de_deps, &ks_.de_deps);
        let sib = diff(&gf.grad, &force(&gamma(cell_at(&H3N), parent, sp)).grad);
        eprintln!(
            "{sp:?} {f}: Gamma RS-GDF vs 1x1x1 force {d:.2e} dE/deps {ds:.2e}; \
             vs {parent} force {sib:.2e}"
        );
        assert!(d < ANCHOR_TOL, "{sp:?} {f}: force {d:e}");
        assert!(ds < ANCHOR_TOL, "{sp:?} {f}: stress {ds:e}");
        assert!(max_abs(&gf.grad) > 1e-2, "a non-trivial force");
        assert!(
            sib > 1e-4,
            "{sp:?} {f}: the force equals {parent}'s ({sib:e})"
        );
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_hybrid_derivatives_are_the_one_point_mesh_ones_uks() {
    gamma_rsgdf_open_hybrid_derivatives_are_the_one_point_mesh_ones_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_hybrid_derivatives_are_the_one_point_mesh_ones_roks() {
    gamma_rsgdf_open_hybrid_derivatives_are_the_one_point_mesh_ones_case(Sp::Roks);
}

/// (3) FD of the Gamma RS-GDF energy: two force components and two strain
/// components. Physics: the h^2 truncation floor; artifact: a J differentiated
/// from another fit than the SCF's, or a dropped per-spin tau term, misses by
/// >= 1e-5.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Uks, "SCAN");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Roks, "SCAN");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_tpss_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Uks, "TPSS");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_tpss_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Roks, "TPSS");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan0_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Uks, "SCAN0");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan0_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Roks, "SCAN0");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_tpssh_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Uks, "TPSSh");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_tpssh_rsgdf_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(Sp::Roks, "TPSSh");
}

/// The exchange-side mutation ledger of the hybrid on the routed RS-GDF fit:
/// the exchange derivative dropped, scaled twice, or its fit pieces unscaled
/// misses the FD of the Gamma RS-GDF energy.
fn routed_open_rsgdf_hybrid_exchange_defects_miss_the_fd_case(sp: Sp) {
    use ferric_pbc::kgrad::KGradMutation as G;
    let f = "SCAN0";
    let g = gamma(cell_at(&H3N), f, sp);
    let (a, x) = (0, 2);
    let e = |h: f64| energy(cell_at(&moved(&H3N, a, x, h)), f, sp);
    let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
    let ok = (force(&g).grad[(a, x)] - fd).abs();
    assert!(ok < FD_BAR, "{sp:?}: {ok:e}");
    for m in [G::ExchDropped, G::ExchScaledTwice, G::ExchFitUnscaled] {
        let mut c = dcfg(Some(rs::AMPLE));
        c.grad.mutation = Some(m);
        let h = hcore_cfg();
        let bad = match sp {
            Sp::Uks => {
                gamma_uks_mgga_gradient_jk(&g.cell, &g.prep, &h, &g.scf, &g.ucfg, rsgdf_jk(&g), &c)
            }
            _ => {
                gamma_roks_mgga_gradient_jk(&g.cell, &g.prep, &h, &g.scf, &g.rcfg, rsgdf_jk(&g), &c)
            }
        }
        .map(|v| (v.grad[(a, x)] - fd).abs())
        .unwrap_or(f64::INFINITY);
        eprintln!("{sp:?} SCAN0 RS-GDF {m:?}: miss {bad:.2e}");
        assert!(bad > 1e-5, "{sp:?} {m:?} survives: {bad:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_hybrid_exchange_defects_miss_the_fd_uks() {
    routed_open_rsgdf_hybrid_exchange_defects_miss_the_fd_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_hybrid_exchange_defects_miss_the_fd_roks() {
    routed_open_rsgdf_hybrid_exchange_defects_miss_the_fd_case(Sp::Roks);
}

fn fd_case(sp: Sp, f: &str) {
    let g = gamma(cell_at(&H3N), f, sp);
    let gf = force(&g);
    for (a, x) in [(0, 2), (1, 0)] {
        let e = |h: f64| energy(cell_at(&moved(&H3N, a, x, h)), f, sp);
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let r = (gf.grad[(a, x)] - fd).abs();
        eprintln!(
            "{sp:?} {f} RS-GDF F({a},{x}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
            gf.grad[(a, x)]
        );
        assert!(r < FD_BAR, "({a},{x}): {r:e}");
        assert!(
            gf.grad[(a, x)].abs() > 1e-3,
            "a non-zero component ({a},{x})"
        );
    }
    let st = stress(&g);
    let cell = cell_at(&H3N);
    for (i, j) in [(0, 0), (2, 2)] {
        let e = |h: f64| energy(strained(&cell, i, j, h), f, sp);
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let r = (st.de_deps[i][j] - fd).abs();
        eprintln!(
            "{sp:?} {f} RS-GDF dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
            st.de_deps[i][j]
        );
        assert!(r < STRESS_FD_BAR, "({i},{j}): {r:e}");
        assert!(st.de_deps[i][j].abs() > 1e-3, "a non-zero component");
    }
}

/// (4) A J THAT IS NOT THE DERIVATIVE'S FIT IS REFUSED (UKS and ROKS, force and
/// stress). The routed derivative rebuilds `h + J + V_xc` from the `k = 0`
/// fit it builds; an SCF whose Gamma J is another source (a dense J handed an
/// RS-GDF derivative, an RS-GDF J handed the dense kernels) or another fit (a
/// looser metric cut) differs by the fit error (~1e-5) and must be refused.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_derivative_refuses_a_j_that_is_not_the_scf_s() {
    let f = "SCAN";
    for sp in [Sp::Uks, Sp::Roks] {
        // Each refusal must be the Fock guard's: any other error (a failed
        // fit build, say) would pass a bare `expect_err`.
        let fock = |what: &str, e: FerricError| {
            let s = e.to_string();
            eprintln!("{sp:?} {what}: {s}");
            assert!(s.contains("Fock"), "{sp:?} {what}: {s}");
        };
        // RS-GDF SCF, dense derivative.
        let g = gamma(cell_at(&H3N), f, sp);
        fock(
            "RS-GDF SCF, dense force",
            force_with(&g, GammaMggaJk::Dense, Some(rs::AMPLE)).expect_err("dense force"),
        );
        fock(
            "RS-GDF SCF, dense stress",
            stress_with(&g, GammaMggaJk::Dense, Some(rs::AMPLE)).expect_err("dense stress"),
        );
        // Dense SCF, RS-GDF derivative.
        let dense_scf = gamma_dense(cell_at(&H3N), f, sp);
        fock(
            "dense SCF, RS-GDF force",
            force_with(&dense_scf, rsgdf_jk(&dense_scf), Some(rs::AMPLE))
                .expect_err("RS-GDF derivative under a dense SCF"),
        );
        fock(
            "dense SCF, RS-GDF stress",
            stress_with(&dense_scf, rsgdf_jk(&dense_scf), Some(rs::AMPLE))
                .expect_err("RS-GDF stress under a dense SCF"),
        );
        // Another metric cut.
        let mut loose = jcfg().gdf;
        loose.lindep = 1e-2;
        let other = gamma_on(cell_at(&H3N), f, sp, loose);
        fock(
            "RS-GDF J with another metric cut, force",
            force_with(&other, rsgdf_jk(&other), Some(rs::AMPLE))
                .expect_err("a differently configured RS-GDF J"),
        );
        fock(
            "RS-GDF J with another metric cut, stress",
            stress_with(&other, rsgdf_jk(&other), Some(rs::AMPLE))
                .expect_err("a differently configured RS-GDF J (stress)"),
        );
    }
}

/// (5) THE ROUTED J AND 1x1x1 HCORE ARE CHARGED TO THE DERIVATIVE BUDGET, UKS
/// and ROKS. A total budget `B` leaves `B - resident` for the workspace, so the
/// smallest passing `B` is the workspace of the plain k-point force (bisected
/// on an independent 1x1x1 run, whose retained fit is the same object) plus
/// those bytes (to the 256 B bisection grain). Artifact: an uncharged route
/// passes at the workspace alone.
fn routed_open_rsgdf_derivative_charges_the_resident_fit_case(sp: Sp) {
    let f = "SCAN";
    let g = gamma(cell_at(&H3N), f, sp);
    let k = k1_run(cell_at(&H3N), sp, f, X);
    let resident = k.kept.resident_bytes();
    assert!(resident > 1024, "the kept fit is a real cost: {resident}");
    let kjk = k.kept.grad_jk(Some(&k.aux), &k.rcfg).unwrap();
    let kcfg = |b: usize| KUksGradConfig {
        base: KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(b),
                ..Default::default()
            },
            grid: KXcGrid::Atom(grid_cfg()),
            exxdiv: Some(X),
            ..Default::default()
        },
        spin_mutation: None,
    };
    // Bisect the plain k-point force's smallest passing budget `w` to within
    // `GRAIN` bytes: (lo fails, hi passes, hi - lo <= GRAIN). The workspace
    // is ~3.6 MB (8 MiB brackets it); the resident fit and hcore are 5 kB,
    // far above the grain. A budget near the workspace chunks the force
    // heavily, so each passing probe is slow: the routed route is probed
    // at the two budgets that bracket `w + resident`, not bisected.
    const GRAIN: usize = 1024;
    let (c, p, m, h) = (&k.cell, &k.prep, &k.mesh, &hcore_cfg());
    let kforce = |b: usize| match &k.scf {
        KScf::U(r) => kpoint_uks_gradient(c, p, m, h, &k.hk, kjk, r, f, &kcfg(b)).is_ok(),
        KScf::Ro(r) => kpoint_roks_gradient(c, p, m, h, &k.hk, kjk, r, f, &kcfg(b)).is_ok(),
        KScf::R(_) => unreachable!(),
    };
    let (mut lo, mut hi) = (1usize, 1usize << 23);
    assert!(!kforce(lo) && kforce(hi));
    while hi - lo > GRAIN {
        let mid = lo + (hi - lo) / 2;
        if kforce(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    eprintln!("{sp:?}: workspace in ({lo}, {hi}] B, resident {resident} B");
    // The smallest passing routed budget is the workspace plus the resident
    // bytes: the route fails at `lo + resident` (< w + resident) and passes
    // at `hi + resident` (>= w + resident). An uncharged route needs only
    // `w <= hi < lo + resident` and would pass at `lo + resident`; a
    // double charge would fail at `hi + resident`.
    let routed_ok = |b: usize| force_with(&g, rsgdf_jk(&g), Some(b)).is_ok();
    assert!(
        !routed_ok(lo + resident),
        "{sp:?}: the route passes at {lo} + {resident}: the fit is not charged"
    );
    assert!(
        routed_ok(hi + resident),
        "{sp:?}: the route fails at {hi} + {resident}: charged twice"
    );
    // An ample budget: the charge changes no bit.
    let a = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE)).unwrap().grad;
    let b = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE / 2))
        .unwrap()
        .grad;
    assert_eq!(a, b);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_derivative_charges_the_resident_fit_uks() {
    routed_open_rsgdf_derivative_charges_the_resident_fit_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_derivative_charges_the_resident_fit_roks() {
    routed_open_rsgdf_derivative_charges_the_resident_fit_case(Sp::Roks);
}

/// (6) A PURE META-GGA ON A RANGE-SPLIT GAMMA RS-GDF J, UKS and ROKS: the
/// routed force and stress are the derivatives of the SPLIT Gamma energy
/// (central FD of the split SCF, a fresh split fit per displaced atom / strained
/// cell), at lambda = 1 and 2; the split energy differs from the unsplit one
/// (so the FD is of the split build) by the fit truncation only. The split
/// gate used to refuse the pair ("no anchor"); the k-point route it delegates
/// to is anchored in `pbc_kmgga_split.rs` (with the split-only mutants). The
/// hybrid SCAN0 / TPSSh stay refused (`rsgdf::split_gate`'s unit tests and
/// `pbc_split_meta_gga_refusal.rs`). The SCF is a real split Gamma SCF and
/// the derivative is handed its own split config, so the Fock guard would
/// refuse any mismatch.
fn split_gamma_cfg(lambda: f64) -> ferric_pbc::rsgdf::RsGdfConfig {
    let mut c = jcfg().gdf;
    c.range_split = Some(ferric_pbc::rsgdf::RangeSplit::new(lambda));
    c
}

fn split_case(sp: Sp, f: &str, lambda: f64) {
    let gc = split_gamma_cfg(lambda);
    let split_e = |cell: Cell| gamma_on(cell, f, sp, gc).scf.energy;
    let r = gamma_on(cell_at(&H3N), f, sp, gc);
    let jk = GammaMggaJk::RsGdf {
        aux: &r.aux,
        cfg: KRsGdfConfig { gdf: gc, ..jcfg() },
    };
    let de = (r.scf.energy - energy(cell_at(&H3N), f, sp)).abs();
    eprintln!("{sp:?} {f} lambda {lambda}: |E_split - E_unsplit| = {de:.2e}");
    assert!(de < 1e-7, "split energy leaves the fit truncation: {de:e}");
    let g = force_with(&r, jk, Some(rs::AMPLE)).expect("split force");
    for (a, x) in [(0, 2), (1, 0)] {
        let e = |h: f64| split_e(cell_at(&moved(&H3N, a, x, h)));
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let m = (g.grad[(a, x)] - fd).abs();
        eprintln!(
            "{sp:?} {f} split F({a},{x}): analytic {:+.10e} FD {fd:+.10e} diff {m:.2e}",
            g.grad[(a, x)]
        );
        assert!(
            m < FD_BAR && g.grad[(a, x)].abs() > 1e-3,
            "({a},{x}): {m:e}"
        );
    }
    let st = stress_with(&r, jk, Some(rs::AMPLE)).expect("split stress");
    let cell = cell_at(&H3N);
    for (i, j) in [(0, 0), (2, 2)] {
        let e = |h: f64| split_e(strained(&cell, i, j, h));
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let m = (st.de_deps[i][j] - fd).abs();
        eprintln!(
            "{sp:?} {f} split dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {m:.2e}",
            st.de_deps[i][j]
        );
        assert!(
            m < STRESS_FD_BAR && st.de_deps[i][j].abs() > 1e-3,
            "({i},{j}): {m:e}"
        );
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_split_meta_gga_matches_fd_of_the_split_gamma_energy() {
    for (sp, f, lambda) in [
        (Sp::Uks, "SCAN", 1.0),
        (Sp::Uks, "SCAN", 2.0),
        (Sp::Roks, "TPSS", 2.0),
    ] {
        split_case(sp, f, lambda);
    }
}

// ---------------------------------------------------------------------------
// MUTATION LEDGER of the routed RS-GDF open-shell meta-GGA derivative (#492).
// Each row is a deliberate defect of the production route; each must MISS the
// central FD of the Gamma RS-GDF SCF energy by more than `MUTANT_BAR` (the
// route's own anchors pass at <= 1e-7 / 5e-7), and the controls show the
// hooks are neutral when they should be. FD reference: force (0,2), (1,0) and
// dE/de (2,2), one per route. Measured 2026-12-01 (misses printed by the test):
// see the table in the test's doc.
// ---------------------------------------------------------------------------

const MUTANT_BAR: f64 = 1e-5;

/// FD of the Gamma RS-GDF SCAN energy: forces (0,2), (1,0) and dE/de (2,2).
fn fd_reference(sp: Sp, f: &str) -> ([f64; 2], f64) {
    let fd = |e: &dyn Fn(f64) -> f64| (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
    let cell = cell_at(&H3N);
    let fo = [(0, 2), (1, 0)].map(|(a, x)| fd(&|h| energy(cell_at(&moved(&H3N, a, x, h)), f, sp)));
    let st = fd(&|h| energy(strained(&cell, 2, 2, h), f, sp));
    (fo, st)
}

/// A defect a guard refuses is CAUGHT: reported as an infinite miss.
fn force_miss(r: &R, jk: GammaMggaJk<'_>, c: &GammaMggaDerivConfig, fo: &[f64; 2]) -> f64 {
    let h = hcore_cfg();
    let g = match r.sp {
        Sp::Uks => gamma_uks_mgga_gradient_jk(&r.cell, &r.prep, &h, &r.scf, &r.ucfg, jk, c),
        _ => gamma_roks_mgga_gradient_jk(&r.cell, &r.prep, &h, &r.scf, &r.rcfg, jk, c),
    };
    let g = match g {
        Ok(g) => g,
        Err(e) => {
            eprintln!("  (force refused by a guard: {e})");
            return f64::INFINITY;
        }
    };
    // INFINITY for a non-finite residual: `f64::max` would drop a NaN.
    [(0, 2), (1, 0)]
        .iter()
        .zip(fo)
        .map(|(&(a, x), fd)| (g.grad[(a, x)] - fd).abs())
        .fold(0.0_f64, |m, d| {
            if d.is_finite() {
                m.max(d)
            } else {
                f64::INFINITY
            }
        })
}

fn stress_miss(r: &R, jk: GammaMggaJk<'_>, c: &GammaMggaDerivConfig, fd: f64) -> f64 {
    let h = hcore_cfg();
    let s = match r.sp {
        Sp::Uks => gamma_uks_mgga_stress_jk(&r.cell, &r.prep, &h, &r.scf, &r.ucfg, jk, c),
        _ => gamma_roks_mgga_stress_jk(&r.cell, &r.prep, &h, &r.scf, &r.rcfg, jk, c),
    };
    match s {
        Ok(s) => (s.de_deps[2][2] - fd).abs(),
        Err(e) => {
            eprintln!("  (stress refused by a guard: {e})");
            f64::INFINITY
        }
    }
}

/// The defects of the routed derivative, UKS and ROKS: the tau / weight XC
/// defects (`KXcMutation`, `KXcStressMutation`), the per-spin tau and Coulomb
/// defects (`KUSpinMutation`, `KUStressMutation`: swapped, dropped, one spin
/// only on the routed J), and the Fock-guard bypass control. Rows measured
/// separately in `routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd`
/// (a fit from another aux / metric) and `..._hcore_uncharged_..._budget`.
fn routed_open_rsgdf_mutation_ledger_every_defect_misses_the_fd_case(sp: Sp) {
    use ferric_pbc::kuxcgrad::KUSpinMutation as U;
    use ferric_pbc::kuxcstress::KUStressMutation as V;
    use ferric_pbc::kxcgrad::KXcMutation as X;
    use ferric_pbc::kxcstress::KXcStressMutation as Y;
    let f = "SCAN";
    let g = gamma(cell_at(&H3N), f, sp);
    let (fo, fs) = fd_reference(sp, f);
    let base = dcfg(Some(rs::AMPLE));
    let jk = rsgdf_jk(&g);
    // Control: the unmutated route and the guard-skipped-only hook pass.
    let ok = force_miss(&g, jk, &base, &fo);
    let ok_s = stress_miss(&g, jk, &base, fs);
    eprintln!("{sp:?} unmutated: force {ok:.2e} stress {ok_s:.2e}");
    assert!(ok < FD_BAR && ok_s < STRESS_FD_BAR);
    let skip = GammaMggaDerivConfig {
        xc_grad_mutation: Some(X::GuardSkippedOnly),
        xc_stress_mutation: Some(Y::GuardSkippedOnly),
        ..base
    };
    let (a, b) = (
        force_miss(&g, jk, &skip, &fo),
        stress_miss(&g, jk, &skip, fs),
    );
    eprintln!("{sp:?} guard skipped only: force {a:.2e} stress {b:.2e}");
    assert!(
        a < FD_BAR && b < STRESS_FD_BAR,
        "the guard-skip hook is not neutral"
    );
    let mut rows: Vec<(String, f64)> = Vec::new();
    for m in [
        X::TauNoAo,
        X::TauDoubled,
        X::NoWeightDeriv,
        X::TauNoVxcUnguarded,
    ] {
        let c = GammaMggaDerivConfig {
            xc_grad_mutation: Some(m),
            ..base
        };
        rows.push((format!("force {m:?}"), force_miss(&g, jk, &c, &fo)));
    }
    for m in [Y::NoTauStrain, Y::TauDoubled, Y::NoWeightDeriv] {
        let c = GammaMggaDerivConfig {
            xc_stress_mutation: Some(m),
            ..base
        };
        rows.push((format!("stress {m:?}"), stress_miss(&g, jk, &c, fs)));
    }
    for m in [
        U::TauSpinSwap,
        U::TauDropBeta,
        U::TauTotalBothChannels,
        U::TauNoVxcBeta,
        U::PulayJOneSpin,
    ] {
        let c = GammaMggaDerivConfig {
            spin_grad_mutation: Some(m),
            ..base
        };
        rows.push((format!("force {m:?}"), force_miss(&g, jk, &c, &fo)));
    }
    for m in [
        V::TauSpinSwap,
        V::TauDropBeta,
        V::TauTotalBothChannels,
        V::TauNoVxcBeta,
        V::PulayJOneSpin,
    ] {
        let c = GammaMggaDerivConfig {
            spin_stress_mutation: Some(m),
            ..base
        };
        rows.push((format!("stress {m:?}"), stress_miss(&g, jk, &c, fs)));
    }
    for (name, miss) in &rows {
        eprintln!("LEDGER {sp:?} {name:<28} |analytic - FD| {miss:.2e}");
    }
    for (name, miss) in rows {
        assert!(miss > MUTANT_BAR, "{sp:?} {name} survives: {miss:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_mutation_ledger_every_defect_misses_the_fd_uks() {
    routed_open_rsgdf_mutation_ledger_every_defect_misses_the_fd_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_mutation_ledger_every_defect_misses_the_fd_roks() {
    routed_open_rsgdf_mutation_ledger_every_defect_misses_the_fd_case(Sp::Roks);
}

/// A routed fit that is NOT the SCF's, with the Fock guard bypassed
/// (`GuardSkippedOnly`): a looser metric cut, and an aux without the p shells.
/// The guard refuses each (`routed_open_rsgdf_derivative_refuses_a_j_that_is_
/// not_the_scf_s`); bypassed, the force and stress must miss the FD of the
/// SCF's own energy.
fn routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd_case(sp: Sp) {
    use ferric_pbc::kxcgrad::KXcMutation as X;
    use ferric_pbc::kxcstress::KXcStressMutation as Y;
    let f = "SCAN";
    let g = gamma(cell_at(&H3N), f, sp);
    let (fo, fs) = fd_reference(sp, f);
    let bypass = GammaMggaDerivConfig {
        xc_grad_mutation: Some(X::GuardSkippedOnly),
        xc_stress_mutation: Some(Y::GuardSkippedOnly),
        ..dcfg(Some(rs::AMPLE))
    };
    // (a) another metric cut.
    let mut loose = jcfg();
    loose.gdf.lindep = 1e-2;
    let jk_loose = GammaMggaJk::RsGdf {
        aux: &g.aux,
        cfg: loose,
    };
    // (b) another aux: the s shells only.
    let mut s_only = rs::et_sp_aux();
    for shells in s_only.shells.values_mut() {
        shells.retain(|sh| sh.l == 0);
    }
    let aux_s = PreparedBasis::new(g.cell.mol(), &s_only).unwrap();
    let jk_s = GammaMggaJk::RsGdf {
        aux: &aux_s,
        cfg: jcfg(),
    };
    for (what, jk) in [("metric cut 1e-2", jk_loose), ("s-only aux", jk_s)] {
        let (a, b) = (
            force_miss(&g, jk, &bypass, &fo),
            stress_miss(&g, jk, &bypass, fs),
        );
        eprintln!("LEDGER {sp:?} wrong fit ({what}), guard bypassed: force {a:.2e} stress {b:.2e}");
        // The route's own anchor bars: a wrong fit the anchors do not fail is
        // not caught (the metric cut changes the fit by ~1e-5 only).
        assert!(
            a > FD_BAR && b > STRESS_FD_BAR,
            "{sp:?} {what}: {a:e} {b:e}"
        );
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd_uks() {
    routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd_case(Sp::Uks);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd_roks() {
    routed_open_rsgdf_wrong_fit_bypassing_the_guard_misses_fd_case(Sp::Roks);
}

/// The 1x1x1 hcore is charged to the routed fit BUILD (`route_jk`: the review
/// fix of 1361233d2). Defect `RoutedHcoreUncharged`: the build sees the SCF's
/// whole budget. No number changes, so the anchor is the smallest SCF-config
/// budget the route passes at, bisected to ONE byte on the correct route; the
/// defect then passes one byte below it (the hcore bytes are far more than 1).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_fit_build_charges_the_hcore() {
    use ferric_pbc::rsgdf::kpoint::KRsGdfMutation;
    let g = gamma(cell_at(&H3N), "SCAN", Sp::Uks);
    let passes = |budget: usize, m: Option<KRsGdfMutation>| {
        let mut c = jcfg();
        c.gdf.budget_bytes = Some(budget);
        c.mutation = m;
        let jk = GammaMggaJk::RsGdf {
            aux: &g.aux,
            cfg: c,
        };
        force_with(&g, jk, Some(rs::AMPLE)).is_ok()
    };
    let (mut lo, mut hi) = (1usize, 1usize << 26);
    assert!(!passes(lo, None) && passes(hi, None), "bracket");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if passes(mid, None) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let u = Some(KRsGdfMutation::RoutedHcoreUncharged);
    eprintln!("smallest passing fit-build budget {hi} B (fails at {lo} B)");
    assert!(!passes(lo, None));
    assert!(
        passes(lo, u),
        "an uncharged hcore is not seen: the defect fails at {lo} B too"
    );
    // The defect is a pure budget defect: it passes at the full budget as well.
    assert!(passes(hi, u));
}

/// (7) THE LIBRARY GATE. SCAN / r2SCAN / TPSS pass on RS-GDF for the energy
/// and the derivatives (UKS and ROKS, the request gates and the J/K gate the
/// bindings call), the SCAN0 / TPSSh global hybrids pass too (#731), LC-TMLYP
/// stays refused on RS-GDF by name (its open-shell energy is dense-AFT only),
/// plain functionals are untouched and a raw component name stays refused. The
/// SCF entries carry the same refusal.
#[test]
fn gate_admits_the_open_mggas_on_rsgdf_and_refuses_lc_tmlyp() {
    use ferric_pbc::dft::{
        check_gamma_open_mgga_jk, check_gamma_roks_request, check_gamma_uks_request,
    };
    use ferric_pbc::kxcgrad::Deriv;
    for f in ["SCAN", "r2SCAN", "scan", "TPSS"] {
        for route in ["UKS", "ROKS"] {
            for rsgdf in [true, false] {
                check_gamma_open_mgga_jk(f, route, rsgdf)
                    .unwrap_or_else(|e| panic!("{route} {f} rsgdf={rsgdf}: {e}"));
            }
        }
        for d in [&[][..], &[Deriv::Force][..], &[Deriv::Stress][..]] {
            check_gamma_uks_request(f, d).unwrap_or_else(|e| panic!("UKS {f}: {e}"));
            check_gamma_roks_request(f, d).unwrap_or_else(|e| panic!("ROKS {f}: {e}"));
        }
    }
    // SCAN0 and TPSSh run on RS-GDF since #731 (validated against the 1x1x1
    // RS-GDF k-point energy and derivative); LC-TMLYP is dense-AFT only.
    for route in ["UKS", "ROKS"] {
        for f in ["SCAN0", "TPSSh"] {
            check_gamma_open_mgga_jk(f, route, true).unwrap_or_else(|e| panic!("{route} {f}: {e}"));
        }
        let f = "HYB_MGGA_XC_LC_TMLYP";
        check_gamma_open_mgga_jk(f, route, false).unwrap();
        let e = check_gamma_open_mgga_jk(f, route, true)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("validated on the dense-AFT J/K only"),
            "{f}: {e}"
        );
    }
    for gate in [check_gamma_uks_request, check_gamma_roks_request] {
        let f = "MGGA_X_TPSS";
        let e = gate(f, &[]).unwrap_err().to_string();
        assert!(e.contains("unsupported at the Gamma-point"), "{f}: {e}");
    }
    check_gamma_open_mgga_jk("PBE", "UKS", true).unwrap();
}
