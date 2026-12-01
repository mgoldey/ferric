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
//!    another metric cut) is refused by the Fock guard; a split meta-GGA is
//!    refused by the split gate; the SCAN0 hybrid stays refused on RS-GDF;
//! 5. the routed J and 1x1x1 hcore are CHARGED to the derivative budget.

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
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_open_mgga_derivatives_are_the_one_point_mesh_ones() {
    for sp in [Sp::Uks, Sp::Roks] {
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
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_open_rsgdf_derivative_charges_the_resident_fit() {
    let f = "SCAN";
    for sp in [Sp::Uks, Sp::Roks] {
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
}

/// (6) A META-GGA ON A RANGE-SPLIT GAMMA RS-GDF J IS REFUSED BY THE LIBRARY
/// ENTRIES, UKS and ROKS: the split meta-GGA derivative has no anchor
/// (`rsgdf::split_gate`), checked before the fit is rebuilt. The SCF is a real
/// split Gamma SCF and the derivative is handed its own split config, so this
/// is the gate, not the Fock guard.
#[test]
fn routed_open_split_meta_gga_derivative_is_refused_in_the_library() {
    let mut split = jcfg();
    split.gdf.range_split = Some(ferric_pbc::rsgdf::RangeSplit::new(1.0));
    for (sp, route) in [(Sp::Uks, "UKS"), (Sp::Roks, "ROKS")] {
        let r = gamma_on(cell_at(&H3N), "SCAN", sp, split.gdf);
        let jk = GammaMggaJk::RsGdf {
            aux: &r.aux,
            cfg: split,
        };
        let want = |e: FerricError| {
            let s = e.to_string();
            assert!(
                s.contains("range_split with a force or stress is not supported")
                    && s.contains(&format!("Gamma-point {route}"))
                    && s.contains("meta-GGA"),
                "{route}: {s}"
            );
        };
        want(force_with(&r, jk, Some(rs::AMPLE)).expect_err("a split meta-GGA force"));
        want(
            stress_with(&r, jk, Some(rs::AMPLE))
                .map(|_| ())
                .unwrap_err(),
        );
    }
}

/// (7) THE LIBRARY GATE. SCAN / r2SCAN / TPSS pass on RS-GDF for the energy
/// and the derivatives (UKS and ROKS, the request gates and the J/K gate the
/// bindings call), the SCAN0 hybrid stays refused on RS-GDF by name (its
/// open-shell energy is dense-AFT only), plain functionals are untouched and a
/// raw component name stays refused. The SCF entries carry the same refusal.
#[test]
fn gate_admits_the_pure_open_mggas_on_rsgdf_and_refuses_the_hybrid() {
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
    // SCAN0, TPSSh and LC-TMLYP: dense-AFT energy only.
    for route in ["UKS", "ROKS"] {
        for f in ["SCAN0", "TPSSh", "HYB_MGGA_XC_LC_TMLYP"] {
            check_gamma_open_mgga_jk(f, route, false).unwrap();
            let e = check_gamma_open_mgga_jk(f, route, true)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("validated on the dense-AFT J/K only"),
                "{f}: {e}"
            );
        }
    }
    for gate in [check_gamma_uks_request, check_gamma_roks_request] {
        let f = "MGGA_X_TPSS";
        let e = gate(f, &[]).unwrap_err().to_string();
        assert!(e.contains("unsupported at the Gamma-point"), "{f}: {e}");
    }
    check_gamma_open_mgga_jk("PBE", "UKS", true).unwrap();
}

/// The SCF entries themselves refuse the SCAN0 hybrid on the RS-GDF J before
/// any grid is built (the library gate is not the bindings' alone).
#[test]
fn scf_entries_refuse_the_open_scan0_hybrid_on_rsgdf() {
    let cell = cell_at(&H3N);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let aux = PreparedBasis::new(cell.mol(), &rs::et_sp_aux()).unwrap();
    let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &jcfg().gdf).unwrap();
    let ints = GammaUhfIntegrals::RsGdf(&gdf);
    let e = gamma_uks(&cell, &prep, &hc, ints, &uks_cfg("SCAN0"))
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(e.contains("validated on the dense-AFT J/K only"), "{e}");
    let e = gamma_roks(&cell, &prep, &hc, ints, &roks_cfg("SCAN0"))
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(e.contains("validated on the dense-AFT J/K only"), "{e}");
}
