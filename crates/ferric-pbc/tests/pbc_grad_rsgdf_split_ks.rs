//! Gamma RS-GDF FORCES of the RANGE-SPLIT fit for the routes `pbc_grad_rsgdf_split.rs`
//! does not cover (that file anchors RHF and UHF): closed-shell KS (RKS), UKS, ROHF and ROKS.
//!
//! PHYSICS hypothesis: the shared Gamma assembly (`grad::assemble`) differentiates the fit along
//! the build's own partition for every spin treatment (the split terms live in the fit pass, not
//! in the spin-specific Fock), so the split force of a KS / open-shell route is the derivative of
//! that route's own split energy.
//!
//! ARTIFACT hypothesis: "the split KS force passes because the unsplit code ran" -- every case
//! asserts the build MOVED primitives on both sides (`split_counters`) and that the SR triplet
//! walk shrank against an unsplit build of the same cell, and the force is compared against a
//! central FD of the SPLIT energy (RS-GDF rebuilt, grid rebuilt and SCF re-converged at every
//! displacement). The split force must also differ from the unsplit force of the same density
//! (`split_force_differs_from_unsplit`), so a pass is not an identity.
//!
//! Functionals: LDA, PBE, PBE0, B3LYP (RKS, UKS), PBE0 and PBE (ROKS), ROHF.

mod common;

use common::*;
use ferric_core::basis::{self, BasisSet};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::{gamma_rks, gamma_uks, GammaRksConfig, GammaUksConfig, PeriodicGridConfig};
use ferric_pbc::grad::{
    gamma_rks_gradient_rsgdf, gamma_rohf_gradient_rsgdf, gamma_roks_gradient_rsgdf,
    gamma_uks_gradient_rsgdf, GammaGradConfig, GradMutation, RsGdfGradSource,
};
use ferric_pbc::hcore::{periodic_hcore, PeriodicHcore, PeriodicHcoreConfig};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rohf::{gamma_rohf, gamma_roks, GammaRohfConfig, GammaRoksConfig};
use ferric_pbc::rsgdf::{RangeSplit, RsGdf, RsGdfConfig, DEFAULT_RSGDF_LINDEP};
use ferric_pbc::stress::{
    gamma_rks_stress_rsgdf, gamma_uks_stress_rsgdf, GammaStressConfig, Mat3, StressMutation,
};
use ferric_pbc::uhf::GammaUhfIntegrals;
use ferric_scf::result::ScfResult;
use ndarray::Array2;

const OMEGA: f64 = 0.8;
const GDF_OMEGA: f64 = 1.0;
const AMPLE: usize = 1 << 31;
/// The split energy has hard neighbour-mask steps at 1e-4 for the restricted-open KS energy
/// (`pbc_grad_ro.rs`), so every KS case here uses the smaller step.
const FD_H: f64 = 5e-5;
const FD_BAR: f64 = 1e-7;

const H2_ATOMS: [[f64; 3]; 2] = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5]];
const H2_A: f64 = 4.0;
const H3_ATOMS: [[f64; 3]; 3] = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5], [1.6, 0.9, 0.7]];
const H3_A: f64 = 4.5;
const H2_COMPS: [(usize, usize); 3] = [(0, 0), (0, 2), (1, 1)];
const H3_COMPS: [(usize, usize); 3] = [(0, 0), (2, 1), (1, 2)];

#[derive(Clone, Copy, Debug)]
enum Route {
    Rks,
    Uks,
    Rohf,
    Roks,
}

struct Geo {
    pos: Vec<[f64; 3]>,
    a: f64,
    mult: usize,
}

impl Geo {
    fn h2() -> Self {
        Geo {
            pos: H2_ATOMS.to_vec(),
            a: H2_A,
            mult: 1,
        }
    }
    fn h3() -> Self {
        Geo {
            pos: H3_ATOMS.to_vec(),
            a: H3_A,
            mult: 2,
        }
    }
    fn cell(&self, pos: &[[f64; 3]]) -> Cell {
        let mut mol = hydrogens(pos);
        mol.multiplicity = self.mult;
        Cell::new(mol, cubic(self.a)).expect("cell")
    }
}

fn hcore_cfg() -> PeriodicHcoreConfig {
    PeriodicHcoreConfig {
        precision: 1e-14,
        ..PeriodicHcoreConfig::with_omega(OMEGA)
    }
}

thread_local! {
    /// XC neighbour cutoff (Bohr) of this test thread: 8 (the unsplit anchors' value) unless a
    /// test widens it to remove the hard-mask step of the energy (`strain_grid_cutoff`).
    static CUTOFF: std::cell::Cell<f64> = const { std::cell::Cell::new(8.0) };
}

fn grid_cfg() -> PeriodicGridConfig {
    PeriodicGridConfig {
        neighbour_cutoff: Some(CUTOFF.with(|c| c.get())),
        ..PeriodicGridConfig::with_size(40, 50)
    }
}

fn cc_pvdz_ri() -> BasisSet {
    basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri")
}

thread_local! {
    /// `true`: the aux basis is the even-tempered s + Cartesian p set `0.3 * 2.5^k` (k < 5; the
    /// `pbc_grad_rsgdf_split.rs` H2 set), whose widest exponents (4.7, 11.7) only move at the
    /// larger lambda. Set per test thread; the default is `cc-pvdz-ri`.
    static ET_AUX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn et_aux() -> BasisSet {
    use ferric_core::basis::Shell;
    let mut shells = Vec::new();
    for k in 0..5 {
        let a = 0.3 * 2.5_f64.powi(k);
        for l in [0, 1] {
            shells.push(Shell {
                l,
                pure: false,
                exponents: vec![a],
                coefficients: vec![1.0],
            });
        }
    }
    let mut m = std::collections::HashMap::new();
    m.insert(1, shells);
    BasisSet {
        name: "et-aux-H".into(),
        shells: m,
        ecps: std::collections::HashMap::new(),
    }
}

fn aux_basis() -> BasisSet {
    if ET_AUX.with(|e| e.get()) {
        et_aux()
    } else {
        cc_pvdz_ri()
    }
}

fn gdf_cfg(split: Option<f64>) -> RsGdfConfig {
    RsGdfConfig {
        omega: GDF_OMEGA,
        lindep: DEFAULT_RSGDF_LINDEP,
        exxdiv: ExxDiv::None,
        budget_bytes: Some(AMPLE),
        range_split: split.map(RangeSplit::new),
        ..Default::default()
    }
}

struct Built {
    cell: Cell,
    prep: PreparedBasis,
    hc: PeriodicHcore,
    aux: PreparedBasis,
    gdf: RsGdf,
}

fn build(g: &Geo, pos: &[[f64; 3]], split: Option<f64>, for_gradient: bool) -> Built {
    build_cell(g.cell(pos), split, for_gradient)
}

fn build_cell(cell: Cell, split: Option<f64>, for_gradient: bool) -> Built {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).expect("hcore");
    let aux = PreparedBasis::new(cell.mol(), &aux_basis()).expect("aux");
    let cfg = gdf_cfg(split);
    let gdf = if for_gradient {
        RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &cfg).expect("build_for_gradient")
    } else {
        RsGdf::build(&cell, &prep, &aux, &hc.s, &cfg).expect("build")
    };
    Built {
        cell,
        prep,
        hc,
        aux,
        gdf,
    }
}

/// Primitive counters say the split moved something and the SR walk shrank.
fn assert_split_active(tag: &str, split: &RsGdf, unsplit: &RsGdf) {
    let c = |n: &str| {
        split
            .timings()
            .counter(n)
            .unwrap_or_else(|| panic!("{tag}: counter {n:?} missing (split path did not run)"))
    };
    let (o, a) = (
        c("rsgdf split orbital prims smooth"),
        c("rsgdf split aux prims smooth"),
    );
    let (s, u) = (split.stats(), unsplit.stats());
    eprintln!(
        "{tag}: moved orbital {o}, aux {a}; SR3 {} -> {}",
        u.n_sr3_triplets, s.n_sr3_triplets
    );
    assert!(o > 0 && a > 0, "{tag}: nothing moved");
    assert!(
        s.n_sr3_triplets < u.n_sr3_triplets,
        "{tag}: SR3 did not shrink"
    );
}

/// A route's converged SCF at one geometry plus the MOs that seed the next one.
struct Out {
    scf: ScfResult,
    /// The `none`-stage MOs (the seed of the staged Ewald start), or the final ones.
    seed: Seed,
}

#[derive(Clone)]
enum Seed {
    None,
    Alpha(Array2<f64>),
    Pair(Array2<f64>, Array2<f64>),
}

fn rks_cfg(f: &str) -> GammaRksConfig {
    GammaRksConfig {
        grid: grid_cfg(),
        ..GammaRksConfig::new(f)
    }
}

fn uks_cfg(f: &str, seed: &Seed) -> GammaUksConfig {
    GammaUksConfig {
        grid: grid_cfg(),
        initial_mos: match seed {
            Seed::Pair(a, b) => Some((a.clone(), b.clone())),
            _ => None,
        },
        ..GammaUksConfig::new(f)
    }
}

fn rohf_cfg(seed: &Seed) -> GammaRohfConfig {
    GammaRohfConfig {
        initial_mos: match seed {
            Seed::Alpha(a) => Some(a.clone()),
            _ => None,
        },
        ..GammaRohfConfig::default()
    }
}

fn roks_cfg(f: &str, seed: &Seed) -> GammaRoksConfig {
    GammaRoksConfig {
        grid: grid_cfg(),
        initial_mos: match seed {
            Seed::Alpha(a) => Some(a.clone()),
            _ => None,
        },
        ..GammaRoksConfig::new(f)
    }
}

fn run_scf(route: Route, f: &str, b: &Built, seed: &Seed) -> Out {
    let ints = || GammaUhfIntegrals::RsGdf(&b.gdf);
    match route {
        Route::Rks => {
            let r = gamma_rks(&b.cell, &b.prep, &b.hc, ints(), &rks_cfg(f)).expect("gamma_rks");
            assert!(r.scf.converged);
            Out {
                scf: r.scf,
                seed: Seed::None,
            }
        }
        Route::Uks => {
            let r = gamma_uks(&b.cell, &b.prep, &b.hc, ints(), &uks_cfg(f, seed))
                .unwrap_or_else(|e| panic!("gamma_uks {f}: {e}"));
            assert!(r.scf.converged);
            let st = r.none_stage.as_ref().unwrap_or(&r.scf);
            let seed = Seed::Pair(st.mos_alpha.clone(), st.mos_beta.clone().expect("beta"));
            Out { scf: r.scf, seed }
        }
        Route::Rohf => {
            let r =
                gamma_rohf(&b.cell, &b.prep, &b.hc, ints(), &rohf_cfg(seed)).expect("gamma_rohf");
            assert!(r.scf.converged);
            let st = r.none_stage.as_ref().unwrap_or(&r.scf);
            let seed = Seed::Alpha(st.mos_alpha.clone());
            Out { scf: r.scf, seed }
        }
        Route::Roks => {
            let r = gamma_roks(&b.cell, &b.prep, &b.hc, ints(), &roks_cfg(f, seed))
                .unwrap_or_else(|e| panic!("gamma_roks {f}: {e}"));
            assert!(r.scf.converged);
            let st = r.none_stage.as_ref().unwrap_or(&r.scf);
            let seed = Seed::Alpha(st.mos_alpha.clone());
            Out { scf: r.scf, seed }
        }
    }
}

fn analytic(
    route: Route,
    f: &str,
    b: &Built,
    scf: &ScfResult,
    mutation: Option<GradMutation>,
) -> Array2<f64> {
    let src = RsGdfGradSource {
        gdf: &b.gdf,
        aux: &b.aux,
        aux_jac: None,
    };
    let gcfg = GammaGradConfig {
        mutation,
        budget_bytes: Some(AMPLE),
        ..Default::default()
    };
    let h = hcore_cfg();
    let none = Seed::None;
    match route {
        Route::Rks => {
            gamma_rks_gradient_rsgdf(&b.cell, &b.prep, &h, &b.hc, &src, scf, &rks_cfg(f), &gcfg)
                .expect("gamma_rks_gradient_rsgdf")
                .grad
        }
        Route::Uks => {
            gamma_uks_gradient_rsgdf(
                &b.cell,
                &b.prep,
                &h,
                &b.hc,
                &src,
                scf,
                &uks_cfg(f, &none),
                &gcfg,
            )
            .expect("gamma_uks_gradient_rsgdf")
            .grad
        }
        Route::Rohf => {
            gamma_rohf_gradient_rsgdf(&b.cell, &b.prep, &h, &b.hc, &src, scf, ExxDiv::Ewald, &gcfg)
                .expect("gamma_rohf_gradient_rsgdf")
                .grad
        }
        Route::Roks => {
            gamma_roks_gradient_rsgdf(
                &b.cell,
                &b.prep,
                &h,
                &b.hc,
                &src,
                scf,
                &roks_cfg(f, &none),
                &gcfg,
            )
            .expect("gamma_roks_gradient_rsgdf")
            .grad
        }
    }
}

fn moved(pos: &[[f64; 3]], a: usize, x: usize, h: f64) -> Vec<[f64; 3]> {
    let mut p = pos.to_vec();
    p[a][x] += h;
    p
}

/// The split force of `route`/`f` against a central FD of the SAME route's split energy (RS-GDF,
/// grid and SCF rebuilt at every displacement), at lambda `lambda`; returns
/// `(max |analytic - FD|, split force, FD, moved-counter proof already asserted)`.
fn force_vs_fd(g: &Geo, route: Route, f: &str, lambda: f64) -> (f64, Array2<f64>) {
    let su = build(g, &g.pos, Some(lambda), true);
    let unsplit = build(g, &g.pos, None, false);
    assert_split_active(&format!("{route:?} {f}"), &su.gdf, &unsplit.gdf);
    let r0 = run_scf(route, f, &su, &Seed::None);
    let grad = analytic(route, f, &su, &r0.scf, None);
    let mut worst = 0.0_f64;
    let comps = if g.pos.len() == 2 { H2_COMPS } else { H3_COMPS };
    for (a, x) in comps {
        let e = |h: f64| {
            let b = build(g, &moved(&g.pos, a, x, h), Some(lambda), false);
            run_scf(route, f, &b, &r0.seed).scf.energy
        };
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let err = (grad[(a, x)] - fd).abs();
        eprintln!(
            "{route:?} {f} lambda {lambda}: ({a},{x}) analytic {:.9} FD {fd:.9} err {err:.2e}",
            grad[(a, x)]
        );
        // f64::max drops a NaN: reject a non-finite error before the fold.
        assert!(err.is_finite(), "{route:?} {f}: non-finite error {err}");
        worst = worst.max(err);
    }
    (worst, grad)
}

fn check(g: &Geo, route: Route, f: &str) {
    let (err, _) = force_vs_fd(g, route, f, 1.0);
    assert!(err < FD_BAR, "{route:?} {f}: |analytic - FD| = {err:e}");
}

// ------------------------------------------------------------------------- RKS

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn rks_pbe0_split_force_matches_fd() {
    check(&Geo::h2(), Route::Rks, "PBE0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn rks_semilocal_and_b3lyp_split_force_match_fd() {
    for f in ["LDA", "PBE", "B3LYP"] {
        check(&Geo::h2(), Route::Rks, f);
    }
}

// ------------------------------------------------------------------------- UKS

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_pbe0_split_force_matches_fd() {
    check(&Geo::h3(), Route::Uks, "PBE0");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_semilocal_and_b3lyp_split_force_match_fd() {
    for f in ["LDA", "PBE", "B3LYP"] {
        check(&Geo::h3(), Route::Uks, f);
    }
}

// ------------------------------------------------------------------ ROHF / ROKS

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn rohf_split_force_matches_fd() {
    check(&Geo::h3(), Route::Rohf, "");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_split_force_matches_fd() {
    for f in ["PBE0", "PBE"] {
        check(&Geo::h3(), Route::Roks, f);
    }
}

// ----------------------------------------------------- the split terms are live

/// ARTIFACT hypothesis: "the split KS force passes FD because it is secretly the unsplit force".
/// The three split-only terms (smooth overlap, split G = 0, smooth pair) are each deleted from
/// the UKS PBE0 assembly on the H3 doublet; every deletion must MISS the FD-anchored force by
/// more than `MUTANT_BAR` (FINDINGS measured 2.8e-4 .. 1.8e-2 on H3 for UHF), so those terms
/// carry the KS force.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_split_force_mutants_miss_the_fd_anchored_force() {
    const MUTANT_BAR: f64 = 1e-4;
    let g = Geo::h3();
    let su = build(&g, &g.pos, Some(1.0), true);
    let r0 = run_scf(Route::Uks, "PBE0", &su, &Seed::None);
    let base = analytic(Route::Uks, "PBE0", &su, &r0.scf, None);
    for m in [
        GradMutation::SplitNoSmoothOverlap,
        GradMutation::SplitFullG0,
        GradMutation::SplitNoSmoothPair,
    ] {
        let mutated = analytic(Route::Uks, "PBE0", &su, &r0.scf, Some(m));
        let miss = base
            .iter()
            .zip(mutated.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("UKS PBE0 {m:?}: moves the force by {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{m:?} is invisible: {miss:e}");
    }
}

// ------------------------------------------------------------------- Gamma stress
//
// The Gamma stress has RKS and UKS RS-GDF entries (`stress::gamma_{rks,uks}_stress_rsgdf`);
// there is NO native ROHF / ROKS RS-GDF stress entry; the routed 1x1x1 k-point stress
// (`gamma_mgga::gamma_{rohf,roks}_stress_jk`) is anchored in `pbc_gamma_ro_rsgdf_stress.rs`.

/// Smaller strain step of the KS energies (`pbc_stress.rs` FD_H_KS).
const FD_H_STRAIN: f64 = 2.5e-5;
const STRESS_FD_BAR: f64 = 2e-7;
/// The H2 zz strain FD at the 8 Bohr XC cutoff of the force anchors carries a hard-mask step of
/// 4.3e-7 (MEASURED on the UNSPLIT RKS PBE0 energy as well: 4.34e-7 at 8, 2.4e-10 at 12 and
/// 3.6e-10 at 16 Bohr), so the RKS stress anchors use the wider cutoff.
const STRESS_CUTOFF: f64 = 12.0;

fn strained_cell(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    let mut e = [[0.0; 3]; 3];
    e[i][j] = h;
    cell.strained(&e).expect("strained cell")
}

fn stress_of(
    route: Route,
    f: &str,
    b: &Built,
    scf: &ScfResult,
    mutation: Option<StressMutation>,
) -> Mat3 {
    let src = RsGdfGradSource {
        gdf: &b.gdf,
        aux: &b.aux,
        aux_jac: None,
    };
    let scfg = GammaStressConfig {
        mutation,
        budget_bytes: Some(AMPLE),
        ..Default::default()
    };
    let h = hcore_cfg();
    match route {
        Route::Rks => {
            gamma_rks_stress_rsgdf(&b.cell, &b.prep, &h, &b.hc, &src, scf, &rks_cfg(f), &scfg)
                .expect("gamma_rks_stress_rsgdf")
                .de_deps
        }
        Route::Uks => {
            gamma_uks_stress_rsgdf(
                &b.cell,
                &b.prep,
                &h,
                &b.hc,
                &src,
                scf,
                &uks_cfg(f, &Seed::None),
                &scfg,
            )
            .expect("gamma_uks_stress_rsgdf")
            .de_deps
        }
        Route::Rohf | Route::Roks => unreachable!("no Gamma RS-GDF ROHF / ROKS stress entry"),
    }
}

/// The split stress of `route`/`f` vs central FD of the strained split energy (cell strained at
/// fixed fractional coordinates, RS-GDF / grid / SCF rebuilt). Returns the worst miss.
fn stress_vs_fd(
    g: &Geo,
    route: Route,
    f: &str,
    lambda: Option<f64>,
    comps: &[(usize, usize)],
) -> f64 {
    let base = g.cell(&g.pos);
    let su = build_cell(base.clone(), lambda, true);
    if lambda.is_some() {
        let unsplit = build_cell(base.clone(), None, false);
        assert_split_active(&format!("{route:?} {f} stress"), &su.gdf, &unsplit.gdf);
    }
    let r0 = run_scf(route, f, &su, &Seed::None);
    let s = stress_of(route, f, &su, &r0.scf, None);
    let mut worst = 0.0_f64;
    for &(i, j) in comps {
        let e = |h: f64| {
            let b = build_cell(strained_cell(&base, i, j, h), lambda, false);
            run_scf(route, f, &b, &r0.seed).scf.energy
        };
        let fd = (e(FD_H_STRAIN) - e(-FD_H_STRAIN)) / (2.0 * FD_H_STRAIN);
        let err = (s[i][j] - fd).abs();
        eprintln!(
            "{route:?} {f} lambda {lambda:?}: eps({i},{j}) analytic {:.9e} FD {fd:.9e} err {err:.2e}",
            s[i][j]
        );
        // f64::max drops a NaN: reject a non-finite error before the fold.
        assert!(err.is_finite(), "{route:?} {f}: non-finite error {err}");
        worst = worst.max(err);
    }
    worst
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn rks_pbe0_split_stress_matches_fd() {
    CUTOFF.with(|c| c.set(STRESS_CUTOFF));
    let err = stress_vs_fd(
        &Geo::h2(),
        Route::Rks,
        "PBE0",
        Some(1.0),
        &[(2, 2), (0, 2), (0, 0)],
    );
    assert!(err < STRESS_FD_BAR, "{err:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn rks_semilocal_and_b3lyp_split_stress_match_fd() {
    CUTOFF.with(|c| c.set(STRESS_CUTOFF));
    for f in ["LDA", "PBE", "B3LYP"] {
        let err = stress_vs_fd(&Geo::h2(), Route::Rks, f, Some(1.0), &[(2, 2), (0, 2)]);
        assert!(err < STRESS_FD_BAR, "{f}: {err:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_pbe0_split_stress_matches_fd() {
    let err = stress_vs_fd(
        &Geo::h3(),
        Route::Uks,
        "PBE0",
        Some(1.0),
        &[(2, 2), (0, 2), (1, 1)],
    );
    assert!(err < STRESS_FD_BAR, "{err:e}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_semilocal_and_b3lyp_split_stress_match_fd() {
    for f in ["LDA", "PBE", "B3LYP"] {
        let err = stress_vs_fd(&Geo::h3(), Route::Uks, f, Some(1.0), &[(2, 2), (0, 2)]);
        assert!(err < STRESS_FD_BAR, "{f}: {err:e}");
    }
}

/// The split-only stress terms are live in the KS stress (each deletion moves it).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_split_stress_mutants_move_the_stress() {
    let g = Geo::h3();
    let su = build(&g, &g.pos, Some(1.0), true);
    let r0 = run_scf(Route::Uks, "PBE0", &su, &Seed::None);
    let base = stress_of(Route::Uks, "PBE0", &su, &r0.scf, None);
    for m in [
        StressMutation::SplitNoSmoothOverlap,
        StressMutation::SplitFullG0,
        StressMutation::SplitNoSrKernelStrain,
        StressMutation::SplitNoSmoothPair,
    ] {
        let t = stress_of(Route::Uks, "PBE0", &su, &r0.scf, Some(m));
        let mut miss = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                miss = miss.max((t[i][j] - base[i][j]).abs());
            }
        }
        eprintln!("UKS PBE0 stress {m:?}: moves de_deps by {miss:.2e}");
        assert!(miss > 1e-4, "{m:?} is invisible: {miss:e}");
    }
}

// ------------------------------------------------------------------ lambda > 1
//
// The split gate used to refuse lambda > 1 ("a larger split moves blocks whose FT need not
// converge in the sphere"). That is an ACCURACY statement about the split energy; the derivative
// is the exact derivative of the split energy that was built. The even-tempered aux (exponents
// 0.3, 0.75, 1.9, 4.7, 11.7) moves its wider primitives only at the larger lambda, so lambda 2,
// 5 and 12 each move something new (lambda 3 and 4 move nothing beyond lambda 2: aux thresholds
// are `lambda * omega^2` with omega = 1, and 4.7 > 4).

/// ARTIFACT hypothesis: "the lambda > 1 force agrees with FD because nothing more moved". The
/// split energy at lambda 5 and 12 must DIFFER from the unsplit one (it moves more primitives;
/// MEASURED 5.6e-9 and 8.7e-9), while the force is the derivative of that moved energy.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_force_matches_fd_above_lambda_one_and_the_split_energy_drifts_with_lambda() {
    ET_AUX.with(|e| e.set(true));
    let g = Geo::h2();
    let un = build(&g, &g.pos, None, false);
    let e0 = run_scf(Route::Rks, "PBE0", &un, &Seed::None).scf.energy;
    let mut drift = Vec::new();
    for lambda in [2.0, 5.0, 12.0] {
        let (err, _) = force_vs_fd(&g, Route::Rks, "PBE0", lambda);
        assert!(err < FD_BAR, "lambda {lambda}: {err:e}");
        let su = build(&g, &g.pos, Some(lambda), false);
        let e = run_scf(Route::Rks, "PBE0", &su, &Seed::None).scf.energy;
        eprintln!(
            "lambda {lambda}: |E_split - E_unsplit| = {:.2e}",
            (e - e0).abs()
        );
        drift.push((e - e0).abs());
    }
    assert!(
        drift[1] > 1e-10 && drift[2] > 1e-10,
        "{drift:?}: nothing moved"
    );
    assert!(drift[2] < 1e-6, "{drift:?}: the split energy broke");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_stress_matches_fd_above_lambda_one() {
    CUTOFF.with(|c| c.set(STRESS_CUTOFF));
    ET_AUX.with(|e| e.set(true));
    for lambda in [2.0, 5.0, 12.0] {
        let err = stress_vs_fd(
            &Geo::h2(),
            Route::Rks,
            "PBE0",
            Some(lambda),
            &[(2, 2), (0, 2), (0, 0)],
        );
        assert!(err < STRESS_FD_BAR, "lambda {lambda}: {err:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_and_rohf_split_forces_match_fd_above_lambda_one() {
    ET_AUX.with(|e| e.set(true));
    for (route, f) in [(Route::Uks, "PBE0"), (Route::Rohf, "")] {
        let (err, _) = force_vs_fd(&Geo::h3(), route, f, 5.0);
        assert!(err < FD_BAR, "{route:?} lambda 5: {err:e}");
    }
}
