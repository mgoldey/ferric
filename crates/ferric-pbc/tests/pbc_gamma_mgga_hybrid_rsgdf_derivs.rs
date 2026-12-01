//! Gamma-point closed-shell hybrid meta-GGA (SCAN0, TPSSh) forces and stress on
//! the RS-GDF J/K (`ferric_pbc::gamma_mgga::{gamma_rks_mgga_gradient_jk,
//! gamma_rks_mgga_stress_jk}` handed `GammaMggaJk::RsGdf`; mgoldey/ferric#731).
//!
//! The pure SCAN / r2SCAN / TPSS run on this route since #492
//! (`pbc_gamma_mgga_rsgdf_derivs.rs`); the SCAN0 / TPSSh hybrids were refused
//! on it by name ("validated on the dense-AFT J/K only"). The routed derivative
//! rebuilds the `k = 0` plain fit with the SAME aux basis and config the Gamma
//! RS-GDF SCF's J AND K ran on (the global hybrid's `a * K` is that fit's K,
//! scaled and with the Madelung shift of `exxdiv`), and differentiates THAT;
//! the routed Fock guard compares the rebuilt `h + J - (a/2) K + V_xc` with the
//! SCF's stored Fock.
//!
//! Oracles (artifact hypothesis in each test doc):
//! 1. Gamma == an INDEPENDENT 1x1x1 k SCF + force / stress on the RS-GDF J/K
//!    (its own hcore, fit, grid and SCF): a GLUE check;
//! 2. central FD of ferric's own Gamma RS-GDF SCAN0 / TPSSh energy (a fresh
//!    fit and SCF per displaced atom / strained cell): the independent oracle;
//! 3. the mutants that delete the K-derivative piece (the fit's exchange
//!    scaling, the Madelung strain, the fit's exchange pieces) or the tau piece
//!    must miss that FD;
//! 4. a J that is not the SCF's is refused by the routed Fock guard, and the
//!    routed fit and 1x1x1 hcore are CHARGED to the derivative budget;
//! 5. the library gate admits SCAN0 / TPSSh on RS-GDF, closed shell only.

mod common;
#[path = "grsh_rsgdf_support/mod.rs"]
mod gs;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;

use common::{prep_for, pyscf_sto3g_h};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::{DenseAftEri, ExxDiv, DEFAULT_DENSE_AFT_MAX_BYTES};
use ferric_pbc::dft::{gamma_rks, GammaRksConfig};
use ferric_pbc::gamma_mgga::{
    gamma_rks_mgga_gradient_jk, gamma_rks_mgga_stress_jk, GammaMggaDerivConfig, GammaMggaJk,
};
use ferric_pbc::hcore::periodic_hcore;
use ferric_pbc::kdense_aft::KDenseAftConfig;
use ferric_pbc::kgrad::KGradConfig;
use ferric_pbc::kstress::KStressConfig;
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig, KRksGradient, KXcGrid};
use ferric_pbc::kxcstress::KRksStress;
use ferric_pbc::lattice::Cell;
use ferric_pbc::rsgdf::kpoint::KRsGdfConfig;
use ferric_pbc::rsgdf::RsGdf;
use ferric_pbc::uhf::GammaUhfIntegrals;
use gs::*;

const X: ExxDiv = ExxDiv::Ewald;
/// Gamma vs 1x1x1 (glue) bar: the two SCFs reach the same density to the SCF
/// floor and the Gamma RS-GDF J equals the `k = 0` plain fit's J.
const ANCHOR_TOL: f64 = 1e-9;
const FD_H: f64 = 1e-4;
/// Force / stress FD bars: the h^2 floor of the closed-shell routed meta-GGA
/// FD anchors (`pbc_gamma_mgga_derivs.rs`: 2.3e-9 / 3.0e-8, bars 1e-7 / 3e-7).
const FD_BAR: f64 = 1e-7;
const STRESS_FD_BAR: f64 = 3e-7;

/// The Gamma RS-GDF J config and its (`kcfg`-equal) `k = 0` twin.
fn jcfg() -> KRsGdfConfig {
    rs::gdf_cfg(LINDEP, X)
}

struct R {
    cell: Cell,
    prep: PreparedBasis,
    aux: PreparedBasis,
    cfg: GammaRksConfig,
    scf: ferric_scf::result::ScfResult,
}

fn rks_cfg(f: &str) -> GammaRksConfig {
    let mut c = GammaRksConfig::new(f);
    c.grid = grid_cfg();
    c.exxdiv = X;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

/// A converged Gamma RKS on the Gamma RS-GDF J built with `jc` (the config the
/// derivative is handed is `jcfg()`; a different `jc` makes the J not the
/// derivative's).
fn gamma_on(cell: Cell, f: &str, jc: ferric_pbc::rsgdf::RsGdfConfig) -> R {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let aux = PreparedBasis::new(cell.mol(), &rs::et_sp_aux()).unwrap();
    let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &jc).unwrap();
    let cfg = rks_cfg(f);
    let r = gamma_rks(&cell, &prep, &hc, GammaUhfIntegrals::RsGdf(&gdf), &cfg)
        .unwrap_or_else(|e| panic!("gamma_rks {f}: {e}"));
    assert!(r.scf.converged, "{f}");
    R {
        cell,
        prep,
        aux,
        cfg,
        scf: r.scf,
    }
}

fn gamma(cell: Cell, f: &str) -> R {
    gamma_on(cell, f, jcfg().gdf)
}

fn energy(cell: Cell, f: &str) -> f64 {
    gamma(cell, f).scf.energy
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
) -> Result<KRksGradient, FerricError> {
    gamma_rks_mgga_gradient_jk(
        &r.cell,
        &r.prep,
        &hcore_cfg(),
        &r.scf,
        &r.cfg,
        jk,
        &dcfg(budget),
    )
}

fn force(r: &R) -> KRksGradient {
    force_with(r, rsgdf_jk(r), Some(rs::AMPLE)).expect("routed RS-GDF force")
}

fn stress(r: &R) -> KRksStress {
    gamma_rks_mgga_stress_jk(
        &r.cell,
        &r.prep,
        &hcore_cfg(),
        &r.scf,
        &r.cfg,
        rsgdf_jk(r),
        &dcfg(Some(rs::AMPLE)),
    )
    .expect("routed RS-GDF stress")
}

fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    cell.strained(&eps_at(i, j, h)).unwrap()
}

/// (1) GAMMA == 1x1x1 (force and all nine stress components), SCAN0 and
/// TPSSh. Physics: both are the same density to the SCF floor, the same J and
/// the same K. Artifact: a wrong K (the dense kernels, an unscaled fraction, a
/// missing Madelung shift) fails the routed Fock guard or misses by >= 1e-5; a
/// density / spin factor slip in the glue shows as O(1e-2).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_hybrid_mgga_derivatives_are_the_one_point_mesh_ones() {
    for f in ["SCAN0", "TPSSh"] {
        let g = gamma(cell_at(&H2), f);
        let k = k1_run(cell_at(&H2), Sp::Rks, f, X);
        let kf = k1_force(&k, f, X);
        let gf = force(&g);
        let d = diff(&gf.grad, &kf.grad);
        eprintln!(
            "RKS {f}: Gamma RS-GDF vs 1x1x1 force {d:.2e} (|F| {:.2e}); dE {:.1e}",
            max_abs(&gf.grad),
            g.scf.energy
                - match &k.scf {
                    KScf::R(r) => r.energy,
                    _ => unreachable!(),
                }
        );
        assert!(d < ANCHOR_TOL, "{f}: force {d:e}");
        assert!(max_abs(&gf.grad) > 1e-2, "a non-trivial force");
        let (gs_, ks_) = (stress(&g), k1_stress(&k, f, X));
        let ds = mdiff(&gs_.de_deps, &ks_.de_deps);
        eprintln!("RKS {f}: Gamma RS-GDF vs 1x1x1 dE/deps {ds:.2e}");
        assert!(ds < ANCHOR_TOL, "{f}: stress {ds:e}");
    }
}

/// (2) FD of the Gamma RS-GDF SCAN0 energy: two force components and two
/// strain components. Physics: the h^2 truncation floor of the closed-shell
/// routed meta-GGA FD anchors; artifact: a K differentiated from another fit
/// than the SCF's, an unscaled fraction, or a dropped tau term, misses by
/// >= 1e-5. The pure parent's and the dense-AFT hybrid's derivatives are the
/// siblings that must differ.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_scan0_derivatives_match_fd_of_the_gamma_energy() {
    fd_case("SCAN0", Some("SCAN"));
}

/// (2b) The same FD anchor for TPSSh.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_tpssh_derivatives_match_fd_of_the_gamma_energy() {
    fd_case("TPSSh", Some("TPSS"));
}

fn fd_case(f: &str, parent: Option<&str>) {
    let g = gamma(cell_at(&H2), f);
    let gf = force(&g);
    for (a, x) in [(0, 2), (1, 0)] {
        let e = |h: f64| energy(cell_at(&moved(&H2, a, x, h)), f);
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let r = (gf.grad[(a, x)] - fd).abs();
        eprintln!(
            "{f} RS-GDF F({a},{x}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
            gf.grad[(a, x)]
        );
        assert!(r < FD_BAR, "({a},{x}): {r:e}");
    }
    let st = stress(&g);
    let cell = cell_at(&H2);
    for (i, j) in [(0, 0), (2, 2)] {
        let e = |h: f64| energy(strained(&cell, i, j, h), f);
        let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
        let r = (st.de_deps[i][j] - fd).abs();
        eprintln!(
            "{f} RS-GDF dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
            st.de_deps[i][j]
        );
        assert!(r < STRESS_FD_BAR, "({i},{j}): {r:e}");
        assert!(st.de_deps[i][j].abs() > 1e-3, "a non-zero component");
    }
    if let Some(p) = parent {
        let gp = gamma(cell_at(&H2), p);
        let sib = diff(&force(&gp).grad, &gf.grad);
        let sibs = mdiff(&stress(&gp).de_deps, &st.de_deps);
        eprintln!("{f}: vs the pure {p}: force {sib:.2e}, stress {sibs:.2e}");
        assert!(sib > 1e-4 && sibs > 1e-4, "{f}: parent sibling too close");
    }
}

/// (3) THE MUTANTS THAT DELETE THE K-DERIVATIVE OR THE TAU PIECE MISS THE
/// GAMMA FD. Each is a routed derivative with one defect (the library test
/// hooks of `GammaMggaDerivConfig`); physics: the unmutated routed force
/// equals the FD (test 2); artifact: a defect that left the hybrid derivative
/// blind to the K or tau pieces would sit within the FD bar.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_hybrid_mutants_miss_the_gamma_fd() {
    use ferric_pbc::kgrad::KGradMutation as G;
    use ferric_pbc::kstress::KStressMutation as S;
    use ferric_pbc::kxcgrad::KXcMutation;
    use ferric_pbc::kxcstress::KXcStressMutation;
    let f = "SCAN0";
    let g = gamma(cell_at(&H2), f);
    let (a, x) = (0, 2);
    let e = |h: f64| energy(cell_at(&moved(&H2, a, x, h)), f);
    let fd = (e(FD_H) - e(-FD_H)) / (2.0 * FD_H);
    let run = |c: GammaMggaDerivConfig| {
        gamma_rks_mgga_gradient_jk(
            &g.cell,
            &g.prep,
            &hcore_cfg(),
            &g.scf,
            &g.cfg,
            rsgdf_jk(&g),
            &c,
        )
        .expect("routed force")
        .grad[(a, x)]
    };
    assert!((run(dcfg(Some(rs::AMPLE))) - fd).abs() < FD_BAR);
    for m in [
        G::ExchFitUnscaled,
        G::ExchScaledTwice,
        G::ExchSpinFactor,
        G::ExchMadelungUnscaled,
        G::FitNoMetric,
    ] {
        let mut c = dcfg(Some(rs::AMPLE));
        c.grad.mutation = Some(m);
        let miss = (run(c) - fd).abs();
        eprintln!("Gamma {m:?}: FD miss {miss:.2e}");
        assert!(miss > 1e-5, "{m:?} survives the Gamma FD: {miss:e}");
    }
    for m in [
        KXcMutation::TauNoAo,
        KXcMutation::TauDoubled,
        KXcMutation::TauNoPoint,
    ] {
        let mut c = dcfg(Some(rs::AMPLE));
        c.xc_grad_mutation = Some(m);
        let miss = (run(c) - fd).abs();
        eprintln!("Gamma {m:?}: FD miss {miss:.2e}");
        assert!(miss > 1e-5, "{m:?} survives the Gamma FD: {miss:e}");
    }
    // The stress side, one strain component.
    let cell = cell_at(&H2);
    let ef = |h: f64| energy(strained(&cell, 2, 2, h), f);
    let fds = (ef(FD_H) - ef(-FD_H)) / (2.0 * FD_H);
    let srun = |c: GammaMggaDerivConfig| {
        gamma_rks_mgga_stress_jk(
            &g.cell,
            &g.prep,
            &hcore_cfg(),
            &g.scf,
            &g.cfg,
            rsgdf_jk(&g),
            &c,
        )
        .expect("routed stress")
        .de_deps[2][2]
    };
    assert!((srun(dcfg(Some(rs::AMPLE))) - fds).abs() < STRESS_FD_BAR);
    for m in [S::MadelungUnscaled, S::FitExchangeDropped] {
        let mut c = dcfg(Some(rs::AMPLE));
        c.stress.mutation = Some(m);
        let miss = (srun(c) - fds).abs();
        eprintln!("Gamma stress {m:?}: FD miss {miss:.2e}");
        assert!(miss > 1e-5, "{m:?} survives the Gamma FD: {miss:e}");
    }
    for m in [
        KXcStressMutation::ExchUnscaled,
        KXcStressMutation::ExchScaledTwice,
        KXcStressMutation::NoTauStrain,
        KXcStressMutation::TauDoubled,
    ] {
        let mut c = dcfg(Some(rs::AMPLE));
        c.xc_stress_mutation = Some(m);
        let miss = (srun(c) - fds).abs();
        eprintln!("Gamma stress {m:?}: FD miss {miss:.2e}");
        assert!(miss > 1e-5, "{m:?} survives the Gamma FD: {miss:e}");
    }
}

/// (4) A J/K THAT IS NOT THE DERIVATIVE'S FIT IS REFUSED, and THE ROUTED FIT
/// AND 1x1x1 HCORE ARE CHARGED TO THE DERIVATIVE BUDGET. Physics: the rebuilt
/// `h + J - (a/2) K + V_xc` of another source (a dense SCF handed an RS-GDF
/// derivative, an RS-GDF SCF handed the dense kernels, another metric cut)
/// differs by the fit error (~1e-5) and is refused by the Fock guard; a total
/// budget `B` leaves `B - resident` for the workspace, so the smallest passing
/// `B` is the workspace of the plain k-point force plus those bytes. Artifact:
/// an uncharged route passes at the workspace alone.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_hybrid_derivative_refuses_another_fit_and_charges_the_resident_fit() {
    let f = "SCAN0";
    let g = gamma(cell_at(&H2), f);
    // RS-GDF SCF, dense derivative.
    let e = force_with(&g, GammaMggaJk::Dense, Some(rs::AMPLE))
        .expect_err("dense under RS-GDF")
        .to_string();
    eprintln!("RS-GDF SCF, dense derivative: {e}");
    assert!(e.contains("Fock"), "{e}");
    // Dense SCF, RS-GDF derivative.
    let cell = cell_at(&H2);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcore_cfg()).unwrap();
    let eri =
        DenseAftEri::build(&cell, &prep, &hc.s, X, 1e-12, DEFAULT_DENSE_AFT_MAX_BYTES).unwrap();
    let cfg = rks_cfg(f);
    let r = gamma_rks(&cell, &prep, &hc, GammaUhfIntegrals::DenseAft(&eri), &cfg).unwrap();
    let aux = PreparedBasis::new(cell.mol(), &rs::et_sp_aux()).unwrap();
    let dense_scf = R {
        cell,
        prep,
        aux,
        cfg,
        scf: r.scf,
    };
    let e = force_with(&dense_scf, rsgdf_jk(&dense_scf), Some(rs::AMPLE))
        .expect_err("RS-GDF derivative under a dense SCF")
        .to_string();
    eprintln!("dense SCF, RS-GDF derivative: {e}");
    assert!(e.contains("Fock"), "{e}");
    // Another metric cut.
    let mut loose = jcfg().gdf;
    loose.lindep = 1e-2;
    let other = gamma_on(cell_at(&H2), f, loose);
    let e = force_with(&other, rsgdf_jk(&other), Some(rs::AMPLE))
        .expect_err("a differently configured RS-GDF J")
        .to_string();
    eprintln!("RS-GDF J with another metric cut: {e}");
    assert!(e.contains("Fock"), "{e}");
    // The budget charge.
    let k = k1_run(cell_at(&H2), Sp::Rks, f, X);
    let resident = k.kept.resident_bytes();
    assert!(resident > 1024, "the kept fit is a real cost: {resident}");
    let KScf::R(kscf) = &k.scf else {
        unreachable!()
    };
    let kjk = k.kept.grad_jk(Some(&k.aux), &k.rcfg).unwrap();
    let kcfg = |b: usize| KRksGradConfig {
        grad: KGradConfig {
            budget_bytes: Some(b),
            ..Default::default()
        },
        grid: KXcGrid::Atom(grid_cfg()),
        exxdiv: Some(X),
        ..Default::default()
    };
    // The smallest budget the plain k-point force passes at, to 1 KiB: `lo`
    // fails, `hi` passes, `hi - lo <= 1024`.
    let (mut lo, mut hi) = (1usize, rs::AMPLE);
    let kok = |b: usize| {
        kpoint_rks_gradient(
            &k.cell,
            &k.prep,
            &k.mesh,
            &hcore_cfg(),
            &k.hk,
            kjk,
            kscf,
            f,
            &kcfg(b),
        )
        .is_ok()
    };
    assert!(!kok(lo) && kok(hi));
    while hi - lo > 1024 {
        let mid = lo + (hi - lo) / 2;
        if kok(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    eprintln!("workspace in ({lo}, {hi}] B, resident {resident} B");
    // A total budget B leaves B - resident for the workspace: the routed force
    // fails at `lo + resident` and passes at `hi + resident` (an uncharged
    // route would pass at `lo`).
    let e = force_with(&g, rsgdf_jk(&g), Some(lo + resident))
        .expect_err("the fit is not charged: the routed force passed at the workspace alone")
        .to_string();
    eprintln!("routed at lo + resident: {e}");
    force_with(&g, rsgdf_jk(&g), Some(hi + resident)).expect("routed force at hi + resident");
    assert!(
        force_with(&g, rsgdf_jk(&g), Some(lo)).is_err(),
        "an uncharged route would pass at the workspace alone"
    );
    // An ample budget: the charge changes no bit.
    let a = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE)).unwrap().grad;
    let b = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE / 2))
        .unwrap()
        .grad;
    assert_eq!(a, b);
}

/// (4b) A HYBRID META-GGA ON A RANGE-SPLIT GAMMA RS-GDF J (closed shell, item 4
/// of #731): the routed force and stress equal the central FD of the SPLIT Gamma
/// SCF energy (lambda 2: more primitives move than at 1), and the split energy
/// differs from the unsplit one (so the FD is of the split build) by the fit
/// truncation only. The split gate used to refuse the pair; the k-point route it
/// delegates to has the split-only mutants (`pbc_kmgga_hybrid_split.rs`).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_split_hybrid_meta_gga_derivative_matches_fd_of_the_split_energy() {
    let mut split = jcfg();
    split.gdf.range_split = Some(ferric_pbc::rsgdf::RangeSplit::new(2.0));
    let f = "SCAN0";
    let r = gamma_on(cell_at(&H2), f, split.gdf);
    let de = (r.scf.energy - energy(cell_at(&H2), f)).abs();
    eprintln!("closed SCAN0 lambda 2: |E_split - E_unsplit| = {de:.2e}");
    assert!(de > 0.0 && de < 1e-7, "{de:e}");
    let jk = GammaMggaJk::RsGdf {
        aux: &r.aux,
        cfg: split,
    };
    let g = force_with(&r, jk, Some(rs::AMPLE))
        .expect("split force")
        .grad;
    let e = |c: Cell| gamma_on(c, f, split.gdf).scf.energy;
    for (a, x) in [(0, 2), (1, 1)] {
        let ev = |h: f64| e(cell_at(&moved(&H2, a, x, h)));
        let fd = (ev(FD_H) - ev(-FD_H)) / (2.0 * FD_H);
        let m = (g[(a, x)] - fd).abs();
        eprintln!(
            "closed split SCAN0 F({a},{x}): {:+.10e} FD {fd:+.10e} diff {m:.2e}",
            g[(a, x)]
        );
        assert!(m < FD_BAR && g[(a, x)].abs() > 1e-3, "({a},{x}): {m:e}");
    }
    let st = gamma_rks_mgga_stress_jk(
        &r.cell,
        &r.prep,
        &hcore_cfg(),
        &r.scf,
        &r.cfg,
        jk,
        &dcfg(Some(rs::AMPLE)),
    )
    .expect("split stress");
    let cell = cell_at(&H2);
    for (i, j) in [(0, 0), (2, 2)] {
        let ev = |h: f64| e(strained(&cell, i, j, h));
        let fd = (ev(FD_H) - ev(-FD_H)) / (2.0 * FD_H);
        let m = (st.de_deps[i][j] - fd).abs();
        eprintln!(
            "closed split SCAN0 dE/de({i},{j}): {:+.10e} FD {fd:+.10e} diff {m:.2e}",
            st.de_deps[i][j]
        );
        assert!(
            m < STRESS_FD_BAR && st.de_deps[i][j].abs() > 1e-3,
            "({i},{j}): {m:e}"
        );
    }
}

/// (5) THE LIBRARY GATE. SCAN0 / TPSSh derivatives are accepted on either J/K
/// (closed shell), by the Gamma request gate the bindings call; the other
/// hybrid meta-GGAs stay refused by name.
#[test]
fn gate_admits_the_hybrid_mggas_on_rsgdf_and_refuses_the_rest() {
    use ferric_pbc::dft::{check_gamma_mgga_deriv_jk, check_gamma_rks_request};
    use ferric_pbc::kxcgrad::Deriv;
    for f in ["SCAN0", "TPSSh", "scan0"] {
        check_gamma_mgga_deriv_jk(f, true).unwrap_or_else(|e| panic!("{f}: {e}"));
        for rsgdf in [true, false] {
            for d in [Deriv::Force, Deriv::Stress] {
                check_gamma_rks_request(f, &[d], rsgdf).unwrap_or_else(|e| panic!("{f}: {e}"));
            }
        }
    }
    for f in ["M06-2X", "r2SCAN0"] {
        for d in [Deriv::Force, Deriv::Stress] {
            let e = check_gamma_rks_request(f, &[d], true)
                .expect_err(f)
                .to_string();
            assert!(e.contains(f) && e.contains("meta-GGA"), "{f}: {e}");
        }
    }
}
