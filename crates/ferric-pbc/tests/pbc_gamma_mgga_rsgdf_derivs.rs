//! Gamma-point closed-shell meta-GGA (SCAN / r2SCAN) forces and stress on the
//! RS-GDF J (`ferric_pbc::gamma_mgga::{gamma_rks_mgga_gradient_jk,
//! gamma_rks_mgga_stress_jk}` handed `GammaMggaJk::RsGdf`; mgoldey/ferric#492).
//!
//! The Gamma SCF runs on the Gamma RS-GDF J (`RsGdf`). The routed derivative
//! rebuilds the `k = 0` plain fit (`KRsGdf::build`) with the SAME aux basis
//! and config and differentiates THAT as the J; the k-point Fock guard
//! compares the rebuilt `h + J + V_xc` with the SCF's stored Fock, so a J that
//! is not the SCF's is refused, not differentiated.
//!
//! Oracles (artifact hypothesis in each test doc):
//! 1. Gamma == an INDEPENDENT 1x1x1 k SCF + force / stress on the RS-GDF J/K
//!    (its own hcore, J, grid and SCF): a GLUE check, the derivative code is
//!    shared with the k-point RKS RS-GDF meta-GGA derivative
//!    (`pbc_krks_mgga_rsgdf.rs`, `validation_pbc_kxcstress_mgga.rs`);
//! 2. central FD of ferric's own Gamma RS-GDF SCAN energy (a fresh fit and SCF
//!    per displaced atom / strained cell): the independent oracle (real
//!    lattice-summed AOs, the Gamma RS-GDF J);
//! 3. a J that is not the SCF's (dense J under an RS-GDF derivative, RS-GDF J
//!    under a dense derivative, another metric cut) is refused by the routed
//!    Fock guard;
//! 4. the routed J and 1x1x1 hcore are CHARGED to the derivative budget;
//! 5. the library gate: SCAN / r2SCAN / TPSS pass on RS-GDF (TPSS since #492:
//!    anchored here by the FD of the Gamma RS-GDF TPSS energy and by Gamma ==
//!    the independent 1x1x1 RS-GDF derivative); another meta-GGA is refused.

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

/// (1) GAMMA == 1x1x1 (force and all nine stress components), SCAN and
/// r2SCAN. Physics: both are the same density to the SCF floor and the same
/// J. Artifact: a wrong J (the dense kernels, another split or aux) fails the
/// routed Fock guard or misses by >= 1e-5; a density / spin factor slip in
/// the glue shows as O(1e-2).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_mgga_derivatives_are_the_one_point_mesh_ones() {
    for f in ["SCAN", "r2SCAN", "TPSS"] {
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

/// (2) FD of the Gamma RS-GDF SCAN energy: two force components and two
/// strain components. Physics: the h^2 truncation floor (the closed-shell
/// dense-AFT anchors measure 2.3e-9 / 3.0e-8); artifact: a J differentiated
/// from another fit than the SCF's, or a dropped tau term, misses by >= 1e-5.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_scan_derivatives_match_fd_of_the_gamma_energy() {
    fd_case("SCAN");
}

/// (2b) The same FD anchor for TPSS, which is why the gate admits TPSS on the
/// RS-GDF J (the closed-shell Gamma TPSS force / stress had only the dense-AFT
/// anchor, `pbc_gamma_mgga_derivs.rs`).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsgdf_tpss_derivatives_match_fd_of_the_gamma_energy() {
    fd_case("TPSS");
}

fn fd_case(f: &str) {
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
}

/// (3) A J THAT IS NOT THE DERIVATIVE'S FIT IS REFUSED. The routed derivative
/// rebuilds `h + J + V_xc` from the `k = 0` fit it builds; an SCF whose Gamma J
/// is another source (a dense J handed an RS-GDF derivative, an RS-GDF J handed
/// the dense kernels) or another fit (a looser metric cut) differs by the fit
/// error (~1e-5) and must be refused, not differentiated as if consistent.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_rsgdf_derivative_refuses_a_j_that_is_not_the_scf_s() {
    let f = "SCAN";
    let guard = |e: FerricError| e.to_string();
    // RS-GDF SCF, dense derivative.
    let g = gamma(cell_at(&H2), f);
    let e = force_with(&g, GammaMggaJk::Dense, Some(rs::AMPLE)).expect_err("dense under RS-GDF");
    eprintln!("RS-GDF SCF, dense derivative: {}", guard(e));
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
        .expect_err("RS-GDF derivative under a dense SCF");
    eprintln!("dense SCF, RS-GDF derivative: {}", guard(e));
    // Another metric cut (drops two of the plain-metric eigenvectors).
    let mut loose = jcfg().gdf;
    loose.lindep = 1e-2;
    let other = gamma_on(cell_at(&H2), f, loose);
    let e = force_with(&other, rsgdf_jk(&other), Some(rs::AMPLE))
        .expect_err("a differently configured RS-GDF J");
    eprintln!("RS-GDF J with another metric cut: {}", guard(e));
    // The refusals are the Fock guard's.
    for m in [
        force_with(&g, GammaMggaJk::Dense, Some(rs::AMPLE)),
        force_with(&other, rsgdf_jk(&other), Some(rs::AMPLE)),
    ] {
        let s = m.unwrap_err().to_string();
        assert!(s.contains("Fock"), "{s}");
    }
}

/// (4) THE ROUTED J AND 1x1x1 HCORE ARE CHARGED TO THE DERIVATIVE BUDGET.
/// The k-point ledger counts its workspace only, while the rebuilt `k = 0`
/// fit and the 1x1x1 hcore stay resident. Physics: a total budget `B` leaves
/// `B - resident` for the workspace, so the smallest passing `B` is the
/// workspace of the plain k-point force (bisected on an independent 1x1x1 run,
/// whose retained fit is the same object) plus those bytes. Artifact: an
/// uncharged route passes at the workspace alone.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_rsgdf_derivative_charges_the_resident_fit() {
    let f = "SCAN";
    let g = gamma(cell_at(&H2), f);
    let k = k1_run(cell_at(&H2), Sp::Rks, f, X);
    let resident = k.kept.resident_bytes();
    assert!(resident > 1024, "the kept fit is a real cost: {resident}");
    let KScf::R(kscf) = &k.scf else {
        unreachable!()
    };
    // Workspace alone: the k-point force handed budget `b`.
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
    let bisect = |ok: &dyn Fn(usize) -> bool| {
        let (mut lo, mut hi) = (1usize, rs::AMPLE);
        assert!(!ok(lo) && ok(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if ok(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    let w = bisect(&|b| {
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
    });
    let total = bisect(&|b| force_with(&g, rsgdf_jk(&g), Some(b)).is_ok());
    eprintln!("workspace {w} B, resident {resident} B, routed total {total} B");
    assert!(
        total >= w + resident,
        "{total} < {w} + {resident}: the fit is not charged"
    );
    assert!(total <= w + resident + 4096, "{total} vs {w} + {resident}");
    // An ample budget: the charge changes no bit.
    let a = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE)).unwrap().grad;
    let b = force_with(&g, rsgdf_jk(&g), Some(rs::AMPLE / 2))
        .unwrap()
        .grad;
    assert_eq!(a, b);
}

/// (4b) A PURE META-GGA ON A RANGE-SPLIT GAMMA RS-GDF J (closed shell): the
/// routed force and stress equal the central FD of the SPLIT Gamma SCF energy
/// (lambda 2: more primitives move than at 1), and the split energy differs
/// from the unsplit one (so the FD is of the split build) by the fit
/// truncation only. The split gate used to refuse the pair; the k-point route
/// it delegates to has the split-only mutants (`pbc_kmgga_split.rs`).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_split_meta_gga_derivative_matches_fd_of_the_split_energy() {
    let mut split = jcfg();
    split.gdf.range_split = Some(ferric_pbc::rsgdf::RangeSplit::new(2.0));
    let f = "SCAN";
    let r = gamma_on(cell_at(&H2), f, split.gdf);
    let de = (r.scf.energy - energy(cell_at(&H2), f)).abs();
    eprintln!("closed SCAN lambda 2: |E_split - E_unsplit| = {de:.2e}");
    assert!(de < 1e-7, "{de:e}");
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
            "closed split F({a},{x}): {:+.10e} FD {fd:+.10e} diff {m:.2e}",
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
            "closed split dE/de({i},{j}): {:+.10e} FD {fd:+.10e} diff {m:.2e}",
            st.de_deps[i][j]
        );
        assert!(
            m < STRESS_FD_BAR && st.de_deps[i][j].abs() > 1e-3,
            "({i},{j}): {m:e}"
        );
    }
}

/// (5) THE LIBRARY GATE. SCAN / r2SCAN / TPSS derivatives are accepted on
/// either J (TPSS RS-GDF anchored above), plain functionals untouched, any
/// other meta-GGA refused, and the request gate the bindings call carries it.
#[test]
fn gate_admits_the_validated_mggas_on_rsgdf_and_refuses_the_rest() {
    use ferric_pbc::dft::{check_gamma_mgga_deriv_jk, check_gamma_rks_request};
    use ferric_pbc::kxcgrad::Deriv;
    for f in ["SCAN", "r2SCAN", "scan", "TPSS"] {
        check_gamma_mgga_deriv_jk(f, true).unwrap_or_else(|e| panic!("{f}: {e}"));
        for rsgdf in [true, false] {
            for d in [Deriv::Force, Deriv::Stress] {
                check_gamma_rks_request(f, &[d], rsgdf).unwrap_or_else(|e| panic!("{f}: {e}"));
            }
        }
    }
    for f in ["MGGA_X_TPSS", "M06-2X"] {
        for d in [Deriv::Force, Deriv::Stress] {
            check_gamma_rks_request(f, &[d], true).unwrap_err();
        }
    }
    // The SCAN0 / TPSSh hybrids have a dense-AFT Gamma derivative
    // (`pbc_gamma_mgga_hybrid_derivs.rs`) and NO RS-GDF one: the merged gate
    // runs them on dense and refuses them on RS-GDF by name.
    for f in ["SCAN0", "TPSSh"] {
        for d in [Deriv::Force, Deriv::Stress] {
            check_gamma_rks_request(f, &[d], false).unwrap_or_else(|e| panic!("{f}: {e}"));
            let e = check_gamma_rks_request(f, &[d], true)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("validated on the dense-AFT J/K only"),
                "{f}: {e}"
            );
        }
        check_gamma_rks_request(f, &[], true).unwrap();
    }
    check_gamma_mgga_deriv_jk("PBE", true).unwrap();
}
