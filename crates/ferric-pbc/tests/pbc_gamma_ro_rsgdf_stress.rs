//! Gamma-point STRESS of plain ROHF and of non-range-separated, non-meta-GGA
//! ROKS (LDA, GGA, global hybrid) on the RS-GDF J/K (mgoldey/ferric#492).
//!
//! Until now `ferric_pbc::stress::RO_RSGDF_STRESS_MSG` ("no RS-GDF ROHF/ROKS
//! stress entry point exists") refused it: the native Gamma ROHF / ROKS stress
//! is dense-AFT only. The two other open-shell Gamma stresses that had no RS-GDF
//! entry were already solved by routing through the 1x1x1 k-point ROKS stress on
//! the SCF's own exchange (`gamma_rsh::gamma_roks_rsh_stress`, the meta-GGA
//! `gamma_mgga::gamma_roks_mgga_stress_jk`). This is the same route for the
//! rest: `gamma_mgga::gamma_roks_stress_jk` / `gamma_rohf_stress_jk` rebuild the
//! `k = 0` fit from the SCF's aux basis and config, charge it and the 1x1x1
//! hcore to the derivative budget, guard it with the Fock comparison and apply
//! the split gate.
//!
//! ARTIFACT-vs-PHYSICS HYPOTHESIS (written before the code). The Gamma point is
//! the 1x1x1 mesh, so the routed stress must equal the k-point ROHF / ROKS
//! stress of an independently converged 1x1x1 SCF (an anchor that SHARES the
//! k-point stress kernel with the route: it checks the glue, not the kernel). The
//! kernel is checked by the central FD of the Gamma energy under strain (a
//! fresh fit and SCF per strained cell), which shares nothing with it. Artifact
//! failure modes: a J that is not the SCF's (refused by the Fock guard), an
//! uncharged resident fit (caught by the exact budget bisection), the ROHF
//! route reading a stale XC (a zero-XC `a = 1` null builder is used).
//!
//! Anchors: (1) Gamma == 1x1x1 k-point stress (ROHF, ROKS LDA / PBE / PBE0);
//! (2) FD of the Gamma energy under strain, h = 1e-4, bar 5e-7; (3) the Fock
//! guard refuses a mismatched J; (4) the routed fit and hcore are charged to the
//! budget exactly; (5) the range split (lambda = 1) stress equals the FD of the
//! split energy; (6) the dense-J stress is the sibling that must differ.

mod common;
#[path = "kuxcstress_ro_rsgdf_support/mod.rs"]
mod ro;

use common::*;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::DenseAftEri;
use ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES;
use ferric_pbc::gamma_mgga::{
    gamma_rohf_stress_jk, gamma_roks_stress_jk, GammaMggaDerivConfig, GammaMggaJk,
};
use ferric_pbc::hcore::periodic_hcore;
use ferric_pbc::kdense_aft::KDenseAftConfig;
use ferric_pbc::rohf::{gamma_rohf, gamma_roks, GammaRohfConfig, GammaRoksConfig};
use ferric_pbc::rsgdf::kpoint::KRsGdf;
use ferric_pbc::rsgdf::RsGdf;
use ferric_pbc::stress::{gamma_rohf_stress, gamma_roks_stress, GammaStressConfig};
use ferric_pbc::uhf::GammaUhfIntegrals;
use ro::*;

const X: ExxDiv = ExxDiv::Ewald;
/// Gamma vs the 1x1x1 k-point stress: glue, two SCFs at the SCF floor.
const ANCHOR_TOL: f64 = 1e-9;
/// Central FD step and bar of the open-shell Gamma stress anchors
/// (`pbc_gamma_open_mgga_rsgdf.rs`: 5e-7 at h = 1e-4).
const FD_STEP: f64 = 1e-4;
const FD_BAR_G: f64 = 5e-7;

/// Which J the Gamma SCF runs on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum J {
    RsGdf,
    /// The RS-GDF fit with another metric cut (a J the route must refuse).
    RsGdfLoose,
    Dense,
}

struct Run {
    cell: Cell,
    prep: PreparedBasis,
    aux: PreparedBasis,
    f: Option<&'static str>,
    rcfg: GammaRoksConfig,
    scf: ferric_scf::result::ScfResult,
}

fn roks_cfg(f: &str) -> GammaRoksConfig {
    let mut c = GammaRoksConfig::new(f);
    c.grid = grid_cfg();
    c.exxdiv = X;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

fn rohf_cfg_g() -> GammaRohfConfig {
    let mut c = GammaRohfConfig {
        exxdiv: X,
        ..Default::default()
    };
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

fn gamma_on(cell: Cell, f: Option<&'static str>, j: J) -> Run {
    let prep = prep_for(&cell, &orbital_basis());
    let aux = prep_for(&cell, &et_sp_aux());
    let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(OMEGA)).unwrap();
    let mut gcfg = kgdf_cfg().gdf;
    if j == J::RsGdfLoose {
        gcfg.lindep = 1e-2;
    }
    let gdf;
    let eri;
    let ints = if j == J::Dense {
        eri =
            DenseAftEri::build(&cell, &prep, &hc.s, X, 1e-12, DEFAULT_DENSE_AFT_MAX_BYTES).unwrap();
        GammaUhfIntegrals::DenseAft(&eri)
    } else {
        gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &gcfg).unwrap();
        GammaUhfIntegrals::RsGdf(&gdf)
    };
    let rcfg = roks_cfg(f.unwrap_or("LDA"));
    let scf = match f {
        None => {
            gamma_rohf(&cell, &prep, &hc, ints, &rohf_cfg_g())
                .unwrap()
                .scf
        }
        Some(_) => gamma_roks(&cell, &prep, &hc, ints, &rcfg).unwrap().scf,
    };
    assert!(scf.converged, "Gamma {f:?} not converged");
    Run {
        cell,
        prep,
        aux,
        f,
        rcfg,
        scf,
    }
}

fn dcfg(budget: Option<usize>) -> GammaMggaDerivConfig {
    GammaMggaDerivConfig {
        kdense: KDenseAftConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        stress: KStressConfig {
            budget_bytes: budget,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hcfg() -> PeriodicHcoreConfig {
    PeriodicHcoreConfig::with_omega(OMEGA)
}

fn rsgdf_jk(r: &Run) -> GammaMggaJk<'_> {
    GammaMggaJk::RsGdf {
        aux: &r.aux,
        cfg: kgdf_cfg(),
    }
}

fn routed(r: &Run, jk: GammaMggaJk<'_>, budget: Option<usize>) -> Result<KUksStress, FerricError> {
    let c = dcfg(budget);
    match r.f {
        None => gamma_rohf_stress_jk(&r.cell, &r.prep, &hcfg(), &r.scf, X, jk, &c),
        Some(_) => gamma_roks_stress_jk(&r.cell, &r.prep, &hcfg(), &r.scf, &r.rcfg, jk, &c),
    }
}

fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    let mut e = [[0.0; 3]; 3];
    e[i][j] = h;
    cell.strained(&e).unwrap()
}

fn mdiff(a: &Mat3, b: &Mat3) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let d = (a[i][j] - b[i][j]).abs();
            if !d.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(d);
        }
    }
    m
}

const FUNCTIONALS: [Option<&str>; 4] = [None, Some("LDA"), Some("PBE"), Some("PBE0")];

/// (1) Gamma RS-GDF stress == the 1x1x1 k-point stress of an independently
/// converged k-point SCF (shares the k-point stress kernel; checks the routing,
/// the Fock guard's pass and the exxdiv / config handoff). Sibling: the dense-J
/// stress of the same cell differs by the fit error, so the comparison can fail.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_stress_is_the_one_point_k_stress() {
    let cell = cell_of(&H3);
    for f in FUNCTIONALS {
        let g = gamma_on(cell.clone(), f, J::RsGdf);
        let st = routed(&g, rsgdf_jk(&g), Some(AMPLE)).expect("routed RS-GDF stress");
        let k = scf_on(&cell, [1, 1, 1], f, X);
        let ks = stress_of(&cell, [1, 1, 1], f, X, &k, None, None);
        let (de, ds) = (g.scf.energy - k.scf.energy, mdiff(&st.de_deps, &ks.de_deps));
        eprintln!("{f:?}: Gamma vs 1x1x1 dE {de:.2e}, dE/de miss {ds:.2e}");
        assert!(de.abs() < 1e-10, "{f:?}: energy {de:e}");
        assert!(ds < ANCHOR_TOL, "{f:?}: stress {ds:e}");
        // Sibling: the dense-J SCF's stress (the native entry) is another number.
        let d = gamma_on(cell.clone(), f, J::Dense);
        let hc = periodic_hcore(&cell, &d.prep, &hcfg()).unwrap();
        let eri = DenseAftEri::build(&cell, &d.prep, &hc.s, X, 1e-12, DEFAULT_DENSE_AFT_MAX_BYTES)
            .unwrap();
        let sc = GammaStressConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        };
        let dn = match f {
            None => gamma_rohf_stress(&cell, &d.prep, &hcfg(), &hc, &eri, &d.scf, X, &sc),
            Some(_) => gamma_roks_stress(&cell, &d.prep, &hcfg(), &hc, &eri, &d.scf, &d.rcfg, &sc),
        }
        .unwrap();
        let sib = mdiff(&st.de_deps, &dn.de_deps);
        eprintln!("{f:?}: RS-GDF vs dense-J stress {sib:.2e}");
        assert!(sib > 1e-7, "{f:?}: dense sibling too close ({sib:e})");
    }
}

/// (2) The kernel: central FD (h = 1e-4) of the Gamma RS-GDF energy under
/// strain, a fresh fit and SCF per strained cell. Shares nothing with the
/// route's stress kernel.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_stress_matches_fd_of_the_gamma_energy() {
    let cell = cell_of(&H3);
    for f in FUNCTIONALS {
        let g = gamma_on(cell.clone(), f, J::RsGdf);
        let st = routed(&g, rsgdf_jk(&g), Some(AMPLE)).expect("routed RS-GDF stress");
        for (i, j) in [(0, 0), (2, 2), (0, 2)] {
            let e = |h: f64| gamma_on(strained(&cell, i, j, h), f, J::RsGdf).scf.energy;
            let fd = (e(FD_STEP) - e(-FD_STEP)) / (2.0 * FD_STEP);
            let miss = (st.de_deps[i][j] - fd).abs();
            eprintln!(
                "{f:?} dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {miss:.2e} (h = {FD_STEP:e})",
                st.de_deps[i][j]
            );
            assert!(miss < FD_BAR_G, "{f:?} ({i},{j}): {miss:e}");
            assert!(st.de_deps[i][j].abs() > 1e-3, "a non-zero component");
        }
    }
}

/// (3) A J that is not the SCF's is refused by the routed Fock guard, never
/// differentiated: a dense SCF handed the RS-GDF route, an RS-GDF SCF handed
/// the dense kernels, an RS-GDF SCF with another metric cut.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_stress_refuses_a_j_that_is_not_the_scf_s() {
    let cell = cell_of(&H3);
    for f in [None, Some("PBE0")] {
        let fock = |what: &str, e: FerricError| {
            let s = e.to_string();
            eprintln!("{f:?} {what}: {s}");
            assert!(s.contains("Fock"), "{f:?} {what}: {s}");
        };
        let g = gamma_on(cell.clone(), f, J::RsGdf);
        fock(
            "RS-GDF SCF, dense route",
            routed(&g, GammaMggaJk::Dense, Some(AMPLE)).expect_err("dense route"),
        );
        let d = gamma_on(cell.clone(), f, J::Dense);
        fock(
            "dense SCF, RS-GDF route",
            routed(&d, rsgdf_jk(&d), Some(AMPLE)).expect_err("RS-GDF route"),
        );
        let l = gamma_on(cell.clone(), f, J::RsGdfLoose);
        fock(
            "RS-GDF SCF with another metric cut",
            routed(&l, rsgdf_jk(&l), Some(AMPLE)).expect_err("loose fit"),
        );
    }
}

/// (4) THE ROUTED FIT AND THE 1x1x1 HCORE ARE CHARGED TO THE BUDGET, EXACTLY.
/// The smallest passing routed budget is the workspace of the plain k-point
/// stress (bisected on an independent 1x1x1 run through the same retained-fit
/// builder) plus the resident fit and hcore (to the bisection grain). An
/// uncharged route passes at the workspace alone; a double charge fails above.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_stress_charges_the_resident_fit_and_hcore() {
    let cell = cell_of(&H3);
    for f in [None, Some("PBE0")] {
        let g = gamma_on(cell.clone(), f, J::RsGdf);
        // The resident objects: the k = 0 fit and the 1x1x1 hcore.
        let prep = prep_for(&cell, &orbital_basis());
        let aux = prep_for(&cell, &et_sp_aux());
        let mesh = mesh_of(&cell, [1, 1, 1]);
        let hk = periodic_hcore_kpts(&cell, &prep, &mesh, &hcfg()).unwrap();
        let kc = kgdf_cfg();
        let gdf = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &kc)
            .unwrap()
            .with_exxdiv(X);
        let resident = gdf.resident_bytes() + hk.resident_bytes();
        assert!(resident > 1024, "a real cost: {resident}");
        let k = scf_on(&cell, [1, 1, 1], f, X);
        let kstress = |b: usize| {
            let cfg = KUksStressConfig {
                base: KRksStressConfig {
                    stress: KStressConfig {
                        budget_bytes: Some(b),
                        ..Default::default()
                    },
                    grid: KXcGrid::Atom(grid_cfg()),
                    exxdiv: Some(X),
                    ..Default::default()
                },
                spin_mutation: None,
            };
            let jk = KStressJk::RsGdf(KRsGdfGradSource {
                gdf: &gdf,
                cfg: &kc,
                aux: &aux,
            });
            match f {
                None => kpoint_rohf_stress(&cell, &prep, &mesh, &hcfg(), &hk, jk, &k.scf, X, &cfg),
                Some(f) => {
                    kpoint_roks_stress(&cell, &prep, &mesh, &hcfg(), &hk, jk, &k.scf, f, &cfg)
                }
            }
            .is_ok()
        };
        const GRAIN: usize = 1024;
        let (mut lo, mut hi) = (1usize, 1usize << 24);
        assert!(!kstress(lo) && kstress(hi), "bracket");
        while hi - lo > GRAIN {
            let mid = lo + (hi - lo) / 2;
            if kstress(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        eprintln!("{f:?}: workspace in ({lo}, {hi}] B, resident {resident} B");
        let ok = |b: usize| routed(&g, rsgdf_jk(&g), Some(b)).is_ok();
        assert!(
            !ok(lo + resident),
            "{f:?}: passes at {lo} + {resident}: the fit / hcore is not charged"
        );
        assert!(
            ok(hi + resident),
            "{f:?}: fails at {hi} + {resident}: charged twice"
        );
        // An ample budget: the charge changes no bit.
        let a = routed(&g, rsgdf_jk(&g), Some(AMPLE)).unwrap().de_deps;
        let b = routed(&g, rsgdf_jk(&g), Some(AMPLE / 2)).unwrap().de_deps;
        assert_eq!(a, b);
    }
}

/// (5) With the opt-in range split the route applies the split gate and the
/// stress is the derivative of the SPLIT Gamma energy (central FD of it): the
/// same pair the k-point ROKS stress anchors (`pbc_kuxcstress_ro_rsgdf.rs`).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_stress_matches_fd_of_the_split_gamma_energy() {
    SPLIT.with(|s| s.set(Some(1.0)));
    let cell = cell_of(&H3);
    for f in [None, Some("PBE0")] {
        let g = gamma_on(cell.clone(), f, J::RsGdf);
        assert!(kgdf_cfg().gdf.range_split.is_some());
        let st = routed(&g, rsgdf_jk(&g), Some(AMPLE)).expect("split routed stress");
        for (i, j) in [(2, 2), (0, 0)] {
            let e = |h: f64| gamma_on(strained(&cell, i, j, h), f, J::RsGdf).scf.energy;
            let fd = (e(FD_STEP) - e(-FD_STEP)) / (2.0 * FD_STEP);
            let miss = (st.de_deps[i][j] - fd).abs();
            eprintln!(
                "split {f:?} dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {miss:.2e}",
                st.de_deps[i][j]
            );
            assert!(miss < FD_BAR_G, "split {f:?} ({i},{j}): {miss:e}");
        }
    }
    SPLIT.with(|s| s.set(None));
}

/// (6) The library gates: a range-separated hybrid is refused by the plain
/// route (its own entry is `gamma_rsh::gamma_roks_rsh_stress`), a HYBRID
/// meta-GGA split (SCAN0: no anchor, mgoldey/ferric#731; the pure SCAN / r2SCAN /
/// TPSS split is anchored) is refused by the split gate before the fit is
/// built, and a restricted /
/// unrestricted result is refused.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_entries_refuse_what_they_do_not_serve() {
    let cell = cell_of(&H3);
    let g = gamma_on(cell.clone(), Some("PBE"), J::RsGdf);
    let mut rsh = g.rcfg.clone();
    rsh.functional = "HSE06".into();
    let e = gamma_roks_stress_jk(
        &g.cell,
        &g.prep,
        &hcfg(),
        &g.scf,
        &rsh,
        rsgdf_jk(&g),
        &dcfg(Some(AMPLE)),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(e.contains("range-separated"), "{e}");
    let mut meta = g.rcfg.clone();
    meta.functional = "SCAN0".into();
    let mut split = kgdf_cfg();
    split.gdf.range_split = Some(ferric_pbc::rsgdf::RangeSplit::new(1.0));
    let e = gamma_roks_stress_jk(
        &g.cell,
        &g.prep,
        &hcfg(),
        &g.scf,
        &meta,
        GammaMggaJk::RsGdf {
            aux: &g.aux,
            cfg: split,
        },
        &dcfg(Some(AMPLE)),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("range_split with a force or stress is not supported") && e.contains("meta-GGA"),
        "{e}"
    );
}
