//! Issue #498 (Gamma-point stress in the CLI): `[cell] stress = true` without
//! `kmesh`, per-commit anchors. The harness is `open_rsh_cli/mod.rs` (the
//! real `ferric-cli` binary, the run log's `run_end` record, the library
//! called on the SAME cell with the CLI's configs restated).
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy and the
//! 3x3 stress tensor (`stress_hartree_per_bohr3`, serde_json parses floats
//! correctly rounded, #489) equal the library entry the Python
//! `run_*_gamma(with_stress=True)` runs, on the dense-AFT J/K:
//!
//! * RHF, UHF, ROHF (`gamma_{rhf,uhf,rohf}_stress`);
//! * RKS, UKS, ROKS PBE (`gamma_{rks,uks,roks}_stress`);
//! * RKS SCAN (`gamma_rks_mgga_stress`, the routed 1x1x1 path);
//! * RKS, UKS and ROKS HSE06 (`gamma_{rks,uks,roks}_rsh_stress` on the SCF's
//!   kept exchange; the ROKS one dense AFT and RS-GDF, #492).
//!
//! Each anchor also asserts a SIBLING run through the same CLI differs in the
//! bits (a different functional or SCF family), so a mis-route that sends two
//! methods to one stress entry cannot pass by comparing a number with itself.
//! The refusals the library keeps are exact-substring tests at the end; the
//! policy lives in the library gates (`check_gamma_{rks,uks,roks}_request`),
//! which the CLI reuses. The ROHF / ROKS stress on RS-GDF J/K is no longer
//! refused: it is the routed 1x1x1 stress (`periodic_gamma_ro_rsgdf_stress.rs`).

mod open_rsh_cli;
use open_rsh_cli::*;

use ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_PRECISION;
use ferric_pbc::rohf::{GammaRohfConfig, GammaRoksConfig};
use ferric_pbc::{
    gamma_rhf_stress, gamma_rks_stress, gamma_rohf_stress, gamma_roks_stress, gamma_uhf_stress,
    gamma_uks_stress, periodic_hcore, DenseAftEri, ExxDiv, GammaRksConfig, GammaStressConfig,
    GammaUhfConfig, GammaUhfIntegrals, GammaUksConfig,
};
use ferric_scf::rhf::PeriodicInjection;

/// Closed-shell Gamma RHF on injected dense J/K: the CLI's `inject_rhf`.
fn lib_rhf_scf(
    cell: &ferric_pbc::Cell,
    prep: &ferric_integrals::basis_bridge::PreparedBasis,
    hc: &ferric_pbc::PeriodicHcore,
    eri: &DenseAftEri,
) -> ferric_scf::result::ScfResult {
    use ferric_integrals::operator::Operator;
    let inj = PeriodicInjection {
        s: hc.s.clone(),
        h: hc.h.clone(),
        vnn: hc.enn,
        j: Box::new(eri.j_builder()),
        k: Box::new(eri.k_builder()),
        xc: None,
    };
    let op = Operator::coulomb();
    let bounds = ferric_scf::screening::SchwarzBounds::compute(op, prep).unwrap();
    let ctx = ferric_core::parallel::ParallelContext::default();
    ferric_scf::rhf::solve_rhf_injected(&ctx, cell.mol(), prep, op, &bounds, &gamma_scf(), inj)
        .expect("scf")
}

/// Library Gamma stress `(E, sigma row-major)` on the dense-AFT J/K of a
/// non-range-separated run, restating `crate::periodic::gamma_derivs`.
fn lib_gamma_stress_dense(r: &Run) -> (f64, Vec<f64>) {
    assert!(!r.rsgdf && !r.kpoints);
    let (cell, prep) = cell_at(r, None);
    let hcfg = hcore_cfg(false);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let max = ferric_core::memory::gib_to_bytes(0.5);
    let eri = DenseAftEri::build(
        &cell,
        &prep,
        &hc.s,
        ExxDiv::Ewald,
        DEFAULT_DENSE_AFT_PRECISION,
        max,
    )
    .unwrap();
    let ints = GammaUhfIntegrals::DenseAft(&eri);
    let (x, sc) = (ExxDiv::Ewald, GammaStressConfig::default());
    let f = r.functional;
    let staged = ferric_pbc::EwaldStart::Staged;
    let (e, st) = match (r.spin, f.is_empty()) {
        (Spin::Rks, true) => {
            let scf = lib_rhf_scf(&cell, &prep, &hc, &eri);
            let s = gamma_rhf_stress(&cell, &prep, &hcfg, &hc, &eri, &scf, x, &sc);
            (scf.energy, s)
        }
        (Spin::Uks, true) => {
            let c = GammaUhfConfig {
                exxdiv: x,
                ewald_start: staged,
                scf: gamma_scf(),
                initial_mos: None,
            };
            let r = ferric_pbc::gamma_uhf(&cell, &prep, &hc, ints, &c).expect("scf");
            let s = gamma_uhf_stress(&cell, &prep, &hcfg, &hc, &eri, &r.scf, x, &sc);
            (r.scf.energy, s)
        }
        (Spin::Roks, true) => {
            let c = GammaRohfConfig {
                exxdiv: x,
                ewald_start: staged,
                scf: gamma_scf(),
                initial_mos: None,
                solver: Default::default(),
            };
            let r = ferric_pbc::gamma_rohf(&cell, &prep, &hc, ints, &c).expect("scf");
            let s = gamma_rohf_stress(&cell, &prep, &hcfg, &hc, &eri, &r.scf, x, &sc);
            (r.scf.energy, s)
        }
        (Spin::Rks, false) => {
            let mut c = GammaRksConfig::new(f);
            (c.grid, c.exxdiv, c.scf) = (grid(), x, gamma_scf());
            let res = ferric_pbc::gamma_rks(&cell, &prep, &hc, ints, &c).expect("scf");
            if ferric_pbc::dft::is_meta_gga_name(f) {
                let m = ferric_pbc::gamma_mgga::GammaMggaDerivConfig::for_binding(max, None);
                let s = ferric_pbc::gamma_mgga::gamma_rks_mgga_stress(
                    &cell, &prep, &hcfg, &res.scf, &c, &m,
                );
                return (res.scf.energy, flat(s.expect("stress").sigma));
            }
            let s = gamma_rks_stress(&cell, &prep, &hcfg, &hc, &eri, &res.scf, &c, &sc);
            (res.scf.energy, s)
        }
        (Spin::Uks, false) => {
            let mut c = GammaUksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start, c.scf) = (grid(), x, staged, gamma_scf());
            let res = ferric_pbc::gamma_uks(&cell, &prep, &hc, ints, &c).expect("scf");
            let s = gamma_uks_stress(&cell, &prep, &hcfg, &hc, &eri, &res.scf, &c, &sc);
            (res.scf.energy, s)
        }
        (Spin::Roks, false) => {
            let mut c = GammaRoksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start) = (grid(), x, staged);
            c.scf = gamma_scf()
                .with_level_shift(c.scf.level_shift)
                .with_max_iter(c.scf.max_iter);
            let res = ferric_pbc::gamma_roks(&cell, &prep, &hc, ints, &c).expect("scf");
            let s = gamma_roks_stress(&cell, &prep, &hcfg, &hc, &eri, &res.scf, &c, &sc);
            (res.scf.energy, s)
        }
    };
    (e, flat(st.expect("stress").sigma))
}

/// Library Gamma stress `(E, sigma)` of an RS-GDF run without a range-
/// separated exchange: RHF or RKS on `RsGdf::build_for_gradient` and the
/// `gamma_*_stress_rsgdf` entries (the CLI's `grad_jk` branch).
fn lib_gamma_stress_rsgdf(r: &Run) -> (f64, Vec<f64>) {
    use ferric_pbc::{gamma_rhf_stress_rsgdf, gamma_rks_stress_rsgdf, RsGdf, RsGdfGradSource};
    assert!(r.rsgdf && !r.kpoints);
    let (cell, prep) = cell_at(r, None);
    let hcfg = hcore_cfg(true);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let aux = aux_of(&cell, true).unwrap();
    let cfg = ferric_pbc::RsGdfConfig {
        exxdiv: ExxDiv::Ewald,
        ..rsgdf_cfg(true)
    };
    let fit = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &cfg).unwrap();
    let src = RsGdfGradSource {
        gdf: &fit,
        aux: &aux,
        aux_jac: None,
    };
    let (x, sc) = (ExxDiv::Ewald, GammaStressConfig::default());
    let (e, st) = if r.functional.is_empty() {
        use ferric_integrals::operator::Operator;
        let inj = PeriodicInjection {
            s: hc.s.clone(),
            h: hc.h.clone(),
            vnn: hc.enn,
            j: Box::new(fit.j_builder()),
            k: Box::new(fit.k_builder()),
            xc: None,
        };
        let op = Operator::coulomb();
        let bounds = ferric_scf::screening::SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let scf = ferric_scf::rhf::solve_rhf_injected(
            &ctx,
            cell.mol(),
            &prep,
            op,
            &bounds,
            &gamma_scf(),
            inj,
        )
        .expect("scf");
        let s = gamma_rhf_stress_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, x, &sc);
        (scf.energy, s)
    } else {
        let mut c = GammaRksConfig::new(r.functional);
        (c.grid, c.exxdiv, c.scf) = (grid(), x, gamma_scf());
        let ints = GammaUhfIntegrals::RsGdf(&fit);
        let res = ferric_pbc::gamma_rks(&cell, &prep, &hc, ints, &c).expect("scf");
        let s = gamma_rks_stress_rsgdf(&cell, &prep, &hcfg, &hc, &src, &res.scf, &c, &sc);
        (res.scf.energy, s)
    };
    (e, flat(st.expect("stress").sigma))
}

fn flat(m: [[f64; 3]; 3]) -> Vec<f64> {
    m.iter().flatten().copied().collect()
}

/// A Gamma-point stress run of `spin` with `functional` (empty = plain HF).
fn gamma(tag: &'static str, spin: Spin, functional: &'static str) -> Run<'static> {
    Run {
        kpoints: false,
        ..Run::new(tag, spin, functional, "stress")
    }
}

/// CLI == library bit for bit (dense-AFT J/K, no range-separated exchange)
/// and the SIBLING CLI run differs in the bits; returns the CLI sigma.
fn dense_anchor(r: &Run, sibling: &Run) -> Vec<f64> {
    let c = cli_stress(r);
    assert_stress_bit_equal(r.tag, &c, lib_gamma_stress_dense(r));
    let s = cli_stress(sibling);
    assert_ne!(
        bits(&c.1),
        bits(&s.1),
        "{}: a sibling ({} {}) must differ",
        r.tag,
        sibling.tag,
        sibling.functional
    );
    c.1
}

macro_rules! dense_route {
    ($name:ident, $tag:literal, $spin:expr, $f:literal, $sib:literal, $doc:literal) => {
        #[doc = $doc]
        #[test]
        fn $name() {
            dense_anchor(
                &gamma($tag, $spin, $f),
                &gamma(concat!($tag, "-sib"), $spin, $sib),
            );
        }
    };
}

// Plain Hartree-Fock (siblings = the PBE run of the same SCF family).
dense_route!(
    gamma_rhf_stress_equals_the_library,
    "g-rhf-s",
    Spin::Rks,
    "",
    "PBE",
    "RHF (H2)."
);
dense_route!(
    gamma_uhf_stress_equals_the_library,
    "g-uhf-s",
    Spin::Uks,
    "",
    "PBE",
    "UHF (H3 doublet)."
);
dense_route!(
    gamma_rohf_stress_equals_the_library,
    "g-rohf-s",
    Spin::Roks,
    "",
    "PBE",
    "ROHF (H3 doublet)."
);
// Kohn-Sham PBE (siblings = LDA).
dense_route!(
    gamma_rks_pbe_stress_equals_the_library,
    "g-rks-s",
    Spin::Rks,
    "PBE",
    "LDA",
    "RKS PBE (H2)."
);
dense_route!(
    gamma_uks_pbe_stress_equals_the_library,
    "g-uks-s",
    Spin::Uks,
    "PBE",
    "LDA",
    "UKS PBE (H3 doublet)."
);
dense_route!(
    gamma_roks_pbe_stress_equals_the_library,
    "g-roks-s",
    Spin::Roks,
    "PBE",
    "LDA",
    "ROKS PBE (H3 doublet)."
);
// Closed-shell SCAN through the routed 1x1x1 path (`gamma_rks_mgga_stress`);
// sibling = PBE (the native Gamma stress).
dense_route!(
    gamma_rks_scan_stress_equals_the_library,
    "g-scan-s",
    Spin::Rks,
    "SCAN",
    "PBE",
    "RKS SCAN (H2)."
);

/// RS-GDF J/K (`jk = "rsgdf"`, cc-pVDZ-RI): RHF and RKS PBE on the
/// `gamma_{rhf,rks}_stress_rsgdf` entries, CLI == library bit for bit.
#[test]
fn gamma_rsgdf_stress_equals_the_library() {
    for (tag, f) in [("g-rhf-gdf-s", ""), ("g-rks-gdf-s", "PBE")] {
        let r = Run {
            rsgdf: true,
            ..gamma(tag, Spin::Rks, f)
        };
        let c = cli_stress(&r);
        assert_stress_bit_equal(tag, &c, lib_gamma_stress_rsgdf(&r));
        // The same cell on dense AFT J/K is another tensor.
        let d = cli_stress(&gamma("g-gdf-sib", Spin::Rks, f));
        assert_ne!(bits(&c.1), bits(&d.1), "{tag}: dense sibling must differ");
    }
}

/// Range-separated hybrid HSE06 on the dense-AFT J/K through
/// `gamma_{rks,uks}_rsh_stress` on the SCF's kept exchange; the sibling is
/// CAM-B3LYP (the other validated hybrid), run under its own `sib` tag: the
/// harness keys a scratch input by process and tag, so the RKS and UKS
/// anchors must not share one.
fn hse06_anchor(tag: &'static str, sib: &'static str, spin: Spin) {
    let (_, sigma) = stress_anchor(&gamma(tag, spin, "HSE06"));
    let s = cli_stress(&gamma(sib, spin, CAM));
    assert_ne!(bits(&sigma), bits(&s.1), "{tag}: CAM-B3LYP must differ");
}

/// RKS HSE06 (H2).
#[test]
fn gamma_rks_hse06_stress_equals_the_library() {
    hse06_anchor("g-rks-hse-s", "g-rks-hse-s-sib", Spin::Rks);
}

/// RKS range-separated meta-GGA `HYB_MGGA_XC_LC_TMLYP` (H2, #731): the same
/// routed `gamma_rks_rsh_stress` with the tau terms of the 1x1x1 stress on the
/// SCF's kept exchange; the sibling is CAM-B3LYP (the GGA hybrid).
#[test]
fn gamma_rks_lc_tmlyp_stress_equals_the_library() {
    let (_, sigma) = stress_anchor(&gamma("g-rks-lctm-s", Spin::Rks, "HYB_MGGA_XC_LC_TMLYP"));
    let s = cli_stress(&gamma("g-rks-lctm-s-sib", Spin::Rks, CAM));
    assert_ne!(
        bits(&sigma),
        bits(&s.1),
        "g-rks-lctm-s: CAM-B3LYP must differ"
    );
}

/// UKS HSE06 (H3 doublet): two H3 SCF runs plus the library one, ~45 s.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_uks_hse06_stress_equals_the_library() {
    hse06_anchor("g-uks-hse-s", "g-uks-hse-s-sib", Spin::Uks);
}

/// ROKS HSE06 (H3 doublet, dense AFT): `gamma_roks_rsh_stress` on the SCF's
/// kept exchange, CLI == library bit for bit (#492).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_hse06_stress_equals_the_library() {
    hse06_anchor("g-roks-hse-s", "g-roks-hse-s-sib", Spin::Roks);
}

/// ROKS HSE06 on RS-GDF J/K (the exchange is the `k = 0` attenuated fit): the
/// CLI equals the library bit for bit and the dense-AFT run of the same cell
/// is another tensor. The plain ROKS stress on RS-GDF stays refused
/// (`gamma_stress_keeps_the_library_refusals`): only the routed range-separated
/// entry has an RS-GDF ROKS stress.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_hse06_rsgdf_stress_equals_the_library() {
    let r = Run {
        rsgdf: true,
        ..gamma("g-roks-hse-gdf-s", Spin::Roks, "HSE06")
    };
    let (_, sigma) = stress_anchor(&r);
    let d = cli_stress(&gamma("g-roks-hse-gdf-s-sib", Spin::Roks, "HSE06"));
    assert_ne!(bits(&sigma), bits(&d.1), "dense sibling must differ");
}

/// The routed Gamma range-separated-hybrid stress charges what stays resident
/// beside its workspace (issue #498 review): the kept exchange
/// (`GammaRshExchange::resident_bytes`) and the SCF's own J/K, which the
/// k-point stress ledger does not count. Each charge is pinned on its own, so
/// dropping either one fails a budget that only the other one rejects:
///
/// * workspace + SCF J/K + half the exchange: fits everything but the
///   exchange, so it fails ONLY if the exchange is charged;
/// * workspace + exchange + half the SCF J/K: fits everything but the SCF
///   J/K, so it fails ONLY if the retained J/K is charged;
/// * workspace + exchange + SCF J/K: the three together run, and the stress
///   equals the library's bit for bit (the charge changes no bit).
///
/// The workspace is measured exactly (one byte less is refused), so each
/// half-object margin clears it. The thresholds come from the
/// library's own ledger, not hard-coded bytes.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rsh_stress_charges_the_kept_exchange_and_the_scf_jk() {
    let base = Run {
        rsgdf: true,
        ..gamma("g-rsh-budget", Spin::Rks, "HSE06")
    };
    let m = rsh_stress_memory(&base);
    eprintln!("{m:?}");
    assert!(m.exchange > 1024, "the kept exchange must be a real cost");
    assert!(m.scf_jk > 1024, "the SCF's J/K must be a real cost");
    assert!(
        m.exchange / 2 > m.tol && m.scf_jk / 2 > m.tol,
        "the half-object margins must clear the bisection: {m:?}"
    );
    let under = |tag: &'static str, budget: usize| {
        let e = refused(&Run {
            budget_bytes: Some(budget),
            ..Run { tag, ..base }
        });
        eprintln!("{tag}: refused at {budget} B: {e}");
        // The ledger's typed error, and at a STRESS-stage quantity: the
        // exchange and SCF J/K builds run on the full plan budget and fit
        // these budgets (measured: both cases fail at the strain-residue
        // chunk of the stress, the first quantity the stress charges), so a
        // refusal that named a build-stage quantity would be a failure before
        // the stress started and must not satisfy this test.
        assert!(
            e.contains("ferric-pbc pair_ft_strain_residues chunk")
                && e.contains("byte budget left"),
            "{tag}: budget {budget} B must fail at the stress ledger's strain-residue stage: {e}"
        );
    };
    // Fits workspace + SCF J/K, not the exchange: the exchange charge.
    under(
        "g-rsh-budget-no-exchange",
        m.workspace + m.scf_jk + m.exchange / 2,
    );
    // Fits workspace + exchange, not the SCF J/K: the retained J/K charge.
    under(
        "g-rsh-budget-no-jk",
        m.workspace + m.exchange + m.scf_jk / 2,
    );
    // All three charged: the stress runs and is the library's.
    let all = m.workspace + m.exchange + m.scf_jk;
    let ok = cli_stress(&Run {
        budget_bytes: Some(all),
        ..Run {
            tag: "g-rsh-budget-all",
            ..base
        }
    });
    assert_stress_bit_equal("g-rsh-budget-all", &ok, lib_stress(&base));
}

/// What the library keeps refusing, by name, through the CLI (the gates are
/// the library's own; this pins the wording and that the key is named).
#[test]
fn gamma_stress_keeps_the_library_refusals() {
    let pre = "[cell] stress = true: ";
    // An unvalidated range-separated hybrid on ROKS: the validated-functional
    // gate (the Gamma ROKS HSE06 / CAM-B3LYP stress is wired, #492).
    let e = refused(&gamma("r-roks-wb97x", Spin::Roks, "HYB_GGA_XC_WB97X"));
    assert!(
        e.contains(pre) && e.contains("validated for HSE06 / CAM-B3LYP"),
        "{e}"
    );
    // Closed-shell Gamma TPSS on RS-GDF runs (SCAN / r2SCAN / TPSS,
    // `periodic_gamma_mgga_derivs.rs`); a raw component name is refused.
    let e = refused(&Run {
        rsgdf: true,
        ..gamma("r-rawtpss-gdf", Spin::Rks, "MGGA_X_TPSS")
    });
    assert!(e.contains("MGGA_X_TPSS"), "{e}");
    // Open-shell Gamma raw TPSS: unsupported (open-shell SCAN / r2SCAN / TPSS
    // run); the functional gate fires at plan time, before the stress key is read.
    for (tag, spin) in [("r-uks-rawtpss", Spin::Uks), ("r-roks-rawtpss", Spin::Roks)] {
        let e = refused(&gamma(tag, spin, "MGGA_X_TPSS"));
        assert!(e.contains("unsupported at the Gamma-point"), "{tag}: {e}");
    }
    // An unvalidated range-separated hybrid (wB97X) runs as an energy only.
    let e = refused(&gamma("r-wb97x", Spin::Rks, "HYB_GGA_XC_WB97X"));
    assert!(
        e.contains(pre) && e.contains("validated for HSE06 / CAM-B3LYP"),
        "{e}"
    );
}
