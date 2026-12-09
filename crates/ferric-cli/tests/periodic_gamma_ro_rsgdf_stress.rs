//! Issue #492: the Gamma-point STRESS of plain ROHF and of non-range-separated,
//! non-meta-GGA ROKS (LDA / GGA / global hybrid) on the RS-GDF J/K, through
//! `[cell] stress = true` without `kmesh`. It used to be refused by
//! `ferric_pbc::stress::RO_RSGDF_STRESS_MSG`; it is now the routed 1x1x1
//! k-point stress on the SCF's own fit
//! (`gamma_mgga::gamma_{rohf,roks}_stress_jk` handed `GammaMggaJk::RsGdf`).
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy and 3x3
//! stress of the run log's `run_end` equal the library entry restated field by
//! field (`crate::periodic::gamma_derivs`: the Gamma SCF on
//! `RsGdf::build_for_gradient`, the routed entry on the SCF's aux and config,
//! the resident-charged budget). Each anchor also asserts a SIBLING CLI run
//! differs in the bits (the same SCF on the dense-AFT J, whose stress is the
//! native entry), so a mis-route cannot pass by comparing a number with itself.
//! The harness is `open_rsh_cli/mod.rs`; the physics (Gamma == 1x1x1, FD of the
//! Gamma energy under strain, the Fock guard, the exact budget charge) is
//! `crates/ferric-pbc/tests/pbc_gamma_ro_rsgdf_stress.rs`.

mod open_rsh_cli;
use open_rsh_cli::*;

use ferric_pbc::gamma_mgga::{
    gamma_rohf_stress_jk, gamma_roks_stress_jk, GammaMggaDerivConfig, GammaMggaJk,
};
use ferric_pbc::rohf::{GammaRohfConfig, GammaRoksConfig};
use ferric_pbc::{periodic_hcore, ExxDiv, GammaUhfIntegrals, KRsGdfConfig, RsGdf, RsGdfConfig};

/// Library Gamma ROHF / ROKS `(E, sigma row-major)` on the RS-GDF J, restating
/// `crate::periodic::gamma_derivs`.
fn lib_ro_rsgdf_stress(r: &Run) -> (f64, Vec<f64>) {
    assert!(r.rsgdf && !r.kpoints && r.spin == Spin::Roks);
    let (cell, prep) = cell_at(r, None);
    let hcfg = hcore_cfg(true);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let aux = aux_of(&cell, true).unwrap();
    let cfg = RsGdfConfig {
        exxdiv: ExxDiv::Ewald,
        ..rsgdf_cfg(true)
    };
    let fit = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &cfg).unwrap();
    let ints = GammaUhfIntegrals::RsGdf(&fit);
    let budget = Some(ferric_pbc::budget::derivative_budget(
        None,
        fit.resident_bytes(),
    ));
    let m = GammaMggaDerivConfig::for_binding(sizing(true).max_eri_bytes, budget);
    let mjk = GammaMggaJk::RsGdf {
        aux: &aux,
        cfg: KRsGdfConfig {
            gdf: RsGdfConfig {
                budget_bytes: budget,
                ..cfg
            },
            ..Default::default()
        },
    };
    let (x, staged) = (ExxDiv::Ewald, ferric_pbc::EwaldStart::Staged);
    if r.functional.is_empty() {
        let c = GammaRohfConfig {
            exxdiv: x,
            ewald_start: staged,
            scf: gamma_scf(),
            initial_mos: None,
            solver: Default::default(),
        };
        let s = ferric_pbc::gamma_rohf(&cell, &prep, &hc, ints, &c).expect("scf");
        let st = gamma_rohf_stress_jk(&cell, &prep, &hcfg, &s.scf, x, mjk, &m).expect("stress");
        (s.scf.energy, st.sigma.iter().flatten().copied().collect())
    } else {
        let mut c = GammaRoksConfig::new(r.functional);
        (c.grid, c.exxdiv, c.ewald_start) = (grid(), x, staged);
        c.scf = gamma_scf()
            .with_level_shift(c.scf.level_shift)
            .with_max_iter(c.scf.max_iter);
        let s = ferric_pbc::gamma_roks(&cell, &prep, &hc, ints, &c).expect("scf");
        let st = gamma_roks_stress_jk(&cell, &prep, &hcfg, &s.scf, &c, mjk, &m).expect("stress");
        (s.scf.energy, st.sigma.iter().flatten().copied().collect())
    }
}

fn run(tag: &'static str, f: &'static str, rsgdf: bool) -> Run<'static> {
    Run {
        kpoints: false,
        rsgdf,
        ..Run::new(tag, Spin::Roks, f, "stress")
    }
}

fn anchor(tag: &'static str, f: &'static str) {
    let r = run(tag, f, true);
    let c = cli_stress(&r);
    eprintln!("{tag}: CLI E {:?} sigma {:?}", c.0, c.1);
    assert_stress_bit_equal(tag, &c, lib_ro_rsgdf_stress(&r));
    // Sibling: the same SCF on the dense-AFT J/K (the native stress entry).
    let d = cli_stress(&run(
        Box::leak(format!("{tag}-dense").into_boxed_str()),
        f,
        false,
    ));
    assert_ne!(
        bits(&c.1),
        bits(&d.1),
        "{tag}: the dense-J sibling must differ"
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_rohf_rsgdf_stress_equals_the_library_bit_for_bit() {
    anchor("g-rohf-gdf-s", "");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_pbe_rsgdf_stress_equals_the_library_bit_for_bit() {
    anchor("g-roks-pbe-gdf-s", "PBE");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn gamma_roks_pbe0_rsgdf_stress_equals_the_library_bit_for_bit() {
    anchor("g-roks-pbe0-gdf-s", "PBE0");
}
