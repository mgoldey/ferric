//! VALIDATION tier: the analytic unrestricted RI-MP2 gradient
//! ([`ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_with`]) against
//! Richardson differences of PySCF's UHF + DF-UMP2 energy
//! (`scripts/validation/gen_u_rimp2_gradient_pyscf.py`).
//!
//! ```text
//! cargo test --release -p ferric-mp2 --test validation_u_rimp2_gradient_pyscf -- --ignored
//! ```
//!
//! PySCF has no DF-UMP2 gradient, so the reference is a finite difference of
//! its energy: an independent SCF, integral library, fit and correlation code.
//! Cases: OH and NH2 doublets and O2 triplet / cc-pVDZ, NH2 / def2-SVP, all on
//! a four-centre UHF with every electron correlated; and NH2 / cc-pVDZ on the
//! RI-JK reference that `optimize` uses, with the N 1s frozen.
//!
//! # The bar (per coordinate)
//!
//! `1e-2 · |D(2h) − D(h)| / 3 + 7.5e-8 + 1e-9 + 2e-7`: truncation of the
//! Richardson value, PySCF's energy noise, the two integral libraries, and
//! ferric's Z-vector residual, as derived in
//! `validation_u_att_rimp2_gradient_pyscf.rs` (same h and thresholds).
//!
//! Two controls: ferric's total energy at the reference geometry equals PySCF's
//! to `1e-8` Ha, so both codes are on the same UHF state; and the same
//! difference of PySCF's UHF energy alone misses ferric's gradient by more than
//! 1000 bars, so the correlation part is really being tested.

use std::path::{Path, PathBuf};

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::u_rimp2_gradient::total_u_rimp2_gradient_with;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::scf_jk::ScfJk;
use ferric_scf::warm_start::ScfWarmStart;
use ferric_testkit::reference::num;
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/u_rimp2_gradient_pyscf";
const MOL_DIR: &str = "testdata/molecules/validation";
const NOISE: f64 = 7.5e-8;
const CODES: f64 = 1e-9;
const ANALYTIC: f64 = 2e-7;
const STATE_BAR: f64 = 1e-8;

fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("testdata").is_dir() && p.join("crates").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&Path> = Some(cwd.as_path());
        while let Some(p) = here {
            if looks_like_root(p) {
                return p.to_path_buf();
            }
            here = p.parent();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("ferric-mp2 manifest dir should be <root>/crates/ferric-mp2")
        .to_path_buf()
}

fn reference(file: &str) -> Value {
    let path = workspace_root().join(ROW_DIR).join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing validation reference {} ({e}); regenerate with \
             scripts/validation/gen_u_rimp2_gradient_pyscf.py",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: bad JSON: {e}", path.display()))
}

fn check(file: &str) {
    let r = reference(file);
    let text = |key: &str| r[key].as_str().unwrap();
    let xyz = workspace_root().join(MOL_DIR).join(text("xyz"));
    let mult = r["multiplicity"].as_u64().unwrap() as usize;
    let mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), 0, mult)
        .unwrap_or_else(|e| panic!("{}: {e:?}", xyz.display()));
    let jk = match r["jk_aux"].as_str() {
        Some(fit) => ScfJk::rijk(ferric_scf::FitBasis::bundled(fit).unwrap()),
        None => ScfJk::exact(),
    };
    let config = RiMp2Config {
        frozen_core: r["frozen_core"].as_u64().unwrap() as usize,
        ..Default::default()
    };
    let (e, g) = total_u_rimp2_gradient_with(
        &mol,
        &basis::bundled(text("basis")).unwrap(),
        &basis::bundled(text("aux")).unwrap(),
        Operator::coulomb(),
        &config,
        None,
        &jk,
        &mut ScfWarmStart::new(false),
        RhfConfig::default()
            .with_density_conv(1e-12)
            .with_energy_conv(1e-13)
            .with_max_iter(300),
    )
    .unwrap();
    let e_ref = num(&r, "/energy_total");
    eprintln!(
        "{file}: E ferric {e:.12} PySCF {e_ref:.12} diff {:.3e}",
        e - e_ref
    );
    assert!(
        (e - e_ref).abs() < STATE_BAR,
        "{file}: energy {e:.12} vs {e_ref:.12}"
    );
    let (mut worst, mut control) = (0.0f64, 0.0f64);
    for row in r["fd"].as_array().unwrap() {
        let atom = row["atom"].as_u64().unwrap() as usize;
        let c = row["coord"].as_u64().unwrap() as usize;
        let rich = num(row, "/richardson");
        let bar =
            1e-2 * (num(row, "/d_2h") - num(row, "/d_h")).abs() / 3.0 + NOISE + CODES + ANALYTIC;
        let err = (g[(atom, c)] - rich).abs();
        eprintln!(
            "{file} atom {atom} coord {c}: ferric {:+.10e} PySCF R {rich:+.10e} |diff| \
             {err:.3e} bar {bar:.3e}",
            g[(atom, c)]
        );
        assert!(
            err < bar,
            "{file} atom {atom} coord {c}: |g - R| = {err:.3e} >= bar {bar:.3e}"
        );
        worst = worst.max(err);
        control = control.max((g[(atom, c)] - num(row, "/richardson_uhf")).abs() / bar);
    }
    assert!(
        control > 1e3,
        "{file}: the UHF gradient alone is within {control:.1} bars, so this case tests nothing"
    );
    eprintln!("{file}: worst |g - R| = {worst:.3e}; UHF-only control misses by {control:.0} bars");
}

#[test]
#[ignore = "validation: open-shell RI-MP2 gradient vs PySCF"]
fn u_rimp2_gradient_oh_vs_pyscf_fd() {
    check("oh_cc-pvdz.json");
}

#[test]
#[ignore = "validation: open-shell RI-MP2 gradient vs PySCF"]
fn u_rimp2_gradient_nh2_vs_pyscf_fd() {
    check("nh2_cc-pvdz.json");
}

#[test]
#[ignore = "validation: open-shell RI-MP2 gradient vs PySCF"]
fn u_rimp2_gradient_o2_vs_pyscf_fd() {
    check("o2_cc-pvdz.json");
}

#[test]
#[ignore = "validation: open-shell RI-MP2 gradient vs PySCF"]
fn u_rimp2_gradient_nh2_def2_svp_vs_pyscf_fd() {
    check("nh2_svp_def2-svp.json");
}

#[test]
#[ignore = "validation: open-shell RI-MP2 gradient vs PySCF"]
fn u_rimp2_gradient_nh2_rijk_frozen_core_vs_pyscf_fd() {
    check("nh2_rijk_fc1_cc-pvdz.json");
}
