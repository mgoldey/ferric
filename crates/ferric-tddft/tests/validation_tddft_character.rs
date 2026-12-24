//! State character of `run_tddft` roots against PySCF: transition dipole
//! vectors (`td.transition_dipole()`, sign-insensitive) and the dominant
//! `i → a` pairs (`X_ia² − Y_ia²`), TDA and Casida, RHF/RKS (formaldehyde)
//! and UHF/UKS (NH2) / 6-31G, HF, B3LYP, CAM-B3LYP, dense and Davidson.
//!
//! References: `testdata/reference/validation/tddft_character/`, from
//! `scripts/validation/gen_tddft_character_refs.py` (the vacuum reference SCF
//! and RI-matched dense A, B of `validation_tddft_embedded.rs`, amplitudes
//! handed to PySCF's own TD object). `#[ignore]`d:
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-tddft --test validation_tddft_character \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Bars: roots 2e-5 eV (as the embedded test). On roots at least 10 meV from
//! their neighbours, each dipole component to `1e-4 + 1e-3 |μ|` a.u. up to
//! the root's sign, the leading pair's `(spin, i, a)` exactly and its weight
//! to 1e-4. Every root's weights sum to 1 to 1e-8 (TDA and Casida).
//!
//! Mutation checks (applied and reverted, 2026-11-27): the RHF `√2` dropped
//! from the transition dipole, and `X = (X+Y)` used for the Casida weights
//! (dropping `X−Y`), each fail `formaldehyde_b3lyp`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tddft::{run_tddft, PairSpin, TddftConfig, TddftMethod, TddftResult, TddftSolver};
use serde_json::Value;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const TOL_EV: f64 = 2e-5;
const ISOLATED_GAP_EV: f64 = 1e-2;
const N: usize = 5;

fn flat_grid() -> AtomicGridConfig {
    AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    }
}

fn load_ref(mol: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_character/{mol}_6-31g.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference")).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn check_case(mol: &str, key: &str, xc: Option<&str>) {
    let refj = load_ref(mol);
    let xyz = format!(
        "{}/../../{}",
        env!("CARGO_MANIFEST_DIR"),
        refj["xyz"].as_str().unwrap()
    );
    let mult = refj["multiplicity"].as_u64().unwrap() as usize;
    let m = Molecule::load_xyz_with_charge(&xyz, 0, mult).unwrap();
    let obs = PreparedBasis::new(&m, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&m, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(flat_grid())
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-8)
        .with_max_iter(300);
    cfg.xc = xc.map(str::to_string);
    let ctx = ParallelContext::default();
    let scf = if mult > 1 {
        solve_uhf(&ctx, &m, &obs, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &m, &obs, op, &bounds, &cfg)
    }
    .unwrap();
    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        let mkey = if method == TddftMethod::Tda {
            "tda"
        } else {
            "casida"
        };
        let rec = &refj["cases"][key][mkey];
        for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
            let tcfg = TddftConfig {
                n_roots: N,
                method,
                grid: Some(flat_grid()),
                xc: xc.map(str::to_string),
                solver,
                ..Default::default()
            };
            let r = run_tddft(&m, &obs, &dfbs, &scf, &tcfg).unwrap();
            compare(&format!("{mol}/{key}/{mkey}/{}", solver.name()), &r, rec);
        }
    }
}

fn compare(label: &str, r: &TddftResult, rec: &Value) {
    let w_ref = f64s(&rec["omega_ev"]);
    let mut worst_mu = 0.0_f64;
    for k in 0..N {
        let w = r.excitation_energies[k] * HARTREE_TO_EV;
        assert!(
            (w - w_ref[k]).abs() < TOL_EV,
            "{label} root {k}: {w} vs {}",
            w_ref[k]
        );
        let sum: f64 = r.amplitudes.weights(k).iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-8,
            "{label} root {k}: weights sum to {sum}"
        );
        let below = if k == 0 {
            f64::INFINITY
        } else {
            w_ref[k] - w_ref[k - 1]
        };
        let above = w_ref.get(k + 1).map_or(f64::INFINITY, |a| a - w_ref[k]);
        if below.min(above) < ISOLATED_GAP_EV {
            continue;
        }
        let mu_ref = f64s(&rec["transition_dipole"][k]);
        let mu = r.transition_dipoles[k];
        let norm = mu_ref.iter().map(|x| x * x).sum::<f64>().sqrt();
        let dev = |s: f64| {
            (0..3)
                .map(|c| (s * mu[c] - mu_ref[c]).abs())
                .fold(0.0, f64::max)
        };
        let d = dev(1.0).min(dev(-1.0));
        worst_mu = worst_mu.max(d);
        assert!(
            d < 1e-4 + 1e-3 * norm,
            "{label} root {k}: <0|r|n> {mu:?} vs PySCF {mu_ref:?} (up to sign; |d| {d:.2e})"
        );
        let pref = &rec["dominant_pairs"][k];
        let got = r.amplitudes.dominant_pairs(k, 3, 0.1);
        let lead = &pref[0];
        let spin = lead[0].as_str().map(|s| {
            if s == "alpha" {
                PairSpin::Alpha
            } else {
                PairSpin::Beta
            }
        });
        assert_eq!(
            (got[0].spin, got[0].occ, got[0].vir),
            (
                spin,
                lead[1].as_u64().unwrap() as usize,
                lead[2].as_u64().unwrap() as usize
            ),
            "{label} root {k}: leading pair"
        );
        let dw = (got[0].weight - lead[3].as_f64().unwrap()).abs();
        assert!(dw < 1e-4, "{label} root {k}: leading weight off by {dw:e}");
    }
    println!("{label}: roots, weights and dipoles match; worst dipole |d| {worst_mu:.2e} a.u.");
}

macro_rules! case {
    ($name:ident, $mol:literal, $key:literal, $xc:expr) => {
        #[test]
        #[ignore = "validation: TDDFT state character vs PySCF"]
        fn $name() {
            check_case($mol, $key, $xc);
        }
    };
}

case!(formaldehyde_hf, "formaldehyde", "HF", None);
case!(formaldehyde_b3lyp, "formaldehyde", "B3LYP", Some("B3LYP"));
case!(
    formaldehyde_cam_b3lyp,
    "formaldehyde",
    "HYB_GGA_XC_CAM_B3LYP",
    Some("HYB_GGA_XC_CAM_B3LYP")
);
case!(nh2_hf, "nh2", "HF", None);
case!(nh2_b3lyp, "nh2", "B3LYP", Some("B3LYP"));
case!(
    nh2_cam_b3lyp,
    "nh2",
    "HYB_GGA_XC_CAM_B3LYP",
    Some("HYB_GGA_XC_CAM_B3LYP")
);
