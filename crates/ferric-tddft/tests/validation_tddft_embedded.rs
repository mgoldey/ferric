//! `run_tddft` on a reference SCF embedded in fixed point and Gaussian-smeared
//! charges, against PySCF `qmmm.mm_charge`.
//!
//! References: `testdata/reference/validation/tddft_embedded/<mol>_6-31g.json`,
//! from `scripts/validation/gen_tddft_embedded_refs.py`. The PySCF cases are
//! `#[ignore]`d:
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-tddft --test validation_tddft_embedded \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//!
//! # What is under test
//!
//! Fixed classical charges are a one-electron operator. ferric folds them into
//! the reference SCF's core Hamiltonian (`RhfConfig::external_potential`); the
//! response kernel has no h_core term, so `run_tddft` itself is unchanged and
//! the charges reach the roots through the orbitals and orbital energies. The
//! reference is the same chain in PySCF: `mm_charge` around the reference SCF,
//! then the unchanged `get_ab`. A charge term missing from ferric's SCF, or
//! added to its response, fails it.
//!
//! # What is matched, and so what the bar is
//!
//! Everything `validation_tddft_rsh.rs` (closed shell) and
//! `validation_tddft_open_shell.rs` (UHF/UKS) match: bundled basis JSON,
//! RI-J/K def2-universal-jkfit reference SCF with J in f64, the RSH exchange
//! fitted as c_sr K[erfc] + c_lr K[erf] (J fitted on every route, as ferric
//! fits it on main; see the generator), the
//! response integrals by ferric's Coulomb- and erf-metric RI over cc-pvdz-ri,
//! and the flat (75, 110) grid on both sides. The charges add no grid points on
//! either side. What is left is SCF convergence, as there: the bar is
//! `TOL_EV = 2e-5` eV, and each case prints its measured maximum.
//!
//! Fields (Bohr, stored in the reference): `tip3p_1`, one TIP3P water
//! H-bonded to the most electronegative atom; `shell_32w`, 32 TIP3P waters
//! (96 charges) in a shell; `smeared_1`, the `tip3p_1` charges as Gaussians of
//! width 1 Bohr. Molecules: water, formaldehyde and 4-hydroxybenzaldehyde
//! (the phenol half of the HBI chromophore) on RHF/RKS, singlets and
//! triplets; NH2 on UHF/UKS. Functionals: HF, PBE, B3LYP, CAM-B3LYP.
//!
//! # Teeth
//!
//! * Negative controls stored per field (TDA singlets; open shell TDA): the
//!   charges dropped from the reference SCF (`vacuum`), every charge negated
//!   (`sign_flipped`), and the Bohr coordinates read as Angstrom
//!   (`units_confused`). Each must sit `NEG_CONTROL_FACTOR` bars from the
//!   reference, and ferric too.
//! * The reference SCF energy, which carries the charge-nuclear term, must
//!   match PySCF's to `SCF_TOL`.
//! * Exactness anchor (`external_charges_exactness.rs`, every commit): no
//!   external potential, an empty one and one of zero charges give
//!   bit-identical roots.
//!
//! Mutations (applied and reverted, 2026-11-26), each failing `water_pbe` on
//! the excitation-energy assertion: the charges dropped from the SCF core
//! Hamiltonian (`ferric-scf/src/driver.rs::prepare` passing `None` to
//! `reference_hcore`) by 0.197 eV (shell_32w, dense singlet TDA); every point
//! charge negated in `ferric-integrals/src/oneelectron.rs::nuclear_with_external`
//! by 0.384 eV (shell_32w); the smeared-charge term skipped in
//! `hcore_with_external` by 0.420 eV (smeared_1). The bar is 2e-5 eV.

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge, SmearedCharge};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tddft::{run_tddft, ResponseSpin, TddftConfig, TddftMethod, TddftResult, TddftSolver};
use serde_json::Value;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
/// Excitation-energy bar; derived in the module docs.
const TOL_EV: f64 = 2e-5;
const TOL_HA: f64 = TOL_EV / HARTREE_TO_EV;
/// Reference SCF energy agreement (Ha), as `validation_tddft_open_shell.rs`.
const SCF_TOL: f64 = 1e-6;
/// How many of the lowest roots are compared.
const N_CHECK: usize = 5;
const ISOLATED_GAP_EV: f64 = 1e-2;
const OSC_ABS: f64 = 1e-4;
const OSC_REL: f64 = 1e-3;
/// A negative control must sit at least this many bars from the reference.
const NEG_CONTROL_FACTOR: f64 = 100.0;
const SCF_JK_AUX: &str = "def2-universal-jkfit";
const BASIS: &str = "6-31g";
const SOLVERS: [TddftSolver; 2] = [TddftSolver::Dense, TddftSolver::Davidson];
const DAVIDSON: &[TddftSolver] = &[TddftSolver::Davidson];
const CONTROLS: [&str; 3] = ["vacuum", "sign_flipped", "units_confused"];

fn flat_grid() -> AtomicGridConfig {
    AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    }
}

fn load_ref(mol: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_embedded/{mol}_{BASIS}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing reference {path}: {e}\n  generate it with `OPENBLAS_NUM_THREADS=1 uv run \
             --no-sync python scripts/validation/gen_tddft_embedded_refs.py`"
        )
    });
    serde_json::from_str(&txt).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("expected an array, got {v}"))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The stored field as ferric's `ExternalPotential` (Bohr): point charges, or
/// smeared charges when the field has a width.
fn external_potential(field: &Value) -> ExternalPotential {
    let charges: Vec<[f64; 4]> = field["charges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let v = f64s(c);
            [v[0], v[1], v[2], v[3]]
        })
        .collect();
    let mut ext = ExternalPotential::default();
    match field["width_bohr"].as_f64() {
        None => {
            ext.point_charges = charges
                .iter()
                .map(|&[q, x, y, z]| PointCharge { q, x, y, z })
                .collect();
        }
        Some(width) => {
            ext.smeared_charges = charges
                .iter()
                .map(|&[q, x, y, z]| SmearedCharge { q, x, y, z, width })
                .collect();
        }
    }
    ext
}

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

/// The reference SCF of the vacuum validation tests (RHF/RKS, or UHF/UKS for
/// multiplicity > 1) with `ext` in its core Hamiltonian.
fn setup(refj: &Value, xc: Option<&str>, ext: Option<ExternalPotential>) -> Setup {
    let xyz = format!(
        "{}/../../{}",
        env!("CARGO_MANIFEST_DIR"),
        refj["xyz"].as_str().unwrap()
    );
    let mult = refj["multiplicity"].as_u64().unwrap() as usize;
    let mol = Molecule::load_xyz_with_charge(&xyz, 0, mult).unwrap();
    assert_eq!(refj["basis"].as_str().unwrap(), BASIS);
    assert_eq!(refj["scf_jk_aux"].as_str().unwrap(), SCF_JK_AUX);
    let aux_name = refj["response_aux"].as_str().unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(BASIS).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(flat_grid())
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-8)
        .with_max_iter(300)
        .with_external_potential(ext);
    cfg.xc = xc.map(str::to_string);
    let ctx = ParallelContext::default();
    let scf = if mult > 1 {
        solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
    }
    .unwrap();
    assert!(scf.converged, "{xc:?}: reference SCF did not converge");
    Setup {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn run(
    s: &Setup,
    xc: Option<&str>,
    method: TddftMethod,
    spin: ResponseSpin,
    solver: TddftSolver,
) -> Result<TddftResult, ferric_core::error::FerricError> {
    let cfg = TddftConfig {
        n_roots: N_CHECK,
        method,
        grid: Some(flat_grid()),
        xc: xc.map(str::to_string),
        solver,
        spin,
        ..Default::default()
    };
    run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &cfg)
}

fn ev(r: &TddftResult) -> Vec<f64> {
    r.excitation_energies
        .iter()
        .map(|w| w * HARTREE_TO_EV)
        .collect()
}

fn max_dev(a: &[f64], b: &[f64], n: usize) -> f64 {
    (0..n).map(|k| (a[k] - b[k]).abs()).fold(0.0_f64, f64::max)
}

/// Whether root `k` of `w` (eV) is at least `ISOLATED_GAP_EV` from both
/// neighbours, and its smaller gap (Ha).
fn isolated(w: &[f64], k: usize) -> Option<f64> {
    let below = if k == 0 {
        f64::INFINITY
    } else {
        w[k] - w[k - 1]
    };
    let above = if k + 1 >= w.len() {
        f64::INFINITY
    } else {
        w[k + 1] - w[k]
    };
    (below > ISOLATED_GAP_EV && above > ISOLATED_GAP_EV).then_some(below.min(above) / HARTREE_TO_EV)
}

/// Compare the lowest `N_CHECK` roots; returns max |dΩ| (eV). Oscillator
/// strengths (and `<S^2>` on an unrestricted reference) are compared on
/// isolated roots, `<S^2>` to `8 TOL_HA / gap` as in
/// `validation_tddft_open_shell.rs`.
fn compare(label: &str, r: &TddftResult, refm: &Value, triplet: bool) -> f64 {
    let w_ref = f64s(&refm["omega_ev"]);
    let f_ref = f64s(&refm["osc"]);
    let s2_ref = refm.get("s2").map(f64s);
    let n = N_CHECK.min(w_ref.len());
    assert!(r.excitation_energies.len() >= n, "{label}: too few roots");
    let w = ev(r);
    let dev = max_dev(&w, &w_ref, n);
    println!("  {label}: ferric {:?}", &w[..n]);
    println!("  {label}: pyscf  {:?}", &w_ref[..n]);
    println!("  {label}: max |dOmega| = {dev:.3e} eV");
    assert!(
        dev < TOL_EV,
        "{label}: max |dOmega| {dev:.3e} eV exceeds the {TOL_EV:.0e} eV bar"
    );
    if triplet {
        assert!(
            r.oscillator_strengths.iter().all(|&f| f == 0.0),
            "{label}: a triplet has no transition dipole, f must be exactly 0"
        );
    }
    for k in 0..n {
        let Some(gap) = isolated(&w_ref, k) else {
            continue;
        };
        if !triplet {
            let df = (r.oscillator_strengths[k] - f_ref[k]).abs();
            assert!(
                df < OSC_ABS + OSC_REL * f_ref[k].abs(),
                "{label} state {k}: f {} vs PySCF {} (|df| {df:.2e})",
                r.oscillator_strengths[k],
                f_ref[k]
            );
        }
        if let Some(s2_ref) = s2_ref.as_ref() {
            let d = (r.s2[k] - s2_ref[k]).abs();
            let bar = 8.0 * TOL_HA / gap;
            assert!(
                d <= bar,
                "{label} state {k}: <S2> {} vs PySCF {} (|d| {d:.2e}, bar {bar:.2e})",
                r.s2[k],
                s2_ref[k]
            );
        }
    }
    dev
}

/// Each stored control must sit far from the reference roots, and so must
/// ferric's.
fn negative_controls(label: &str, tda: &TddftResult, truth: &Value, controls: &Value) {
    let truth = f64s(&truth["omega_ev"]);
    for key in CONTROLS {
        let ctrl = f64s(&controls[key]["omega_ev"]);
        let n = N_CHECK.min(ctrl.len());
        let ref_gap = max_dev(&truth, &ctrl, n);
        let fer_gap = max_dev(&ev(tda), &ctrl, n);
        println!("  {label} {key}: reference {ref_gap:.4} eV, ferric {fer_gap:.4} eV away");
        assert!(
            ref_gap > NEG_CONTROL_FACTOR * TOL_EV,
            "{label}: control {key} moves the roots by only {ref_gap:.2e} eV, too little \
             to detect"
        );
        assert!(
            fer_gap > NEG_CONTROL_FACTOR * TOL_EV,
            "{label}: ferric sits within {fer_gap:.2e} eV of control {key}"
        );
    }
}

fn check_coefficients(label: &str, case: &Value, r: &TddftResult) {
    for (name, ours) in [("c_sr", r.c_hf), ("c_lr", r.c_lr), ("omega", r.omega)] {
        let theirs = case[name].as_f64().unwrap();
        assert!(
            (ours - theirs).abs() < 1e-12,
            "{label}: {name} {ours} vs PySCF {theirs}"
        );
    }
}

/// Casida against the reference record, or the refusal of an unstable one.
fn compare_casida(
    label: &str,
    cas: Result<TddftResult, ferric_core::error::FerricError>,
    rec: &Value,
    triplet: bool,
) -> f64 {
    if rec["unstable"].as_bool().unwrap() {
        let w2 = rec["omega2_min"].as_f64().unwrap();
        let err = cas.expect_err("an unstable Casida problem must be refused");
        println!("  {label} Casida: reference Omega^2_min {w2:.3e}; ferric refuses: {err}");
        0.0
    } else {
        compare(&format!("{label} Casida"), &cas.unwrap(), rec, triplet)
    }
}

fn check_case(mol: &str, key: &str, xc: Option<&str>, solvers: &[TddftSolver]) {
    let refj = load_ref(mol);
    let case = &refj["cases"][key];
    assert!(case.is_object(), "{mol}: reference has no case {key}");
    let unrestricted = refj["multiplicity"].as_u64().unwrap() > 1;
    let mut worst = 0.0_f64;
    for (fkey, frec) in case["fields"].as_object().unwrap() {
        let field = &refj["fields"][fkey];
        let s = setup(&refj, xc, Some(external_potential(field)));
        for &solver in solvers {
            let base = format!("{mol}/{BASIS}/{key}/{fkey} [{}]", solver.name());
            if unrestricted {
                println!("== {base} ==");
                let tda = run(&s, xc, TddftMethod::Tda, ResponseSpin::Singlet, solver).unwrap();
                assert_eq!(tda.reference, ferric_scf::Spin::Unrestricted);
                check_coefficients(&base, case, &tda);
                let s2_0 = frec["s2_reference"].as_f64().unwrap();
                assert!(
                    (tda.s2_reference - s2_0).abs() < 1e-6,
                    "{base}: <S2>_0 {} vs PySCF {s2_0}",
                    tda.s2_reference
                );
                worst = worst.max(compare(&format!("{base} TDA"), &tda, &frec["tda"], false));
                negative_controls(&base, &tda, &frec["tda"], &frec["controls"]);
                let cas = run(&s, xc, TddftMethod::Casida, ResponseSpin::Singlet, solver);
                worst = worst.max(compare_casida(&base, cas, &frec["casida"], false));
                continue;
            }
            for spin in [ResponseSpin::Singlet, ResponseSpin::Triplet] {
                let label = format!("{base} {}", spin.name());
                println!("== {label} ==");
                let rec = &frec[spin.name()];
                let triplet = spin == ResponseSpin::Triplet;
                let tda = run(&s, xc, TddftMethod::Tda, spin, solver).unwrap();
                assert_eq!(tda.spin, Some(spin));
                check_coefficients(&label, case, &tda);
                worst = worst.max(compare(&format!("{label} TDA"), &tda, &rec["tda"], triplet));
                if !triplet {
                    negative_controls(&label, &tda, &rec["tda"], &frec["controls"]);
                }
                let cas = run(&s, xc, TddftMethod::Casida, spin, solver);
                worst = worst.max(compare_casida(&label, cas, &rec["casida"], triplet));
            }
        }
        // After the roots, so a mutation that moves both reports the roots.
        let e_ref = frec["e_scf"].as_f64().unwrap();
        let de = (s.scf.energy - e_ref).abs();
        println!(
            "{mol}/{key}/{fkey}: E_SCF ferric {:.10} PySCF {e_ref:.10} (|d| {de:.1e})",
            s.scf.energy
        );
        assert!(
            de < SCF_TOL,
            "{mol}/{key}/{fkey}: reference SCF energy differs by {de:e} Ha"
        );
    }
    println!("\n{mol}/{BASIS}/{key}: worst |dOmega| = {worst:.3e} eV (bar {TOL_EV:.0e})");
}

macro_rules! case {
    ($name:ident, $mol:literal, $key:literal, $xc:expr) => {
        case!($name, $mol, $key, $xc, &SOLVERS);
    };
    ($name:ident, $mol:literal, $key:literal, $xc:expr, $solvers:expr) => {
        #[test]
        #[ignore = "validation: embedded TDDFT vs PySCF mm_charge"]
        fn $name() {
            check_case($mol, $key, $xc, $solvers);
        }
    };
}

const CAM: Option<&str> = Some("HYB_GGA_XC_CAM_B3LYP");

case!(water_hf, "water", "HF", None);
case!(water_pbe, "water", "PBE", Some("PBE"));
case!(water_b3lyp, "water", "B3LYP", Some("B3LYP"));
case!(water_cam_b3lyp, "water", "HYB_GGA_XC_CAM_B3LYP", CAM);

case!(formaldehyde_hf, "formaldehyde", "HF", None);
case!(formaldehyde_pbe, "formaldehyde", "PBE", Some("PBE"));
case!(formaldehyde_b3lyp, "formaldehyde", "B3LYP", Some("B3LYP"));
case!(
    formaldehyde_cam_b3lyp,
    "formaldehyde",
    "HYB_GGA_XC_CAM_B3LYP",
    CAM
);

// 4-hydroxybenzaldehyde: Davidson only (dim 1856; the dense f_xc block costs
// one kernel application per column), as benzene in validation_tddft_rsh.rs.
case!(hba_hf, "hba", "HF", None, DAVIDSON);
case!(hba_b3lyp, "hba", "B3LYP", Some("B3LYP"), DAVIDSON);
case!(hba_cam_b3lyp, "hba", "HYB_GGA_XC_CAM_B3LYP", CAM, DAVIDSON);

case!(nh2_hf, "nh2", "HF", None);
case!(nh2_pbe, "nh2", "PBE", Some("PBE"));
case!(nh2_b3lyp, "nh2", "B3LYP", Some("B3LYP"));
case!(nh2_cam_b3lyp, "nh2", "HYB_GGA_XC_CAM_B3LYP", CAM);
