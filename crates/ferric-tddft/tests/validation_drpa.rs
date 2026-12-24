//! Validation row V-DRPA: the Hartree-kernel (direct RPA / TD-Hartree)
//! response of `run_tddft` (`TddftConfig::kernel = ResponseKernel::Hartree`)
//! against PySCF.
//!
//! References: `testdata/reference/validation/tddft_drpa/<mol>_<basis>.json`
//! from `scripts/validation/gen_drpa_refs.py`. Each reference is built TWO
//! ways that must agree before it is written: PySCF's own
//! `tdscf.rhf.get_ab` on an RKS object with a zero functional (`0*LDA_X`: no
//! exchange, no f_xc) carrying the converged orbitals, and a direct
//! `2(ia|jb)` construction. Both use the Coulomb-metric RI ferric uses, so
//! the comparison carries no RI residual. The kernels are
//!
//! ```text
//! A = δ δ (ε_a − ε_i) + 2 (ia|jb),   B = 2 (ia|jb)
//! ```
//!
//! on an HF reference and on a PBE reference (KS orbitals and orbital
//! energies; no f_xc).
//!
//! Teeth: (a) the dense and the Davidson solvers both match PySCF to 1e-3 eV;
//! (b) the full-kernel CIS roots (stored for HF) differ from the Hartree ones
//! by far more than the bar, so exchange cannot be silently left in; (c) full
//! Casida lies below TDA, so B cannot be silently zero; (d) the refusals.
//!
//! What this does NOT validate: unrestricted references, triplets and PCM
//! (all refused), and anything beyond water and formaldehyde / 6-31G.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-tddft --test validation_drpa \
//!     -- --ignored --nocapture --test-threads=1
//! ```

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tddft::{
    run_tddft, ResponseKernel, ResponseSpin, TddftConfig, TddftMethod, TddftResult, TddftSolver,
};
use serde_json::Value;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const TOL_EV: f64 = 1e-3;
const N_CHECK: usize = 5;
const SCF_JK_AUX: &str = "def2-universal-jkfit";

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn load(mol: &str, basis_name: &str) -> Value {
    let path = format!(
        "{}/../../testdata/reference/validation/tddft_drpa/{mol}_{basis_name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {path}: {e}; run scripts/validation/gen_drpa_refs.py"));
    serde_json::from_str(&txt).unwrap()
}

/// The reference generator's grid: flat 75 x 110, no pruning (`gen_drpa_refs.py`'s `MAIN_GRID`).
fn grid() -> AtomicGridConfig {
    AtomicGridConfig::default()
}

fn setup(refj: &Value, xc: Option<&str>) -> Setup {
    let xyz = format!(
        "{}/../../{}",
        env!("CARGO_MANIFEST_DIR"),
        refj["xyz"].as_str().unwrap()
    );
    let mol = Molecule::load_xyz(&xyz).unwrap();
    let obs = PreparedBasis::new(
        &mol,
        &basis::bundled(refj["basis"].as_str().unwrap()).unwrap(),
    )
    .unwrap();
    let dfbs = PreparedBasis::new(
        &mol,
        &basis::bundled(refj["response_aux"].as_str().unwrap()).unwrap(),
    )
    .unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let mut cfg = RhfConfig::default()
        .with_dft_grid(grid())
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(SCF_JK_AUX).unwrap())
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_density_conv(1e-8)
        .with_max_iter(200);
    cfg.xc = xc.map(str::to_string);
    cfg = cfg.with_ks_fits();
    let scf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(scf.converged);
    Setup {
        mol,
        obs,
        dfbs,
        scf,
    }
}

fn config(
    xc: Option<&str>,
    kernel: ResponseKernel,
    method: TddftMethod,
    solver: TddftSolver,
) -> TddftConfig {
    TddftConfig {
        n_roots: N_CHECK,
        method,
        xc: xc.map(str::to_string),
        grid: Some(grid()),
        solver,
        kernel,
        ..Default::default()
    }
}

fn run(s: &Setup, cfg: &TddftConfig) -> TddftResult {
    run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, cfg).unwrap()
}

fn ev(r: &TddftResult) -> Vec<f64> {
    r.excitation_energies
        .iter()
        .map(|w| w * HARTREE_TO_EV)
        .collect()
}

fn max_dev(label: &str, r: &TddftResult, reference: &Value) -> f64 {
    let (w, w_ref) = (ev(r), f64s(&reference["omega_ev"]));
    let d = (0..N_CHECK)
        .map(|k| (w[k] - w_ref[k]).abs())
        .fold(0.0, f64::max);
    println!(
        "  {label}: ferric {:.5?}\n  {label}: pyscf  {:.5?}\n  max |dΩ| = {d:.2e} eV",
        &w[..N_CHECK],
        &w_ref[..N_CHECK]
    );
    d
}

fn check(mol: &str, basis_name: &str, key: &str, xc: Option<&str>) {
    let refj = load(mol, basis_name);
    let case = &refj["cases"][key];
    let s = setup(&refj, xc);
    let mut by_method = Vec::new();
    for (method, name) in [(TddftMethod::Tda, "tda"), (TddftMethod::Casida, "casida")] {
        for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
            let label = format!("{mol}/{basis_name}/{key} {name} [{}]", solver.name());
            let r = run(&s, &config(xc, ResponseKernel::Hartree, method, solver));
            assert_eq!(r.kernel, ResponseKernel::Hartree);
            assert_eq!(
                (r.c_hf, r.c_lr, r.omega),
                (0.0, 0.0, 0.0),
                "{label}: exchange left in"
            );
            assert!(!r.fxc_included, "{label}: f_xc left in");
            assert_eq!(r.solver, solver);
            let d = max_dev(&label, &r, &case[name]);
            assert!(d < TOL_EV, "{label}: {d:.3e} eV exceeds {TOL_EV:.0e} eV");
            if solver == TddftSolver::Dense {
                by_method.push(r);
            }
        }
    }
    // (c) B matters: Casida strictly below TDA by more than the bar.
    let (tda, cas) = (ev(&by_method[0]), ev(&by_method[1]));
    assert!(
        tda[0] - cas[0] > 10.0 * TOL_EV,
        "Casida not below TDA: B is silently zero?"
    );
    // (b) the exchange-bearing problem is far away (HF: stored CIS roots).
    if let Some(cis) = case.get("cis_omega_ev") {
        let cis = f64s(cis);
        assert!(
            (cis[0] - tda[0]).abs() > 100.0 * TOL_EV,
            "Hartree-only and CIS roots coincide: the reference cannot tell exchange in or out"
        );
        let full = run(
            &s,
            &config(
                xc,
                ResponseKernel::Full,
                TddftMethod::Tda,
                TddftSolver::Dense,
            ),
        );
        assert!(
            (ev(&full)[0] - cis[0]).abs() < TOL_EV,
            "default kernel must stay CIS"
        );
    }
}

#[test]
#[ignore = "validation: direct-RPA (Hartree kernel) TDDFT"]
fn water_hf_631g() {
    check("water", "6-31g", "HF", None);
}

#[test]
#[ignore = "validation: direct-RPA (Hartree kernel) TDDFT"]
fn water_pbe_631g() {
    check("water", "6-31g", "PBE", Some("PBE"));
}

#[test]
#[ignore = "validation: direct-RPA (Hartree kernel) TDDFT"]
fn formaldehyde_hf_631g() {
    check("formaldehyde", "6-31g", "HF", None);
}

#[test]
#[ignore = "validation: direct-RPA (Hartree kernel) TDDFT"]
fn formaldehyde_pbe_631g() {
    check("formaldehyde", "6-31g", "PBE", Some("PBE"));
}

/// The Hartree kernel is a closed-shell singlet model with no exchange to
/// scale: the combinations that would silently mean something else are errors.
#[test]
#[ignore = "validation: direct-RPA (Hartree kernel) TDDFT"]
fn hartree_kernel_refusals() {
    let refj = load("water", "6-31g");
    let s = setup(&refj, None);
    let base = config(
        None,
        ResponseKernel::Hartree,
        TddftMethod::Tda,
        TddftSolver::Dense,
    );
    let triplet = TddftConfig {
        spin: ResponseSpin::Triplet,
        ..base.clone()
    };
    let e = run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &triplet).unwrap_err();
    assert!(format!("{e}").contains("singlet"), "{e}");
    let c_hf = TddftConfig {
        c_hf_override: Some(0.5),
        ..base.clone()
    };
    let e = run_tddft(&s.mol, &s.obs, &s.dfbs, &s.scf, &c_hf).unwrap_err();
    assert!(format!("{e}").contains("c_hf"), "{e}");
}
