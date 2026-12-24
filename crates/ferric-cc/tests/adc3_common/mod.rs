//! Shared driver of the ADC(3) PySCF anchors: `adc3_anchors.rs` (water and H4, 6-31G,
//! every commit) and `validation_adc3.rs` (cc-pVDZ, the weekly validation
//! tier). Bars, measured values and mutations are documented in
//! `adc3_anchors.rs`.

use std::path::{Path, PathBuf};

use ferric_cc::adc3::{adc3_singlets, Adc3Config, Adc3Operator, Adc3Storage};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::{Array1, Array2};
use ndarray_linalg::Eig;
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/adc3";
const TOL_ENUC: f64 = 1e-9;
const TOL_RHF: f64 = 1e-9;
const TOL_MP2: f64 = 1e-10;
const TOL_M11: f64 = 1e-9;
const TOL_OMEGA: f64 = 1e-7;
/// Up to this dimension the packed matrix is also diagonalized whole.
const DENSE_MAX_DIM: usize = 200;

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
        .expect("<root>/crates/ferric-cc")
        .to_path_buf()
}

fn num(v: &Value, ptr: &str) -> f64 {
    v.pointer(ptr)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("reference field {ptr} missing"))
}

/// The eigenvalues of the packed matrix, every column one product: real, and
/// ascending above the solver's floor.
fn dense_roots(opr: &Adc3Operator) -> Vec<f64> {
    let n = opr.dim();
    let mut a = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let mut e = Array1::<f64>::zeros(n);
        e[k] = 1.0;
        a.column_mut(k).assign(&opr.apply(e.view()).unwrap());
    }
    let (w, _) = a.eig().unwrap();
    let im = w.iter().fold(0.0f64, |m, c| m.max(c.im.abs()));
    assert!(im < 1e-10, "a complex eigenvalue: {im:e}");
    let mut w: Vec<f64> = w.iter().map(|c| c.re).filter(|&w| w > 1e-10).collect();
    w.sort_by(f64::total_cmp);
    w
}

pub fn run(system: &str, basis_name: &str) {
    let root = workspace_root();
    let path = root
        .join(ROW_DIR)
        .join(format!("{system}_{basis_name}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing reference {} ({e}); regenerate with scripts/validation/gen_adc3.py",
            path.display()
        )
    });
    let r: Value = serde_json::from_str(&text).unwrap();
    let xyz = root.join(
        r.pointer("/provenance/geometry_xyz")
            .and_then(Value::as_str)
            .expect("geometry_xyz"),
    );
    let aux = r.pointer("/aux_basis").and_then(Value::as_str).unwrap();
    let mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), 0, 1).unwrap();
    assert!((mol.nuclear_repulsion() - num(&r, "/nuclear_repulsion")).abs() < TOL_ENUC);
    let obs = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    assert_eq!(obs.nbasis() as f64, num(&r, "/nao"));
    assert_eq!(dfbs.nbasis() as f64, num(&r, "/naux"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &scf).unwrap();
    assert!(rhf.converged && rhf.df_jk.is_none());
    let d_rhf = (rhf.energy - num(&r, "/rhf/energy")).abs();
    assert!(
        d_rhf < TOL_RHF,
        "{system}/{basis_name}: E_RHF off by {d_rhf:e}"
    );

    let t0 = std::time::Instant::now();
    let opr = Adc3Operator::new(
        &mol,
        &obs,
        &dfbs,
        op,
        &rhf,
        0,
        Adc3Storage {
            max_space: 60,
            work_vectors: 0,
            memory_budget_bytes: None,
        },
    )
    .unwrap();
    let t_build = t0.elapsed().as_secs_f64();
    // PySCF's vector holds every y_ijab, ferric's the pairs (ia) >= (jb).
    let (no, nv) = opr.sizes();
    let nov = no * nv;
    assert_eq!((nov + nov * nov) as f64, num(&r, "/dim"));
    assert_eq!(opr.dim(), nov + nov * (nov + 1) / 2);
    let dense = (opr.dim() <= DENSE_MAX_DIM).then(|| dense_roots(&opr));
    let d_mp2 = (opr.mp2_correlation_energy() - num(&r, "/mp2/e_corr")).abs();
    assert!(d_mp2 < TOL_MP2, "E_MP2 off by {d_mp2:e}");
    let m11 = opr.m11();
    let asym = (m11 - &m11.t()).iter().fold(0.0f64, |a, x| a.max(x.abs()));
    // M11 less each code's own zeroth order diag(ε_a − ε_i): the two RHF
    // solvers' orbital energies differ by ~3e-10 each, which the 40 to 95
    // diagonal elements add up; what is left is the correlation part.
    let nocc = num(&r, "/nocc") as usize;
    let eps_p: Vec<f64> = r
        .pointer("/rhf/mo_energy")
        .and_then(Value::as_array)
        .expect("mo_energy")
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let eps_f = rhf.eps_r();
    let d_eps = eps_p
        .iter()
        .enumerate()
        .fold(0.0f64, |m, (p, e)| m.max((e - eps_f[p]).abs()));
    let nv = eps_p.len() - nocc;
    let mut corr = m11.clone();
    for i in 0..nocc {
        for a in 0..nv {
            corr[[i * nv + a, i * nv + a]] -= eps_f[nocc + a] - eps_f[i];
        }
    }
    let trace: f64 = corr.diag().sum();
    let frob = corr.iter().map(|x| x * x).sum::<f64>().sqrt();
    let d_tr = (trace - num(&r, "/adc3_singlets/m11_correlation_trace")).abs();
    let d_fr = (frob - num(&r, "/adc3_singlets/m11_correlation_frobenius")).abs();
    println!(
        "{system}/{basis_name}: build {t_build:.2} s; max |d eps| {d_eps:.1e}; M11 correlation \
         trace |d| {d_tr:.2e}, norm |d| {d_fr:.2e}, asym {asym:.1e}"
    );
    let dim = opr.dim();
    drop(opr);

    let refs: Vec<f64> = r
        .pointer("/adc3_singlets/excitation_energies")
        .and_then(Value::as_array)
        .expect("excitation_energies")
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let cfg = Adc3Config {
        n_roots: refs.len(),
        conv_tol: 1e-8,
        max_iter: 200,
        ..Default::default()
    };
    let t1 = std::time::Instant::now();
    let res = adc3_singlets(&mol, &obs, &dfbs, op, &rhf, 0, &cfg).unwrap();
    let t_solve = t1.elapsed().as_secs_f64();
    println!(
        "{system}/{basis_name}: solve {t_solve:.2} s ({} iterations, {} products)",
        res.iterations, res.products
    );
    let mut worst = 0.0f64;
    for (k, (&w, &w_ref)) in res.excitation_energies.iter().zip(&refs).enumerate() {
        let d = (w - w_ref).abs();
        worst = worst.max(d);
        println!(
            "  root {k}: ferric {w:.10} PySCF {w_ref:.10} |d| = {d:.2e} (res {:.1e}, singles {:.3})",
            res.residuals[k], res.singles_weight[k]
        );
    }
    if let Some(dense) = dense {
        // One root more than there are singlets is refused, by its true reason.
        let all = Adc3Config {
            n_roots: dim + 1,
            ..Default::default()
        };
        let e = adc3_singlets(&mol, &obs, &dfbs, op, &rhf, 0, &all).unwrap_err();
        assert!(
            e.to_string()
                .contains(&format!("{dim} singlet singles and doubles")),
            "{e}"
        );
        let d = (res.excitation_energies.iter().zip(&dense))
            .fold(0.0f64, |m, (w, e)| m.max((w - e).abs()));
        println!("  against the whole packed matrix: |d| <= {d:.2e}");
        assert!(d < TOL_OMEGA, "solver and dense roots differ by {d:e}");
    }
    // An eigenvalue of PySCF's matrix with y_ijab = -y_jiba: not a singlet.
    if let Some(other) = r
        .pointer("/adc3_singlets/lowest_nonsinglet_eigenvalue")
        .and_then(Value::as_f64)
    {
        assert!(
            other < refs[refs.len() - 1],
            "vacuous: no root above {other}"
        );
        let near = (res.excitation_energies.iter()).fold(f64::MAX, |m, w| m.min((w - other).abs()));
        assert!(near > 1e-4, "returned the nonsinglet eigenvalue {other}");
    }
    assert!(
        worst < TOL_OMEGA,
        "{system}/{basis_name}: max |d omega| = {worst:e}"
    );
    assert!(
        d_tr < TOL_M11 && d_fr < TOL_M11,
        "M11 trace {d_tr:e}, norm {d_fr:e}"
    );
    assert!(asym < 1e-12, "M11 asymmetric by {asym:e}");
}
