//! Anchors of strict ADC(3) singlets (`ferric_cc::adc3`).
//!
//! # What is checked
//!
//! PySCF's restricted EE-ADC(3) (`pyscf.adc`, method "adc(3)") on
//! like-for-like integrals: exact-integral RHF, then every correlation block
//! from one DF factorization with ferric's bundled auxiliary basis, handed to
//! PySCF's in-core RADC (`scripts/validation/gen_adc3.py`, stored in
//! `testdata/reference/validation/adc3/<system>_<basis>.json`). PySCF's whole
//! ADC(3) matrix is diagonalized densely there, so its lowest roots carry no
//! root-selection doubt. Compared:
//!
//! 1. the DF-MP2 energy of the first-order amplitudes;
//! 2. the third-order singles block `M11` less its zeroth order
//!    `diag(ε_a − ε_i)` (each code's own orbital energies): trace and
//!    Frobenius norm, which take in every one of the 470 generated `M11`
//!    terms, the second-order amplitudes and the integral layouts they read;
//!    and that `M11` is symmetric (PySCF's is, to 7e-16);
//! 3. the lowest five singlet excitation energies, which add the generated
//!    `M12`, `M21`, `M22` products and the non-symmetric Davidson.
//!
//! Water, all electrons correlated, cc-pVDZ-RI: 6-31G (dimension 1640; the
//! reference roots are PySCF's whole matrix diagonalized densely) runs with
//! every test; cc-pVDZ (9120; PySCF's Davidson, lowest five of ten) is the
//! validation tier (about 1.5 s in a release build).
//!
//! # Bars and measured values
//!
//! * E_RHF 1e-9 and E_MP2 1e-10: two RHF solvers on the same exact
//!   integrals, the same DF factorization.
//! * `M11` less its zeroth order: 1e-9 on the trace and the norm. Measured
//!   1.3e-10 / 2.2e-11 (6-31G) and 9.5e-11 / 1.3e-11 (cc-pVDZ). The zeroth
//!   order is taken out because the two codes' orbital energies differ by up
//!   to 2.9e-10, which the 40 to 95 diagonal elements add up (the whole
//!   trace differs by 3e-9).
//! * Symmetry of `M11`: 1e-12. Measured 3e-16 and 1.2e-15.
//! * ω: 1e-7 Ha. Ferric's Davidson stops at a residual of 1e-8 and the
//!   problem is non-symmetric, so the eigenvalue error is first order in it.
//!   Measured ≤ 1.6e-10 (6-31G) and ≤ 9.7e-10 (cc-pVDZ).
//!
//! # Mutations (run by hand, 6-31G)
//!
//! * Flip the sign of one generated third-order `M11` term
//!   (`A,IiDa,LiAa->IDLA` over `ε_v`, `t2_1`, `t2_2`): `M11` is asymmetric by
//!   5.3e-4.
//! * Build `vvvv` as chemist `(ab|cd)` instead of `<ab|cd>`: the
//!   correlation trace is off by 0.96 and every root by about 3e-2 Ha; the
//!   MP2 energy still passes (it reads no `vvvv`).

use std::path::{Path, PathBuf};

use ferric_cc::adc3::{adc3_singlets, Adc3Config, Adc3Operator, Adc3Storage};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use serde_json::Value;

const ROW_DIR: &str = "testdata/reference/validation/adc3";
const TOL_ENUC: f64 = 1e-9;
const TOL_RHF: f64 = 1e-9;
const TOL_MP2: f64 = 1e-10;
const TOL_M11: f64 = 1e-9;
const TOL_OMEGA: f64 = 1e-7;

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

fn run(system: &str, basis_name: &str) {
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
            memory_budget_bytes: None,
        },
    )
    .unwrap();
    let t_build = t0.elapsed().as_secs_f64();
    assert_eq!(opr.dim() as f64, num(&r, "/dim"));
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

#[test]
fn pyscf_adc3_water_631g() {
    run("h2o", "6-31g");
}

#[test]
#[ignore = "validation: ADC(3), dimension 9120"]
fn validation_adc3_water_ccpvdz() {
    run("h2o", "cc-pvdz");
}
