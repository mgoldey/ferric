//! Combinations the CLI refuses before the reference SCF (no SCF iteration in
//! the run log), each of which used to be refused only after it: a gradient
//! task on a kind with no gradient (the route capability table), the TDHF
//! static polarizability without `[rpa] xc`, SCS-MP2(2terfc) on a basis with
//! no fit and no r0, and the GW / BSE memory pre-flight
//! (`ferric_gw::preflight`: `b_full`, the dense `(ia)` matrices, the
//! screening's entry check and a `qp_mos` window past the basis).
use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn scratch() -> PathBuf {
    let dir = workspace_root()
        .join("target")
        .join("route_refusals_before_scf_test");
    std::fs::create_dir_all(&dir).expect("create the temp dir");
    dir
}

const WATER: &str =
    "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";

/// Run `body` (everything after `[molecule]`) on water; the output and the
/// number of SCF iteration records in the run log.
fn run(tag: &str, body: &str) -> (Output, usize) {
    let dir = scratch();
    // One file per run: parallel tests never read a file another rewrites.
    let xyz = dir.join(format!("{tag}.xyz"));
    std::fs::write(&xyz, WATER).expect("write xyz");
    let toml_path = dir.join(format!("{tag}.toml"));
    let log = dir.join(format!("{tag}.jsonl"));
    let _ = std::fs::remove_file(&log);
    std::fs::write(
        &toml_path,
        // A TOML literal string, so a Windows path's backslashes stay as they are.
        format!("[molecule]\nxyz = '{}'\n{body}", xyz.display()),
    )
    .expect("write toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml_path)
        .arg("--json")
        .arg(&log)
        .current_dir(workspace_root())
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run ferric-cli");
    let scf_iterations = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|r| r.get("dp_rms").is_some())
        .count();
    (out, scf_iterations)
}

fn refused_before_scf(tag: &str, body: &str, wants: &[&str]) {
    let (out, scf_iterations) = run(tag, body);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{tag} must be refused: {err}");
    assert_eq!(
        scf_iterations, 0,
        "{tag}: an SCF ran before the refusal: {err}"
    );
    for w in wants {
        assert!(err.contains(w), "{tag}: {w:?} missing from: {err}");
    }
}

#[test]
fn gradient_task_on_a_kind_without_a_gradient() {
    for kind in ["gw", "mp3", "tddft"] {
        refused_before_scf(
            &format!("grad_{kind}"),
            &format!(
                "[basis]\nname = \"sto-3g\"\n[method]\nkind = \"{kind}\"\ntask = \"optimize\"\n"
            ),
            &[
                "needs a method.kind with a nuclear gradient",
                &format!("a nuclear gradient for method kind \"{kind}\""),
                "\"rimp2\"",
            ],
        );
    }
}

#[test]
fn tdhf_static_polarizability_without_xc() {
    refused_before_scf(
        "tdhf_no_xc",
        "[basis]\nname = \"sto-3g\"\n[method]\nkind = \"tdhf-static-polarizability\"\n",
        &["requires [rpa] xc"],
    );
}

#[test]
fn scs_mp2_2terfc_on_a_basis_with_no_fit() {
    refused_before_scf(
        "scs2terfc_sto3g",
        "[basis]\nname = \"sto-3g\"\n[method]\nkind = \"scs-mp2-2terfc\"\n",
        &["fitted in aug-cc-pVTZ only", "has no fit"],
    );
}

#[test]
fn gw_and_bse_memory_and_window() {
    let gw =
        "[basis]\nname = \"cc-pvdz\"\n[method]\nkind = \"gw\"\n[rpa]\nauxbasis = \"cc-pvdz-ri\"\n";
    refused_before_scf(
        "gw_qp_window",
        &format!("{gw}[gw]\nqp_mos = [0, 25]\n"),
        &["qp_mos upper bound 25", "before the reference SCF"],
    );
    // cc-pVDZ water: the all-MO b_full of BSE is 84 x 24 x 24 f64 = 387 kB.
    refused_before_scf(
        "bse_b_full",
        "[basis]\nname = \"cc-pvdz\"\n[method]\nkind = \"bse-tda\"\n[rpa]\nauxbasis = \"cc-pvdz-ri\"\n[memory]\nbudget_gb = 0.0001\n",
        &["run_bse_tda: refused before the reference SCF", "b_full"],
    );
    // At full rank two matrices of the GW stack (2 x 84^2 f64 = 113 kB, the
    // rest on scratch disk) are counted beside b_full.
    refused_before_scf(
        "gw_full_rank",
        &format!("{gw}trunc_thresh = 0.0\n[memory]\nbudget_gb = 0.0001\n"),
        &[
            "run_gw: refused before the reference SCF",
            "inverse-dielectric stack",
        ],
    );
}

#[test]
fn a_fitting_gw_still_runs() {
    let (out, scf_iterations) = run(
        "gw_fits",
        "[basis]\nname = \"cc-pvdz\"\n[method]\nkind = \"gw\"\n[rpa]\nauxbasis = \"cc-pvdz-ri\"\n",
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(scf_iterations > 0);
}
