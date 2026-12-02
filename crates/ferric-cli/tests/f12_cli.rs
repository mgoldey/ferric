//! `[f12]` on `method.kind = "rimp2"`: the MP2-F12 correction end to end through
//! the real binary.
//!
//! * helium, cc-pVDZ with the cc-pVQZ-RIFIT auxiliary set as CABS: the printed and
//!   logged correction equals the independent numpy implementation of the same
//!   equations (`ferric-mp2/src/f12_mp2.rs::he_energy_matches_numpy_port`), the
//!   total is MP2 + F12, and the correction is logged under `f12`;
//! * the refusals: a fitted reference, an open shell, a kind other than `rimp2`,
//!   a basis without a published exponent;
//! * water in cc-pVDZ-F12 with the cc-pVDZ-F12-OptRI CABS (tier medium): a
//!   regression pin and the physical bound that the correction lowers the energy by
//!   a fifth of the RI-MP2 correlation energy or more.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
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
        .expect("ferric-cli manifest dir should be workspace_root/crates/ferric-cli")
        .to_path_buf()
}

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
    result: Option<serde_json::Value>,
}

fn run(tag: &str, xyz: &str, basis: &str, kind: &str, extra: &str) -> Run {
    let root = workspace_root();
    let toml_path = root.join("target").join(format!("f12_cli_{tag}.toml"));
    let log_path = root.join("target").join(format!("f12_cli_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log_path);
    let body = format!(
        "[molecule]\nxyz = \"testdata/molecules/{xyz}\"\n\n\
         [basis]\nname = \"{basis}\"\n\n\
         [method]\nkind = \"{kind}\"\n\n\
         {extra}\n\
         [output]\njson = \"{}\"\n",
        log_path.display()
    );
    std::fs::write(&toml_path, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml_path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("failed to run ferric-cli binary");
    let result = std::fs::read_to_string(&log_path).ok().and_then(|log| {
        log.lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|v| v["record"] == "result")
    });
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        result,
    }
}

/// The number after `label =` on a printed line.
fn printed(stdout: &str, label: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|l| {
            l.trim_start()
                .strip_prefix(label)
                .is_some_and(|rest| rest.trim_start().starts_with('='))
        })
        .unwrap_or_else(|| panic!("no `{label}` line in:\n{stdout}"));
    line.split('=')
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| panic!("cannot read a number from `{line}`"))
}

#[test]
fn helium_matches_the_numpy_anchor_and_logs_the_correction() {
    let r = run(
        "he",
        "he_atom.xyz",
        "cc-pvdz",
        "rimp2",
        "[scf]\ndensity_conv = 1e-10\nenergy_conv = 1e-12\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n[f12]\ncabs = \"cc-pvqz-rifit\"\ngamma = 0.9\n",
    );
    assert!(r.ok, "stdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
    let f12 = printed(&r.stdout, "F12 corr");
    // numpy-port value for He/cc-pVDZ/cc-pVQZ-RIFIT, gamma 0.9 (see the library test)
    assert!((f12 - (-0.011_324_526_78)).abs() < 1e-7, "F12 corr = {f12}");
    let mp2 = printed(&r.stdout, "MP2 corr");
    let tot = printed(&r.stdout, "MP2-F12 corr");
    assert!((tot - (mp2 + f12)).abs() < 1e-9);
    let res = r.result.expect("result record");
    assert_eq!(res["kind"], "rimp2");
    let log_f12 = res["components"]["f12"]["e_f12"]
        .as_f64()
        .expect("f12.e_f12 in the log");
    assert!((log_f12 - f12).abs() < 1e-9);
    assert_eq!(res["components"]["f12"]["gamma"], 0.9);
    assert!(r.stdout.contains("grade       = Spike"), "{}", r.stdout);
}

#[test]
fn refusals_name_the_reason() {
    let sec = "[f12]\ncabs = \"cc-pvqz-rifit\"\ngamma = 0.9\n";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let r = run(
        "rijk",
        "he_atom.xyz",
        "cc-pvdz",
        "rimp2",
        &format!("[scf]\njk = \"rijk\"\n{mp2}{sec}"),
    );
    assert!(!r.ok && r.stderr.contains("four-centre"), "{}", r.stderr);
    let r = run(
        "kind",
        "he_atom.xyz",
        "cc-pvdz",
        "ccsd",
        &format!("{mp2}{sec}"),
    );
    assert!(!r.ok && r.stderr.contains("rimp2"), "{}", r.stderr);
    let r = run(
        "nogamma",
        "he_atom.xyz",
        "cc-pvdz",
        "rimp2",
        &format!("{mp2}[f12]\ncabs = \"cc-pvqz-rifit\"\n"),
    );
    assert!(
        !r.ok && r.stderr.contains("gamma is required"),
        "{}",
        r.stderr
    );
}

#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn water_cc_pvdz_f12_regression_pin() {
    let r = run(
        "water",
        "water.xyz",
        "cc-pvdz-f12",
        "rimp2",
        "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n\n[f12]\ncabs = \"cc-pvdz-f12-optri\"\n",
    );
    assert!(r.ok, "stdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
    assert!(r.stdout.contains("gamma      = 0.9"), "{}", r.stdout);
    let f12 = printed(&r.stdout, "F12 corr");
    let mp2 = printed(&r.stdout, "MP2 corr");
    // pin of the current implementation (frozen core, gamma 0.9): not an
    // independent value, a guard against silent change
    assert!((f12 - (-0.050_688_69)).abs() < 5e-6, "F12 corr = {f12}");
    assert!(
        f12 < 0.2 * mp2,
        "the correction is a fifth of the MP2 correlation or more"
    );
}
