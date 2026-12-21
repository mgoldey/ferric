//! `[scf] rsh_sr_ace` through the real `ferric-cli` binary, on the shipped
//! `examples/water-wb97x-sr-ace.toml`.
//!
//! HOW THESE FAIL IF BROKEN:
//! * dropping the `[scf]` lowering of the key runs the exact-every-iteration
//!   default: the JSON `rsh_lr` record is then missing;
//! * a schedule that refreshes every build leaves no frozen builds, one that
//!   never refreshes leaves one exact build and fails the verification;
//! * an energy that is not the exact-operator one misses the key-less run
//!   (exact short range through the same record, by `k = 2`'s neighbour) by
//!   more than 1e-8 Ha;
//! * removing the load-time refusal lets a refresh interval below 2 start the
//!   run.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// The checkout this test runs in, found from the working directory (a
/// nextest archive can run after the build checkout is gone, with
/// `--workspace-remap`); the compile-time path is the local fallback.
fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(p) = cwd.ancestors().find(|p| looks_like_root(p)) {
            return p.to_path_buf();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("ferric-cli manifest dir should be workspace_root/crates/ferric-cli")
        .to_path_buf()
}

fn run(tag: &str, body: &str) -> (std::process::Output, Vec<serde_json::Value>) {
    let root = workspace_root();
    let dir = root.join("target");
    std::fs::create_dir_all(&dir).expect("create target/");
    let toml = dir.join(format!("rsh_sr_ace_cli_{tag}.toml"));
    let log = dir.join(format!("rsh_sr_ace_cli_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log);
    std::fs::write(&toml, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml)
        .arg("--json")
        .arg(&log)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("failed to run ferric-cli");
    let records = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    (out, records)
}

fn run_ok(tag: &str, body: &str) -> (String, serde_json::Value) {
    let (out, records) = run(tag, body);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "{tag} must run.\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let end = records
        .into_iter()
        .find(|r| r["record"] == "run_end")
        .unwrap_or_else(|| panic!("{tag}: no run_end record"));
    (stdout, end)
}

fn example() -> String {
    std::fs::read_to_string(workspace_root().join("examples/water-wb97x-sr-ace.toml"))
        .expect("read examples/water-wb97x-sr-ace.toml")
}

const ACE_LINE: &str = "rsh_sr_ace = 3\n";

#[test]
fn example_reports_frozen_builds_and_the_exact_energy() {
    let ex = example();
    assert!(
        ex.contains(ACE_LINE),
        "the example's [scf] line moved:\n{ex}"
    );
    let (stdout, end) = run_ok("ace", &ex);
    let rec = &end["extra"]["rsh_lr"];
    assert_eq!(rec["sr_ace"], 3, "{end}");
    let exact = rec["sr_exact_builds"].as_u64().expect("sr_exact_builds");
    let frozen = rec["sr_frozen_builds"].as_u64().expect("sr_frozen_builds");
    assert!(frozen > 0, "{end}");
    assert!(exact >= 2, "{end}");
    assert_eq!(rec["failed_verifications"], 0, "{end}");
    assert!(
        stdout.contains("short-range exchange: compressed, refresh every 3 builds"),
        "{stdout}"
    );
    // The certificate names the short-range route that ran.
    let cert = end["extra"]["certificate"]["approximations"].to_string();
    assert!(cert.contains("adaptively compressed exchange"), "{cert}");

    // The CLI has no key for exact-every-iteration short range; a different
    // refresh interval reaches the same verified fixed point.
    let (_, k2) = run_ok("ace2", &ex.replace(ACE_LINE, "rsh_sr_ace = 2\n"));
    assert_eq!(k2["extra"]["rsh_lr"]["sr_ace"], 2, "{k2}");
    let (ea, e2) = (
        end["energy"].as_f64().expect("energy"),
        k2["energy"].as_f64().expect("energy"),
    );
    assert!((ea - e2).abs() < 1e-8, "k=3 {ea:.12} vs k=2 {e2:.12}");

    let (_, off) = run_ok("off", &ex.replace(ACE_LINE, ""));
    assert!(off["extra"].get("rsh_lr").is_none(), "{off}");
    let eo = off["energy"].as_f64().expect("energy");
    // The default route fits the short range: a fit error apart (7.7e-6 Eh here), not more.
    assert!((ea - eo).abs() < 1e-4, "ace {ea:.12} vs fitted {eo:.12}");
}

#[test]
fn bad_values_are_refused_at_load_time() {
    let ex = example();
    for (bad, needle) in [
        ("rsh_sr_ace = 1\n", "rsh_sr_ace"),
        ("rsh_sr_ace = 0\n", "rsh_sr_ace"),
        ("rsh_sr_ace = -2\n", "rsh_sr_ace"),
        ("rsh_sr_ace = \"3\"\n", "rsh_sr_ace"),
    ] {
        let (out, _) = run("bad", &ex.replace(ACE_LINE, bad));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{bad} must be refused");
        assert!(err.contains(needle), "{bad}: {err}");
    }
}

#[test]
fn refused_for_a_functional_that_is_not_range_separated() {
    let ex = example().replace("HYB_GGA_XC_WB97X", "PBE0");
    let (out, _) = run("global", &ex);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "must be refused");
    assert!(err.contains("not range-separated"), "{err}");
}
