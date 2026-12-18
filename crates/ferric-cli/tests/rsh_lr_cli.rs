//! `[scf] rsh_lr_exchange` / `rsh_lr_anchor` through the real `ferric-cli`
//! binary, on the shipped `examples/water-wb97x-anchored-lr.toml`.
//!
//! HOW THESE FAIL IF BROKEN:
//! * dropping the `[scf]` lowering of either key runs the fitted default:
//!   the JSON `rsh_lr` record is then missing;
//! * an anchor that is not verified at the converged density, or that
//!   re-anchors every iteration, changes `exact_builds` from 2;
//! * an anchored energy that is not the exact-long-range one (exact at the
//!   anchor, the cheap builder only in the second-order term) misses the
//!   `rsh_lr_exchange = "link"` run by more than 1e-8 Ha;
//! * removing a load-time refusal lets a bad spelling start the run.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

fn workspace_root() -> PathBuf {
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
    let toml = dir.join(format!("rsh_lr_cli_{tag}.toml"));
    let log = dir.join(format!("rsh_lr_cli_{tag}.jsonl"));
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
    std::fs::read_to_string(workspace_root().join("examples/water-wb97x-anchored-lr.toml"))
        .expect("read examples/water-wb97x-anchored-lr.toml")
}

const ANCHOR_LINES: &str = "rsh_lr_exchange = \"cosx\"\n\
cosx_grid = { radial = 20, angular = 50 }\n\
rsh_lr_anchor = \"link\"\n\
rsh_lr_anchor_threshold = 1e-3\n";

#[test]
fn anchored_example_reports_two_exact_builds_and_the_exact_energy() {
    let ex = example();
    assert!(
        ex.contains(ANCHOR_LINES),
        "the example's [scf] lines moved:\n{ex}"
    );
    let (stdout, end) = run_ok("anchored", &ex);
    let rec = &end["extra"]["rsh_lr"];
    assert_eq!(rec["exchange"], "cosx", "{end}");
    assert_eq!(rec["anchored"], true, "{end}");
    assert_eq!(rec["exact_builds"], 2, "{end}");
    assert_eq!(rec["failed_verifications"], 0, "{end}");
    assert!(stdout.contains("2 exact (erf LinK)"), "{stdout}");
    // The certificate names the long-range route that ran.
    let cert = end["extra"]["certificate"]["approximations"].to_string();
    assert!(cert.contains("anchored to exact erf LinK"), "{cert}");
    assert!(cert.contains("short range fitted (aux"), "{cert}");

    let (_, link) = run_ok(
        "link",
        &ex.replace(ANCHOR_LINES, "rsh_lr_exchange = \"link\"\n"),
    );
    assert_eq!(link["extra"]["rsh_lr"]["exchange"], "link", "{link}");
    let (ea, el) = (
        end["energy"].as_f64().expect("energy"),
        link["energy"].as_f64().expect("energy"),
    );
    assert!((ea - el).abs() < 1e-8, "anchored {ea:.12} vs link {el:.12}");

    let (_, fitted) = run_ok("fitted", &ex.replace(ANCHOR_LINES, ""));
    assert!(fitted["extra"].get("rsh_lr").is_none(), "{fitted}");
}

#[test]
fn bad_spellings_are_refused_at_load_time() {
    let ex = example();
    for (bad, needle) in [
        ("rsh_lr_exchange = \"exact\"\n", "rsh_lr_exchange"),
        ("rsh_lr_anchor = \"cosx\"\n", "rsh_lr_anchor"),
        (
            "rsh_lr_anchor_threshold = 1e-4\n",
            "rsh_lr_anchor_threshold",
        ),
        (
            "rsh_lr_anchor = \"link\"\nrsh_lr_anchor_threshold = -1.0\n",
            "rsh_lr_anchor_threshold",
        ),
    ] {
        let (out, _) = run("bad", &ex.replace(ANCHOR_LINES, bad));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{bad} must be refused");
        assert!(err.contains(needle), "{bad}: {err}");
    }
}
