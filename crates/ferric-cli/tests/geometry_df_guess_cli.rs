//! `[scf] df_guess` on the geometry tasks.
//!
//! The geometry drivers run the density-fitted pre-stage at every closed-shell
//! geometry (ferric-scf `warm_start::solve_rhf_warm`). The correlated kinds'
//! finite-difference frequencies build their warm-start carrier in the CLI,
//! which threads `df_guess = false` to it (`ScfWarmStart::with_df_guess`); the
//! run log's `frequencies` record lists each displaced SCF's fitted
//! iterations. On the drivers the CLI cannot switch, the key is named in a
//! warning instead of being dropped silently. HOW THIS FAILS IF BROKEN: with
//! the key not threaded every displaced SCF still reports fitted iterations;
//! with the warning gone an ignored key is silent.

use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// `CARGO_MANIFEST_DIR` is stale in an unpacked nextest archive as well.
fn root() -> PathBuf {
    let looks_like_root = |p: &std::path::Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&std::path::Path> = Some(cwd.as_path());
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

/// Run water/STO-3G with `body` appended; the output and the run log.
fn run(tag: &str, body: &str) -> (Output, Vec<serde_json::Value>) {
    let dir = std::env::temp_dir().join(format!("ferric_geom_df_guess_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    let (toml, log) = (
        dir.join(format!("{tag}.toml")),
        dir.join(format!("{tag}.jsonl")),
    );
    let _ = std::fs::remove_file(&log);
    std::fs::write(
        &toml,
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
             [basis]\nname = \"sto-3g\"\n{body}"
        ),
    )
    .expect("write toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml)
        .arg("--json")
        .arg(&log)
        .current_dir(root())
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run ferric-cli");
    let records = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    (out, records)
}

/// The `(iterations, df_iterations)` of each SCF of the `frequencies` record.
fn scf_evaluations(records: &[serde_json::Value]) -> Vec<(u64, u64)> {
    let rec = records
        .iter()
        .find(|r| r["record"] == "frequencies")
        .expect("a frequencies record");
    rec["scf_evaluations"]
        .as_array()
        .expect("scf_evaluations")
        .iter()
        .map(|e| {
            (
                e["iterations"].as_u64().unwrap(),
                e["df_iterations"].as_u64().unwrap(),
            )
        })
        .collect()
}

const RIMP2_FREQ: &str = "[method]\nkind = \"rimp2\"\ntask = \"frequencies\"\n\
                          [mp2]\nauxbasis = \"cc-pvdz-ri\"\n[scf]\njk = \"exact\"\n";

#[test]
fn df_guess_false_reaches_the_correlated_displaced_scfs() {
    let (on, rec_on) = run("rimp2_freq_on", RIMP2_FREQ);
    assert!(
        on.status.success(),
        "{}",
        String::from_utf8_lossy(&on.stderr)
    );
    let (off, rec_off) = run("rimp2_freq_off", &format!("{RIMP2_FREQ}df_guess = false\n"));
    let stderr = String::from_utf8_lossy(&off.stderr);
    assert!(off.status.success(), "{stderr}");
    let (e_on, e_off) = (scf_evaluations(&rec_on), scf_evaluations(&rec_off));
    // Reference plus 6N displaced SCFs.
    assert_eq!(e_on.len(), 19, "{e_on:?}");
    assert_eq!(e_off.len(), 19, "{e_off:?}");
    assert!(
        e_on.iter().all(|&(_, df)| df > 0),
        "default: every SCF takes the pre-stage {e_on:?}"
    );
    assert!(
        e_off.iter().all(|&(_, df)| df == 0),
        "df_guess = false: none may {e_off:?}"
    );
    assert!(
        !stderr.contains("does not reach the per-geometry SCFs"),
        "{stderr}"
    );
}

#[test]
fn df_guess_keys_the_geometry_driver_cannot_switch_are_named() {
    let opt = "[method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\nmax_steps = 2\n";
    let (out, _) = run("rhf_opt_off", &format!("{opt}[scf]\ndf_guess = false\n"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("warning: [scf] df_guess = false does not reach the per-geometry SCFs"),
        "{stderr}"
    );
    let (out, _) = run("rhf_opt_default", opt);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("does not reach the per-geometry SCFs"),
        "{stderr}"
    );
    // The correlated frequencies carry the off switch but not the aux.
    let (out, _) = run(
        "rimp2_freq_aux",
        &format!("{RIMP2_FREQ}df_guess_aux = \"def2-universal-jkfit\"\n"),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("warning: [scf] df_guess_aux does not reach the per-geometry SCFs"),
        "{stderr}"
    );
}
