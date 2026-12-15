//! `[mp2] r0_sweep` must be a pure amortization: sweeping N values of r0 in one
//! job has to give exactly what N separate single-r0 jobs give.
//!
//! This exists because an equivalent feature was present, uncommitted, during
//! the 2026-07-22/23 A24 production sweeps and was then lost — leaving
//! committed output data that no committed code could regenerate, and a
//! 5x-more-expensive path as the only way to redo it. A regression test is the
//! cheap way to keep that from happening twice.
//!
//! The saving is real and worth protecting: the SCF dominates a single-r0 job
//! at aug-cc-pVQZ, so an N-point scan reusing one SCF is roughly N times
//! cheaper than N runs.

use std::path::PathBuf;
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Workspace root, resolved at RUN TIME.
///
/// `env!("CARGO_MANIFEST_DIR")` is baked in when the test binary is COMPILED.
/// Under `cargo nextest archive` the binary is built in one job and run in
/// another, whose checkout lives at a different path -- so the compile-time
/// directory does not exist and `Command::current_dir` fails with a bare
/// `NotFound` that reads as "the ferric-cli binary is missing" (MEASURED: 36
/// of 37 shard failures, all of them this).
///
/// So: walk up from the CURRENT directory to the nearest ancestor holding a
/// workspace `Cargo.toml` alongside `examples/` and `testdata/`, and fall back
/// to the compile-time path when that fails (the ordinary `cargo test` case,
/// where it is correct and the cwd may be anywhere).
fn workspace_root() -> PathBuf {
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

/// terf needs the interpolation tables; skip cleanly when they are absent
/// rather than failing on an unrelated machine.
fn terf_dir() -> Option<String> {
    let d = std::env::var("FERRIC_TERF_TABLE_DIR").ok()?;
    if !d.is_empty() && PathBuf::from(&d).join("16_4_2.bin").exists() {
        Some(d)
    } else {
        None
    }
}

fn run(body: &str, name: &str, tdir: &str) -> String {
    let root = workspace_root();
    let path = root
        .join("target")
        .join(format!("r0_sweep_test_{name}.toml"));
    std::fs::write(&path, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("FERRIC_TERF_TABLE_DIR", tdir)
        .output()
        .expect("failed to run ferric-cli");
    assert!(
        out.status.success(),
        "ferric-cli failed for {name}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn corr_energies(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|l| l.trim().strip_prefix("E_corr Δ-form (B)"))
        .map(|s| s.trim_start_matches([' ', '=']).trim().to_string())
        .collect()
}

fn energies_with(stdout: &str, label: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|l| l.trim().strip_prefix(label))
        .map(|s| s.trim_start_matches([' ', '=']).trim().to_string())
        .collect()
}

fn toml_for(r0_line: &str) -> String {
    toml_with(r0_line, "formulation = \"delta-lr\"")
}

fn toml_with(r0_line: &str, form_line: &str) -> String {
    format!(
        r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
attenuator = "terf"
{r0_line}
{form_line}
frozen_core = 1
"#
    )
}

#[test]
fn r0_sweep_matches_separate_single_r0_runs() {
    let Some(tdir) = terf_dir() else {
        eprintln!("skipping: terf interpolation tables not found");
        return;
    };

    let out = run(&toml_for("r0_sweep = [0.75, 1.0]"), "sweep", &tdir);
    let swept = corr_energies(&out);
    assert_eq!(
        swept.len(),
        2,
        "expected one result block per r0, got {swept:?}"
    );
    // Each block's header records the ω that point used, 1/(r0·√2), not
    // [mp2] omega: 0.9428 Å⁻¹ at r0 = 0.75 Å and 0.7071 Å⁻¹ at r0 = 1.0 Å.
    for w in ["ω=0.943 Å⁻¹", "ω=0.707 Å⁻¹"] {
        assert!(out.contains(w), "missing per-point header {w:?}");
    }

    let a = corr_energies(&run(&toml_for("r0 = 0.75"), "single_a", &tdir));
    let b = corr_energies(&run(&toml_for("r0 = 1.0"), "single_b", &tdir));
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);

    assert_eq!(
        swept,
        vec![a[0].clone(), b[0].clone()],
        "r0_sweep must reproduce separate single-r0 runs exactly — it shares one \
         SCF, which is an amortization, NOT an approximation"
    );

    // Guard against a vacuous pass: the two r0 must actually give different
    // energies, or "they all match" would prove nothing about r0 being applied.
    assert_ne!(
        a[0], b[0],
        "r0 = 0.75 and r0 = 1.0 produced identical energies — r0 may be ignored"
    );
}

/// B and T in one sweep: the shared Coulomb stage (MP2 and T's Coulomb dRPA)
/// must not leak between r0 points or formulations. Each block must equal the
/// separate single-point run with that r0 and formulation.
#[test]
fn r0_sweep_with_formulations_matches_single_points() {
    let Some(tdir) = terf_dir() else {
        eprintln!("skipping: terf interpolation tables not found");
        return;
    };
    let both = "formulations = [\"delta-lr\", \"coupled-rings\"]";
    let out = run(
        &toml_with("r0_sweep = [0.75, 1.0]", both),
        "sweep_bt",
        &tdir,
    );
    let b = energies_with(&out, "E_corr Δ-form (B)");
    let t = energies_with(&out, "E_corr coupled (T)");
    assert_eq!(
        (b.len(), t.len()),
        (2, 2),
        "one B and one T block per r0:\n{out}"
    );
    for (i, r0) in ["0.75", "1.0"].iter().enumerate() {
        let line = format!("r0 = {r0}");
        let sb = energies_with(
            &run(
                &toml_with(&line, "formulation = \"delta-lr\""),
                &format!("b{i}"),
                &tdir,
            ),
            "E_corr Δ-form (B)",
        );
        let st = energies_with(
            &run(
                &toml_with(&line, "formulation = \"coupled-rings\""),
                &format!("t{i}"),
                &tdir,
            ),
            "E_corr coupled (T)",
        );
        assert_eq!(b[i], sb[0], "B at r0 = {r0}: sweep vs single point");
        assert_eq!(t[i], st[0], "T at r0 = {r0}: sweep vs single point");
    }
    assert_ne!(t[0], t[1], "T identical at both r0: r0 may be ignored");
}

#[test]
fn r0_sweep_rejects_erf_and_empty() {
    let Some(tdir) = terf_dir() else { return };
    let root = workspace_root();

    for (name, body, want) in [
        (
            "erf",
            toml_for("r0_sweep = [0.75, 1.0]").replace("\"terf\"", "\"erf\""),
            "requires attenuator",
        ),
        ("empty", toml_for("r0_sweep = []"), "empty"),
        ("negative", toml_for("r0_sweep = [0.5, -1.0]"), "> 0"),
    ] {
        let path = root
            .join("target")
            .join(format!("r0_sweep_bad_{name}.toml"));
        std::fs::write(&path, &body).unwrap();
        let out = Command::new(ferric_cli_bin())
            .arg(&path)
            .current_dir(&root)
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("FERRIC_TERF_TABLE_DIR", &tdir)
            .output()
            .unwrap();
        assert!(!out.status.success(), "[{name}] should have been rejected");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(want),
            "[{name}] expected an error mentioning {want:?}, got:\n{err}"
        );
    }
}
