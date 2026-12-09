//! `[optimize] resume` through the real CLI binary, with a REAL kill: the
//! process is SIGKILLed once its resume file records step 2 or later, then the
//! same input is run again. The resumed run's `run_end` must carry the same
//! energy, step count and final coordinates as an uninterrupted run (bitwise,
//! since `scf_warm_start = false`). Also checks the always-on per-step
//! `geom_step` records and the `<stem>.opt.xyz` last geometry.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

const XYZ: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 1.15 0.30\nH 0.0 -1.10 0.35\n";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "ferric-geom-resume-cli-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write `water.xyz` and `opt.toml` into `dir`; return the TOML path.
fn input(dir: &Path) -> PathBuf {
    let xyz = dir.join("water.xyz");
    std::fs::write(&xyz, XYZ).unwrap();
    let toml = dir.join("opt.toml");
    std::fs::write(
        &toml,
        format!(
            "[molecule]\nxyz = \"{}\"\n\n[basis]\nname = \"sto-3g\"\n\n[method]\nkind = \"rhf\"\n\
             task = \"optimize\"\n\n[scf]\nenergy_conv = 1e-10\ndensity_conv = 1e-8\n\n\
             [optimize]\ntrust_radius = 0.15\nscf_warm_start = false\nresume = true\n",
            xyz.display()
        ),
    )
    .unwrap();
    toml
}

fn run(toml: &Path) -> std::process::Output {
    Command::new(ferric_cli_bin())
        .arg(toml)
        .current_dir(toml.parent().unwrap())
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .unwrap()
}

fn records(log: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

fn run_end(log: &Path) -> serde_json::Value {
    records(log)
        .into_iter()
        .rev()
        .find(|r| r["record"] == "run_end")
        .expect("no run_end record")
}

/// The resume file's step counter, when the file is complete and parses.
fn resume_step(path: &Path) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    v["body"]["state"]["step_idx"].as_u64()
}

#[test]
fn a_killed_cli_optimization_resumes_to_the_uninterrupted_result() {
    let a = scratch("ref");
    let toml_a = input(&a);
    let out = run(&toml_a);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let log_a = a.join("opt.ferric.jsonl");
    let end_a = run_end(&log_a);
    assert_eq!(end_a["converged"], true, "{end_a}");

    // Always-on outputs: one geom_step per evaluated point, last geometry.
    let steps: Vec<_> = records(&log_a)
        .into_iter()
        .filter(|r| r["record"] == "geom_step")
        .collect();
    assert!(steps.len() >= 3, "{} geom_step records", steps.len());
    assert!(steps
        .iter()
        .all(|r| r["coords_bohr"].as_array().map(Vec::len) == Some(9)));
    let xyz = std::fs::read_to_string(a.join("opt.opt.xyz")).unwrap();
    assert!(xyz.starts_with("3\n"), "{xyz}");
    assert!(a.join("opt.opt-resume.json").exists());

    // The same input in another directory, killed after step 2.
    let b = scratch("kill");
    let toml_b = input(&b);
    let resume = b.join("opt.opt-resume.json");
    let mut child = Command::new(ferric_cli_bin())
        .arg(&toml_b)
        .current_dir(&b)
        .env("OPENBLAS_NUM_THREADS", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    let killed_at = loop {
        if let Some(k) = resume_step(&resume).filter(|&k| k >= 2) {
            child.kill().unwrap();
            break Some(k);
        }
        if child.try_wait().unwrap().is_some() || t0.elapsed() > Duration::from_secs(300) {
            break None;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let status = child.wait().unwrap();
    let Some(k) = killed_at else {
        panic!("the run finished ({status}) before step 2 was seen; nothing was interrupted")
    };
    eprintln!("killed at step {k} ({status})");
    assert!(!status.success());

    let out = run(&toml_b);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("Resuming"), "{stdout}");
    let end_b = run_end(&b.join("opt.ferric.jsonl"));
    for key in ["energy", "converged", "steps", "final_coords_bohr"] {
        assert_eq!(end_a.get(key), end_b.get(key), "{key}: {end_a} vs {end_b}");
    }
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}
