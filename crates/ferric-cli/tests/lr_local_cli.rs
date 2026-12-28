//! `[mp2] lr_local_fit` and `lr_propagator` through the CLI: every route that builds the
//! `rs-mp2-rpa` configuration reads both keys, and the output names what the run did.

use std::path::Path;
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// An `rs-mp2-rpa` input on butane, def2-SVP, small set 1e-2; `mp2` and `rpa` are the
/// lines added to `[mp2]` and `[rpa]` (`omega = 0.673` 1/A or an `omega_scan` among them).
fn input(mp2: &str, rpa: &str) -> String {
    let xyz = format!(
        "{}/../../testdata/molecules/alkane_4.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"def2-svp\"\n[method]\nkind = \"rs-mp2-rpa\"\n\
         [mp2]\nlr_aux_threshold = 1e-2\n{mp2}\n[rpa]\n{rpa}\n"
    )
}

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
}

fn run(name: &str, toml: &str) -> Run {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("lr_local_cli");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.toml"));
    std::fs::write(&path, toml).unwrap();
    let out = Command::new(ferric_cli_bin())
        .arg(&path)
        .current_dir(&dir)
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .expect("ferric-cli runs");
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The text of the line of `out` that starts with `label`, after the label.
fn line<'a>(out: &'a str, label: &str) -> &'a str {
    out.lines()
        .find_map(|l| l.trim().strip_prefix(label))
        .unwrap_or_else(|| panic!("no line `{label}` in:\n{out}"))
        .trim()
}

const FIT: &str = "lr_local_fit = [2.0, 3.0]";

/// A scan reads the keys of the single run: one point gives its numbers, and they are not
/// those of the global fit.
#[test]
fn a_scan_of_one_point_is_the_single_run_with_the_keys() {
    let single = run("single", &input(&format!("{FIT}\nomega = 0.673"), ""));
    let scan = run("scan", &input(&format!("{FIT}\nomega_scan = [0.673]"), ""));
    let global = run("global", &input("omega = 0.673", ""));
    for r in [&single, &scan, &global] {
        assert!(r.ok, "{}", r.stderr);
    }
    for label in ["E(dRPA, erf)", "E(dMP2, erf)", "E_corr (lr-rings)"] {
        assert_eq!(
            line(&scan.stdout, label),
            line(&single.stdout, label),
            "{label}"
        );
        assert_ne!(
            line(&single.stdout, label),
            line(&global.stdout, label),
            "{label}: the keys changed nothing"
        );
    }
}

/// The local response does not make the second-order terms of the long range on their own: the
/// text says so and the run log leaves them null, as the NaN they are inside is no number.
#[test]
fn a_term_that_was_not_computed_is_said_in_text_and_null_in_json() {
    let r = run(
        "response",
        &input(
            &format!("{FIT}\nlr_propagator = [2.0, 3.5]\nomega = 0.673"),
            "",
        ),
    );
    assert!(r.ok, "{}", r.stderr);
    assert!(!r.stdout.contains("NaN"), "NaN printed:\n{}", r.stdout);
    assert_eq!(line(&r.stdout, "E(LR-MP2, erf)"), "= not computed");
    let log = std::fs::read_to_string(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join("lr_local_cli/response.ferric.jsonl"),
    )
    .unwrap();
    let result: serde_json::Value = log
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|v| v["record"] == "result")
        .expect("a result record");
    let detail = &result["components"];
    assert!(detail["e_lr_mp2"].is_null(), "{detail}");
    for key in ["e_mp2", "e_os", "e_ss"] {
        assert!(detail["ranges"]["lr"][key].is_null(), "{key}");
    }
    assert!(detail["ranges"]["lr"]["dmp2"].is_number());
}

/// The text, the run log and the certificate name both windows, the number of times and the
/// kernel error, and say what the error is scaled by.
#[test]
fn the_windows_the_times_and_the_kernel_error_are_printed_and_logged() {
    let r = run(
        "response_report",
        &input(
            &format!("{FIT}\nlr_propagator = [2.0, 3.5]\nomega = 0.673"),
            "",
        ),
    );
    assert!(r.ok, "{}", r.stderr);
    assert_eq!(
        line(&r.stdout, "local long range:"),
        "lr_local_fit 2 to 3 A, lr_propagator 2 to 3.5 A"
    );
    let grid = line(&r.stdout, "imaginary-time grid:");
    assert!(
        grid.starts_with("12 times, kernel error ") && grid.contains("weight"),
        "{grid}"
    );
    let log = std::fs::read_to_string(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join("lr_local_cli/response_report.ferric.jsonl"),
    )
    .unwrap();
    let result: serde_json::Value = log
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|v| v["record"] == "result")
        .unwrap();
    let local = &result["components"]["local_long_range"];
    assert_eq!(local["lr_local_fit"], serde_json::json!([2.0, 3.0]));
    assert_eq!(local["lr_propagator"], serde_json::json!([2.0, 3.5]));
    assert_eq!(local["times"], 12);
    assert!(local["kernel_error"].as_f64().unwrap() < 3e-5);
    let names: Vec<String> = result["components"]["certificate"]["approximations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| format!("{}: {}", a["name"], a["detail"]))
        .collect();
    let all = names.join("\n");
    assert!(
        all.contains("local-long-range") && all.contains("lr_propagator 2 to 3.5 A"),
        "{all}"
    );
    assert!(
        all.contains("imaginary-time") && all.contains("12 times, kernel error"),
        "{all}"
    );
}
