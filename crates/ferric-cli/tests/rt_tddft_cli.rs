//! `method.kind = "rt-tddft"` through the CLI binary: the outputs of a short
//! kick run and the refusals that must come before the SCF.

use std::path::PathBuf;
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// A fresh directory for one test's input and outputs.
fn scratch(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("rt_tddft_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn run(dir: &std::path::Path, extra: &str) -> std::process::Output {
    std::fs::write(dir.join("h2.xyz"), "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n").unwrap();
    let input = format!(
        "[molecule]\nxyz = \"h2.xyz\"\n[basis]\nname = \"sto-3g\"\n\
         [method]\nkind = \"rt-tddft\"\n{extra}"
    );
    std::fs::write(dir.join("in.toml"), input).unwrap();
    Command::new(ferric_cli_bin())
        .arg("in.toml")
        .current_dir(dir)
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .unwrap()
}

#[test]
fn a_kick_run_writes_the_series_and_the_spectrum() {
    let dir = scratch("kick");
    let out = run(
        &dir,
        "[rt]\ndt = 0.2\nn_steps = 100\ncsv = \"t.csv\"\nspectrum_csv = \"s.csv\"\n",
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("Absorption along the kick"), "{stdout}");
    let (_, certificate) = stdout
        .rsplit_once("\ncertificate\n")
        .expect("a certificate");
    assert!(
        certificate.contains("dt = 0.2 au, 100 steps"),
        "{certificate}"
    );
    let series = std::fs::read_to_string(dir.join("t.csv")).unwrap();
    assert_eq!(series.lines().count(), 102);
    let spectrum = std::fs::read_to_string(dir.join("s.csv")).unwrap();
    assert_eq!(spectrum.lines().count(), 2002);
}

#[test]
fn density_cubes_are_written_and_listed() {
    let dir = scratch("cubes");
    let out = run(
        &dir,
        "[rt]\nn_steps = 5\ndensity_cubes = \"d\"\ndensity_every = 2\ncube_spacing = 0.8\n",
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = "3 density cubes: d_density_000000.cube to d_density_000004.cube";
    assert!(stdout.contains(line), "{stdout}");
    for step in [0, 2, 4] {
        assert!(dir.join(format!("d_density_{step:06}.cube")).is_file());
    }
}

#[test]
fn unsupported_inputs_are_refused() {
    let dir = scratch("refusals");
    for (extra, needle) in [
        ("[dft]\nfunctional = \"TPSS\"\n", "meta-GGA"),
        ("[dft]\nfunctional = \"HSE06\"\n", "range-separated"),
        ("[rt]\nfield = \"cw\"\n", "needs amplitude"),
        (
            "[rt]\nfield = \"off\"\nspectrum_csv = \"s.csv\"\n",
            "delta kick",
        ),
        ("[rt]\nstepz = 3\n", "stepz"),
        (
            "[rt]\nstrength = 0.0\nspectrum_csv = \"s.csv\"\n",
            "nonzero strength",
        ),
        ("[rt]\ndensity_every = 5\n", "needs density_cubes"),
        (
            "[rt]\ndensity_cubes = \"no/such/d\"\n",
            "no/such is not a directory",
        ),
        ("[rt]\nn_omega = 0\n", "n_omega must be at least 2"),
        ("[rt]\nomega_max = -1.0\n", "omega_max must be positive"),
        ("[rt]\ndamping = nan\n", "damping must not be negative"),
    ] {
        let out = run(&dir, extra);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.status.success(), "{extra}: accepted\n{text}");
        assert!(text.contains(needle), "{extra}: {text}");
    }
}
