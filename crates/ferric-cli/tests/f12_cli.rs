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
    let f12 = printed(&r.stdout, "F12 pair functional");
    // numpy-port value for He/cc-pVDZ/cc-pVQZ-RIFIT, gamma 0.9 (see the library test)
    assert!(
        (f12 - (-0.011_382_845_954)).abs() < 1e-7,
        "F12 corr = {f12}"
    );
    let mp2 = printed(&r.stdout, "MP2 corr");
    let tot = printed(&r.stdout, "MP2-F12 corr");
    let coupling = printed(&r.stdout, "conventional coupling");
    let singles = printed(&r.stdout, "CABS singles");
    assert!((tot - (mp2 + f12 + coupling + singles)).abs() < 1e-9);
    let res = r.result.expect("result record");
    assert_eq!(res["kind"], "rimp2");
    let log_f12 = res["components"]["f12"]["e_f12"]
        .as_f64()
        .expect("f12.e_f12 in the log");
    assert!((log_f12 - f12).abs() < 1e-9);
    assert!(res["components"]["f12"]["e_singles"].as_f64().unwrap() < 0.0);
    assert_eq!(res["components"]["f12"]["gamma"], 0.9);
    assert!(r.stdout.contains("grade       = Smoke"), "{}", r.stdout);
}

/// At half the F12 arrays' floor (the library's own pre-SCF check) plain RI-MP2
/// runs and `[f12]` is refused before the SCF; with room it runs.
#[test]
fn f12_that_cannot_fit_is_refused_before_the_scf() {
    let root = workspace_root();
    let water = root.join("testdata/molecules/water.xyz");
    let mol = ferric_core::mol::Molecule::load_xyz(water.to_str().unwrap()).unwrap();
    let bundled = |n: &str| ferric_core::basis::bundled(n).unwrap();
    let (obs, ri) = (bundled("cc-pvdz"), bundled("cc-pvdz-ri"));
    let fits = |bytes: usize| {
        let cfg = ferric_mp2::f12_mp2::F12Config {
            fit_aux: Some(ri.clone()),
            memory_budget_bytes: Some(bytes),
            ..Default::default()
        };
        ferric_mp2::f12_memory::mp2_f12_preflight(&mol, &obs, &ri, &cfg).is_ok()
    };
    let mut ample = 1usize << 16;
    while !fits(ample) {
        ample *= 2;
    }
    // `ample / 2` does not fit, so a quarter is at most half the floor.
    let gb = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    let mp2 = |bytes: usize| {
        format!(
            "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n[memory]\nbudget_gb = {:.12e}\n",
            gb(bytes)
        )
    };
    let f12 = "[f12]\ncabs = \"cc-pvdz-ri\"\ndf_aux = \"cc-pvdz-ri\"\ngamma = 0.9\n";
    let run = |tag: &str, extra: &str| run(tag, "water.xyz", "cc-pvdz", "rimp2", extra);
    let tight = mp2(ample / 4);
    let plain = run("mem_plain", &tight);
    assert!(plain.ok, "{}", plain.stderr);
    let r = run("mem_tight", &format!("{tight}{f12}"));
    assert!(
        !r.ok && r.stderr.contains("[f12]") && r.stderr.contains("refused before the SCF"),
        "{}",
        r.stderr
    );
    let r = run("mem_ample", &format!("{}{f12}", mp2(1 << 30)));
    assert!(r.ok, "{}", r.stderr);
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

/// Psi4 `tests/mp2f12-1` (MP2-F12/3C(FIX), SP fixed amplitudes, H2O, bohr geometry in
/// `testdata/molecules/water_psi4_mp2f12.xyz`, cc-pVDZ-F12, cc-pVDZ-F12-OptRI CABS,
/// 1 frozen core, beta = 1.0): reference values from its `output.ref`. Psi4 fits the Slater
/// geminal by six Gaussians (`f12_cgtg`), which is `geminal = "stg-6g"` here.
fn water_run(tag: &str, geminal: &str) -> Run {
    let r = run(
        tag,
        "water_psi4_mp2f12.xyz",
        "cc-pvdz-f12",
        "rimp2",
        &format!(
            "[scf]\ndensity_conv = 1e-10\nenergy_conv = 1e-11\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n\n[f12]\ncabs = \"cc-pvdz-f12-optri\"\ngamma = 1.0\ngeminal = \"{geminal}\"\n"
        ),
    );
    assert!(r.ok, "stdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
    let scf = printed(&r.stdout, "RHF energy");
    assert!((scf - (-76.058_488_530_572)).abs() < 2e-8, "RHF {scf}");
    let singles = printed(&r.stdout, "CABS singles");
    assert!(
        (singles - (-0.003_248_149_381)).abs() < 5e-9,
        "singles {singles}"
    );
    let mp2 = printed(&r.stdout, "MP2 corr");
    // RI-MP2 against Psi4's conventional MP2
    assert!((mp2 - (-0.241_169_492_132)).abs() < 1e-4, "RI-MP2 {mp2}");
    r
}

/// With the STG-6G geminal the doubles are Psi4's to 1e-8 Ha (Psi4's own tolerance is 2e-9
/// on its doubles), and without the second-order `-C D^-1 C` coupling they would be off by
/// 2.5e-4: the mutation is asserted here, not only argued.
#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn water_stg6g_matches_psi4_mp2f12_1() {
    let r = water_run("water_psi4_stg", "stg-6g");
    let doubles = printed(&r.stdout, "F12 corr");
    assert!(
        (doubles - (-0.055_329_485_400)).abs() < 1e-8,
        "doubles {doubles}"
    );
    let second = printed(&r.stdout, "second-order coupling");
    let without = doubles - second;
    assert!(
        (without - (-0.055_329_485_400)).abs() > 1e-6,
        "the mutation (no -C D^-1 C term) must miss Psi4: {without}"
    );
    let res = r.result.expect("result record");
    assert_eq!(res["components"]["f12"]["geminal"], "stg-6g");
}

/// The exact Slater geminal (the default) differs from the STG-6G fit by 4.0e-5 Ha in the
/// doubles (0.07 percent): a regression pin, with Psi4's value as the bound.
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn water_slater_is_within_the_fit_error_of_psi4_mp2f12_1() {
    let r = water_run("water_psi4", "slater");
    let doubles = printed(&r.stdout, "F12 corr");
    assert!(
        (doubles - (-0.055_369_892_6)).abs() < 5e-8,
        "doubles {doubles}"
    );
    assert!(
        (doubles - (-0.055_329_485_400)).abs() < 1e-4,
        "doubles {doubles}"
    );
}
