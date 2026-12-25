//! The in-core integrals of the reference SCF (`[scf] eri = "auto"`) do not
//! count against the stage that follows it.
//!
//! Each case runs at a budget that holds the stage but not the stage and the
//! integrals together. HOW THIS FAILS IF BROKEN: a stage that plans beside the
//! integrals is refused after the SCF.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Bytes of the integrals of water / 6-31G: 91 function pairs, packed.
const STORE: usize = 91 * 92 / 2 * 8;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("ferric-cli is two levels below the workspace root")
        .to_path_buf()
}

/// Water / 6-31G at a budget of `budget` bytes: the numbers with six or more
/// decimals it printed (residuals, printed with an exponent, are rounding), or
/// its error, and everything it printed.
fn run(tag: &str, kind: &str, body: &str, budget: usize) -> (Result<Vec<String>, String>, String) {
    let root = workspace_root();
    let input = root.join("target").join(format!("post_scf_{tag}.toml"));
    // Half a byte up: the conversion to bytes truncates.
    let gib = (budget as f64 + 0.5) / (1u64 << 30) as f64;
    std::fs::write(
        &input,
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"6-31g\"\n\
             [method]\nkind = \"{kind}\"\n{body}[memory]\nbudget_gb = {gib:.17e}\n"
        ),
    )
    .unwrap();
    let out = Command::new(ferric_cli_bin())
        .args([input.to_str().unwrap(), "--no-json"])
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .env_remove("FERRIC_MEM_BUDGET_GB")
        .output()
        .expect("run the ferric binary");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let numbers = stdout
        .split_whitespace()
        .filter(|w| !w.contains('e'))
        .filter(|w| w.split_once('.').is_some_and(|(_, d)| d.len() >= 6))
        .filter(|w| w.parse::<f64>().is_ok())
        .map(str::to_string)
        .collect();
    let result = if out.status.success() {
        Ok(numbers)
    } else {
        Err(stderr.clone())
    };
    (result, stdout + &stderr)
}

#[test]
fn a_stage_after_the_scf_has_the_whole_budget() {
    const MP2: &str = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let cases = [
        ("tda", "tda", "[tddft]\nsolver = \"dense\"\n", 190_000),
        ("tddft", "tddft", "[tddft]\nsolver = \"dense\"\n", 295_000),
        (
            "davidson",
            "tddft",
            "[tddft]\nsolver = \"davidson\"\n",
            228_000,
        ),
        ("mp3", "mp3", MP2, 235_000),
        ("ccsd", "ccsd", MP2, 385_000),
        ("linlccd", "linlccd", MP2, 170_000),
        ("rpax", "rpax", "", 205_000),
    ];
    for (tag, kind, body, budget) in cases {
        let (ample, _) = run(tag, kind, body, 1 << 27);
        let (tight, printed) = run(tag, kind, body, budget);
        assert!(printed.contains("in-core four-centre"), "{tag}: vacuous");
        let tight = tight.unwrap_or_else(|e| panic!("{tag} refused at {budget} bytes:\n{e}"));
        let ample = ample.unwrap();
        assert!(ample.len() > 1, "{tag}: no numbers read");
        assert_eq!(tight, ample, "{tag}");
        // The budget is inside the window: it cannot hold the integrals too.
        let (short, _) = run(tag, kind, body, budget - STORE);
        assert!(short.is_err(), "{tag}: vacuous, runs without {STORE} bytes");
    }
}
