//! Every fitting-basis key that takes `"accd"` runs with it, through the real
//! binary: H2 / 6-31G** (helium for F12), one input per row of
//! `ferric_cli::GENERATED_AUX_KEYS`. A key the list has and its consumer
//! refuses fails here, and so does a new row without an input.
//!
//! Where the linked libint2 takes only spherical auxiliary shells (the
//! published wheels' build), every one of these runs must end in the error
//! that says so, not in an abort.

use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;
use ferric_integrals::capability::{spherical_aux_only, SPHERICAL_AUX_ONLY};

const H2: &str = "2\n\nH 0 0 0\nH 0 0 0.74\n";
const HE: &str = "1\n\nHe 0 0 0\n";

/// `(basis, method.kind, sections)` of a run that reads `key`.
fn input(key: &str) -> (&'static str, &'static str, &'static str) {
    // The p shells give a Cartesian d fitting shell; with s shells alone the
    // set would run on every libint2.
    let g = "6-31g**";
    match key {
        "mp2.auxbasis" => (g, "rimp2", "[mp2]\nauxbasis = \"accd\"\n"),
        "rpa.auxbasis" => (g, "pdep-rpa", "[rpa]\nauxbasis = \"accd\"\n"),
        "scf.df_j_aux" => (g, "rhf", "[scf]\ndf_j_aux = \"accd\"\n"),
        "scf.df_k_aux" => (
            g,
            "rhf",
            "[scf]\ndf_j_aux = \"def2-universal-jkfit\"\ndf_k_aux = \"accd\"\n",
        ),
        "scf.jk_aux" => (g, "rimp2", "[scf]\njk = \"rijk\"\njk_aux = \"accd\"\n"),
        "scf.df_guess_aux" => (
            g,
            "rhf",
            "[scf]\ndf_guess = true\ndf_guess_aux = \"accd\"\n",
        ),
        "scf.df_increments_aux" => (
            g,
            "rhf",
            "[scf]\ndf_increments = true\ndf_increments_aux = \"accd\"\n",
        ),
        "scf.ladder.df_j_aux" => (g, "rhf", "[[scf.ladder]]\ndf_j_aux = \"accd\"\n"),
        "scf.ladder.df_k_aux" => (
            g,
            "rhf",
            "[[scf.ladder]]\ndf_j_aux = \"def2-universal-jkfit\"\ndf_k_aux = \"accd\"\n",
        ),
        "cas.auxbasis" => (
            g,
            "casscf",
            "[cas]\nn_active = 2\nn_elec_active = [1, 1]\nintegrals = \"ri\"\nauxbasis = \"accd\"\n",
        ),
        "opmp3.auxbasis" => (
            g,
            "opmp3",
            "[opmp3]\nintegrals = \"ri\"\nauxbasis = \"accd\"\n",
        ),
        "f12.df_aux" => (
            "cc-pvdz",
            "rimp2",
            "[f12]\ngamma = 1.0\ncabs = \"cc-pvqz-rifit\"\ndf_aux = \"accd\"\n",
        ),
        other => panic!("{other} takes a generated set; add an input that reads it"),
    }
}

/// The run of `input(key)`: `(succeeded, stderr, run log)`.
fn run(key: &str) -> (bool, String, String) {
    let tag = key.replace('.', "_");
    let dir = std::env::temp_dir().join(format!("ferric-gen-aux-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (basis, kind, sections) = input(key);
    let geometry = if key == "f12.df_aux" { HE } else { H2 };
    std::fs::write(dir.join("mol.xyz"), geometry).unwrap();
    let text = format!(
        "[molecule]\nxyz = \"mol.xyz\"\n[basis]\nname = \"{basis}\"\n\
         [method]\nkind = \"{kind}\"\n{sections}[output]\njson = \"run.jsonl\"\n"
    );
    std::fs::write(dir.join("in.toml"), text).unwrap();
    let out = Command::new(ferric_cli_bin())
        .arg("in.toml")
        .current_dir(&dir)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .unwrap();
    let log = std::fs::read_to_string(dir.join("run.jsonl")).unwrap_or_default();
    std::fs::remove_dir_all(&dir).unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.success(), stderr, log)
}

#[test]
fn every_key_that_takes_a_generated_set_runs_with_it() {
    let mut problems = Vec::new();
    for key in ferric_cli::GENERATED_AUX_KEYS {
        if key.starts_with("f12.") && ferric_integrals::libint_g12_max_am().is_none() {
            continue;
        }
        let (ok, stderr, log) = run(key);
        if spherical_aux_only() {
            if ok || !stderr.contains(SPHERICAL_AUX_ONLY) {
                problems.push(format!("{key}: no refusal by name\n{stderr}"));
            }
        } else if !ok {
            problems.push(format!("{key}: {stderr}"));
        } else if !log.contains("\"generated_aux\"") {
            problems.push(format!("{key}: the run log does not name the set"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
