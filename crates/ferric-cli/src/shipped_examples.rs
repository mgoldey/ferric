//! The layout of `examples/`: every `method.kind` has a folder of small inputs
//! in `examples/methods/`, with the variants the kind supports, and every
//! small input has a row in the table of energies that `examples/Makefile`
//! checks. That each file parses is `all_shipped_examples_parse`.

use super::doc_tests::repo_root;
use super::load_config;
use crate::methods::{self, METHODS};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ferric_core::capability::OPEN_SHELL_ENERGY_KINDS;

/// Every TOML file below `dir`, at any depth.
pub(super) fn tomls_below(dir: &Path) -> Vec<PathBuf> {
    files_below(dir, "toml")
}

fn files_below(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(files_below(&path, ext));
        } else if path.extension().is_some_and(|e| e == ext) {
            out.push(path);
        }
    }
    out.sort();
    out
}

/// Each kind has `minimal.toml`, `python.py`, and one input for each of the
/// other things it can do; a file the kind does not support is reported too.
#[test]
fn every_method_kind_has_its_small_examples() {
    let dir = repo_root().join("examples/methods");
    let mut problems = Vec::new();
    for m in METHODS {
        let folder = dir.join(m.kind);
        // The minimal input of uhf and rohf is an open-shell molecule already.
        let open = OPEN_SHELL_ENERGY_KINDS.contains(&m.kind) && m.solver.is_none();
        let files = [
            ("minimal.toml", true, "energy"),
            ("open-shell.toml", open, "energy"),
            ("optimize.toml", m.optimize.is_some(), "optimize"),
            ("frequencies.toml", m.frequencies.is_some(), "frequencies"),
        ];
        for (name, wanted, task) in files {
            let path = folder.join(name);
            let shown = format!("methods/{}/{name}", m.kind);
            if path.is_file() != wanted {
                let what = if wanted {
                    "is missing"
                } else {
                    "is not supported"
                };
                problems.push(format!("{shown} {what}"));
                continue;
            }
            if !wanted {
                continue;
            }
            match load_config(path.to_str().unwrap()) {
                Ok(cfg) => {
                    if cfg.method.kind != m.kind || cfg.method.task != task {
                        problems.push(format!("{shown} runs another kind or task"));
                    }
                    if name == "open-shell.toml" && cfg.molecule.multiplicity < 2 {
                        problems.push(format!("{shown} is a closed-shell molecule"));
                    }
                }
                Err(e) => problems.push(format!("{shown}: {e}")),
            }
        }
        if !folder.join("python.py").is_file() {
            problems.push(format!("methods/{}/python.py is missing", m.kind));
        }
    }
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if methods::find(&name).is_none() {
            problems.push(format!("methods/{name} is not a method.kind"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// `examples/expected.txt` has one row for each small input and each Python
/// script, and no other.
#[test]
fn every_small_example_has_an_expected_energy() {
    let dir = repo_root().join("examples");
    let below = |ext, dirs: &[&str]| -> Vec<PathBuf> {
        let files = dirs.iter().flat_map(|d| files_below(&dir.join(d), ext));
        files.collect()
    };
    let mut files = below("toml", &["methods", "approximations"]);
    files.extend(below("py", &["methods", "python"]));
    let inputs: BTreeSet<String> = files
        .into_iter()
        .map(|p| {
            let name = p.strip_prefix(&dir).unwrap().with_extension("");
            name.to_str().unwrap().to_string()
        })
        .collect();
    let table = std::fs::read_to_string(dir.join("expected.txt")).unwrap();
    let mut rows = BTreeSet::new();
    for line in table.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        let number = |i: usize| words.get(i).and_then(|w| w.parse::<f64>().ok());
        assert!(
            number(1).is_some() && number(2).is_some_and(|t| t > 0.0) && words.len() > 3,
            "expected.txt: not `name value tolerance label`: {line}"
        );
        assert!(rows.insert(words[0].to_string()), "two rows: {line}");
    }
    assert_eq!(
        inputs, rows,
        "small inputs and scripts, against the rows of expected.txt"
    );
}
