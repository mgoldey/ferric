//! The method table (`crates/ferric-cli/src/methods.rs`) is the one list of
//! kinds: the unknown-kind error lists every one of them, and `run()` reaches
//! a method through its row only. The source is parsed for the second part
//! (running every kind would mean an SCF plus a correlated method per kind).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Workspace root, resolved at RUN time -- see `ccsd_dispatch.rs` for why
/// `env!("CARGO_MANIFEST_DIR")` is wrong under `cargo nextest archive`.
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

/// Every double-quoted literal in `s`.
fn quoted(s: &str) -> Vec<String> {
    s.split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

#[test]
fn unknown_kind_message_lists_every_supported_kind() {
    let msg = ferric_cli::unsupported_method_message("not-a-method");
    assert!(msg.contains("\"not-a-method\""), "{msg}");
    // Match the QUOTED token: a bare substring check would let "rimp2" pass
    // on the strength of "oo-rimp2".
    for kind in ferric_cli::SUPPORTED_METHOD_KINDS {
        assert!(
            msg.contains(&format!("\"{kind}\"")),
            "unknown-kind message omits {kind:?}: {msg}"
        );
    }
    // A local approximation is `[local]`, not a kind: the kinds that once
    // named one must stay unknown (no aliases).
    for kind in ["lmp2", "lmp2-direct", "linlccd-amplitude"] {
        assert!(
            !ferric_cli::SUPPORTED_METHOD_KINDS.contains(&kind),
            "{kind}"
        );
        assert!(!msg.contains(&format!("\"{kind}\"")), "{msg}");
    }
}

/// The source of the top-level `name` of `src`, without its comments.
fn body_of<'a>(src: &'a str, name: &str) -> Vec<&'a str> {
    let start = src
        .find(&format!("fn {name}("))
        .unwrap_or_else(|| panic!("{name} must exist"));
    let len = src[start..].find("\n}\n").expect("a top-level fn ends");
    src[start..start + len]
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect()
}

/// The method table is the only dispatch: it names every supported kind once,
/// and no function on the way to a run tests for a kind by name. A kind given
/// its own branch there would run without a row (or past the one it has).
#[test]
fn every_kind_is_dispatched_by_the_method_table_alone() {
    let read = |name: &str| {
        std::fs::read_to_string(workspace_root().join("crates/ferric-cli/src").join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"))
    };
    let table: Vec<String> = read("methods.rs")
        .split("\n    MethodEntry {\n")
        .skip(1)
        .map(|row| {
            let kind = row.lines().next().expect("a row has a first line");
            assert!(kind.trim_start().starts_with("kind: "), "{kind}");
            quoted(kind).remove(0)
        })
        .collect();
    assert_eq!(table, ferric_cli::SUPPORTED_METHOD_KINDS);
    let distinct: BTreeSet<&String> = table.iter().collect();
    assert_eq!(distinct.len(), table.len(), "a kind has two rows");

    let mut table_reads = 0;
    for (file, name) in [
        ("lib.rs", "try_run"),
        ("preflight.rs", "preflight_correlation"),
        ("preflight.rs", "preflight_local"),
        ("optimize.rs", "run_optimize"),
        ("frequencies.rs", "run_frequencies"),
        ("frequencies.rs", "run_frequencies_correlated"),
    ] {
        for line in body_of(&read(file), name) {
            table_reads += line.matches("methods::entry(").count();
            for kind in ferric_cli::SUPPORTED_METHOD_KINDS {
                assert!(
                    !line.contains(&format!("\"{kind}\"")),
                    "{name} names \"{kind}\" instead of reading its row:\n{line}"
                );
            }
        }
    }
    // Reachability: the scan saw the dispatch it is about.
    assert!(table_reads >= 6, "found {table_reads} reads of the table");
}

/// `SUPPORTED_TASKS` is the one list behind the accept check, the error text
/// and the README row; the text is pinned verbatim so behaviour is unchanged.
#[test]
fn unknown_task_message_lists_every_supported_task() {
    assert_eq!(
        ferric_cli::SUPPORTED_TASKS,
        &["energy", "optimize", "frequencies", "md"]
    );
    assert_eq!(
        ferric_cli::unsupported_task_message("minimize"),
        "unsupported method.task = \"minimize\"; expected energy, optimize, frequencies, or md"
    );
}
