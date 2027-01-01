//! Messages and comments must not send readers to files that do not exist.
//!
//! The repository keeps one page in `docs/`. The published documentation is the mdBook
//! under `site/src`; messages cite `site/src/reference/validation.md` and
//! `site/src/using/quickstart.md`, which this test also checks exist.
//!
//! CLI message lines may cite no `docs/` path at all. Any Rust line under
//! `crates/`, comments included, may cite a `docs/` page only if it exists.

use std::path::{Path, PathBuf};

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

#[test]
fn no_message_cites_a_docs_path() {
    let root = workspace_root();
    let mut offenders = Vec::new();
    let mut scanned = 0usize;
    let mut files: Vec<PathBuf> = [
        "crates/ferric-cli/src/lib.rs",
        "crates/ferric-cli/src/config.rs",
        "crates/ferric-cli/src/methods.rs",
        "crates/ferric-cli/src/bin/ferric-batch.rs",
    ]
    .iter()
    .map(|rel| root.join(rel))
    .collect();
    rust_files(&root.join("crates/ferric-cli/src/config"), &mut files);
    for path in files {
        let rel = path.strip_prefix(&root).unwrap_or(&path).display();
        let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel}: {e}"));
        for (i, line) in src.lines().enumerate() {
            scanned += 1;
            if line.trim_start().starts_with("//") {
                continue;
            }
            if line.contains("docs/") || line.contains("CLAUDE.md") {
                offenders.push(format!("{rel}:{}: {}", i + 1, line.trim()));
            }
        }
    }
    assert!(scanned > 1000, "scanned only {scanned} lines");
    assert!(
        offenders.is_empty(),
        "user-facing strings cite unpublished paths (use site/src/...):\n  {}",
        offenders.join("\n  ")
    );
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
}

/// The `docs/….md` paths named in `line`.
fn cited_docs_pages(line: &str) -> Vec<&str> {
    line.match_indices("docs/")
        .filter_map(|(at, _)| {
            let rest = &line[at..];
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || "/._-".contains(c)))
                .unwrap_or(rest.len());
            let path = rest[..end].trim_end_matches('.');
            path.ends_with(".md").then_some(path)
        })
        .collect()
}

#[test]
fn a_docs_page_named_in_the_crates_exists() {
    let root = workspace_root();
    let mut files = Vec::new();
    rust_files(&root.join("crates"), &mut files);
    assert!(files.len() > 100, "scanned only {} files", files.len());
    let mut missing = Vec::new();
    for file in &files {
        // This file spells out an example path below.
        if file.ends_with("messages_cite_published_docs.rs") {
            continue;
        }
        let src =
            std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        for (i, line) in src.lines().enumerate() {
            for page in cited_docs_pages(line) {
                if !root.join(page).is_file() {
                    missing.push(format!("{}:{}: {page}", file.display(), i + 1));
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "these lines cite pages that do not exist:\n  {}",
        missing.join("\n  ")
    );
}

#[test]
fn docs_pages_are_found_in_a_line() {
    assert_eq!(
        cited_docs_pages("// see `docs/gone.md`, docs/a/b-1.md. and docs/ alone"),
        ["docs/gone.md", "docs/a/b-1.md"]
    );
}

#[test]
fn the_cited_pages_exist() {
    let root = workspace_root();
    for page in [
        "site/src/reference/validation.md",
        "site/src/using/quickstart.md",
    ] {
        assert!(
            root.join(page).is_file(),
            "{page} is cited by CLI messages but missing"
        );
    }
}
