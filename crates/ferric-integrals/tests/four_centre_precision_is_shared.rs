//! Every four-centre engine of the library takes the shared precision,
//! `engine_pool::eri_precision()`.
//!
//! A second value written at a call site is a wrong number that no other test
//! may notice: gradients, Hessians and polarizabilities ran at 1e-14 while the
//! energy ran at 1e-20, which left n-butane's HF gradient 7.6e-12 Ha/Bohr off.
//! Some sites move their result too little to measure (the MP2 Z-vector by
//! 1.8e-13), so this test reads the source.

use std::path::{Path, PathBuf};

/// The constructors whose LAST argument is a four-centre precision.
const CONSTRUCTORS: [&str; 5] = [
    "Engine::new_2e(",
    "Engine::new_2e_geminal(",
    "Engine::new_2e_deriv(",
    "Engine::new_2e_deriv2(",
    "EnginePool::new(",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The last argument of the call whose `(` ends at `start`, or `None` when the
/// parenthesis never closes.
fn last_argument(src: &str, start: usize) -> Option<&str> {
    let (mut depth, mut last) = (1, start);
    let mut argument = "";
    for (i, c) in src[start..].char_indices() {
        let at = start + i;
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth == 0 || (depth == 1 && c == ',') {
            let arg = src[last..at].trim();
            if !arg.is_empty() {
                argument = arg;
            }
            last = at + 1;
        }
        if depth == 0 {
            return Some(argument);
        }
    }
    None
}

/// `(line, argument)` of every four-centre precision written as a number, in
/// the code before the file's test module; comment lines are skipped.
fn literal_precisions(src: &str) -> (usize, Vec<(usize, String)>) {
    let code = src.split("#[cfg(test)]\nmod ").next().unwrap();
    let (mut calls, mut found) = (0, Vec::new());
    for name in CONSTRUCTORS {
        for (i, _) in code.match_indices(name) {
            let line_start = code[..i].rfind('\n').map_or(0, |n| n + 1);
            if code[line_start..i].trim_start().starts_with("//") {
                continue;
            }
            calls += 1;
            let arg = last_argument(code, i + name.len()).expect("unclosed call");
            if arg.starts_with(|c: char| c.is_ascii_digit()) {
                found.push((code[..i].matches('\n').count() + 1, arg.to_string()));
            }
        }
    }
    (calls, found)
}

#[test]
fn no_four_centre_engine_has_its_own_precision() {
    let old = "let e = Engine::new_2e_deriv(\n    op,\n    prep,\n    1e-14,\n)?;\n";
    assert_eq!(literal_precisions(old).1, [(1, "1e-14".to_string())]);
    let new = "Engine::new_2e_deriv(op, f(a, 1.0), eri_precision())";
    assert_eq!(literal_precisions(new), (1, vec![]));

    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates).unwrap() {
        let src = entry.unwrap().path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let (mut calls, mut bad) = (0, Vec::new());
    for file in &files {
        // `foo/tests.rs` is the test module of `foo.rs`.
        if file.ends_with("tests.rs") {
            continue;
        }
        let (n, found) = literal_precisions(&std::fs::read_to_string(file).unwrap());
        calls += n;
        bad.extend(
            found
                .into_iter()
                .map(|(line, arg)| format!("{}:{line}: {arg}", file.display())),
        );
    }
    // The J/K builders, derivatives, response and stored tensors: 40 at the
    // time of writing. A scan that finds none reads the wrong directory.
    assert!(calls >= 20, "found only {calls} four-centre engines");
    assert!(
        bad.is_empty(),
        "use ferric_integrals::engine_pool::eri_precision():\n{}",
        bad.join("\n")
    );
}
