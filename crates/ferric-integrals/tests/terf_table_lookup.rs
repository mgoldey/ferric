//! The terf/terfc table lookup, end to end through the engine constructors:
//! which directory reaches the shim, and what the two errors say.
//!
//! One test, in its own binary: the environment variable and the default
//! directory are process-wide. The order itself, with an explicit argument, is
//! unit-tested in `src/terf_tables.rs`.

use ferric_core::{basis, mol::Molecule};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ferric_integrals::terf_tables::{set_default_table_dir, table_dir, TABLE_DIR_ENV, TABLE_FILES};
use std::path::Path;

/// Both constructors' error text, `None` if both engines were made.
fn failure(prep: &PreparedBasis) -> Option<String> {
    let mut messages = Vec::new();
    for op in [Operator::terfc(2.0), Operator::terf(2.0)] {
        for made in [
            Engine::new_2e(op, prep, 0.0),
            Engine::new_3center(op, prep, prep, 0.0),
            Engine::new_2center(op, prep, 0.0),
            Engine::new_3center_deriv(op, prep, prep, 0.0),
        ] {
            messages.push(made.err().map(|e| e.to_string()));
        }
    }
    let failed = messages.iter().flatten().count();
    assert!(
        failed == 0 || failed == messages.len(),
        "the constructors disagree: {messages:?}"
    );
    for m in messages.iter().flatten() {
        assert!(m.contains("pip install \"ferric[terf]\""), "{m}");
        assert!(m.contains(TABLE_DIR_ENV), "{m}");
    }
    messages.swap_remove(0)
}

fn copy_tables(from: &Path, to: &Path) {
    for name in TABLE_FILES {
        std::fs::copy(from.join(name), to.join(name)).unwrap();
    }
}

#[test]
fn environment_beats_the_default_and_the_errors_say_what_is_wrong() {
    let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let repo = ferric_testkit::paths::workspace_root().join("terf-tables");
    let empty = tempfile::tempdir().unwrap();
    let broken = tempfile::tempdir().unwrap();

    // Nothing set.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var(TABLE_DIR_ENV) };
    assert_eq!(table_dir(), None);
    let none = failure(&prep).expect("no tables, yet an engine was made");
    assert!(none.contains("no table directory was found"), "{none}");

    // The default alone reaches the shim.
    set_default_table_dir(Some(repo.clone()));
    assert_eq!(table_dir(), Some(repo.clone()));
    assert_eq!(failure(&prep), None);

    // The variable wins, also when its directory is unusable and the default
    // is not. The tables the shim holds from the step above are not reused.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var(TABLE_DIR_ENV, empty.path()) };
    assert_eq!(table_dir().as_deref(), Some(empty.path()));
    let missing = failure(&prep).expect("the variable did not win");
    assert!(missing.contains("16_4_2.bin is missing"), "{missing}");
    assert!(
        missing.contains(&empty.path().display().to_string()),
        "{missing}"
    );
    assert!(
        !missing.contains("no table directory was found"),
        "{missing}"
    );

    // A truncated file is named as corrupt.
    copy_tables(&repo, broken.path());
    let short = std::fs::OpenOptions::new()
        .write(true)
        .open(broken.path().join("4_20_20.bin"))
        .unwrap();
    short.set_len(1000).unwrap();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var(TABLE_DIR_ENV, broken.path()) };
    let corrupt = failure(&prep).expect("a truncated table was accepted");
    assert!(corrupt.contains("4_20_20.bin is corrupt"), "{corrupt}");

    // The variable wins over an unusable default; set but empty is not set.
    set_default_table_dir(Some(empty.path().to_path_buf()));
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var(TABLE_DIR_ENV, &repo) };
    assert_eq!(failure(&prep), None);
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var(TABLE_DIR_ENV, "") };
    assert_eq!(table_dir().as_deref(), Some(empty.path()));

    // Clearing the default.
    set_default_table_dir(None);
    assert_eq!(table_dir(), None);
}
