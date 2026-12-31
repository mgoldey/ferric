//! Locations in the checkout, independent of the test's working directory.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The repository root (the directory holding the workspace `Cargo.toml`).
pub fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

/// `<workspace>/testdata/<rel>`.
pub fn testdata(rel: &str) -> PathBuf {
    workspace_root().join("testdata").join(rel)
}

/// Point the terf/terfc table engine (`FERRIC_TERF_TABLE_DIR`) at the
/// committed `terf-tables/` unless the variable is already set, and return the
/// directory. Panics, never skips, when it has no tables.
pub fn use_terf_tables() -> PathBuf {
    use_terf_tables_in(&workspace_root())
}

/// [`use_terf_tables`] for a test that finds the checkout itself: `root` is
/// the directory that holds `terf-tables/`. The first call in a process wins.
pub fn use_terf_tables_in(root: &Path) -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let var = "FERRIC_TERF_TABLE_DIR";
        let set = std::env::var_os(var).map(PathBuf::from);
        let dir = set.clone().unwrap_or_else(|| root.join("terf-tables"));
        assert!(
            dir.join("16_4_2.bin").is_file(),
            "no terfc tables in {}: they are committed, so unset {var} to use the \
             checkout's, and restore missing files with `git checkout -- terf-tables`",
            dir.display()
        );
        if set.is_none() {
            // SAFETY: one test per process under nextest, which is how CI runs them.
            unsafe { std::env::set_var(var, &dir) };
        }
        dir
    })
    .clone()
}
