//! Locations in the checkout, independent of the test's working directory.

use std::path::PathBuf;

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
/// committed `terf-tables/` unless the variable is already set. Panics, never
/// skips, when the directory has no tables.
pub fn use_terf_tables() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let var = "FERRIC_TERF_TABLE_DIR";
        let set = std::env::var_os(var).map(PathBuf::from);
        let dir = set
            .clone()
            .unwrap_or_else(|| workspace_root().join("terf-tables"));
        assert!(
            dir.join("16_4_2.bin").is_file(),
            "no terfc tables in {}",
            dir.display()
        );
        if set.is_none() {
            std::env::set_var(var, &dir);
        }
    });
}
