//! LinK runs only when `[scf] k_builder` names it. Each input here has exact
//! four-centre J and K on a molecule whose integrals are too sparse for the
//! in-core store (three H2 molecules 20 Angstrom apart), which is where a
//! default could pick a builder. `FERRIC_LINK_DEBUG` makes every LinK build
//! print a `[link-debug]` line, so a LinK build anywhere in the run is seen
//! on stderr; the `link` runs show that the marker works.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

const MARK: &str = "[link-debug]";
const XYZ: &str = "6\nthree distant H2\nH 0 0 0\nH 0 0 0.74\nH 20 0 0\nH 20 0 0.75\n\
                   H 40 0 0\nH 40 0 0.76\n";

/// The workspace root at run time (a relocated nextest archive), else the
/// compile-time one.
fn workspace_root() -> PathBuf {
    let is_root = |p: &Path| p.join("examples").is_dir() && p.join("testdata").is_dir();
    let cwd = std::env::current_dir().unwrap_or_default();
    match cwd.ancestors().find(|p| is_root(p)) {
        Some(p) => p.to_path_buf(),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    }
}

/// Stderr, and whether the run log has an in-core store, of `method` with
/// `scf` added to `[scf]`.
fn run(tag: &str, method: &str, scf: &str) -> (String, bool) {
    let root = workspace_root();
    let dir = root.join("target").join("link_is_opt_in");
    std::fs::create_dir_all(&dir).unwrap();
    let file = |ext: &str| dir.join(format!("{tag}.{ext}"));
    std::fs::write(file("xyz"), XYZ).unwrap();
    let body = format!(
        "[molecule]\nxyz = {:?}\n[basis]\nname = \"sto-3g\"\n{method}\n[scf]\n{scf}\n\
         [memory]\nbudget_gb = 2\n",
        file("xyz")
    );
    std::fs::write(file("toml"), body).unwrap();
    let _ = std::fs::remove_file(file("jsonl"));
    let out = Command::new(ferric_cli_bin())
        .arg(file("toml"))
        .arg("--json")
        .arg(file("jsonl"))
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .env("FERRIC_LINK_DEBUG", "1")
        .env_remove("FERRIC_JK_DIGEST")
        .output()
        .expect("run ferric-cli");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{tag} must run:\n{err}");
    let log = std::fs::read_to_string(file("jsonl")).unwrap();
    (err, log.contains("\"eri_store\""))
}

#[test]
fn an_unset_k_builder_runs_no_link_build_in_any_task() {
    let pbe0 = "[method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE0\"\n";
    let no_df = "df_j_aux = \"\"\ndf_k_aux = \"\"\n";
    let cases = [
        ("rhf", "[method]\nkind = \"rhf\"\n".to_string(), ""),
        ("pbe0", pbe0.to_string(), no_df),
        (
            "rhf-optimize",
            "[method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\nmax_steps = 2\n".into(),
            "",
        ),
        (
            "rhf-frequencies",
            "[method]\nkind = \"rhf\"\ntask = \"frequencies\"\n".into(),
            "",
        ),
        (
            "rimp2",
            "[method]\nkind = \"rimp2\"\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n".into(),
            "jk = \"exact\"\n",
        ),
    ];
    for (tag, method, scf) in &cases {
        let (err, stored) = run(tag, method, scf);
        assert!(!stored, "{tag}: the store served it, so nothing is tested");
        assert!(!err.contains(MARK), "{tag} built LinK unasked:\n{err}");
    }
    for (tag, method, scf) in &cases[..2] {
        let named = format!("{scf}k_builder = \"link\"\n");
        let (err, _) = run(&format!("{tag}-link"), method, &named);
        assert!(err.contains(MARK), "{tag}: a named LinK must run:\n{err}");
    }
}
