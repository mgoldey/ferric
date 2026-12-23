//! `[scf] jk_digest` on the two gradient routes that re-solve their
//! reference at each geometry from reduced settings: the RI-MP2 family
//! (`rimp2`, through `ScfJk::jk_digest`) and `pdep-rpa` (through
//! `RpaGradientRoute::jk_digest`), `task = "optimize"`. Both runs are
//! accepted (PR #717 refused the key here), and the key reaches every exact
//! SCF of the run: config `legacy` logs bitwise the SCF energies of an unset
//! config under `FERRIC_JK_DIGEST=legacy`, and config `pair` logs different
//! last bits that agree to roundoff.
//!
//! The four-centre reference of a small molecule normally runs on the
//! in-core ERI store, which no digest reaches, and these routes do not read
//! `[scf] eri`. So the runs use water / aug-cc-pVDZ (41 functions, a 3.0 MB
//! store) under `[memory] budget_gb = 0.008`: the store exceeds the quarter of
//! the budget `eri = "auto"` allows it (`incore_jk::AUTO_BUDGET_DIVISOR`), J/K
//! is built direct, and the correlation part still fits. `run_env` checks in
//! the run log that no store was built, so a change of that rule fails here by
//! name and not as "config pair is bitwise legacy". On the store the keys do
//! nothing, and the run says so (`a_key_the_store_makes_idle_is_named`).
//!
//! The same holds for `[scf] gc_kernel` (`ScfJk::gc_kernel`,
//! `RpaGradientRoute::gc_kernel`), whose reference runs the
//! contraction-rotated walk the kernel acts on.
//!
//! `rimp2` names `jk = "exact"` so its gradient route is four-centre (an
//! omitted `jk` is RI-JK, on which the digest is inert); the last test
//! checks that `jk_digest` does not move an omitted `jk` off that RI-JK
//! default. Dropping the CLI's lowering on either route makes the
//! per-geometry SCFs of config `legacy` run `pair`, and the first assert of
//! `check` fails.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// The workspace root at RUN time: the nearest ancestor of the current
/// directory that looks like it (a relocated nextest archive runs from an
/// extracted copy, where the compile-time `CARGO_MANIFEST_DIR` does not
/// exist), else the compile-time path (as `full_examples_anchor` does).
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
        .and_then(Path::parent)
        .expect("ferric-cli manifest dir should be workspace_root/crates/ferric-cli")
        .to_path_buf()
}

/// The input of `kind` with `[scf]` body `scf`, on the direct route.
fn input(kind: &str, scf: &str) -> String {
    input_in(kind, scf, "aug-cc-pvdz", 0.008)
}

/// The input of `kind` with `[scf]` body `scf`, in `basis` under `budget_gb`.
fn input_in(kind: &str, scf: &str, basis: &str, budget_gb: f64) -> String {
    let section = match kind {
        "rimp2" => "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
        _ => "[rpa]\nauxbasis = \"cc-pvdz-ri\"\nn_quad = 4\n",
    };
    format!(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"{basis}\"\n\
         [method]\nkind = \"{kind}\"\ntask = \"optimize\"\n[scf]\n{scf}{section}\
         [memory]\nbudget_gb = {budget_gb}\n[optimize]\nmax_steps = 2\n"
    )
}

/// Run `body` with `FERRIC_JK_DIGEST = env` (unset when `None`) and return
/// the run log's records.
fn run(tag: &str, body: &str, env: Option<&str>) -> Vec<serde_json::Value> {
    match env {
        Some(v) => run_env(tag, body, &[("FERRIC_JK_DIGEST", v)]),
        None => run_env(tag, body, &[]),
    }
}

/// Run `body` with the variables `envs` (`FERRIC_JK_DIGEST` and
/// `FERRIC_GC_KERNEL` unset unless named) and return the run log's records.
/// The run must build no in-core ERI store.
fn run_env(tag: &str, body: &str, envs: &[(&str, &str)]) -> Vec<serde_json::Value> {
    let records = run_any(tag, body, envs);
    assert!(
        !records.iter().any(|r| r["record"] == "eri_store"),
        "{tag}: J/K came from the in-core store, which the key does not reach"
    );
    records
}

/// [`run_env`] on whatever J/K route the input takes.
fn run_any(tag: &str, body: &str, envs: &[(&str, &str)]) -> Vec<serde_json::Value> {
    let root = workspace_root();
    let dir = root.join("target");
    std::fs::create_dir_all(&dir).expect("create target/");
    let toml = dir.join(format!("jk_digest_route_{tag}.toml"));
    let log = dir.join(format!("jk_digest_route_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log);
    std::fs::write(&toml, body).expect("write temp toml");
    let mut cmd = Command::new(ferric_cli_bin());
    cmd.arg(&toml)
        .arg("--json")
        .arg(&log)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .env_remove("FERRIC_JK_DIGEST")
        .env_remove("FERRIC_GC_KERNEL");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("failed to run ferric-cli");
    assert!(
        out.status.success(),
        "{tag} must run.\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read_to_string(&log)
        .expect("run log")
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .collect()
}

/// One SCF of a run log.
struct Scf {
    /// It starts after an `ri_j_tensor` record: the density-fitted starting
    /// guess, which builds no four-centre J/K and so has no use for either key.
    fitted: bool,
    /// Its `scf_iter` energies, in order.
    energies: Vec<f64>,
}

/// The SCFs of `records` up to `run_end`, in order (the iteration number
/// starts again with each one). The SCF an `rimp2` run logs after `run_end`,
/// for its certificate, does not go through the gradient route: it shows the
/// key even if that route drops it.
fn scfs_of(tag: &str, records: &[serde_json::Value]) -> Vec<Scf> {
    let mut scfs: Vec<Scf> = Vec::new();
    let mut last = u64::MAX;
    let mut fitted = false;
    for r in records.iter().take_while(|r| r["record"] != "run_end") {
        if r["record"] == "ri_j_tensor" {
            fitted = true;
        }
        if r["record"] != "scf_iter" {
            continue;
        }
        let iter = r["iter"].as_u64().expect("scf_iter iter");
        if scfs.is_empty() || iter <= last {
            scfs.push(Scf {
                fitted: std::mem::take(&mut fitted),
                energies: Vec::new(),
            });
        }
        last = iter;
        let energy = r["energy"].as_f64().expect("scf_iter energy");
        scfs.last_mut().expect("an open SCF").energies.push(energy);
    }
    assert!(!scfs.is_empty(), "{tag}: no scf_iter records");
    scfs
}

/// [`run`], then [`scfs_of`].
fn scfs(tag: &str, body: &str, env: Option<&str>) -> Vec<Scf> {
    scfs_of(tag, &run(tag, body, env))
}

fn bits(scfs: &[Scf]) -> Vec<Vec<u64>> {
    scfs.iter()
        .map(|scf| scf.energies.iter().map(|x| x.to_bits()).collect())
        .collect()
}

/// `a` and `b` agree to roundoff, and differ in the last bits in every
/// four-centre SCF of the run.
fn assert_every_exact_scf_moves(what: &str, a: &[Scf], b: &[Scf]) {
    let shape = |scfs: &[Scf]| {
        let f = |s: &Scf| (s.fitted, s.energies.len());
        scfs.iter().map(f).collect::<Vec<_>>()
    };
    assert_eq!(
        shape(a),
        shape(b),
        "{what}: SCF stages or iterations differ"
    );
    let moved: Vec<usize> = bits(a)
        .iter()
        .zip(&bits(b))
        .zip(a)
        .filter(|(_, scf)| !scf.fitted)
        .map(|((x, y), _)| x.iter().zip(y).filter(|(p, q)| p != q).count())
        .collect();
    eprintln!("{what}: energies that differ, per exact SCF: {moved:?}");
    // One reference per geometry, and `max_steps = 2` visits three.
    assert!(moved.len() >= 3, "{what}: {} exact SCFs", moved.len());
    assert!(
        moved.iter().all(|&n| n > 0),
        "{what}: an exact SCF is bitwise the same: {moved:?}"
    );
    let all = |scfs: &[Scf]| -> Vec<f64> {
        let e = scfs.iter().flat_map(|s| s.energies.iter().copied());
        e.collect()
    };
    for (x, y) in all(a).into_iter().zip(all(b)) {
        assert!(x.is_finite(), "{what}: {x}");
        assert!((x - y).abs() <= 1e-10 * y.abs(), "{what}: {x:e} vs {y:e}");
    }
}

fn check(kind: &str, exact: &str) {
    let legacy = scfs(
        &format!("{kind}_legacy"),
        &input(kind, &format!("{exact}jk_digest = \"legacy\"\n")),
        None,
    );
    let env_legacy = scfs(
        &format!("{kind}_env_legacy"),
        &input(kind, exact),
        Some("legacy"),
    );
    let pair = scfs(
        &format!("{kind}_pair"),
        &input(kind, &format!("{exact}jk_digest = \"pair\"\n")),
        None,
    );
    assert_eq!(
        bits(&legacy),
        bits(&env_legacy),
        "{kind}: config legacy is not the unset config under FERRIC_JK_DIGEST=legacy"
    );
    assert_every_exact_scf_moves(&format!("{kind}, digest pair vs legacy"), &pair, &legacy);
}

/// `[scf] gc_kernel` reaches every exact SCF of the run the same way (the
/// reference runs the rotated walk the kernel acts on): config `auto` logs
/// bitwise the SCF energies of an unset config under `FERRIC_GC_KERNEL=auto`,
/// config `off` logs different last bits that agree to roundoff. An unset
/// kernel is `auto`, so only `off` shows that the key arrives.
fn check_kernel(kind: &str, exact: &str) {
    let body = |v: &str| input(kind, &format!("{exact}{v}"));
    let tag = |t: &str| format!("{kind}_gck_{t}");
    let auto = scfs_of(
        &tag("auto"),
        &run_env(&tag("auto"), &body("gc_kernel = \"auto\"\n"), &[]),
    );
    let env_auto = scfs_of(
        &tag("env_auto"),
        &run_env(&tag("env_auto"), &body(""), &[("FERRIC_GC_KERNEL", "auto")]),
    );
    let off = scfs_of(
        &tag("off"),
        &run_env(&tag("off"), &body("gc_kernel = \"off\"\n"), &[]),
    );
    assert_eq!(
        bits(&auto),
        bits(&env_auto),
        "{kind}: config auto is not the unset config under FERRIC_GC_KERNEL=auto"
    );
    assert_every_exact_scf_moves(&format!("{kind}, kernel auto vs off"), &auto, &off);
}

#[test]
fn gc_kernel_reaches_the_rimp2_optimize_scfs() {
    check_kernel("rimp2", "jk = \"exact\"\n");
}

#[test]
fn gc_kernel_reaches_the_pdep_rpa_optimize_scfs() {
    check_kernel("pdep-rpa", "");
}

#[test]
fn jk_digest_reaches_the_rimp2_optimize_scfs() {
    check("rimp2", "jk = \"exact\"\n");
}

#[test]
fn jk_digest_reaches_the_pdep_rpa_optimize_scfs() {
    check("pdep-rpa", "");
}

/// `jk_digest` does not change the J/K route: an `rimp2` optimize with `jk`
/// omitted logs the RI-JK default (`scf_jk = "rijk"` on the matched set)
/// with and without the key, and since every J/K build of that route is
/// fitted the digest is inert there: the SCF energies are bitwise one run.
#[test]
fn jk_digest_keeps_the_omitted_rijk_route() {
    // RI-JK builds no store at any budget, so nothing here needs a small one.
    let on = |scf: &str| input_in("rimp2", scf, "6-31g", 2.0);
    let unset = run("rimp2_rijk_unset", &on(""), None);
    let set = run("rimp2_rijk_pair", &on("jk_digest = \"pair\"\n"), None);
    let route = |r: &[serde_json::Value]| {
        let start = r
            .iter()
            .find(|x| x["record"] == "run_start")
            .expect("run_start");
        (
            start["config"]["scf_jk"].clone(),
            start["config"]["jk_aux"].clone(),
        )
    };
    assert_eq!(
        route(&unset),
        ("rijk".into(), "def2-universal-jkfit".into())
    );
    assert_eq!(route(&set), route(&unset));
    assert_eq!(bits(&scfs_of("set", &set)), bits(&scfs_of("unset", &unset)));
}

/// On the in-core store neither key acts: the run says so once for each, by
/// name, and a run without them says nothing.
#[test]
fn a_key_the_store_makes_idle_is_named() {
    let idle = |tag: &str, scf: &str| {
        let r = run_any(tag, &input_in("pdep-rpa", scf, "6-31g", 2.0), &[]);
        assert!(r.iter().any(|x| x["record"] == "eri_store"), "{tag}");
        r.iter()
            .filter(|x| x["record"] == "warning" && x["kind"] == "key_idle_on_eri_store")
            .map(|x| x["text"].as_str().expect("warning text").to_string())
            .collect::<Vec<_>>()
    };
    let both = idle(
        "idle_both",
        "jk_digest = \"legacy\"\ngc_kernel = \"auto\"\n",
    );
    assert_eq!(both.len(), 1, "{both:?}");
    for key in ["jk_digest = \"legacy\"", "gc_kernel = \"auto\""] {
        assert!(both[0].contains(key), "{both:?}");
    }
    assert_eq!(idle("idle_none", ""), Vec::<String>::new());
}
