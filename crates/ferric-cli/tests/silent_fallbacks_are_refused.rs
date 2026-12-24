//! Configs the CLI used to ACCEPT and then quietly answer a different
//! question for must now either fail, with a message that says why, or --
//! where ferric has a validated route -- answer the question actually asked.
//!
//! Each refusal was reproduced against the pre-fix release binary before it
//! was guarded (the measured output is quoted in each test). Three former
//! refusals are now ROUTES, and their tests check the NUMBER, not just the
//! exit status: open-shell `ksdft` and `uhf`/`rohf` + `[dft] functional` run
//! UKS/ROKS, open-shell `rimp2`/`oo-rimp2` run their unrestricted variants
//! on a UHF reference, and the MP2 double hybrids honour `[scf] df_j_aux`.
//! The pure config logic is unit-tested in `config.rs` (`compat_guard_tests`);
//! these tests pin that `run()` actually calls it, and that the
//! configurations the guards must NOT touch still run.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Workspace root at RUN time (same helper as `dispersion_guards.rs`).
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

/// The pid keeps parallel nextest processes apart even when two tests pass the
/// same tag (both NH2 ROKS optimization tests use `nh2_roks_plain_opt`).
fn run_toml(tag: &str, body: &str) -> std::process::Output {
    run_cli(tag, body, None)
}

/// [`run_toml`] with the JSON run log written and returned as its records
/// (empty when the run was refused before logging).
fn run_toml_logged(tag: &str, body: &str) -> (std::process::Output, Vec<serde_json::Value>) {
    let log = workspace_root().join("target").join(format!(
        "silent_fallback_{tag}_{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&log);
    let out = run_cli(tag, body, Some(&log));
    let records = std::fs::read_to_string(&log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let _ = std::fs::remove_file(&log);
    (out, records)
}

/// Run `body` through the binary, with the JSON run log at `log` or none.
fn run_cli(tag: &str, body: &str, log: Option<&Path>) -> std::process::Output {
    let root = workspace_root();
    let path = root
        .join("target")
        .join(format!("silent_fallback_{tag}_{}.toml", std::process::id()));
    std::fs::write(&path, body).expect("write temp toml");
    let mut cmd = Command::new(ferric_cli_bin());
    cmd.arg(&path);
    match log {
        Some(log) => cmd.arg("--json").arg(log),
        None => cmd.arg("--no-json"),
    };
    let output = cmd
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("failed to run ferric-cli binary");
    let _ = std::fs::remove_file(&path);
    output
}

/// Molecule + STO-3G + `[method]`, followed by `extra` verbatim.
fn body(xyz: &str, multiplicity: usize, kind: &str, task: &str, extra: &str) -> String {
    format!(
        "[molecule]\nxyz = \"testdata/molecules/{xyz}\"\nmultiplicity = {multiplicity}\n\n\
         [basis]\nname = \"sto-3g\"\n\n\
         [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n\n{extra}"
    )
}

fn assert_refused(out: &std::process::Output, needles: &[&str]) -> String {
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !out.status.success(),
        "config must be REFUSED, but the run succeeded.\nstdout: {}\nstderr: {err}",
        String::from_utf8_lossy(&out.stdout)
    );
    for n in needles {
        assert!(err.contains(n), "error must mention {n:?}, got: {err}");
    }
    err
}

fn assert_runs(out: &std::process::Output, what: &str) {
    assert!(
        out.status.success(),
        "{what} must still RUN; the guard is too broad.\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// OH at the geometry of the PySCF references used below (O at the origin,
/// H at z = 0.97 Angstrom), written under `target/` and returned as a
/// workspace-relative path for `[molecule] xyz`. One file per test (`tag`):
/// the tests run in parallel, and a shared file rewritten by one test while
/// another's CLI reads it would be a race.
/// Bent NH2 (N-H 1.024 A, H-N-H ~103 deg): a doublet whose singly occupied
/// orbital (b1) is NON-degenerate. Used for ROKS because OH's degenerate pi
/// shell leaves ROKS fragile: 1e-7 A perturbations change its iteration count
/// from 57 to 115, 1e-6 to 1e-3 A ones fail to converge in 200 iterations, and
/// on the CI runner (AMD EPYC 9V74) it converged to an excited configuration
/// 0.58 Ha above the ground state. That is a solver defect tracked on its own
/// (validation campaign F6), not something this routing test should depend on.
/// NH2 ROKS converges in 7-9 iterations at every perturbation from 1e-7 to
/// 1e-3 A with the same energy.
fn nh2_xyz(tag: &str) -> String {
    let rel = format!("target/silent_fallback_nh2_{tag}.xyz");
    std::fs::write(
        workspace_root().join(&rel),
        "3\nNH2 doublet\nN 0.0 0.0 0.0\nH 0.0 0.7983 0.6228\nH 0.0 -0.7983 0.6228\n",
    )
    .expect("write NH2 xyz");
    rel
}

fn oh_097_xyz(tag: &str) -> String {
    let rel = format!("target/silent_fallback_oh_097_{tag}.xyz");
    std::fs::write(
        workspace_root().join(&rel),
        "2\nOH at 0.97 Angstrom\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n",
    )
    .expect("write OH xyz");
    rel
}

/// `[molecule]` from an explicit xyz path + `[basis]` + `[method]`, then
/// `extra` verbatim.
fn body_at(
    xyz_path: &str,
    multiplicity: usize,
    basis: &str,
    kind: &str,
    task: &str,
    extra: &str,
) -> String {
    format!(
        "[molecule]\nxyz = \"{xyz_path}\"\nmultiplicity = {multiplicity}\n\n\
         [basis]\nname = \"{basis}\"\n\n\
         [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n\n{extra}"
    )
}

/// The number on the first stdout line whose trimmed text starts with
/// `label` (e.g. `"energy "`), read as the first token after its `=`.
fn stdout_value(out: &std::process::Output, label: &str) -> f64 {
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with(label))
        .and_then(|l| l.split_once('=').map(|(_, rest)| rest))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            panic!(
                "no {label:?} line in stdout:\n{stdout}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        })
}

fn run_ok(tag: &str, body: &str) -> std::process::Output {
    let out = run_toml(tag, body);
    assert_runs(&out, tag);
    out
}

/// Tight SCF thresholds shared by every energy-comparison run below, so the
/// comparisons measure the method, not the SCF stopping point.
const TIGHT_SCF: &str = "[scf]\ndensity_conv = 1e-8\nenergy_conv = 1e-10\nmax_iter = 200\n";

/// PySCF UKS/PBE/STO-3G gas-phase energy of OH at 0.97 Angstrom
/// (testdata/reference/oh_sto-3g_uqmmm_dft_pbe.json, `e_gas_phase`), the
/// number `ferric-scf/tests/qmmm_dft_vs_pyscf.rs` holds `solve_uhf` to within
/// 2e-5. The reference fits J in def2-universal-jkfit, so a run compared with it
/// names that set.
const PYSCF_OH_UKS_PBE_STO3G: f64 = -74.57265754425002;

/// The same calculation with four-centre J, the CLI's default (PySCF 2.13.1,
/// the script's grid: (75, 110) unpruned, Becke radii).
const PYSCF_OH_UKS_PBE_STO3G_EXACT_J: f64 = -74.5722321512995;

fn read_reference(name: &str) -> serde_json::Value {
    let path = workspace_root().join("testdata/reference").join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

// ─── Open-shell Kohn-Sham: ksdft / uhf / rohf + functional ──────────────────

/// Pre-#159: `error: SCF ladder failed: ScfConvergence { iterations: 0,
/// last_energy: 0.0 }`; #159 turned that into a refusal; now it runs UKS.
/// The number is held to PySCF's UKS/PBE energy at 2e-5 (the bar
/// `qmmm_dft_vs_pyscf.rs` uses for the same system). Mutations caught: a
/// restored refusal (no success), dropping the functional (UHF, ~0.2 Ha
/// away), or an RKS-style solve (an odd electron count cannot converge
/// there).
#[test]
fn ksdft_on_a_doublet_runs_uks_and_matches_pyscf() {
    let xyz = oh_097_xyz("ksdft_on_a_doublet_runs_uks_and_matches_pyscf");
    let run = |tag: &str, fit: &str, want: f64| {
        let extra = format!("[dft]\nfunctional = \"PBE\"\n\n{TIGHT_SCF}{fit}");
        let out = run_ok(tag, &body_at(&xyz, 2, "sto-3g", "ksdft", "energy", &extra));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("UKS[PBE]/sto-3g"), "{stdout}");
        let e = stdout_value(&out, "energy ");
        assert!(
            (e - want).abs() < 2e-5,
            "{tag}: CLI UKS/PBE {e:.10} vs PySCF {want:.10}"
        );
        out
    };
    let fitted = "df_j_aux = \"def2-universal-jkfit\"\n";
    run("ksdft_oh_uks_fitted", fitted, PYSCF_OH_UKS_PBE_STO3G);
    let out = run("ksdft_oh_uks", "", PYSCF_OH_UKS_PBE_STO3G_EXACT_J);
    // The J/K line names the exact Coulomb and says a pure GGA builds no K.
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("[ferric] SCF J/K: exact J (four-centre); no K (pure functional)"),
        "{err}"
    );
}

/// Pre-#159: `kind = "uhf"` + `[dft] functional = "PBE"` on OH printed
/// `energy = -74.3626375456`, the UHF energy (identical to the run without
/// the key); #159 refused it; now the functional promotes the reference.
///
/// * uhf + PBE must EQUAL the ksdft doublet run (one calculation, two
///   spellings: same UKS solver, same exact J/K default) and differ from plain
///   UHF by the correlation-exchange difference (> 0.1 Ha here). Reverting
///   `Config::ks_functional`'s `"uhf"` arm makes uhf + PBE the UHF number and
///   fails both.
/// * rohf + PBE is ROKS: a spin-CONSTRAINED minimization of the same
///   functional, so it lies at or above UKS, within a few mEh, and far from
///   ROHF.
/// * rhf + PBE on (closed-shell) water is RKS, equal to `ksdft`.
#[test]
fn uhf_rohf_and_rhf_with_a_functional_run_kohn_sham() {
    let xyz = nh2_xyz("uhf_rohf_and_rhf_with_a_functional_run_kohn_sham");
    let pbe = format!("[dft]\nfunctional = \"PBE\"\n\n{TIGHT_SCF}");
    let energy = |tag: &str, kind: &str, extra: &str| {
        stdout_value(
            &run_ok(tag, &body_at(&xyz, 2, "sto-3g", kind, "energy", extra)),
            "energy ",
        )
    };
    let e_ksdft = energy("nh2_ksdft_pbe", "ksdft", &pbe);
    let e_uks = energy("nh2_uhf_pbe", "uhf", &pbe);
    let e_uhf = energy("nh2_uhf_plain", "uhf", TIGHT_SCF);
    // Keep the ROKS run's full output: if the gap assertion below fails it
    // prints what the SCF did (iterations, <S^2>, warnings).
    let roks_out = run_ok(
        "nh2_rohf_pbe",
        &body_at(&xyz, 2, "sto-3g", "rohf", "energy", &pbe),
    );
    let e_roks = stdout_value(&roks_out, "energy ");
    let e_rohf = energy("nh2_rohf_plain", "rohf", TIGHT_SCF);
    assert!(
        (e_uks - e_ksdft).abs() < 1e-8,
        "uhf + PBE {e_uks:.10} must be the ksdft UKS {e_ksdft:.10}"
    );
    assert!(
        (e_uks - e_uhf).abs() > 0.1,
        "uhf + PBE {e_uks:.10} is (still) the UHF energy {e_uhf:.10}"
    );
    // The ROKS - UKS gap on NH2, which cancels the grid/fitting offset between
    // codes: PySCF 2.13.1 (ROKS vs UKS, PBE/STO-3G, grids.level 5) gives
    // 6.6033e-4 Ha; ferric measured 6.6031e-4. A ROKS run that fell back to
    // UKS gives 0, one that dropped the functional gives ~0.2 Ha.
    const PYSCF_ROKS_MINUS_UKS: f64 = 6.6033e-4;
    assert!(
        (e_roks - e_uks - PYSCF_ROKS_MINUS_UKS).abs() < 1e-6,
        "ROKS {e_roks:.10} - UKS {e_uks:.10} = {:.4e}; PySCF gives {PYSCF_ROKS_MINUS_UKS:.4e}\n\
         --- ROKS stdout ---\n{}\n--- ROKS stderr ---\n{}",
        e_roks - e_uks,
        String::from_utf8_lossy(&roks_out.stdout),
        String::from_utf8_lossy(&roks_out.stderr)
    );
    assert!(
        (e_roks - e_rohf).abs() > 0.1,
        "rohf + PBE {e_roks:.10} is (still) the ROHF energy {e_rohf:.10}"
    );
    let roks = run_ok(
        "nh2_rohf_pbe_label",
        &body_at(&xyz, 2, "sto-3g", "rohf", "energy", &pbe),
    );
    assert!(String::from_utf8_lossy(&roks.stdout).contains("ROKS[PBE]/sto-3g"));

    let water = "testdata/molecules/water.xyz";
    let rks = run_ok(
        "water_rhf_pbe",
        &body_at(water, 1, "sto-3g", "rhf", "energy", &pbe),
    );
    assert!(String::from_utf8_lossy(&rks.stdout).contains("KS-DFT[PBE]/sto-3g"));
    let e_rks = stdout_value(&rks, "energy ");
    let e_ksdft_water = stdout_value(
        &run_ok(
            "water_ksdft_pbe",
            &body_at(water, 1, "sto-3g", "ksdft", "energy", &pbe),
        ),
        "energy ",
    );
    assert!(
        (e_rks - e_ksdft_water).abs() < 1e-9,
        "rhf + PBE {e_rks:.10} vs ksdft {e_ksdft_water:.10}"
    );
}

/// `task = "optimize"` on the UKS route uses `optimize_geometry_uhf` with
/// `xc` set, i.e. `ks_gradient_uks` (FD- and PySCF-validated in ferric-scf).
/// What this pins is the CLI threading: the run must converge, say UKS, and
/// end at the UKS/PBE minimum. The bar is the RELAXATION energy from the
/// 0.97 Å start, measured with PySCF (UKS PBE/STO-3G, grids.level 5, 1-D
/// bond scan): E(0.97) = -74.5722496885, E_min = -74.5798253258 at r = 1.0608 Å,
/// so ΔE = 7.5756 mEh. The difference cancels the grid offset between the two
/// codes (~4e-4 Ha in absolute energy). Dropping the functional would give UHF's
/// surface, whose relaxation differs, and an unconverged or wrong-gradient walk
/// would stop short of the minimum.
#[test]
fn ksdft_optimize_on_a_doublet_runs_on_the_uks_surface() {
    let xyz = oh_097_xyz("ksdft_optimize_on_a_doublet_runs_on_the_uks_surface");
    let pbe = format!("[dft]\nfunctional = \"PBE\"\n\n{TIGHT_SCF}");
    // The optimization's default RI-J, on the start energy too.
    let fitted = format!("{pbe}df_j_aux = \"def2-universal-jkfit\"\n");
    let e_start = stdout_value(
        &run_ok(
            "oh_uks_sp",
            &body_at(&xyz, 2, "sto-3g", "ksdft", "energy", &fitted),
        ),
        "energy ",
    );
    let out = run_ok(
        "oh_uks_opt",
        &body_at(&xyz, 2, "sto-3g", "ksdft", "optimize", &pbe),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("UKS[PBE] Optimization Result"), "{stdout}");
    assert!(stdout.contains("converged  = true"), "{stdout}");
    let e_opt = stdout_value(&out, "final E");
    const PYSCF_RELAXATION: f64 = 7.5756e-3;
    let relax = e_start - e_opt;
    assert!(
        (relax - PYSCF_RELAXATION).abs() < 1e-4,
        "relaxation {relax:.6e} (optimized {e_opt:.10} vs start {e_start:.10}); \
         PySCF UKS/PBE gives {PYSCF_RELAXATION:.4e}"
    );
}

/// D3(BJ) on the UKS route: the single point applies it (E = E(KS) +
/// E(D3BJ)), and the geometry optimization applies it too, through
/// `optimize_geometry_uhf_with_scf_correction`: its final energy is the
/// uncorrected optimum shifted by E(D3BJ) (D3 barely moves an OH bond, so the
/// shift is E(D3BJ) to second order in the geometry change). A dropped
/// correction leaves the two optima equal and fails the bar; restoring the old
/// refusal fails `run_ok`. The ROKS route (NH2, `kind = "rohf"`) is checked
/// the same way through `optimize_geometry_rohf_with_scf_correction`.
#[test]
fn open_shell_ks_applies_d3_to_energies_and_optimizations() {
    let xyz = oh_097_xyz("open_shell_ks_applies_d3_to_energies_and_optimizations");
    let pbe = format!("[dft]\nfunctional = \"PBE\"\n\n{TIGHT_SCF}");
    let d3 = format!("[dft]\nfunctional = \"PBE\"\ndispersion = \"d3bj(pbe)\"\n\n{TIGHT_SCF}");
    let out = run_ok(
        "oh_uks_d3",
        &body_at(&xyz, 2, "sto-3g", "ksdft", "energy", &d3),
    );
    let e_ks = stdout_value(&out, "E(KS-DFT)");
    let e_d3 = stdout_value(&out, "E(D3BJ)");
    let e = stdout_value(&out, "energy ");
    assert!(
        e_d3 != 0.0 && (e - (e_ks + e_d3)).abs() < 1e-9,
        "{e} {e_ks} {e_d3}"
    );
    let opt_d3 = run_ok(
        "oh_uks_d3_opt",
        &body_at(&xyz, 2, "sto-3g", "ksdft", "optimize", &d3),
    );
    let stdout = String::from_utf8_lossy(&opt_d3.stdout);
    assert!(stdout.contains("UKS[PBE] Optimization Result"), "{stdout}");
    assert!(stdout.contains("converged  = true"), "{stdout}");
    let e_opt_d3 = stdout_value(&opt_d3, "final E");
    let e_opt = stdout_value(
        &run_ok(
            "oh_uks_plain_opt",
            &body_at(&xyz, 2, "sto-3g", "ksdft", "optimize", &pbe),
        ),
        "final E",
    );
    let shift = e_opt_d3 - e_opt;
    println!("E(D3BJ) at the start = {e_d3:.6e}; optimum shift = {shift:.6e}");
    assert!(
        (shift - e_d3).abs() < D3_OPT_SHIFT_TOL,
        "D3 optimum {e_opt_d3:.10} - plain optimum {e_opt:.10} = {shift:.6e}, \
         expected E(D3BJ) = {e_d3:.6e}"
    );

    let nh2 = nh2_xyz("open_shell_ks_applies_d3_to_energies_and_optimizations");
    let e_d3_roks = stdout_value(
        &run_ok(
            "nh2_roks_d3",
            &body_at(&nh2, 2, "sto-3g", "rohf", "energy", &d3),
        ),
        "E(D3BJ)",
    );
    let roks_d3 = run_ok(
        "nh2_roks_d3_opt",
        &body_at(&nh2, 2, "sto-3g", "rohf", "optimize", &d3),
    );
    let stdout = String::from_utf8_lossy(&roks_d3.stdout);
    assert!(stdout.contains("ROKS[PBE] Optimization Result"), "{stdout}");
    assert!(stdout.contains("converged  = true"), "{stdout}");
    let roks_plain = run_ok(
        "nh2_roks_plain_opt",
        &body_at(&nh2, 2, "sto-3g", "rohf", "optimize", &pbe),
    );
    let shift_roks = stdout_value(&roks_d3, "final E") - stdout_value(&roks_plain, "final E");
    println!("ROKS: E(D3BJ) at the start = {e_d3_roks:.6e}; optimum shift = {shift_roks:.6e}");
    assert!(
        e_d3_roks != 0.0 && (shift_roks - e_d3_roks).abs() < D3_OPT_SHIFT_TOL,
        "ROKS D3 optimum shift {shift_roks:.6e}, expected E(D3BJ) = {e_d3_roks:.6e}"
    );
}

/// Bar on |(D3 optimum − plain optimum) − E(D3BJ) at the start| in Hartree.
/// Measured 5.6e-7 (E(D3BJ) = −1.520e-4, shift −1.526e-4); a dropped
/// correction misses by 1.5e-4.
const D3_OPT_SHIFT_TOL: f64 = 1e-5;

/// MBD@rsSCS on the UKS route, `task = "optimize"`: the run takes the exact
/// UKS MBD gradient (unrestricted Z-vector) and converges. Restoring the
/// open-shell refusal fails `run_ok`; an MBD gradient that is not the
/// derivative of the reported energy would not converge the BFGS walk
/// cleanly at the default thresholds. The MBD gradient itself is
/// FD-validated in `ferric-rpa/tests/mbd_scf_gradient_uks.rs`.
#[test]
fn open_shell_ks_runs_an_mbd_optimization() {
    // NH2 (²B1, non-degenerate SOMO) from a distorted start. Not OH: its ²Π
    // π pair is degenerate, so the UKS orbital Hessian has a near-null
    // rotation mode and the Z-vector solve is ill-conditioned there (the
    // KS validation excludes degenerate-SOMO radicals for the same reason).
    let xyz = "testdata/molecules/validation/nh2_opt_start.xyz";
    let mbd = format!("[dft]\nfunctional = \"PBE\"\ndispersion = \"mbd\"\n\n{TIGHT_SCF}");
    let out = run_ok(
        "nh2_uks_mbd_opt",
        &body_at(xyz, 2, "sto-3g", "ksdft", "optimize", &mbd),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("UKS[PBE] Optimization Result"), "{stdout}");
    assert!(stdout.contains("converged  = true"), "{stdout}");
}

/// MBD@rsSCS on the ROKS route (`kind = "rohf"` + functional), `task =
/// "optimize"`: the run takes the exact ROKS MBD gradient (ROKS Z-vector) and
/// converges. Restoring the ROKS refusal fails `run_ok`. The MBD gradient itself
/// is FD-validated in `ferric-rpa/tests/mbd_scf_gradient_roks.rs`.
#[test]
fn roks_runs_an_mbd_optimization() {
    let nh2 = nh2_xyz("roks_runs_an_mbd_optimization");
    let mbd = format!("[dft]\nfunctional = \"PBE\"\ndispersion = \"mbd\"\n\n{TIGHT_SCF}");
    let plain = format!("[dft]\nfunctional = \"PBE\"\n\n{TIGHT_SCF}");
    // The ROKS energy run applies MBD: total = E(KS-DFT) + E(MBD@rsSCS) ≠ 0.
    let energy = run_ok(
        "nh2_roks_mbd_energy",
        &body_at(&nh2, 2, "sto-3g", "rohf", "energy", &mbd),
    );
    let e_ks = stdout_value(&energy, "E(KS-DFT)");
    let e_mbd = stdout_value(&energy, "E(MBD@rsSCS)");
    let e_total = stdout_value(&energy, "energy ");
    assert!(
        e_mbd < -1e-6,
        "E(MBD@rsSCS) = {e_mbd:.3e} is not a correction"
    );
    assert!(
        (e_total - (e_ks + e_mbd)).abs() < 1e-9,
        "total {e_total:.10} != E(KS-DFT) {e_ks:.10} + E(MBD) {e_mbd:.10}"
    );
    // The optimizer applies it too: the corrected optimum sits about E(MBD)
    // below the plain one. NH2 starts distorted, so E(MBD) at the start is not
    // E(MBD) at the optimum (measured shift / start E(MBD) = 0.91); the band
    // [0.5, 1.5] x E(MBD) still fails a dropped correction (shift ~0), a sign
    // flip and a doubled term.
    let out = run_ok(
        "nh2_roks_mbd_opt",
        &body_at(&nh2, 2, "sto-3g", "rohf", "optimize", &mbd),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("ROKS[PBE] Optimization Result"), "{stdout}");
    assert!(stdout.contains("converged  = true"), "{stdout}");
    let opt_plain = run_ok(
        "nh2_roks_plain_opt",
        &body_at(&nh2, 2, "sto-3g", "rohf", "optimize", &plain),
    );
    let shift = stdout_value(&out, "final E") - stdout_value(&opt_plain, "final E");
    println!("ROKS E(MBD) at the start = {e_mbd:.6e}; optimum shift = {shift:.6e}");
    let ratio = shift / e_mbd;
    assert!(
        (0.5..1.5).contains(&ratio),
        "MBD optimum shift {shift:.6e} is {ratio:.3} x E(MBD@rsSCS) at the start {e_mbd:.6e}"
    );
}

// ─── Open-shell RI-MP2 ──────────────────────────────────────────────────────

/// Pre-#159: triplet water under `rimp2` printed `Total = -74.9987495795`,
/// the singlet's RI-MP2 energy, and exited 0; #159 refused it. Now it is
/// UHF + unrestricted RI-MP2 (UMP2):
///
/// * OH/cc-pVDZ vs the PySCF harness (testdata/reference/
///   oh_cc-pvdz_u-oomp2-fd.json: `e_hf`, `e_corr` with the same cc-pvdz-ri
///   aux). A ROHF reference fed to the same kernel is ~6e-3 Ha off here, so
///   the 1e-4 bar pins the reference as well as the method.
/// * triplet water: the reference printed IS the `kind = "uhf"` energy, and
///   the total is NOT the singlet number #159 measured.
///
/// Mutations caught: restoring the refusal (no success), feeding the
/// closed-shell kernel (the singlet total), a ROHF or MOM reference (the
/// e_hf / e_corr bars).
#[test]
fn rimp2_on_an_open_shell_molecule_runs_ump2_on_a_uhf_reference() {
    let r = read_reference("oh_cc-pvdz_u-oomp2-fd.json");
    let e_hf = r["e_hf"].as_f64().expect("e_hf");
    let e_corr = r["e_corr"].as_f64().expect("e_corr");
    let xyz = oh_097_xyz("rimp2_on_an_open_shell_molecule_runs_ump2_on_a_uhf_reference");
    let out = run_ok(
        "oh_ump2",
        &body_at(
            &xyz,
            2,
            "cc-pvdz",
            "rimp2",
            "energy",
            &format!("[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n{TIGHT_SCF}"),
        ),
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("U-RI-MP2/cc-pvdz"));
    let uhf = stdout_value(&out, "UHF energy");
    let corr = stdout_value(&out, "MP2 corr");
    let total = stdout_value(&out, "Total");
    assert!(
        (uhf - e_hf).abs() < 1e-6,
        "UHF {uhf:.10} vs PySCF {e_hf:.10}"
    );
    assert!(
        (corr - e_corr).abs() < 1e-4,
        "UMP2 corr {corr:.10} vs PySCF {e_corr:.10}"
    );
    assert!((total - (uhf + corr)).abs() < 1e-9);

    let water = "testdata/molecules/water.xyz";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let trip = run_ok(
        "rimp2_triplet",
        &body_at(water, 3, "sto-3g", "rimp2", "energy", mp2),
    );
    let e_uhf = stdout_value(
        &run_ok(
            "uhf_triplet",
            &body_at(water, 3, "sto-3g", "uhf", "energy", ""),
        ),
        "energy ",
    );
    assert!(
        (stdout_value(&trip, "UHF energy") - e_uhf).abs() < 1e-9,
        "the open-shell rimp2 reference must be the uhf run's energy {e_uhf:.10}"
    );
    let singlet_total = -74.998_749_579_527_17;
    let t = stdout_value(&trip, "Total");
    assert!(
        (t - singlet_total).abs() > 1e-2,
        "triplet total {t:.10} is the singlet"
    );
    assert!(stdout_value(&trip, "MP2 corr") < 0.0);
}

/// oo-rimp2 on a doublet runs unrestricted OO-RI-MP2 from the UHF
/// reference (OH/cc-pVDZ, the system `u_oo_rimp2_lowers_energy_on_oh`
/// checks in ferric-mp2). OO-MP2 minimizes the MP2 functional over orbital
/// rotations starting AT the UHF orbitals, where it equals the UMP2 energy,
/// so its total must lie strictly below the `rimp2` total with the same
/// `[scf]`/`[mp2]` keys, by less than 10 mEh. Routing oo-rimp2 to plain UMP2
/// (no orbital relaxation) fails the strict inequality; restoring the
/// refusal fails `run_ok`.
#[test]
fn oo_rimp2_on_a_doublet_runs_unrestricted_orbital_optimization() {
    let xyz = oh_097_xyz("oo_rimp2_on_a_doublet_runs_unrestricted_orbital_optimization");
    let extra = format!("[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n{TIGHT_SCF}");
    let ump2 = stdout_value(
        &run_ok(
            "oh_ump2_for_oo",
            &body_at(&xyz, 2, "cc-pvdz", "rimp2", "energy", &extra),
        ),
        "Total",
    );
    let out = run_ok(
        "oh_uoomp2",
        &body_at(&xyz, 2, "cc-pvdz", "oo-rimp2", "energy", &extra),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("U-OO-RI-MP2/cc-pvdz"), "{stdout}");
    let oo = stdout_value(&out, "Total");
    // Orbital optimization lowers the UMP2 energy by 4.206e-4 Ha here
    // (measured; no independent OO-UMP2 reference exists in testdata, so this
    // is a regression pin, not a physics bar). A run that skipped the orbital
    // optimization gives 0.
    let lowering = ump2 - oo;
    assert!(
        (1e-4..1e-3).contains(&lowering),
        "U-OO-RI-MP2 {oo:.10} vs UMP2 {ump2:.10}: lowering {lowering:.4e}, measured 4.206e-4"
    );
}

/// What stays refused on the open-shell MP2 route, each for a stated
/// reason: no unrestricted OO-MP2 nuclear gradient (oo-rimp2 optimize),
/// kappa-MP2 is closed-shell only, and kinds with no open-shell variant
/// (ccd). Dropping any of these guards makes the corresponding run go
/// ahead. Open-shell rimp2 optimize is NOT refused: it runs on the
/// unrestricted RI-MP2 gradient (`open_shell_rimp2_optimize_runs`).
#[test]
fn open_shell_mp2_refuses_what_it_cannot_honour() {
    let water = "testdata/molecules/water.xyz";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    assert_refused(
        &run_toml(
            "oo_rimp2_triplet_opt",
            &body_at(water, 3, "sto-3g", "oo-rimp2", "optimize", mp2),
        ),
        &[
            "multiplicity = 3",
            "no unrestricted OO-MP2 nuclear gradient",
        ],
    );
    assert_refused(
        &run_toml(
            "rimp2_triplet_kappa",
            &body_at(
                water,
                3,
                "sto-3g",
                "rimp2",
                "energy",
                "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nkappa = 1.0\n",
            ),
        ),
        &["kappa", "open-shell"],
    );
    assert_refused(
        &run_toml(
            "ccd_triplet",
            &body_at(water, 3, "sto-3g", "ccd", "energy", mp2),
        ),
        &["multiplicity = 3", "closed-shell"],
    );
}

/// Open-shell rimp2 optimize takes the unrestricted RI-MP2 gradient on a
/// UHF reference instead of being refused. Triplet water at STO-3G sits on
/// a dissociating surface; the BFGS curvature guard is what lets it reach
/// the gradient threshold.
#[test]
fn open_shell_rimp2_optimize_runs() {
    let water = "testdata/molecules/water.xyz";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    assert_runs(
        &run_toml(
            "rimp2_triplet_opt",
            &body_at(water, 3, "sto-3g", "rimp2", "optimize", mp2),
        ),
        "open-shell rimp2 optimize on triplet water",
    );
}

/// Open-shell att-rimp2 optimize takes the unrestricted attenuated (erfc)
/// RI-MP2 gradient on a UHF reference and says which surface it followed.
/// Dropping `att-rimp2` from `OPEN_SHELL_OPTIMIZE_KINDS` makes it refuse;
/// routing it to the closed-shell driver fails in the RHF.
#[test]
fn open_shell_att_rimp2_optimize_runs() {
    let water = "testdata/molecules/water.xyz";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let out = run_toml(
        "att_rimp2_triplet_opt",
        &body_at(water, 3, "sto-3g", "att-rimp2", "optimize", mp2),
    );
    assert_runs(&out, "open-shell att-rimp2 optimize on triplet water");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("UHF + att-UMP2"),
        "the final energy line names the unrestricted surface"
    );
}

/// The attenuated, SCS and RS-MP2 + LR-RPA kinds run on a UHF reference at
/// multiplicity > 1 and say so, and their correlation energies are the
/// unrestricted ones: SCS with c_os = c_ss = 1 is UMP2, and RS-MP2-RPA's
/// e_mp2_full is UMP2. Reverting the admission in
/// `config::OPEN_SHELL_ENERGY_KINDS` makes the runs refuse; routing them to
/// the closed-shell kernel makes the energies differ from `rimp2`'s by the
/// triplet-singlet gap (> 1e-2 Ha).
#[test]
fn attenuated_scs_and_rs_kinds_run_on_a_uhf_triplet() {
    let water = "testdata/molecules/water.xyz";
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let ump2 = run_toml(
        "rimp2_triplet_ref",
        &body_at(water, 3, "sto-3g", "rimp2", "energy", mp2),
    );
    assert_runs(&ump2, "rimp2 on triplet water");
    let e_ump2 = stdout_value(&ump2, "Total  ");
    let scs = run_toml(
        "scs_triplet",
        &body_at(
            water,
            3,
            "sto-3g",
            "scs-mp2",
            "energy",
            "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nc_os = 1.0\nc_ss = 1.0\n",
        ),
    );
    assert_runs(&scs, "scs-mp2 on triplet water");
    assert!(String::from_utf8_lossy(&scs.stdout).contains("UHF energy"));
    let e_scs = stdout_value(&scs, "Total  ");
    assert!(
        (e_scs - e_ump2).abs() < 1e-9,
        "scs(1,1) {e_scs} vs UMP2 {e_ump2}"
    );
    // Laplace SOS with c_os = 1 is the opposite-spin part of the same UMP2
    // energy, to the error of the 7-point quadrature.
    let scs_os = run_toml(
        "scs_os_triplet",
        &body_at(
            water,
            3,
            "sto-3g",
            "scs-mp2",
            "energy",
            "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nc_os = 1.0\nc_ss = 0.0\n",
        ),
    );
    let sos = run_toml(
        "laplace_sos_triplet",
        &body_at(
            water,
            3,
            "sto-3g",
            "laplace-sos-mp2",
            "energy",
            "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nc_os = 1.0\n",
        ),
    );
    assert_runs(&scs_os, "scs-mp2(1,0) on triplet water");
    assert_runs(&sos, "laplace-sos-mp2 on triplet water");
    assert!(String::from_utf8_lossy(&sos.stdout).contains("UHF energy"));
    let (e_sos, e_os) = (
        stdout_value(&sos, "Total  "),
        stdout_value(&scs_os, "Total  "),
    );
    assert!(
        (e_sos - e_os).abs() < 1e-5 && (e_os - e_ump2).abs() > 1e-4,
        "laplace {e_sos} vs canonical opposite spin {e_os} (UMP2 {e_ump2})"
    );
    let att = run_toml(
        "att_triplet",
        &body_at(water, 3, "sto-3g", "att-rimp2", "energy", mp2),
    );
    assert_runs(&att, "att-rimp2 on triplet water");
    assert!(String::from_utf8_lossy(&att.stdout).contains("UHF energy"));
    let rs = run_toml(
        "rs_triplet",
        &body_at(water, 3, "sto-3g", "rs-mp2-rpa", "energy", mp2),
    );
    assert_runs(&rs, "rs-mp2-rpa on triplet water");
    // The label is padded to align with its neighbours, so match the line,
    // not a fixed number of spaces.
    let rs_out = String::from_utf8_lossy(&rs.stdout);
    assert!(
        rs_out
            .lines()
            .any(|l| l.trim_start().starts_with("reference") && l.contains("= UHF")),
        "rs-mp2-rpa on a triplet prints its UHF reference:\n{rs_out}"
    );
}

/// Reachability anchor: the open-shell kinds and closed-shell singlets are
/// untouched.
#[test]
fn uhf_doublet_and_closed_shell_rimp2_still_run() {
    assert_runs(
        &run_toml("uhf_oh", &body("oh.xyz", 2, "uhf", "energy", "")),
        "uhf on the OH doublet",
    );
    assert_runs(
        &run_toml(
            "rimp2_singlet",
            &body(
                "water.xyz",
                1,
                "rimp2",
                "energy",
                "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
            ),
        ),
        "rimp2 on singlet water",
    );
}

// ─── [dft] keys the selected kind never reads (item 1) ──────────────────────

/// A functional on a kind that runs none is still refused: `rimp2` builds an
/// RHF reference and would print RI-MP2 on HF under a config naming PBE.
/// Removing the `validate_dft_section` call from `run()` makes this run
/// succeed. (On rhf/uhf/rohf the functional is now READ -- see
/// `uhf_rohf_and_rhf_with_a_functional_run_kohn_sham`.)
#[test]
fn a_functional_on_a_correlated_kind_is_refused() {
    let out = run_toml(
        "rimp2_pbe",
        &body(
            "water.xyz",
            1,
            "rimp2",
            "energy",
            "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n[dft]\nfunctional = \"PBE\"\n",
        ),
    );
    assert_refused(&out, &["[dft] functional", "\"rimp2\""]);
}

// ─── Keys a task path never reads (items 4 + 5) ─────────────────────────────

/// Pre-fix: H2/STO-3G, pdep-rpa, task = "optimize", `[rpa] xc = "PBE"`
/// converged to `final E = -1.1375270338 Hartree (RHF + RPA)` -- RPA@HF, the
/// functional silently dropped. Removing the `validate_task_compat` call
/// from `run()` makes this run (and succeed) again.
#[test]
fn rpa_optimize_with_a_ks_reference_is_refused() {
    let out = run_toml(
        "rpa_opt_xc",
        &body(
            "h2.xyz",
            1,
            "pdep-rpa",
            "optimize",
            "[rpa]\nauxbasis = \"cc-pvdz-ri\"\nxc = \"PBE\"\n",
        ),
    );
    assert_refused(&out, &["[rpa] xc", "optimize"]);
}

/// Pre-fix: water/STO-3G, rhf, task = "optimize", `k_builder = "cosx"` ran
/// to completion with COSX energies and an exact-exchange gradient (FD
/// mismatch -8.9e-6 Ha/Bohr on one H z at STO-3G, -1.4e-5 at cc-pVDZ). The
/// RHF/RKS, UHF/UKS and ROHF/ROKS gradients now differentiate COSX, so those
/// COSX optimizations RUN; a kind whose gradient ignores `k_builder`
/// (RI-MP2) stays refused by `validate_task_compat`, and the ROHF overlap fit
/// (no restricted-open-shell response) is refused by the library before the
/// SCF. Removing the cosx branch of `validate_task_compat` lets the rimp2 run
/// start; dropping the ROHF fit refusal lets the fitted rohf run finish.
#[test]
fn cosx_optimize_runs_where_differentiated_and_is_refused_elsewhere() {
    let cosx = "[scf]\nk_builder = \"cosx\"\n";
    let fit_off = "[scf]\nk_builder = \"cosx\"\ncosx_overlap_fit = false\n";
    let out = run_toml(
        "cosx_opt_rimp2",
        &body(
            "h2.xyz",
            1,
            "rimp2",
            "optimize",
            "[scf]\nk_builder = \"cosx\"\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
        ),
    );
    assert_refused(&out, &["k_builder = \"cosx\"", "optimize"]);
    let out = run_toml(
        "cosx_opt_rohf_fit",
        &body("h2.xyz", 1, "rohf", "optimize", cosx),
    );
    assert_refused(&out, &["overlap_fit", "ROHF"]);
    assert_runs(
        &run_toml(
            "cosx_opt_rohf",
            &body("h2.xyz", 1, "rohf", "optimize", fit_off),
        ),
        "a fit-off rohf COSX optimization",
    );
    assert_runs(
        &run_toml("cosx_opt", &body("h2.xyz", 1, "rhf", "optimize", cosx)),
        "an rhf COSX optimization",
    );
    assert_runs(
        &run_toml("cosx_energy", &body("h2.xyz", 1, "rhf", "energy", cosx)),
        "an rhf COSX energy",
    );
}

// ─── [scf] df_j_aux / df_k_aux spellings (item 6) ───────────────────────────

/// Pre-fix: `[scf] df_j_aux = "exact"` failed with "unknown bundled basis:
/// exact", although Python `run_dft` reads that spelling as conventional J.
/// If `ScfCfg::df_*_aux_resolved` stops going through
/// `ferric_scf::rhf::normalize_df_aux`, this run fails the same way again.
#[test]
fn scf_df_aux_accepts_the_shared_opt_out_spellings() {
    let out = run_toml(
        "dfaux_exact",
        &body(
            "water.xyz",
            1,
            "rhf",
            "energy",
            "[scf]\ndf_j_aux = \"exact\"\ndf_k_aux = \"none\"\n",
        ),
    );
    assert_runs(&out, "rhf with df_j_aux = \"exact\"");
}

// ─── The J/K log line (item 7) ──────────────────────────────────────────────

/// Pre-fix: ksdft/PBE with `df_j_aux = ""` logged `[ferric] SCF J/K: RI-JK
/// via ` -- an empty basis name, on the one run that had turned density
/// fitting off. Reverting to the old `Some(aux) => "RI-JK via {aux}"` match
/// brings that line back and fails both assertions.
#[test]
fn jk_log_line_names_exact_coulomb_when_df_is_off() {
    let out = run_toml(
        "jk_log",
        &body(
            "water.xyz",
            1,
            "ksdft",
            "energy",
            "[dft]\nfunctional = \"PBE\"\n\n[scf]\ndf_j_aux = \"\"\n",
        ),
    );
    assert_runs(&out, "ksdft/PBE with df_j_aux = \"\"");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("[ferric] SCF J/K: exact J (four-centre); no K (pure functional)"),
        "{err}"
    );
    assert!(!err.contains("RI-JK via \n"), "{err}");
}

// ─── Double hybrids honour [scf] df_j_aux ───────────────────────────────────

/// `b2plyp`/`dsd-pbep86` used to overwrite `[scf] df_j_aux`/`df_k_aux` with
/// def2-universal-jkfit unconditionally, so a user's aux (or opt-out) was
/// silently ignored. An omitted key is exact, as `""`/"exact" are, and a
/// name is honoured -- the `ksdft` rule.
///
/// Mutation caught: restoring the unconditional overwrite makes all four runs
/// identical (same J/K line, same energy), failing every assertion.
#[test]
fn b2plyp_honours_scf_df_j_aux() {
    let water = "testdata/molecules/water.xyz";
    let run = |tag: &str, scf: &str| {
        run_ok(
            tag,
            &body_at(
                water,
                1,
                "sto-3g",
                "b2plyp",
                "energy",
                &format!("[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n[scf]\n{scf}"),
            ),
        )
    };
    let jk = |out: &std::process::Output| {
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .find(|l| l.starts_with("[ferric] SCF J/K:"))
            .map(str::to_string)
            .unwrap_or_else(|| panic!("no J/K line: {}", String::from_utf8_lossy(&out.stderr)))
    };
    let default = run("b2plyp_default", "");
    let exact = run("b2plyp_exact_j", "df_j_aux = \"\"\n");
    let exact_word = run("b2plyp_exact_word", "df_j_aux = \"exact\"\n");
    let named = run("b2plyp_named_j", "df_j_aux = \"cc-pvdz-ri\"\n");

    assert!(
        jk(&default).starts_with("[ferric] SCF J/K: exact 4-index"),
        "{}",
        jk(&default)
    );
    assert_eq!(jk(&exact), jk(&default));
    assert_eq!(jk(&exact_word), jk(&default));
    assert_eq!(
        jk(&named),
        "[ferric] SCF J/K: RI-J via cc-pvdz-ri, exact K (four-centre)"
    );

    let e_default = stdout_value(&default, "Total");
    let e_exact = stdout_value(&exact, "Total");
    let e_named = stdout_value(&named, "Total");
    // Three spellings of one Hamiltonian: the same number.
    assert_eq!(e_exact, stdout_value(&exact_word, "Total"));
    assert_eq!(e_exact, e_default);
    // A different Coulomb treatment: a different number, by the fitting error
    // (about 1e-3 Ha for this set on water). Ignoring df_j_aux gives 0.
    assert!(
        (e_named - e_default).abs() > 1e-5,
        "{e_named} vs {e_default}"
    );
}

/// On an open shell only an EXPLICIT `[scf] df_guess = true` is answered (it
/// is refused): df_guess defaults on, and an unset key says nothing there,
/// since the user asked for nothing. On the closed-shell `rhf` ladder the pre-stage
/// runs (`ladder::solve_rhf_ladder_with_df_guess`) and says so in one line,
/// by default on its four-centre route and when asked for; no word of a
/// `df_guess` warning either way.
#[test]
fn df_guess_warnings_fire_only_when_the_user_asked_for_df_guess() {
    let water = "testdata/molecules/water.xyz";
    let stderr = |tag: &str, mult: usize, kind: &str, extra: &str| {
        let out = run_ok(tag, &body_at(water, mult, "sto-3g", kind, "energy", extra));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let aux = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let explicit = "[scf]\ndf_guess = true\n";

    let pre_stage = "SCF: DF-guess pre-stage via def2-universal-jkfit";
    let rhf_default = stderr("dfg_rhf_default", 1, "rhf", "");
    assert!(!rhf_default.contains("df_guess"), "{rhf_default}");
    assert!(rhf_default.contains(pre_stage), "{rhf_default}");
    let rhf_explicit = stderr("dfg_rhf_explicit", 1, "rhf", explicit);
    assert!(!rhf_explicit.contains("df_guess"), "{rhf_explicit}");
    assert!(rhf_explicit.contains(pre_stage), "{rhf_explicit}");
    // `df_increments = true` is ignored on the ladder route (and warned), but
    // it still turns the DEFAULTED pre-stage off (`df_guess_enabled`).
    let rhf_increments = stderr(
        "dfg_rhf_increments",
        1,
        "rhf",
        "[scf]\ndf_increments = true\n",
    );
    assert!(
        rhf_increments.contains("df_increments is not yet composed"),
        "{rhf_increments}"
    );
    assert!(!rhf_increments.contains(pre_stage), "{rhf_increments}");

    let uhf_default = stderr("dfg_rimp2_triplet_default", 3, "rimp2", aux);
    assert!(!uhf_default.contains("df_guess"), "{uhf_default}");
    // An explicit request on an open shell is refused, with the reason the
    // Python open-shell entry points give (`ladder::DF_GUESS_CLOSED_SHELL`):
    // on the correlated kinds' UHF reference and on `kind = "uhf"` alike.
    let open_shell = "df_guess = true does not apply here: the DF-guess pre-stage";
    for (tag, kind, extra) in [
        (
            "dfg_rimp2_triplet_explicit",
            "rimp2",
            format!("{aux}{explicit}"),
        ),
        ("dfg_uhf_triplet_explicit", "uhf", explicit.to_string()),
    ] {
        let out = run_toml(tag, &body_at(water, 3, "sto-3g", kind, "energy", &extra));
        assert_refused(&out, &[open_shell, "closed-shell solve only"]);
    }
    // A singlet sent to the uhf/rohf solver by `method.kind` has no pre-stage
    // either: unset runs quietly, an explicit request is refused.
    for kind in ["uhf", "rohf"] {
        let unset = stderr(&format!("dfg_{kind}_singlet_default"), 1, kind, "");
        assert!(!unset.contains("df_guess"), "{unset}");
        assert!(!unset.contains(pre_stage), "{unset}");
        let out = run_toml(
            &format!("dfg_{kind}_singlet_explicit"),
            &body_at(water, 1, "sto-3g", kind, "energy", explicit),
        );
        assert_refused(&out, &[open_shell, "closed-shell solve only"]);
    }
}

/// The run's one `df_guess` run-log record (`DfGuessPlan::decide`'s note),
/// without its sequence number and time stamp.
fn df_guess_record(records: &[serde_json::Value], tag: &str) -> serde_json::Value {
    let found: Vec<_> = records
        .iter()
        .filter(|r| r["record"] == "df_guess")
        .collect();
    assert_eq!(found.len(), 1, "{tag}: one df_guess record in {records:?}");
    let mut note = found[0].clone();
    if let Some(o) = note.as_object_mut() {
        o.remove("seq");
        o.remove("t");
    }
    note
}

/// `run_end.energy`: the SCF energy of an `rhf` run, the reference SCF
/// energy of a correlated one (`energy_is = "scf_reference_only"`).
fn run_end_energy(records: &[serde_json::Value], tag: &str) -> f64 {
    records
        .iter()
        .find(|r| r["record"] == "run_end")
        .and_then(|r| r["energy"].as_f64())
        .unwrap_or_else(|| panic!("{tag}: no run_end energy in {records:?}"))
}

const DFG_PRE_STAGE: &str = "SCF: DF-guess pre-stage via";

/// Water/STO-3G `rimp2` on the four-centre reference (`jk = "exact"`, where
/// the pre-stage has a build to save); `[scf]` is [`TIGHT_SCF`] + `scf_extra`.
fn dfg_rimp2(scf_extra: &str) -> String {
    body_at(
        "testdata/molecules/water.xyz",
        1,
        "sto-3g",
        "rimp2",
        "energy",
        &format!("[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n{TIGHT_SCF}jk = \"exact\"\n{scf_extra}"),
    )
}

/// The same molecule, basis and `[scf]` block (four-centre by default) under
/// `kind = "rhf"`, the convergence-ladder route.
fn dfg_rhf(scf_extra: &str) -> String {
    body_at(
        "testdata/molecules/water.xyz",
        1,
        "sto-3g",
        "rhf",
        "energy",
        &format!("{TIGHT_SCF}{scf_extra}"),
    )
}

/// One rule decides the DF-guess pre-stage on every closed-shell route
/// (`DfGuessPlan::decide`), so a starting point of the user's own (the core
/// guess, MOM) keeps it off under `rimp2` exactly as under `rhf`. Per blocker:
/// - `df_guess` unset: no pre-stage, the `df_guess` record is the `rhf`
///   run's (same reason), and the reference energy is that of
///   `df_guess = false` bit for bit (the same route) and of the `rhf` run of
///   the same `[scf]` block;
/// - `df_guess = true`: the `rhf` route's error, word for word.
#[test]
fn correlated_reference_honours_the_df_guess_blockers() {
    for (tag, scf_extra, reason) in [
        (
            "hcore",
            "guess = \"hcore\"\n",
            "the core-Hamiltonian guess was requested",
        ),
        (
            "mom",
            "mom_after_iter = 5\n",
            "MOM follows the guess orbitals",
        ),
    ] {
        let rhf_tag = format!("dfg_block_{tag}_rhf");
        let (rhf, rhf_log) = run_toml_logged(&rhf_tag, &dfg_rhf(scf_extra));
        assert_runs(&rhf, &rhf_tag);
        let rhf_note = df_guess_record(&rhf_log, &rhf_tag);
        assert_eq!(rhf_note["run"], false, "{rhf_tag}: {rhf_note}");
        assert_eq!(rhf_note["reason"], reason, "{rhf_tag}: {rhf_note}");

        let unset_tag = format!("dfg_block_{tag}_rimp2_unset");
        let (unset, unset_log) = run_toml_logged(&unset_tag, &dfg_rimp2(scf_extra));
        assert_runs(&unset, &unset_tag);
        let stderr = String::from_utf8_lossy(&unset.stderr);
        assert!(!stderr.contains(DFG_PRE_STAGE), "{unset_tag}:\n{stderr}");
        assert_eq!(
            df_guess_record(&unset_log, &unset_tag),
            rhf_note,
            "{unset_tag}"
        );

        let off_tag = format!("dfg_block_{tag}_rimp2_off");
        let (off, off_log) = run_toml_logged(
            &off_tag,
            &dfg_rimp2(&format!("{scf_extra}df_guess = false\n")),
        );
        assert_runs(&off, &off_tag);
        let e_unset = run_end_energy(&unset_log, &unset_tag);
        let e_off = run_end_energy(&off_log, &off_tag);
        assert_eq!(e_unset, e_off, "{unset_tag} vs {off_tag}");
        let e_rhf = run_end_energy(&rhf_log, &rhf_tag);
        assert!(
            (e_unset - e_rhf).abs() <= 1e-10,
            "{unset_tag}: {e_unset:.14} vs rhf {e_rhf:.14}"
        );

        let explicit = format!("{scf_extra}df_guess = true\n");
        let refusal = format!("df_guess = true does not apply here: {reason}");
        let rhf_err = assert_refused(
            &run_toml(&format!("dfg_block_{tag}_rhf_true"), &dfg_rhf(&explicit)),
            &[&refusal],
        );
        let mp2_err = assert_refused(
            &run_toml(
                &format!("dfg_block_{tag}_rimp2_true"),
                &dfg_rimp2(&explicit),
            ),
            &[&refusal],
        );
        let error_line = |e: &str| e.lines().find(|l| l.contains(&refusal)).map(str::to_string);
        assert_eq!(error_line(&rhf_err), error_line(&mp2_err), "{tag}");
    }
}

/// With no blocker the correlated reference still runs the pre-stage, unset
/// or explicit, and its `df_guess` record says so.
#[test]
fn correlated_reference_runs_the_df_guess_pre_stage_without_a_blocker() {
    for (tag, scf_extra) in [("unset", ""), ("true", "df_guess = true\n")] {
        let tag = format!("dfg_free_rimp2_{tag}");
        let (out, log) = run_toml_logged(&tag, &dfg_rimp2(scf_extra));
        assert_runs(&out, &tag);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(DFG_PRE_STAGE), "{tag}:\n{stderr}");
        let note = df_guess_record(&log, &tag);
        assert_eq!(note["run"], true, "{tag}: {note}");
        assert_eq!(note["reason"], serde_json::Value::Null, "{tag}: {note}");
    }
}

/// Water / STO-3G inputs whose settings the run used to ignore, or whose
/// reference SCF did not converge: each must exit 1. Every one exited 0 with a
/// normal-looking result before the key table (`src/key_table.rs`).
#[test]
fn ignored_settings_and_unconverged_references_exit_one() {
    let charge = "[external_potential]\npoint_charges = [{ q = 1.0, x = 0.0, y = 0.0, z = 8.0 }]\n";
    let qmmm = "[qmmm]\npqr = \"testdata/molecules/water_na.pqr\"\nqm_indices = [0, 1, 2]\n";
    let one_step = "[scf]\nmax_iter = 1\ndf_guess = false\n";
    for (tag, kind, task, extra, needles) in [
        (
            "rpa_opt_charge",
            "pdep-rpa",
            "optimize",
            charge,
            ["[external_potential]", "pdep-rpa"],
        ),
        (
            "rpa_freq_charge",
            "pdep-rpa",
            "frequencies",
            charge,
            ["[external_potential]", "pdep-rpa"],
        ),
        (
            "rpa_opt_qmmm",
            "pdep-rpa",
            "optimize",
            qmmm,
            ["[qmmm]", "pdep-rpa"],
        ),
        (
            "rpa_freq_qmmm",
            "pdep-rpa",
            "frequencies",
            qmmm,
            ["[qmmm]", "pdep-rpa"],
        ),
        (
            "mp2_scaled",
            "rimp2",
            "energy",
            "[mp2]\nc_os = 1.2\nc_ss = 0.33\n",
            ["c_os", "scs-mp2"],
        ),
        (
            "mp2_opt_kappa",
            "rimp2",
            "optimize",
            "[mp2]\nkappa = 1.1\n",
            ["kappa", "optimize"],
        ),
        (
            "mp2_freq_kappa",
            "rimp2",
            "frequencies",
            "[mp2]\nkappa = 1.1\n",
            ["kappa", "frequencies"],
        ),
        (
            "mp2_opt_smeared",
            "rimp2",
            "optimize",
            "[scf]\nsmearing_sigma = 0.01\n",
            ["smearing_sigma", "occup"],
        ),
        (
            "rpa_freq_mom",
            "pdep-rpa",
            "frequencies",
            "[scf]\nmom_after_iter = 2\n",
            ["mom_after_iter", "occup"],
        ),
        (
            "ccsd_t_unconverged",
            "ccsd(t)",
            "energy",
            one_step,
            ["ccsd(t)", "converge"],
        ),
        (
            "rimp2_unconverged",
            "rimp2",
            "energy",
            one_step,
            ["rimp2", "converge"],
        ),
        (
            "rhf_opt_smeared",
            "rhf",
            "optimize",
            "[scf]\nsmearing_sigma = 0.1\n",
            ["whole occupations", "gradient"],
        ),
    ] {
        let out = run_toml(tag, &body("water.xyz", 1, kind, task, extra));
        assert_eq!(out.status.code(), Some(1), "{tag}");
        assert_refused(&out, &needles);
    }
}

/// Smearing far below the gap and maximum overlap on the ground state leave
/// every occupation whole, so the closed-shell optimizer runs with them, to
/// the energy it reaches without.
#[test]
fn an_optimization_with_whole_occupations_runs() {
    let energy = |tag: &str, extra: &str| {
        let toml = body("water.xyz", 1, "rhf", "optimize", extra);
        let (out, log) = run_toml_logged(tag, &toml);
        assert_runs(&out, tag);
        run_end_energy(&log, tag)
    };
    let plain = energy("opt_plain", "");
    for (tag, extra) in [
        ("opt_smeared", "[scf]\nsmearing_sigma = 0.01\n"),
        ("opt_mom", "[scf]\nmom_after_iter = 2\n"),
    ] {
        let e = energy(tag, extra);
        assert!(
            (e - plain).abs() < 1e-8,
            "{tag}: {e:.12} against {plain:.12}"
        );
    }
}

/// Kinds whose gradient solves its own reference SCF at each geometry.
/// `scs-mp2-2terfc`, the fifth, needs explicit r0 values here and the terf
/// tables; its driver is covered in ferric-mp2's
/// `gradient_reference_settings` and its lowering in the CLI's unit tests.
const RE_SOLVING: [&str; 4] = ["rimp2", "scs-mp2", "att-rimp2", "pdep-rpa"];

/// `[scf] max_iter = 2` reaches the reference SCF of every correlated
/// gradient, so the run ends with the SCF error. The key was accepted there
/// and ignored before the key table, so each of these exited 0.
#[test]
fn an_unconverged_gradient_reference_exits_one() {
    for kind in RE_SOLVING {
        for task in ["optimize", "frequencies"] {
            let tag = format!("two_iter_{kind}_{task}");
            let out = run_toml(
                &tag,
                &body("water.xyz", 1, kind, task, "[scf]\nmax_iter = 2\n"),
            );
            assert_eq!(out.status.code(), Some(1), "{tag}");
            assert_refused(&out, &["SCF did not converge"]);
        }
    }
}

/// The last iteration record of every SCF of the run, from its log.
fn final_dp_rms(log: &[serde_json::Value]) -> Vec<f64> {
    let iters: Vec<_> = log.iter().filter(|r| r["record"] == "scf_iter").collect();
    let last = |i: usize| {
        iters
            .get(i + 1)
            .is_none_or(|next| next["iter"].as_u64() <= iters[i]["iter"].as_u64())
    };
    (0..iters.len())
        .filter(|&i| last(i))
        .map(|i| iters[i]["dp_rms"].as_f64().expect("dp_rms"))
        .collect()
}

/// An explicit `density_conv` sets the convergence every reference SCF of the
/// optimization reaches, a loose one warns, and the default written out
/// changes nothing.
#[test]
fn density_conv_reaches_the_gradient_reference() {
    let run = |tag: &str, scf: &str| {
        let extra = format!("[scf]\n{scf}[optimize]\nmax_steps = 2\n");
        let (out, log) = run_toml_logged(tag, &body("water.xyz", 1, "rimp2", "optimize", &extra));
        assert_runs(&out, tag);
        let warned = String::from_utf8_lossy(&out.stderr).contains("forces lose accuracy");
        let energies: Vec<u64> = log
            .iter()
            .filter(|r| r["record"] == "scf_iter")
            .map(|r| r["energy"].as_f64().unwrap().to_bits())
            .collect();
        assert!(!energies.is_empty(), "{tag}");
        let start = log.iter().find(|r| r["record"] == "run_start").unwrap();
        let conv = start["config"]["density_conv"].as_f64().unwrap();
        (final_dp_rms(&log), energies, warned, conv)
    };
    let default = run("dconv_default", "");
    let written = run("dconv_written", "density_conv = 1e-9\n");
    let tight = run("dconv_tight", "density_conv = 1e-11\n");
    let loose = run("dconv_loose", "density_conv = 1e-4\n");
    assert_eq!(default, written);
    let worst = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    for (r, conv, warns) in [
        (&default, 1e-9, false),
        (&tight, 1e-11, false),
        (&loose, 1e-4, true),
    ] {
        assert_eq!((r.2, r.3), (warns, conv));
        assert!(worst(&r.0) < conv, "{:e} at {conv:e}", worst(&r.0));
    }
    assert!(worst(&loose.0) > 1e-9, "{:e}", worst(&loose.0));
    assert!(tight.1.len() > default.1.len() && default.1.len() > loose.1.len());
}

/// The OO-MP2 run log says whether the orbital optimization converged, on the
/// closed-shell route as on the open-shell one.
#[test]
fn closed_shell_oo_rimp2_logs_its_convergence() {
    let (out, log) = run_toml_logged("oo_conv", &body("water.xyz", 1, "oo-rimp2", "energy", ""));
    assert_runs(&out, "oo-rimp2");
    let r = log
        .iter()
        .find(|r| r["record"] == "result" && r["kind"] == "oo-rimp2")
        .expect("an oo-rimp2 result record");
    assert_eq!(r["components"]["oo_converged"], true, "{r}");
}
