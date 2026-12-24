//! `method.kind = "ccsd"` must route a closed-shell (restricted) reference to
//! the SPIN-ADAPTED solver, not the spin-orbital one.
//!
//! Both solvers compute the same CCSD energy, but the spin-adapted one works in
//! spatial orbitals (no/nv) instead of spin orbitals (2no/2nv), so its O(N^6)
//! VVVV block is 16x smaller. On water/aug-cc-pVDZ that is 24.6 s -> 1.10 s
//! (22x) and peak RSS 1.82 GB -> 0.48 GB. The CLI previously called the
//! spin-orbital `ccsd()` unconditionally, so every closed-shell job paid the
//! larger cost for an identical answer.
//!
//! This pins BOTH halves: that the dispatch picks the fast path, and that the
//! energy it returns is still right. A dispatch test alone would pass if the
//! fast path were silently wrong.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Workspace root, resolved at RUN TIME.
///
/// `env!("CARGO_MANIFEST_DIR")` is baked in when the test binary is COMPILED.
/// Under `cargo nextest archive` the binary is built in one job and run in
/// another, whose checkout lives at a different path -- so the compile-time
/// directory does not exist and `Command::current_dir` fails with a bare
/// `NotFound` that reads as "the ferric-cli binary is missing" (MEASURED: 36
/// of 37 shard failures, all of them this).
///
/// So: walk up from the CURRENT directory to the nearest ancestor holding a
/// workspace `Cargo.toml` alongside `examples/` and `testdata/`, and fall back
/// to the compile-time path when that fails (the ordinary `cargo test` case,
/// where it is correct and the cwd may be anywhere).
fn workspace_root() -> PathBuf {
    let looks_like_root = |p: &std::path::Path| {
        p.join("Cargo.toml").is_file() && p.join("examples").is_dir() && p.join("testdata").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&std::path::Path> = Some(cwd.as_path());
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

/// Each call gets its own file: nextest runs the tests of this binary in
/// parallel processes, and a shared path let one test read the other's
/// half-written TOML ("TOML parse error at line 1, column 1" on CI).
fn run_toml(body: &str) -> std::process::Output {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let root = workspace_root();
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    let path = root.join("target").join(format!(
        "ccsd_dispatch_test_{}_{n}.toml",
        std::process::id()
    ));
    std::fs::write(&path, body).expect("write temp toml");
    let output = Command::new(ferric_cli_bin())
        .arg(&path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .expect("failed to run ferric-cli binary");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("ferric.jsonl"));
    output
}

#[test]
fn closed_shell_ccsd_uses_the_spin_adapted_solver() {
    // H2O / STO-3G: small enough that the spin-orbital path would also finish
    // quickly, so this test is about WHICH solver runs, not about wall time.
    let output = run_toml(
        r#"
[molecule]
xyz = "testdata/molecules/water.xyz"

[basis]
name = "sto-3g"

[method]
kind = "ccsd"

[mp2]
auxbasis = "cc-pvdz-ri"
"#,
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "ferric-cli ccsd failed:\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    // The header names the solver actually used.
    assert!(
        stdout.contains("spin-adapted"),
        "closed-shell CCSD must dispatch to the spin-adapted solver; got:\n{stdout}"
    );
    assert!(
        !stdout.contains("spin-orbital"),
        "closed-shell CCSD must NOT use the spin-orbital solver; got:\n{stdout}"
    );
    // And the solver itself announces which one converged.
    assert!(
        stdout.contains("closed-shell CCSD converged"),
        "expected the closed-shell solver's convergence line; got:\n{stdout}"
    );

    // Correctness guard: dispatching fast is worthless if the answer moved.
    // The reference is PySCF's exact-integral `cc.CCSD` on the same system,
    // -0.0495134885 Ha (generated 2026-07-26); ferric's RI-CCSD reproduces it
    // to 4.2e-7 Ha, which is the RI fitting floor. The 1e-5 tolerance is
    // therefore ~24x the observed RI error — tight enough that a wrong solver
    // (the two formulations differ by ~5e-5 at cc-pVDZ scale, and a genuinely
    // broken one by orders more) cannot slip through.
    let corr: f64 = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("CCSD corr  = "))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("could not parse 'CCSD corr' from:\n{stdout}"));
    let pyscf_ref: f64 = -0.049_513_488_5; // PySCF cc.CCSD, exact integrals
    assert!(
        (corr - pyscf_ref).abs() < 1e-5,
        "H2O/STO-3G CCSD correlation energy {corr:.10} differs from the PySCF \
         reference {pyscf_ref:.10} by {:.3e} Ha (tolerance 1e-5) — the \
         spin-adapted dispatch may be returning a wrong energy, which no \
         timing or dispatch check would catch",
        (corr - pyscf_ref).abs(),
    );
}

/// Parse `CCSD corr` and the `ladder` line from a ccsd(t)/ccsd printout.
fn corr_and_ladder(out: &std::process::Output) -> (f64, String) {
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "ferric-cli failed:\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let corr = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("CCSD corr  = "))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no 'CCSD corr' in:\n{stdout}"));
    let ladder = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("ladder     = "))
        .unwrap_or_else(|| panic!("no 'ladder' line in:\n{stdout}"))
        .to_string();
    (corr, ladder)
}

/// `[cc] ladder` reaches the solver: each spelling prints the route it took,
/// and the dense and RI routes give the same energy (they are the same
/// algebra). The printed route is the negative control: an ignored key would
/// print `dense (auto)` every time.
#[test]
fn cc_ladder_key_selects_the_route_and_keeps_the_energy() {
    let toml = |ladder: &str| {
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\n[basis]\nname = \"sto-3g\"\n\n\
             [method]\nkind = \"ccsd\"\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n\n{ladder}"
        )
    };
    let (e_auto, l_auto) = corr_and_ladder(&run_toml(&toml("")));
    let (e_dense, l_dense) = corr_and_ladder(&run_toml(&toml("[cc]\nladder = \"dense\"\n")));
    let (e_ri, l_ri) = corr_and_ladder(&run_toml(&toml("[cc]\nladder = \"ri\"\n")));
    assert_eq!(l_auto, "dense (auto)");
    assert_eq!(l_dense, "dense (dense)");
    assert!(
        l_ri.starts_with("ri, block ") && l_ri.ends_with("(ri)"),
        "{l_ri}"
    );
    assert!(
        (e_dense - e_ri).abs() < 1e-9,
        "dense {e_dense} vs ri {e_ri}"
    );
    assert_eq!(e_auto, e_dense);

    let bad = run_toml(&toml("[cc]\nladder = \"RI\"\n"));
    assert!(!bad.status.success(), "an unknown ladder must be refused");
    assert!(String::from_utf8_lossy(&bad.stderr).contains("ladder"));
}

/// An SCF that stops at `max_iter` must not feed a CCSD number: the closed-shell
/// CC kinds refuse it (as UCCSD does), where they used to print an energy and
/// exit successfully.
#[test]
fn closed_shell_ccsd_refuses_an_unconverged_scf() {
    let out = run_toml(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\n[basis]\nname = \"sto-3g\"\n\n\
         [scf]\nmax_iter = 2\n\n[method]\nkind = \"ccsd\"\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
    );
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        !out.status.success(),
        "an unconverged SCF must not give a CCSD run:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("SCF did not converge"), "stderr:\n{stderr}");
    assert!(!stdout.contains("CCSD corr"), "stdout:\n{stdout}");
}

/// An SCF that spends its iterations between the default density threshold of a
/// correlated reference (1e-8) and the plain SCF default (1e-6): with
/// `density_conv` left out the correlated step runs, warns once with the value
/// reached, and the certificate records it; with it named, the run is refused.
/// `run` = (method, molecule block, `max_iter` that lands between the two).
fn between_the_density_thresholds(run: (&str, &str, usize)) {
    let (kind, molecule, max_iter) = run;
    let input = |scf: &str| {
        run_toml(&format!(
            "[molecule]\n{molecule}\n\n[basis]\nname = \"sto-3g\"\n\n\
             [scf]\nmax_iter = {max_iter}\n{scf}\n[method]\nkind = \"{kind}\"\n\n\
             [mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
        ))
    };
    let out = input("");
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        out.status.success(),
        "{kind}: stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let warned = stderr
        .matches("The calculation goes on with these orbitals")
        .count();
    assert_eq!(warned, 1, "{kind}: stderr:\n{stderr}");
    assert!(
        stdout.contains("it was accepted at 1e-6"),
        "{kind}: the certificate must record it:\n{stdout}"
    );

    let named = input("density_conv = 1e-8\n");
    let stderr = String::from_utf8_lossy(&named.stderr);
    assert!(
        !named.status.success(),
        "{kind}: a named threshold that is missed must fail:\n{stderr}"
    );
    assert!(stderr.contains("did not converge"), "{kind}: {stderr}");
}

#[test]
fn closed_shell_reference_between_the_density_thresholds() {
    between_the_density_thresholds(("ccsd", "xyz = \"testdata/molecules/water.xyz\"", 6));
}

#[test]
fn open_shell_reference_between_the_density_thresholds() {
    between_the_density_thresholds((
        "rimp2",
        "xyz = \"testdata/molecules/water.xyz\"\ncharge = 1\nmultiplicity = 2",
        9,
    ));
}

/// The same for the closed-shell LinLCCD kind (RI route), which printed an
/// energy on an unconverged SCF without a word on stderr.
#[test]
fn closed_shell_linlccd_refuses_an_unconverged_scf() {
    let out = run_toml(
        "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\n[basis]\nname = \"sto-3g\"\n\n\
         [scf]\nmax_iter = 2\n\n[method]\nkind = \"linlccd\"\n\n[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
    );
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert!(
        !out.status.success(),
        "an unconverged SCF must not give a LinLCCD run:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("SCF did not converge"), "stderr:\n{stderr}");
}
