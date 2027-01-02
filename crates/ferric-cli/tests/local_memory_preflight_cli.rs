//! Every `[local]` kind takes the shared early memory check BEFORE the SCF
//! (`preflight_local` / `preflight_opmp3` in ferric-cli preflight.rs, both
//! `ferric_mp2::local_memory::local_memory_check` on the pre-SCF shapes).
//!
//! Per kind: at a one-byte budget the run is refused by that check (its
//! message, no SCF iteration in the run log), and the refusal reports the
//! minimum in bytes; at EXACTLY that minimum the run completes (every later
//! gate admits it too), and one byte under it refuses again. HOW THIS FAILS IF
//! BROKEN: without the pre-SCF check the run log carries `scf_iter` records
//! (the SCF ran first); a minimum the check does not itself admit fails the
//! at-minimum run with the same refusal. The integral-direct route is the one
//! exception to "completes": its map-dependent planes are charged by its own
//! post-map pre-flight, which may refuse at the early minimum.
//!
//! Water/6-31G with cc-pVDZ-RI for every kind: the refused runs stop before
//! the SCF, the admitted ones take seconds.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

/// Workspace root, resolved at RUN TIME -- see `ccsd_dispatch.rs`.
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

const REFUSAL: &str = "with [local]: the local run does not fit the memory budget";

struct Run {
    stdout: String,
    stderr: String,
    ok: bool,
    scf_started: bool,
    /// The run log's `result` record.
    result: Option<serde_json::Value>,
}

/// Run water/6-31G under `kind` with `body` (the method sections) at a budget
/// of exactly `budget` bytes.
fn run(tag: &str, kind: &str, body: &str, budget: usize) -> Run {
    run_threads(tag, kind, body, budget, 2)
}

/// [`run`] on `threads` rayon threads.
fn run_threads(tag: &str, kind: &str, body: &str, budget: usize, threads: usize) -> Run {
    let root = workspace_root();
    let toml_path = root.join("target").join(format!("local_mem_{tag}.toml"));
    let log_path = root.join("target").join(format!("local_mem_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log_path);
    // gib_to_bytes truncates: half a byte up lands on `budget` exactly
    let gib = (budget as f64 + 0.5) / (1u64 << 30) as f64;
    std::fs::write(
        &toml_path,
        format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\n\
             [basis]\nname = \"6-31g\"\n\n[method]\nkind = \"{kind}\"\n\n{body}\n\
             [memory]\nbudget_gb = {gib:.17e}\n\n[output]\njson = \"{}\"\n",
            log_path.display()
        ),
    )
    .expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml_path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", threads.to_string())
        .env_remove("FERRIC_MEM_BUDGET_GB")
        .output()
        .expect("failed to run ferric-cli binary");
    let records: Vec<serde_json::Value> = std::fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let scf_started = records.iter().any(|v| {
        v["record"]
            .as_str()
            .is_some_and(|r| r.ends_with("scf_iter"))
    });
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        ok: out.status.success(),
        scf_started,
        result: records.into_iter().find(|v| v["record"] == "result"),
    }
}

/// The minimum the refusal reports, `"(N bytes)"`.
fn reported_minimum(stderr: &str) -> usize {
    let at = stderr
        .find(" bytes)")
        .expect("refusal states the bytes it needs");
    let open = stderr[..at].rfind('(').unwrap();
    stderr[open + 1..at].parse().unwrap()
}

const MP2: &str = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n";

fn local(eps: &str) -> String {
    format!("[local]\nscheme = \"amplitude-threshold\"\neps = {eps}\n")
}

#[test]
fn every_local_kind_is_refused_before_the_scf_and_admitted_at_its_minimum() {
    // OP-MP3's exact-J/K reference builds an in-core ERI store whenever it
    // fits; local OP-MP3 releases it after the reference
    // (`incore_jk::release_store`), else this case fails at its minimum.
    let opmp3 = "[opmp3]\nreference = \"hf\"\nintegrals = \"ri\"\nauxbasis = \"cc-pvdz-ri\"\n\
                 frozen_core = 1\n";
    // (tag, kind, sections, the later gate that may stop a run at the early
    // minimum). A later gate charges planes whose size follows the eps
    // pattern or the locality maps, unknown before they exist: the
    // integral-direct route's post-map pre-flight, and the eps > 0 Riccati
    // solve's pattern-sized pool charge. The early check must still admit.
    let direct_gate = Some("lmp2_direct: refused before any integral");
    let riccati_gate = Some("dRPA Riccati solve (");
    let cases: Vec<(&str, &str, String, Option<&str>)> = vec![
        ("rimp2", "rimp2", format!("{MP2}{}", local("1e-4")), None),
        (
            "rimp2_eps0",
            "rimp2",
            format!("{MP2}{}", local("0.0")),
            None,
        ),
        (
            "rimp2_direct",
            "rimp2",
            // Its minimum (kB) is under the reference's exact J/K matrices, so
            // the reference is fitted: the case is about the local stage.
            format!(
                "{MP2}{}integral_direct = true\n\n[scf]\ndf_j_aux = \"def2-universal-jkfit\"\n\
                 df_k_aux = \"def2-universal-jkfit\"\n",
                local("1e-4")
            ),
            direct_gate,
        ),
        (
            "att_rimp2",
            "att-rimp2",
            format!("{MP2}{}", local("1e-4")),
            None,
        ),
        (
            "drpa",
            "drpa",
            format!("{MP2}{}", local("1e-3")),
            riccati_gate,
        ),
        ("drpa_eps0", "drpa", format!("{MP2}{}", local("0.0")), None),
        (
            "linlccd",
            "linlccd",
            format!("{MP2}{}", local("1e-4")),
            None,
        ),
        (
            "opmp3",
            "opmp3",
            format!("{opmp3}\n{}", local("1e-4")),
            None,
        ),
        (
            "rs_mp2_rpa",
            "rs-mp2-rpa",
            format!("{MP2}{}", local("1e-4")),
            riccati_gate,
        ),
        (
            "rs_mp2_rpa_matched",
            "rs-mp2-rpa",
            format!("{MP2}{}subtraction = \"matched\"\n", local("1e-4")),
            // the exact long-range ring checks its own plan after the SCF
            Some("RS-MP2-RPA preflight"),
        ),
        (
            "rs_mp2_rpa_eps0",
            "rs-mp2-rpa",
            format!("{MP2}{}", local("0.0")),
            None,
        ),
    ];
    let mut failures = Vec::new();
    for (tag, kind, body, later) in &cases {
        let refused = run(&format!("{tag}_one_byte"), kind, body, 1);
        assert!(
            refused.stderr.contains(REFUSAL) && refused.stderr.contains("refused before the SCF"),
            "{tag}: not the pre-SCF local refusal:\n{}",
            refused.stderr
        );
        assert!(
            !refused.scf_started,
            "{tag}: the SCF ran before the refusal"
        );
        let min = reported_minimum(&refused.stderr);
        let at = run(&format!("{tag}_at_min"), kind, body, min);
        let later_gate = later.is_some_and(|g| at.stderr.contains(g));
        if !(at.ok || later_gate) || at.stderr.contains(REFUSAL) {
            let tail: String = at
                .stderr
                .lines()
                .rev()
                .take(4)
                .collect::<Vec<_>>()
                .join(" | ");
            failures.push(format!("{tag}: failed at its own minimum {min} B: {tail}"));
        }
        let under = run(&format!("{tag}_under_min"), kind, body, min - 1);
        assert!(
            under.stderr.contains(REFUSAL) && !under.scf_started,
            "{tag}: admitted one byte under its minimum {min} B:\n{}",
            under.stderr
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A budget in which only the mask certificate does not fit: exit 0 with the
/// energy of the same run without the certificate, a warning, and the reason in
/// the run log.
///
/// The budget is the early check's minimum with the certificate. That minimum
/// admits the SCF and the solve but counts only what the certificate holds
/// whatever the pattern, not the ragged system and the amplitudes it also
/// reads, so the certificate is refused. The energies are compared at ONE
/// budget because the SCF's last digits follow its memory tier, and on one
/// thread so that they do not follow the scheduling.
#[test]
fn a_certificate_that_does_not_fit_leaves_a_successful_run() {
    let body = |cert: bool| format!("{MP2}{}mask_certificate = {cert}\n", local("1e-4"));
    let run =
        |tag: &str, cert: bool, budget: usize| run_threads(tag, "rimp2", &body(cert), budget, 1);
    let min = reported_minimum(&run("cert_one_byte", true, 1).stderr);
    let refused = run("cert_tight", true, min);
    let plain = run("cert_tight_off", false, min);
    let ample = run("cert_ample", true, 1 << 30);
    for r in [&refused, &plain, &ample] {
        assert!(r.ok, "stdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
    }
    let components = |r: &Run| r.result.as_ref().expect("result record")["components"].clone();
    let (t, p, a) = (components(&refused), components(&plain), components(&ample));
    let e_corr = t["e_corr"].as_f64().expect("e_corr");
    assert_eq!(Some(e_corr), p["e_corr"].as_f64());
    let printed = format!("E_corr(local MP2)     = {e_corr:.10} Ha");
    assert!(refused.stdout.contains(&printed), "{}", refused.stdout);

    assert!(a["local"]["mask_certificate"].is_object());
    assert!(a["local"]["mask_certificate_not_computed"].is_null());
    assert!(t["local"]["mask_certificate"].is_null());
    let why = t["local"]["mask_certificate_not_computed"]
        .as_str()
        .expect("the reason is logged");
    assert!(why.starts_with("not computed: "), "{why}");
    let warned = |r: &Run| {
        r.stderr
            .contains("warning: lmp2_amplitude: mask certificate")
    };
    assert!(
        warned(&refused) && refused.stderr.contains(why),
        "{}",
        refused.stderr
    );
    assert!(!warned(&ample) && !warned(&plain), "{}", ample.stderr);
    assert!(refused.stdout.contains(why), "{}", refused.stdout);
}
