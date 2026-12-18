//! Every `[local]` kind takes the shared early memory check BEFORE the SCF
//! (`preflight_local` / `preflight_opmp3` in ferric-cli lib.rs, both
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
    stderr: String,
    ok: bool,
    scf_started: bool,
}

/// Run water/6-31G under `kind` with `body` (the method sections) at a budget
/// of exactly `budget` bytes.
fn run(tag: &str, kind: &str, body: &str, budget: usize) -> Run {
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
        .env("RAYON_NUM_THREADS", "2")
        .env_remove("FERRIC_MEM_BUDGET_GB")
        .output()
        .expect("failed to run ferric-cli binary");
    let scf_started = std::fs::read_to_string(&log_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .any(|v| {
            v["record"]
                .as_str()
                .is_some_and(|r| r.ends_with("scf_iter"))
        });
    Run {
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        ok: out.status.success(),
        scf_started,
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
            format!("{MP2}{}integral_direct = true\n", local("1e-4")),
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
