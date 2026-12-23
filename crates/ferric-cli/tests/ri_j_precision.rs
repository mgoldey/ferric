//! `[scf] ri_j_precision`, end to end through the CLI: the default stores the
//! RI-J tensor as f32 for `task = "energy"` and f64 for `task = "optimize"` /
//! `"frequencies"` (Matt 2026-11-08: the f32 surface is jagged between nearby
//! geometries), `"f64"` and `"f32"` are honoured as given on every task, the
//! run log records the requested precision and why (`run_start` header,
//! `ri_j_tensor` `precision_source`), the run log
//! records the precision the tensor was stored at (`ri_j_tensor`) and the
//! certificate names it, the f64 run equals the library `solve_rhf` with
//! `ri_j_precision: Some(F64)` bit for bit, and an unknown value is refused
//! before any integral is built.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_j::RiJPrecision;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[path = "support/cli_bin.rs"]
mod cli_bin;
use cli_bin::ferric_cli_bin;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

const SCF: &str = "max_iter = 200\nenergy_conv = 1e-12\ndensity_conv = 1e-10\n";

/// An energy input. Its exact K keeps a four-centre build, so the default
/// DF-guess pre-stage would run before the ladder and the run would no
/// longer be the library's plain `solve_rhf`; `df_guess = false` pins that.
fn input(tag: &str, scf_extra: &str) -> PathBuf {
    input_task(tag, "energy", &format!("df_guess = false\n{scf_extra}"))
}

fn input_task(tag: &str, task: &str, scf_extra: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferric-rijp-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toml = dir.join("in.toml");
    let xyz = workspace_root().join("testdata/molecules/water.xyz");
    std::fs::write(
        &toml,
        format!(
            "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"6-31g\"\n[method]\nkind = \"rhf\"\n\
             task = \"{task}\"\n[output]\njson = \"{json}\"\n[scf]\n{SCF}\
             df_j_aux = \"def2-universal-jkfit\"\n{scf_extra}",
            xyz = xyz.display(),
            json = dir.join("run.jsonl").display(),
        ),
    )
    .unwrap();
    toml
}

fn run(toml: &Path) -> Output {
    Command::new(ferric_cli_bin())
        .arg(toml)
        .current_dir(workspace_root())
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .expect("run ferric-cli")
}

fn records(toml: &Path, kind: &str) -> Vec<serde_json::Value> {
    let log = std::fs::read_to_string(toml.with_file_name("run.jsonl")).expect("run log");
    log.lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v.get("record").and_then(|r| r.as_str()) == Some(kind))
        .collect()
}

fn text(o: &Output) -> String {
    format!(
        "status {:?}\nstdout:\n{}\nstderr:\n{}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// What one run stored the RI-J tensor at, its energy and the certificate's
/// `ri-j` detail.
fn outcome(toml: &Path) -> (String, f64, String) {
    let o = run(toml);
    assert!(o.status.success(), "{}", text(&o));
    // The MINAO free-atom SCFs log their own (always f64) RI-J tensors first;
    // the molecule's SCF is the last record.
    let tensor = records(toml, "ri_j_tensor");
    assert!(!tensor.is_empty(), "no ri_j_tensor record");
    for atom in &tensor[..tensor.len() - 1] {
        assert_eq!(atom["precision"], "f64", "free-atom guess SCF: {atom}");
    }
    let used = tensor.last().unwrap()["precision"]
        .as_str()
        .unwrap()
        .to_string();
    let end = records(toml, "run_end");
    let end = end.last().expect("run_end");
    let e = end["energy"].as_f64().unwrap();
    let detail = end["extra"]["certificate"]["approximations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == "ri-j")
        .map(|a| a["detail"].as_str().unwrap().to_string())
        .expect("ri-j approximation");
    (used, e, detail)
}

fn library_energy(p: RiJPrecision) -> f64 {
    let xyz = workspace_root().join("testdata/molecules/water.xyz");
    let mol = Molecule::load_xyz(xyz.to_str().unwrap()).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10)
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_ri_j_precision(p);
    solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
        .unwrap()
        .energy
}

#[test]
fn the_default_is_f32_and_each_explicit_value_is_honoured_and_recorded() {
    let (d_used, d_e, d_cert) = outcome(&input("default", ""));
    assert_eq!(d_used, "f32", "default");
    assert!(
        d_cert.ends_with("f32 tensor storage (requested f32: default)"),
        "{d_cert}"
    );

    let (f32_used, f32_e, _) = outcome(&input("f32", "ri_j_precision = \"f32\"\n"));
    assert_eq!(f32_used, "f32");
    assert_eq!(f32_e.to_bits(), d_e.to_bits(), "explicit f32 != default");

    let (f64_used, f64_e, f64_cert) = outcome(&input("f64", "ri_j_precision = \"f64\"\n"));
    assert_eq!(f64_used, "f64");
    assert!(
        f64_cert.ends_with("f64 tensor storage (requested f64: explicit)"),
        "{f64_cert}"
    );
    assert_ne!(
        f64_e.to_bits(),
        d_e.to_bits(),
        "f32 left the energy unchanged"
    );
    // The CLI's f64 run is the library's f64 run.
    assert_eq!(f64_e.to_bits(), library_energy(RiJPrecision::F64).to_bits());
    assert_eq!(d_e.to_bits(), library_energy(RiJPrecision::F32).to_bits());
}

/// An f32 request whose tensor is not held in f32 says so, and why, where the
/// run is read later: the `ri_j_tensor` record, a record of the reason, and the
/// certificate. Under `auto` a 10 kB budget (below the ~40 kB f32 tensor)
/// gives the default Split-RI-J in f64 (`ri_j_auto_split`), while an explicit
/// f32 keeps the f32 values, streamed (`ri_j_f32_streamed`), and so the energy
/// of a run with room; under `disk` the f32 tier is declined by the policy
/// (`ri_j_f32_declined`).
#[test]
fn an_f32_request_that_is_not_held_in_f32_is_recorded_with_the_reason() {
    const TIGHT: &str = "[memory]\nbudget_gb = 1e-5\n";
    let f32_set = "ri_j_precision = \"f32\"\n";
    let (_, roomy, _) = outcome(&input("roomy", f32_set));
    let cases = [
        (
            "default",
            TIGHT.to_string(),
            "f64",
            "default",
            "ri_j_auto_split",
            "memory budget",
        ),
        (
            "explicit",
            format!("{f32_set}{TIGHT}"),
            "f32",
            "explicit",
            "ri_j_f32_streamed",
            "the f32 tensor needs",
        ),
        (
            "disk",
            format!("{f32_set}jk_storage = \"disk\"\n"),
            "f64",
            "explicit",
            "ri_j_f32_declined",
            "keeps the tensor out of core",
        ),
    ];
    for (tag, extra, stored, source, kind, why) in cases {
        let toml = input(&format!("tight-{tag}"), &extra);
        let (used, e, cert) = outcome(&toml);
        assert_eq!(used, stored, "{tag}: the stored precision");
        let last = records(&toml, "ri_j_tensor").pop().unwrap();
        assert_eq!(last["precision_requested"], "f32", "{tag}: {last}");
        let notes = records(&toml, kind);
        assert_eq!(notes.len(), 1, "{tag}: {kind} records {notes:?}");
        let reason = notes[0]["reason"].as_str().unwrap();
        assert!(reason.contains(why), "{tag}: {reason}");
        assert!(
            cert.ends_with(&format!(
                "{stored} tensor storage (requested f32: {source})"
            )),
            "{tag}: {cert}"
        );
        if stored == "f32" {
            assert!((e - roomy).abs() < 1e-10, "{tag}: {e} vs {roomy}");
        }
    }
}

/// The run-start header's `(ri_j_precision, resolved, source, task)`.
fn header(toml: &Path) -> (serde_json::Value, String, String, String) {
    let start = records(toml, "run_start");
    let c = &start.first().expect("run_start")["config"];
    let s = |k: &str| {
        c[k].as_str()
            .unwrap_or_else(|| panic!("{k}: {c}"))
            .to_string()
    };
    (
        c["ri_j_precision"].clone(),
        s("ri_j_precision_resolved"),
        s("ri_j_precision_source"),
        s("ri_j_task"),
    )
}

/// The molecule's `ri_j_tensor` records (the MINAO free-atom SCFs pin f64
/// explicitly and are left out): `(precision, precision_source)` of each.
fn molecule_tensors(toml: &Path) -> Vec<(String, String)> {
    let all = records(toml, "ri_j_tensor");
    let pairs: Vec<(String, String)> = all
        .iter()
        .map(|r| {
            (
                r["precision"].as_str().unwrap().to_string(),
                r["precision_source"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    // Free-atom guess SCFs are f64/explicit; keep everything else, plus the
    // last record (the molecule's own SCF at the final geometry) always.
    let mut out: Vec<_> = pairs[..pairs.len().saturating_sub(1)]
        .iter()
        .filter(|(p, src)| !(p == "f64" && src == "explicit"))
        .cloned()
        .collect();
    out.extend(pairs.last().cloned());
    out
}

/// Geometry and frequency tasks default to the f64 tensor (recorded as the
/// task default), an explicit `"f32"` is honoured for them (recorded as
/// explicit), and the same input as `task = "energy"` still defaults to f32.
#[test]
fn geometry_and_frequency_tasks_default_to_f64_and_honour_an_explicit_f32() {
    const OPT: &str = "[optimize]\nmax_steps = 2\n";
    for task in ["optimize", "frequencies"] {
        let extra_default = if task == "optimize" { OPT } else { "" };
        // Unset: f64, because of the task.
        let toml = input_task(&format!("{task}-default"), task, extra_default);
        let o = run(&toml);
        assert!(o.status.success(), "{task}: {}", text(&o));
        assert_eq!(
            header(&toml),
            (
                serde_json::Value::Null,
                "f64".into(),
                "geometry-task default".into(),
                "geometry".into()
            ),
            "{task}"
        );
        let tensors = molecule_tensors(&toml);
        assert!(!tensors.is_empty(), "{task}: no ri_j_tensor record");
        for t in &tensors {
            assert_eq!(
                (t.0.as_str(), t.1.as_str()),
                ("f64", "geometry-task default"),
                "{task}: {tensors:?}"
            );
        }

        // Explicit f32 wins.
        let extra = format!("ri_j_precision = \"f32\"\n{extra_default}");
        let toml = input_task(&format!("{task}-f32"), task, &extra);
        let o = run(&toml);
        assert!(o.status.success(), "{task} f32: {}", text(&o));
        assert_eq!(
            header(&toml),
            (
                serde_json::Value::from("f32"),
                "f32".into(),
                "explicit".into(),
                "geometry".into()
            ),
            "{task} f32"
        );
        let tensors = molecule_tensors(&toml);
        assert!(
            tensors.iter().any(|t| t.0 == "f32" && t.1 == "explicit"),
            "{task} f32: {tensors:?}"
        );
        assert!(
            tensors.iter().all(|t| t.1 != "geometry-task default"),
            "{task} f32: {tensors:?}"
        );
    }

    // A single point keeps the f32 default (and says why).
    let toml = input("energy-header", "");
    let o = run(&toml);
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(
        header(&toml),
        (
            serde_json::Value::Null,
            "f32".into(),
            "default".into(),
            "energy".into()
        )
    );
    assert_eq!(
        molecule_tensors(&toml).last().unwrap(),
        &("f32".to_string(), "default".to_string())
    );
}

#[test]
fn an_unknown_ri_j_precision_is_refused() {
    let toml = input("bad", "ri_j_precision = \"half\"\n");
    let o = run(&toml);
    assert!(!o.status.success(), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("ri_j_precision") && t.contains("\"f64\""), "{t}");
}
