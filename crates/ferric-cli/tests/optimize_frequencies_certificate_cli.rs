//! The certificates of `task = "optimize"` (a `certificate` run-log record) and
//! `task = "frequencies"` (`certificate` inside the `frequencies` record)
//! through the CLI binary, stamped with the build.
use std::path::PathBuf;
use std::process::Command;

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

fn run(tag: &str, body: &str) -> (String, Vec<serde_json::Value>) {
    let root = workspace_root();
    let dir = root.join("target").join("task_certificate_cli_test");
    std::fs::create_dir_all(&dir).expect("create the temp dir");
    let toml = dir.join(format!("{tag}.toml"));
    let log = dir.join(format!("{tag}.jsonl"));
    let _ = std::fs::remove_file(&log);
    std::fs::write(&toml, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml)
        .arg("--json")
        .arg(&log)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("run ferric-cli");
    assert!(
        out.status.success(),
        "{tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let records = std::fs::read_to_string(&log)
        .expect("read the run log")
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    (String::from_utf8_lossy(&out.stdout).into_owned(), records)
}

fn record<'a>(records: &'a [serde_json::Value], kind: &str) -> &'a serde_json::Value {
    records
        .iter()
        .find(|r| r["record"] == kind)
        .unwrap_or_else(|| panic!("no {kind} record in {records:?}"))
}

fn approx<'a>(c: &'a serde_json::Value, name: &str) -> &'a str {
    c["approximations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["name"] == name)
        .unwrap_or_else(|| panic!("no {name} approximation in {c}"))["detail"]
        .as_str()
        .unwrap()
}

const H2: &str = "[molecule]\nxyz = \"testdata/molecules/h2.xyz\"\n[basis]\nname = \"sto-3g\"\n";

#[test]
fn optimize_prints_and_logs_the_final_point_certificate() {
    let (stdout, records) = run(
        "opt_h2",
        &format!("{H2}[method]\nkind = \"rhf\"\ntask = \"optimize\"\n"),
    );
    assert!(
        stdout.contains("certificate\n  capability  = optimize:rhf\n"),
        "{stdout}"
    );
    let c = record(&records, "certificate");
    assert_eq!(c["capability"], "optimize:rhf");
    assert_eq!(c["grade"], "proven");
    assert_eq!(c["grade_source"], "site/src/reference/validation.md");
    assert_eq!(c["build"]["commit"], ferric_build_info::COMMIT);
    assert_eq!(approx(c, "gradient"), "analytic");
    assert!(approx(c, "optimizer").starts_with("BFGS"), "{c}");
    // The search that ran, in the config spellings (defaults here).
    assert_eq!(approx(c, "optimizer-coordinates"), "cartesian", "{c}");
    assert_eq!(approx(c, "optimizer-initial-hessian"), "lindh", "{c}");
    assert_eq!(approx(c, "optimizer-trust-update"), "ratio", "{c}");
    assert_eq!(c["warnings"], serde_json::json!([]));
    let mut body = c.clone();
    // The run-log envelope is not part of the certificate.
    body.as_object_mut()
        .unwrap()
        .retain(|k, _| !matches!(k.as_str(), "record" | "seq" | "t" | "ts"));
    let back: ferric_core::certificate::Certificate =
        serde_json::from_value(body).expect("certificate JSON parses");
    assert_eq!(back.grade, ferric_core::certificate::Grade::Proven);
}

/// The optimizer walks on the SCF-grid energy; the run then reports the energy
/// a single point at the returned geometry reports.
#[test]
fn a_cosx_optimization_ends_with_the_final_grid_pass() {
    let body = |xyz: &str, task: &str| {
        format!(
            "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"rhf\"\ntask = \"{task}\"\n\
             [scf]\nk_builder = \"cosx\"\ndensity_conv = 1e-9\n"
        )
    };
    let (stdout, records) = run(
        "opt_h2_cosx",
        &body("testdata/molecules/h2.xyz", "optimize"),
    );
    let pass = record(&records, "cosx_final_pass");
    let end = record(&records, "run_end");
    let (e_scf, e_final) = (
        pass["e_scf_grid"].as_f64().unwrap(),
        pass["e_final"].as_f64().unwrap(),
    );
    assert_ne!(e_scf, e_final, "the two grids give different energies");
    let e = end["energy"].as_f64().unwrap();
    assert!((e - e_final).abs() < 1e-8, "{e} vs {e_final}");
    assert!(stdout.contains("COSX final grid: E(SCF grid"), "{stdout}");
    let c = record(&records, "certificate");
    assert!(approx(c, "scf cosx").contains("final"), "{c}");

    // The single point at the same geometry.
    let coords: Vec<f64> = end["extra"]["final_coords_bohr"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() * ferric_core::units::BOHR_TO_ANGSTROM)
        .collect();
    let xyz = workspace_root().join("target/task_certificate_cli_test/opt_h2_cosx_final.xyz");
    let atoms: String = coords
        .chunks(3)
        .map(|r| format!("H {:.14} {:.14} {:.14}\n", r[0], r[1], r[2]))
        .collect();
    std::fs::write(&xyz, format!("2\n\n{atoms}")).unwrap();
    let (_, sp) = run("sp_h2_cosx", &body(xyz.to_str().unwrap(), "energy"));
    let e_sp = record(&sp, "run_end")["energy"].as_f64().unwrap();
    assert!((e - e_sp).abs() < 1e-8, "{e} vs single point {e_sp}");
}

#[test]
fn an_unconverged_optimization_is_not_graded() {
    let (_, records) = run(
        "opt_h2_one_step",
        &format!("{H2}[method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\nmax_steps = 1\n"),
    );
    let c = record(&records, "certificate");
    assert_eq!(c["grade"], "ungraded");
    let why = c["warnings"].as_array().unwrap().iter().any(|w| {
        w.as_str()
            .unwrap()
            .contains("grade capped from Proven to not graded: the optimizer did not converge")
    });
    assert!(why, "{c}");
}

#[test]
fn rimp2_optimize_records_its_gradient_and_caps_at_the_scf() {
    let (_, records) = run(
        "opt_rimp2",
        &format!("{H2}[method]\nkind = \"rimp2\"\ntask = \"optimize\"\n"),
    );
    let c = record(&records, "certificate");
    assert_eq!(c["capability"], "optimize:rimp2");
    assert_eq!(c["grade"], "proven");
    // An omitted [scf] jk is the RI-JK reference on the matched set
    // (def2-universal-jkfit for STO-3G).
    assert_eq!(
        approx(c, "gradient"),
        "analytic (Z-vector), RI-JK reference (def2-universal-jkfit)"
    );
}

/// Attenuated RI-MP2 optimize: its own capability, graded Proven (narrow)
/// (the task cap; no independent gradient code exists), the gradient line
/// names the RI-JK reference an omitted `[scf] jk` takes.
#[test]
fn att_rimp2_optimize_records_its_gradient_and_its_grade() {
    let (stdout, records) = run(
        "opt_att_rimp2",
        &format!("{H2}[method]\nkind = \"att-rimp2\"\ntask = \"optimize\"\n"),
    );
    assert!(
        stdout.contains("Attenuated RI-MP2 (erfc, ω=0.420 Å⁻¹)"),
        "{stdout}"
    );
    let c = record(&records, "certificate");
    assert_eq!(c["capability"], "optimize:att-rimp2");
    assert_eq!(c["grade"], "proven_narrow", "{c}");
    assert_eq!(
        approx(c, "gradient"),
        "analytic (Z-vector), RI-JK reference (def2-universal-jkfit)"
    );
}

/// `[optimize] coordinates` reaches every correlated optimization and the
/// certificate's `optimizer` line names it (RI-MP2, SCS-MP2, RPA: each ran its
/// own Cartesian-only loop before the shared one).
#[test]
fn correlated_optimizations_take_internal_coordinates_and_the_certificate_names_them() {
    for (tag, method, extra) in [
        ("opt_rimp2_int", "rimp2", ""),
        ("opt_scs_int", "scs-mp2", ""),
        (
            "opt_rpa_int",
            "pdep-rpa",
            "[rpa]\ngradient = \"analytic\"\ntrunc_thresh = 0.0\n",
        ),
    ] {
        let (_, records) = run(
            tag,
            &format!(
                "{H2}[method]\nkind = \"{method}\"\ntask = \"optimize\"\n\
                 [optimize]\ncoordinates = \"internal\"\n{extra}"
            ),
        );
        let c = record(&records, "certificate");
        assert_eq!(c["capability"], format!("optimize:{method}"));
        assert!(
            approx(c, "optimizer").contains("internal coordinates"),
            "{method}: {c}"
        );
        assert_eq!(
            approx(c, "optimizer-coordinates"),
            "internal",
            "{method}: {c}"
        );
        assert_eq!(
            approx(c, "optimizer-initial-hessian"),
            "lindh",
            "{method}: {c}"
        );
        assert_eq!(
            approx(c, "optimizer-trust-update"),
            "ratio",
            "{method}: {c}"
        );
    }
}

#[test]
fn frequencies_certificate_sits_beside_the_frequencies_fields() {
    let (stdout, records) = run(
        "freq_h2_analytic",
        &format!("{H2}[method]\nkind = \"rhf\"\ntask = \"frequencies\"\n"),
    );
    assert!(
        stdout.contains("certificate\n  capability  = frequencies:rhf\n"),
        "{stdout}"
    );
    let f = record(&records, "frequencies");
    assert!(f["frequencies_cm1"].is_array());
    let c = &f["certificate"];
    assert_eq!(c["capability"], "frequencies:rhf");
    assert_eq!(c["grade"], "proven");
    assert_eq!(c["build"]["commit"], ferric_build_info::COMMIT);
    assert_eq!(approx(c, "hessian"), f["hessian_source"].as_str().unwrap());
    assert_eq!(approx(c, "hessian"), "analytic");
}

#[test]
fn finite_difference_frequencies_record_delta_and_gradient_count() {
    let (_, records) = run(
        "freq_h2_fd",
        &format!(
            "{H2}[method]\nkind = \"rhf\"\ntask = \"frequencies\"\n[frequencies]\nhessian = \"fd\"\n"
        ),
    );
    let f = record(&records, "frequencies");
    let c = &f["certificate"];
    let h = approx(c, "hessian");
    assert!(h.starts_with("finite-difference"), "{h}");
    assert!(
        h.contains(&format!(
            "{} gradient evaluation(s)",
            f["n_gradient_evaluations"]
        )),
        "{h}"
    );
    assert_eq!(c["grade"], "proven");
}
