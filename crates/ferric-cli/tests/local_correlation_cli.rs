//! The CLI separates the correlation METHOD (`method.kind` = `rimp2`, `drpa`,
//! `linlccd`) from its LOCAL APPROXIMATION (`[local]`). These tests drive the
//! real binary end to end and pin what that separation promises:
//!
//! * no `[local]` is the EXACT method, and the printout and run log say so
//!   (`"<method> (exact)"`, `"local": null`);
//! * `[local] scheme = "amplitude-threshold"` states its threshold and kept
//!   fraction in the printout and logs a `local` object;
//! * exact `drpa` (the frequency route) and the ε = 0 Riccati solve agree
//!   to <= 1e-9 Ha (their quadrature and residual bars are far below it; the
//!   derived bars live in `ferric-rpa/tests/validation_drpa_frequency.rs`);
//! * the opt-in exact reference (`[local] reference`) is honest when off: no
//!   NaN in the printout, `null` in the log;
//! * the removed kinds/keys fail, and an exact `drpa` that cannot fit the
//!   memory budget is refused BEFORE the SCF with the knobs that shrink it.
//!
//! Water/6-31G with cc-pVDZ-RI: seconds per run.

use ferric_testkit::paths::use_terf_tables_in;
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

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
    results: Vec<serde_json::Value>,
    /// Whether the run log holds any SCF iteration record (`scf_iter` or
    /// `guess_scf_iter`): false means the SCF never started.
    scf_started: bool,
}

/// Run water/6-31G under `kind` with the given extra TOML sections, logging
/// JSON to a per-test file.
fn run(tag: &str, kind: &str, extra: &str) -> Run {
    run_molecule(tag, "xyz = \"testdata/molecules/water.xyz\"", kind, extra)
}

/// [`run`] on the given `[molecule]` section body.
fn run_molecule(tag: &str, molecule: &str, kind: &str, extra: &str) -> Run {
    run_basis(tag, molecule, "6-31g", kind, extra)
}

/// [`run_molecule`] in an explicit basis.
fn run_basis(tag: &str, molecule: &str, basis: &str, kind: &str, extra: &str) -> Run {
    let root = workspace_root();
    let toml_path = root.join("target").join(format!("local_cli_{tag}.toml"));
    let log_path = root.join("target").join(format!("local_cli_{tag}.jsonl"));
    let _ = std::fs::remove_file(&log_path);
    let body = format!(
        "[molecule]\n{molecule}\n\n\
         [basis]\nname = \"{basis}\"\n\n\
         [method]\nkind = \"{kind}\"\n\n\
         [scf]\nmax_iter = 200\ndensity_conv = 1e-10\ndf_guess = false\n\n\
         {extra}\n\
         [output]\njson = \"{}\"\n",
        log_path.display()
    );
    std::fs::write(&toml_path, body).expect("write temp toml");
    let out = Command::new(ferric_cli_bin())
        .arg(&toml_path)
        .current_dir(&root)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("RAYON_NUM_THREADS", "2")
        .env("FERRIC_TERF_TABLE_DIR", use_terf_tables_in(&root))
        .output()
        .expect("failed to run ferric-cli binary");
    let records: Vec<serde_json::Value> = std::fs::read_to_string(&log_path)
        .map(|log| {
            log.lines()
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .collect()
        })
        .unwrap_or_default();
    let scf_started = records.iter().any(|v| {
        v["record"]
            .as_str()
            .is_some_and(|r| r.ends_with("scf_iter"))
    });
    let results = records
        .into_iter()
        .filter(|v| v["record"] == "result")
        .collect();
    Run {
        ok: out.status.success(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        results,
        scf_started,
    }
}

fn ok_run(tag: &str, kind: &str, extra: &str) -> Run {
    assert_ok(run(tag, kind, extra), kind)
}

fn assert_ok(r: Run, kind: &str) -> Run {
    assert!(
        r.ok,
        "{kind} run failed.\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(!r.results.is_empty(), "no result record in the run log");
    for rec in &r.results {
        assert_eq!(rec["kind"], kind, "{rec}");
    }
    r
}

const MP2: &str = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n";

fn local(body: &str) -> String {
    format!("{MP2}\n[local]\nscheme = \"amplitude-threshold\"\n{body}\n")
}

/// The exact `drpa` (frequency route) and the ε = 0 Riccati solve agree to
/// <= 1e-9 Ha, the bar of the CLI-vs-library tests; the exact printout says "(exact)" and logs `local: null`,
/// the ε = 0 local one states its threshold and logs the object.
#[test]
fn exact_drpa_equals_local_eps_zero_and_says_exact() {
    let ex = ok_run("drpa_exact", "drpa", MP2);
    let lo = ok_run("drpa_eps0", "drpa", &local("eps = 0.0"));
    assert!(ex.stdout.contains("dRPA (exact)"), "{}", ex.stdout);
    assert!(!ex.stdout.contains("local:"), "{}", ex.stdout);
    assert!(ex.results[0]["components"]["local"].is_null());
    assert!(
        lo.stdout
            .contains("dRPA (local: amplitude threshold, eps = 0.0e0; kept 100.00% of amplitudes)"),
        "{}",
        lo.stdout
    );
    let l = &lo.results[0]["components"]["local"];
    assert_eq!(l["scheme"], "amplitude-threshold", "{l}");
    assert_eq!(l["eps"], 0.0, "{l}");
    assert_eq!(l["keep_fraction"], 1.0, "{l}");
    assert_eq!(l["integral_direct"], false, "{l}");
    let (a, b) = (
        ex.results[0]["total"].as_f64().unwrap(),
        lo.results[0]["total"].as_f64().unwrap(),
    );
    assert!((a - b).abs() <= 1e-9, "exact {a:.14} vs eps=0 {b:.14}");
}

/// `rs-mp2-rpa` under `[local]` against the exact RI scan, water/cc-pVDZ
/// (all electrons, cc-pVDZ-RI), erf split at the default omega, lr-rings.
///
/// The scan's default quadrature is converged (its error estimate on water is
/// below 1e-13 Ha) and the local solve is exact in frequency, so eps = 0
/// differs by the Riccati solve's stop alone; the bar is 1e-6. At eps = 1e-4
/// with plain Boys orbitals, no Fock screen and the sharp mask (`switch_ratio = 1`) the measured local error against
/// the converged scan is 1.6e-5 (lr-rings); the bar is 5e-5. The smooth cutoff fades
/// below eps, so its error must be the smaller one. With the screen and
/// λ-Boys orbitals the sharp error at eps = 1e-4 is 3e-9, so the defaults are
/// checked at 1e-3. The finite-eps run must also differ
/// from the eps = 0 one by more than 1e-6 (reachability: a route that ignored
/// eps would reproduce the eps = 0 number). The printout must carry the
/// certificate `local` line and the per-range block.
#[test]
fn rs_mp2_rpa_local_matches_the_ri_scan_and_states_eps() {
    let mp2 = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
    let water = "xyz = \"testdata/molecules/water.xyz\"";
    let go = |tag: &str, extra: &str| {
        let r = run_basis(
            tag,
            water,
            "cc-pvdz",
            "rs-mp2-rpa",
            &format!("{mp2}{extra}"),
        );
        assert!(r.ok, "{tag}: stdout:\n{}\nstderr:\n{}", r.stdout, r.stderr);
        r
    };
    let tot = |r: &Run| r.results[0]["total"].as_f64().expect("total");
    let at = |eps: &str| format!("[local]\nscheme = \"amplitude-threshold\"\neps = {eps}\n");
    let exact = go("rs_exact", "");
    let zero = go("rs_eps0", &at("0.0"));
    let boys = "1e-4\nlambda_boys = 0.0\nfock_screen = false";
    let fin = go("rs_eps1e4", &at(&format!("{boys}\nswitch_ratio = 1.0")));
    let smooth = go("rs_eps1e4_smooth", &at(boys));
    let default = go("rs_eps1e3", &at("1e-3"));
    let (e0, e1) = (tot(&zero) - tot(&exact), tot(&fin) - tot(&exact));
    assert!(e0.abs() < 1e-6, "eps = 0 vs scan {e0:e}");
    assert!(e1.abs() < 5e-5, "eps = 1e-4 vs scan {e1:e}");
    let e_smooth = tot(&smooth) - tot(&zero);
    assert!(
        e_smooth.abs() < (e1 - e0).abs(),
        "smooth {e_smooth:e}, sharp {e1:e}"
    );
    let e_default = tot(&default) - tot(&zero);
    eprintln!("defaults at eps = 1e-3: {e_default:.3e} Ha above eps = 0");
    // 7.21e-6 Ha measured on 2026-12-26, and half as much again
    assert!(
        e_default > 1e-6 && e_default < 1.1e-5,
        "the defaults at eps = 1e-3 are {e_default:.3e} Ha off eps = 0"
    );
    assert!(
        (e1 - e0).abs() > 1e-6,
        "eps = 1e-4 must move the energy: {e1:e} vs {e0:e}"
    );
    // the run log records the approximation, not only its eps
    let local = |r: &Run| r.results[0]["components"]["local"].clone();
    let maps = |eps: f64, ratio: f64, screen: Option<f64>, lambda: f64| {
        serde_json::json!({
            "scheme": "amplitude-threshold", "eps": eps, "switch_ratio": ratio,
            "fock_screen": screen, "lambda_boys": lambda,
        })
    };
    assert_eq!(local(&default), maps(1e-3, 2.0, Some(1.0), 10.0));
    assert_eq!(local(&fin), maps(1e-4, 1.0, None, 0.0));
    assert!(local(&exact).is_null(), "{}", local(&exact));
    for needle in [
        "amplitude-threshold eps = 1e-4",
        "anchored at eps = 0 only",
        "Per-range terms",
    ] {
        assert!(fin.stdout.contains(needle), "{needle}:\n{}", fin.stdout);
    }
    assert!(
        !exact.stdout.contains("amplitude-threshold"),
        "the exact scan carries no local approximation:\n{}",
        exact.stdout
    );
}

/// `[local] subtraction = "matched"`: at eps = 0 the exact scan's
/// `lr-rings`, at a finite eps another energy whose printout, certificate and log state
/// the cutoff and what was kept, with no NaN on screen.
#[test]
fn rs_mp2_rpa_matched_local_is_lr_rings_at_eps_zero_and_states_itself() {
    let go = |tag: &str, extra: &str| {
        let body = format!("[mp2]\nauxbasis = \"cc-pvdz-ri\"\n{extra}");
        let r = ok_run(tag, "rs-mp2-rpa", &body);
        assert!(!r.stdout.contains("NaN"), "{}", r.stdout);
        r
    };
    let tot = |r: &Run| r.results[0]["total"].as_f64().expect("total");
    let at = |eps: &str| {
        format!(
            "[local]\nscheme = \"amplitude-threshold\"\neps = {eps}\nsubtraction = \"matched\"\n"
        )
    };
    let exact = go("rs_matched_exact", "");
    let zero = go("rs_matched_eps0", &at("0.0"));
    let fin = go("rs_matched_eps1e3", &at("1e-3"));
    // the switch and the occupied localization reach the finite cutoff
    for (tag, key) in [
        ("ratio", "switch_ratio = 1.0"),
        ("boys", "lambda_boys = 0.0"),
    ] {
        let other = go(
            &format!("rs_matched_{tag}"),
            &format!("{}{key}\n", at("1e-3")),
        );
        assert!((tot(&other) - tot(&fin)).abs() > 1e-7, "{key} is ignored");
    }
    assert!((tot(&zero) - tot(&exact)).abs() < 1e-10);
    assert!((tot(&fin) - tot(&exact)).abs() > 1e-6, "eps is ignored");
    for needle in [
        "matched subtraction",
        "eps = 1e-3, switch_ratio = 2",
        "pairs",
    ] {
        assert!(fin.stdout.contains(needle), "{needle}:\n{}", fin.stdout);
    }
    let l = &fin.results[0]["components"]["local"];
    assert_eq!(l["subtraction"], "matched");
    let kept = l["kept_fraction"].as_f64().unwrap();
    assert!(0.0 < kept && kept < 1.0, "{l}");
    assert!(exact.results[0]["components"]["local"].is_null());
}

/// A finite ε prints the threshold and the kept fraction, and moves the
/// energy (reachability: a run that ignored eps would print 100%).
#[test]
fn local_drpa_states_eps_and_keep_fraction() {
    let lo = ok_run("drpa_eps3", "drpa", &local("eps = 1e-3\nreference = true"));
    let line = lo
        .stdout
        .lines()
        .find(|l| l.starts_with("dRPA (local: amplitude threshold, eps = 1.0e-3; kept "))
        .unwrap_or_else(|| panic!("no model line:\n{}", lo.stdout));
    assert!(!line.contains("kept 100.00%"), "{line}");
    let c = &lo.results[0]["components"];
    let keep = c["local"]["keep_fraction"].as_f64().unwrap();
    assert!(0.0 < keep && keep < 1.0, "{c}");
    assert_eq!(c["local"]["eps"], 1e-3);
    // the opt-in reference: threshold error one-sided-ish, small
    let de = c["e_corr"].as_f64().unwrap() - c["e_corr_plasmon_canonical"].as_f64().unwrap();
    assert!(de.abs() < 5e-2 && de != 0.0, "de = {de:e}");
}

/// `[local] switch_ratio` reaches the amplitude-threshold kinds: 2 is the
/// default, and the sharp mask (1) gives another energy and says so. So does
/// `lambda_boys`, whose default is 10. A ratio
/// under 1 is refused. (`opmp3`: `opmp3_kind.rs`.)
#[test]
fn switch_ratio_reaches_every_local_kind() {
    for (kind, extra) in [
        ("rimp2", ""),
        ("rimp2", "integral_direct = true\n"),
        ("drpa", ""),
        ("linlccd", ""),
    ] {
        let total = |tag: &str, body: &str| {
            let tag = format!("switch_{kind}_{}_{tag}", extra.len());
            let r = ok_run(&tag, kind, &local(&format!("{body}\n{extra}")));
            let ratio = r.results[0]["components"]["local"]["switch_ratio"].clone();
            (r.results[0]["total"].as_f64().unwrap(), ratio, r.stdout)
        };
        let default = total("default", "eps = 1e-2");
        let named = total(
            "named",
            "eps = 1e-2\nswitch_ratio = 2.0\nlambda_boys = 10.0",
        );
        let boys = total("boys", "eps = 1e-2\nlambda_boys = 0.0");
        let sharp = total("sharp", "eps = 1e-2\nswitch_ratio = 1.0");
        assert!((default.0 - named.0).abs() < 1e-10, "{kind}");
        assert!(
            (boys.0 - default.0).abs() > 1e-7,
            "{kind}: lambda_boys is ignored"
        );
        // the default keeps the elements of the sharp mask and more
        assert!(default.0 < sharp.0 - 1e-5, "{kind}: the ratio is ignored");
        assert_eq!((default.1, sharp.1), (2.0.into(), 1.0.into()), "{kind}");
        assert!(sharp.2.contains("switch_ratio = 1"), "{}", sharp.2);
    }
    let r = run(
        "switch_low",
        "rimp2",
        &local("eps = 1e-3\nswitch_ratio = 0.5"),
    );
    assert!(!r.ok && r.stderr.contains("switch_ratio"), "{}", r.stderr);
}

/// Exact `rimp2` / `linlccd` say so and log `local: null`; local runs log the
/// object; and with the reference OFF there is no NaN and the log carries
/// `null` (the printout names the opt-in key).
#[test]
fn rimp2_and_linlccd_state_their_model() {
    let ex = ok_run("rimp2_exact", "rimp2", MP2);
    assert!(ex.stdout.contains("RI-MP2 (exact)"), "{}", ex.stdout);
    assert!(ex.results[0]["components"]["local"].is_null());

    for (tag, direct) in [
        ("rimp2_local", ""),
        ("rimp2_direct", "integral_direct = true\n"),
    ] {
        let lo = ok_run(tag, "rimp2", &local(&format!("eps = 1e-3\n{direct}")));
        assert!(!lo.stdout.contains("NaN"), "{}", lo.stdout);
        assert!(
            lo.stdout.contains("E_corr(canonical RI)  = not computed")
                && lo.stdout.contains("[local] reference = true"),
            "{}",
            lo.stdout
        );
        assert!(
            lo.stdout.contains("MP2 (local: amplitude threshold"),
            "{}",
            lo.stdout
        );
        let c = &lo.results[0]["components"];
        assert!(c["e_corr_canonical_ri"].is_null(), "{c}");
        assert_eq!(c["local"]["eps"], 1e-3, "{c}");
        assert_eq!(c["local"]["integral_direct"], !direct.is_empty(), "{c}");
        // the Fock-propagated screen: on by default on both paths (κ = 1,
        // reaching the solver config the certificate is built from)
        assert_eq!(c["local"]["fock_screen"], 1.0, "{c}");
        assert!(
            lo.stdout.contains("Fock screen           = kappa 1"),
            "{}",
            lo.stdout
        );
    }
    // `fock_screen = false` turns it off on either path
    for (tag, direct) in [
        ("rimp2_incore_screen_off", ""),
        ("rimp2_direct_screen_off", "integral_direct = true\n"),
    ] {
        let off = ok_run(
            tag,
            "rimp2",
            &local(&format!("eps = 1e-3\n{direct}fock_screen = false\n")),
        );
        let c = &off.results[0]["components"];
        assert!(c["local"]["fock_screen"].is_null(), "{c}");
        assert!(
            off.stdout.contains("Fock screen           = off"),
            "{}",
            off.stdout
        );
    }

    let lex = ok_run("linlccd_exact", "linlccd", MP2);
    assert!(lex.stdout.contains("LinLCCD(hh) (exact)"), "{}", lex.stdout);
    assert!(lex.results[0]["components"]["local"].is_null());
    let llo = ok_run(
        "linlccd_eps0",
        "linlccd",
        &local("eps = 0.0\nreference = true"),
    );
    let c = &llo.results[0]["components"];
    assert_eq!(c["local"]["eps"], 0.0, "{c}");
    // eps = 0 reproduces the exact LinLCCD of the same variant
    let (a, b) = (
        c["e_corr"].as_f64().unwrap(),
        lex.results[0]["components"]["e_corr"].as_f64().unwrap(),
    );
    assert!((a - b).abs() < 1e-8, "local eps=0 {a:.12} vs exact {b:.12}");
    assert!(
        (c["e_corr_exact"].as_f64().unwrap() - b).abs() < 1e-9,
        "{c}"
    );
}

/// Keys of the run-log `timings` object (`StageTimings` fields) and of its
/// `direct` sub-object (`DirectStats` fields). Written out here, not derived
/// from the serializer, so a dropped key fails.
const STAGE_KEYS: &[&str] = &[
    "t_spaces_s",
    "t_loc_s",
    "t_assembly_s",
    "t_solve_s",
    "t_reference_s",
];
const DIRECT_KEYS: &[&str] = &[
    "strip_rows_mean",
    "strip_rows_max",
    "strip_cols_mean",
    "strip_cols_max",
    "strip_bytes_total",
    "n_eri3_shell_triples",
    "n_eri3_skipped",
    "n_metric_shell_pairs",
    "virt_cand_mean",
    "virt_cand_max",
    "t_maps_s",
    "t_eri3_s",
    "t_eri3_fill_thread_s",
    "t_eri3_eval_thread_s",
    "t_eri3_scatter_thread_s",
    "t_eri3_transform_thread_s",
    "t_eri3_setup_s",
    "n_eri3_slabs",
    "transform_flops",
    "transform_flops_own_support",
    "n_eri3_integrals",
    "n_eri3_null_blocks",
    "n_strips_built",
    "strip_exchange_bytes",
    "strip_exchange_rounds",
    "t_strip_exchange_s",
    "aux_major_task_bytes_max",
    "aux_major_concurrency",
    "aux_major_in_flight_peak",
    "aux_major_coeff_bytes",
    "n_batches",
    "batch_work_max_s",
    "batch_work_mean_s",
    "t_metric_s",
    "t_pairs_s",
    "n_pairs_here",
    "n_fit_solves",
    "fit_bytes",
    "fits_kept",
    "pair_scratch_bytes_max",
    "n_pair_waves",
    "pair_products_at_once",
    "n_strip_passes",
    "strips_on_disk",
    "memory_exact",
    "memory_metric_bytes",
    "memory_pair_block_bytes",
    "memory_pcg_vector_bytes",
    "memory_resident_peak_bytes",
    "memory_stage3_scratch_bytes",
    "memory_strips_bytes",
    "t_loc_s",
    "eri3_slab_bytes_max",
    "n_pair_skip_bounded",
    "n_pairs_empty",
    "n_pairs_proved_empty",
    "pair_fit_s",
    "pair_skip",
    "pair_skip_audit_gate_max_ratio",
    "pair_skip_audit_max_ratio",
    "pair_skip_audit_n",
    "pair_skip_audit_violations",
    "t_pair_skip_s",
];
/// Keys whose value is a JSON boolean rather than a number.
const BOOL_KEYS: &[&str] = &["fits_kept", "memory_exact", "strips_on_disk"];
/// Keys whose value is a JSON string (the resolved `pair_skip` mode).
const STRING_KEYS: &[&str] = &["pair_skip"];
/// Keys whose value is an array of finite, non-negative numbers.
const ARRAY_KEYS: &[&str] = &["pair_fit_s"];
/// The eval/scatter split of the eri3 fill is only measured with
/// `DirectConfig::split_eri3_timers`, which the CLI leaves off: NaN in the
/// library, `null` in the log.
const SPLIT_ONLY: &[&str] = &["t_eri3_eval_thread_s", "t_eri3_scatter_thread_s"];

/// Every key of `keys` is present in `obj` with a finite, non-negative
/// number (`SPLIT_ONLY` keys may instead be `null`), and `obj` has no others
/// beyond `extra`.
fn assert_timing_keys(obj: &serde_json::Value, keys: &[&str], extra: &[&str]) {
    let o = obj
        .as_object()
        .unwrap_or_else(|| panic!("not an object: {obj}"));
    for k in keys {
        let v = o.get(*k).unwrap_or_else(|| panic!("missing {k}: {obj}"));
        if SPLIT_ONLY.contains(k) && v.is_null() {
            continue;
        }
        if BOOL_KEYS.contains(k) {
            assert!(v.is_boolean(), "{k} is not a bool: {obj}");
            continue;
        }
        if STRING_KEYS.contains(k) {
            assert!(v.is_string(), "{k} is not a string: {obj}");
            continue;
        }
        if ARRAY_KEYS.contains(k) {
            let a = v
                .as_array()
                .unwrap_or_else(|| panic!("{k} is not an array: {obj}"));
            assert!(
                a.iter()
                    .all(|x| x.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0)),
                "{k} has a non-finite or negative entry: {obj}"
            );
            continue;
        }
        let x = v
            .as_f64()
            .unwrap_or_else(|| panic!("{k} is not a number: {obj}"));
        assert!(x.is_finite() && x >= 0.0, "{k} = {x}: {obj}");
    }
    assert_eq!(o.len(), keys.len() + extra.len(), "unexpected keys: {obj}");
}

/// A local `rimp2` run logs every stage timing in `components.timings`
/// (`direct: null` in core, every `DirectStats` field when integral-direct);
/// the exact run logs `timings: null`, as it logs `local: null`. Values are
/// wall-clock, so only their presence and sign are checked, never equality.
#[test]
fn rimp2_local_logs_every_stage_timing() {
    let ex = ok_run("rimp2_timings_exact", "rimp2", MP2);
    let c = &ex.results[0]["components"];
    assert!(
        c.as_object().unwrap().contains_key("timings") && c["timings"].is_null(),
        "{c}"
    );
    // the open-shell exact path writes its own record
    let oh = assert_ok(
        run_molecule(
            "rimp2_timings_exact_uhf",
            "xyz = \"testdata/molecules/oh.xyz\"\nmultiplicity = 2",
            "rimp2",
            MP2,
        ),
        "rimp2",
    );
    let c = &oh.results[0]["components"];
    assert!(
        c.as_object().unwrap().contains_key("timings") && c["timings"].is_null(),
        "{c}"
    );

    for (tag, direct) in [
        ("rimp2_timings_incore", false),
        ("rimp2_timings_direct", true),
    ] {
        let extra = if direct {
            "integral_direct = true\n"
        } else {
            ""
        };
        let lo = ok_run(tag, "rimp2", &local(&format!("eps = 1e-3\n{extra}")));
        let t = &lo.results[0]["components"]["timings"];
        assert_timing_keys(t, STAGE_KEYS, &["direct"]);
        // these stages really ran, so a timer left at its default 0 is a bug
        for k in ["t_spaces_s", "t_assembly_s", "t_solve_s"] {
            assert!(t[k].as_f64().unwrap() > 0.0, "{k}: {t}");
        }
        // the reference is off, so its timer is exactly zero
        assert_eq!(t["t_reference_s"], 0.0, "{t}");
        if direct {
            assert_timing_keys(&t["direct"], DIRECT_KEYS, &[]);
            assert!(t["direct"]["n_batches"].as_u64().unwrap() >= 1, "{t}");
            assert!(
                t["direct"]["n_eri3_shell_triples"].as_u64().unwrap() >= 1,
                "{t}"
            );
        } else {
            assert!(t["direct"].is_null(), "{t}");
        }
    }
}

/// `[local] virtual_space`: the default dense build and the opt-in local
/// build both run through the binary, print the one virtual-space line on
/// stderr, and log the build in the `local` object (with the local build's
/// thresholds and counters); eps = 0 energies agree.
#[test]
fn rimp2_local_logs_the_virtual_space_build() {
    let mut e = Vec::new();
    for (tag, vs) in [
        ("rimp2_vs_default", ""),
        ("rimp2_vs_local", "virtual_space = \"local\"\n"),
    ] {
        let lo = ok_run(
            tag,
            "rimp2",
            // the 1e-9 agreement is tighter than the 1e-7 Ha default target
            &local(&format!(
                "eps = 0.0\nintegral_direct = true\ncg_energy_target = \"strict\"\n{vs}"
            )),
        );
        let l = &lo.results[0]["components"]["local"];
        let line = l["virtual_space_log"].as_str().unwrap().to_string();
        assert!(
            lo.stderr.contains(&line),
            "the line is not printed: {}",
            lo.stderr
        );
        if vs.is_empty() {
            assert_eq!(l["virtual_space"], "dense", "{l}");
            assert!(l["virtual_space_local"].is_null(), "{l}");
            assert!(line.contains("dense VV-HV build"), "{line}");
        } else {
            assert_eq!(l["virtual_space"], "local", "{l}");
            let st = &l["virtual_space_local"];
            assert_eq!(st["tau"], 1e-9, "{st}");
            assert!(st["n_products"].as_u64().unwrap() > 0, "{st}");
            assert!(line.contains("LOCAL VV-HV build"), "{line}");
        }
        e.push(lo.results[0]["components"]["e_corr"].as_f64().unwrap());
    }
    assert!((e[0] - e[1]).abs() < 1e-9, "{e:?}");
}

/// Refused configurations fail through the binary, before any SCF output:
/// the removed kinds and keys, `[local]` without `eps`, and an exact `drpa`
/// that cannot fit the budget (naming the knobs that shrink it).
#[test]
fn refusals_fail_before_the_scf() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("old_kind_lmp2", "lmp2", MP2, "unsupported method.kind"),
        (
            "old_kind_lmp2d",
            "lmp2-direct",
            MP2,
            "unsupported method.kind",
        ),
        (
            "old_kind_lla",
            "linlccd-amplitude",
            MP2,
            "unsupported method.kind",
        ),
        ("old_key", "rimp2", "[mp2]\nlmp2_eps = 1e-4\n", "lmp2_eps"),
        (
            "old_drpa_key",
            "drpa",
            "[mp2]\ndrpa_eps = 1e-4\n",
            "drpa_eps",
        ),
        (
            "no_eps",
            "drpa",
            "[local]\nscheme = \"amplitude-threshold\"\n",
            "requires eps",
        ),
        (
            "eps_none",
            "drpa",
            "[local]\neps = 1e-4\n",
            "scheme = \"none\"",
        ),
        (
            "direct_drpa",
            "drpa",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n",
            "integral_direct",
        ),
        (
            "mask_cert_direct",
            "rimp2",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\nmask_certificate = true\n",
            "mask_certificate is available on the in-core local MP2 only",
        ),
        (
            "mask_cert_drpa",
            "drpa",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nmask_certificate = true\n",
            "mask_certificate",
        ),
        (
            "mask_cert_exact",
            "rimp2",
            "[local]\nmask_certificate = true\n",
            "scheme = \"none\"",
        ),
        (
            "local_rhf",
            "rhf",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
            "[local] applies to",
        ),
        (
            "rs_no_eps",
            "rs-mp2-rpa",
            "[local]\nscheme = \"amplitude-threshold\"\n",
            "requires eps",
        ),
        (
            "rs_direct",
            "rs-mp2-rpa",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n",
            "integral_direct",
        ),
        (
            "rs_terf",
            "rs-mp2-rpa",
            "[mp2]\nattenuator = \"terf\"\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
            "attenuator",
        ),
        (
            "rs_omega_scan",
            "rs-mp2-rpa",
            "[mp2]\nomega_scan = [0.3, 0.4]\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
            "omega_scan",
        ),
        (
            "exact_drpa_oom",
            "drpa",
            "[memory]\nbudget_gb = 1e-4\n",
            "[memory] budget_gb",
        ),
    ];
    for (tag, kind, extra, needle) in cases {
        let r = run(tag, kind, extra);
        assert!(!r.ok, "{tag}: must fail.\nstdout:\n{}", r.stdout);
        assert!(
            r.stderr.contains(needle),
            "{tag}: stderr lacks {needle:?}:\n{}",
            r.stderr
        );
        assert!(
            !r.scf_started && !r.stdout.contains("RHF energy") && r.results.is_empty(),
            "{tag}: refused only after the SCF started:\n{}",
            r.stdout
        );
    }
}

/// `[local] mask_certificate = true` prints the certificate and logs it as
/// `local.mask_certificate`; without it the log carries `null`. The interval
/// contains the canonical RI-MP2 correlation energy (`reference = true`): on
/// the in-core path that is the E* the certificate bounds.
#[test]
fn rimp2_local_mask_certificate_prints_and_logs() {
    let r = ok_run(
        "rimp2_mask_cert",
        "rimp2",
        &local("eps = 1e-4\nreference = true\nmask_certificate = true\n"),
    );
    for needle in [
        "mask certificate      = error in [",
        "unmasked E_corr*",
        "certificate bounds",
    ] {
        assert!(r.stdout.contains(needle), "{needle}:\n{}", r.stdout);
    }
    let c = &r.results[0]["components"];
    let m = &c["local"]["mask_certificate"];
    let (lo, hi) = (
        m["e_corr_interval_lo"].as_f64().unwrap(),
        m["e_corr_interval_hi"].as_f64().unwrap(),
    );
    let e_ref = c["e_corr_canonical_ri"].as_f64().unwrap();
    assert!(
        lo <= e_ref && e_ref <= hi + 1e-10,
        "{lo} <= {e_ref} <= {hi}: {m}"
    );
    assert!(m["lower_bound"].as_f64().unwrap() <= m["upper_bound"].as_f64().unwrap());
    let off = ok_run("rimp2_mask_cert_off", "rimp2", &local("eps = 1e-4\n"));
    assert!(off.results[0]["components"]["local"]["mask_certificate"].is_null());
    assert!(!off.stdout.contains("mask certificate"));
}

/// terfc + integral_direct takes the default Schwarz cut (1e-5), and a terfc
/// r0 outside the validated box is refused at load, before the SCF, with the
/// `schwarz_skip = 0.0` opt-out named. Water/6-31G, a few seconds.
#[test]
fn terfc_direct_default_schwarz_runs_and_out_of_box_r0_is_refused_at_load() {
    let body = |r0: f64, skip: &str| {
        format!(
            "{MP2}att_operator = \"terfc\"\natt_r0 = {r0}\n\n\
             [local]\nscheme = \"amplitude-threshold\"\neps = 1e-3\nintegral_direct = true\n{skip}\n"
        )
    };
    let ok = ok_run("terfc_direct_default", "att-rimp2", &body(1.0, ""));
    assert!(
        ok.results
            .iter()
            .all(|r| r["components"]["local"]["integral_direct"] == true),
        "{:?}",
        ok.results
    );

    let bad = run("terfc_direct_r0_out_of_box", "att-rimp2", &body(3.0, ""));
    assert!(!bad.ok);
    assert!(!bad.scf_started, "must be refused before the SCF");
    assert!(
        bad.stderr.contains("outside the validated range")
            && bad.stderr.contains("schwarz_skip = 0.0"),
        "{}",
        bad.stderr
    );
    // the explicit opt-out accepts the same r0
    let off = ok_run(
        "terfc_direct_r0_optout",
        "att-rimp2",
        &body(3.0, "schwarz_skip = 0.0"),
    );
    assert!(!off.results.is_empty());
}
