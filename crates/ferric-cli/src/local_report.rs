//! What a local-correlation run prints and logs: settings, timings and the
//! truncation certificate.

use crate::config;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;

/// A local (amplitude-threshold) run's model, as every printout and run-log
/// record of `rimp2`/`drpa`/`linlccd` states it.
pub(crate) struct LocalPrint {
    pub(crate) eps: f64,
    pub(crate) maps: ferric_mp2::certificate::LocalMaps,
    pub(crate) keep_fraction: f64,
    pub(crate) integral_direct: bool,
}

/// The first line of a `rimp2`/`drpa`/`linlccd` result block: the method
/// and its model, `"<method> (exact)"` or `"<method> (local: amplitude
/// threshold, eps = <eps>; kept <x>% of amplitudes)"`. The threshold is part
/// of the model, so a local number never prints without it. A `switch_ratio`
/// other than the default follows it.
pub(crate) fn model_label(method: &str, local: Option<&LocalPrint>) -> String {
    match local {
        None => format!("{method} (exact)"),
        Some(l) => format!(
            "{method} (local: amplitude threshold{}, eps = {:.1e}{}; kept {:.2}% of amplitudes)",
            if l.integral_direct {
                ", integral-direct"
            } else {
                ""
            },
            l.eps,
            if l.maps.switch_ratio == ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT {
                String::new()
            } else {
                format!(", switch_ratio = {}", l.maps.switch_ratio)
            },
            100.0 * l.keep_fraction
        ),
    }
}

/// The run-log `local` component of a `rimp2`/`drpa`/`linlccd` result:
/// `null` for the exact method, else the scheme, threshold, the maps beside it
/// (`LocalMaps::fields`), kept fraction and whether the integral-direct path ran.
pub(crate) fn local_json(local: Option<&LocalPrint>) -> serde_json::Value {
    match local {
        None => serde_json::Value::Null,
        Some(l) => {
            let mut j = local_maps_json(l.eps, &l.maps);
            j["keep_fraction"] = serde_json::json!(l.keep_fraction);
            j["integral_direct"] = serde_json::json!(l.integral_direct);
            j
        }
    }
}

/// The scheme, `eps` and the maps of a local run.
pub(crate) fn local_maps_json(
    eps: f64,
    maps: &ferric_mp2::certificate::LocalMaps,
) -> serde_json::Value {
    let mut j = serde_json::json!({
        "scheme": config::LocalScheme::AmplitudeThreshold.as_str(),
        "eps": eps,
    });
    for (k, v) in maps.fields() {
        j[k] = serde_json::json!(v);
    }
    j
}

/// A certificate value as JSON (non-finite floats become `null`, as
/// serde_json does for any NaN).
fn cert_value_json(v: &ferric_mp2::lmp2_certificate::CertValue) -> serde_json::Value {
    use ferric_mp2::lmp2_certificate::CertValue as V;
    match v {
        V::Null => serde_json::Value::Null,
        V::Bool(b) => serde_json::json!(b),
        V::Usize(n) => serde_json::json!(n),
        V::F64(x) => serde_json::json!(x),
        V::Str(s) => serde_json::json!(s),
        V::StrList(l) => serde_json::json!(l),
        V::Map(m) => serde_json::Value::Object(
            m.iter()
                .map(|(k, x)| (k.to_string(), cert_value_json(x)))
                .collect(),
        ),
    }
}

/// The run-log `local` component of an amplitude-threshold LMP2 result:
/// [`local_json`] plus every certificate field
/// ([`ferric_mp2::lmp2_certificate::Lmp2Certificate::fields`]) and the
/// build that produced the number (`build_commit`, `build_dirty`: `null`
/// when unknown).
pub(crate) fn lmp2_local_json(
    local: &LocalPrint,
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
) -> serde_json::Value {
    let mut j = local_json(Some(local));
    if let Some(obj) = j.as_object_mut() {
        for (k, v) in cert.fields() {
            obj.insert(k.to_string(), cert_value_json(&v));
        }
        obj.insert(
            "build_commit".to_string(),
            serde_json::json!(ferric_build_info::COMMIT),
        );
        obj.insert(
            "build_dirty".to_string(),
            serde_json::json!(ferric_build_info::DIRTY),
        );
    }
    j
}

/// [`lmp2_local_json`] plus the virtual-space build report
/// (`ferric_mp2::vvhv_local::VirtualSpaceReport::fields`).
pub(crate) fn lmp2_local_json_with_vs(
    local: &LocalPrint,
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
    r: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Result,
) -> serde_json::Value {
    let mut j = lmp2_local_json(local, cert);
    if let Some(obj) = j.as_object_mut() {
        for (k, v) in r.virtual_space.fields(&r.timings) {
            obj.insert(k.to_string(), cert_value_json(&v));
        }
        let lb = &r.lambda_boys;
        for (k, v) in [
            ("localization", serde_json::json!(lb.localization.name())),
            ("lambda_boys", serde_json::json!(lb.lambda)),
            ("lambda_boys_sweeps", serde_json::json!(lb.sweeps)),
            (
                "lambda_boys_newton_iters",
                serde_json::json!(lb.newton_iters),
            ),
            ("lambda_boys_max_grad", serde_json::json!(lb.max_grad)),
            ("lambda_boys_newton_step", serde_json::json!(lb.newton_step)),
            ("lambda_boys_t_s", serde_json::json!(lb.t_s)),
            (
                "boys_maximum_unconfirmed",
                serde_json::json!(lb.maximum_unconfirmed),
            ),
        ] {
            obj.insert(k.to_string(), v);
        }
    }
    j
}

/// The log's name for occupieds localized without the λ-Boys weight.
fn unweighted_localization(scheme: ferric_mo::localize::OccupiedScheme) -> String {
    if scheme == Default::default() {
        "Boys (lambda_boys = 0)".to_string()
    } else {
        format!("{} (localization)", scheme.name())
    }
}

/// The printout's occupied-localization line: plain Boys at λ = 0, else λ,
/// Jacobi sweeps, Newton iterations, final gradient, last Newton step and
/// wall time of the λ-Boys stage.
pub(crate) fn lambda_boys_line(lb: &ferric_mo::boys::LambdaBoysReport) -> String {
    if lb.lambda == 0.0 {
        unweighted_localization(lb.localization)
    } else {
        format!(
            "lambda-Boys, lambda_boys = {} ({} sweeps + {} Newton, max |grad| {:.1e}, \
             step {:.1e}, {:.2} s)",
            lb.lambda, lb.sweeps, lb.newton_iters, lb.max_grad, lb.newton_step, lb.t_s
        )
    }
}

/// The model certificate of an LMP2 run, with the integral-direct stage-5
/// counters when `maps` carries the direct stats.
pub(crate) fn lmp2_certificate<T>(
    lcfg: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config,
    dcfg: Option<&ferric_mp2::lmp2_direct::DirectConfig>,
    r: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Result,
    maps: &Option<(T, ferric_mp2::lmp2_direct::DirectStats)>,
    mol: &Molecule,
    bs: &BasisSet,
    op: &Operator,
) -> ferric_mp2::lmp2_certificate::Lmp2Certificate {
    let shape = ferric_mp2::lmp2_certificate::SystemShape::new(mol, bs);
    ferric_mp2::lmp2_certificate::Lmp2Certificate::new(lcfg, dcfg, r, &shape, op)
        .with_direct_stats(maps.as_ref().map(|m| &m.1))
}

/// The run-log `timings` component of an amplitude-threshold LMP2 result:
/// every [`ferric_mp2::lmp2_amplitude::StageTimings`] field (seconds), plus
/// `"direct"`: every [`ferric_mp2::lmp2_direct::DirectStats`] field (seconds
/// and counts) on the integral-direct path, `null` on the in-core one. Keys
/// are the Rust field names. Wall-clock: NOT reproducible, so no test may
/// compare it bitwise. A NaN (the eval/scatter split when
/// `split_eri3_timers` is off) is logged as `null`. Exact runs log
/// `"timings": null`, as they log `"local": null`.
///
/// Both structs are destructured exhaustively, so a new field is a compile
/// error here rather than a silently unlogged timer.
pub(crate) fn lmp2_timings_json(
    t: &ferric_mp2::lmp2_amplitude::StageTimings,
    direct: Option<&ferric_mp2::lmp2_direct::DirectStats>,
) -> serde_json::Value {
    let ferric_mp2::lmp2_amplitude::StageTimings {
        t_spaces_s,
        t_loc_s: stage_t_loc_s,
        t_assembly_s,
        t_solve_s,
        t_reference_s,
    } = t;
    let direct = direct.map_or(serde_json::Value::Null, |d| {
        let ferric_mp2::lmp2_direct::DirectStats {
            strip_rows_mean,
            strip_rows_max,
            strip_cols_mean,
            strip_cols_max,
            strip_bytes_total,
            n_strips_built,
            strip_exchange_bytes,
            strip_exchange_rounds,
            t_strip_exchange_s,
            n_eri3_shell_triples,
            n_eri3_skipped,
            n_metric_shell_pairs,
            virt_cand_mean,
            virt_cand_max,
            t_maps_s,
            t_eri3_s,
            t_eri3_fill_thread_s,
            t_eri3_eval_thread_s,
            t_eri3_scatter_thread_s,
            t_eri3_transform_thread_s,
            t_eri3_setup_s,
            n_eri3_slabs,
            transform_flops,
            transform_flops_own_support,
            n_eri3_integrals,
            n_eri3_null_blocks,
            aux_major_task_bytes_max,
            aux_major_concurrency,
            aux_major_in_flight_peak,
            aux_major_coeff_bytes,
            n_batches,
            batch_work_max_s,
            batch_work_mean_s,
            t_metric_s,
            t_pairs_s,
            n_pairs_here,
            n_fit_solves,
            fit_bytes,
            fits_kept,
            t_loc_s,
            memory,
            pair_scratch_bytes_max,
            n_pair_waves,
            pair_products_at_once,
            n_strip_passes,
            strips_on_disk,
            eri3_slab_bytes_max,
            pair_fit_s,
            pair_skip,
            n_pair_skip_bounded,
            n_pairs_proved_empty,
            n_pairs_empty,
            t_pair_skip_s,
            pair_skip_audit_n,
            pair_skip_audit_max_ratio,
            pair_skip_audit_gate_max_ratio,
            pair_skip_audit_violations,
        } = d;
        let mut out = serde_json::json!({
            "strip_rows_mean": strip_rows_mean,
            "strip_rows_max": strip_rows_max,
            "strip_cols_mean": strip_cols_mean,
            "strip_cols_max": strip_cols_max,
            "strip_bytes_total": strip_bytes_total,
            "n_strips_built": n_strips_built,
            "n_eri3_shell_triples": n_eri3_shell_triples,
            "n_eri3_skipped": n_eri3_skipped,
            "n_metric_shell_pairs": n_metric_shell_pairs,
            "virt_cand_mean": virt_cand_mean,
            "virt_cand_max": virt_cand_max,
            "t_maps_s": t_maps_s,
            "t_eri3_s": t_eri3_s,
            "t_eri3_fill_thread_s": t_eri3_fill_thread_s,
            "t_eri3_eval_thread_s": t_eri3_eval_thread_s,
            "t_eri3_scatter_thread_s": t_eri3_scatter_thread_s,
            "t_eri3_transform_thread_s": t_eri3_transform_thread_s,
            "t_eri3_setup_s": t_eri3_setup_s,
            "n_eri3_slabs": n_eri3_slabs,
            "transform_flops": transform_flops,
            "transform_flops_own_support": transform_flops_own_support,
            "n_eri3_integrals": n_eri3_integrals,
            "n_eri3_null_blocks": n_eri3_null_blocks,
            "aux_major_task_bytes_max": aux_major_task_bytes_max,
            "aux_major_concurrency": aux_major_concurrency,
            "aux_major_in_flight_peak": aux_major_in_flight_peak,
            "aux_major_coeff_bytes": aux_major_coeff_bytes,
            "n_batches": n_batches,
            "batch_work_max_s": batch_work_max_s,
            "batch_work_mean_s": batch_work_mean_s,
            "t_metric_s": t_metric_s,
            "t_pairs_s": t_pairs_s,
            "n_pairs_here": n_pairs_here,
            "n_fit_solves": n_fit_solves,
            "fit_bytes": fit_bytes,
            "fits_kept": fits_kept,
            "t_loc_s": t_loc_s,
        });
        // A second object: one json! literal this long hits the macro
        // recursion limit.
        let gate = serde_json::json!({
            "strip_exchange_bytes": strip_exchange_bytes,
            "strip_exchange_rounds": strip_exchange_rounds,
            "t_strip_exchange_s": t_strip_exchange_s,
            "pair_scratch_bytes_max": pair_scratch_bytes_max,
            "n_pair_waves": n_pair_waves,
            "pair_products_at_once": pair_products_at_once,
            "n_strip_passes": n_strip_passes,
            "strips_on_disk": strips_on_disk,
            "eri3_slab_bytes_max": eri3_slab_bytes_max,
            "pair_fit_s": pair_fit_s,
            "memory_strips_bytes": memory.strips_bytes,
            "memory_metric_bytes": memory.metric_bytes,
            "memory_stage3_scratch_bytes": memory.stage3_scratch_bytes,
            "memory_pair_block_bytes": memory.pair_block_bytes,
            "memory_pcg_vector_bytes": memory.pcg_vector_bytes,
            "memory_exact": memory.exact,
            "memory_resident_peak_bytes": memory.resident_peak(),
        });
        let skip = serde_json::json!({
            "pair_skip": pair_skip.as_config_str(),
            "n_pair_skip_bounded": n_pair_skip_bounded,
            "n_pairs_proved_empty": n_pairs_proved_empty,
            "n_pairs_empty": n_pairs_empty,
            "t_pair_skip_s": t_pair_skip_s,
            "pair_skip_audit_n": pair_skip_audit_n,
            "pair_skip_audit_max_ratio": pair_skip_audit_max_ratio,
            "pair_skip_audit_gate_max_ratio": pair_skip_audit_gate_max_ratio,
            "pair_skip_audit_violations": pair_skip_audit_violations,
        });
        for extra in [gate, skip] {
            if let (Some(o), serde_json::Value::Object(g)) = (out.as_object_mut(), extra) {
                o.extend(g);
            }
        }
        out
    });
    serde_json::json!({
        "t_spaces_s": t_spaces_s,
        "t_loc_s": stage_t_loc_s,
        "t_assembly_s": t_assembly_s,
        "t_solve_s": t_solve_s,
        "t_reference_s": t_reference_s,
        "direct": direct,
    })
}

/// The exact-reference lines of a local run's printout.
///
/// `e_ref` is `None` when the (opt-in, `[local] reference = true`) reference
/// was not computed: the output then SAYS so, instead of printing the
/// library's NaN sentinel and a NaN difference. `ref_label` names the
/// reference line, `err_label` the difference line; `err_note` is its
/// parenthetical.
pub(crate) fn local_reference_lines(
    e_corr: f64,
    e_ref: Option<f64>,
    ref_label: &str,
    err_label: &str,
    err_note: &str,
) -> Vec<String> {
    match e_ref {
        Some(e_ref) => vec![
            format!("  {ref_label:<22}= {e_ref:.10} Ha"),
            format!("  {err_label:<22}= {:+.3e} Ha ({err_note})", e_corr - e_ref),
        ],
        None => vec![format!(
            "  {ref_label:<22}= not computed (opt-in: set [local] reference = true)"
        )],
    }
}

/// The local-MP2 certificate lines of the CLI printout: validation grade,
/// ε trust, the memory of the PCG, and every out-of-range warning.
pub(crate) fn print_lmp2_certificate(cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate) {
    println!("  validation            = {}", cert.validation_grade);
    println!("  eps trust             = {}", cert.eps_trust);
    println!(
        "  PCG matvec plan       = {:.3} GB ({} matvec; {:.3} GB resident beside it)",
        cert.solve_plan_bytes as f64 / 1e9,
        cert.matvec_path,
        cert.solve_resident_bytes as f64 / 1e9
    );
    println!(
        "  PCG tolerance         = {:.0e} ({}{}), true relres {:.2e}, solver-error bound {:.2e} Ha",
        cert.cg_rtol,
        cert.cg_rtol_source,
        if cert.cg_tightened { ", tightened" } else { "" },
        cert.cg_true_relres,
        cert.cg_energy_error_bound
    );
    for w in &cert.warnings {
        println!("  out of validated range: {w}");
    }
    for w in &cert.solver_warnings {
        println!("  PCG solver warning: {w}");
    }
    for line in mask_certificate_report(cert) {
        println!("{line}");
    }
}

/// The printout of a requested mask certificate: its lines, or why it was not
/// computed; empty when it was not requested.
pub(crate) fn mask_certificate_report(
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
) -> Vec<String> {
    let missing = &cert.mask_certificate_not_computed;
    let missing = missing
        .iter()
        .map(|why| format!("  mask certificate      = {why}"));
    let computed = cert
        .mask_certificate
        .iter()
        .flat_map(mask_certificate_lines);
    computed.chain(missing).collect()
}

/// `x` printed by `fmt` (nearest) and moved one `unit` of the last printed
/// digit outward when that rounded inward: the printed number is `>= x` for
/// `up`, `<= x` otherwise. `unit` reads the printed text, whose exponent sets
/// the last digit in `e` notation.
fn round_outward(
    x: f64,
    up: bool,
    fmt: impl Fn(f64) -> String,
    unit: impl Fn(&str) -> f64,
) -> String {
    let text = fmt(x);
    let shown: f64 = text.parse().unwrap_or(f64::NAN);
    if up && shown < x {
        fmt(shown + unit(&text))
    } else if !up && shown > x {
        fmt(shown - unit(&text))
    } else {
        text
    }
}

/// [`round_outward`] in `e` notation with `digits` decimals.
pub(crate) fn sci_outward(x: f64, digits: usize, up: bool) -> String {
    round_outward(
        x,
        up,
        |v| format!("{v:.digits$e}"),
        |text| {
            let exp = text.split_once('e').map_or("0", |(_, e)| e);
            format!("1e{}", exp.parse::<i32>().unwrap_or(0) - digits as i32)
                .parse()
                .unwrap_or(0.0)
        },
    )
}

/// [`round_outward`] with ten decimals (energies, Ha).
pub(crate) fn energy_outward(x: f64, up: bool) -> String {
    round_outward(x, up, |v| format!("{v:.10}"), |_| 1e-10)
}

/// The printout lines of a Hylleraas mask certificate: the bounds and the
/// interval on the unmasked energy (rounded outward), the corrected energy,
/// the near set and the cost, and what the interval does and does not cover.
fn mask_certificate_lines(m: &ferric_mp2::lmp2_mask_certificate::MaskCertificate) -> Vec<String> {
    vec![
        format!(
            "  mask certificate      = error in [{}, {}] Ha, estimate {:.3e} Ha",
            sci_outward(m.lower_bound, 3, false),
            sci_outward(m.upper_bound, 3, true),
            m.error_estimate
        ),
        format!(
            "  unmasked E_corr*      = [{}, {}] Ha; E_corr - estimate = {:.10} Ha",
            energy_outward(m.e_corr_interval[0], false),
            energy_outward(m.e_corr_interval[1], true),
            m.e_corr_corrected
        ),
        format!(
            "  certificate cost      = {:.3} s; near set {} of {} dropped ({} kept); \
             near/far bound {}/{} Ha",
            m.t_s,
            m.n_near,
            m.n_near + m.n_far,
            m.n_kept,
            sci_outward(m.near_upper, 2, true),
            sci_outward(m.far_upper, 2, true)
        ),
        format!(
            "  certificate bounds    = {}",
            ferric_mp2::lmp2_mask_certificate::SCOPE
        ),
    ]
}
