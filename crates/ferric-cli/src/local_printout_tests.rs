use super::{
    energy_outward, local_json, local_reference_lines, model_label, sci_outward, LocalPrint,
};

/// A printed bound must still be one: nearest rounding prints the upper
/// bound 1.2344e-4 as 1.234e-4, below it.
#[test]
fn mask_certificate_bounds_print_rounded_outward() {
    assert_eq!(sci_outward(1.2344e-4, 3, true), "1.235e-4");
    assert_eq!(sci_outward(1.2346e-4, 3, false), "1.234e-4");
    assert_eq!(sci_outward(9.9991e-4, 3, true), "1.000e-3");
    assert_eq!(sci_outward(0.0, 3, false), "0.000e0");
    assert_eq!(energy_outward(-0.203_456_789_04, true), "-0.2034567890");
    assert_eq!(energy_outward(-0.203_456_789_04, false), "-0.2034567891");
    assert_eq!(energy_outward(-0.203_456_789_06, true), "-0.2034567890");
    for k in 1..2000 {
        let x = (f64::from(k) * 0.618_033_988_75).fract() * 10f64.powi(k % 13 - 11);
        for (x, up) in [(x, true), (x, false), (-x, true), (-x, false)] {
            for text in [sci_outward(x, 3, up), energy_outward(x, up)] {
                let shown: f64 = text.parse().unwrap();
                let ok = if up { shown >= x } else { shown <= x };
                assert!(ok, "{x:e} printed {text} (up = {up})");
            }
        }
    }
}

/// With the opt-in reference OFF the printout must say so and must never
/// show the library's NaN sentinel or a NaN difference.
///
/// Fails if reverted to printing the raw reference unconditionally (NaN
/// twice once the library default is off); a helper that formatted the
/// raw NaN instead of branching on `None` fails the `!contains("NaN")`
/// assert, and one that printed nothing fails the "not computed" assert.
#[test]
fn reference_off_prints_not_computed_and_no_nan() {
    let text = local_reference_lines(
        -0.2,
        None,
        "E_corr(canonical RI)",
        "threshold error",
        "note",
    )
    .join("\n");
    assert!(
        !text.contains("NaN"),
        "NaN leaked into the printout:\n{text}"
    );
    assert!(text.contains("not computed"), "{text}");
    assert!(
        text.contains("[local] reference = true"),
        "the printout must name the opt-in key:\n{text}"
    );
    assert!(!text.contains("threshold error"), "{text}");
}

/// With the reference ON the value and the difference are printed with
/// the labels aligned on the `=` column.
#[test]
fn reference_on_prints_value_and_signed_difference() {
    let lines = local_reference_lines(
        -0.2,
        Some(-0.25),
        "E_corr(canonical RI)",
        "total error",
        "maps",
    );
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0], "  E_corr(canonical RI)  = -0.2500000000 Ha");
    assert_eq!(lines[1], "  total error           = +5.000e-2 Ha (maps)");
}

/// The model line names the model: "(exact)" with no threshold, or the
/// scheme, the threshold and the kept fraction. The run-log `local`
/// component is `null` exactly for the exact method.
#[test]
fn model_line_and_log_state_the_model() {
    assert_eq!(model_label("dRPA", None), "dRPA (exact)");
    let l = LocalPrint {
        eps: 1e-4,
        maps: ferric_mp2::local_operators::LocalEps::new(1e-4).maps(),
        keep_fraction: 0.023,
        integral_direct: false,
    };
    assert_eq!(
        model_label("dRPA", Some(&l)),
        "dRPA (local: amplitude threshold, eps = 1.0e-4; kept 2.30% of amplitudes)"
    );
    let d = LocalPrint {
        integral_direct: true,
        ..l
    };
    assert!(model_label("MP2", Some(&d)).contains("integral-direct, eps = 1.0e-4"));
    let sharp = LocalPrint {
        maps: ferric_mp2::certificate::LocalMaps {
            switch_ratio: 1.0,
            ..d.maps
        },
        ..d
    };
    assert!(model_label("MP2", Some(&sharp)).contains("eps = 1.0e-4, switch_ratio = 1; "));
    assert!(local_json(None).is_null());
    let j = local_json(Some(&d));
    assert_eq!(j["scheme"], "amplitude-threshold");
    assert_eq!(j["eps"], 1e-4);
    assert_eq!(j["keep_fraction"], 0.023);
    assert_eq!(j["integral_direct"], true);
    assert_eq!(
        [&j["switch_ratio"], &j["fock_screen"], &j["lambda_boys"]],
        [2.0, 1.0, 10.0]
    );
}
/// Every `DirectStats` field set to a distinct value, for the JSON
/// round-trip test.
fn direct_stats_fixture() -> ferric_mp2::lmp2_direct::DirectStats {
    use ferric_mp2::lmp2_direct::DirectStats;
    DirectStats {
        strip_rows_mean: 10.5,
        strip_rows_max: 11,
        strip_cols_mean: 12.5,
        strip_cols_max: 13,
        strip_bytes_total: 14,
        n_strips_built: 97,
        strip_exchange_bytes: 98,
        strip_exchange_rounds: 99,
        t_strip_exchange_s: 96.5,
        n_eri3_shell_triples: 15,
        n_eri3_skipped: 16,
        n_metric_shell_pairs: 17,
        virt_cand_mean: 18.5,
        virt_cand_max: 19,
        t_maps_s: 20.5,
        t_eri3_s: 21.5,
        t_eri3_fill_thread_s: 22.5,
        t_eri3_eval_thread_s: f64::NAN,
        t_eri3_scatter_thread_s: 24.5,
        t_eri3_transform_thread_s: 25.5,
        t_eri3_setup_s: 40.5,
        n_eri3_slabs: 41,
        transform_flops: 42.5,
        transform_flops_own_support: 43.5,
        n_eri3_integrals: 44,
        n_eri3_null_blocks: 45,
        aux_major_task_bytes_max: 46,
        aux_major_concurrency: 47,
        aux_major_in_flight_peak: 48,
        aux_major_coeff_bytes: 49,
        n_batches: 26,
        batch_work_max_s: 27.5,
        batch_work_mean_s: 28.5,
        t_metric_s: 29.5,
        t_pairs_s: 30.5,
        n_pairs_here: 32,
        n_fit_solves: 34,
        fit_bytes: 36,
        fits_kept: true,
        t_loc_s: 31.5,
        memory: ferric_mp2::lmp2_direct::DirectMemoryEstimate {
            strips_bytes: 50,
            metric_bytes: 51,
            stage3_scratch_bytes: 52,
            pair_block_bytes: 53,
            least_strips_bytes: 50,
            pair_scratch_bytes: 0,
            pcg_vector_bytes: 54,
            pcg_vectors: 5,
            matvec_worker_bytes: 0,
            exact: true,
        },
        pair_scratch_bytes_max: 56,
        n_pair_waves: 58,
        pair_products_at_once: 77,
        n_strip_passes: 76,
        strips_on_disk: true,
        eri3_slab_bytes_max: 59,
        pair_fit_s: [60.5, 61.5, 62.5],
        pair_skip: ferric_mp2::lmp2_direct::PairSkip::Audit,
        n_pair_skip_bounded: 66,
        n_pairs_proved_empty: 67,
        n_pairs_empty: 69,
        t_pair_skip_s: 70.5,
        pair_skip_audit_n: 71,
        pair_skip_audit_max_ratio: 0.725,
        pair_skip_audit_gate_max_ratio: 0.735,
        pair_skip_audit_violations: 74,
    }
}

/// The run-log `timings` object carries every StageTimings field and,
/// on the direct path, every DirectStats field, each with its own value
/// (distinct per field, so a swapped key fails), and `direct: null` on
/// the in-core path. A NaN timer is logged as `null`.
#[test]
fn lmp2_timings_json_carries_every_field() {
    use super::lmp2_timings_json;
    use ferric_mp2::lmp2_amplitude::StageTimings;
    let t = StageTimings {
        t_spaces_s: 1.5,
        t_loc_s: 5.5,
        t_assembly_s: 2.5,
        t_solve_s: 3.5,
        t_reference_s: 4.5,
    };
    let d = direct_stats_fixture();
    let stage: &[(&str, f64)] = &[
        ("t_spaces_s", 1.5),
        ("t_loc_s", 5.5),
        ("t_assembly_s", 2.5),
        ("t_solve_s", 3.5),
        ("t_reference_s", 4.5),
    ];
    let direct: &[(&str, f64)] = &[
        ("strip_rows_mean", 10.5),
        ("strip_rows_max", 11.0),
        ("strip_cols_mean", 12.5),
        ("strip_cols_max", 13.0),
        ("strip_bytes_total", 14.0),
        ("n_strips_built", 97.0),
        ("strip_exchange_bytes", 98.0),
        ("strip_exchange_rounds", 99.0),
        ("t_strip_exchange_s", 96.5),
        ("n_eri3_shell_triples", 15.0),
        ("n_eri3_skipped", 16.0),
        ("n_metric_shell_pairs", 17.0),
        ("virt_cand_mean", 18.5),
        ("virt_cand_max", 19.0),
        ("t_maps_s", 20.5),
        ("t_eri3_s", 21.5),
        ("t_eri3_fill_thread_s", 22.5),
        ("t_eri3_scatter_thread_s", 24.5),
        ("t_eri3_transform_thread_s", 25.5),
        ("t_eri3_setup_s", 40.5),
        ("n_eri3_slabs", 41.0),
        ("transform_flops", 42.5),
        ("transform_flops_own_support", 43.5),
        ("n_eri3_integrals", 44.0),
        ("n_eri3_null_blocks", 45.0),
        ("aux_major_task_bytes_max", 46.0),
        ("aux_major_concurrency", 47.0),
        ("aux_major_in_flight_peak", 48.0),
        ("aux_major_coeff_bytes", 49.0),
        ("n_batches", 26.0),
        ("batch_work_max_s", 27.5),
        ("batch_work_mean_s", 28.5),
        ("t_metric_s", 29.5),
        ("t_pairs_s", 30.5),
        ("n_pairs_here", 32.0),
        ("n_fit_solves", 34.0),
        ("fit_bytes", 36.0),
        ("t_loc_s", 31.5),
        ("pair_scratch_bytes_max", 56.0),
        ("n_pair_waves", 58.0),
        ("pair_products_at_once", 77.0),
        ("n_strip_passes", 76.0),
        ("eri3_slab_bytes_max", 59.0),
        ("n_pair_skip_bounded", 66.0),
        ("n_pairs_proved_empty", 67.0),
        ("n_pairs_empty", 69.0),
        ("t_pair_skip_s", 70.5),
        ("pair_skip_audit_n", 71.0),
        ("pair_skip_audit_max_ratio", 0.725),
        ("pair_skip_audit_gate_max_ratio", 0.735),
        ("pair_skip_audit_violations", 74.0),
        ("memory_strips_bytes", 50.0),
        ("memory_metric_bytes", 51.0),
        ("memory_stage3_scratch_bytes", 52.0),
        ("memory_pair_block_bytes", 53.0),
        ("memory_pcg_vector_bytes", 54.0),
        // max(50 + 51 + 53, 53 + 5·54)
        ("memory_resident_peak_bytes", 323.0),
    ];
    // round trip through text, as a log reader sees it
    let j: serde_json::Value =
        serde_json::from_str(&lmp2_timings_json(&t, Some(&d)).to_string()).unwrap();
    let obj = j.as_object().unwrap();
    assert_eq!(obj.len(), stage.len() + 1, "{j}");
    for (k, v) in stage {
        assert_eq!(j[*k].as_f64(), Some(*v), "{k}: {j}");
    }
    let dj = j["direct"].as_object().unwrap();
    assert_eq!(dj.len(), direct.len() + 6, "{j}");
    assert_eq!(dj["memory_exact"], true, "{j}");
    assert_eq!(dj["strips_on_disk"], true, "{j}");
    assert_eq!(dj["fits_kept"], true, "{j}");
    assert_eq!(dj["pair_skip"], "audit", "{j}");
    assert_eq!(
        dj["pair_fit_s"],
        serde_json::json!([60.5, 61.5, 62.5]),
        "{j}"
    );
    for (k, v) in direct {
        assert_eq!(j["direct"][*k].as_f64(), Some(*v), "{k}: {j}");
    }
    assert!(
        dj.contains_key("t_eri3_eval_thread_s") && dj["t_eri3_eval_thread_s"].is_null(),
        "{j}"
    );
    let incore = lmp2_timings_json(&t, None);
    assert!(incore["direct"].is_null(), "{incore}");
    assert_eq!(incore["t_solve_s"], 3.5);
}

/// Every certificate field survives the run-log JSON round trip
/// (serialize to text, parse back) with its exact value, the maps nest
/// with `null` for an unset knob, and the build stamp is attached.
#[test]
fn certificate_fields_round_trip() {
    use super::lmp2_local_json;
    use ferric_mp2::lmp2_certificate::{CertValue, DirectMaps, Lmp2Certificate, PairFitCounters};
    let cert = Lmp2Certificate {
        scheme: "amplitude-threshold",
        eps: 1e-4,
        switch_ratio: 2.5,
        keep_fraction: 0.1234567890123,
        pair_fraction: 0.75,
        n_pairs_gated: 7,
        gate_cal: Some(0.7),
        fock_screen: Some(1.0),
        integral_direct: true,
        maps: Some(DirectMaps {
            aux_radius: 10.0,
            virt_radius: Some(12.0),
            ao_tail: 1e-3,
            schwarz_skip: 1e-5,
            batch_merge: 4,
            eri3_pass: "batches",
            virt_schwarz_kappa: None,
            exact_gate: true,
        }),
        pair_fit: Some(PairFitCounters {
            n_fit_solves: 93,
            fits: (1234, false),
            strips: (2, true),
        }),
        precision: "f64",
        cg_rtol: 1e-6,
        cg_rtol_source: "strict",
        cg_tightened: false,
        cg_energy_error_target: Some(1e-10),
        cg_energy_target_met: Some(true),
        cg_relres: 3.3e-7,
        cg_true_relres: 3.3e-7,
        cg_energy_error_bound: 2.5e-13,
        cg_converged: true,
        frozen_core: 4,
        operator: "coulomb".into(),
        solve_plan_bytes: 123_456_789,
        solve_resident_bytes: 987_654_321,
        matvec_path: "halved",
        validation_grade: "finite eps: measured error map, not validated".into(),
        eps_trust: "measured ...".into(),
        warnings: vec!["w1".into(), "w2".into()],
        solver_warnings: vec!["s1".into()],
        mask_certificate: None,
        mask_certificate_not_computed: Some("not computed: needs X, Y free".into()),
    };
    let local = LocalPrint {
        eps: 1e-4,
        maps: ferric_mp2::certificate::LocalMaps {
            switch_ratio: cert.switch_ratio,
            fock_screen: cert.fock_screen,
            lambda_boys: 10.0,
        },
        keep_fraction: cert.keep_fraction,
        integral_direct: true,
    };
    assert_eq!(
        super::mask_certificate_report(&cert),
        ["  mask certificate      = not computed: needs X, Y free"]
    );
    let text = serde_json::to_string(&lmp2_local_json(&local, &cert)).unwrap();
    let back: serde_json::Value = serde_json::from_str(&text).unwrap();
    fn same(j: &serde_json::Value, v: &CertValue) -> bool {
        match v {
            CertValue::Null => j.is_null(),
            CertValue::Bool(b) => j.as_bool() == Some(*b),
            CertValue::Usize(n) => j.as_u64() == Some(*n as u64),
            CertValue::F64(x) => j.as_f64().map(f64::to_bits) == Some(x.to_bits()),
            CertValue::Str(s) => j.as_str() == Some(s.as_str()),
            CertValue::StrList(l) => {
                j.as_array()
                    .map(|a| a.iter().map(|x| x.as_str()).collect::<Vec<_>>())
                    == Some(l.iter().map(|s| Some(s.as_str())).collect())
            }
            CertValue::Map(m) => m.iter().all(|(k, x)| same(&j[*k], x)),
        }
    }
    let fields = cert.fields();
    assert_eq!(fields.len(), 32);
    for (k, v) in &fields {
        assert!(same(&back[*k], v), "field {k}: {} vs {v:?}", back[*k]);
    }
    assert!(back["maps"]["virt_schwarz_kappa"].is_null());
    assert_eq!(back["maps"]["exact_gate"], true);
    assert_eq!(back["fock_screen"], 1.0);
    assert_eq!(back["maps"]["batch_merge"], 4);
    assert_eq!(back["maps"]["eri3_pass"], "batches");
    assert_eq!(back["pair_fit"]["n_fit_solves"], 93);
    assert_eq!(back["pair_fit"]["fit_bytes"], 1234);
    assert_eq!(back["pair_fit"]["fits_kept"], false);
    assert_eq!(back["pair_fit"]["n_strip_passes"], 2);
    assert_eq!(back["pair_fit"]["strips_on_disk"], true);
    assert_eq!(back["build_commit"], ferric_build_info::COMMIT);
    assert_eq!(
        back["build_dirty"],
        serde_json::json!(ferric_build_info::DIRTY)
    );
}
