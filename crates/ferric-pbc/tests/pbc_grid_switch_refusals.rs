//! Per-commit refusal pins for the periodic XC grid neighbour switch
//! (issue #495); the SCF-heavy FD checks are `validation_pbc_grid_switch_paths.rs`.

const CAM: &str = "HYB_GGA_XC_CAM_B3LYP";

/// The Gamma ROKS range-separated STRESS is wired (`gamma_roks_rsh_stress`,
/// the 1x1x1 k-point ROKS stress on the SCF's own exchange; #492): the request
/// gate passes the validated functionals for the force and the stress, and
/// still refuses an unvalidated range-separated hybrid by name. Pinned so the
/// gate and the entry point cannot drift apart.
#[test]
fn gamma_roks_rsh_stress_is_wired() {
    use ferric_pbc::kxcgrad::Deriv;
    for f in [CAM, "HSE06"] {
        ferric_pbc::dft::check_gamma_uks_request(f, &[Deriv::Stress]).unwrap();
        ferric_pbc::dft::check_gamma_roks_request(f, &[Deriv::Force]).unwrap();
        ferric_pbc::dft::check_gamma_roks_request(f, &[Deriv::Stress]).unwrap();
    }
    let e = ferric_pbc::dft::check_gamma_roks_request("HYB_GGA_XC_WB97X", &[Deriv::Stress])
        .expect_err("an unvalidated range-separated hybrid stays refused")
        .to_string();
    assert!(e.contains("validated for HSE06 / CAM-B3LYP"), "{e}");
}
