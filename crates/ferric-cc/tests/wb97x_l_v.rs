//! ωB97X-L-V double-hybrid end-to-end tests.
//!
//! Ransford & Carter-Fenk, PCCP 2026, 28, 14428 (`papers/wb97xlv.pdf`).
//!   E = E_KS[ωB97X-L] + E_c,VV10 + λ·E_c,LinLCCD(hh)^{sr,ω}      (eqn 27)
//!
//! What these DO test: the assembly is correct and internally consistent -- the SCF
//! converges with the custom functional, the SR-attenuated correlation is finite and
//! sensibly signed, λ and ω enter where the paper says, and an unconverged reference
//! is refused rather than silently used.
//!
//! What these do NOT test: agreement with the paper's published GMTKN55 statistics.
//! Those require Def2-ma-TZVPP (not bundled) and a 1750-point benchmark set. No claim
//! of reproducing the functional's benchmark performance is made here.

use ferric_cc::double_hybrid::{
    run_wb97x_l_v, solve_wb97x_l_v, DoubleHybridConfig, WB97X_L_V_LAMBDA, WB97X_L_V_NAME,
    WB97X_L_V_OMEGA,
};
use ferric_cc::linlccd::LadderVariant;
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;

fn mol_path(name: &str) -> String {
    format!(
        "{}/../../testdata/molecules/{}",
        env!("CARGO_MANIFEST_DIR"),
        name
    )
}

/// The full chain: name -> KS ladder -> converged density -> SR correlation -> total.
#[test]
fn water_end_to_end() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();

    let (dh, ks) = run_wb97x_l_v(
        &ParallelContext::default(),
        &mol,
        &obs,
        &dfbs,
        &bounds,
        &RhfConfig::default(),
        &DoubleHybridConfig::default(),
    )
    .expect("wB97X-L-V should run end to end on water");

    eprintln!("E_KS[wB97X-L-V]     = {:.10}", dh.e_ks);
    eprintln!("E_c,LinLCCD(hh) SR  = {:.10}", dh.e_c_wft);
    eprintln!("lambda * E_c        = {:.10}", dh.e_c_scaled);
    eprintln!("E_total             = {:.10}", dh.total_energy);
    eprintln!("SCF iterations      = {}", ks.iterations);

    assert!(ks.converged, "KS reference must be converged");
    assert!(dh.total_energy.is_finite());
    // Water/cc-pVDZ total energy sits near -76 Ha for any sane functional.
    assert!(
        (-77.5..-75.0).contains(&dh.total_energy),
        "total energy {:.6} is outside the physically plausible range for water/cc-pVDZ",
        dh.total_energy
    );
    // Correlation must be negative and a small fraction of the total.
    assert!(
        dh.e_c_wft < 0.0,
        "WFT correlation must be negative, got {:.10}",
        dh.e_c_wft
    );
    assert!(
        dh.e_c_wft.abs() < 1.0,
        "SR correlation {:.10} is implausibly large",
        dh.e_c_wft
    );
    // The reported decomposition must actually add up.
    assert!(
        (dh.total_energy - (dh.e_ks + dh.e_c_scaled)).abs() < 1e-12,
        "reported components do not sum to the reported total"
    );
    assert!((dh.e_c_scaled - dh.lambda * dh.e_c_wft).abs() < 1e-12);
    assert!((dh.lambda - WB97X_L_V_LAMBDA).abs() < 1e-12);
    assert!((dh.omega - WB97X_L_V_OMEGA).abs() < 1e-12);
}

/// ω must reach the operator, and the ω → 0 limit must recover full Coulomb.
///
/// NOTE ON DIRECTION -- attenuation does NOT monotonically shrink LinLCCD(hh)
/// correlation, which is worth stating because the naive expectation is wrong.
/// Measured on water/cc-pVDZ (E_c relative to the Coulomb value):
///
/// ```text
///   omega     MP2 (drivers only)   LinLCCD(hh)
///   1e-6            1.0000            1.0000
///   0.05            0.9997            1.0113
///   0.1             0.9976            1.0207
///   0.2             0.9807            1.0255   <- maximum
///   0.3             0.9372            0.9990
///   1.0             0.3194            0.3621
/// ```
///
/// MP2 falls monotonically, as attenuation should. LinLCCD(hh) RISES to ~1.026 near
/// omega = 0.2 before falling. The two differ only by the hh-ladder term, which
/// isolates the cause: attenuating the operator also weakens the screening integrals
/// v_ij^kl that widen the effective gap (eqn 15), and larger amplitudes from weaker
/// screening outweigh the lost long-range correlation at small omega. At the paper's
/// omega = 0.1 the SR correlation is ~1.02x the Coulomb value, NOT smaller.
///
/// So this test asserts the two things that must hold -- omega reaches the operator,
/// and omega -> 0 recovers Coulomb -- rather than a monotonicity that is false.
#[test]
fn omega_reaches_the_operator_and_zero_recovers_coulomb() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();

    let mut scf = RhfConfig::default();
    scf.xc = Some(WB97X_L_V_NAME.to_string());
    scf.df_j_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    scf.df_k_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    let ladder = ferric_scf::ladder::ksdft_ladder(&scf);
    let lr = ferric_scf::ladder::solve_rhf_ladder(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &ladder,
    )
    .unwrap();
    assert!(lr.converged);

    let at = |omega: f64| {
        solve_wb97x_l_v(
            &mol,
            &obs,
            &dfbs,
            &lr.result,
            &DoubleHybridConfig {
                omega,
                // lambda = 1: the operator is plain erfc(omega), so omega -> 0 is
                // exactly the Coulomb LinLCCD(hh) computed below.
                lambda: 1.0,
                ..Default::default()
            },
        )
        .unwrap()
        .e_c_wft
    };

    // omega -> 0: erfc(omega*r)/r -> 1/r, so this must reproduce full Coulomb.
    let near_zero = at(1e-6);
    let coulomb = ferric_cc::linlccd::linlccd(
        &mol,
        &obs,
        &dfbs,
        Operator::coulomb(),
        &lr.result,
        &DoubleHybridConfig::default().cc,
        LadderVariant::Hh,
    )
    .unwrap()
    .correlation_energy;

    let paper = at(WB97X_L_V_OMEGA);
    let strong = at(1.0);

    eprintln!("E_c (true Coulomb)     = {coulomb:.10}");
    eprintln!("E_c (omega = 1e-6)     = {near_zero:.10}");
    eprintln!(
        "E_c (omega = 0.1)      = {paper:.10}   ratio {:.4}",
        paper / coulomb
    );
    eprintln!(
        "E_c (omega = 1.0)      = {strong:.10}   ratio {:.4}",
        strong / coulomb
    );

    assert!(
        (near_zero - coulomb).abs() < 1e-6,
        "omega -> 0 must recover full Coulomb: {near_zero:.10} vs {coulomb:.10}"
    );
    // Strong attenuation must remove most of the correlation -- this is the regime
    // where the short-range restriction unambiguously bites.
    assert!(
        strong.abs() < 0.5 * coulomb.abs(),
        "omega = 1.0 should strip most correlation, got {strong:.10} vs Coulomb {coulomb:.10}"
    );
    // And omega must actually reach the operator at the paper's value.
    assert!(
        (paper - coulomb).abs() > 1e-6,
        "omega = {WB97X_L_V_OMEGA} produced the Coulomb answer -- omega is being ignored"
    );
}

/// λ enters the AMPLITUDE equations (paper eqn 22), not only the energy, and λ = 0
/// reduces the double hybrid EXACTLY to its underlying range-separated hybrid.
///
/// Exact anchor: with the ladder removed ([`LadderVariant::DriversOnly`]) the
/// amplitudes are MP2's and linear in λ, so the eqn (27) term is exactly
/// λ²·E_c,MP2^{sr,ω} (eqns 19–20). A linear-λ assembly (solve at λ = 1, multiply by λ)
/// gives λ·E instead, off by 1/λ = 1.67x at λ = 0.6.
#[test]
fn lambda_enters_the_amplitudes_and_zero_recovers_the_hybrid() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();

    let mut scf = RhfConfig::default();
    scf.xc = Some(WB97X_L_V_NAME.to_string());
    scf.df_j_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    scf.df_k_aux = Some(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
    let ladder = ferric_scf::ladder::ksdft_ladder(&scf);
    let lr = ferric_scf::ladder::solve_rhf_ladder(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &ladder,
    )
    .unwrap();

    let at = |lambda: f64, variant: LadderVariant| {
        solve_wb97x_l_v(
            &mol,
            &obs,
            &dfbs,
            &lr.result,
            &DoubleHybridConfig {
                lambda,
                variant,
                cc: CcConfig {
                    energy_conv: 1e-12,
                    max_iter: 200,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()
    };

    let zero = at(0.0, LadderVariant::Hh);
    assert!(
        (zero.total_energy - lr.result.energy).abs() < 1e-12,
        "lambda = 0 must recover the bare KS energy exactly: {:.12} vs {:.12}",
        zero.total_energy,
        lr.result.energy
    );

    let lambda = WB97X_L_V_LAMBDA;
    let mp2_1 = at(1.0, LadderVariant::DriversOnly).e_c_scaled;
    let mp2_l = at(lambda, LadderVariant::DriversOnly).e_c_scaled;
    let ratio = mp2_l / mp2_1;
    eprintln!("MP2 limit: E(1) = {mp2_1:.12}  E({lambda}) = {mp2_l:.12}  ratio {ratio:.12}");
    assert!(mp2_1 < -1e-4, "no correlation at lambda = 1: {mp2_1:.3e}");
    assert!(
        (ratio - lambda * lambda).abs() < 1e-9,
        "MP2 limit must scale as lambda^2 = {:.4}, got {ratio:.12} (linear would be {lambda})",
        lambda * lambda
    );

    // With the ladder the dependence is not a pure power, but it must stay
    // near-quadratic and far from linear.
    let hh_ratio = at(lambda, LadderVariant::Hh).e_c_scaled / at(1.0, LadderVariant::Hh).e_c_scaled;
    eprintln!("LinLCCD(hh): E({lambda})/E(1) = {hh_ratio:.6}");
    assert!(
        (hh_ratio - lambda * lambda).abs() < (hh_ratio - lambda).abs(),
        "LinLCCD(hh) ratio {hh_ratio:.6} is closer to linear ({lambda}) than quadratic"
    );
}

/// An unconverged reference must be REFUSED, not silently used.
///
/// This is the guard that matters most in practice. `solve_rhf` returns `Ok` with
/// `converged: false`, and RI-MP2 / CC / RPA / GW all consume an `ScfResult` without
/// checking it -- so a stuck SCF otherwise flows straight into a plausible-looking
/// correlation energy. Here we force non-convergence with a 1-iteration cap.
#[test]
fn unconverged_reference_is_refused() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();

    let scf = RhfConfig::default()
        .with_max_iter(1)
        .with_density_conv(1e-14);
    let stuck = ferric_scf::rhf::solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &scf,
    )
    .expect("solve_rhf returns Ok even when it does not converge");
    assert!(
        !stuck.converged,
        "test premise: this SCF must NOT have converged"
    );

    let err = solve_wb97x_l_v(&mol, &obs, &dfbs, &stuck, &DoubleHybridConfig::default());
    assert!(
        err.is_err(),
        "an unconverged reference must be refused, but the driver returned a result"
    );
}

/// Nonsensical λ / ω are rejected up front rather than producing quiet garbage.
#[test]
fn invalid_parameters_are_rejected() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let rhf = ferric_scf::rhf::solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default().with_density_conv(1e-8),
    )
    .unwrap();
    assert!(rhf.converged);

    let bad = |cfg: DoubleHybridConfig| solve_wb97x_l_v(&mol, &obs, &dfbs, &rhf, &cfg).is_err();

    assert!(
        bad(DoubleHybridConfig {
            lambda: -0.1,
            ..Default::default()
        }),
        "negative lambda"
    );
    assert!(
        bad(DoubleHybridConfig {
            lambda: 1.5,
            ..Default::default()
        }),
        "lambda > 1"
    );
    assert!(
        bad(DoubleHybridConfig {
            omega: 0.0,
            ..Default::default()
        }),
        "omega = 0"
    );
    assert!(
        bad(DoubleHybridConfig {
            omega: -0.1,
            ..Default::default()
        }),
        "negative omega"
    );
}

/// The `Full` LinLCCD variant is reachable through the double-hybrid config.
///
/// Not the published functional (which uses `Hh`), but it must not be silently
/// ignored -- a config knob that does nothing is worse than no knob.
#[test]
fn ladder_variant_is_honored() {
    let mol = Molecule::load_xyz(&mol_path("water.xyz")).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let rhf = ferric_scf::rhf::solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default().with_density_conv(1e-8),
    )
    .unwrap();

    let cc = CcConfig {
        energy_conv: 1e-10,
        max_iter: 100,
        ..Default::default()
    };
    let run = |variant: LadderVariant| {
        solve_wb97x_l_v(
            &mol,
            &obs,
            &dfbs,
            &rhf,
            &DoubleHybridConfig {
                variant,
                cc: cc.clone(),
                ..Default::default()
            },
        )
        .unwrap()
        .e_c_wft
    };

    let hh = run(LadderVariant::Hh);
    let full = run(LadderVariant::Full);
    eprintln!("E_c SR: Hh = {hh:.10}   Full = {full:.10}");
    assert!(
        (hh - full).abs() > 1e-9,
        "Hh and Full gave the same energy ({hh:.10}) -- the variant knob is inert"
    );
}

/// OPEN-SHELL wB97X-L-V, end to end, via the full paper prescription:
/// ROHF -> unrestricted KS Fock build + semi-canonicalization -> unrestricted CC.
///
/// This is the complete open-shell chain the paper specifies, and the reason both the
/// XC threading and the per-spin integral builders exist.
///
/// REFERENCE CHOICE -- this uses a plain **ROHF** reference, not ROKS.
///
/// That is now a deliberate isolation choice, not a workaround. It exercises the
/// semi-canonical bridge and the unrestricted correlation path against a reference with
/// no XC in it at all, so a failure here localizes to the CC side rather than the
/// functional. `open_shell_end_to_end_via_roks` below runs the paper's actual
/// prescription (a converged ROKS/wB97X-L-V reference) and is the primary end-to-end test.
///
/// (Historical note: this test originally used ROHF because ferric's KS SCF could not
/// converge at all -- a DIIS B-matrix conditioning bug, since fixed. See
/// `ferric-scf/tests/ks_diis_degenerate_subspace.rs`.)
#[test]
fn open_shell_end_to_end_via_semicanonicalization() {
    use ferric_cc::double_hybrid::u_solve_wb97x_l_v;
    use ferric_scf::semicanonical::semicanonicalize;

    let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n", 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let ctx = ParallelContext::default();

    // 1. Converge the open-shell reference.
    let scf = RhfConfig::default()
        .with_density_conv(1e-9)
        .with_max_iter(200);
    let rohf =
        ferric_scf::rohf::solve_rohf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &scf).unwrap();
    assert!(rohf.converged, "ROHF reference must converge");

    // 2. One unrestricted Fock build + semi-canonicalization -> genuine per-spin
    //    orbitals and orbital energies.
    let sc = semicanonicalize(&ctx, &mol, &obs, &bounds, &rohf, 1e-12, None).unwrap();
    let semi = sc.to_unrestricted_result(&rohf);

    // 3. Unrestricted short-range LinLCCD(hh) correlation.
    let dh = u_solve_wb97x_l_v(&mol, &obs, &dfbs, &semi, &DoubleHybridConfig::default())
        .expect("open-shell double-hybrid correlation should run end to end");

    eprintln!("E_ref               = {:.10}", dh.e_ks);
    eprintln!("E_c,LinLCCD(hh) SR  = {:.10}", dh.e_c_wft);
    eprintln!("lambda * E_c        = {:.10}", dh.e_c_scaled);
    eprintln!("E_total             = {:.10}", dh.total_energy);
    eprintln!(
        "max |F_ia|          = {:.3e} (a), {:.3e} (b)",
        sc.max_ov_alpha, sc.max_ov_beta
    );

    assert!(dh.total_energy.is_finite());
    assert!(
        dh.e_c_wft < 0.0,
        "correlation must be negative, got {:.10}",
        dh.e_c_wft
    );
    assert!(
        (dh.total_energy - (dh.e_ks + dh.e_c_scaled)).abs() < 1e-12,
        "reported components must sum to the reported total"
    );
    assert!(
        (-76.5..-73.0).contains(&dh.total_energy),
        "total energy {:.6} outside the plausible range for OH/STO-3G",
        dh.total_energy
    );
    // The semi-canonical reference is not a UHF stationary point -- expected.
    assert!(sc.max_ov_alpha > 1e-10 && sc.max_ov_beta > 1e-10);
}

/// THE PAPER'S ACTUAL OPEN-SHELL PRESCRIPTION, end to end:
/// ROKS/wB97X-L-V -> semi-canonicalize against the **Kohn-Sham** Fock -> unrestricted
/// short-range LinLCCD(hh).
///
/// This is the one that exercises everything at once, and it is what the XC threading in
/// `semicanonicalize` exists for: passing `Some(&XcSpec)` means the per-spin orbital
/// energies come from the KS Fock the functional is defined against, not from an HF Fock
/// build that would hand back HF-like eigenvalues.
///
/// This test needs a correct DIIS subspace -- ROKS otherwise does not
/// converge. MEASURED: 11 iterations, and the result is identical
/// with and without MOM (`mom_after_iter` 0 vs 3), i.e. a single stable solution rather
/// than the flip-flop that still afflicts ROKS/PBE (see
/// `ferric-scf/tests/roks_occupation_flip.rs`).
#[test]
fn open_shell_end_to_end_via_roks() {
    use ferric_cc::double_hybrid::{u_solve_wb97x_l_v, WB97X_L_V_NAME};
    use ferric_scf::semicanonical::{semicanonicalize, XcSpec};

    let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n", 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let ctx = ParallelContext::default();

    // 1. Converge the open-shell KOHN-SHAM reference with the custom functional.
    let scf = RhfConfig::default()
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_xc(WB97X_L_V_NAME.to_string())
        .with_df_k_aux(ferric_scf::options::AuxBasis::default_jk());
    let roks = ferric_scf::rohf::solve_rohf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &scf)
        .expect("ROKS/wB97X-L-V should solve");
    eprintln!(
        "ROKS/wB97X-L-V: converged={} iters={}",
        roks.converged, roks.iterations
    );
    assert!(
        roks.converged,
        "ROKS reference must converge (took {})",
        roks.iterations
    );

    // 2. Semi-canonicalize against the KS Fock -- Some(&XcSpec), not None.
    let spec = XcSpec::new(WB97X_L_V_NAME);
    let sc = semicanonicalize(&ctx, &mol, &obs, &bounds, &roks, 1e-12, Some(&spec)).unwrap();
    let semi = sc.to_unrestricted_result(&roks);

    // 3. Unrestricted short-range LinLCCD(hh) on the KS orbitals.
    let dh = u_solve_wb97x_l_v(&mol, &obs, &dfbs, &semi, &DoubleHybridConfig::default())
        .expect("open-shell ROKS double-hybrid should run end to end");

    eprintln!("E_KS[wB97X-L-V]     = {:.10}", dh.e_ks);
    eprintln!("E_c,LinLCCD(hh) SR  = {:.10}", dh.e_c_wft);
    eprintln!("E_total             = {:.10}", dh.total_energy);

    assert!(dh.total_energy.is_finite());
    assert!(
        dh.e_c_wft < 0.0,
        "correlation must be negative, got {:.10}",
        dh.e_c_wft
    );
    assert!(
        (dh.total_energy - (dh.e_ks + dh.e_c_scaled)).abs() < 1e-12,
        "reported components must sum to the reported total"
    );
    assert!(
        (-76.5..-73.0).contains(&dh.total_energy),
        "total energy {:.6} outside the plausible range for OH/STO-3G",
        dh.total_energy
    );

    // The KS reference must differ from the HF-referenced sibling above: same molecule and
    // basis, different Fock, so a coincidence here would mean the XcSpec was ignored.
    let scf_hf = RhfConfig::default()
        .with_density_conv(1e-9)
        .with_max_iter(200);
    let rohf =
        ferric_scf::rohf::solve_rohf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &scf_hf)
            .unwrap();
    assert!(
        (dh.e_ks - rohf.energy).abs() > 1e-4,
        "ROKS energy {:.10} matches plain ROHF {:.10} -- the functional is not being applied",
        dh.e_ks,
        rohf.energy
    );
}
