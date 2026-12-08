//! ROHF reference into the unrestricted correlated methods: effective-Fock vs
//! semi-canonical orbitals.
//!
//! A ROHF result carries ONE spatial MO set and the eigenvalues of the Roothaan
//! EFFECTIVE Fock operator, which belongs to neither spin. Without semi-canonicalization, U-PDEP-RPA,
//! U-GW and U-RI-MP2 on a ROHF reference would use those orbitals and energies for BOTH
//! spins (`mo_b.rs` / `rimp2.rs` / `u_rimp2.rs` / `ferric-rpa lib.rs` falling back to
//! `mos_a()` and `eps_a()` for β). The standard ROHF → unrestricted bridge
//! semi-canonicalizes: diagonalize `F_α` in the α-occupied and α-virtual blocks, and
//! `F_β` in the β blocks, giving per-spin orbitals and energies.
//!
//! Three references per system (OH, CH3 doublets / cc-pVDZ, cc-pvdz-ri aux):
//!
//! * `legacy`: the unsemicanonicalized treatment, built explicitly (`legacy_effective_fock_view`:
//!   ROHF MOs + effective-Fock eigenvalues for both spins, labelled Unrestricted so the
//!   methods take them as given). Reproduces the effective-Fock treatment on any tree.
//! * `semi`: `ferric_scf::semicanonical::semicanonicalize` (spin Focks REBUILT from
//!   J/K on the final ROHF density) → `to_unrestricted_result`.
//! * `direct`: the raw ROHF result handed to the method, which now semi-canonicalizes
//!   it itself from the SCF's stored spin Focks (`unrestricted_reference`).
//!
//! Tests:
//!
//! * `rohf_effective_fock_vs_semicanonical_differ_*` (MEASURE): `legacy` and `semi`
//!   differ by far more than any numerical noise — the defect is real and large.
//! * `rohf_reference_is_semicanonicalized_*`: `direct` equals `semi` (two independent
//!   Fock constructions agree to the SCF convergence level). Fails on the pre-fix tree,
//!   where `direct` equalled `legacy`.
//!
//! Run: `OPENBLAS_NUM_THREADS=1 cargo test -p ferric-gw --release --test
//! rohf_semicanonical_reference -- --include-ignored --nocapture`

use std::path::PathBuf;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::{run_u_gw, GwConfig, GwMethod, QpContinuation, UGwResult};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::u_rimp2::u_ri_mp2;
use ferric_rpa::config::{Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_rpa::run_u_pdep_rpa;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::semicanonical::semicanonicalize;
use ferric_scf::{ScfResult, Spin};

/// Frequency points for W (Gauss–Legendre, u0 = 0.5). Identical on every arm, so
/// the comparisons below contain no quadrature difference.
const N_QUAD: usize = 20;

/// `direct` vs `semi`: stored last-iteration spin Focks vs Focks rebuilt from the
/// final density — equal to the SCF density-convergence level (1e-9 here).
const TOL_DIRECT_VS_SEMI_E: f64 = 1e-7;
const TOL_DIRECT_VS_SEMI_QP: f64 = 1e-6;

/// Half-width (Ha) around each spin's mid-gap `ε_F,σ` inside which a state's G0W0
/// QP energy is compared at [`TOL_DIRECT_VS_SEMI_QP`]. Outside it the QP energy is
/// not determined to 1e-6 by the method, so the test compares that state's
/// inputs instead (`ε_mf`, `Σ_x`, both at the same tolerance).
///
/// # Why (measured 2026-11-28, `diag/gw-sigma-c-noise`)
///
/// The real-axis Σ_c comes from an 18-point Thiele/Padé fit of Σ_c(ε_F + iω)
/// (`sigma::solve_qp_for_mo_with`). Refitting the dumped f64 node values at 60
/// digits reproduces the f64 direct-vs-semi QP differences (OH β MO 7: −8.54e-8 at
/// 60 digits vs −8.65e-8 in f64), so the noise is the INTERPOLANT's sensitivity to
/// its data, not rounding in the recursion. A random 1e-13 relative perturbation of
/// the node values moves the continued Σ_c at the QP energy by A·1e-13 with
/// A ≤ 9.3e5 for every state with |ε_mf − ε_F,σ| < 0.5 Ha (OH and CH3, both
/// spins), but A = 4.1e7 / 1.3e7 / 1.1e9 for OH α MO 6, β MO 6, β MO 7
/// (|ε_mf − ε_F,σ| = 0.97 / 0.99 / 1.35 Ha). The node values carry a rounding floor
/// that moves with any last-bit change (BLAS kernel, even buffer alignment between
/// two builds of the same tree); the observed shifts fit |ΔQP| ≈ A·1e-15: ≤ 1e-9
/// inside the window, up to ~1e-6 outside — what the OPENBLAS_CORETYPE runs show
/// (OH max|ΔQP| 2.7e-8 … 7.5e-7, all of it in those states; the imaginary-axis Σ_c
/// at the nodes agrees to ≤ 4e-13 there). 0.6 Ha sits between the largest
/// in-window distance (0.49) and the smallest out-of-window one (0.97). A is not
/// monotone in the distance (OH α MO 7, 1.28 Ha, has A = 3.7e5), so this window is
/// conservative, not a proof that every out-of-window state is ill-conditioned.
const AC_CONDITIONED_HA: f64 = 0.6;

/// MEASURE: proposed must-differ bars for `legacy` vs `semi`. The existing U-MP2
/// measurement (ferric-cc/tests/semicanonical_mp2.rs) is 4.7e-3 (OH) / 4.0e-3 (CH3)
/// Ha; these bars sit ~40x below it.
const MIN_LEGACY_SHIFT_E: f64 = 1e-4;
/// MEASURE: proposed; QP energies over the default window, max over both spins.
const MIN_LEGACY_SHIFT_QP: f64 = 1e-3;

struct Case {
    label: &'static str,
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rohf: ScfResult,
    semi: ScfResult,
}

fn xyz_path(system: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules/validation")
        .join(format!("{system}.xyz"))
        .to_string_lossy()
        .into_owned()
}

fn setup(label: &'static str) -> Case {
    let mol = Molecule::load_xyz_with_charge(&xyz_path(label), 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9);
    let rohf = solve_rohf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &cfg).unwrap();
    assert!(rohf.converged, "{label}: ROHF did not converge");
    assert_eq!(rohf.spin, Spin::RestrictedOpen);
    let semi = semicanonicalize(&ctx, &mol, &obs, &bounds, &rohf, 1e-12, None)
        .unwrap()
        .to_unrestricted_result(&rohf);
    eprintln!("{label}: E_ROHF = {:.10}", rohf.energy);
    Case {
        label,
        mol,
        obs,
        dfbs,
        rohf,
        semi,
    }
}

/// The pre-fix treatment of a ROHF reference: ROHF MOs and the EFFECTIVE Fock's
/// eigenvalues for both spins, labelled Unrestricted so the methods use them as given.
fn legacy_effective_fock_view(rohf: &ScfResult) -> ScfResult {
    let mut v = rohf.clone();
    v.spin = Spin::Unrestricted;
    v.mos_beta = Some(rohf.mos_alpha.clone());
    v.eps_beta = Some(rohf.eps_alpha.clone());
    v
}

fn pdep_cfg() -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core: 0,
        trunc_thresh: 0.0,
        eigensolver: Eigensolver::Lanczos,
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: N_QUAD,
            u0: 0.5,
        },
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

fn rpa(c: &Case, scf: &ScfResult) -> f64 {
    run_u_pdep_rpa(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        scf,
        &pdep_cfg(),
    )
    .unwrap_or_else(|e| panic!("{}: run_u_pdep_rpa: {e:?}", c.label))
    .e_rpa
}

fn gw(c: &Case, scf: &ScfResult) -> UGwResult {
    gw_with(c, scf, QpContinuation::Pade)
}

fn gw_with(c: &Case, scf: &ScfResult, cont: QpContinuation) -> UGwResult {
    let gw_cfg = GwConfig {
        method: GwMethod::G0W0,
        ..Default::default()
    }
    .with_qp_continuation(cont);
    run_u_gw(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        scf,
        &pdep_cfg(),
        &gw_cfg,
        None,
    )
    .unwrap_or_else(|e| panic!("{}: run_u_gw: {e:?}", c.label))
}

fn mp2(c: &Case, scf: &ScfResult) -> f64 {
    u_ri_mp2(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        scf,
        &RiMp2Config::default(),
    )
    .unwrap_or_else(|e| panic!("{}: u_ri_mp2: {e:?}", c.label))
    .mp2_corr
}

/// max |a − b| over both spins' QP energies (same window on both).
fn qp_dev(a: &UGwResult, b: &UGwResult) -> f64 {
    assert_eq!(a.mo_indices, b.mo_indices, "QP windows differ");
    a.eps_qp_a
        .iter()
        .zip(&b.eps_qp_a)
        .chain(a.eps_qp_b.iter().zip(&b.eps_qp_b))
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// Mid-gap Fermi level of one spin (as `sigma::fermi_level`): mean of the
/// `nocc`-th and `(nocc+1)`-th orbital energies.
fn fermi(eps: &[f64], nocc: usize) -> f64 {
    0.5 * (eps[nocc - 1] + eps[nocc])
}

/// `direct` vs `semi`, per state and spin. Every state's inputs to the QP solve
/// (`ε_mf`, `Σ_x`) must agree to `tol`; the QP energy itself must agree to `tol`
/// for the states within `window` Ha of the spin's `ε_F` ([`AC_CONDITIONED_HA`]
/// under Padé, every state under contour deformation; the states outside it are
/// printed as MEASURE). Returns the number of QP energies compared per spin, so
/// the caller can require that the window was not empty.
fn assert_direct_matches_semi(
    label: &str,
    d: &UGwResult,
    s: &UGwResult,
    ef: [f64; 2],
    (tol, window): (f64, f64),
) -> [usize; 2] {
    assert_eq!(d.mo_indices, s.mo_indices, "QP windows differ");
    let spins = [
        (
            "alpha",
            &d.eps_mf_a,
            &d.sigma_x_a,
            &d.eps_qp_a,
            &d.qp_converged_a,
            &s.eps_mf_a,
            &s.sigma_x_a,
            &s.eps_qp_a,
            &s.qp_converged_a,
        ),
        (
            "beta",
            &d.eps_mf_b,
            &d.sigma_x_b,
            &d.eps_qp_b,
            &d.qp_converged_b,
            &s.eps_mf_b,
            &s.sigma_x_b,
            &s.eps_qp_b,
            &s.qp_converged_b,
        ),
    ];
    let mut compared = [0usize; 2];
    for (si, (spin, mf_d, sx_d, qp_d, cv_d, mf_s, sx_s, qp_s, cv_s)) in spins.iter().enumerate() {
        for (k, &mo) in d.mo_indices.iter().enumerate() {
            let (dmf, dsx, dqp) = (mf_d[k] - mf_s[k], sx_d[k] - sx_s[k], qp_d[k] - qp_s[k]);
            assert!(
                cv_d[k] && cv_s[k],
                "{label} {spin} MO {mo}: QP solve did not converge"
            );
            assert!(
                dmf.abs() < tol && dsx.abs() < tol,
                "{label} {spin} MO {mo}: QP inputs differ (d eps_mf {dmf:.2e}, d Sigma_x {dsx:.2e})"
            );
            let dist = (mf_s[k] - ef[si]).abs();
            if dist < window {
                compared[si] += 1;
                assert!(
                    dqp.abs() < tol,
                    "{label} {spin} MO {mo} ({dist:.2} Ha from eps_F): U-G0W0 on raw ROHF \
                     differs from semi-canonical by {dqp:.2e} Ha"
                );
            } else {
                eprintln!(
                    "{label} {spin} MO {mo} ({dist:.2} Ha from eps_F, outside the conditioned \
                     window): MEASURE d QP {dqp:+.2e} Ha"
                );
            }
        }
    }
    compared
}

fn print_gw(label: &str, arm: &str, r: &UGwResult) {
    let ha = 27.211_386_245_988;
    eprintln!(
        "{label} [{arm}] U-G0W0 MOs {:?}\n    eps_mf_a {:?}\n    eps_qp_a {:?}\n    eps_mf_b {:?}\n    eps_qp_b {:?}  (eV)",
        r.mo_indices,
        r.eps_mf_a.iter().map(|x| (x * ha * 1e4).round() / 1e4).collect::<Vec<_>>(),
        r.eps_qp_a.iter().map(|x| (x * ha * 1e4).round() / 1e4).collect::<Vec<_>>(),
        r.eps_mf_b.iter().map(|x| (x * ha * 1e4).round() / 1e4).collect::<Vec<_>>(),
        r.eps_qp_b.iter().map(|x| (x * ha * 1e4).round() / 1e4).collect::<Vec<_>>(),
    );
}

/// MEASURE: the effective-Fock (pre-fix) treatment and the semi-canonical one give
/// materially different U-RPA, U-G0W0 and U-RI-MP2 numbers.
fn defect_magnitude(system: &'static str) {
    let c = setup(system);
    let legacy = legacy_effective_fock_view(&c.rohf);

    let (rpa_l, rpa_s) = (rpa(&c, &legacy), rpa(&c, &c.semi));
    let (mp2_l, mp2_s) = (mp2(&c, &legacy), mp2(&c, &c.semi));
    let (gw_l, gw_s) = (gw(&c, &legacy), gw(&c, &c.semi));
    print_gw(c.label, "legacy", &gw_l);
    print_gw(c.label, "semi", &gw_s);
    let d_qp = qp_dev(&gw_l, &gw_s);
    eprintln!(
        "{}: U-RPA E_c   legacy {rpa_l:.10}  semi {rpa_s:.10}  shift {:+.3e}",
        c.label,
        rpa_s - rpa_l
    );
    eprintln!(
        "{}: U-MP2 E_c   legacy {mp2_l:.10}  semi {mp2_s:.10}  shift {:+.3e}",
        c.label,
        mp2_s - mp2_l
    );
    eprintln!("{}: U-G0W0 max |dQP| legacy vs semi {d_qp:.3e} Ha", c.label);

    assert!(
        (rpa_s - rpa_l).abs() > MIN_LEGACY_SHIFT_E,
        "{}: U-RPA semi vs legacy only {:.2e}",
        c.label,
        rpa_s - rpa_l
    );
    assert!(
        (mp2_s - mp2_l).abs() > MIN_LEGACY_SHIFT_E,
        "{}: U-MP2 semi vs legacy only {:.2e}",
        c.label,
        mp2_s - mp2_l
    );
    assert!(
        d_qp > MIN_LEGACY_SHIFT_QP,
        "{}: U-G0W0 semi vs legacy only {d_qp:.2e}",
        c.label
    );
}

/// Each spin's mid-gap `ε_F` of the semi-canonical reference (doublets:
/// `n_α = n_β + 1`).
fn fermi_levels(c: &Case) -> [f64; 2] {
    let nelec = c.mol.nelec() as usize;
    let (n_a, n_b) = (nelec.div_ceil(2), nelec / 2);
    let eps_b = c
        .semi
        .eps_beta
        .as_ref()
        .expect("semi-canonical result is unrestricted");
    [fermi(&c.semi.eps_alpha, n_a), fermi(eps_b, n_b)]
}

/// Under contour deformation the QP energy of EVERY state is a well-conditioned
/// function of its inputs (no continuation), so `direct` vs `semi` holds at the
/// same bar for every state of the default window, both spins.
fn direct_is_semicanonical_contour(system: &'static str) {
    let c = setup(system);
    let (gw_d, gw_s) = (
        gw_with(&c, &c.rohf, QpContinuation::Contour),
        gw_with(&c, &c.semi, QpContinuation::Contour),
    );
    eprintln!(
        "{}: contour direct-vs-semi max|dQP| {:.2e} Ha over {} states x 2 spins",
        c.label,
        qp_dev(&gw_d, &gw_s),
        gw_d.mo_indices.len()
    );
    let compared = assert_direct_matches_semi(
        c.label,
        &gw_d,
        &gw_s,
        fermi_levels(&c),
        (TOL_DIRECT_VS_SEMI_QP, f64::INFINITY),
    );
    assert_eq!(
        compared,
        [gw_d.mo_indices.len(); 2],
        "{}: every state must be compared",
        c.label
    );
}

/// The fix: a raw ROHF result handed to each method gives the semi-canonical answer.
fn direct_is_semicanonical(system: &'static str) {
    let c = setup(system);

    let (rpa_d, rpa_s) = (rpa(&c, &c.rohf), rpa(&c, &c.semi));
    let (mp2_d, mp2_s) = (mp2(&c, &c.rohf), mp2(&c, &c.semi));
    let (gw_d, gw_s) = (gw(&c, &c.rohf), gw(&c, &c.semi));
    let d_qp = qp_dev(&gw_d, &gw_s);
    eprintln!(
        "{}: direct-vs-semi |dE_c(RPA)| {:.2e}  |dE_c(MP2)| {:.2e}  max|dQP| {d_qp:.2e}",
        c.label,
        (rpa_d - rpa_s).abs(),
        (mp2_d - mp2_s).abs()
    );
    assert!(
        (rpa_d - rpa_s).abs() < TOL_DIRECT_VS_SEMI_E,
        "{}: U-RPA on raw ROHF {rpa_d:.10} is not the semi-canonical {rpa_s:.10}",
        c.label
    );
    assert!(
        (mp2_d - mp2_s).abs() < TOL_DIRECT_VS_SEMI_E,
        "{}: U-MP2 on raw ROHF {mp2_d:.10} is not the semi-canonical {mp2_s:.10}",
        c.label
    );
    let compared = assert_direct_matches_semi(
        c.label,
        &gw_d,
        &gw_s,
        fermi_levels(&c),
        (TOL_DIRECT_VS_SEMI_QP, AC_CONDITIONED_HA),
    );
    // At least 4 QP energies per spin, including each spin's HOMO and LUMO (OH and
    // CH3: MOs 2..=5 in both spins), so the conditioning filter cannot quietly
    // empty the QP check.
    assert!(
        compared.iter().all(|&n| n >= 4),
        "{}: only {compared:?} QP energies inside the conditioned window",
        c.label
    );
}

#[test]
fn rohf_reference_is_semicanonicalized_oh() {
    direct_is_semicanonical("oh");
}

#[test]
fn rohf_reference_is_semicanonicalized_contour_oh() {
    direct_is_semicanonical_contour("oh");
}

#[test]
#[ignore = "slow: ROHF + 3x(U-RPA, U-G0W0, U-MP2) on CH3/cc-pVDZ; run with --release --ignored"]
fn rohf_reference_is_semicanonicalized_ch3() {
    direct_is_semicanonical("ch3");
}

#[test]
#[ignore = "measurement: effective-Fock vs semi-canonical ROHF reference; run with --release --ignored --nocapture"]
fn rohf_effective_fock_vs_semicanonical_differ_oh() {
    defect_magnitude("oh");
}

#[test]
#[ignore = "measurement: effective-Fock vs semi-canonical ROHF reference; run with --release --ignored --nocapture"]
fn rohf_effective_fock_vs_semicanonical_differ_ch3() {
    defect_magnitude("ch3");
}
