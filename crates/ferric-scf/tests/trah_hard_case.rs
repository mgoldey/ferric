//! TRAH in the trust-region **hard case**: a symmetry-breaking negative mode
//! the gradient cannot see.
//!
//! N2 / STO-3G at R = 1.6 Angstrom, RHF. The orbital Hessian has a negative
//! eigenvalue (lambda_min = -0.21 at the DIIS endpoint, the same order at
//! the MINAO guess) whose eigenvector lies in a different irrep from the
//! gradient, which stays totally symmetric because the density does. So
//! g . v_neg = 0 EXACTLY (measured 5e-17 relative at the guess, by symmetry,
//! not because g is small: |g| = 3e-2 there).
//!
//! In that case the lowest eigenvector of the augmented Hessian
//! [[0, a g^T], [a g, H]] is (0, v_neg): its eigenvalue is lambda_min(H)
//! itself and its leading entry is zero, so the AH ansatz
//! kappa = (lower block)/(leading entry) has nothing to divide by. This is
//! the textbook trust-region hard case (More & Sorensen 1983).
//!
//! References (PySCF 2.13, same geometry/basis, via
//! scripts/scf_optimizer_spike): DIIS converges to a SADDLE at
//! E = -107.1848464608 (PySCF `stability()` says internally unstable); the
//! stable RHF state reached by following v_neg is E = -107.2256692254,
//! 40.8 mHa lower.
//!
//! That state breaks the molecule's cylindrical symmetry, so rotating it
//! about the bond axis costs nothing: its orbital Hessian has exactly ONE
//! zero mode (PySCF Hessian there: -2.0e-6, then +0.206, +0.272, +0.272).
//! ferric's stability check therefore reports MARGINAL (lambda_min ~ 1e-7,
//! under its 1e-6 noise floor), which is the physically correct verdict --
//! the test asserts "not a saddle", not "Stable".

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::stability::StabilityVerdict;

/// The TRAH counters are process-wide; every test in this file holds this so
/// a counter delta taken around one solve sees only that solve.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const E_SADDLE: f64 = -107.184_846_460_8;
const E_STABLE: f64 = -107.225_669_225_4;

fn n2_stretched() -> Molecule {
    Molecule::parse_xyz("2\nn2\nN 0 0 0\nN 0 0 1.6\n", 0, 1).unwrap()
}

fn run(trah: Option<f64>) -> Result<ferric_scf::result::ScfResult, ferric_core::FerricError> {
    let mol = n2_stretched();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_check_stability(true);
    cfg.trah_trigger = trah;
    solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
}

/// Negative control: DIIS lands on the saddle and the stability check says so.
/// If this ever changes, the system no longer exercises the hard case and the
/// TRAH test below proves nothing.
#[test]
fn diis_lands_on_the_symmetric_saddle() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let r = run(None).expect("DIIS converges");
    assert!(r.converged);
    assert!(
        (r.energy - E_SADDLE).abs() < 1e-7,
        "DIIS E = {:.10}, expected the saddle {E_SADDLE:.10}",
        r.energy
    );
    let st = r.stability.expect("check_stability on");
    assert_eq!(
        st.verdict(),
        StabilityVerdict::Unstable,
        "lambda_min = {:+.3e}",
        st.lowest_eigenvalue
    );
}

/// TRAH armed from the first iteration must handle the hard case: no error,
/// and -- because the trust-region step along v_neg is a descent direction
/// the quadratic model sees (0.5 * lambda_min * tau^2 < 0) -- it should leave
/// the symmetric saddle and finish at the stable state.
#[test]
fn trah_handles_the_hard_case_and_reaches_the_stable_state() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let r = run(Some(1e6)).expect("TRAH must not error in the hard case");
    assert!(r.converged, "TRAH did not converge (E = {:.10})", r.energy);
    let st = r.stability.expect("check_stability on");
    assert_ne!(
        st.verdict(),
        StabilityVerdict::Unstable,
        "TRAH endpoint E = {:.10} is still a saddle: lambda_min = {:+.3e}",
        r.energy,
        st.lowest_eigenvalue
    );
    // The only near-zero mode is the axial-rotation Goldstone mode.
    assert!(
        st.lowest_eigenvalue.abs() < 1e-5,
        "expected the zero mode of the symmetry-broken state, got lambda_min = {:+.3e}",
        st.lowest_eigenvalue
    );
    assert!(
        E_SADDLE - r.energy > 0.04,
        "TRAH E = {:.10} did not leave the saddle {E_SADDLE:.10}",
        r.energy
    );
    assert!(
        (r.energy - E_STABLE).abs() < 1e-7,
        "TRAH E = {:.10}, expected the stable state {E_STABLE:.10} (saddle is {E_SADDLE:.10})",
        r.energy
    );
}

/// TRAH as a TAIL accelerator (the configuration the existing trah tests use:
/// armed once err_max < 1e-2). The hard-case escape step raises err_max back
/// above the trigger; the gate then handed the next iteration to DIIS, which
/// DISCARDED the step's pending prediction unscored and, with a history built
/// at the saddle, walked straight back into it. Measured on N2/cc-pVDZ this
/// cycled to max_iter (-108.6102 -> -108.5965, repeat).
///
/// Here at STO-3G the cycle happens too (iterations 4->6 and 6->8 escape and
/// return) but breaks by luck at iteration 9, so "converged" alone cannot see
/// the defect. The assertion is on the mechanism: no TRAH prediction may be
/// discarded unscored by a hand-off to DIIS.
#[test]
fn trah_tail_mode_does_not_hand_a_pending_step_to_diis() {
    use std::sync::atomic::Ordering;
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d0 = ferric_scf::trah::TRAH_PREDICTIONS_DISCARDED.load(Ordering::Relaxed);
    let s0 = ferric_scf::trah::TRAH_STEPS_TAKEN.load(Ordering::Relaxed);
    let r = run(Some(1e-2)).expect("tail-mode TRAH must not error");
    let discarded = ferric_scf::trah::TRAH_PREDICTIONS_DISCARDED.load(Ordering::Relaxed) - d0;
    let steps = ferric_scf::trah::TRAH_STEPS_TAKEN.load(Ordering::Relaxed) - s0;
    assert!(steps > 0, "TRAH never engaged; the test exercises nothing");
    assert_eq!(
        discarded, 0,
        "{discarded} of {steps} TRAH step predictions were discarded unscored at a hand-off to DIIS"
    );
    assert!(
        r.converged,
        "tail-mode TRAH did not converge (E = {:.10})",
        r.energy
    );
    assert!(
        (r.energy - E_STABLE).abs() < 1e-7,
        "tail-mode TRAH E = {:.10}, expected the stable state {E_STABLE:.10} (saddle {E_SADDLE:.10})",
        r.energy
    );
}

// ── UHF: the arming gate in the spin channel ────────────────────────────────
//
// Stretched H2 singlet (STO-3G, R = 2.5 Angstrom) run UHF. The instability is
// the spin-symmetry-breaking mode kappa_alpha = -kappa_beta. This is NOT an
// exact hard case: `uhf_guess_mos` deliberately mixes HOMO/LUMO for a
// forced-UHF closed shell, so the gradient has a small component along the
// mode and TRAH's REGULAR AH step follows it (measured: a mutant that errors
// on every hard-case root leaves this test passing). What it does pin is the
// UHF arming gate: without the "keep TRAH armed while a step is pending" rule,
// 34 of 37 UHF TRAH predictions were discarded at hand-offs to DIIS (mutant
// measured). The hard-case step itself is pinned by the RHF tests above and
// the `trah::tests::hard_*` unit tests, through the solver both loops share.
//
// DIIS, meanwhile, restores the spin symmetry and stops on the saddle. PySCF
// 2.13: default UHF also stops on that SADDLE at -0.7029435997 (`stability()`
// internally unstable); following the instability reaches the spin-broken
// minimum at -0.9338672031 (<S^2> = 0.99), i.e. two H atoms.

const H2_E_SADDLE: f64 = -0.702_943_600_2;
const H2_E_BROKEN: f64 = -0.933_867_204_8;

fn run_uhf_h2(
    trah: Option<f64>,
) -> Result<ferric_scf::result::ScfResult, ferric_core::FerricError> {
    let mol = Molecule::parse_xyz("2\nh2\nH 0 0 0\nH 0 0 2.5\n", 0, 1).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_check_stability(true);
    cfg.trah_trigger = trah;
    ferric_scf::uhf::solve_uhf(&ParallelContext::default(), &mol, &prep, &bounds, &cfg)
}

#[test]
fn uhf_diis_lands_on_the_spin_symmetric_saddle() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let r = run_uhf_h2(None).expect("DIIS converges");
    assert!(
        (r.energy - H2_E_SADDLE).abs() < 1e-7,
        "DIIS E = {:.10}",
        r.energy
    );
    let st = r.stability.expect("check_stability on");
    assert_eq!(
        st.verdict(),
        StabilityVerdict::Unstable,
        "lambda_min = {:+.3e}",
        st.lowest_eigenvalue
    );
}

#[test]
fn uhf_trah_tail_breaks_spin_symmetry_without_handing_off_to_diis() {
    use std::sync::atomic::Ordering;
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d0 = ferric_scf::trah::TRAH_PREDICTIONS_DISCARDED.load(Ordering::Relaxed);
    let s0 = ferric_scf::trah::TRAH_STEPS_TAKEN.load(Ordering::Relaxed);
    let r = run_uhf_h2(Some(1e-2)).expect("UHF TRAH must not error");
    let discarded = ferric_scf::trah::TRAH_PREDICTIONS_DISCARDED.load(Ordering::Relaxed) - d0;
    let steps = ferric_scf::trah::TRAH_STEPS_TAKEN.load(Ordering::Relaxed) - s0;
    assert!(steps > 0, "TRAH never engaged");
    assert_eq!(
        discarded, 0,
        "{discarded} of {steps} UHF TRAH predictions discarded at a hand-off to DIIS"
    );
    assert!(r.converged);
    assert!(
        (r.energy - H2_E_BROKEN).abs() < 1e-7,
        "UHF TRAH E = {:.10}, expected the spin-broken minimum {H2_E_BROKEN:.10} (saddle {H2_E_SADDLE:.10})",
        r.energy
    );
    let st = r.stability.expect("check_stability on");
    assert_eq!(
        st.verdict(),
        StabilityVerdict::Stable,
        "lambda_min = {:+.3e}",
        st.lowest_eigenvalue
    );
}

/// A REJECTED TRAH step must be undone and retried from the restored point --
/// not handed to DIIS. The RHF loop's rejection branch restored (C, D) but
/// then fell through to DIIS (only the accept path set `trah_took_step`; the
/// UHF loop sets it on both), and DIIS extrapolated from its own history over
/// the restored density. From the core guess, one rejection threw TRAH back to
/// its first step's saddle and it retraced the same path deterministically.
///
/// No per-iteration energies leave the solver, so this pins the iteration
/// count, measured on both sides (single-thread-independent: the J/K
/// reduction is deterministic): rejection falls through -> 42 iterations;
/// rejection retries -> 34. Bound halfway. (Both counts include the iterations
/// a declined null step spends on a DIIS step; the decline falls through to
/// DIIS so that convergence is measured, see `trah_rks_null_step_is_measured.rs`.)
/// The name became fully true only with the `trah_engaged` latch: before it, the
/// iteration AFTER the retry could still go to DIIS (see the hand-off tests below).
#[test]
fn a_rejected_trah_step_is_retried_not_handed_to_diis() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = n2_stretched();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_guess(ferric_scf::options::Guess::Core);
    cfg.trah_trigger = Some(1e-2);
    let r0 = ferric_scf::trah::TRAH_STEPS_REJECTED.load(std::sync::atomic::Ordering::Relaxed);
    let r = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).unwrap();
    let rej = ferric_scf::trah::TRAH_STEPS_REJECTED.load(std::sync::atomic::Ordering::Relaxed) - r0;
    assert!(rej > 0, "no rejection happened; the test exercises nothing");
    assert!(r.converged);
    assert!((r.energy - E_STABLE).abs() < 1e-7, "E = {:.10}", r.energy);
    assert!(
        r.iterations <= 38,
        "{} iterations with {rej} rejections (retry path: 34; fall-through-to-DIIS: 42)",
        r.iterations
    );
}

// ── Hand-off to DIIS after a REJECTION ──────────────────────────────────────
//
// "Armed while a step is pending" leaves a hole: a rejection CONSUMES the
// pending prediction, so at the restored point -- whose err_max is above the
// trigger, because TRAH was mid-escape -- the gate handed the next iteration
// to DIIS, which extrapolated from its saddle-region history back to the
// saddle. Measured on CoH/def2-SVP UHF (MINAO, tail mode): TRAH had escaped
// from the 105 mHa saddle to within 6 mHa of the stable state; one rejection,
// one DIIS iteration, and the energy was back on the saddle (-1381.6310), the
// climb restarting from scratch. Cheap reproducers on main before the fix
// (core guess, trah_trigger 1e-2): N2/STO-3G RHF 2 hand-offs, O2/STO-3G UHF 2.

/// O2/STO-3G triplet UHF, core guess, tail-mode TRAH (measured, see below).
const E_O2_STO3G_UHF: f64 = -147.635_556_143_6;

fn handoffs_after_rejection(uhf: bool) -> (usize, usize, f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (xyz, mult) = if uhf {
        ("2\no2\nO 0 0 0\nO 0 0 1.21\n", 3)
    } else {
        ("2\nn2\nN 0 0 0\nN 0 0 1.6\n", 1)
    };
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_guess(ferric_scf::options::Guess::Core);
    cfg.trah_trigger = Some(1e-2);
    let h0 = ferric_scf::trah::TRAH_HANDOFFS_AFTER_REJECTION.load(Relaxed);
    let r0 = ferric_scf::trah::TRAH_STEPS_REJECTED.load(Relaxed);
    let ctx = ParallelContext::default();
    let r = if uhf {
        ferric_scf::uhf::solve_uhf(&ctx, &mol, &prep, &bounds, &cfg)
    } else {
        solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg)
    }
    .unwrap();
    assert!(r.converged);
    (
        ferric_scf::trah::TRAH_HANDOFFS_AFTER_REJECTION.load(Relaxed) - h0,
        ferric_scf::trah::TRAH_STEPS_REJECTED.load(Relaxed) - r0,
        r.energy,
    )
}

#[test]
fn rhf_trah_keeps_control_after_a_rejection() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (handoffs, rej, e) = handoffs_after_rejection(false);
    assert!(rej > 0, "no rejection happened; the test exercises nothing");
    assert_eq!(
        handoffs, 0,
        "{handoffs} of {rej} RHF rejections were followed by a DIIS iteration"
    );
    assert!((e - E_STABLE).abs() < 1e-7, "E = {e:.10}");
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uhf_trah_keeps_control_after_a_rejection() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (handoffs, rej, e) = handoffs_after_rejection(true);
    assert!(rej > 0, "no rejection happened; the test exercises nothing");
    assert_eq!(
        handoffs, 0,
        "{handoffs} of {rej} UHF rejections were followed by a DIIS iteration"
    );
    // Measured 2026-10-23 (identical with and without the latch; this guards
    // against landing on a different state, not the hand-off itself).
    // Tolerance 1e-8, never ==: golden energies drift by ulps across machines.
    assert!(
        (e - E_O2_STO3G_UHF).abs() < 1e-8,
        "O2/STO-3G UHF E = {e:.12}, expected {E_O2_STO3G_UHF:.12}"
    );
}

// ── UHF + DF-K: the C_occ cache must follow every TRAH orbital update ───────
//
// With DF-K the UHF loop builds K_σ from a cached C_occ,σ and J from D_σ. Only
// the DIIS path refreshed that cache, so after a TRAH step or a rejection's
// restore the next Fock had K at the last DIIS orbitals and J at the current
// ones: a wrong energy, hence a wrong ρ. Reachable on main before the latch
// (any accepted TRAH step); the latch only lengthens the TRAH-only runs.
//
// Measured 2026-10-24, O2/STO-3G triplet, core guess, def2-universal-jkfit for
// J and K, tail-mode TRAH:
//   refreshed cache:   E = -147.635627928824, 24 iterations, 1 rejection
//   stale on restore:  E = -147.635627928824, 17 iterations, 1 rejection
//   stale cache:       E = -147.380341650507, 58 iterations, 24 rejections
//                      (TRAH thrashes, then DIIS lands on the higher state)
//   exact J/K TRAH:    E = -147.6355561436 (`E_O2_STO3G_UHF`; the 7.2e-5
//                      gap is the DF fitting error)
//   DF-K DIIS alone:   E = -147.380341650507 (the higher state, 10 iterations)

/// O2/STO-3G triplet UHF with DF-J/DF-K, core guess, tail-mode TRAH (above).
const E_O2_STO3G_UHF_DFK: f64 = -147.635_627_928_824;

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uhf_dfk_trah_refreshes_the_occupied_orbital_cache() {
    use std::sync::atomic::Ordering::Relaxed;
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mol = Molecule::parse_xyz("2\no2\nO 0 0 0\nO 0 0 1.21\n", 0, 3).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_guess(ferric_scf::options::Guess::Core)
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        // The golden below is an f64 RI-J energy at 1e-8.
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64);
    cfg.trah_trigger = Some(1e-2);
    let r0 = ferric_scf::trah::TRAH_STEPS_REJECTED.load(Relaxed);
    let h0 = ferric_scf::trah::TRAH_HANDOFFS_AFTER_REJECTION.load(Relaxed);
    let r = ferric_scf::uhf::solve_uhf(&ParallelContext::default(), &mol, &prep, &bounds, &cfg)
        .unwrap();
    let rej = ferric_scf::trah::TRAH_STEPS_REJECTED.load(Relaxed) - r0;
    let handoffs = ferric_scf::trah::TRAH_HANDOFFS_AFTER_REJECTION.load(Relaxed) - h0;
    assert!(r.converged);
    assert!(
        rej > 0,
        "no rejection happened; the restore path is not exercised"
    );
    assert_eq!(handoffs, 0, "{handoffs} of {rej} rejections handed to DIIS");
    // Independent anchor first: within DF fitting error of the exact-J/K
    // TRAH energy (the stale-cache mutant is 255 mHa away), then the golden.
    assert!(
        (r.energy - E_O2_STO3G_UHF).abs() < 1e-3,
        "DF-K TRAH E = {:.12} is not the exact-J/K state {E_O2_STO3G_UHF:.10}",
        r.energy
    );
    assert!(
        (r.energy - E_O2_STO3G_UHF_DFK).abs() < 1e-8,
        "DF-K TRAH E = {:.12}, expected {E_O2_STO3G_UHF_DFK:.12}",
        r.energy
    );
    // The trajectory, not just the endpoint: a cache left stale only on the
    // RESTORE path still reaches this state, but in 17 iterations instead of
    // 24 (the stale K happens to help here). 24 is also what the exact-J/K
    // TRAH run takes. Identical under the native and Nehalem OpenBLAS kernels.
    assert_eq!(
        r.iterations, 24,
        "{} iterations with {rej} rejections (refreshed cache: 24 / 1; stale on restore only: 17; stale everywhere: 58 / 24)",
        r.iterations
    );
}

/// The UHF Newton branch had the same stale-cache defect as the TRAH step:
/// it moved C_σ and `continue`d without refreshing the DF-K C_occ cache.
/// O2/STO-3G triplet, MINAO guess, `newton_trigger` 0.1, measured 2026-10-24:
/// exact J/K converges in 6 iterations to -147.634048539975; DF-K with the
/// refresh converges in 6 to -147.634115743968 (6.7e-5 DF error); with the
/// cache stale on the Newton path the solve does not converge at all.
#[test]
fn uhf_dfk_newton_refreshes_the_occupied_orbital_cache() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let run = |dfk: bool| {
        let mol = Molecule::parse_xyz("2\no2\nO 0 0 0\nO 0 0 1.21\n", 0, 3).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let mut cfg = RhfConfig::default()
            .with_energy_conv(1e-10)
            .with_density_conv(1e-8)
            .with_max_iter(200);
        cfg.newton_trigger = 1e-1;
        cfg.df_j_aux =
            dfk.then(|| ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        cfg.df_k_aux =
            dfk.then(|| ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        ferric_scf::uhf::solve_uhf(&ParallelContext::default(), &mol, &prep, &bounds, &cfg)
    };
    let exact = run(false).expect("exact-J/K Newton UHF converges");
    let df = run(true).expect("DF-K Newton UHF must converge");
    assert!(df.converged);
    assert!(
        (df.energy - exact.energy).abs() < 1e-3,
        "DF-K Newton E = {:.12}, exact-J/K {:.12}",
        df.energy,
        exact.energy
    );
    assert_eq!(
        df.iterations, exact.iterations,
        "DF-K Newton took {} iterations, exact-J/K {}",
        df.iterations, exact.iterations
    );
}
