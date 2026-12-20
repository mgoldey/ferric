//! ROKS second-order SCF (Newton / soscf / AH) must converge where DIIS does,
//! to the same state, in no more iterations.
//!
//! The "before" rows below use Newton and AH branches that replace C by
//! `eig(F_eff)` (built from the old density) and evaluate the gradient and
//! Hessian from the old-density spin Focks in that basis. There the gradient
//! is ≈ 0 by construction, so every "Newton" step is an undamped Roothaan
//! step plus a negligible correction, and undamped Roothaan limit-cycles on
//! these radicals; and the AH step's Davidson returns κ = 0 (its residual is
//! formed inside the subspace). MEASURED on this harness, 2026-11-11,
//! iterations (HVPs; one HVP ≈ one Fock build), DIIS / Newton 1e-2 / soscf
//! 1e-3 / AH 1e-2; NC = not converged in 200:
//!   before: NH2/6-31G PBE 8 / 136 (254) / 21 (31) / 140 (93);
//!           NH2/cc-pVDZ B3LYP 9 / NC (544) / 136 (309) / 169 (150);
//!           OH/cc-pVDZ B3LYP 18 / NC (1270) / 167 (695) / NC (193).
//!   after:  8 / 6 (6) / 6 (6) / 6 (25); 9 / 7 (8) / 7 (4) / 7 (30);
//!           18 / 8 (18) / 9 (18) / 8 (35-38).
//! AH HVPs before tuning its Davidson for one root (n_seed 8, n_block 6,
//! fixed tolerance 1e-7): 66 / 81 / 117; after (n_seed 2, n_block 2,
//! tolerance max(1e-7, 1e-2·min(1,‖g‖)·‖g‖)): 25 / 30 / 35-38 (the last
//! varies between runs with last-bit drift; asserted below the
//! many-root counts, `check`). AH remains the
//! costliest mode (~4x Newton's Fock-equivalents here).
//! Mutations (applied, run, reverted): (M1) the Newton branch stepping from
//! `eig(F_eff)` again fails all three (136 its; NC; NC), even with the exact
//! Hessian; (M2) the diagonal-gap Fock part restored fails OH only (Newton NC,
//! soscf 105, AH NC); (M3) the projected-residual AH Davidson fails all
//! three, NH2/6-31G PBE as a false convergence 1.13e-6 Ha above DIIS (the
//! κ = 0 step leaves ΔP = ΔE = 0), caught by the energy check.
//!
//! Hypotheses, written before measuring the fix.
//!   Physics (fix works): every second-order mode converges to the DIIS
//!   energy (|ΔE| ≤ 1e-7) in ≤ DIIS iterations.
//!   Artifact (vacuous pass): the second-order branch never fires (the gate
//!   is off or the trigger is never met), so "≤ DIIS iterations" is DIIS
//!   against itself. Guarded: every second-order run must make ≥ 1 ROHF HVP
//!   on this thread (`hvp_calls_on_this_thread`).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rohf::{solve_rohf, RohfConfig};
use ferric_scf::rohf_ah::ah_fallbacks_on_this_thread;
use ferric_scf::rohf_newton::{hvp_calls_on_this_thread, steihaug_truncations_on_this_thread};
use ferric_scf::screening::SchwarzBounds;

const NH2: &str = "3\nNH2\nN 0 0 0\nH 0 0.80 -0.62\nH 0 -0.80 -0.62\n";
const OH: &str = "2\nOH\nO 0 0 0\nH 0 0 0.97\n";

/// Second-order mode under test.
#[derive(Clone, Copy, Debug)]
enum Mode {
    Diis,
    /// `newton_trigger = 1e-2`.
    Newton,
    /// The CLI's `[scf] soscf = true`: `newton_trigger = 1e-3`.
    Soscf,
    /// `ah_trigger = 1e-2`.
    Ah,
}

struct Run {
    energy: Option<f64>,
    iterations: usize,
    hvps: usize,
    /// AH steps that took the PCG Newton step instead: Davidson did not
    /// converge, or the lowest eigenvector had a vanishing leading entry and
    /// a non-negative eigenvalue.
    ah_fallbacks: usize,
    /// Newton PCG solves stopped on negative curvature.
    truncations: usize,
}

fn run(xyz: &str, basis_name: &str, xc: &str, fitted: bool, mode: Mode) -> Run {
    run_tol(xyz, basis_name, xc, fitted, mode, (1e-9, 1e-7))
}

/// `run` at `(energy_conv, density_conv)`.
fn run_tol(
    xyz: &str,
    basis_name: &str,
    xc: &str,
    fitted: bool,
    mode: Mode,
    (energy_conv, density_conv): (f64, f64),
) -> Run {
    let mol = Molecule::parse_xyz(xyz, 0, 2).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let aux = fitted.then(|| "def2-universal-jkfit".to_string());
    let mut cfg = RohfConfig::default()
        .with_xc(xc)
        .with_energy_conv(energy_conv)
        .with_density_conv(density_conv)
        .with_max_iter(200)
        // The SCF landscape this file measures was recorded on the 75 x 110
        // production grid, the default until Dec 2026; pin it.
        .with_dft_grid(ferric_dft::grid::AtomicGridConfig::production_sized(
            ferric_dft::grid::DEFAULT_GRID_RADIAL,
            ferric_dft::grid::DEFAULT_GRID_ANGULAR_V0,
        ));
    cfg.df_j_aux = aux
        .clone()
        .map(|a| ferric_scf::options::AuxBasis::parse(&a).unwrap());
    cfg.df_k_aux = aux.map(|a| ferric_scf::options::AuxBasis::parse(&a).unwrap());
    match mode {
        Mode::Diis => {}
        Mode::Newton => cfg.newton_trigger = 1e-2,
        Mode::Soscf => cfg.newton_trigger = 1e-3,
        Mode::Ah => cfg.ah_trigger = 1e-2,
    }
    let (h0, f0, t0) = (
        hvp_calls_on_this_thread(),
        ah_fallbacks_on_this_thread(),
        steihaug_truncations_on_this_thread(),
    );
    let res = solve_rohf(&ctx, &mol, &prep, op, &bounds, &cfg);
    let hvps = hvp_calls_on_this_thread() - h0;
    let ah_fallbacks = ah_fallbacks_on_this_thread() - f0;
    let truncations = steihaug_truncations_on_this_thread() - t0;
    let (energy, iterations) = match res {
        Ok(r) if r.converged => (Some(r.energy), r.iterations),
        Ok(r) => (None, r.iterations),
        Err(_) => (None, cfg.max_iter),
    };
    Run {
        energy,
        iterations,
        hvps,
        ah_fallbacks,
        truncations,
    }
}

/// Run DIIS and every second-order mode; assert each converges to the DIIS
/// energy within `energy_bar` in ≤ DIIS iterations, and that it took HVPs.
///
/// `ah_hvps_before_tuning` is the AH HVP count this system measured with the
/// Davidson set up for many roots (n_seed 8, n_block 6; module doc). AH must
/// take fewer, which guards the one-root tuning against regression. The
/// Newton/soscf HVP counts are guarded only through the iteration bound.
fn check(
    label: &str,
    xyz: &str,
    basis_name: &str,
    xc: &str,
    fitted: bool,
    ah_hvps_before_tuning: usize,
    energy_bar: f64,
) {
    let diis = run(xyz, basis_name, xc, fitted, Mode::Diis);
    let e_ref = diis
        .energy
        .unwrap_or_else(|| panic!("{label}: DIIS reference did not converge"));
    eprintln!("{label} DIIS: E = {e_ref:.10}, iters = {}", diis.iterations);
    let mut failures = Vec::new();
    for mode in [Mode::Newton, Mode::Soscf, Mode::Ah] {
        let r = run(xyz, basis_name, xc, fitted, mode);
        eprintln!(
            "{label} {mode:?}: E = {:?}, iters = {}, HVPs = {}, AH fallbacks = {}, truncations = {}",
            r.energy, r.iterations, r.hvps, r.ah_fallbacks, r.truncations
        );
        let Some(e) = r.energy else {
            failures.push(format!(
                "{label} {mode:?}: not converged in {} iterations",
                r.iterations
            ));
            continue;
        };
        if r.hvps == 0 {
            failures.push(format!("{label} {mode:?}: no ROHF HVP was made (vacuous)"));
        }
        if (e - e_ref).abs() > energy_bar {
            failures.push(format!(
                "{label} {mode:?}: |E - E_DIIS| = {:.3e} > {energy_bar:.0e}",
                (e - e_ref).abs()
            ));
        }
        if r.iterations > diis.iterations {
            failures.push(format!(
                "{label} {mode:?}: {} iterations > DIIS {}",
                r.iterations, diis.iterations
            ));
        }
        if matches!(mode, Mode::Ah) && r.hvps >= ah_hvps_before_tuning {
            failures.push(format!(
                "{label} AH: {} HVPs, not below the {ah_hvps_before_tuning} of the many-root Davidson",
                r.hvps
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn nh2_631g_pbe_second_order_matches_diis() {
    check("NH2/6-31G PBE", NH2, "6-31g", "PBE", false, 66, 1e-7);
}

#[test]
fn nh2_ccpvdz_b3lyp_fitted_second_order_matches_diis() {
    check("NH2/cc-pVDZ B3LYP", NH2, "cc-pvdz", "B3LYP", true, 81, 1e-7);
}

#[test]
fn oh_ccpvdz_b3lyp_fitted_second_order_matches_diis() {
    // ²Π OH: which π-hole orientation a run lands in is decided by rounding
    // ([`GRID_ORIENTATION_BAR`]). MEASURED 2026-12-07 on one build: DIIS
    // −75.7305239636 / −75.7305253192 / −75.7305255572 and second-order
    // −75.7305253192 / −75.7305255572, by thread count and process history.
    check(
        "OH/cc-pVDZ B3LYP",
        OH,
        "cc-pvdz",
        "B3LYP",
        true,
        117,
        GRID_ORIENTATION_BAR,
    );
}

/// Energy bar between two runs on a degenerate π shell. The hole orientations
/// are degenerate up to the XC grid's rotational variance, which #172 measured
/// at up to 3.4e-6 Ha on OH/6-31G (`rohf_degenerate_open_shell.rs`); the bar is
/// 3x that. Which orientation a run lands in is box dependent, on-axis as well
/// as off-axis: the grid (octahedral Lebedev, Becke weights on the axis) leaves
/// E(φ) of the hole angle C4v-symmetric, so axis-aligned and diagonal holes are
/// both stationary. CI (2026-11-11, head 1ba3ae744) put off-axis Newton and
/// soscf on OH and NO in the other orientation, |ΔE| 1.27e-6 / 5.57e-7. Since
/// the open-shell guess takes J/K from the SCF's fitted or in-core builders
/// (0ad566a94) the on-axis start no longer picks one either: on-axis OH Newton
/// and soscf ended 8.9e-7 from DIIS at 12 threads (2026-12-07). Nothing is
/// claimed about which orientation any method picks.
const GRID_ORIENTATION_BAR: f64 = 1e-5;

/// How a second-order mode's cost is held on a degenerate shell: an HVP
/// ceiling, not DIIS's iteration count on the same geometry (DIIS may end in
/// the other orientation).
/// * `None` (Newton / soscf): `(PCG cap 20 + 1) × N`, N the larger of DIIS's
///   iteration counts to the two orientations (this run and, for an off-axis
///   case, the on-axis run of the same molecule). That is a run taking no more
///   Newton steps than DIIS needs for either orientation, every PCG solve at
///   its cap (`solve_rohf` passes cg_max_iter 20; each step makes one more HVP
///   for κ⁰'s residual).
/// * `Some(n)` (AH): the HVP count of the many-root AH Davidson (n_seed 8,
///   n_block 6) on the same case, as in `check`.
type HvpCeiling = Option<usize>;

/// HVPs one ROHF Newton step can make: PCG's cap in `solve_rohf` (20) plus
/// the residual of the diagonal guess κ⁰.
const MAX_HVPS_PER_NEWTON_STEP: usize = 21;

/// The #172 degenerate open shells (²Π OH, CH and NO, PBE/6-31G, the F6 test
/// settings energy_conv 1e-10 / density_conv 1e-8). Every listed mode must
/// converge with ≥ 1 ROHF HVP to a grid-degenerate hole orientation
/// ([`GRID_ORIENTATION_BAR`]) within the HVP ceiling ([`HvpCeiling`]).
///
/// MEASURED 2026-11-11 on this box, iterations (HVPs), DIIS / Newton /
/// soscf / AH:
///   OH on-axis   20 / 9 (21) / 11 (20) / –   (the relabel guard's case;
///                Newton and soscf did not converge before the fix)
///   OH off-axis  18 / 10 (27) / 12 (26) / 10 (46)
///   CH off-axis  22 / 8 (25) / 10 (22) / not converged (also before the
///                fix; not asserted)
///   NO off-axis  26 / 23 (121) / 24 (124) / 26 (251)
/// On-axis DIIS (the other orientation's step count): OH 20, CH 20
/// (−38.402533691, 5.7e-7 from off-axis DIIS), NO 49.
/// HVP ceilings: Newton/soscf OH 21 × 20 = 420, CH 21 × 22 = 462, NO
/// 21 × 49 = 1029; AH OH 116, NO 662.
/// AH's Davidson tolerance follows density_conv (1e-8 here, was a fixed
/// 1e-7): that costs NO AH one iteration and 25 HVPs (25 (226) before) and
/// OH one HVP.
/// Off-axis AH, Newton and soscf converge on OH and NO to −75.620835678 and
/// −129.704259565 against off-axis DIIS's −75.620834299 and −129.704259009:
/// the other π-hole orientation, which here equals the ON-axis DIIS energy
/// to 1e-9.
/// The Steihaug guard is exercised here: PCG meets the shallow negative
/// curvature of those orientation modes (Rayleigh quotients −2e-7..−1e-4)
/// and truncates (OH Newton / soscf 1 / 1, NO 2 / 1). Other handling of
/// −1e-3·|p|² ≤ pᵀAp ≤ 0, measured, Newton / soscf: a CG step with α < 0
/// (to the model's maximum along p) OH 10 (24) / 10 (14), NO 12 (20) /
/// 13 (19), the cheapest but uphill on the model; stopping at the current
/// iterate OH 27 (95) / 19 (55), NO 92 (460) / 60 (335), a crawl between
/// the orientations; CH is unchanged by all of them.
/// Mutations (applied, run, reverted): the sub-tolerance step returning the
/// diagonal guess κ⁰ = −g/Δ again instead of 0 leaves CH soscf not converged
/// in 200 iterations (E settled to 1e-13 by iteration 9; |g| ~ 2e-8 / the
/// 1e-6 floored π gap rotates the hole ~0.02 per step, so ΔP never reaches
/// 1e-8). Newton's trust radius cut from 0.1 to 1e-3 (a crawl): CH Newton
/// 92 iterations, 751 HVPs and soscf 697 exceed the 462 ceiling, and on-axis
/// OH Newton/soscf take 49/51 iterations against DIIS's 20; fails. The
/// ceilings are step budgets, not a per-step PCG cost bound: PCG cap 200 at
/// tolerance 1e-14 (about 2× the HVPs per step) still passes.
#[test]
fn degenerate_pi_open_shells_second_order_match_diis() {
    let newton: HvpCeiling = None;
    let mut failures = Vec::new();
    // (label, geometry, the on-axis geometry for an off-axis case, modes)
    let cases: [(&str, &str, Option<&str>, &[(Mode, HvpCeiling)]); 4] = [
        (
            "OH/6-31G PBE on-axis",
            "2\nOH\nO 0 0 0\nH 0 0 0.97\n",
            None,
            &[(Mode::Newton, newton), (Mode::Soscf, newton)],
        ),
        (
            "OH/6-31G PBE off-axis",
            "2\nOH\nO 0 0 0\nH 1e-5 0 0.97\n",
            Some("2\nOH\nO 0 0 0\nH 0 0 0.97\n"),
            &[
                (Mode::Newton, newton),
                (Mode::Soscf, newton),
                (Mode::Ah, Some(116)),
            ],
        ),
        (
            "CH/6-31G PBE off-axis",
            "2\nCH\nC 0 0 0\nH 1e-5 0 1.1199\n",
            Some("2\nCH\nC 0 0 0\nH 0 0 1.1199\n"),
            &[(Mode::Newton, newton), (Mode::Soscf, newton)],
        ),
        (
            "NO/6-31G PBE off-axis",
            "2\nNO\nN 0 0 0\nO 1e-5 0 1.1508\n",
            Some("2\nNO\nN 0 0 0\nO 0 0 1.1508\n"),
            &[
                (Mode::Newton, newton),
                (Mode::Soscf, newton),
                (Mode::Ah, Some(662)),
            ],
        ),
    ];
    for (label, xyz, on_axis, modes) in cases {
        let tol = (1e-10, 1e-8);
        let diis = run_tol(xyz, "6-31g", "PBE", false, Mode::Diis, tol);
        let e_ref = diis
            .energy
            .unwrap_or_else(|| panic!("{label}: DIIS reference did not converge"));
        // DIIS's iteration count to the other orientation, via the on-axis
        // geometry (its DIIS lands there; see the doc).
        let n_steps = match on_axis {
            Some(on) => {
                let d = run_tol(on, "6-31g", "PBE", false, Mode::Diis, tol);
                eprintln!(
                    "{label}: on-axis DIIS E = {:?}, iters = {}",
                    d.energy, d.iterations
                );
                assert!(d.energy.is_some(), "{label}: on-axis DIIS did not converge");
                diis.iterations.max(d.iterations)
            }
            None => diis.iterations,
        };
        for &(mode, ah_hvps_ceiling) in modes {
            let r = run_tol(xyz, "6-31g", "PBE", false, mode, tol);
            eprintln!(
                "{label} {mode:?}: E = {:?}, iters = {} (DIIS {e_ref:.10}, {}), HVPs = {}, AH fallbacks = {}, truncations = {}",
                r.energy, r.iterations, diis.iterations, r.hvps, r.ah_fallbacks, r.truncations
            );
            let Some(e) = r.energy else {
                failures.push(format!("{label} {mode:?}: not converged"));
                continue;
            };
            let bar = GRID_ORIENTATION_BAR;
            if (e - e_ref).abs() > bar {
                failures.push(format!(
                    "{label} {mode:?}: |E - E_DIIS| = {:.3e} > {bar:.0e}",
                    (e - e_ref).abs()
                ));
            }
            if r.hvps == 0 {
                failures.push(format!("{label} {mode:?}: no ROHF HVP (vacuous)"));
            }
            let ceiling = ah_hvps_ceiling.unwrap_or(MAX_HVPS_PER_NEWTON_STEP * n_steps);
            if r.hvps >= ceiling {
                failures.push(format!(
                    "{label} {mode:?}: {} HVPs >= ceiling {ceiling}",
                    r.hvps
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
