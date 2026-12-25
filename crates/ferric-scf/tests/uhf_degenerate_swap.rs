//! UHF/UKS convergence on a degenerate open shell: the orbital-gradient guard.
//!
//! OH doublet, UKS-LDA/STO-3G, the `ks_config` of `open_shell_ks_opt_freq.rs`.
//! The β hole sits in a degenerate π pair. MEASURED before the guard (origin/main
//! b971808fd, per-iteration probe):
//! - the true ground state, −74.0755553242, is reached and is stationary
//!   (`err_max` ~2e-9), but the β hole flips π_x ↔ π_y every iteration, so
//!   ΔP_max = 1 and the ΔP/ΔE gate never passes;
//! - DIIS then stagnates (max |c| 63.7) and jumps to a non-aufbau state at
//!   −73.4899520144 with `err_max` 0.136; the next extrapolation gives it ~0
//!   weight, D freezes, and the ΔP gate ACCEPTED it, 0.586 Ha high.
//!
//! The guard (`uhf::UhfExitGate`) vetoes the stagnated state. The swap itself
//! is no longer accepted: a degenerate flip engages the occupation pin
//! (`uhf::FlipPin`) and the run converges, by the ordinary gate, on the held
//! non-aufbau state, whose returned MOs build the returned density. A MOM
//! state returns its occupied orbitals first in the same way.
//!
//! CI-only failures this file had (PR #630): the exits moved by 2.4e-8 Ha and
//! the MOM state came out aufbau on the CI kernels only. The guess Fock leaves
//! the β π pair exactly degenerate, so the hole's starting orientation was
//! whatever LAPACK's rounding picked, and on the DFT grid the hole energy
//! depends on that orientation at the 1e-8..1e-7 Ha level. The guess now
//! takes a canonical basis inside a degenerate frontier pair
//! (`uhf::canonical_frontier_basis`). Evidence it is the mechanism: with it,
//! the B3LYP twin in `rsh_orbital_hessian.rs` lands locally on exactly the CI
//! Newton energy (−75.7319387216), and a guess rotated 0.1 rad off the axis
//! reproduces the CI DIIS energy (−75.7319370340) to all ten printed digits.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_j::RiJPrecision;
use ferric_scf::hessian::uhf_hessian;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{degenerate_flip_pins_on_this_thread, solve_uhf};
use ferric_scf::ScfResult;
use ndarray::{s, Array2};

const OH: &str = "2\nOH doublet\nO 0.0 0.0 0.0\nH 0.0 0.0 0.98\n";

/// The stationary UKS-LDA/STO-3G ground state of OH at this geometry, as
/// reached deterministically from the default guess (the canonical pair
/// turned by `uhf::GUESS_HOLE_ANGLE`, and the unturned one alike; energy_conv 1e-7,
/// density_conv 1e-9). The hole-orientation minimum is 8e-10 lower
/// (−74.0755553219, `uhf_oh_orientation.rs`); a second local minimum at the
/// grid's other C4 orientation is 1.0e-7 higher. The pre-pin constant
/// (−74.0755553242) was a swap exit at a rounding-chosen orientation.
/// PySCF 2.13.1 on the same grid (75x110, NWChem pruning, Becke partition) with
/// the bundled basis gives −74.0755549, 4e-7 higher.
const E_GROUND: f64 = -74.0755553211;
/// The stagnated non-aufbau state the unguarded gate accepted.
const E_STAGNATED: f64 = -73.4899520144;
/// α/β occupied counts of the OH doublet.
const NOCC: (usize, usize) = (5, 4);

struct Oh {
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
}

fn oh() -> Oh {
    let mol = Molecule::parse_xyz(OH, 0, 2).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    Oh { mol, prep, bounds }
}

fn lda(density_conv: f64, mom_after_iter: usize) -> RhfConfig {
    RhfConfig::default()
        .with_xc("LDA")
        .with_energy_conv(1e-7)
        .with_density_conv(density_conv)
        .with_max_iter(400)
        .with_mom_after_iter(mom_after_iter)
        // The SCF landscape this file measures was recorded on the 75 x 110
        // production grid, the default until Dec 2026; pin it.
        .with_dft_grid(ferric_dft::grid::AtomicGridConfig::production_v0())
        // OH's near-degenerate β π pair resolves energies at the 1e-8 Ha level,
        // below the f32 RI-J tensor's rounding, so these tests pin f64.
        .with_ri_j_precision(RiJPrecision::F64)
}

fn solve(sys: &Oh, cfg: &RhfConfig) -> ScfResult {
    solve_uhf(
        &ParallelContext::default(),
        &sys.mol,
        &sys.prep,
        &sys.bounds,
        cfg,
    )
    .expect("OH UKS-LDA must solve")
}

/// max |C_occ C_occᵀ − D| per spin: how far the returned MOs are from building
/// the returned density.
fn aufbau_deviation(r: &ScfResult) -> (f64, f64) {
    let dev = |c: &Array2<f64>, d: &Array2<f64>, n: usize| {
        let occ = c.slice(s![.., ..n]);
        (occ.dot(&occ.t()) - d)
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()))
    };
    (
        dev(&r.mos_alpha, &r.density_alpha, NOCC.0),
        dev(
            r.mos_beta.as_ref().unwrap(),
            r.density_beta.as_ref().unwrap(),
            NOCC.1,
        ),
    )
}

fn ascending(e: &[f64]) -> bool {
    e.windows(2).all(|w| w[0] <= w[1])
}

/// Why the analytic UHF Hessian refuses this result's STATE.
///
/// The Hessian refuses Kohn-Sham and a MOM config outright (config checks that
/// run first), so the result is handed over with a plain HF config, and with
/// its recorded functional (`ScfResult::xc`, refused against an HF config)
/// cleared: what is exercised is `uhf_state_refusal`, the backstop that
/// inspects the RESULT's orbitals — the only guard when a MOM or reordered
/// state arrives with a config that does not say so (a
/// restart file, a reference solved elsewhere).
fn hessian_state_refusal(sys: &Oh, r: &ScfResult, cfg: &RhfConfig) -> String {
    let mut hf = cfg.clone().with_mom_after_iter(0);
    hf.xc = None;
    let r = &ScfResult {
        xc: None,
        ..r.clone()
    };
    uhf_hessian(
        &ParallelContext::default(),
        &sys.mol,
        &sys.prep,
        Operator::coulomb(),
        &sys.bounds,
        r,
        &hf,
    )
    .expect_err("a non-aufbau UHF state must be refused")
    .to_string()
}

#[test]
fn oh_uks_lda_converges_to_the_stationary_ground_state_not_a_stagnated_one() {
    let sys = oh();
    let cfg = lda(1e-4, 0);
    let pins0 = degenerate_flip_pins_on_this_thread();
    let r = solve(&sys, &cfg);
    assert_eq!(
        degenerate_flip_pins_on_this_thread() - pins0,
        1,
        "the degenerate flip did not engage the pin"
    );
    let err_max = r.convergence.as_ref().map(|c| c.err_max).unwrap();
    println!(
        "OH UKS-LDA: E {:.10} in {} iters (converged={}, err_max={err_max:.3e})",
        r.energy, r.iterations, r.converged
    );

    assert!(
        r.converged,
        "did not converge in {} iterations",
        r.iterations
    );
    assert!(
        (r.energy - E_STAGNATED).abs() > 1e-3,
        "accepted the stagnated non-stationary state {:.10}",
        r.energy
    );
    // density_conv 1e-4 stops the hole wherever it is on its flat
    // orientation mode, so the exit energy sits anywhere inside the grid's
    // hole-orientation ripple. MEASURED with the guess hole turned by 0,
    // π/16, π/8, 3π/16, π/4 (scripts/queue/out/oh-grid-2026-11-09/
    // swap_configs.log): −74.0755553159, −..553066, −..552621, −..552265,
    // −..552164, a 1.0e-7 spread (the ripple: the two orientation minima of
    // this grid are 1.0e-7 apart, `uhf_oh_orientation.rs`). Bar 2e-7; the
    // stagnated state it guards against is 0.586 Ha away.
    assert!(
        (r.energy - E_GROUND).abs() <= 2e-7,
        "E {:.10} vs stationary ground state {E_GROUND:.10}",
        r.energy
    );
    assert!(
        err_max < cfg.density_conv,
        "orbital gradient {err_max:.3e} at the accepted state"
    );

    // The held β state is non-aufbau, so its returned MOs are D's
    // semicanonical orbitals and build D to rounding (MEASURED 8.9e-16). The
    // aufbau α misses D by the exit's own convergence: D comes from the
    // previous iteration's MOs, and the ΔP gate accepts dp_max up to
    // 10·density_conv (MEASURED 9.0e-5 at density_conv 1e-4; the old 1e-5 bar
    // held only because the swap exit happened to come at err_max 9e-7).
    let (da, db) = aufbau_deviation(&r);
    assert!(
        db < 1e-5 && da < 10.0 * cfg.density_conv,
        "MOs inconsistent with the density: |D(C_occ) - D| alpha {da:.2e}, beta {db:.2e}"
    );
    let eps_b = r.eps_beta.as_ref().unwrap();
    assert!(
        ascending(&eps_b[..NOCC.1]) && ascending(&eps_b[NOCC.1..]),
        "occupied and virtual blocks must each stay in ascending order: {eps_b:?}"
    );
    // ... which leaves an occupied β eigenvalue above a virtual one: the
    // Hessian's state check must refuse it (its response assumes aufbau),
    // although C now builds D.
    let why = hessian_state_refusal(&sys, &r, &cfg);
    assert!(
        why.contains("aufbau"),
        "refused for the wrong reason: {why}"
    );

    // Pinned: the guarded trajectory is deterministic.
    assert_eq!(r.iterations, ITERATIONS, "iteration count moved");
}

/// MEASURED: flip pinned at iteration 5, ΔP/ΔE exit at 6.
const ITERATIONS: usize = 6;

/// A tight `density_conv` must still converge on a degenerate open shell.
///
/// CI failure this pins (PR #556, first push): at `density_conv` 1e-9 the swap
/// acceptance demanded a gradient below 1e-9, but the stationary state's
/// gradient floors on the arithmetic at 9.1e-10 (OpenBLAS Nehalem), 1.1e-9
/// (Prescott, the CI kernels) or 2.2e-9 (native FMA). On Prescott the run
/// never accepted, cycled ground ↔ stagnated state (the veto refusing the
/// latter 7 times) and returned `ScfConvergence` after 400 iterations at the
/// right energy. The swap bound is now `max(density_conv, 1e-6)`.
///
/// Arithmetic-robust by construction: no exact iteration count (the
/// trajectory differs by kernel), only a bound well below the failure.
/// The veto + DIIS-reset wiring is pinned arithmetic-free in
/// `uhf::tests::exit_gate_vetoes_a_settled_nonstationary_state_and_clears_diis`.
#[test]
fn oh_uks_lda_tight_density_conv_converges_on_the_ground_state() {
    let sys = oh();
    let r = solve(&sys, &lda(1e-9, 0));
    let v = r.convergence.and_then(|c| c.gradient_vetoes);
    println!(
        "OH UKS-LDA dconv=1e-9: E {:.10} in {} iters, vetoes {v:?}",
        r.energy, r.iterations
    );
    assert!(r.converged);
    assert!(
        (r.energy - E_GROUND).abs() <= 1e-8,
        "E {:.10} vs stationary ground state {E_GROUND:.10}",
        r.energy
    );
    assert!(
        r.iterations <= 30,
        "{} iterations: the swap was not accepted at the gradient floor",
        r.iterations
    );
}

/// A MOM state that does not fill the lowest orbitals of its own Fock matrix
/// returns its occupied orbitals first, so a correlated method that reads the
/// first `n` columns correlates the determinant whose energy was printed. The
/// occupied β orbital then lies above a virtual one, on which the Hessian
/// refuses the state.
#[test]
fn mom_state_returns_its_occupied_orbitals_first_and_the_hessian_refuses_it() {
    let sys = oh();
    let cfg = lda(1e-6, 3);
    let r = solve(&sys, &cfg);
    let (da, db) = aufbau_deviation(&r);
    let eps_b = r.eps_beta.as_ref().unwrap();
    println!(
        "OH UKS-LDA MOM: E {:.10} in {} iters, |D(C_occ)-D| alpha {da:.2e} beta {db:.2e}, \
         eps_beta {:?}",
        r.energy,
        r.iterations,
        &eps_b[..NOCC.1 + 1]
    );
    assert!(r.converged);
    assert!(
        da < 1e-3 && db < 1e-3,
        "the first orbitals do not build D: alpha {da:.2e}, beta {db:.2e}"
    );
    assert!(
        ascending(&eps_b[..NOCC.1]) && ascending(&eps_b[NOCC.1..]),
        "occupied and virtual blocks must each ascend: {eps_b:?}"
    );
    // Not vacuous: the state MOM holds is not the aufbau one.
    assert!(
        eps_b[NOCC.1 - 1] > eps_b[NOCC.1],
        "the held β state is aufbau, so this test checks nothing: {eps_b:?}"
    );
    let why = hessian_state_refusal(&sys, &r, &cfg);
    assert!(
        why.contains("aufbau"),
        "refused for the wrong reason: {why}"
    );
}
