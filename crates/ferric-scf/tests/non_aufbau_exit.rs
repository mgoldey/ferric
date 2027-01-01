//! A state that does not fill the lowest orbitals of its own Fock matrix must
//! not be reported as converged.
//!
//! H2/STO-3G at 8-12 Angstrom, started with both electrons on one atom (H- H+). The
//! two atoms barely overlap, so the orbital gradient of that state is ~0 and
//! the gradient veto passes it. But its Fock matrix puts the OTHER atom's
//! orbital lowest: a plain Roothaan step moves both electrons across, the next
//! one moves them back, and DIIS (every history entry has a zero error)
//! freezes the flip on one end. ferric used to accept that as converged,
//! ~0.35 Ha above the symmetric RHF solution.
//!
//! The reference energies need no other code: UHF at these distances is bounded
//! above by RHF, and RHF by its own symmetric starting density.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::result::{non_stationary_warnings_on_this_thread, ScfResult};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{solve_uhf, solve_uhf_best_effort};
use ndarray::{array, Array2};

/// Total densities: both electrons on atom A, and one shared pair.
fn ionic() -> Array2<f64> {
    array![[2.0, 0.0], [0.0, 0.0]]
}
fn covalent() -> Array2<f64> {
    array![[1.0, 1.0], [1.0, 1.0]]
}

struct H2 {
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
}

impl H2 {
    fn new(r_angstrom: f64) -> Self {
        let xyz = format!("2\n\nH 0 0 0\nH 0 0 {r_angstrom}\n");
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        H2 { mol, prep, bounds }
    }

    fn config(d0: Array2<f64>) -> RhfConfig {
        RhfConfig::default()
            .with_init_guess_density(d0)
            .with_max_iter(200)
    }

    fn rhf(&self, c: &RhfConfig) -> ScfResult {
        let ctx = ParallelContext::default();
        solve_rhf(
            &ctx,
            &self.mol,
            &self.prep,
            Operator::coulomb(),
            &self.bounds,
            c,
        )
        .unwrap()
    }

    fn uhf(&self, c: &RhfConfig) -> Result<ScfResult, FerricError> {
        let ctx = ParallelContext::default();
        solve_uhf(&ctx, &self.mol, &self.prep, &self.bounds, c)
    }

    /// RHF or UHF, returning a non-converged state with its report.
    fn best_effort(&self, unrestricted: bool, c: &RhfConfig) -> ScfResult {
        if !unrestricted {
            return self.rhf(c);
        }
        let ctx = ParallelContext::default();
        solve_uhf_best_effort(&ctx, &self.mol, &self.prep, &self.bounds, c, None).unwrap()
    }
}

/// `converged` implies an aufbau state: no stationarity warning was needed.
fn assert_converged_below(label: &str, r: &ScfResult, warned: usize, bound: f64) {
    eprintln!(
        "{label}: E={:.8} it={} converged={}",
        r.energy, r.iterations, r.converged
    );
    assert!(r.converged, "{label}: did not converge");
    assert_eq!(warned, 0, "{label}: accepted a non-stationary state");
    assert!(
        r.energy <= bound + 1e-6,
        "{label}: E = {:.8} lies above the symmetric RHF energy {bound:.8}",
        r.energy
    );
}

#[test]
fn an_ionic_start_does_not_exit_on_the_non_aufbau_state() {
    for r in [8.0, 10.0] {
        let sys = H2::new(r);
        let reference = sys.rhf(&H2::config(covalent()));
        assert!(reference.converged, "{r}: reference RHF");
        for (label, unrestricted) in [("RHF", false), ("UHF", true)] {
            let before = non_stationary_warnings_on_this_thread();
            let c = H2::config(ionic());
            let res = if unrestricted {
                sys.uhf(&c).unwrap()
            } else {
                sys.rhf(&c)
            };
            let warned = non_stationary_warnings_on_this_thread() - before;
            assert_converged_below(&format!("{label} {r} A"), &res, warned, reference.energy);
        }
    }
}

/// At 12 Angstrom every off-diagonal one-electron element is below the
/// rounding of the diagonal ones, so the bonding and antibonding orbitals are
/// degenerate in double precision and nothing selects the symmetric state: the
/// SCF may fail to converge, but it must say so rather than return the
/// ionic state as converged.
#[test]
fn an_unresolvable_ionic_start_is_not_reported_as_converged() {
    let sys = H2::new(12.0);
    let bound = sys.rhf(&H2::config(covalent())).energy;
    let c = H2::config(ionic());
    let rhf = sys.rhf(&c);
    assert!(
        !rhf.converged || rhf.energy <= bound + 1e-6,
        "RHF converged at {:.8}, above {bound:.8}",
        rhf.energy
    );
    match sys.uhf(&c) {
        Err(FerricError::ScfConvergence { .. }) => {}
        Err(e) => panic!("UHF: {e}"),
        Ok(r) => assert!(
            r.energy <= bound + 1e-6,
            "UHF converged at {:.8}, above {bound:.8}",
            r.energy
        ),
    }
}

/// The opt-in descent used to start from the falsely converged state and reach
/// two neutral atoms from there; refusing that state must not break it.
#[test]
fn stability_descent_still_reaches_two_atoms_from_an_ionic_start() {
    for r in [8.0, 10.0, 12.0] {
        let mut c = H2::config(ionic());
        c.check_stability = true;
        c.scf_stability_descent = true;
        let res = H2::new(r).uhf(&c).unwrap();
        // 2 E(H, STO-3G)
        assert!(
            res.converged && (res.energy - (-0.933_163_700_8)).abs() < 1e-5,
            "{r} A: converged={} E={:.8}",
            res.converged,
            res.energy
        );
    }
}

/// A run that stops on a refused exit says so: the density and energy criteria
/// are met there, and the report must not read "all criteria met".
#[test]
fn a_refusal_on_the_last_iteration_is_in_the_report() {
    let sys = H2::new(8.0);
    for unrestricted in [false, true] {
        let label = if unrestricted { "UHF" } else { "RHF" };
        // The refusal comes within a few iterations; stop the run at each.
        let refused = (2..=12).find_map(|max_iter| {
            let mut c = H2::config(ionic()).with_max_iter(max_iter);
            // Both spins start on the same atom, as in RHF.
            c.uhf_mix_beta_frontier = false;
            let r = sys.best_effort(unrestricted, &c);
            let (converged, rep) = (r.converged, r.convergence.expect("a report"));
            let v = rep.non_aufbau_refusals?;
            (v.last_iteration == max_iter).then_some((converged, rep, v))
        });
        let (converged, rep, v) = refused.unwrap_or_else(|| panic!("{label}: never refused"));
        assert!(!converged, "{label}");
        assert_eq!(rep.unmet(), vec!["aufbau_occupation"], "{label}");
        let text = rep.describe();
        assert!(!text.contains("all criteria met"), "{label}: {text}");
        // Moving the pair to the other atom's orbital: -1.29 Ha to first order.
        assert!(v.count >= 1 && v.last_energy_drop < -0.1, "{label}: {v:?}");
        // The energy gate (1e-3 Ha by default) plus rounding: far below that drop.
        assert!(v.tol > 0.0 && v.tol < 2e-3, "{label}: {v:?}");
    }
}

/// A TRAH step taken just before a refused exit is never scored: the energies
/// that follow belong to the averaged density, not to the point it led to.
///
/// One DIIS entry makes the first three iterations plain aufbau flips between
/// the atoms; TRAH then takes iteration 4 with a radius so small that the
/// density and energy settle, and the veto refuses the state at iteration 5
/// with that step pending. TRAH is armed throughout, so nothing but the
/// refusal can drop the prediction.
#[test]
fn a_refused_exit_drops_the_pending_trah_step() {
    use ferric_scf::trah::{TRAH_PREDICTIONS_DISCARDED, TRAH_STEPS_TAKEN};
    use std::sync::atomic::Ordering::Relaxed;
    let sys = H2::new(8.0);
    let mut c = H2::config(ionic())
        .with_max_iter(12)
        .with_density_conv(1e-3);
    c.diis_size = 1;
    c.uhf_mix_beta_frontier = false;
    c.trah_trigger = Some(1e6);
    c.trah.radius0 = 1e-5;
    c.trah.radius_min = 1e-12;
    c.trah.predicted_min = 0.0;
    for unrestricted in [false, true] {
        let label = if unrestricted { "UHF" } else { "RHF" };
        let (taken, discarded) = (
            TRAH_STEPS_TAKEN.load(Relaxed),
            TRAH_PREDICTIONS_DISCARDED.load(Relaxed),
        );
        let r = sys.best_effort(unrestricted, &c);
        let v = r.convergence.and_then(|rep| rep.non_aufbau_refusals);
        assert!(v.is_some(), "{label}: the veto never refused");
        assert!(
            TRAH_STEPS_TAKEN.load(Relaxed) > taken,
            "{label}: no TRAH step"
        );
        assert!(
            TRAH_PREDICTIONS_DISCARDED.load(Relaxed) > discarded,
            "{label}: the pending prediction outlived the refusal"
        );
    }
}
