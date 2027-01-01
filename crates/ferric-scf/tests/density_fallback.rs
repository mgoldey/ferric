//! The density threshold of a correlated reference and its fallback
//! (`ferric_scf::density_target`): with the threshold left out, an SCF that
//! spends its iterations between 1e-8 and 1e-6 is accepted and says so; with
//! it named, the same SCF is not converged. RHF, UHF and ROHF.

use ferric_core::{basis, mol::Molecule};
use ferric_scf::density_target::{accepted_at_fallback, met_by};
use ferric_scf::options::{CORRELATED_REFERENCE_DENSITY_CONV, DEFAULT_SCF_DENSITY_CONV};
use ferric_scf::prepared::PreparedSystem;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::{ScfResult, Spin};

const WATER: &str = "3\n\nO 0 0 0.117\nH 0 0.757 -0.470\nH 0 -0.757 -0.470\n";
const OH: &str = "2\n\nO 0 0 0\nH 0 0 0.97\n";

fn solve(spin: Spin, config: &RhfConfig) -> ScfResult {
    let (xyz, mult) = match spin {
        Spin::Restricted => (WATER, 1),
        _ => (OH, 2),
    };
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    match spin {
        Spin::Restricted => ferric_scf::rhf::solve_rhf(ctx, mol, prep, op, bounds, config),
        Spin::Unrestricted => {
            ferric_scf::uhf::solve_uhf_best_effort(ctx, mol, prep, bounds, config, None)
        }
        Spin::RestrictedOpen => {
            ferric_scf::rohf::solve_rohf_best_effort(ctx, mol, prep, op, bounds, config)
        }
    }
    .unwrap()
}

/// The iteration count of a plain run of `base` that stops at `density_conv`.
fn iterations_of(spin: Spin, base: &RhfConfig, density_conv: f64) -> usize {
    let r = solve(spin, &base.clone().with_density_conv(density_conv));
    assert!(r.converged);
    r.iterations
}

fn iterations_to(spin: Spin, density_conv: f64) -> usize {
    iterations_of(spin, &RhfConfig::default(), density_conv)
}

/// Runs of `base` that end between the thresholds; the iteration they end on.
fn between(spin: Spin, base: &RhfConfig) -> usize {
    let loose = iterations_of(spin, base, DEFAULT_SCF_DENSITY_CONV);
    let tight = iterations_of(spin, base, CORRELATED_REFERENCE_DENSITY_CONV);
    assert!(
        loose < tight,
        "{spin:?}: no iteration between: {loose}, {tight}"
    );

    let mut unnamed = base.clone().with_max_iter(loose);
    unnamed.set_correlated_density_conv();
    let r = solve(spin, &unnamed);
    assert!(r.converged, "{spin:?}: the unnamed threshold must go on");
    let report = accepted_at_fallback(&r, &unnamed).expect("the acceptance is recorded");
    assert!(
        report.dp_rms >= CORRELATED_REFERENCE_DENSITY_CONV
            && report.dp_rms < DEFAULT_SCF_DENSITY_CONV,
        "{spin:?}: {:e}",
        report.dp_rms
    );
    assert_eq!(met_by(&r, &unnamed), DEFAULT_SCF_DENSITY_CONV);
    // The state is the one a plain run accepts at 1e-6: a full converged exit,
    // with its own Fock matrix, not the best-effort one.
    let plain = solve(spin, &base.clone().with_max_iter(loose));
    assert_eq!(r.energy.to_bits(), plain.energy.to_bits(), "{spin:?}");
    assert_eq!(r.fock_alpha, plain.fock_alpha, "{spin:?}");
    assert_eq!(r.eps_alpha, plain.eps_alpha, "{spin:?}");

    let named = unnamed.with_density_conv(CORRELATED_REFERENCE_DENSITY_CONV);
    assert!(
        !solve(spin, &named).converged,
        "{spin:?}: a named threshold that is missed is not converged"
    );
    loose
}

/// With incremental direct builds, an SCF accepted on its last iteration ends
/// on a full Fock build, as one that meets its threshold does: the two runs
/// are bit-equal. Catches: a last pass that adds an increment.
#[test]
fn the_last_iteration_builds_the_whole_fock_matrix() {
    if ferric_testkit::pool::rerun_in_own_process() {
        return;
    }
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
    let mut base = RhfConfig::default();
    base.eri = ferric_scf::incore_jk::EriMode::Direct;
    for spin in [Spin::Restricted, Spin::Unrestricted, Spin::RestrictedOpen] {
        let last = between(spin, &base);
        assert_ne!(last % 8, 1, "{spin:?}: vacuous, a periodic full build");
    }
}

#[test]
fn rhf_between_the_thresholds() {
    between(Spin::Restricted, &RhfConfig::default());
}

#[test]
fn uhf_between_the_thresholds() {
    between(Spin::Unrestricted, &RhfConfig::default());
}

#[test]
fn rohf_between_the_thresholds() {
    between(Spin::RestrictedOpen, &RhfConfig::default());
}

/// The fallback is for the last iteration only: with iterations left the SCF
/// goes on to the default threshold, and nothing is recorded.
#[test]
fn iterations_left_are_used() {
    let mut c = RhfConfig::default();
    c.set_correlated_density_conv();
    for spin in [Spin::Restricted, Spin::Unrestricted, Spin::RestrictedOpen] {
        let r = solve(spin, &c);
        assert_eq!(
            r.iterations,
            iterations_to(spin, CORRELATED_REFERENCE_DENSITY_CONV)
        );
        assert!(accepted_at_fallback(&r, &c).is_none(), "{spin:?}");
    }
}

/// An SCF still above 1e-6 at its last iteration is not converged.
#[test]
fn above_the_fallback_is_not_converged() {
    for spin in [Spin::Restricted, Spin::Unrestricted, Spin::RestrictedOpen] {
        let mut c =
            RhfConfig::default().with_max_iter(iterations_to(spin, DEFAULT_SCF_DENSITY_CONV) - 1);
        c.set_correlated_density_conv();
        assert!(!solve(spin, &c).converged, "{spin:?}");
    }
}

/// ROHF from the core guess converges OH/6-31G to a state 0.15 Ha too high
/// and restarts from a lower one. The passes between 1e-6 and 1e-8 before the
/// restart must not use up `max_iter`: a run that reaches the lower state with
/// the threshold at 1e-6 still reaches it with the threshold left out.
#[test]
fn rohf_restart_keeps_its_iterations() {
    let config = |max_iter: usize| {
        RhfConfig::default()
            .with_guess(ferric_scf::options::Guess::Core)
            .with_max_iter(max_iter)
    };
    let max_iter = (1..60)
        .find(|&n| solve(Spin::RestrictedOpen, &config(n)).converged)
        .expect("converges at 1e-6");
    let plain = solve(Spin::RestrictedOpen, &config(max_iter));
    assert!(plain.energy < -75.3, "no restart: {}", plain.energy);

    let mut unnamed = config(max_iter);
    unnamed.set_correlated_density_conv();
    let r = solve(Spin::RestrictedOpen, &unnamed);
    assert!(r.converged, "max_iter {max_iter}");
    assert!((r.energy - plain.energy).abs() < 1e-9, "{}", r.energy);
}
