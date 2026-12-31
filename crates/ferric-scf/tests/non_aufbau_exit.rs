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
use ferric_scf::uhf::solve_uhf;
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
