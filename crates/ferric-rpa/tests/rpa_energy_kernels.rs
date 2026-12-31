//! The energy-only RPA routes against each other on water / cc-pVDZ (closed
//! shell) and OH / cc-pVDZ (open shell).
//!
//! * The Laplace energy denominator in the aux-basis log-det loops against the
//!   same denominator in the static-eigenbasis route, which assembles its
//!   dielectric node by node. Three nodes, so the kernel's own error (above
//!   1e-7 Eh) is far over the bar: a loop that ignored the setting fails.
//! * The stored-`B` loop against the in-core one.
//! * The plasmon formula against the frequency integral at 60 points, which
//!   shares no response matrix or grid with it.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_mo::omega_ri::RiFit;
use ferric_rpa::config::Chi0Backend;
use ferric_rpa::plasmon::{plasmon_preflight, plasmon_rpa_on};
use ferric_rpa::{
    exact_drpa_config, run_pdep_rpa_energy_on, run_pdep_rpa_on, run_u_pdep_rpa_energy_on,
    run_u_pdep_rpa_fitted_on, PdepRpaConfig, RpaEnergyRoute,
};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

const WATER: &str = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const OH: &str = "2\noh\nO 0 0 0\nH 0 0 0.9697\n";

fn system(xyz: &str, mult: usize) -> PreparedSystem {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap()
}

fn aux() -> basis::BasisSet {
    basis::bundled("cc-pvdz-ri").unwrap()
}

fn laplace(n_quad: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        chi0_backend: Chi0Backend::Laplace { n_quad },
        ..exact_drpa_config(1, None)
    }
}

/// `cfg` on the static-eigenbasis route.
fn eigenbasis(cfg: &PdepRpaConfig) -> PdepRpaConfig {
    PdepRpaConfig {
        need_eigenvalues_freq: true,
        ..cfg.clone()
    }
}

#[test]
fn closed_shell_laplace_runs_without_an_eigensolve() {
    let sys = system(WATER, 1);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    let exact = run_pdep_rpa_energy_on(&dfbs, &rhf, &exact_drpa_config(1, None)).unwrap();
    let cfg = laplace(3);
    let direct = run_pdep_rpa_energy_on(&dfbs, &rhf, &cfg).unwrap();
    assert_eq!(direct.route, RpaEnergyRoute::AuxBasisLogDet);
    let modes = run_pdep_rpa_on(&dfbs, &rhf, &eigenbasis(&cfg)).unwrap();
    assert_eq!(modes.route, RpaEnergyRoute::StaticEigenbasis);
    let same = (direct.e_rpa - modes.e_rpa).abs();
    let kernel = (direct.e_rpa - exact.e_rpa).abs();
    assert!(same < 1e-10, "log-det against eigenbasis: {same:.2e}");
    assert!(
        kernel > 1e-7,
        "three nodes must be visible here: {kernel:.2e}"
    );
    // Seven nodes are closer than three.
    let seven = run_pdep_rpa_energy_on(&dfbs, &rhf, &laplace(7)).unwrap();
    assert!((seven.e_rpa - exact.e_rpa).abs() < kernel);
}

#[test]
fn open_shell_laplace_runs_without_an_eigensolve() {
    let sys = system(OH, 2);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let uhf = sys.solve_uhf(&RhfConfig::default()).unwrap();
    // Enough frequencies that some lie where one spin's nodes still hold and
    // the other's do not: both must take the exact denominator there.
    let mut cfg = laplace(3);
    cfg.quadrature.n_points = 60;
    let fit = RiFit::Coulomb;
    let direct = run_u_pdep_rpa_energy_on(&dfbs, &uhf, &cfg, &fit).unwrap();
    assert_eq!(direct.route, RpaEnergyRoute::AuxBasisLogDet);
    let modes = run_u_pdep_rpa_fitted_on(&dfbs, &uhf, &eigenbasis(&cfg), &fit).unwrap();
    let exact = run_u_pdep_rpa_energy_on(&dfbs, &uhf, &exact_drpa_config(1, None), &fit).unwrap();
    assert!((direct.e_rpa - modes.e_rpa).abs() < 1e-10);
    assert!((direct.e_rpa - exact.e_rpa).abs() > 1e-7);
}

/// `storage = "disk"` sends the closed shell through the stored loop.
#[test]
fn the_stored_loop_takes_the_laplace_denominator() {
    let sys = system(WATER, 1);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    let cfg = laplace(3);
    let core = run_pdep_rpa_energy_on(&dfbs, &rhf, &cfg).unwrap();
    // Process-wide, and harmless to the other tests: every tier gives the same
    // energies.
    set_storage_policy(Some(StoragePolicy::Disk));
    let stored = run_pdep_rpa_energy_on(&dfbs, &rhf, &cfg).unwrap();
    set_storage_policy(None);
    assert!((core.e_rpa - stored.e_rpa).abs() < 1e-11);
}

#[test]
fn the_plasmon_formula_is_the_frequency_integral() {
    let grid = |mut c: PdepRpaConfig| {
        c.quadrature.n_points = 60;
        c
    };
    let sys = system(WATER, 1);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    let cfg = grid(exact_drpa_config(1, None));
    let integral = run_pdep_rpa_energy_on(&dfbs, &rhf, &cfg).unwrap().e_rpa;
    let plasmon = plasmon_rpa_on(&dfbs, &rhf, 1, None).unwrap();
    assert_eq!(plasmon.n_excitations, 4 * 19);
    assert!(
        (plasmon.e_rpa - integral).abs() < 1e-9,
        "{} vs {integral}",
        plasmon.e_rpa
    );

    let sys = system(OH, 2);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let cfg = grid(exact_drpa_config(1, None));
    for scf in [
        sys.solve_uhf(&RhfConfig::default()).unwrap(),
        sys.solve_rohf(&RhfConfig::default()).unwrap(),
    ] {
        let integral = run_u_pdep_rpa_energy_on(&dfbs, &scf, &cfg, &RiFit::Coulomb).unwrap();
        let plasmon = plasmon_rpa_on(&dfbs, &scf, 1, None).unwrap();
        assert!((plasmon.e_rpa - integral.e_rpa).abs() < 1e-9);
        assert_eq!(plasmon.e_singles, integral.e_singles);
    }
}

/// The dense problem is refused over the budget, before and after the SCF.
#[test]
fn the_plasmon_formula_refuses_a_small_budget() {
    let sys = system(WATER, 1);
    let dfbs = sys.prepare_aux(&aux()).unwrap();
    let tiny = Some(50_000);
    let sizes = (24, dfbs.basis().nbasis());
    assert!(plasmon_preflight(sys.mol(), false, sizes, 1, tiny).is_err());
    assert!(plasmon_preflight(sys.mol(), false, sizes, 1, None).is_ok());
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    assert!(plasmon_rpa_on(&dfbs, &rhf, 1, tiny).is_err());
}
