//! The closed-shell gradient of an SCF with maximum-overlap or smeared
//! occupations, against central differences of the energy.
//!
//! With whole occupations the gradient exists whatever orbitals are filled, so
//! such a run must not be refused for its settings; with fractional ones the
//! energy-weighted density of the lowest orbitals is wrong and the gradient is
//! refused. The bars are the differences measured 2026-12-23: 1e-7 Ha/Bohr or
//! less for whole occupations; an error of 1.2e-2 (energy) and 3e-3 (free
//! energy) for water at sigma 0.1 Ha.

use ferric_core::{basis, mol::Molecule, parallel::ParallelContext};
use ferric_integrals::{basis_bridge::PreparedBasis, operator::Operator};
use ferric_scf::gradient::{preflight_cosx_restricted, restricted_scf_gradient, rhf_gradient};
use ferric_scf::optimize::{optimize_geometry, OptimizeConfig};
use ferric_scf::options::Guess;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::Array2;

const BOHR: f64 = 0.529_177_210_903;

fn tight() -> RhfConfig {
    RhfConfig::default()
        .with_density_conv(1e-9)
        .with_energy_conv(1e-11)
        .with_max_iter(200)
}

fn smeared(sigma: f64) -> RhfConfig {
    let mut c = tight();
    c.smearing_sigma = Some(sigma);
    c
}

/// Water/STO-3G with its last hydrogen moved by `dz` Bohr.
fn water(dz: f64) -> Molecule {
    let z = -0.4692 + dz * BOHR;
    Molecule::parse_xyz(
        &format!("3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 {z:.14}\n"),
        0,
        1,
    )
    .unwrap()
}

/// CO with its oxygen moved by `dz` Bohr.
fn co(dz: f64) -> Molecule {
    let z = 1.13 + dz * BOHR;
    Molecule::parse_xyz(&format!("2\n\nC 0 0 0\nO 0 0 {z:.14}\n"), 0, 1).unwrap()
}

type Grad = Result<Array2<f64>, ferric_core::FerricError>;

/// The SCF of `mol`, its driver gradient, and the unchecked gradient formula.
fn run(mol: &Molecule, obs: &str, cfg: &RhfConfig) -> (ScfResult, Grad, Array2<f64>) {
    preflight_cosx_restricted(cfg).expect("nothing in the settings alone is refused");
    let bs = basis::bundled(obs).unwrap();
    let prep = PreparedBasis::new(mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let r = solve_rhf(&ParallelContext::default(), mol, &prep, op, &bounds, cfg).unwrap();
    assert!(r.converged);
    let checked = restricted_scf_gradient(mol, &prep, &bs, op, &bounds, cfg, &r);
    let raw = rhf_gradient(mol, &prep, op, &bounds, &r, None).unwrap();
    (r, checked, raw)
}

/// Fourth-order central difference of the energy along the last atom's z.
fn energy_slope(at: impl Fn(f64) -> Molecule, obs: &str, cfg: &RhfConfig) -> f64 {
    let h = 1e-3;
    let e = |k: f64| run(&at(k * h), obs, cfg).0.energy;
    (8.0 * (e(1.0) - e(-1.0)) - (e(2.0) - e(-2.0))) / (12.0 * h)
}

/// The ground state under maximum overlap, a state 6 Ha above it that maximum
/// overlap holds with an occupied orbital above a virtual one, and smearing
/// far below the gap.
#[test]
fn whole_occupations_have_the_energy_gradient() {
    let held = tight().with_guess(Guess::Core).with_mom_after_iter(1);
    let cases: [(&str, fn(f64) -> Molecule, &str, RhfConfig); 3] = [
        (
            "water, MOM",
            water,
            "sto-3g",
            tight().with_mom_after_iter(5),
        ),
        ("CO, held state", co, "6-31g", held),
        ("water, smeared", water, "sto-3g", smeared(0.02)),
    ];
    for (what, at, obs, cfg) in cases {
        let (r, g, _) = run(&at(0.0), obs, &cfg);
        let g = g.unwrap_or_else(|e| panic!("{what}: {e}"));
        let got = g[[g.nrows() - 1, 2]];
        let want = energy_slope(at, obs, &cfg);
        println!(
            "{what}: E {:.8}, dE/dz {got:.9} against {want:.9}",
            r.energy
        );
        assert!(
            (got - want).abs() < 1e-6,
            "{what}: {got:.9} against {want:.9}"
        );
    }
}

/// Fractional occupations: the formula misses the slope of the energy, so the
/// gradient is refused, by the optimizer too.
#[test]
fn fractional_occupations_are_refused() {
    let cfg = smeared(0.1);
    let (_, g, raw) = run(&water(0.0), "sto-3g", &cfg);
    let miss = raw[[2, 2]] - energy_slope(water, "sto-3g", &cfg);
    println!("the formula misses the energy slope by {miss:.2e}");
    assert!(miss.abs() > 5e-3, "nothing to refuse: {miss:.2e}");
    let refused = |e: String| assert!(e.contains("whole occupations"), "{e}");
    refused(g.map(|_| ()).unwrap_err().to_string());
    let opt = optimize_geometry(
        &ParallelContext::default(),
        &water(0.0),
        "sto-3g",
        Operator::coulomb(),
        &cfg,
        &OptimizeConfig::default(),
    );
    refused(opt.map(|_| ()).unwrap_err().to_string());
}
