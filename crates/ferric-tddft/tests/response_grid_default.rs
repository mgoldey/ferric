//! With no grid set, the f_xc kernel runs on the grid the reference SCF ran
//! on: the functional's default, or the grid the SCF was given. Both TDA
//! drivers (`run_tddft`, `ferric_gw::tddft::run_tda_dft`) are held to it.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_gw::tddft::{run_tda_dft, TdaDftConfig};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

const WATER: &str =
    "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";

/// The roots with no grid are bit for bit those on the expected grid, and
/// differ from those on another one (so the comparison sees the grid).
/// Catches a response default that is not the SCF's grid.
#[test]
fn an_unset_kernel_grid_is_the_reference_scfs() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let coarse = AtomicGridConfig::production_sized(40, 110);
    for (xc, set) in [
        ("r2SCAN", None),
        ("PBE", None),
        ("r2SCAN", Some(coarse.clone())),
    ] {
        let mut scf_cfg = RhfConfig::default().with_xc(xc).with_density_conv(1e-7);
        scf_cfg.dft_grid = set.clone();
        let scf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();
        assert!(scf.converged, "{xc}");
        let want = set.unwrap_or_else(|| AtomicGridConfig::for_functional(Some(xc)));
        let other = AtomicGridConfig::production_sized(50, 194);

        let roots = |grid: Option<AtomicGridConfig>| {
            let cfg = TddftConfig {
                xc: Some(xc.to_string()),
                grid,
                solver: TddftSolver::Dense,
                ..TddftConfig::new(3, TddftMethod::Tda)
            };
            run_tddft(&mol, &obs, &aux, &scf, &cfg).unwrap()
        };
        let unset = roots(None);
        assert_eq!(format!("{:?}", unset.grid), format!("{:?}", Some(&want)));
        let e = &unset.excitation_energies;
        assert_eq!(e, &roots(Some(want.clone())).excitation_energies, "{xc}");
        assert_ne!(e, &roots(Some(other.clone())).excitation_energies, "{xc}");

        let library = |grid: Option<AtomicGridConfig>| {
            let cfg = TdaDftConfig {
                grid,
                ..Default::default()
            };
            let r = run_tda_dft(&mol, &obs, &aux, op, &scf, Some(xc), &cfg).unwrap();
            r.omega
        };
        let omega = library(None);
        assert_eq!(omega, library(Some(want)), "{xc}");
        assert_ne!(omega, library(Some(other)), "{xc}");
    }
}
