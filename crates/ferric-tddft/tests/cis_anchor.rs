//! TDA on an HF reference is CIS: `run_tddft` against ferric-gw's
//! `bse::run_cis_tda`, which builds its RI tensor and its matrix with its own
//! code. No external reference and no XC grid are involved, so a failure is in
//! the `(ia)` assembly (indexing, the `2J − K` convention, the RI contraction).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::bse::run_cis_tda;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

const WATER: &str =
    "3\nwater\nO 0.0000 0.0000 0.1173\nH 0.0000 0.7572 -0.4692\nH 0.0000 -0.7572 -0.4692\n";

/// The two contract differently built RI tensors, so they agree to rounding and
/// not to the bit.
const TOL_HA: f64 = 1e-8;

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn tda_of_an_hf_reference_is_cis() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    for name in ["sto-3g", "cc-pvdz"] {
        let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let scf_cfg = RhfConfig::default().with_density_conv(1e-9);
        let ctx = ParallelContext::default();
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();
        assert!(rhf.converged, "{name}");
        let cis = run_cis_tda(&mol, &obs, &aux, op, &rhf, 0).unwrap();

        let n_roots = 6;
        for solver in [TddftSolver::Dense, TddftSolver::Davidson] {
            let cfg = TddftConfig {
                solver,
                ..TddftConfig::new(n_roots, TddftMethod::Tda)
            };
            let tda = run_tddft(&mol, &obs, &aux, &rhf, &cfg).unwrap();
            assert_eq!(tda.c_hf, 1.0);
            assert!(!tda.fxc_included);
            assert_eq!(tda.excitation_energies.len(), n_roots);
            let off = largest_difference(&tda.excitation_energies, &cis.omega);
            assert!(off < TOL_HA, "{name} {solver:?}: {off:e} Ha");
            // Built from the eigenvectors, so they see a wrong pairing of
            // vectors and values, too.
            let off = largest_difference(&tda.oscillator_strengths, &cis.oscillator_strength);
            assert!(
                off < 1e-5,
                "{name} {solver:?}: oscillator strengths {off:e}"
            );
        }

        // Negative control: without the Coulomb term (triplets) the bar is missed.
        let triplet = TddftConfig {
            spin: ferric_tddft::ResponseSpin::Triplet,
            solver: TddftSolver::Dense,
            ..TddftConfig::new(n_roots, TddftMethod::Tda)
        };
        let t = run_tddft(&mol, &obs, &aux, &rhf, &triplet).unwrap();
        assert!(largest_difference(&t.excitation_energies, &cis.omega) > 1e-3);
    }
}
