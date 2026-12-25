//! Exactness anchor of linear response on an embedded reference: an absent
//! external potential, an empty one and one of zero charges (point and
//! smeared) give the same reference SCF energy and the same roots and
//! oscillator strengths bit for bit, on an HF and a KS reference, TDA and
//! Casida. Water/6-31G, no reference file. The PySCF comparison is
//! `validation_tddft_embedded.rs`.
//!
//! Mutation check (applied and reverted, 2026-11-26): every point charge
//! shifted by 1e-12 e in `nuclear_with_external` fails the zero-charge case
//! at its reference SCF energy (the bits differ).

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge, SmearedCharge};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};

#[test]
fn empty_and_zero_charges_reproduce_the_vacuum_roots_bit_for_bit() {
    let xyz = format!(
        "{}/../../testdata/molecules/water.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&xyz).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let grid = AtomicGridConfig {
        n_radial: 75,
        n_angular: 110,
        ..Default::default()
    };
    let zero = ExternalPotential {
        point_charges: vec![PointCharge {
            q: 0.0,
            x: 0.0,
            y: 0.0,
            z: 5.0,
        }],
        smeared_charges: vec![SmearedCharge {
            q: 0.0,
            x: 3.0,
            y: 0.0,
            z: 0.0,
            width: 1.0,
        }],
        field: None,
    };
    for xc in [None, Some("PBE")] {
        let solve = |ext: Option<ExternalPotential>| {
            let mut cfg = RhfConfig::default()
                .with_dft_grid(grid.clone())
                .with_df_j_aux(
                    ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
                )
                .with_df_k_aux(
                    ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
                )
                .with_density_conv(1e-8)
                .with_external_potential(ext);
            cfg.xc = xc.map(str::to_string);
            cfg = cfg.with_ks_fits();
            let scf =
                solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
            assert!(scf.converged);
            scf
        };
        let vacuum = solve(None);
        for (what, ext) in [
            ("empty", ExternalPotential::default()),
            ("zero charges", zero.clone()),
        ] {
            let scf = solve(Some(ext));
            assert_eq!(
                scf.energy.to_bits(),
                vacuum.energy.to_bits(),
                "{xc:?} {what}: E_SCF"
            );
            for method in [TddftMethod::Tda, TddftMethod::Casida] {
                let cfg = TddftConfig {
                    n_roots: 5,
                    method,
                    grid: Some(grid.clone()),
                    xc: xc.map(str::to_string),
                    solver: TddftSolver::Dense,
                    ..Default::default()
                };
                let a = run_tddft(&mol, &obs, &dfbs, &vacuum, &cfg).unwrap();
                let b = run_tddft(&mol, &obs, &dfbs, &scf, &cfg).unwrap();
                assert_eq!(
                    a.excitation_energies, b.excitation_energies,
                    "{xc:?} {what} {method:?}: roots"
                );
                assert_eq!(
                    a.oscillator_strengths, b.oscillator_strengths,
                    "{xc:?} {what} {method:?}: oscillator strengths"
                );
            }
        }
    }
}
