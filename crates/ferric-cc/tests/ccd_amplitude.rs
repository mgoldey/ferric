//! Anchors for amplitude-threshold CCD. Equations proved in
//! book/src/16-coupled-cluster/13-local-ccd.md; the canonical reference is
//! ferric_cc::ccd::ccd, which shares only the RI integrals.
use ferric_cc::ccd::ccd;
use ferric_cc::ccd_amplitude::{amplitude_ccd, AmplitudeCcdConfig};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::scan::{assert_smooth, water_dimer};

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: basis::BasisSet,
    dfbs: PreparedBasis,
    rhf: ferric_scf::result::ScfResult,
}

fn setup(xyz: &str, obs_name: &str) -> Setup {
    let path = format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    );
    setup_mol(Molecule::load_xyz(&path).unwrap(), obs_name)
}

fn setup_mol(mol: Molecule, obs_name: &str) -> Setup {
    let obs_bs = basis::bundled(obs_name).unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-11),
    )
    .unwrap();
    Setup {
        mol,
        obs,
        obs_bs,
        dfbs,
        rhf,
    }
}

fn canonical(su: &Setup, frozen_core: usize) -> f64 {
    let cfg = CcConfig {
        frozen_core,
        energy_conv: 1e-11,
        max_iter: 200,
        ..Default::default()
    };
    ccd(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &cfg,
    )
    .unwrap()
    .correlation_energy
}

fn local(su: &Setup, cfg: &AmplitudeCcdConfig) -> f64 {
    let op = Operator::coulomb();
    amplitude_ccd(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, cfg)
        .unwrap()
        .e_corr
}

#[test]
fn at_zero_threshold_it_is_canonical_ccd() {
    for (xyz, obs_name) in [("water.xyz", "6-31g"), ("methane.xyz", "6-31g")] {
        let su = setup(xyz, obs_name);
        let cfg = AmplitudeCcdConfig {
            eps: 0.0,
            rtol: 1e-10,
            ..Default::default()
        };
        let (got, want) = (local(&su, &cfg), canonical(&su, 0));
        assert!((got - want).abs() < 1e-9, "{xyz}: {got:.12} vs {want:.12}");
    }
}

/// PySCF DF-CCSD with singles held at zero, on ferric's basis data
/// (scripts/validation/gen_local_ccd_refs.py).
#[test]
fn at_zero_threshold_it_matches_pyscf() {
    let su = setup("water.xyz", "cc-pvdz");
    let cfg = AmplitudeCcdConfig {
        eps: 0.0,
        rtol: 1e-10,
        ..Default::default()
    };
    let got = local(&su, &cfg);
    assert!((got - -0.212_771_578_6).abs() < 1e-8, "{got:.12}");
}

/// The truncated energy against scripts/local_ccd_proto.py, which builds the
/// same masked equations from the dense compound matrices in Python.
#[test]
fn the_truncated_energy_is_the_prototype_s() {
    let su = setup("alkane_4.xyz", "6-31g");
    for (eps, want) in [(1e-3, -0.414_465_551_9), (3e-4, -0.421_623_496_9)] {
        let cfg = AmplitudeCcdConfig {
            eps,
            switch_ratio: 1.0,
            fock_screen: None,
            frozen_core: 4,
            ..Default::default()
        };
        let got = local(&su, &cfg);
        assert!(
            (got - want).abs() < 1e-7,
            "eps {eps:e}: {got:.10} vs {want:.10}"
        );
    }
}

#[test]
fn the_energy_does_not_step_along_a_scan() {
    let points: Vec<Setup> = water_dimer(21, 0.002)
        .into_iter()
        .map(|m| setup_mol(m, "6-31g"))
        .collect();
    let along = |switch_ratio: f64| -> Vec<f64> {
        let cfg = AmplitudeCcdConfig {
            eps: 1e-3,
            switch_ratio,
            rtol: 1e-10,
            ..Default::default()
        };
        points.iter().map(|su| local(su, &cfg)).collect()
    };
    let (smooth, sharp) = (along(SWITCH_RATIO_DEFAULT), along(1.0));
    assert_smooth("local CCD", &smooth, &sharp, 1e-9);
}
