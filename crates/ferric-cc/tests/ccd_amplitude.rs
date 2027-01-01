//! Anchors for amplitude-threshold CCD. Equations proved in
//! book/src/16-coupled-cluster/13-local-ccd.md; the canonical reference is
//! ferric_cc::ccd::ccd, which shares only the RI integrals.
use ferric_cc::ccd::ccd;
use ferric_cc::ccd_amplitude::{amplitude_ccd, amplitude_ccd_direct_on, AmplitudeCcdConfig};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::lmp2_direct::DirectConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;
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

fn direct(su: &Setup, cfg: &AmplitudeCcdConfig, dcfg: &DirectConfig) -> f64 {
    let sys = PreparedSystem::new(su.mol.clone(), &su.obs_bs).unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let aux = sys.prepare_aux(&aux_bs).unwrap();
    amplitude_ccd_direct_on(&aux, &su.rhf, cfg, dcfg)
        .unwrap()
        .e_corr
}

/// With every locality map at its no-op limit (`DirectConfig::default`) the
/// pair fits are the global RI, so the two routes share an energy. Ethane, so
/// that both routes at both thresholds fit a CI test shard's time limit.
#[test]
fn the_direct_route_without_maps_is_the_in_core_one() {
    let su = setup("alkane_2.xyz", "6-31g");
    let mut energies = Vec::new();
    for eps in [0.0, 1e-3] {
        let cfg = AmplitudeCcdConfig {
            eps,
            frozen_core: 2,
            rtol: 1e-10,
            ..Default::default()
        };
        let (got, want) = (
            direct(&su, &cfg, &DirectConfig::default()),
            local(&su, &cfg),
        );
        assert!(
            (got - want).abs() < 1e-7,
            "eps {eps:e}: {got:.10} vs {want:.10}"
        );
        energies.push(want);
    }
    // the truncated case truncates
    assert!((energies[0] - energies[1]).abs() > 1e-5, "{energies:?}");
}

/// The production maps are a second approximation; printed for the record and
/// bounded loosely.
#[test]
fn the_production_maps_change_the_energy_little() {
    let su = setup("alkane_3.xyz", "6-31g");
    let cfg = AmplitudeCcdConfig {
        eps: 1e-4,
        frozen_core: 3,
        ..Default::default()
    };
    let (got, want) = (
        direct(&su, &cfg, &DirectConfig::production()),
        local(&su, &cfg),
    );
    println!("direct - in-core at eps 1e-4: {:.2e} Ha", got - want);
    assert!((got - want).abs() < 1e-3, "{got:.10} vs {want:.10}");
}

/// At ε = 0 the pattern holds every amplitude, so both routes know the size
/// of the iteration from the shapes: a budget that holds the integrals and
/// not the iteration is refused before the localization and any pair block.
#[test]
fn a_full_pattern_over_budget_is_refused_before_the_localization() {
    let su = setup("water.xyz", "6-31g");
    let cfg = |memory_budget_bytes| AmplitudeCcdConfig {
        eps: 0.0,
        memory_budget_bytes,
        ..Default::default()
    };
    let (in_core, direct_run) = (
        |b| {
            let op = Operator::coulomb();
            let cfg = cfg(b);
            amplitude_ccd(&su.mol, &su.obs, &su.obs_bs, &su.dfbs, op, &su.rhf, &cfg)
                .map(|r| r.e_corr)
        },
        |b| {
            let sys = PreparedSystem::new(su.mol.clone(), &su.obs_bs).unwrap();
            let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
            let aux = sys.prepare_aux(&aux_bs).unwrap();
            amplitude_ccd_direct_on(&aux, &su.rhf, &cfg(b), &DirectConfig::default())
                .map(|r| r.e_corr)
        },
    );
    type Run<'a> = &'a dyn Fn(Option<usize>) -> Result<f64, FerricError>;
    // 300 kB holds the RI factor and metric in core; 100 kB the pair blocks
    for (run, budget) in [(&in_core as Run, 300_000), (&direct_run as Run, 100_000)] {
        let msg = match run(Some(budget)) {
            Err(e @ FerricError::MemoryExhausted(_)) => e.to_string(),
            other => panic!("expected a memory refusal, got {other:?}"),
        };
        assert!(
            msg.contains("amplitude CCD local:") && msg.contains("refused before the localization"),
            "{msg}"
        );
        let (roomy, unset) = (run(Some(1 << 30)).unwrap(), run(None).unwrap());
        assert!((roomy - unset).abs() < 1e-12, "{roomy} vs {unset}");
    }
}

/// The direct iteration reads the fitted factors from scratch disk when
/// `storage` puts them there, with the energy of the factors in memory.
#[test]
fn factors_on_disk_give_the_direct_energy() {
    use ferric_mp2::local_memory::with_storage_policy;
    use ferric_tensors::store::StoragePolicy;
    let su = setup("water.xyz", "6-31g");
    let cfg = AmplitudeCcdConfig {
        eps: 1e-3,
        frozen_core: 1,
        ..Default::default()
    };
    let run = |policy| {
        let sys = PreparedSystem::new(su.mol.clone(), &su.obs_bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let aux = sys.prepare_aux(&aux_bs).unwrap();
        with_storage_policy(policy, || {
            amplitude_ccd_direct_on(&aux, &su.rhf, &cfg, &DirectConfig::production()).unwrap()
        })
    };
    let (memory, disk) = (run(StoragePolicy::Memory), run(StoragePolicy::Disk));
    assert_eq!(memory.pp_factors, Some("memory"));
    assert_eq!(disk.pp_factors, Some("disk"));
    assert!((memory.e_corr - disk.e_corr).abs() < 1e-11);
}
