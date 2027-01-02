//! Anchors for linearized CCSD, canonical and amplitude-threshold. Equations proved in
//! book/src/16-coupled-cluster/14-local-ccsd.md; the references are PySCF
//! (scripts/validation/gen_local_ccsd_refs.py) and the dense prototype
//! (scripts/local_ccsd_proto.py).
use ferric_cc::ccd_amplitude::{AmplitudeCcdConfig, AmplitudeCcdResult};
use ferric_cc::ccsd_closed_shell::{lccsd_closed_shell_on, LadderRoute};
use ferric_cc::lccsd_amplitude::{amplitude_lccsd_direct_on, amplitude_lccsd_on};
use ferric_cc::{CcConfig, CcResult, CcsdLadder};
use ferric_core::basis;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::lmp2_direct::DirectConfig;
use ferric_mp2::local_memory::with_storage_policy;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;
use ferric_tensors::store::StoragePolicy;
use ferric_testkit::scan::{assert_smooth, water_dimer};

struct Setup {
    sys: PreparedSystem,
    rhf: ScfResult,
}

fn setup(xyz: &str, obs_name: &str) -> Setup {
    let root = env!("CARGO_MANIFEST_DIR");
    let path = format!("{root}/../../testdata/molecules/{xyz}");
    setup_mol(Molecule::load_xyz(&path).unwrap(), obs_name)
}

fn setup_mol(mol: Molecule, obs_name: &str) -> Setup {
    let sys = PreparedSystem::new(mol, &basis::bundled(obs_name).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(sys.op(), sys.basis()).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        sys.op(),
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-11),
    )
    .unwrap();
    Setup { sys, rhf }
}

/// In core, or integral-direct under `maps`.
fn run(
    su: &Setup,
    cfg: &AmplitudeCcdConfig,
    maps: Option<&DirectConfig>,
) -> Result<AmplitudeCcdResult, FerricError> {
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let aux = su.sys.prepare_aux(&aux_bs).unwrap();
    match maps {
        None => amplitude_lccsd_on(&aux, &su.rhf, cfg),
        Some(maps) => amplitude_lccsd_direct_on(&aux, &su.rhf, cfg, maps),
    }
}

/// PySCF 2.13.1, the linear part of its DF-CCSD residual solved on ferric's
/// basis data, all electrons, cc-pVDZ with cc-pVDZ-RI. Psi4's cepa(0) on
/// conventional integrals agrees with the prototype on those.
const PYSCF: [(&str, f64); 2] = [
    ("water.xyz", -0.216_795_676_591_854_56),
    ("methane.xyz", -0.192_350_248_443_907_33),
];

fn canonical(su: &Setup, cfg: &CcConfig) -> CcResult {
    let aux = su.sys.prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap());
    lccsd_closed_shell_on(&aux.unwrap(), &su.rhf, cfg).unwrap()
}

#[test]
fn canonical_lccsd_matches_pyscf_on_both_ladder_routes() {
    for (xyz, want) in PYSCF {
        let su = setup(xyz, "cc-pvdz");
        for ladder in [CcsdLadder::Dense, CcsdLadder::Ri] {
            let cfg = CcConfig {
                energy_conv: 1e-11,
                ladder,
                ..Default::default()
            };
            let got = canonical(&su, &cfg);
            let e = got.correlation_energy;
            assert!((e - want).abs() < 1e-8, "{xyz}: {e:.12} vs {want:.12}");
            let dense = got.ladder_route == Some(LadderRoute::Dense);
            assert_eq!(dense, ladder == CcsdLadder::Dense);
            let norm = got.t1.unwrap().iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(norm > 1e-3, "{norm}");
        }
    }
}

/// Two solvers of the same equations, in canonical and in localized orbitals,
/// with a frozen core.
#[test]
fn the_local_energy_at_zero_threshold_is_the_canonical_one() {
    let su = setup("alkane_2.xyz", "6-31g");
    let full = CcConfig {
        energy_conv: 1e-11,
        frozen_core: 2,
        ..Default::default()
    };
    let cfg = AmplitudeCcdConfig {
        eps: 0.0,
        rtol: 1e-10,
        frozen_core: 2,
        ..Default::default()
    };
    let (e, want) = (
        run(&su, &cfg, None).unwrap().e_corr,
        canonical(&su, &full).correlation_energy,
    );
    assert!((e - want).abs() < 1e-8, "{e:.12} vs {want:.12}");
}

#[test]
fn at_zero_threshold_it_matches_pyscf() {
    for (xyz, want) in PYSCF {
        let su = setup(xyz, "cc-pvdz");
        let cfg = AmplitudeCcdConfig {
            eps: 0.0,
            rtol: 1e-10,
            ..Default::default()
        };
        let got = run(&su, &cfg, None).unwrap();
        let (e, n) = (got.e_corr, got.singles.unwrap());
        assert!((e - want).abs() < 1e-8, "{xyz}: {e:.12} vs {want:.12}");
        assert!(n.norm > 1e-3, "{n:?}");
    }
}

/// The truncated energy against scripts/local_ccsd_proto.py, which builds the
/// same masked equations from the dense compound matrices in Python.
#[test]
fn the_truncated_energy_is_the_prototype_s() {
    let su = setup("alkane_4.xyz", "6-31g");
    for (eps, want, kept) in [
        (1e-3, -0.422_233_527_895, 373),
        (3e-4, -0.429_850_727_885, 479),
    ] {
        let cfg = AmplitudeCcdConfig {
            eps,
            switch_ratio: 1.0,
            fock_screen: None,
            frozen_core: 4,
            ..Default::default()
        };
        let got = run(&su, &cfg, None).unwrap();
        let e = got.e_corr;
        assert!(
            (e - want).abs() < 1e-7,
            "eps {eps:e}: {e:.10} vs {want:.10}"
        );
        assert_eq!(got.singles.unwrap().kept, kept);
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
        let energy = |su| run(su, &cfg, None).unwrap().e_corr;
        points.iter().map(energy).collect()
    };
    let (smooth, sharp) = (along(SWITCH_RATIO_DEFAULT), along(1.0));
    assert_smooth("local LCCSD", &smooth, &sharp, 1e-9);
}

/// With every locality map at its no-op limit (`DirectConfig::default`) the
/// pair fits are the global RI, so the two routes share an energy.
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
        let maps = DirectConfig::default();
        let (got, want) = (
            run(&su, &cfg, Some(&maps)).unwrap(),
            run(&su, &cfg, None).unwrap(),
        );
        let (e, norm) = (got.e_corr - want.e_corr, got.singles.unwrap().norm);
        assert!(e.abs() < 1e-8, "eps {eps:e}: {e:.1e} Ha apart");
        assert!((norm - want.singles.unwrap().norm).abs() < 1e-7);
        energies.push(want.e_corr);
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
    let maps = DirectConfig::production();
    let d = run(&su, &cfg, Some(&maps)).unwrap().e_corr - run(&su, &cfg, None).unwrap().e_corr;
    println!("direct - in-core at eps 1e-4: {d:.2e} Ha");
    assert!(d.abs() < 1e-5, "{d:.2e}");
}

/// At ε = 0 the size of the iteration follows from the shapes, so a budget that
/// does not hold it is refused before the localization and any pair block.
#[test]
fn a_full_pattern_over_budget_is_refused_before_the_localization() {
    let su = setup("water.xyz", "6-31g");
    let maps = DirectConfig::default();
    for (maps, budget) in [(None, 300_000), (Some(&maps), 100_000)] {
        let of = |memory_budget_bytes| {
            let cfg = AmplitudeCcdConfig {
                eps: 0.0,
                memory_budget_bytes,
                ..Default::default()
            };
            run(&su, &cfg, maps).map(|r| r.e_corr)
        };
        let msg = match of(Some(budget)) {
            Err(e @ FerricError::MemoryExhausted(_)) => e.to_string(),
            other => panic!("expected a memory refusal, got {other:?}"),
        };
        assert!(
            msg.contains("amplitude LCCSD") && msg.contains("refused before the localization"),
            "{msg}"
        );
        let (roomy, unset) = (of(Some(1 << 30)).unwrap(), of(None).unwrap());
        assert!((roomy - unset).abs() < 1e-12, "{roomy} vs {unset}");
    }
}

/// The factors that the ladder and the singles read are on scratch disk when
/// `storage` puts them there, with the energy of the factors in memory.
#[test]
fn factors_on_disk_give_the_direct_energy() {
    let su = setup("water.xyz", "6-31g");
    let cfg = AmplitudeCcdConfig {
        eps: 1e-3,
        frozen_core: 1,
        ..Default::default()
    };
    let maps = DirectConfig::production();
    let of = |policy| with_storage_policy(policy, || run(&su, &cfg, Some(&maps)).unwrap());
    let (memory, disk) = (of(StoragePolicy::Memory), of(StoragePolicy::Disk));
    assert_eq!(memory.pp_factors, Some("memory"));
    assert_eq!(disk.pp_factors, Some("disk"));
    assert_eq!(memory.e_corr.to_bits(), disk.e_corr.to_bits());
}
