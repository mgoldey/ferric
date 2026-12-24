//! The f_xc response of an unrestricted run is in its memory plan. One test:
//! the pool and the storage policy are process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};
use ferric_tensors::store::{set_storage_policy, StoragePolicy};

/// Open-shell PBE0 on NH2, dense TDA: every pool in which the run fits with
/// `B(P|ab)` on disk also takes it under `auto`, with the same energies.
/// Catches: `B(P|ab)` given room the f_xc kernel then cannot get, which
/// stopped a run that the disk tier would have finished.
#[test]
fn every_pool_the_disk_tier_fits_runs_under_auto() {
    let mol =
        Molecule::parse_xyz("3\n\nN 0 0 0.14\nH 0 0.80 -0.49\nH 0 -0.80 -0.49\n", 0, 2).unwrap();
    let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
    let (obs, dfbs) = (prep("cc-pvdz"), prep("cc-pvdz-ri"));
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let ks = RhfConfig::default()
        .with_xc("PBE0")
        .with_density_conv(1e-8)
        .with_max_iter(200);
    let ctx = ParallelContext::default();
    let uks = ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &ks).unwrap();
    assert!(uks.converged);

    // Coarse: the f_xc arrays must not dwarf B(P|ab).
    let grid = ferric_dft::grid::AtomicGridConfig {
        n_radial: 30,
        n_angular: 110,
        ..Default::default()
    };
    let run = |policy: StoragePolicy, capacity: usize| {
        let pool = MemoryPool::with_capacity_bytes(capacity);
        install_global(pool.clone());
        set_storage_policy(Some(policy));
        let cfg = TddftConfig {
            n_roots: 2,
            method: TddftMethod::Tda,
            solver: TddftSolver::Dense,
            memory_budget_bytes: Some(capacity),
            xc: Some("PBE0".to_string()),
            grid: Some(grid.clone()),
            ..Default::default()
        };
        let r = run_tddft(&mol, &obs, &dfbs, &uks, &cfg);
        set_storage_policy(None);
        clear_global();
        r.map(|r| (r.excitation_energies, pool.peak_bytes()))
    };
    let (want, _) = run(StoragePolicy::Memory, 4 << 30).unwrap();
    // The least pool of either placement, to 64 kB.
    let least = |policy: StoragePolicy| {
        let (mut low, mut high) = (0usize, 64usize << 20);
        while high - low > 64 << 10 {
            let mid = (low + high) / 2;
            match run(policy, mid) {
                Ok(_) => high = mid,
                Err(_) => low = mid,
            }
        }
        high
    };
    let (disk, memory) = (least(StoragePolicy::Disk), least(StoragePolicy::Memory));
    eprintln!("least pool: {disk} B on disk, {memory} B in memory");
    assert!(
        disk + (256 << 10) < memory,
        "the disk tier needs as much memory as the in-core one: {disk}, {memory}"
    );
    for k in 0..=12 {
        let capacity = disk + (memory - disk) * k / 12;
        let (got, peak) = run(StoragePolicy::Auto, capacity)
            .unwrap_or_else(|e| panic!("{capacity} B of {disk}..{memory}: {e}"));
        assert!(peak <= capacity);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-9, "{capacity} B: {g} vs {w}");
        }
    }
}
