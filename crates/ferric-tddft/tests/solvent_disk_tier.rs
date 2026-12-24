//! A solvent response whose `B(P|ab)` does not fit in memory runs from scratch
//! disk, like a vacuum one. One test: the pool and the storage policy are
//! process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_pcm::PcmConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftPcm, TddftResult, TddftSolver};
use ferric_tensors::store::{StoragePolicy, Tier};
use ferric_testkit::tiers::{placed_under, policy_lock};

/// Water and its cation (cc-pVQZ, so that `B(P|ab)` is most of the run) in the
/// solvent water, dense CIS, in pools shrunk step by step from just below the
/// planned peak of the in-memory run (which `storage = "memory"` refuses there)
/// until the default puts `B(P|ab)` on disk. Every step runs, within its pool,
/// and returns the bits of the in-memory run.
///
/// Dense, because the exchange sums of the Davidson products are grouped by the
/// free memory, which moves the last bits. Catches: a check of the plan between
/// the declaration of the solvent's arrays and the placement of `B(P|ab)`,
/// which refused the first step of both molecules.
#[test]
fn a_solvent_response_that_does_not_fit_in_memory_runs_from_disk() {
    let _g = policy_lock();
    let ctx = ParallelContext::default();
    let pcm = PcmConfig::for_solvent("water").unwrap();
    for (charge, mult) in [(0, 1), (1, 2)] {
        let mol =
            Molecule::load_xyz_with_charge("../../testdata/molecules/water.xyz", charge, mult)
                .unwrap();
        let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
        let (obs, dfbs) = (prep("cc-pvqz"), prep("cc-pvqz-ri"));
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let mut scf_cfg = RhfConfig::default().with_max_iter(200);
        scf_cfg.pcm = Some(pcm.clone());
        let scf = if mult == 1 {
            solve_rhf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &scf_cfg)
        } else {
            solve_uhf(&ctx, &mol, &obs, &bounds, &scf_cfg)
        }
        .unwrap();
        assert!(scf.converged);

        let cfg = TddftConfig {
            solver: TddftSolver::Dense,
            pcm: Some(TddftPcm::nonequilibrium(pcm.clone(), 1.776).unwrap()),
            memory_budget_bytes: Some(4 << 30),
            ..TddftConfig::new(2, TddftMethod::Tda)
        };
        let run = |policy: StoragePolicy, capacity: usize| {
            let pool = MemoryPool::with_capacity_bytes(capacity);
            install_global(pool.clone());
            let (r, placed) = placed_under(policy, || run_tddft(&mol, &obs, &dfbs, &scf, &cfg));
            clear_global();
            (r, placed, pool.peak_bytes())
        };
        let (want, placed, _) = run(StoragePolicy::Memory, 4 << 30);
        let want = want.unwrap();
        let held = want.memory.projected_peak_bytes;
        assert!(
            placed.is_empty(),
            "storage \"memory\" left memory: {placed:?}"
        );

        let bits = |r: &TddftResult| {
            let e = r.excitation_energies.iter();
            e.map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        let refused = run(StoragePolicy::Memory, held / 100 * 99).0;
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "multiplicity {mult}: 99% of {held} B hold the in-memory run"
        );
        let on_disk = (50..100).rev().step_by(3).find(|percent| {
            let pool = held / 100 * percent;
            let (got, placed, peak) = run(StoragePolicy::Auto, pool);
            let got = got.unwrap_or_else(|e| panic!("multiplicity {mult}, {percent}%: {e}"));
            assert!(peak <= pool, "multiplicity {mult}: {peak} B of {pool} B");
            assert_eq!(bits(&got), bits(&want), "multiplicity {mult}, {percent}%");
            placed
                .iter()
                .any(|s| s.what.contains("B(P|ab)") && s.tier == Tier::Disk)
        });
        eprintln!("multiplicity {mult}: {held} B in memory, on disk at {on_disk:?}%");
        assert!(on_disk.is_some(), "multiplicity {mult}: never on disk");
    }
}
