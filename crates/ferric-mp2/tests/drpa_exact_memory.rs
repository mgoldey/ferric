//! Memory accounting of the EXACT (ε = 0) dRPA Riccati path.
//!
//! The ε = 0 solve is exact dRPA (anchored to the canonical plasmon formula
//! in `drpa_amplitude.rs`), and it is the memory ceiling of the solver: with a
//! full pattern the ring-product plan alone is `no` times the size of B (C12
//! thrashed, then was OOM-killed). Two things are pinned here:
//!
//! 1. `exact_drpa_peak_bytes(no, nv, diis)` — the closed form callers use to
//!    refuse an exact run BEFORE the SCF — equals the counted
//!    `ragged_bytes + riccati_solve_bytes` of a real ε = 0 assembly. A wrong
//!    closed form would let a too-large exact run through, or refuse one that
//!    fits.
//! 2. The solve's HARD pool charge is real: a pool smaller than the solve's
//!    own allocation refuses with this solve's label, and an ample pool
//!    admits and returns to a zero ledger.
//! 3. The least charge counts the level shifts of a smooth cutoff, is never above
//!    that of the solve with its ring plan, and is what the early check of an
//!    exact run asks for.
//! 4. A pool that does not hold the DIIS history sends it to scratch disk, and the
//!    energy has the same bits.
//!
//! Artifact hypothesis, stated before measuring: if the charge were not
//! wired (or charged some other plane), the tight pool below — sized from
//! `riccati_solve_bytes` itself, so it covers every upstream plane — would
//! admit the run, and the refusal-label assertion would fail.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::drpa_amplitude::{
    amplitude_drpa, amplitude_drpa_on_basis, exact_drpa_peak_bytes, exact_riccati_least_bytes,
    exact_riccati_work_bytes, ragged_bytes, riccati_least_bytes, riccati_solve_bytes,
    AmplitudeDrpaConfig, AmplitudeDrpaResult,
};
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct, build_vvhv, AmplitudeLmp2Config,
};
use ferric_mp2::local_memory::with_storage_policy;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{StoragePolicy, Tier};
use ferric_testkit::pool::pool_lock;

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: basis::BasisSet,
    dfbs: PreparedBasis,
    rhf: ferric_scf::result::ScfResult,
}

fn water_631g() -> Setup {
    system("water.xyz", "6-31g", "cc-pvdz-ri")
}

fn system(xyz: &str, obs: &str, aux: &str) -> Setup {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let obs_bs = basis::bundled(obs).unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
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

/// The ragged pair space the dRPA path assembles at `eps` (B = 2(ia|jb), no
/// pair gate), with `frozen_core` frozen.
fn ragged_at(
    su: &Setup,
    eps: f64,
    frozen_core: usize,
) -> (ferric_mp2::ragged::Ragged, usize, usize) {
    let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
    let lcfg = AmplitudeLmp2Config {
        eps,
        frozen_core,
        lambda_boys: 0.0, // the dRPA drivers' plain Boys
        ..Default::default()
    };
    let lb = assemble_basis(
        &su.mol,
        &su.obs,
        &su.dfbs,
        Operator::coulomb(),
        &su.rhf,
        &lcfg,
        &vvhv,
    )
    .unwrap();
    let (no, nv) = (lb.no, lb.nv);
    let (rg, _) = assemble_ragged_direct(
        &su.mol,
        &su.dfbs,
        Operator::coulomb(),
        &lb,
        eps,
        2.0,
        None,
        None,
    )
    .unwrap();
    (rg, no, nv)
}

/// Closed form == counted at ε = 0, for DIIS on and off and two frozen-core
/// settings (so `no` enters the plan term twice over). At a finite ε the
/// counted size must be strictly SMALLER — a closed form that ignored ε would
/// be a correct but useless upper bound, while one that UNDER-counted the
/// full pattern would show up as `counted > closed` here.
#[test]
fn exact_closed_form_equals_the_counted_assembly_and_solve() {
    let su = water_631g();
    for frozen_core in [0usize, 1] {
        let (rg, no, nv) = ragged_at(&su, 0.0, frozen_core);
        assert_eq!(
            rg.pairs.len(),
            no * (no + 1) / 2,
            "eps = 0 keeps every pair"
        );
        for diis in [None, Some(8)] {
            let counted = ragged_bytes(&rg) + riccati_solve_bytes(&rg, diis);
            let closed = exact_drpa_peak_bytes(no, nv, diis);
            assert_eq!(
                counted, closed,
                "fc={frozen_core} diis={diis:?}: counted {counted} vs closed form {closed}"
            );
            assert_eq!(
                riccati_least_bytes(&rg, diis),
                exact_riccati_least_bytes(no, nv, diis)
            );
        }
        let (rg_loose, _, _) = ragged_at(&su, 1e-2, frozen_core);
        let loose = ragged_bytes(&rg_loose) + riccati_solve_bytes(&rg_loose, Some(8));
        assert!(
            loose < exact_drpa_peak_bytes(no, nv, Some(8)),
            "a truncated pattern must cost less than the exact one ({loose})"
        );
    }
}

/// The ring plan dominates at ε = 0 and grows with `no` relative to B: the
/// reason the exact path, not the local one, hits the memory ceiling.
#[test]
fn exact_peak_grows_faster_than_the_amplitudes() {
    let b = |no: usize, nv: usize| 8 * no * no * nv * nv;
    let r_small = exact_drpa_peak_bytes(10, 50, Some(8)) as f64 / b(10, 50) as f64;
    let r_large = exact_drpa_peak_bytes(40, 200, Some(8)) as f64 / b(40, 200) as f64;
    assert!(
        r_large > r_small + 25.0,
        "peak/B must grow with no: {r_small:.1} -> {r_large:.1}"
    );
}

/// A run of the local dRPA on a localized basis made beforehand, so that a pool
/// installed later has the charges of the pair blocks and the solve alone.
struct OnBasis {
    su: Setup,
    lb: ferric_mp2::lmp2_amplitude::LocalizedBasis,
    cfg: AmplitudeDrpaConfig,
    rg: ferric_mp2::ragged::Ragged,
}

impl OnBasis {
    fn new(eps: f64) -> Self {
        let su = water_631g();
        let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
        let lcfg = AmplitudeLmp2Config {
            frozen_core: 1,
            lambda_boys: 0.0,
            ..Default::default()
        };
        let op = Operator::coulomb();
        let lb = assemble_basis(&su.mol, &su.obs, &su.dfbs, op, &su.rhf, &lcfg, &vvhv).unwrap();
        let (rg, _) =
            assemble_ragged_direct(&su.mol, &su.dfbs, op, &lb, eps, 2.0, None, None).unwrap();
        let cfg = AmplitudeDrpaConfig {
            eps,
            switch_ratio: 1.0,
            fock_screen: None,
            lambda_boys: 0.0,
            frozen_core: 1,
            diis: Some(8),
            eps_rtol_factor: Some(0.1),
            ..Default::default()
        };
        Self { su, lb, cfg, rg }
    }

    fn run(&self) -> Result<AmplitudeDrpaResult, FerricError> {
        let su = &self.su;
        let sys = (&su.mol, &su.obs, &su.dfbs);
        let op = Operator::coulomb();
        amplitude_drpa_on_basis(sys, op, &su.rhf, &self.cfg, &self.lb, false).map(|r| r.0)
    }

    /// [`Self::run`] under a pool of `bytes`, which must be empty again after it.
    fn within(&self, bytes: usize) -> Result<AmplitudeDrpaResult, FerricError> {
        install_global(MemoryPool::with_capacity_bytes(bytes));
        let r = self.run();
        assert_eq!(global().unwrap().outstanding_bytes(), 0, "a charge is left");
        clear_global();
        r
    }
}

/// The solve's charges: an ample pool holds the ring plan and the DIIS history; a
/// smaller one leaves the plan out, then puts the history on scratch disk, with the
/// same bits; one below `riccati_least_bytes` refuses with the solve's own label.
#[test]
fn the_riccati_solve_charges_the_pool() {
    let _g = pool_lock();
    clear_global();
    for eps in [0.0, 1e-3] {
        let sys = OnBasis::new(eps);
        let of = |policy| with_storage_policy(policy, || riccati_least_bytes(&sys.rg, Some(8)));
        let (least, in_memory) = (of(StoragePolicy::Auto), of(StoragePolicy::Memory));
        let solve = riccati_solve_bytes(&sys.rg, Some(8));
        assert!(least < in_memory && in_memory < solve);
        let free = sys.run().unwrap();
        for (bytes, tier) in [
            (64 * solve, Tier::Memory),
            (solve - 1, Tier::Memory),
            (in_memory, Tier::Memory),
            (in_memory - 1, Tier::Disk),
            (least, Tier::Disk),
        ] {
            let r = sys.within(bytes).unwrap();
            assert_eq!(r.diis_tier, Some(tier), "eps {eps:e}, {bytes} B");
            assert_eq!(r.e_corr.to_bits(), free.e_corr.to_bits());
            assert_eq!(r.iterations, free.iterations);
        }
        let msg = sys.within(least - 1).unwrap_err().to_string();
        assert!(msg.contains("dRPA Riccati solve"), "{msg}");
    }
}

/// `[memory] storage` decides where the DIIS history goes. A run that forbids the
/// disk is refused below what memory needs, and the message names the key.
#[test]
fn the_storage_key_places_the_diis_history() {
    let _g = pool_lock();
    clear_global();
    let sys = OnBasis::new(1e-3);
    let under = |policy, bytes| with_storage_policy(policy, || sys.within(bytes));
    let ample = 64 * riccati_solve_bytes(&sys.rg, Some(8));
    let memory = under(StoragePolicy::Memory, ample).unwrap();
    assert_eq!(memory.diis_tier, Some(Tier::Memory));
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let r = under(policy, ample).unwrap();
        assert_eq!(r.diis_tier, Some(Tier::Disk));
        assert_eq!(r.e_corr.to_bits(), memory.e_corr.to_bits());
    }
    let least = with_storage_policy(StoragePolicy::Memory, || {
        riccati_least_bytes(&sys.rg, Some(8))
    });
    let _ = under(StoragePolicy::Memory, least).unwrap();
    let msg = under(StoragePolicy::Memory, least - 1).unwrap_err();
    let msg = msg.to_string();
    assert!(msg.contains("[memory] storage = \"memory\""), "{msg}");
}

/// Where neither the budget nor the scratch disk holds the DIIS history, the run
/// goes on in memory with the same bits, counts it, and the record says so, whether
/// the pool or the caller's budget is short. The rest of the solve is still refused.
#[test]
fn a_full_scratch_disk_puts_the_diis_history_over_the_budget_and_says_so() {
    use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
    use ferric_tensors::store::scratch::with_free_bytes;
    let _g = pool_lock();
    clear_global();
    let mut sys = OnBasis::new(1e-3);
    let ample = 64 * riccati_solve_bytes(&sys.rg, Some(8));
    let bare = riccati_least_bytes(&sys.rg, None);
    let least = riccati_least_bytes(&sys.rg, Some(8));
    let in_memory = with_storage_policy(StoragePolicy::Memory, || {
        riccati_least_bytes(&sys.rg, Some(8))
    });
    let free = sys.run().unwrap();
    // The result, the record of going over and the peak, on a full disk.
    let run = |sys: &OnBasis, bytes: usize| {
        let pool = MemoryPool::with_capacity_bytes(bytes);
        install_global(pool.clone());
        let r = with_free_bytes(0, || sys.run());
        let said = snapshot().into_iter().find(|c| c.site == OVER_BUDGET_SITE);
        assert_eq!(pool.outstanding_bytes(), 0, "a charge is left");
        clear_global();
        (r, said.and_then(|c| c.fitted), pool.peak_bytes())
    };
    let check = |sys: &OnBasis, bytes: usize, over: bool| {
        let (r, said, peak) = run(sys, bytes);
        let r = r.unwrap();
        assert_eq!(r.diis_tier, Some(Tier::Memory));
        assert_eq!(r.e_corr.to_bits(), free.e_corr.to_bits());
        assert_eq!(said.is_some(), over, "{said:?}");
        if let Some(said) = said {
            assert!(said.contains("DIIS history"), "{said}");
            assert!(said.contains("has no room"), "{said}");
            assert!(peak >= in_memory, "the history is not counted");
        }
    };
    // `storage = "disk"` names a place that has no room: as `auto` there
    for policy in [StoragePolicy::Auto, StoragePolicy::Disk] {
        with_storage_policy(policy, || {
            check(&sys, ample, false);
            check(&sys, least, true);
        });
    }
    let (r, ..) = run(&sys, bare - 1);
    let msg = r.unwrap_err().to_string();
    assert!(msg.contains("dRPA Riccati solve"), "{msg}");
    // An ample pool, and a budget of the caller's that is short.
    sys.cfg.eri3_budget_bytes = Some(sys.rg.heap_bytes() + least);
    check(&sys, ample, true);
}

/// A scratch disk that has room when the solve begins and none when it writes: the
/// DIIS history moves to memory with the same bits, the result says so, and the
/// record too where the budget is short.
#[test]
fn a_disk_that_fails_during_the_solve_leaves_the_diis_history_in_memory() {
    use ferric_core::memory::choices::{snapshot, OVER_BUDGET_SITE};
    use ferric_tensors::store::scratch::with_room_for_writes;
    let _g = pool_lock();
    clear_global();
    let sys = OnBasis::new(1e-3);
    let ample = 64 * riccati_solve_bytes(&sys.rg, Some(8));
    let least = riccati_least_bytes(&sys.rg, Some(8));
    let free = sys.run().unwrap();
    for (bytes, short) in [(ample, false), (least, true)] {
        for room in [0, 100_000] {
            install_global(MemoryPool::with_capacity_bytes(bytes));
            let r = with_storage_policy(StoragePolicy::Disk, || {
                with_room_for_writes(room, || sys.run())
            });
            let said = snapshot().into_iter().find(|c| c.site == OVER_BUDGET_SITE);
            clear_global();
            let r = r.unwrap();
            assert_eq!(r.diis_tier, Some(Tier::Memory));
            assert_eq!(r.e_corr.to_bits(), free.e_corr.to_bits());
            assert_eq!(said.is_some(), short, "{said:?}");
            if let Some(why) = said.and_then(|c| c.fitted) {
                assert!(why.contains("the scratch disk failed"), "{why}");
            }
        }
    }
}

/// The bytes of one amplitude set: a block for both orders of a pair.
fn set_bytes(rg: &ferric_mp2::ragged::Ragged) -> usize {
    let blocks = rg.ordered_blocks(|pb| &pb.j_blk);
    let of = |b: &ndarray::Array2<f64>| 8 * b.len() + std::mem::size_of_val(b);
    blocks.iter().map(of).sum()
}

/// The solve counts the level shifts of a smooth cutoff, and its least charge is
/// the smaller of the solve with its ring plan and the one with B in its place.
/// In H2, with one pair, the two are nearly the same.
#[test]
fn the_least_charge_counts_the_shifts_and_takes_the_smaller_ring_factor() {
    use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
    use ferric_mp2::lmp2_amplitude::assemble_ragged_direct_aux;
    use ferric_mp2::ragged::RingPlan;
    let smooth = |su: &Setup, eps: f64| {
        let vvhv = build_vvhv(&su.mol, &su.obs, &su.obs_bs, &su.rhf).unwrap();
        let (op, cfg) = (Operator::coulomb(), AmplitudeLmp2Config::default());
        let lb = assemble_basis(&su.mol, &su.obs, &su.dfbs, op, &su.rhf, &cfg, &vvhv).unwrap();
        let cut = Cutoff {
            eps,
            ratio: SWITCH_RATIO_DEFAULT,
        };
        assemble_ragged_direct_aux(&su.mol, &su.dfbs, op, &lb, cut, 2.0, None, None, None, None)
            .unwrap()
            .0
    };
    let check = |mut rg: ferric_mp2::ragged::Ragged| {
        let planned = riccati_solve_bytes(&rg, None);
        let gathered = planned - RingPlan::bytes_for(&rg) + set_bytes(&rg);
        assert_eq!(riccati_least_bytes(&rg, None), planned.min(gathered));
        let shift = rg.shift_bytes();
        for pb in &mut rg.pairs {
            pb.denom.shift = Default::default();
        }
        assert_eq!(riccati_solve_bytes(&rg, None), planned - shift);
        shift
    };
    assert!(check(smooth(&water_631g(), 2e-3)) > 0);
    let h2 = system("h2.xyz", "cc-pvtz", "cc-pvtz-rifit");
    let shifts = [2e-2, 6e-3, 2e-3, 6e-4, 2e-4].map(|eps| check(smooth(&h2, eps)));
    assert!(shifts.iter().any(|&n| n > 0), "no element in the switch");
    // such a solve runs, and counts all it holds back in
    let cfg = AmplitudeDrpaConfig {
        eps: 2e-2,
        ..Default::default()
    };
    let run = || {
        amplitude_drpa(
            &h2.mol,
            &h2.obs,
            &h2.obs_bs,
            &h2.dfbs,
            Operator::coulomb(),
            &h2.rhf,
            &cfg,
        )
        .unwrap()
        .e_corr
    };
    let _g = pool_lock();
    clear_global();
    let free = run();
    install_global(MemoryPool::with_capacity_bytes(1 << 30));
    let pooled = run();
    assert_eq!(global().unwrap().outstanding_bytes(), 0);
    clear_global();
    assert_eq!(free.to_bits(), pooled.to_bits());
}

/// The early check of an exact run (eps = 0) asks for what the solve can do
/// without its ring plan: a budget too small for the plan is accepted, and the
/// run gives the same bits. The budget does not come from the check itself: it is
/// what the shared planes need plus the least of the solve.
#[test]
fn an_exact_run_below_the_ring_plan_is_accepted() {
    use ferric_core::memory::plan::MemoryPlan;
    use ferric_mp2::local_memory::{
        local_memory_minimum, LocalMemoryModel, LocalRoute, LocalShapes,
    };
    /// What stays allocated during the solve of the exact run: not the whitened
    /// factor of the default route, which is gone before it.
    struct NoSolve;
    impl LocalMemoryModel for NoSolve {
        fn route(&self) -> LocalRoute {
            LocalRoute::GlobalFactorDomainFits
        }
        fn eps(&self) -> f64 {
            0.0
        }
        fn reserve_minimum(&self, _: &LocalShapes, _: &mut MemoryPlan) -> String {
            "no solve".into()
        }
    }
    let su = water_631g();
    let eps0 = |budget: Option<usize>| AmplitudeDrpaConfig {
        eps: 0.0,
        eri3_budget_bytes: budget,
        ..Default::default()
    };
    let run = |budget: Option<usize>| {
        amplitude_drpa(
            &su.mol,
            &su.obs,
            &su.obs_bs,
            &su.dfbs,
            Operator::coulomb(),
            &su.rhf,
            &eps0(budget),
        )
    };
    let shapes = LocalShapes::of_reference(&su.mol, &su.rhf, su.dfbs.nbasis(), 0).unwrap();
    let least = exact_riccati_least_bytes(shapes.no, shapes.nv, None);
    let need = local_memory_minimum("test", &NoSolve, &shapes) + least;
    let plan_saved = exact_riccati_work_bytes(shapes.no, shapes.nv, None) - least;
    assert!(plan_saved > need / 10, "vacuous: {plan_saved} of {need}");
    let _g = pool_lock();
    clear_global();
    let reference = run(None).unwrap().e_corr;
    install_global(MemoryPool::with_capacity_bytes(need));
    let tight = run(Some(need));
    clear_global();
    assert_eq!(tight.unwrap().e_corr.to_bits(), reference.to_bits());
    let refused = run(Some(need - 1)).unwrap_err().to_string();
    assert!(refused.contains("no tier fits"), "{refused}");
}
