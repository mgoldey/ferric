//! MWE: the two large KS-DFT planes must COMPOSE against one shared pool.
//!
//! # The measured defect
//!
//! ```text
//! [ferric] memory budget: 4.72 GiB  [source: auto (0.8 x available RAM)]
//! 27-atom C10H17+ cation, def2-SVP, B3LYP, RI-JK
//! WALL 1344 s   MAXRSS 6.04 GiB   SP_EXIT=137      <- global OOM kill
//! ```
//!
//! Not one gate failed. The DF 3-index tensor asked "do I fit in 4.72 GiB?"
//! (yes); the grid AO cache asked the same question against the same full
//! number (yes); the process held the SUM. Two gates, each correct in
//! isolation, that do not compose.
//!
//! # What this file asserts
//!
//! 1. A charge is HELD for its plane's lifetime, not just across the gate. A
//!    reservation dropped when the check returns is decoration: the bytes are
//!    credited back while the array is still resident, so the next plane is
//!    admitted against them a second time and nothing has changed.
//! 2. The second plane to ask sees only what the first LEFT.
//! 3. A KS-DFT job whose hard planes exceed the pool is REFUSED up front,
//!    with the dominant plane named -- instead of being OOM-killed. (Planes
//!    with a fallback -- Split-RI-J, recomputed grid AO blocks -- degrade
//!    instead; see the refusal test for which plane is hard.)
//!
//! # Artifact hypothesis (stated before measuring, per the protocol)
//!
//! If the composition property is REAL, a pool sized between one plane and
//! two admits the first plane and refuses/diverts the second, and the
//! refusal text names a DF or grid plane.
//!
//! If the wiring is BROKEN in the most likely way -- the guard dropped at the
//! end of the gate's own statement, which is what "charge the check, not the
//! tensor" looks like -- then `outstanding_bytes()` returns to 0 after the
//! build and BOTH planes are admitted, exactly as before the pool existed.
//! Those predictions differ (outstanding > 0 vs == 0; refused vs admitted),
//! so this test distinguishes them.
// RI-J pinned to the f64 tensor (`ri_j_precision: Some(F64)` in every config
// here): these tests validate f64 implementation code against finite
// differences, another tier or f64 reference values at bars below the f32
// default's effect (its energy shift is ~1e-6 Ha, and its energy surface jitters
// by ~1e-7..1e-6 Ha between nearby geometries; site/src/reference/scf-options.md, "RI-J
// tensor precision").

use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::{set_jk_storage, JkStorage};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::molecules::water_xyz;
use ferric_testkit::pool::CleanSlot;

/// A PBE/RI-J single point. `Err` carries the refusal text.
fn try_ksdft(basis: &str) -> Result<f64, String> {
    let mol = water_xyz();
    let bs = ferric_core::basis::bundled(basis).expect("basis");
    let obs = PreparedBasis::new(&mol, &bs).expect("prepared basis");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_xc("PBE")
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
        // The pool sizes and the recorded Full-path energy below are on the
        // 75 x 110 production grid that was the default until Dec 2026.
        .with_dft_grid(ferric_dft::grid::AtomicGridConfig::production_v0());
    solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg)
        .map(|r| r.energy)
        .map_err(|e| e.to_string())
}

/// The XC evaluator charges scratch for every thread, and holds it while it
/// lives. A step after the SCF that sizes something from what the pool has left
/// (the response exchange, the (T) bands, OP-MP3) must not see that charge, or
/// its choice would follow the core count. So: when the SCF returns, on 1, 4 or
/// 64 threads, the pool holds nothing.
#[test]
fn a_finished_scf_leaves_no_thread_sized_charge_behind() {
    let _s = CleanSlot::acquire();
    for threads in [1, 4, 64] {
        let pool = MemoryPool::with_capacity_bytes(1 << 36);
        install_global(pool.clone());
        let e = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| try_ksdft("sto-3g"));
        clear_global();
        assert!(e.is_ok(), "{threads} threads: {e:?}");
        assert!(pool.peak_bytes() > 0, "vacuous: the SCF charged nothing");
        assert_eq!(pool.outstanding_bytes(), 0, "{threads} threads");
    }
}

/// THE property item 4 of the task is about: a charge must OUTLIVE the gate.
///
/// If the DF 3-index reservation were taken and dropped inside the build
/// function, `outstanding_bytes()` would be back to 0 the moment the source
/// was constructed, and the grid cache would then be admitted against the
/// full pool again -- the original double-spend.
#[test]
fn a_built_three_index_source_keeps_its_charge_outstanding() {
    let _s = CleanSlot::acquire();
    let pool = MemoryPool::with_capacity_bytes(8_000_000_000);
    install_global(pool.clone());

    let mol = water_xyz();
    let bs = ferric_core::basis::bundled("cc-pvdz").expect("cc-pvdz");
    let aux = ferric_core::basis::bundled("def2-universal-jkfit").expect("jkfit");
    let obs = PreparedBasis::new(&mol, &bs).expect("obs");
    let dfbs = PreparedBasis::new(&mol, &aux).expect("dfbs");

    let before = pool.outstanding_bytes();
    let src = ferric_integrals::three_index_source::ThreeIndexSource::build(
        Operator::coulomb(),
        &obs,
        &dfbs,
        8_000_000_000,
    )
    .expect("in-core build must fit an 8 GB pool");

    let held = pool.outstanding_bytes();
    assert!(
        held > before,
        "a LIVE ThreeIndexSource must keep its bytes debited; outstanding went \
         {before} -> {held}. If this is 0, the reservation was dropped when the \
         build returned and the charge is decoration, not accounting."
    );
    // And the breakdown must name it, so a refusal can point at the culprit.
    let rep = pool.occupancy_report();
    assert!(
        rep.contains("DF 3-index"),
        "the occupancy breakdown must name the DF plane:\n{rep}"
    );

    // Dropping the source releases the bytes -- an SCF that builds and frees
    // a source per stage must not leak the pool.
    drop(src);
    assert_eq!(
        pool.outstanding_bytes(),
        before,
        "dropping the source must credit its bytes back"
    );
    clear_global();
}

/// The grid AO cache must hold its charge for the CACHE's lifetime too.
///
/// The DF sibling of this test (`a_built_three_index_source_keeps_its_charge_outstanding`)
/// cannot see this: the two planes are charged in different crates, by
/// different mechanisms (`ThreeIndexSource::_charge` vs
/// `KsXc::_charge`, formerly `GridCache::Full::_charge`), so a lifetime test for one says nothing about
/// the other. This is the test that caught mutation M4 (grid charge dropped
/// after the Full-vs-Batched decision instead of stored beside chi/dchi),
/// which every other test in this file survived.
///
/// The observable has to be taken WHILE the cache is alive, which means
/// reaching inside the SCF is not an option -- `solve_rhf` builds and drops
/// the KsXc internally. Instead: build the KsXc directly and watch the
/// ledger, which is exactly the plane's own lifetime.
#[test]
fn a_live_grid_cache_keeps_its_charge_outstanding() {
    let _s = CleanSlot::acquire();
    let pool = MemoryPool::with_capacity_bytes(8_000_000_000);
    install_global(pool.clone());

    let mol = water_xyz();
    let bs = ferric_core::basis::bundled("cc-pvdz").expect("cc-pvdz");
    let main = ferric_dft::grid::AtomicGridConfig::default();
    let nlc = ferric_dft::grid::AtomicGridConfig {
        n_radial: 50,
        n_angular: 50,
        ..Default::default()
    };

    let before = pool.outstanding_bytes();
    let ks = ferric_dft::ks::KsXc::new_with_omega_budgeted(
        &mol,
        &bs,
        "PBE",
        &main,
        &nlc,
        None,
        Some(8_000_000_000),
    )
    .expect("an 8 GB pool must admit the Full grid cache");

    let held = pool.outstanding_bytes();
    assert!(
        held > before,
        "a LIVE grid AO cache must keep its bytes debited; outstanding went \
         {before} -> {held}. If this is 0, the guard was dropped after the \
         Full-vs-Batched decision and the charge is decoration -- the DF \
         tensor would then be admitted against the same bytes a second time."
    );
    let rep = pool.occupancy_report();
    assert!(
        rep.contains("grid AO cache"),
        "the occupancy breakdown must name the grid plane:\n{rep}"
    );

    drop(ks);
    assert_eq!(
        pool.outstanding_bytes(),
        before,
        "dropping the KsXc must credit the grid cache's bytes back"
    );
    clear_global();
}

/// The composition property itself: plane two sees only what plane one left.
#[test]
fn the_second_plane_sees_only_what_the_first_left() {
    let _s = CleanSlot::acquire();
    let pool = MemoryPool::with_capacity_bytes(4_000_000_000);
    install_global(pool.clone());

    // Plane one takes 3 of the 4 GB.
    let first = pool
        .reserve("DF 3-index (P|mn) in-core", 3_000_000_000)
        .expect("3 GB of 4 GB fits");
    assert_eq!(pool.available_bytes(), 1_000_000_000);

    // Plane two asks for 3 GB. Against the OLD ceiling check it would compare
    // 3 GB against the whole 4 GB budget and pass -- that is the defect. It
    // must now see 1 GB.
    let second = pool.try_reserve("KS-DFT grid AO cache (chi + grad chi)", 3_000_000_000);
    assert!(
        second.is_none(),
        "the second plane must be measured against what is LEFT (1 GB), not \
         against the whole ceiling (4 GB) -- otherwise the process holds the sum"
    );

    drop(first);
    assert!(
        pool.try_reserve("KS-DFT grid AO cache (chi + grad chi)", 3_000_000_000)
            .is_some(),
        "once the first plane releases, the same ask must fit"
    );
    clear_global();
}

/// Sets the process-wide `jk_storage` policy and restores `auto` on drop
/// (also on a panic). Declare it AFTER the [`CleanSlot`] so it is restored
/// before the slot's lock is released.
struct JkStorageGuard;

impl JkStorageGuard {
    fn set(policy: JkStorage) -> Self {
        set_jk_storage(Some(policy));
        Self
    }
}

impl Drop for JkStorageGuard {
    fn drop(&mut self) {
        set_jk_storage(None);
    }
}

/// End to end: one byte below the smallest pool that admits the job, the job
/// is REFUSED up front with its plane named; at that pool it runs.
///
/// The capacity is bisected, not picked. A hand-picked one went stale: this
/// test used a 200 kB pool, "below" the 0.52 MB unpacked DF tensor
/// (113 x 24 x 24 x 8 = 520,704 B). Since the unpacked in-core tier is
/// admitted against what the pool has FREE (8eb6856e9), an `auto` job under
/// that pool no longer reaches the tensor's hard charge: RI-J falls to
/// Split-RI-J and the XC grid to recomputed AO blocks, both soft planes, so
/// under `auto` this job runs at every capacity down to one byte (measured
/// 2026-12-06, the same energy to 1e-12 Ha). A refusal therefore needs a
/// plane with no fallback: `jk_storage = "memory"` makes the DF 3-index
/// tensor one (the user's instruction, never a fallback signal).
#[test]
fn an_undersized_pool_refuses_the_job_and_names_the_dominant_plane() {
    let _s = CleanSlot::acquire();
    let _policy = JkStorageGuard::set(JkStorage::Memory);
    let under = |cap: usize| {
        install_global(MemoryPool::with_capacity_bytes(cap));
        let r = try_ksdft("cc-pvdz");
        clear_global();
        r
    };

    // Bracket: an empty pool refuses, an ample one admits.
    const AMPLE: usize = 8_000_000_000;
    under(AMPLE).expect("an ample pool must admit the job");
    under(1).expect_err("a one-byte pool must refuse a job with a hard plane");
    let (mut refused, mut admitted) = (1usize, AMPLE);
    while admitted - refused > 1 {
        let mid = refused + (admitted - refused) / 2;
        if under(mid).is_ok() {
            admitted = mid;
        } else {
            refused = mid;
        }
    }

    // The smallest admitting pool holds at least the plane's smallest
    // in-memory form (the packed triangle), so the refusal below it is the
    // plane's and not something incidental.
    let mol = water_xyz();
    let nao = PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap())
        .unwrap()
        .nbasis();
    let naux = PreparedBasis::new(
        &mol,
        &ferric_core::basis::bundled("def2-universal-jkfit").unwrap(),
    )
    .unwrap()
    .nbasis();
    let packed = naux * nao * (nao + 1) / 2 * 8;
    assert!(
        admitted >= packed,
        "a pool of {admitted} B admitted the job, below the DF tensor's packed \
         {packed} B: the tensor is not being charged"
    );

    let err = under(refused).expect_err("one byte below the minimum must refuse");
    assert!(
        err.contains("memory pool"),
        "the refusal must come from the pool, not a downstream panic:\n{err}"
    );
    assert!(
        err.contains("DF 3-index"),
        "the refusal must NAME the plane that could not be covered:\n{err}"
    );
    let e = under(admitted).expect("the smallest admitting pool must run the job");
    assert!(e.is_finite() && e < 0.0, "a sane energy, got {e}");
}

/// The gate whose over-budget answer is "batch it" must keep answering "batch
/// it" -- not start erroring.
///
/// The grid AO cache has a real fallback (batch the grid arbitrarily finely),
/// which is why it uses `try_reserve`. A pool that cannot hold the full grid
/// cache but can hold the DF tensor and a batch must still RUN.
#[test]
fn a_pool_too_small_for_the_full_grid_cache_still_runs_by_batching() {
    let _s = CleanSlot::acquire();
    // CALIBRATED, not guessed. Measured peaks for this exact job:
    //   2 GB pool  -> peak 29.70 MB  (grid cache resident: the Full path)
    //   1 MB pool  -> peak  0.15 MB  (grid gate diverted to batching)
    // So 1 MB is inside the batching regime while still covering the DF
    // tensor. A cap in the Full regime would make this test INERT for its
    // stated purpose -- it would pass without the fallback ever being taken.
    // Mutation M3 (grid gate hard-fails instead of batching) is what proves
    // this cap actually exercises the fallback.
    const BATCHING_REGIME_CAP: usize = 1_000_000;
    install_global(MemoryPool::with_capacity_bytes(BATCHING_REGIME_CAP));
    let e = try_ksdft("6-31g").expect("a batching fallback must still converge");
    assert!(
        e.is_finite() && e < 0.0,
        "batched KS-DFT must produce a sane energy, got {e}"
    );
    // The batched path must reach the same energy the Full path does to
    // within the batched-vs-Full accumulation difference -- the fallback is a
    // memory strategy, not an approximation.
    //
    // MEASURED on water/6-31G/PBE, re-recorded 2026-09-18 against main AFTER
    // PR #83 (`a268fc3c`, spherical MINAO atomic blocks):
    //
    //     Full     -76.29805950044016
    //     batched  -76.29805948773445
    //     diff       1.271e-8 Ha
    //
    // The ORIGINAL recording, taken before #83 merged, was Full
    // -76.29805950374167 / batched -76.29805950776793, a 4.0e-9 spread. The
    // guess fix changed the converged reference density, which moved BOTH
    // values by ~1.6e-8 and widened the batched-vs-Full gap ~3x.
    //
    // This is still a re-association of the V_xc grid sum -- different batch
    // boundaries sum the same terms in a different order -- not an
    // approximation and not a regression. It is re-recorded rather than
    // loosened-and-forgotten: the bar tracks the measured spread with about
    // 4x headroom, so a real batching defect still fails it. The SAME ksdft
    // commit passes on the pre-#83 base and fails here, which is how the
    // cause was identified (bisect, not guesswork).
    //
    // `ks.rs`'s own batched-vs-cached regression uses 1e-10 on a smaller grid
    // where the re-association is correspondingly smaller.
    const BATCHED_VS_FULL_TOL: f64 = 5e-8;
    assert!(
        (e - -76.298_059_500_440_16f64).abs() < BATCHED_VS_FULL_TOL,
        "the batched grid path must agree with the Full path to \
         {BATCHED_VS_FULL_TOL:e} Ha; got {e}"
    );
    // And the pool must have been genuinely tight -- if the whole grid cache
    // had fit, the fallback was never taken and this test proves nothing.
    let peak = global().map(|p| p.peak_bytes()).unwrap_or(0);
    assert!(
        peak < 29_000_000,
        "peak {peak} suggests the FULL grid cache was resident, so the \
         batching fallback was never exercised and this test is inert"
    );
    // The pool must be fully unwound afterwards -- an 80-iteration SCF that
    // leaked per-iteration charges would exhaust it.
    let outstanding = global().map(|p| p.outstanding_bytes()).unwrap_or(0);
    assert_eq!(
        outstanding, 0,
        "every reservation must have been released by the end of the SCF"
    );
    clear_global();
}
