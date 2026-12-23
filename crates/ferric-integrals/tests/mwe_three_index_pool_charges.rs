//! How the DF 3-index planes charge the shared memory pool.
//!
//! # Why these live in their OWN test binary
//!
//! They install a PROCESS-GLOBAL pool. Cargo runs the unit tests in
//! `three_index_source.rs` concurrently in a single process, so a pool
//! installed by one of them is visible to every sibling that happens to be
//! running at that instant -- and a sibling that legitimately passes
//! `budget_bytes = usize::MAX` is then refused by a 100 kB pool it never asked
//! for. That was observed as 8 spurious failures under the default parallel
//! runner, all of which passed under `--test-threads=1`.
//!
//! A serializing mutex does NOT fix it: it orders the pool-installing tests
//! against each other, but the siblings run outside that lock. A separate
//! integration binary is its own process, which removes the shared slot
//! entirely.
//!
//! This is the flip side of the usual warning -- running tests together can
//! make a killed mutation look like a survivor, and it can equally
//! manufacture failures. Either way the fix is to own the global state
//! exclusively, and here that means a separate process.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, reserve_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_testkit::molecules::water_xyz;

/// Serializes the tests in THIS binary, which all install the process-global
/// pool, and clears the slot on entry and exit.
///
/// The separate binary stops the leak reaching other test files; this stops
/// these two leaking into each other. Both are needed: with only the separate
/// binary, mutation M7 (hard-charge the spill scratch) SURVIVED when the two
/// ran concurrently and was killed when either ran alone -- the exact
/// "multiple --test files at once can make a killed mutation look like a
/// survivor" trap, reproduced inside a single file.
struct GlobalPoolGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl GlobalPoolGuard {
    fn acquire() -> Self {
        static L: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        let g = match L.get_or_init(|| std::sync::Mutex::new(())).lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        clear_global();
        Self(g)
    }
}

impl Drop for GlobalPoolGuard {
    fn drop(&mut self) {
        clear_global();
    }
}

fn bases() -> (Molecule, PreparedBasis, PreparedBasis) {
    let mol = water_xyz();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").expect("cc-pvdz")).expect("obs");
    let dfbs =
        PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri")).expect("dfbs");
    (mol, obs, dfbs)
}

/// A SPILLED source must charge the pool only for what it holds RESIDENT (one
/// read-back scratch block), never for the full band that lives on disk.
///
/// "An over-estimating guard is also a bug": charging the whole band for a
/// tensor that is on disk would refuse jobs the spill path exists to make
/// possible -- the spill is chosen precisely BECAUSE the band does not fit, so
/// charging the band would make every spill self-refusing.
///
/// This caught mutation M6, which every value-asserting test in this crate
/// survived (over-charging changes only admission, never a number).
#[test]
fn a_spilled_source_charges_only_its_resident_block_not_the_whole_band() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let op = Operator::coulomb();
    let naux = dfbs.nbasis();
    let nao = obs.nbasis();
    let full_band = naux * nao * nao * 8;

    // A budget that forces a spill, and a POOL that can hold several scratch
    // blocks but NOT the full band. If the spill path charged the band, this
    // build would be refused.
    let tiny_budget = nao * nao * 8 * 3;
    let pool = MemoryPool::with_capacity_bytes(full_band / 2);
    clear_global();
    install_global(pool.clone());

    let src = ThreeIndexSource::build(op, &obs, &dfbs, tiny_budget)
        .expect("a spilled source must NOT be refused by a pool that cannot hold the band");
    assert!(
        !src.is_spilled_for_test() || !src.is_incore(),
        "budget must have spilled"
    );
    assert!(!src.is_incore(), "tiny budget must have spilled");

    let held = pool.outstanding_bytes();
    assert!(
        held < full_band / 2,
        "a spilled source must never charge the {full_band}-byte band that lives \
         on disk (charged {held}) -- over-charging makes every spill self-refusing"
    );
    // The charge is SOFT: a spill has no fallback left, so a scratch block
    // that does not fit even at one row is skipped -- never a refusal. What must never
    // happen is the build failing, which the `expect` above pins.

    drop(src);
    assert_eq!(
        pool.outstanding_bytes(),
        0,
        "drop must credit the block back"
    );
    clear_global();
}

/// TWO co-resident spilled sources must not refuse each other.
///
/// REGRESSION for an over-enforcement defect found by the end-to-end
/// acceptance run, not by any unit test. `DfK::from_raw` borrows the raw
/// source (its scratch block live) while `build_dressed*` allocates the
/// dressed source's own scratch block, and `spill_block_naux_for` /
/// `block_naux_for` size each block against the WHOLE budget -- so the honest
/// co-resident total is ~2x budget whenever anything spills.
///
/// Hard-charging both refused the 27-atom terpinyl cation at
/// `budget_gb = 0.10`, a job the pre-migration tree completes:
///
/// ```text
/// error: memory pool exhausted: "DF 3-index dressed B[P,mn] spill scratch"
///        needs 0.107 GB but only 0.054 GB of the 0.107 GB pool is free
/// ```
///
/// Refusing a job that would have finished is as much a bug as admitting one
/// that OOMs, and the only way to make it fit -- shrinking `block_naux` --
/// would move the SCF energy. Hence the spill charges are soft. This test
/// fails if anyone makes them hard again (mutation M7).
#[test]
fn two_co_resident_spilled_sources_do_not_refuse_each_other() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let op = Operator::coulomb();
    let naux = dfbs.nbasis();
    let nao = obs.nbasis();

    // A budget that forces a spill, and a pool of the SAME size -- the
    // production shape, since the CLI installs the pool at the budget. One
    // scratch block is sized to ~that budget, so a second co-resident one
    // cannot possibly fit; it must be skipped, not refused.
    let budget = nao * nao * 8 * 3;
    clear_global();
    install_global(MemoryPool::with_capacity_bytes(budget));

    let mut raw =
        ThreeIndexSource::build(op, &obs, &dfbs, budget).expect("raw spill must not be refused");
    assert!(!raw.is_incore(), "budget must have forced a spill");

    // Dress it while `raw` is still alive -- exactly DfK::from_raw's shape.
    // This must not return `memory pool exhausted`.
    let m = ndarray::Array2::<f64>::eye(naux);
    let dressed = ThreeIndexSource::build_dressed(&mut raw, &m, budget)
        .expect("a co-resident dressed spill must NOT be refused by the pool");
    assert!(!dressed.is_incore(), "dressed must have spilled too");

    drop(dressed);
    drop(raw);
    clear_global();
}

/// A band that fits the budget once but not twice must spill, not be refused.
///
/// REGRESSION: C20/6-31G at `FERRIC_MEM_BUDGET_GB=2` died with "memory pool
/// exhausted: DF 3-index dressed B[P,mn] in-core needs 1.258 GB but only 0.890
/// GB is free", while C48 at the same budget spilled and ran. `raw` stays
/// resident (DF-J keeps it), so the band `budget/2 < needed <= budget` is exactly
/// the one that passes a budget-only test and then cannot be charged.
#[test]
fn a_dressed_band_that_fits_the_budget_but_not_the_pool_spills() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let op = Operator::coulomb();
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let needed = naux * nao * nao * 8;
    let m = ndarray::Array2::<f64>::from_shape_fn((naux, naux), |(i, j)| {
        if i == j {
            1.5
        } else {
            0.01 / ((i as f64 - j as f64).abs() + 1.0)
        }
    });
    let flat = |s: &mut ThreeIndexSource| {
        let mut out = vec![0.0f64; needed / 8];
        s.for_each_block(|blk| {
            for (i, x) in blk.data.iter().enumerate() {
                out[blk.p0 * nao * nao + i] = *x;
            }
            Ok(())
        })
        .unwrap();
        out
    };

    let mut ample_raw = ThreeIndexSource::build(op, &obs, &dfbs, needed * 4).unwrap();
    let mut ample = ThreeIndexSource::build_dressed(&mut ample_raw, &m, needed * 4).unwrap();
    assert!(ample.is_incore());
    let reference = flat(&mut ample);

    // Deriving the band from the needed bytes: raw leaves `needed / 2` free.
    let budget = needed + needed / 2;
    let pool = MemoryPool::with_capacity_bytes(budget);
    install_global(pool.clone());
    let mut raw = ThreeIndexSource::build(op, &obs, &dfbs, budget).expect("raw fits");
    assert!(raw.is_incore(), "the band is the one where raw is in core");
    let free = pool.available_bytes();
    assert!(free < needed, "fixture must not fit a second copy");

    let mut dressed = ThreeIndexSource::build_dressed(&mut raw, &m, budget)
        .expect("must spill, not be refused by the pool");
    assert!(dressed.is_spilled_for_test(), "must have spilled");
    assert!(
        dressed.block_naux() <= naux && dressed.block_naux() >= 2,
        "the read-back width has a floor and a ceiling: {}",
        dressed.block_naux()
    );
    let got = flat(&mut dressed);
    let big = reference.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let worst = reference
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        worst <= 64.0 * f64::EPSILON * big,
        "deviates by {worst:.3e}"
    );
    drop((dressed, raw));
    assert_eq!(pool.outstanding_bytes(), 0, "every charge must be released");

    // Negative control: a pool that holds both keeps the in-core path, so a
    // run that succeeds today takes the same branch.
    clear_global();
    // (4x: the in-core plan also charges 64 rows of `contrib` per worker, and
    // this band is small enough for that to matter.)
    let pool = MemoryPool::with_capacity_bytes(4 * needed);
    install_global(pool.clone());
    let mut raw = ThreeIndexSource::build(op, &obs, &dfbs, 4 * needed).unwrap();
    let mut dressed = ThreeIndexSource::build_dressed(&mut raw, &m, 4 * needed).unwrap();
    assert!(dressed.is_incore(), "room for both must stay in core");
    assert_eq!(
        pool.outstanding_bytes(),
        2 * needed,
        "both charged, once each"
    );
    let same = flat(&mut dressed);
    assert!(
        same.iter()
            .zip(&reference)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "an in-core dressing under a pool must be bit-identical to one without"
    );
}

/// Every row of `src`, by its bits.
fn row_bits(src: &mut ThreeIndexSource) -> Vec<Vec<u64>> {
    let mut rows = Vec::new();
    src.for_each_block(|blk| {
        for row in blk.data.outer_iter() {
            rows.push(row.iter().map(|x| x.to_bits()).collect());
        }
        Ok(())
    })
    .unwrap();
    rows
}

/// A spill chosen because the POOL is short sizes its build from the pool: the
/// two blocks of the build fit what is free and are charged, and the tensor
/// has the same bits. Catches: blocks of half the budget, 3 times the free
/// memory here, with no charge.
#[test]
fn a_spill_forced_by_the_pool_builds_in_what_the_pool_has_free() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let op = Operator::coulomb();
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let row = nao * nao * 8;
    let needed = naux * row;
    let mut dense = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
    let want = row_bits(&mut dense);

    let (budget, free) = (needed * 9 / 10, needed * 3 / 10);
    let pool = MemoryPool::with_capacity_bytes(budget);
    install_global(pool.clone());
    let held = reserve_global("held elsewhere", budget - free).unwrap();
    let mut src = ThreeIndexSource::build(op, &obs, &dfbs, budget).unwrap();
    assert!(src.is_spilled_for_test(), "the pool must force the spill");
    let build = 2 * src.block_naux() * row;
    assert!(build <= free, "the build holds {build} B of {free} B free");
    assert!(
        pool.peak_bytes() >= budget - free + build,
        "the two build blocks are not charged: peak {} B",
        pool.peak_bytes()
    );
    assert!(row_bits(&mut src) == want, "the spill moved a bit");
    drop((src, held));
    assert_eq!(pool.outstanding_bytes(), 0);
}

/// The spilled dressing works in what the pool has free: its accumulator is
/// charged, its read-back block fits, and no width moves a bit. Catches: widths
/// from the whole budget (the read-back held the whole band here) and an
/// accumulator no ledger saw.
#[test]
fn a_dressing_spilled_by_the_pool_works_in_what_the_pool_has_free() {
    let _slot = GlobalPoolGuard::acquire();
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_8.xyz").unwrap();
    let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
    let (obs, dfbs) = (prep("6-31g"), prep("def2-universal-jkfit"));
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let pair = nao * (nao + 1) / 2;
    let needed = naux * nao * nao * 8;
    let budget = 8 * needed;
    let m = ndarray::Array2::<f64>::from_shape_fn((naux, naux), |(i, j)| {
        1.0 / ((i as f64 - j as f64).abs() + 1.5)
    });
    let mut raw = ThreeIndexSource::build(Operator::coulomb(), &obs, &dfbs, usize::MAX).unwrap();
    let mut seen: Vec<(usize, Vec<Vec<u64>>)> = Vec::new();
    for free in [needed * 9 / 10, needed * 6 / 10] {
        let pool = MemoryPool::with_capacity_bytes(budget);
        install_global(pool.clone());
        let held = reserve_global("held elsewhere", budget - free).unwrap();
        let mut dressed = ThreeIndexSource::build_dressed(&mut raw, &m, budget).unwrap();
        assert!(dressed.is_spilled_for_test(), "the pool must force it");
        let read = dressed.block_naux() * (nao * nao + pair) * 8;
        assert!(read <= free, "a read-back holds {read} B of {free} B free");
        let accum = pool.peak_bytes() - (budget - free);
        assert!(
            accum >= 64 * pair * 8,
            "the accumulator is not charged: {accum} B"
        );
        seen.push((accum, row_bits(&mut dressed)));
        drop((dressed, held));
        clear_global();
    }
    assert!(
        seen[0].0 > seen[1].0,
        "vacuous: both dressings ran at one height"
    );
    assert!(seen[0].1 == seen[1].1, "the pass height moved a bit");
}

/// `for_each_block_on_grid` yields the same pieces from every tier and block
/// height, a source whose own blocks are smaller than the grid included.
/// Catches: pieces cut at the tier's block edges.
#[test]
fn grid_pieces_do_not_follow_the_budget() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let row = nao * nao * 8;
    let pieces = |budget: usize| {
        let mut src = ThreeIndexSource::build(Operator::coulomb(), &obs, &dfbs, budget).unwrap();
        // A first pass at the source's own height leaves its scratch behind.
        let bits = row_bits(&mut src);
        let mut got = Vec::new();
        src.for_each_block_on_grid(16, |blk| {
            let data: Vec<u64> = blk.data.iter().map(|x| x.to_bits()).collect();
            assert!(data == bits[blk.p0..blk.p0 + blk.data.shape()[0]].concat());
            got.push((blk.p0, data));
            Ok(())
        })
        .unwrap();
        (src.block_naux(), got)
    };
    let (_, want) = pieces(usize::MAX);
    assert_eq!(want.len(), naux.div_ceil(16));
    let mut heights = Vec::new();
    for budget in [6 * row, 50 * row, naux * row * 8 / 10] {
        let (height, got) = pieces(budget);
        assert!(got == want, "{budget} B: other pieces");
        heights.push(height);
    }
    assert!(
        heights.iter().any(|h| *h < 16) && heights.iter().any(|h| h % 16 != 0 && *h > 16),
        "vacuous: block heights {heights:?}"
    );
}

/// The route C20 really took: the fast path's plan admits the band and the POOL
/// refuses it. A small tensor at `pool == budget` never gets this far, because
/// 64 rows of `contrib` per worker already fail the plan, so the pool is smaller
/// than the budget here.
#[test]
fn the_pool_alone_can_refuse_a_band_the_plan_admits() {
    let _slot = GlobalPoolGuard::acquire();
    let (_mol, obs, dfbs) = bases();
    let op = Operator::coulomb();
    let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
    let needed = naux * nao * nao * 8;
    let budget = 16 * needed;
    let pool = MemoryPool::with_capacity_bytes(needed + needed / 2);
    install_global(pool.clone());
    let mut raw = ThreeIndexSource::build(op, &obs, &dfbs, budget).expect("raw fits");
    assert!(raw.is_incore());
    let m = ndarray::Array2::<f64>::eye(naux);
    let dressed = ThreeIndexSource::build_dressed(&mut raw, &m, budget)
        .expect("the pool's refusal must spill, not end the run");
    assert!(dressed.is_spilled_for_test(), "must have spilled");
}
