//! The gradient planes are DEBITED against the shared pool, and they COMPOSE.
//!
//! The anchor next door (`mwe_gradient_pool_is_inert_without_a_pool.rs`) pins
//! the trivial limit: no pool, nothing changes. That test passes just as
//! happily against a tree where no gradient gate exists at all, so on its own
//! it proves nothing about the migration. This file is the other half: it
//! shows the charges are REAL.
//!
//! Three properties, each of which fails on the pre-migration tree:
//!
//! 1. Running a gradient against a pool leaves a non-zero `peak_bytes()`.
//!    Before the migration the gradient path took no reservation at all, so
//!    the peak stayed at whatever the SCF left and the gradient was invisible
//!    to the ledger.
//! 2. A pool too small for the gradient's NON-BATCHABLE working set (the grid;
//!    its `weight1` rows are formed per batch) REFUSES, with an error naming
//!    the plane — rather than proceeding to an OOM kill.
//! 3. A charge held by one subsystem NARROWS what the gradient may take. This
//!    is the composition property: two planes that each fit the whole ceiling
//!    must not both be admitted when their sum does not fit. It is the entire
//!    reason the pool exists, and the reason a re-readable ceiling
//!    (`MemoryPlan::resolve`) is not good enough.
//!
//!    Since the XC gradient began batching the DFT grid, "narrows" is literal:
//!    a crowded pool makes it take NARROWER BATCHES and still finish, rather
//!    than refuse. The assertion follows the property, not the old proxy — see
//!    `an_incumbent_charge_narrows_what_the_gradient_may_take` for why the
//!    refusal it used to require would now pin the worse behaviour.
//!
//! ## Reachability of the pass condition (per CLAUDE.md)
//!
//! Each assertion is checked in both directions in the same process: the
//! small-pool cases assert `is_err()` AND the ample-pool control asserts
//! `is_ok()` on the SAME input, so a gate that refused everything (or
//! admitted everything) fails one of the two. A test whose GO conditions
//! cannot both be reached returns arithmetic, not measurement.

use ferric_core::memory::pool::{clear_global, global, install_global, MemoryPool};
use ferric_core::memory::{reset_width_collapse_warnings, width_collapse_was_reported};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::gradient::{rhf_gradient, twoelectron_gradient};
use ferric_scf::ks_gradient::ks_gradient_closed;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_testkit::molecules::water_xyz;
use ferric_testkit::pool::CleanSlot;
use ndarray::Array2;

#[path = "common/plane_refusals.rs"]
mod plane_refusals;

/// Converge the SCF ONCE, with no pool installed, and hand back everything the
/// gradient needs.
///
/// Deliberately outside the pool window: this file is measuring what the
/// GRADIENT charges, and an SCF run inside the window would fill the ledger
/// with SCF planes and make the gradient's own charge impossible to attribute.
struct Fixture {
    mol: Molecule,
    bs: ferric_core::basis::BasisSet,
    obs: PreparedBasis,
    bounds: SchwarzBounds,
    scf: ScfResult,
}

fn fixture(xc: Option<&str>) -> Fixture {
    let mol = water_xyz();
    let bs = ferric_core::basis::bundled("6-31g").expect("6-31g");
    let obs = PreparedBasis::new(&mol, &bs).expect("prepared basis");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let ctx = ParallelContext::default();
    let mut cfg = RhfConfig::default();
    cfg.xc = xc.map(str::to_string);
    cfg = cfg.with_ks_fits();
    let scf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).expect("SCF must converge");
    Fixture {
        mol,
        bs,
        obs,
        bounds,
        scf,
    }
}

impl Fixture {
    fn hf_gradient(&self) -> Result<Array2<f64>, FerricError> {
        rhf_gradient(
            &self.mol,
            &self.obs,
            Operator::coulomb(),
            &self.bounds,
            &self.scf,
            None,
        )
    }

    fn ks_gradient(&self) -> Result<Array2<f64>, FerricError> {
        ks_gradient_closed(
            &self.mol,
            &self.obs,
            &self.bs,
            Operator::coulomb(),
            &self.bounds,
            "PBE",
            &self.scf,
            None,
        )
    }
}

#[test]
fn the_hf_gradient_debits_the_pool() {
    let _s = CleanSlot::acquire();
    let fx = fixture(None);

    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let peak_before = global().expect("pool").peak_bytes();
    fx.hf_gradient().expect("ample pool must admit");
    let peak_after = global().expect("pool").peak_bytes();
    let outstanding = global().expect("pool").outstanding_bytes();
    clear_global();

    assert!(
        peak_after > peak_before,
        "the HF gradient took NO reservation: peak {peak_before} -> {peak_after}. \
         On the pre-migration tree this path was invisible to the ledger, which \
         is the defect being fixed -- if this assertion is passing vacuously the \
         charge is not wired up."
    );
    assert_eq!(
        outstanding, 0,
        "every gradient reservation must be released when the gradient returns \
         (outstanding {outstanding} B) -- a leaked charge exhausts the pool over \
         an optimization's many steps"
    );
}

/// Each HF-gradient plane is charged SEPARATELY, and each is named in its
/// own refusal.
///
/// # Why `the_hf_gradient_debits_the_pool` is not enough
///
/// That test asserts only "the peak moved", which any ONE charge satisfies.
/// MEASURED (on the former flat quartet list): deleting the quartet-list
/// charge alone left it green, and deleting the pair-list charge alone left
/// it green. A test that cannot tell planes apart cannot tell you which one
/// regressed, so each is pinned by name here.
///
/// # What the planes are now
///
/// The four-centre walk no longer stores an `O(nsh⁴)` screened quartet list
/// (`deriv_walk::QuartetWalk` walks bra pairs), so the old probe -- a pool of
/// four 1e pair lists must refuse "screened quartet list" -- had nothing left
/// to refuse it. What the 2e walk holds instead, in charge order: its density
/// copies (`nbf²` per operand it owns), the shell-block density bound
/// (`nsh²`), the shell-pair work list (`≤ nsh²/2` pairs) and one band of
/// `(natoms, 3)` group partials. Each is `O(nsh²)` or smaller, the same order
/// as the 1e pair list, so no single pool size separates them from it: the
/// walk is probed through `twoelectron_gradient`, which charges only its own
/// planes, by walking the capacity up and recording which plane refuses at
/// each boundary (`plane_refusals::refusal_sequence`). Deleting any one charge
/// removes its name from the sequence. The density is passed in a
/// column-major copy so the walk must lay it out again, which is what the
/// density-copies plane charges.
#[test]
fn each_hf_gradient_list_plane_is_charged_under_its_own_name() {
    let _s = CleanSlot::acquire();
    let fx = fixture(None);

    // Reachability control: with room, this admits.
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let ample = fx.hf_gradient();
    clear_global();
    assert!(
        ample.is_ok(),
        "reachability control failed: an ample pool must admit. Got {ample:?}"
    );

    // --- The 1e shell-pair list.
    //
    // A pool far too small for ANY list. `oneelectron_gradient` runs first, so
    // the pair list is the first plane to ask and its name must be in the
    // message -- a refusal that does not say which buffer was too big is not
    // actionable.
    install_global(MemoryPool::with_capacity_bytes(8));
    let tight = fx.hf_gradient();
    clear_global();
    let msg = tight
        .expect_err("an 8-byte pool cannot hold either derivative list")
        .to_string();
    assert!(
        msg.contains("1e shell-pair list"),
        "the first refusal must name the 1e shell-pair list; got: {msg}"
    );

    // --- The four-centre walk's planes, each by name, in charge order.
    let d_cols = fx.scf.density_r().clone().reversed_axes();
    assert!(!d_cols.is_standard_layout());
    // Fresh bounds: no SCF has recorded a contraction rotation on them, so the
    // walk runs unrotated and the copy it charges is the layout copy.
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &fx.obs).expect("schwarz");
    let run = || twoelectron_gradient(&fx.obs, Operator::coulomb(), &bounds, &d_cols).map(|_| ());
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    run().expect("ample pool must admit the 2e walk");
    let peak = global().expect("pool").peak_bytes();
    clear_global();

    reset_width_collapse_warnings();
    let (seq, admit_min) = plane_refusals::refusal_sequence(peak, &run);
    assert_eq!(
        seq,
        plane_refusals::expected(
            "HF/KS gradient",
            &[
                "density copies",
                "shell-block density bound",
                "shell-pair work list",
                "group partials",
            ]
        ),
        "the 2e gradient walk must charge each of its planes under its own \
         name, in this order; a missing name is a charge that was deleted"
    );

    // The group partials are the one plane that can narrow: the smallest pool
    // that admits the walk holds ONE partial, not the full band, and says so.
    assert!(
        admit_min < peak,
        "the smallest admitting pool ({admit_min} B) must be below the ample \
         run's peak ({peak} B): the band of group partials did not narrow"
    );
    assert!(
        width_collapse_was_reported("HF/KS gradient"),
        "the band collapsed to one partial at {admit_min} B without a \
         warn_width_collapsed report"
    );
}

#[test]
fn the_ks_gradient_debits_the_pool_and_releases_it() {
    let _s = CleanSlot::acquire();
    let fx = fixture(Some("PBE"));

    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    fx.ks_gradient().expect("ample pool must admit");
    let peak = global().expect("pool").peak_bytes();
    let outstanding = global().expect("pool").outstanding_bytes();
    clear_global();

    assert!(
        peak > 0,
        "the KS-DFT gradient took NO reservation -- the ddchi/mdchi planes are \
         the largest allocation in the gradient stack and must be on the ledger"
    );
    assert_eq!(
        outstanding, 0,
        "the KS gradient leaked {outstanding} B: the AO-plane charge must be \
         credited back when chi/dchi/ddchi drop"
    );
}

#[test]
fn a_pool_too_small_refuses_the_ks_gradient_by_name() {
    let _s = CleanSlot::acquire();
    let fx = fixture(Some("PBE"));

    // Control FIRST, so the GO condition is demonstrably reachable in this
    // same process: an ample pool admits this exact call.
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    let ample = fx.ks_gradient();
    clear_global();
    assert!(
        ample.is_ok(),
        "reachability control failed: the ample-pool case must ADMIT, else the \
         refusal below proves nothing (a gate that refuses everything would \
         also 'pass'). Got {ample:?}"
    );

    // A pool that cannot hold the non-batchable grid must refuse, not OOM.
    // The XC gradient forms its `weight1` rows per batch, so what it cannot
    // shrink is the grid itself (32 B per point, plus w_r·w_l): half of the
    // points' bytes cannot hold it.
    let grid_cfg = ferric_dft::grid::AtomicGridConfig::production();
    let npts = ferric_dft::grid::build_atomic_grid_pruned(&fx.mol, &grid_cfg, grid_cfg.prune)
        .expect("grid")
        .len();
    let grid_bytes = npts * std::mem::size_of::<ferric_dft::grid::GridPoint>();
    install_global(MemoryPool::with_capacity_bytes(grid_bytes / 2));
    let tight = fx.ks_gradient();
    clear_global();

    let err = tight.expect_err("a pool below the grid's own bytes cannot hold the KS gradient");
    let msg = err.to_string();
    assert!(
        msg.contains("XC gradient") || msg.contains("memory"),
        "the refusal must NAME the plane that did not fit, so the user can act \
         on it rather than guess; got: {msg}"
    );
}

/// THE COMPOSITION PROPERTY, as the batched XC gradient now expresses it.
///
/// # What changed, and why the assertion moved
///
/// This test used to require that a crowded pool make the KS gradient
/// **refuse**. That was the right property when the XC gradient evaluated the
/// whole DFT grid at once: with no way to shrink its working set, "does not
/// fit" and "must not run" were the same statement, and a refusal was the only
/// observable that distinguished composing against the ledger from double-
/// spending a ceiling.
///
/// The XC gradient now batches the grid (`ferric_dft::gradient`'s
/// `resolve_grad_batch_size`), so it has the same always-available fallback
/// `ks.rs`'s SCF grid gate has had all along: when the full working set does
/// not fit, take NARROWER BATCHES rather than error. `ks.rs` makes exactly this
/// argument at `check_grid_budget_reserved` — "a gate whose over-budget answer
/// is 'batch it' must keep answering 'batch it' against a pool, NOT start
/// erroring". Keeping the refusal here would have pinned the gradient to the
/// worse of the two behaviours: refusing a drug-sized optimization it can
/// actually complete.
///
/// So the property is unchanged — an incumbent charge must NARROW what the
/// gradient takes — and what is asserted is the narrowing itself rather than
/// its old proxy. A gradient that ignored the ledger would keep the SAME wide
/// batch and charge the SAME peak no matter who else is holding the pool;
/// that is the failure this catches, and it is a strictly sharper observable
/// than `is_err()` (which one over-wide batch could also produce, for the
/// wrong reason).
///
/// What still REFUSES is the non-batchable part: the grid is built before any
/// AO plane exists and is indexed by absolute grid index, so batching cannot
/// shrink it —
/// `a_pool_too_small_refuses_the_ks_gradient_by_name` covers that, and it is
/// what keeps a truly hopeless pool from proceeding to an OOM kill.
#[test]
fn an_incumbent_charge_narrows_what_the_gradient_may_take() {
    let _s = CleanSlot::acquire();
    let fx = fixture(Some("PBE"));

    // Measure what the gradient takes with the pool to itself.
    install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
    fx.ks_gradient().expect("ample pool must admit");
    let needed = global().expect("pool").peak_bytes();
    clear_global();
    assert!(
        needed > 0,
        "nothing was charged; cannot size the tight pool"
    );

    // Reachability control: a pool sized for the gradient alone admits it, and
    // the peak it records is the uncrowded baseline.
    install_global(MemoryPool::with_capacity_bytes(needed * 2));
    let alone = fx.ks_gradient();
    let alone_peak = global().expect("pool").peak_bytes();
    clear_global();
    assert!(
        alone.is_ok(),
        "reachability control failed: the gradient must fit a pool sized for \
         it, else the narrowing below is not about composition. Got {alone:?}"
    );

    // The production XC gradient is the screened, spatially batched one: its
    // batchable working set is one 128-point batch per CONCURRENTLY LIVE
    // reduction group, so "narrower" now means fewer groups in flight (the
    // result does not depend on it). The floor is one live group — what a
    // one-thread pool takes — and the non-batchable grid + weight1 dominates
    // the peak at this size, so the old "leave half of `needed`" squeeze no
    // longer leaves room for even that floor. Leave room for the floor plus
    // half of the batchable remainder instead: enough to complete, not enough
    // for every worker's batch at once.
    let needed_min = {
        install_global(MemoryPool::with_capacity_bytes(8_000_000_000));
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| fx.ks_gradient())
            .expect("ample pool must admit the one-worker gradient");
        let p = global().expect("pool").peak_bytes();
        clear_global();
        p
    };
    if rayon::current_num_threads() < 2 || needed_min >= needed {
        eprintln!(
            "SKIP narrowing: one rayon thread (or no batchable headroom: \
             {needed_min} vs {needed} B), so there is nothing to narrow"
        );
        return;
    }

    // The same pool, but another subsystem is already holding most of it.
    // Against a re-readable ceiling (`MemoryPlan::resolve`) the gradient would
    // see the full capacity and run every group at once, because a ceiling
    // does not know what is outstanding. Against the pool it must see only
    // what is left and narrow accordingly.
    let pool = MemoryPool::with_capacity_bytes(needed * 2);
    install_global(pool.clone());
    let incumbent_bytes = needed * 2 - (needed_min + (needed - needed_min) / 2);
    let _incumbent = pool
        .reserve("pretend DF 3-index tensor", incumbent_bytes)
        .expect("incumbent fits");
    let incumbent_only_peak = pool.peak_bytes();
    let crowded = fx.ks_gradient();
    let crowded_peak = pool.peak_bytes();
    drop(_incumbent);
    clear_global();

    // It must still produce an answer — that is the whole point of batching.
    let crowded = crowded.expect(
        "the batched XC gradient must COMPLETE under a crowded pool by taking \
         narrower batches, not refuse. A refusal here means the batch sizing \
         is not reaching the over-budget case it exists to serve.",
    );
    assert!(
        crowded.iter().all(|v| v.is_finite()),
        "the crowded run must return a real gradient, not NaNs"
    );

    // THE COMPOSITION PROPERTY: what the gradient itself added to the ledger
    // must be SMALLER when someone else is holding the pool. Subtracting the
    // incumbent's own charge isolates the gradient's contribution, so this
    // cannot pass merely because the incumbent inflated the total.
    let crowded_added = crowded_peak.saturating_sub(incumbent_only_peak);
    assert!(
        crowded_added < alone_peak,
        "COMPOSITION FAILED: with {incumbent_bytes} B already spoken for, the \
         gradient still charged {crowded_added} B of its own -- as much as the \
         {alone_peak} B it takes with the pool to itself. It is sizing against \
         the CAPACITY rather than against what is left, which is the exact \
         double-spend the pool exists to prevent."
    );
}
