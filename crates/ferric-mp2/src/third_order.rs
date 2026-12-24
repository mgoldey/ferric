//! Widths and store decisions shared by the third-order doubles methods
//! (MP3 and the OP-MP3 family, closed shell and spin blocked).
//!
//! Such a method holds the dressed factors `B_oo`, `B_ov` and reads `B_vv`,
//! the first-order amplitudes `T1` and, when it needs it whole, the residual
//! `R` through [`ferric_tensors::store`]. It describes itself with
//! [`ThirdOrderJob`](crate::third_order::ThirdOrderJob): its extents, its memory plan at given widths, and what
//! those widths read from disk. [`third_order_widths`](crate::third_order::third_order_widths) then picks every width
//! from the shape and the budget alone (never the tier or the thread count),
//! and [`decide_third_order`](crate::third_order::decide_third_order) places the stores.

use crate::panel_contract::AoRows;
use crate::rimp2::MO_STREAM_CHUNK;
use ferric_core::memory::plan::{widest_fitting, MemoryPlan};
use ferric_core::memory::BudgetResolution;
use ferric_core::FerricError;
use ferric_tensors::contract::ladder::{block_rows, PAIR_BLOCK};
use ferric_tensors::einsum::GEMM_K_BLOCK;
use ferric_tensors::grid::{Grid, MIN_FREE_EXTENT};
use ferric_tensors::store::{
    decide_tier_dependent, move_notice, scratch_dir, storage_policy, StoragePolicy, StoreWant, Tier,
};

/// Virtual pairs per pp block, in units of `nv`, beyond which a block with
/// `B_vv` in memory is not widened: a wider block has more GEMM jobs, not larger
/// ones. A disk or recompute policy forced under an ample budget
/// reads or rebuilds B_vv once per block (3 times in the case below). Benzene cation,
/// cc-pVDZ (nv 94, 8742 pairs), 4 threads: 11.4 s in blocks of 2881 pairs with
/// a 215 MB panel, 12.2 s as one block with 641 MB, 12.2 s in blocks of 689.
const PP_BLOCK_NV: usize = 32;

/// Full extents of the axes a run is cut along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extents {
    /// Virtual pairs of the widest pp-ladder `W` (its rows).
    pub pairs: usize,
    /// The virtual count, the unit of the widest pp block.
    pub nv: usize,
    /// Auxiliary functions; with exact integrals the basis functions, which
    /// `ao_rows` cuts and `vv_rows` cuts the virtuals of.
    pub naux: usize,
    /// Rows of the longest `T1` store.
    pub t1_rows: usize,
    /// First occupied indices of the residual (the larger spin).
    pub occ: usize,
}

/// The widths of a run, functions of (shape, budget) only
/// ([`third_order_widths`]). The sums over the rows of `B_vv` and `T1` are cut in
/// fixed blocks of [`GEMM_K_BLOCK`], and `vv_rows` and `t1_rows` are multiples
/// of it, or all the rows, wherever the budget holds a block: they then move
/// no bits, and a narrower panel cuts the blocks. `k_block` is the block of the
/// ring `k` itself, narrowed only where a whole one does not fit, which moves
/// rounding. No other width moves a bit: the
/// GEMMs along `pp_rows`, `r_occ` and `k_batch` run on fixed blocks of rows and
/// columns ([`ferric_tensors::grid`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Widths {
    /// Packed virtual pairs per `W` panel of the pp ladder, whole blocks of the
    /// [`pair_grid`](ferric_tensors::contract::ladder::pair_grid); full is all of them, or 32 `nv` when that is fewer.
    pub pp_rows: usize,
    /// Aux rows per `B_vv` panel: the rows of the pp-ladder `W` and the ring
    /// `J_k` sums over `P` held at once. With exact integrals, the virtuals
    /// `a` per panel of `(ac|bd)`, in blocks of the same size
    /// ([`crate::exact_mo::FIRST_BLOCK`]).
    pub vv_rows: usize,
    /// Occupied-pair rows per `T1` panel: those of the hh-ladder sum held at
    /// once.
    pub t1_rows: usize,
    /// Ring `k` per `B_vv` pass: `J_k` of this many `k` is one GEMM
    /// (`M = k_batch·no`) per `B_vv` panel, so `B_vv` is read `⌈no /
    /// k_batch⌉` times in the rings of each residual panel. The run takes
    /// `ring_batch` of it.
    pub k_batch: usize,
    /// Most ring `k` per GEMM of `J_k`: a power of two. [`RING_BLOCK_MAX`]
    /// leaves the blocks of the shape (`ring_grid`); where a whole one does
    /// not fit the budget it is halved until it does.
    pub k_block: usize,
    /// First indices `i` of the residual `R[i, j]` formed at once; the full
    /// extent forms it whole.
    pub r_occ: usize,
    /// AO aux rows `(P|μν)` held at once in the RI setup; `naux` holds the
    /// dense tensor, fewer are integral-direct blocks. With exact integrals,
    /// the rows `μ` per panel of the AO tensor, which move no bit.
    pub ao_rows: usize,
    /// `B_vv` aux rows dressed per pass over the AO rows (a stored `B_vv`).
    pub build_rows: usize,
}

/// `rows` of `full` as whole summation blocks: all of them, a multiple of
/// [`GEMM_K_BLOCK`], or (fewer than one block) `rows` themselves.
fn whole_blocks(rows: usize, full: usize) -> usize {
    match rows {
        r if r >= full => full.max(1),
        r if r >= GEMM_K_BLOCK => r - r % GEMM_K_BLOCK,
        r => r.max(1),
    }
}

impl Widths {
    /// One panel per tensor: the all-in-memory arithmetic.
    pub fn full(extents: impl Into<Extents>) -> Self {
        let e = extents.into();
        let naux = e.naux.max(1);
        Widths {
            pp_rows: block_rows(e.pairs, PP_BLOCK_NV.saturating_mul(e.nv)),
            vv_rows: naux,
            t1_rows: e.t1_rows.max(1),
            k_batch: e.occ.max(1),
            k_block: RING_BLOCK_MAX,
            r_occ: e.occ.max(1),
            ao_rows: naux,
            build_rows: naux,
        }
    }

    /// `vv_rows` and `t1_rows` rows per panel (whole summation blocks from one
    /// block up, at most each store's extent), the residual in panels of `r_occ`, and every width that only
    /// one stage holds at its minimum ([`narrowest`](Self::narrowest)).
    pub fn panels(extents: impl Into<Extents>, (vv, t1): (usize, usize), r_occ: usize) -> Self {
        let e = extents.into();
        let full = Self::full(e);
        Widths {
            vv_rows: whole_blocks(vv, full.vv_rows),
            t1_rows: whole_blocks(t1, full.t1_rows),
            r_occ: r_occ.clamp(1, full.r_occ),
            ..full
        }
        .narrowest(e)
    }

    /// These panels with the pp block, the ring `k` batch and the RI setup
    /// at their minimum.
    pub fn narrowest(self, extents: impl Into<Extents>) -> Self {
        let e = extents.into();
        Widths {
            k_batch: 1,
            build_rows: self.vv_rows,
            ..self
        }
        .with_pp_rows(e, 1)
        .with_ao_rows(e, 1)
    }

    /// `rows` packed pairs per pp block, as whole blocks of the [`pair_grid`](ferric_tensors::contract::ladder::pair_grid).
    fn with_pp_rows(self, e: Extents, rows: usize) -> Self {
        Widths {
            pp_rows: block_rows(e.pairs, rows),
            ..self
        }
    }

    /// `rows` AO rows at once, at least [`AO_ROWS_MIN`] (or `naux`).
    fn with_ao_rows(self, e: Extents, rows: usize) -> Self {
        Widths {
            ao_rows: rows.max(AO_ROWS_MIN.min(e.naux)).max(1),
            ..self
        }
    }

    /// Whether the panels of `B_vv` and `T1` hold whole summation blocks.
    fn whole_sums(&self, e: Extents) -> bool {
        let block = |full: usize| full.min(GEMM_K_BLOCK);
        self.vv_rows >= block(e.naux) && self.t1_rows >= block(e.t1_rows)
    }

    /// The widths as the run record and its notices name them.
    fn describe(&self, what: &str, e: Extents) -> String {
        let panels = if self.whole_sums(e) {
            format!("sums in blocks of {GEMM_K_BLOCK}")
        } else {
            format!(
                "B_vv panels of {}, T1 panels of {}",
                self.vv_rows, self.t1_rows
            )
        };
        let mut rings = format!("ring batches of {}", self.k_batch);
        if self.k_block < RING_BLOCK_MAX {
            rings += &format!(" in blocks of {}", self.k_block);
        }
        format!(
            "{what}: {panels}, pp blocks of {} pairs, R panels of {}, {rings}",
            self.pp_rows, self.r_occ
        )
    }

    /// Which blocks the budget did not hold whole, so that a larger budget may
    /// differ in the last digits.
    fn not_whole(&self, e: Extents) -> Option<String> {
        let sums = format!("panels of a whole {GEMM_K_BLOCK}-row summation block");
        match (self.whole_sums(e), self.k_block == RING_BLOCK_MAX) {
            (true, true) => None,
            (false, true) => Some(format!("{sums} do not fit")),
            (false, false) => Some(format!("{sums} and whole blocks of ring k do not fit")),
            (true, false) => Some("whole blocks of ring k do not fit".to_string()),
        }
    }

    /// Whether a residual with `occ` first indices is formed in more than one
    /// panel.
    pub fn r_in_panels(&self, occ: usize) -> bool {
        self.r_occ < occ
    }
}

/// Past this many rows a disk panel buys no more GEMM efficiency (`K = 256`
/// for the `P` sums, a handful of `R` sweeps for the hh ladder), so the rest
/// of the budget goes to the pp-panel width instead.
const DISK_PANEL_ROWS_MAX: usize = 256;

/// With `B_vv` on disk too, the panel rows taken before the pp block grows:
/// most of the GEMM efficiency of `DISK_PANEL_ROWS_MAX`, and the memory
/// saved buys fewer passes over `B_vv`. What the pp block leaves over widens
/// them again.
pub const DISK_PANEL_ROWS_FIRST: usize = 64;

/// The pp block (packed pairs) that must be left for `B_vv` and `T1` panels of
/// a whole summation block: those cost at most `2 (64 + 64)` rows of the pp
/// block's size over panels of [`DISK_PANEL_ROWS_FIRST`], so at most a quarter
/// more passes over `B_vv`.
const PP_ROWS_FOR_WHOLE_BLOCKS: usize = 1024;

/// The narrowest pp block of many virtuals (packed pairs); fewer have the
/// narrower block of their [`pair_grid`](ferric_tensors::contract::ladder::pair_grid). Each block costs a pass over `B_vv`.
pub const PP_ROWS_MIN: usize = PAIR_BLOCK;

/// [`Widths::k_block`] when the ring blocks are those of the shape.
pub const RING_BLOCK_MAX: usize = MIN_FREE_EXTENT;

/// The blocks of first indices `k` the ring integrals `J_k` of `no` occupied
/// orbitals are formed in (`no` rows of the GEMM per `k`), at most `k_block`
/// each.
pub(crate) fn ring_grid(no: usize, k_block: usize) -> Grid {
    let block = Grid::of_items(no, no, MIN_FREE_EXTENT).block();
    Grid::new(no, block.min(k_block))
}

/// The ring `k` held at once at `w`: `k_batch` as whole blocks of
/// [`ring_grid`], so the batch moves no bit.
pub(crate) fn ring_batch(no: usize, w: &Widths) -> usize {
    ring_grid(no, w.k_block).whole(w.k_batch)
}

/// The fewest AO aux rows per integral-direct block of the RI setup: shells
/// cut by a block edge are computed twice.
const AO_ROWS_MIN: usize = 16;

/// What a run hands back, which fixes what it must hold: the channel energies
/// alone (MP2, MP3), or the `W` matrices of the resummations (OP-MP3), which
/// need the residual whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Second- and third-order energies by spin channel.
    Energies,
    /// `W^(2)` and `W^(3)` by spin channel.
    W,
}

/// What the planner must know of a third-order method.
pub trait ThirdOrderJob {
    /// The axes its widths cut.
    fn extents(&self) -> Extents;

    /// The whole-run plan at `w` WITHOUT its stores, assuming they end at
    /// `tiers` (parallel to the wants; missing ones in memory), and the stores
    /// in the order they leave memory. The virtual-pair factors (or the AO
    /// tensor they would come from) are the recomputable ones.
    fn plan(&self, w: Widths, budget_bytes: usize, tiers: &[Tier]) -> (MemoryPlan, Vec<StoreWant>);

    /// f64 read from and written to disk at `w` with every store on disk:
    /// what the widths trade against each other when they do not all fit.
    fn disk_traffic(&self, w: Widths) -> usize;
}

/// The plan of `job` at `w` with its stores decided under `policy` (silently,
/// [`decide_tier_dependent`]) and their tiers in the plan's order, or the
/// refusal. `disk_free`: free scratch bytes (`None`: assumed ample).
pub fn decide_third_order(
    job: &impl ThirdOrderJob,
    w: Widths,
    budget_bytes: usize,
    (policy, disk_free): (StoragePolicy, Option<u64>),
    notice: &mut dyn FnMut(&StoreWant, Tier),
) -> (MemoryPlan, Result<Vec<Tier>, FerricError>) {
    let plan_for = |t: &[Tier]| job.plan(w, budget_bytes, t);
    let (plan, r) = decide_tier_dependent(plan_for, policy, disk_free, notice);
    (plan, r.map(|r| r.iter().map(|r| r.tier).collect()))
}

/// A budget to fill under one storage policy, `B_vv` in memory if asked.
struct Room<'j, J> {
    job: &'j J,
    budget: usize,
    policy: StoragePolicy,
    b_vv_in_memory: bool,
}

impl<J: ThirdOrderJob> Room<'_, J> {
    fn fits(&self, w: Widths) -> bool {
        let on = (self.policy, None);
        let (_, r) = decide_third_order(self.job, w, self.budget, on, &mut |_, _| {});
        r.is_ok_and(|tiers| {
            !self.b_vv_in_memory
                || (self.job.plan(w, self.budget, &tiers).1)
                    .iter()
                    .zip(&tiers)
                    .all(|(want, &t)| !want.recomputable || t == Tier::Memory)
        })
    }

    /// Widen every one-stage width of `base` as far as the budget goes: the
    /// pp block (fewer passes over `B_vv`), the residual panel and the ring
    /// `k` batch, then the RI setup. The stages do not coexist, so none of
    /// them takes room from another.
    fn grow(&self, base: Widths) -> Widths {
        let e = self.job.extents();
        // Each block reads B_vv once: free from memory, not from disk.
        let widest = match self.policy {
            StoragePolicy::Disk => e.pairs,
            _ => Widths::full(e).pp_rows,
        };
        let pp = widest_fitting(widest, |r| self.fits(base.with_pp_rows(e, r)));
        let mut w = base.with_pp_rows(e, pp);
        if self.policy == StoragePolicy::Disk {
            // What the pp block could not use widens the disk panels.
            let full = Widths::full(e);
            let at = |r: usize| {
                let vv_rows = w.vv_rows.max(whole_blocks(r, full.vv_rows));
                Widths {
                    vv_rows,
                    t1_rows: w.t1_rows.max(whole_blocks(r, full.t1_rows)),
                    build_rows: vv_rows,
                    ..w
                }
            };
            let max = full.vv_rows.max(full.t1_rows).min(DISK_PANEL_ROWS_MAX);
            w = at(widest_fitting(max, |r| self.fits(at(r))));
        }
        self.grow_setup(self.grow_residual(w))
    }

    fn grow_k_batch(&self, w: Widths) -> Widths {
        let at = |k_batch| Widths { k_batch, ..w };
        at(widest_fitting(self.job.extents().occ, |k| self.fits(at(k))))
    }

    /// The residual panel and `k` batch: a residual formed whole gives the
    /// batch what is left; one in panels splits the room so that the passes
    /// over the stores read least (the widest panel on a tie).
    fn grow_residual(&self, w: Widths) -> Widths {
        let occ = self.job.extents().occ;
        if !w.r_in_panels(occ) {
            return self.grow_k_batch(w);
        }
        (1..occ)
            .rev()
            .map(|r_occ| Widths { r_occ, ..w })
            .filter(|&w| self.fits(w))
            .map(|w| self.grow_k_batch(w))
            .min_by_key(|&w| self.job.disk_traffic(w))
            .unwrap_or(w)
    }

    /// The RI setup: the dense AO tensor and `B_vv` built in one pass, or
    /// else the widest integral-direct block, then the most `B_vv` panels per
    /// pass over the integrals.
    fn grow_setup(&self, w: Widths) -> Widths {
        let e = self.job.extents();
        let naux = e.naux.max(1);
        let dense = Widths {
            ao_rows: naux,
            build_rows: naux,
            ..w
        };
        if self.fits(dense) {
            return dense;
        }
        let ao = widest_fitting(naux.min(MO_STREAM_CHUNK), |r| {
            self.fits(w.with_ao_rows(e, r))
        });
        let w = w.with_ao_rows(e, ao);
        let at = |panels: usize| Widths {
            build_rows: panels * w.vv_rows,
            ..w
        };
        at(widest_fitting(naux.div_ceil(w.vv_rows), |n| {
            self.fits(at(n))
        }))
    }
}

/// The widths of a run under `budget_bytes`, from the shape and the budget
/// alone (never the storage tier or the scratch room, so every tier computes
/// the same sums). The first of these that fits at its narrowest:
///
/// 1. Everything in memory, one panel per store.
/// 2. `B_vv` whole in memory and `T1` (cheap to stream) in disk panels, the
///    widest that fit; `R` whole.
/// 3. As 2, with `R` formed in panels and, if it is kept, on disk like its
///    packed pp ladder: `B_vv`, which the pp ladder reads once per block,
///    stays in memory as long as anything else can make room for it.
/// 4. `B_vv` in disk panels as well, of a row count common with `T1` (up to
///    [`DISK_PANEL_ROWS_FIRST`] before anything else grows): `R` whole or in
///    panels, whichever reads less from disk.
///
/// 2 to 4 are first tried with panels of at least one summation block
/// ([`GEMM_K_BLOCK`]), whose bits do not follow the budget; 4 only while that
/// leaves pp blocks of `PP_ROWS_FOR_WHOLE_BLOCKS` pairs.
///
/// Then the widths that one stage alone holds take what is left. If none of
/// them fits, the same with the ring block ([`Widths::k_block`]) halved until
/// one does. Below all of that, the narrowest plan of 4 (the store decision may
/// still fit it by recomputing `B_vv` in one panel).
pub fn third_order_widths<J: ThirdOrderJob>(job: &J, budget_bytes: usize) -> Widths {
    let whole = Grid::new(job.extents().occ, RING_BLOCK_MAX);
    std::iter::successors(Some(whole), Grid::halved)
        .find_map(|ring| widths_at(job, budget_bytes, ring.block()))
        .unwrap_or_else(|| Widths {
            k_block: 1,
            ..Widths::panels(job.extents(), (1, 1), 1)
        })
}

/// The widths of [`third_order_widths`] with ring blocks of at most `k_block`,
/// or `None` when none of its plans fits.
fn widths_at<J: ThirdOrderJob>(job: &J, budget_bytes: usize, k_block: usize) -> Option<Widths> {
    let e = job.extents();
    let room = |policy, b_vv_in_memory| Room {
        job,
        budget: budget_bytes,
        policy,
        b_vv_in_memory,
    };
    let memory = room(StoragePolicy::Memory, false);
    let full = Widths {
        k_block,
        ..Widths::full(e).narrowest(e)
    };
    if memory.fits(full) {
        return Some(memory.grow(full));
    }
    let t1_out = room(StoragePolicy::Auto, true);
    let disk = room(StoragePolicy::Disk, false);
    // `B_vv` in memory and `T1` in disk panels of at least `least` rows.
    let b_vv_held = |least: usize| {
        [e.occ, 1].into_iter().find_map(|r_occ| {
            let at = |r| Widths {
                k_block,
                ..Widths::panels(e, (e.naux, r), r_occ)
            };
            let t1 = || widest_fitting(e.t1_rows.min(DISK_PANEL_ROWS_MAX), |r| t1_out.fits(at(r)));
            t1_out.fits(at(least)).then(|| t1_out.grow(at(t1())))
        })
    };
    // Both in disk panels of at least `least` rows, the pp block no narrower
    // than `pp`.
    let on_disk = |least: usize, pp: usize| {
        let first = e.naux.max(e.t1_rows).min(DISK_PANEL_ROWS_FIRST.max(least));
        [e.occ, 1]
            .into_iter()
            .filter_map(|r_occ| {
                let at = |r| Widths {
                    k_block,
                    ..Widths::panels(e, (r, r), r_occ)
                };
                disk.fits(at(least))
                    .then(|| disk.grow(at(widest_fitting(first, |r| disk.fits(at(r))))))
            })
            .filter(|w| w.pp_rows >= pp)
            .min_by_key(|&w| job.disk_traffic(w))
    };
    let whole = || {
        let pp = PP_ROWS_FOR_WHOLE_BLOCKS.min(e.pairs);
        b_vv_held(GEMM_K_BLOCK).or_else(|| on_disk(GEMM_K_BLOCK, pp))
    };
    (e.naux > GEMM_K_BLOCK && e.t1_rows > GEMM_K_BLOCK)
        .then(whole)
        .flatten()
        .or_else(|| b_vv_held(1))
        .or_else(|| on_disk(1, 1))
}

/// What a run executes: its widths, its plan with the stores declared, and
/// their tiers in the plan's order.
pub struct Decided {
    /// [`third_order_widths`].
    pub widths: Widths,
    /// The plan, stores included.
    pub plan: MemoryPlan,
    /// Where each store lives.
    pub tiers: Vec<Tier>,
}

/// The widths of the numeric budget, with their stores placed in `live` bytes
/// under `on` (the policy and the free scratch bytes). Where they fit on no
/// tier, first the panels of `B_vv` and `T1` shrink to a block or two, which
/// moves no bits (a store whose one panel is all of it gains nothing from
/// disk); only then the widths are those of `live`. Recorded either way
/// ([`ferric_core::memory::choices`]); where a summation block is cut, with what
/// was short: the rest of the set budget, or live memory.
fn placed_widths<J: ThirdOrderJob>(
    job: &J,
    what: &str,
    numeric: BudgetResolution,
    live: usize,
    on: (StoragePolicy, Option<u64>),
) -> Result<Decided, FerricError> {
    use ferric_core::memory::choices;
    const SITE: &str = "third-order-widths";
    let e = job.extents();
    let widths = third_order_widths(job, numeric.bytes);
    let text = |w: Widths| w.describe(what, e);
    let decide = |widths: Widths| -> Result<Decided, FerricError> {
        let mut notice = |w: &StoreWant, t: Tier| move_notice(what, w, t);
        let (plan, tiers) = decide_third_order(job, widths, live, on, &mut notice);
        let tiers = tiers?;
        Ok(Decided {
            widths,
            plan,
            tiers,
        })
    };
    let shrunk = |blocks: usize| {
        let rows = |r: usize| r.min(blocks * GEMM_K_BLOCK);
        Widths {
            vv_rows: rows(widths.vv_rows),
            t1_rows: rows(widths.t1_rows),
            build_rows: rows(widths.vv_rows),
            ..widths
        }
        .with_ao_rows(e, 1)
    };
    for w in [widths, shrunk(2), shrunk(1)] {
        let Ok(run) = decide(w) else {
            continue;
        };
        match widths.not_whole(e) {
            None => choices::record(SITE, text(w), numeric),
            Some(why) => choices::record_narrowed(SITE, text(w), numeric, why),
        }
        return Ok(run);
    }
    let run = decide(third_order_widths(job, live))?;
    let Some(cut) = run.widths.not_whole(e) else {
        choices::record(SITE, text(run.widths), numeric);
        return Ok(run);
    };
    let what = format!("the arrays of {} ({cut})", text(widths));
    choices::record_short(SITE, text(run.widths), numeric, &what);
    Ok(run)
}

/// The run's decision. The widths come from the numeric budget
/// ([`ferric_core::memory::numeric_budget`]); where the stores live, and whether
/// the run is admitted, from `memory_budget_bytes` (or the resolved budget, and
/// what the global pool has left), the policy in force and the room in the
/// scratch directory. One notice per store that left memory and one warning per
/// width that fell short; free memory that holds the numeric budget's widths on
/// no tier narrows them, and says so. `what` names the method.
pub fn decide_run<J: ThirdOrderJob>(
    job: &J,
    what: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<Decided, FerricError> {
    decide_run_beside(job, what, memory_budget_bytes, 0)
}

/// [`decide_run`] beside `held` bytes the caller keeps of the same budget:
/// they come off the numeric budget and the live one alike, so the widths
/// still do not follow free memory.
pub(crate) fn decide_run_beside<J: ThirdOrderJob>(
    job: &J,
    what: &str,
    memory_budget_bytes: Option<usize>,
    held: usize,
) -> Result<Decided, FerricError> {
    let live = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    let live = live.saturating_sub(held);
    let live = ferric_core::memory::pool::global().map_or(live, |p| live.min(p.available_bytes()));
    let mut numeric = ferric_core::memory::resolve_numeric_budget(memory_budget_bytes);
    numeric.bytes = numeric.bytes.saturating_sub(held);
    let free = ferric_tensors::store::scratch::free_bytes(&scratch_dir());
    let on = (storage_policy()?, free);
    let run = placed_widths(job, what, numeric, live, on)?;
    let (widths, budget) = (run.widths, numeric.bytes);
    let full = Widths::full(job.extents());
    let warn = |part: &'static str, got: usize, want: usize, cost: &str| {
        if got < want {
            ferric_core::memory::warn_width_collapsed(part, got, want, budget, cost);
        }
    };
    warn(
        "third-order pp-ladder panel (packed virtual pairs)",
        widths.pp_rows,
        full.pp_rows,
        "narrower panels rebuild (ac|bd) in more, smaller GEMMs; same energy",
    );
    warn(
        "third-order residual panel (first occupied index)",
        widths.r_occ,
        full.r_occ,
        "each panel re-reads T1, B_vv and any stored pp ladder",
    );
    Ok(run)
}

/// AO aux rows held at once: the dense tensor, or one integral-direct block.
/// `recompute`: some `B_vv` is recomputed, which rules the dense tensor out.
pub(crate) fn ao_rows_held(naux: usize, w: Widths, recompute: bool) -> usize {
    if !recompute && w.ao_rows >= naux {
        naux
    } else {
        AoRows::direct_rows(w.ao_rows, naux)
    }
}

/// MO rows alive while one `B_vv` chunk is transformed from `held` AO rows at
/// a time: the chunk, and the block being copied into it when it takes
/// several.
fn mo_chunk_rows(naux: usize, held: usize) -> usize {
    let chunk = MO_STREAM_CHUNK.min(naux);
    chunk + if held < chunk { held } else { 0 }
}

/// What a `B_vv` producer holds beside its rows: its own two copies of the
/// `nbas × nv` virtual coefficients, and one worker's half-transformed and
/// transformed row.
fn vv_producer_elems(nbas: usize, nv: usize) -> usize {
    nv.saturating_mul(nbas.saturating_mul(3).saturating_add(nv))
}

/// Elements of the RI setup beside the metric's own factorization, for the
/// spins `(no, nv, tier of B_vv)`: `m`, the AO rows, and the larger of the
/// pass that dresses every `B_ov`/`B_oo` and one spin's `B_vv` build.
pub(crate) fn setup_elems(
    spins: &[(usize, usize, Tier)],
    (nbas, naux): (usize, usize),
    w: Widths,
) -> usize {
    let recompute = spins.iter().any(|s| s.2 == Tier::Recompute);
    let chunk = MO_STREAM_CHUNK.min(naux);
    let held = ao_rows_held(naux, w, recompute);
    // MO rows of a chunk, plus those of the block being copied into it.
    let part = held.min(chunk);
    let ov: usize = spins.iter().map(|s| s.0.saturating_mul(s.0 + s.1)).sum();
    let half: usize = spins.iter().map(|s| s.0.saturating_mul(nbas)).sum();
    let ov_pass = (chunk + part)
        .saturating_mul(ov)
        .saturating_add(part.saturating_mul(half));
    let vv_build = |&(_, nv, tier): &(usize, usize, Tier)| {
        if tier == Tier::Recompute {
            return 0; // produced on every read, not here
        }
        let whole = tier == Tier::Memory && w.vv_rows >= naux;
        let band = if whole { 0 } else { w.build_rows.min(naux) };
        (mo_chunk_rows(naux, held) + band)
            .saturating_mul(nv.saturating_mul(nv))
            .saturating_add(vv_producer_elems(nbas, nv))
    };
    let vv_build = spins.iter().map(vv_build).max().unwrap_or(0);
    naux.saturating_pow(2)
        .saturating_add(held.saturating_mul(nbas.saturating_pow(2)))
        .saturating_add(ov_pass.max(vv_build))
}

/// Elements the producers of the recomputed `B_vv` of `spins` hold for the
/// whole run: `L⁻¹`, one AO block, a chunk of MO rows and one dressed panel
/// (the producers run one at a time, but each keeps its own panel and
/// coefficients). 0 when
/// none is recomputed.
pub(crate) fn recompute_elems(
    spins: &[(usize, usize, Tier)],
    (nbas, naux): (usize, usize),
    w: Widths,
) -> usize {
    let nvv = |s: &&(usize, usize, Tier)| s.1.saturating_mul(s.1);
    let out: Vec<_> = spins.iter().filter(|s| s.2 == Tier::Recompute).collect();
    let Some(widest) = out.iter().map(&nvv).max() else {
        return 0;
    };
    let held = ao_rows_held(naux, w, true);
    let panels: usize = out.iter().map(nvv).sum();
    let own: usize = out.iter().map(|s| vv_producer_elems(nbas, s.1)).sum();
    naux.saturating_pow(2)
        .saturating_add(held.saturating_mul(nbas.saturating_pow(2)))
        .saturating_add(mo_chunk_rows(naux, held).saturating_mul(widest))
        .saturating_add(w.vv_rows.min(naux).saturating_mul(panels))
        .saturating_add(own)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::memory::BudgetSource;

    /// S22 #7 (adenine-thymine, aug-cc-pVDZ) as the closed-shell OP-MP3 job.
    const S22_7: crate::opmp3_closed_shell::CsOpmp3Shape =
        crate::opmp3_closed_shell::CsOpmp3Shape {
            no: 49,
            nv: 468,
            nbas: 536,
            naux: 1621,
        };

    /// Catches: what a caller leaves of an unset budget (live free memory)
    /// passed on as a set one, which sized the widths and was recorded as the
    /// user's.
    #[test]
    fn bytes_held_beside_a_run_come_off_the_numeric_budget() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool, NOMINAL_BUDGET_BYTES};
        let _slot = ferric_testkit::pool::UnsetBudget::acquire();
        let job = crate::opmp3_closed_shell::w_job(crate::opmp3_closed_shell::CsOpmp3Shape {
            no: 5,
            nv: 20,
            nbas: 25,
            naux: 90,
        });
        const HELD: usize = 1 << 20;
        let mut taken = Vec::new();
        for free in [1usize << 30, 1 << 31] {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(free));
            decide_run_beside(&job, "test", None, HELD).unwrap();
            let site = choices::snapshot()
                .into_iter()
                .find(|c| c.site == "third-order-widths")
                .expect("recorded");
            pool::clear_global();
            assert_eq!(site.budget.source, BudgetSource::Nominal);
            assert_eq!(site.budget.bytes, NOMINAL_BUDGET_BYTES - HELD);
            taken.push(site.chosen);
        }
        assert_eq!(taken[0], taken[1]);
    }

    /// The panels of `B_vv` and `T1` are whole summation blocks at every budget
    /// that holds one, so those sums do not follow the budget; two budgets here
    /// give different panels, and the widths of the wider one still run (on
    /// another tier) in less memory than they were chosen for.
    #[test]
    fn panel_rows_are_whole_blocks_and_outlive_the_memory_they_were_chosen_in() {
        assert_eq!(whole_blocks(300, 1000), 256);
        assert_eq!((whole_blocks(100, 1000), whole_blocks(0, 1000)), (100, 1));
        assert_eq!((whole_blocks(1000, 1000), whole_blocks(9, 5)), (1000, 5));
        let job = crate::opmp3_closed_shell::w_job(S22_7);
        let whole = |r: usize, full: usize| r == full || (r > 0 && r.is_multiple_of(GEMM_K_BLOCK));
        let (naux, oo) = (S22_7.naux, S22_7.no * S22_7.no);
        let mut seen = std::collections::BTreeSet::new();
        for gb in [5usize, 6, 8, 12, 24, 200] {
            let w = third_order_widths(&job, gb * 1_000_000_000);
            assert!(
                whole(w.vv_rows, naux) && whole(w.t1_rows, oo),
                "{gb}: {w:?}"
            );
            seen.insert((w.vv_rows, w.t1_rows));
        }
        assert!(seen.len() > 1, "vacuous: one panel height at every budget");
        // Below that budget a block does not fit, and the run says so.
        let tight = third_order_widths(&job, 4_000_000_000);
        assert!(!whole(tight.vv_rows, naux), "{tight:?}");
        // Chosen at 24 GB, placed in 24 and in 18: the smaller one moves stores
        // to disk and keeps every cut that could move a bit.
        let auto = (StoragePolicy::Auto, None);
        let chosen = third_order_widths(&job, 24_000_000_000);
        let held = |b| decide_third_order(&job, chosen, b, auto, &mut |_, _| {}).1;
        let tiers = held(24_000_000_000).expect("fits");
        assert!(tiers.iter().all(|&t| t == Tier::Memory), "{tiers:?}");
        assert!(held(18_000_000_000).is_err(), "vacuous: both fit");
        let numeric = BudgetResolution {
            bytes: 24_000_000_000,
            source: BudgetSource::Nominal,
        };
        let run = placed_widths(&job, "test", numeric, 18_000_000_000, auto).expect("runs");
        let w = run.widths;
        assert!(run.plan.peak_bytes() <= 18_000_000_000);
        assert!(run.tiers.iter().any(|&t| t != Tier::Memory));
        assert!(whole(w.vv_rows, naux) && whole(w.t1_rows, oo), "{w:?}");
        assert_eq!(
            (w.pp_rows, w.r_occ, w.k_batch),
            (chosen.pp_rows, chosen.r_occ, chosen.k_batch)
        );
        // The live widths there are other ones: reading them would show.
        assert_ne!(third_order_widths(&job, 18_000_000_000).pp_rows, w.pp_rows);
    }

    /// Free memory moves a width only as the last resort: while it holds the
    /// numeric budget's sums on some tier the run is not recorded as changed;
    /// 4 GB hold them on none, so the widths are those of 4 GB, recorded as
    /// changed by live memory.
    #[test]
    fn widths_that_free_memory_cuts_are_recorded_as_changed() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let job = crate::opmp3_closed_shell::w_job(S22_7);
        let numeric = BudgetResolution {
            bytes: 24_000_000_000,
            source: BudgetSource::Nominal,
        };
        let auto = (StoragePolicy::Auto, None);
        let at = |live: usize| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(live));
            let run = placed_widths(&job, "test", numeric, live, auto).expect("runs");
            let site = choices::snapshot()
                .into_iter()
                .find(|c| c.site == "third-order-widths")
                .expect("recorded");
            pool::clear_global();
            assert!(run.plan.peak_bytes() <= live);
            (run.widths, site)
        };
        let (kept, site) = at(18_000_000_000);
        assert_eq!(kept.not_whole(job.extents()), None);
        assert_eq!(site.changed, None);
        let live = 4_000_000_000;
        let (cut, site) = at(live);
        assert!(cut.not_whole(job.extents()).is_some(), "vacuous: {cut:?}");
        assert_eq!(cut, third_order_widths(&job, live));
        assert!(site.changed.is_some(), "{site:?}");
        // 4 GB left of a set 24 GB budget are left at every run of it.
        let set = BudgetResolution {
            source: BudgetSource::Explicit,
            ..numeric
        };
        pool::install_global(pool::MemoryPool::with_capacity_bytes(set.bytes));
        placed_widths(&job, "test", set, live, auto).expect("runs");
        let site = choices::snapshot().pop().expect("recorded");
        pool::clear_global();
        assert!(
            site.changed.is_none() && site.narrowed.is_some(),
            "{site:?}"
        );
    }

    /// Fifteen occupied orbitals are one ring block. A budget that holds no plan
    /// with it whole halves it until one fits, and the record names it; a budget
    /// that does keeps it. (Few auxiliary functions, so that the rings are the
    /// widest stage of the first two.)
    #[test]
    fn a_ring_block_that_does_not_fit_is_halved() {
        let job = crate::opmp3_closed_shell::w_job(crate::opmp3_closed_shell::CsOpmp3Shape {
            no: 15,
            nv: 90,
            nbas: 105,
            naux: 64,
        });
        let peak = |w: Widths| {
            let disk = (StoragePolicy::Disk, None);
            decide_third_order(&job, w, usize::MAX, disk, &mut |_, _| {})
                .0
                .peak_bytes()
        };
        let least = |k_block| Widths {
            k_block,
            ..Widths::panels(job.extents(), (1, 1), 1)
        };
        assert_eq!(ring_batch(15, &least(RING_BLOCK_MAX)), 15);
        let [whole, eight, four] = [RING_BLOCK_MAX, 8, 4].map(|b| peak(least(b)));
        assert!(whole > eight && eight > four, "{whole} {eight} {four}");
        let block_at = |bytes| third_order_widths(&job, bytes).k_block;
        assert_eq!(
            [whole, whole - 1, eight, eight - 1].map(block_at),
            [RING_BLOCK_MAX, 8, 8, 4]
        );
        let e = job.extents();
        let w = third_order_widths(&job, eight);
        assert!(w.describe("test", e).ends_with("in blocks of 8"));
        assert!(w
            .not_whole(e)
            .is_some_and(|why| why.contains("ring k do not fit")));
        let ample = third_order_widths(&job, usize::MAX);
        assert_eq!((ample.k_block, ample.not_whole(e)), (RING_BLOCK_MAX, None));
    }
}
