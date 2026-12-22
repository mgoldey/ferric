//! Widths and store decisions shared by the third-order doubles methods
//! (MP3 and the OP-MP3 family, closed shell and spin blocked).
//!
//! Such a method holds the dressed factors `B_oo`, `B_ov` and reads `B_vv`,
//! the first-order amplitudes `T1` and, when it needs it whole, the residual
//! `R` through [`ferric_tensors::store`]. It describes itself with
//! [`ThirdOrderJob`]: its extents, its memory plan at given widths, and what
//! those widths read from disk. [`third_order_widths`] then picks every width
//! from the shape and the budget alone (never the tier or the thread count),
//! and [`decide_third_order`] places the stores.

use crate::panel_contract::AoRows;
use crate::rimp2::MO_STREAM_CHUNK;
use ferric_core::memory::plan::{widest_fitting, MemoryPlan};
use ferric_core::FerricError;
use ferric_tensors::contract::ladder::PP_BLOCK_JOBS;
use ferric_tensors::store::{
    decide_tier_dependent, move_notice, scratch_dir, storage_policy, StoragePolicy, StoreWant, Tier,
};

/// Virtual pairs per pp block, in units of `nv`, beyond which a block with
/// `B_vv` in memory is not widened. A GEMM job covers pairs of one first
/// virtual, so past `PP_BLOCK_JOBS · nv` pairs a wider block has more jobs, not
/// larger ones; twice that is 32 jobs, the granularity that also bounds how many
/// run side by side. A disk or recompute policy forced under an ample budget
/// reads or rebuilds B_vv once per block (3 times in the case below). Benzene cation,
/// cc-pVDZ (nv 94, 8742 pairs), 4 threads: 11.4 s in blocks of 2881 pairs with
/// a 215 MB panel, 12.2 s as one block with 641 MB, 12.2 s in blocks of 689.
const PP_BLOCK_NV: usize = 2 * PP_BLOCK_JOBS;

/// Full extents of the axes a run is cut along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extents {
    /// Virtual pairs of the widest pp-ladder `W` (its rows).
    pub pairs: usize,
    /// The narrowest pp block of a wide run falls back to this when it is
    /// below [`PP_ROWS_MIN`] (the virtual count).
    pub nv: usize,
    /// Auxiliary functions.
    pub naux: usize,
    /// Rows of the longest `T1` store.
    pub t1_rows: usize,
    /// First occupied indices of the residual (the larger spin).
    pub occ: usize,
}

/// The widths of a run, functions of (shape, budget) only
/// ([`third_order_widths`]). `vv_rows` and `t1_rows` k-block sums; `pp_rows`,
/// `r_occ` and `k_batch` cut GEMMs by rows or columns, so all five may move
/// the last bits. `ao_rows` and `build_rows` never do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Widths {
    /// Packed virtual pairs per `W` panel of the pp ladder; full is all of
    /// them, or 32 `nv` when that is fewer.
    pub pp_rows: usize,
    /// Aux rows per `B_vv` panel: the k-block of the pp-ladder `W` and the
    /// ring `J_k` sums over `P`.
    pub vv_rows: usize,
    /// Occupied-pair rows per `T1` panel: the k-block of the hh ladder.
    pub t1_rows: usize,
    /// Ring `k` per `B_vv` pass: `J_k` of this many `k` is one GEMM
    /// (`M = k_batch·no`) per `B_vv` panel, so `B_vv` is read `⌈no /
    /// k_batch⌉` times in the rings of each residual panel.
    pub k_batch: usize,
    /// First indices `i` of the residual `R[i, j]` formed at once; the full
    /// extent forms it whole.
    pub r_occ: usize,
    /// AO aux rows `(P|μν)` held at once in the RI setup; `naux` holds the
    /// dense tensor, fewer are integral-direct blocks.
    pub ao_rows: usize,
    /// `B_vv` aux rows dressed per pass over the AO rows (a stored `B_vv`).
    pub build_rows: usize,
}

impl Widths {
    /// One panel per tensor: the all-in-memory arithmetic.
    pub fn full(extents: impl Into<Extents>) -> Self {
        let e = extents.into();
        let naux = e.naux.max(1);
        Widths {
            pp_rows: e.pairs.min(PP_BLOCK_NV.saturating_mul(e.nv)).max(1),
            vv_rows: naux,
            t1_rows: e.t1_rows.max(1),
            k_batch: e.occ.max(1),
            r_occ: e.occ.max(1),
            ao_rows: naux,
            build_rows: naux,
        }
    }

    /// `vv_rows` and `t1_rows` rows per panel (clamped to each store's
    /// extent), the residual in panels of `r_occ`, and every width that only
    /// one stage holds at its minimum ([`narrowest`](Self::narrowest)).
    pub fn panels(extents: impl Into<Extents>, (vv, t1): (usize, usize), r_occ: usize) -> Self {
        let e = extents.into();
        let full = Self::full(e);
        Widths {
            vv_rows: vv.clamp(1, full.vv_rows),
            t1_rows: t1.clamp(1, full.t1_rows),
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

    /// `rows` packed pairs per pp block, at least [`PP_ROWS_MIN`] (or `nv`).
    fn with_pp_rows(self, e: Extents, rows: usize) -> Self {
        Widths {
            pp_rows: rows.max(PP_ROWS_MIN.min(e.nv)).max(1),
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

/// The narrowest pp block (packed pairs; `nv` when that is fewer). Each block
/// costs a pass over `B_vv`.
pub const PP_ROWS_MIN: usize = 128;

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
    /// in the order they leave memory. The virtual-pair factors are the
    /// recomputable ones.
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
                let vv_rows = w.vv_rows.max(r.min(full.vv_rows));
                Widths {
                    vv_rows,
                    t1_rows: w.t1_rows.max(r.min(full.t1_rows)),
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
/// Then the widths that one stage alone holds take what is left. Below all of
/// them, the narrowest plan of 4 (the store decision may still fit it by
/// recomputing `B_vv` in one panel).
pub fn third_order_widths<J: ThirdOrderJob>(job: &J, budget_bytes: usize) -> Widths {
    let e = job.extents();
    let room = |policy, b_vv_in_memory| Room {
        job,
        budget: budget_bytes,
        policy,
        b_vv_in_memory,
    };
    let memory = room(StoragePolicy::Memory, false);
    let full = Widths::full(e).narrowest(e);
    if memory.fits(full) {
        return memory.grow(full);
    }
    let t1_out = room(StoragePolicy::Auto, true);
    let t1_max = e.t1_rows.min(DISK_PANEL_ROWS_MAX);
    for r_occ in [e.occ, 1] {
        let at = |r| Widths::panels(e, (e.naux, r), r_occ);
        if t1_out.fits(at(1)) {
            return t1_out.grow(at(widest_fitting(t1_max, |r| t1_out.fits(at(r)))));
        }
    }
    let disk = room(StoragePolicy::Disk, false);
    let first = e.naux.max(e.t1_rows).min(DISK_PANEL_ROWS_FIRST);
    [e.occ, 1]
        .into_iter()
        .filter_map(|r_occ| {
            let at = |r| Widths::panels(e, (r, r), r_occ);
            disk.fits(at(1))
                .then(|| disk.grow(at(widest_fitting(first, |r| disk.fits(at(r))))))
        })
        .min_by_key(|&w| job.disk_traffic(w))
        .unwrap_or_else(|| Widths::panels(e, (1, 1), 1))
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

/// The run's decision under `memory_budget_bytes` (or the resolved budget, and
/// what the global pool has left): the policy in force, the room in the
/// scratch directory, one notice per store that left memory and one warning
/// per width that fell short. `what` names the method in them.
pub fn decide_run<J: ThirdOrderJob>(
    job: &J,
    what: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<Decided, FerricError> {
    let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    let budget =
        ferric_core::memory::pool::global().map_or(budget, |p| budget.min(p.available_bytes()));
    let widths = third_order_widths(job, budget);
    let free = ferric_tensors::store::scratch::free_bytes(&scratch_dir());
    let on = (storage_policy()?, free);
    let (plan, tiers) =
        decide_third_order(job, widths, budget, on, &mut |w, t| move_notice(what, w, t));
    let tiers = tiers?;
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
    if (widths.vv_rows, widths.t1_rows) != (full.vv_rows, full.t1_rows) {
        warn(
            "third-order B_vv / T1 panel rows",
            widths.vv_rows.min(widths.t1_rows),
            full.vv_rows.max(full.t1_rows),
            "the P and (kl) sums are k-blocked by the panels: the last digits follow the \
             budget, never the storage tier",
        );
    }
    Ok(Decided {
        widths,
        plan,
        tiers,
    })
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
