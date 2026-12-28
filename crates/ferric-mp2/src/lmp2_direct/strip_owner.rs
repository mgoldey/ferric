//! Stage 3 under a rank stripe with DISJOINT strip ownership
//! ([`Eri3Pass::AuxMajor`](super::Eri3Pass::AuxMajor)).
//!
//! Without this every rank built the strips its own pair groups read from
//! aux-shell tasks over its own partners; partner sets span the chain, so the
//! ranks re-evaluated the same shell triples (summed 1.94x / 2.89x / 5.57x
//! the serial count at 2 / 3 / 6 ranks on C20 / 6-31G, eps 1e-4).
//!
//! Here the aux-shell tasks are the ones of the serial build (every occupied
//! of every rank, so the same slab axes and the same bits), and each task
//! has exactly one owner: a contiguous run of aux shells per rank, balanced
//! on the task's slab size with
//! [`contiguous_cost_split`](ferric_tensors::dist::contiguous_cost_split), a pure
//! function, so every rank knows every owner without talking. The owner
//! writes a task's rows into PARTIAL strips (the occupied's serial strip
//! restricted to the owner's aux shells). One ragged all-to-all per round
//! then sends rank `r`, for each occupied `i` its pairs read, the rows of
//! `i`'s strip on `r`'s own aux set and `r`'s own columns. The message needs
//! no header. The exchange moves UNITS `(i, sp)`, `sp` running over the
//! serial aux set of `i`, i-major; unit `(i, sp)` is sent by the owner of
//! `sp` to every `r` with `sp` in `aux_ext_r[i]`, as an
//! `(n_sp × |virt_ext_r[i]|)` row-major block. For sender `s` and receiver
//! `r` a round's message is its units in order, those `s` owns and `r`
//! reads. A receiver's strip has the shape it had before and the serial
//! strip's values: entries are copied, never recomputed, so every (shell
//! triple) is evaluated once over the job.
//!
//! Rounds ([`plan_rounds`]): contiguous runs of units. Occupieds are grouped
//! whole while a round's largest per-rank send and receive stay within the
//! cap (about an eighth of the largest per-rank total, within the stage-3
//! exchange allowance and MPI's int count); an occupied larger than the cap
//! alone is split by aux shell across rounds of its own, so only a single
//! aux shell's block can exceed the cap (the same floor as one aux-shell task
//! in [`run_aux_tasks`](super::run_aux_tasks)). The rounds must be identical
//! on every rank, or a receiver decodes a layout its sender did not pack:
//! the allowance depends on the rank's own strips, so the ranks take the
//! SMALLEST one (an all-reduce min), derive the rounds from the same maps,
//! and compare a hash of the plan (min == max) before the first exchange.
//!
//! Memory: while the tasks build, a rank's partial strips beside the
//! coefficient blocks every rank replicates (dropped before the exchange);
//! while it exchanges, its partial strips, its held strips (allocated in the
//! round that first fills them while its partial strips are freed once
//! packed), and one round's send and receive buffers. The plan bounds both
//! phases against the memory budget and the ranks refuse together, before
//! any partial strip is allocated, when one of them cannot fit; the
//! coefficient blocks are sized from the maps and voted on before they are
//! built. The round buffers stay within the agreed exchange allowance (the
//! scratch cap, or less beside the strips) EXCEPT a round of one aux shell's
//! block: that block is indivisible here, so it is the documented floor and
//! may exceed the scratch cap. It is admitted only when a memory budget
//! holds it beside the strips; ungated, the scratch cap is the only budget,
//! and a floor over it is refused on every rank before any strip exists
//! (`stage3_admits`).
//!
//! Prototype: `scripts/prototypes/mpi_lmp2_strip_owner_proto.py` (fake ranks:
//! each piece built once, tasks == serial, strips bit-identical; at C20 at
//! most ~75 MiB received per rank against 3.3M / 6.5M / 15.8M shell triples
//! saved at 2 / 3 / 6 ranks).

use std::ops::Range;
use std::sync::Mutex;
use std::time::Instant;

use ferric_core::error::FerricError;

use super::{
    attach_strips, aux_own_coeffs, aux_shell_occupieds, aux_tasks, own_coeffs_bytes, run_aux_tasks,
    shell_funcs, sorted_union, strip_heap_bytes, BatchCtx, BatchOut, DirectStats, RankStripe,
    Strip,
};

/// Per rank, per occupied: the extended aux shells and virtuals of that
/// rank's partners (empty for an occupied the rank never fits).
type ExtSets = (Vec<Vec<usize>>, Vec<Vec<usize>>);

fn extended(
    partners: &[Vec<usize>],
    (aux_dom, virt_dom): (&[Vec<usize>], &[Vec<usize>]),
) -> ExtSets {
    let aux = partners
        .iter()
        .map(|p| sorted_union(p.iter().map(|&j| aux_dom[j].iter().copied())))
        .collect();
    let vir = partners
        .iter()
        .map(|p| sorted_union(p.iter().map(|&j| virt_dom[j].iter().copied())))
        .collect();
    (aux, vir)
}

/// Stage 3's memory limits under a rank stripe.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stage3Budget {
    /// [`DirectConfig::scratch_budget_bytes`](super::DirectConfig::scratch_budget_bytes)
    /// as configured: the task scratch and the exchange buffers stay within
    /// it, but for one indivisible unit (one aux-shell task; one round of a
    /// single aux shell's block), which may exceed it. An exchange round over
    /// it is admitted only against [`Self::total`] (module doc).
    pub(super) scratch: usize,
    /// The memory budget of the solve gate, which this rank's strips and
    /// buffers must fit together (`None`: ungated).
    pub(super) total: Option<usize>,
}

/// One exchange round: the units `[u0, u1)` it moves (flattened, i-major).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Round {
    pub(super) units: (usize, usize),
    /// Largest per-rank send or receive total of the round (f64 elements).
    pub(super) max_count: usize,
    /// This rank's send and receive totals (f64 elements).
    pub(super) mine: (usize, usize),
}

/// The round under construction: per-rank send and receive totals.
struct Open {
    send: Vec<usize>,
    recv: Vec<usize>,
    lo: usize,
}

impl Open {
    fn fits(&self, add_s: &[usize], add_r: &[usize], cap: usize) -> bool {
        self.send.iter().zip(add_s).all(|(a, b)| a + b <= cap)
            && self.recv.iter().zip(add_r).all(|(a, b)| a + b <= cap)
    }

    fn add(&mut self, add_s: &[usize], add_r: &[usize]) {
        self.send.iter_mut().zip(add_s).for_each(|(a, b)| *a += b);
        self.recv.iter_mut().zip(add_r).for_each(|(a, b)| *a += b);
    }

    /// Close `[lo, hi)` as a round (nothing when it is empty).
    fn close(&mut self, hi: usize, me: usize, rounds: &mut Vec<Round>) {
        if self.lo < hi {
            let max_count = self
                .send
                .iter()
                .chain(&self.recv)
                .copied()
                .max()
                .unwrap_or(0);
            rounds.push(Round {
                units: (self.lo, hi),
                max_count,
                mine: (self.send[me], self.recv[me]),
            });
        }
        self.lo = hi;
        self.send.fill(0);
        self.recv.fill(0);
    }
}

/// Dense per-rank send/receive increments of unit `k` of occupied `i`, added
/// into `(s, r)` (`unit` fills `flows` with `(receiver, f64 count)` and
/// returns the sender).
fn add_unit(
    unit: &impl Fn(usize, usize, &mut Vec<(usize, usize)>) -> usize,
    (i, k): (usize, usize),
    flows: &mut Vec<(usize, usize)>,
    (s, r): (&mut [usize], &mut [usize]),
) {
    let sender = unit(i, k, flows);
    for &(to, c) in flows.iter() {
        s[sender] += c;
        r[to] += c;
    }
}

/// The largest per-rank send or receive total over the whole exchange
/// (f64 elements). `units[i]` is occupied `i`'s unit count.
pub(super) fn traffic_most(
    units: &[usize],
    size: usize,
    unit: &impl Fn(usize, usize, &mut Vec<(usize, usize)>) -> usize,
) -> usize {
    let (mut send, mut recv) = (vec![0usize; size], vec![0usize; size]);
    let mut flows = Vec::new();
    for (i, &n) in units.iter().enumerate() {
        for k in 0..n {
            add_unit(unit, (i, k), &mut flows, (&mut send, &mut recv));
        }
    }
    send.iter().chain(&recv).copied().max().unwrap_or(0)
}

/// The exchange rounds (module doc): runs of whole occupieds while the
/// round's largest per-rank send and receive stay within `cap` elements; an
/// occupied over `cap` by itself is split by unit into rounds of its own (a
/// single unit over `cap` goes alone). Holds O(ranks) counters, never a
/// per-occupied traffic matrix. A pure function of its inputs, so ranks that
/// pass the same maps and `cap` get the same rounds.
pub(super) fn plan_rounds(
    units: &[usize],
    size: usize,
    me: usize,
    cap: usize,
    unit: &impl Fn(usize, usize, &mut Vec<(usize, usize)>) -> usize,
) -> Vec<Round> {
    let mut rounds = Vec::new();
    let mut open = Open {
        send: vec![0; size],
        recv: vec![0; size],
        lo: 0,
    };
    let (mut add_s, mut add_r) = (vec![0usize; size], vec![0usize; size]);
    let mut flows = Vec::new();
    let mut u = 0usize;
    for (i, &n) in units.iter().enumerate() {
        add_s.fill(0);
        add_r.fill(0);
        for k in 0..n {
            add_unit(unit, (i, k), &mut flows, (&mut add_s, &mut add_r));
        }
        if add_s.iter().chain(&add_r).all(|&x| x <= cap) {
            if !open.fits(&add_s, &add_r, cap) {
                open.close(u, me, &mut rounds);
            }
            open.add(&add_s, &add_r);
            u += n;
            continue;
        }
        // Larger than a round by itself: split it by unit.
        open.close(u, me, &mut rounds);
        for k in 0..n {
            add_s.fill(0);
            add_r.fill(0);
            add_unit(unit, (i, k), &mut flows, (&mut add_s, &mut add_r));
            if !open.fits(&add_s, &add_r, cap) {
                open.close(u, me, &mut rounds);
            }
            open.add(&add_s, &add_r);
            u += 1;
        }
    }
    open.close(u, me, &mut rounds);
    if rounds.is_empty() {
        rounds.push(Round {
            units: (0, 0),
            max_count: 0,
            mine: (0, 0),
        });
    }
    rounds
}

/// FNV-1a over the cap and the round boundaries: equal on two ranks iff (up
/// to a hash collision) their plans are.
fn plan_hash(cap: usize, rounds: &[Round]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let words = [cap, rounds.len()]
        .into_iter()
        .chain(rounds.iter().flat_map(|r| [r.units.0, r.units.1]));
    for w in words {
        for b in (w as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Round size (f64 elements): an eighth of the largest per-rank total, so
/// the transport buffers stay a fraction of the strips a rank holds, within
/// the SMALLEST rank's exchange allowance (send + receive, 16 bytes per
/// element) and MPI's int count.
fn round_cap(most: usize, smallest_allowance: usize) -> usize {
    let hard = (smallest_allowance / 16).clamp(1, (i32::MAX as usize) / 2);
    most.div_ceil(EXCHANGE_ROUNDS).clamp(1, hard)
}

/// Target number of exchange rounds (see [`round_cap`]).
const EXCHANGE_ROUNDS: usize = 8;

// See `override_strip_exchange_budget`.
static EXCHANGE_BUDGET_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test-only: plan this process's strip exchange rounds as if its exchange
/// allowance were `bytes` (`None`: the real one). It MAY differ by rank: that
/// is the rank-dependent budget the round planner must agree on.
#[doc(hidden)]
pub fn override_strip_exchange_budget(bytes: Option<usize>) {
    EXCHANGE_BUDGET_OVERRIDE.store(bytes.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// Largest bytes of strips live at once over the exchange: occupied `i`'s
/// partial strip lives until the round that packs its last unit, its held
/// strip from the round that receives its first, in occupied order, so at
/// any time the live strips are within `P_{>=i} + H_{<=i}` for some `i`.
fn strips_peak(partial: &[usize], held: &[usize]) -> usize {
    let mut after: usize = partial.iter().sum();
    let mut before = 0usize;
    let mut peak = after;
    for (p, h) in partial.iter().zip(held) {
        before += h;
        peak = peak.max(after + before);
        after -= p;
    }
    peak
}

/// Stage 3's largest live bytes on one rank, over its two phases.
#[derive(Debug, Clone, Copy)]
struct Stage3Live {
    /// The strips at once over the exchange ([`strips_peak`]).
    live_strips: usize,
    /// The largest round's send and receive buffers.
    buffers: usize,
    /// The partial strips the rank builds.
    partial: usize,
    /// The replicated coefficient blocks its tasks read.
    coeffs: usize,
}

/// The rank's peak: while its tasks build, the partial strips beside the
/// coefficient blocks (the task scratch gets what the budget leaves); while
/// it exchanges, the strips beside one round's buffers (the coefficients are
/// dropped before the first round is packed).
fn stage3_peak(l: Stage3Live) -> usize {
    (l.partial + l.coeffs).max(l.live_strips + l.buffers)
}

/// Whether this rank's stage 3 is admitted, given the AGREED exchange
/// allowance (the smallest rank's, which the rounds were planned within)
/// and the memory budget. A round of several units keeps its buffers within
/// the allowance (its per-rank send and receive are each within the cap, a
/// sixteenth of it); only a round of one aux shell's block, which the
/// planner cannot split, can exceed it. With a memory budget that floor is
/// charged there beside everything else (the peak); without one the
/// allowance, the scratch cap, is the only budget there is, so a floor over
/// it is refused.
fn stage3_admits(l: Stage3Live, allowance: usize, total: Option<usize>) -> bool {
    match total {
        Some(b) => stage3_peak(l) <= b,
        None => l.buffers <= allowance,
    }
}

/// The rounds every rank agrees on (module doc) with the agreed exchange
/// allowance they were planned within (bytes), or the same error on every
/// rank. Collective.
fn agreed_rounds(
    pctx: &ferric_core::parallel::ParallelContext,
    units: &[usize],
    unit: &impl Fn(usize, usize, &mut Vec<(usize, usize)>) -> usize,
    allowance: usize,
) -> Result<(Vec<Round>, usize), FerricError> {
    let allowance = match EXCHANGE_BUDGET_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => allowance,
        b => b,
    };
    let (_, smallest) = pctx.all_reduce_extremes(allowance.min(1 << 52) as f64);
    let cap = round_cap(traffic_most(units, pctx.size, unit), smallest as usize);
    let rounds = plan_rounds(units, pctx.size, pctx.rank, cap, unit);
    let h = plan_hash(cap, &rounds) & ((1 << 52) - 1);
    let (hi, lo) = pctx.all_reduce_extremes(h as f64);
    if hi != lo {
        return Err(FerricError::General(format!(
            "lmp2_direct: ranks planned different strip exchange rounds (plan hashes {lo} .. \
             {hi}, {} rounds here at cap {cap})",
            rounds.len()
        )));
    }
    // The plan is the same everywhere, so every rank refuses alike.
    if let Some(r) = rounds.iter().find(|r| r.max_count > i32::MAX as usize) {
        return Err(FerricError::General(format!(
            "lmp2_direct: strip exchange round {:?} moves {} values to or from one rank, over \
             MPI's int count; one aux shell's strip block is that large",
            r.units, r.max_count
        )));
    }
    Ok((rounds, smallest as usize))
}

/// The unit range of occupied `i` inside the round `(u0, u1)` (relative to
/// `i`'s first unit `off[i]`).
fn span(off: &[usize], i: usize, (u0, u1): (usize, usize)) -> Range<usize> {
    let (a, b) = (off[i].max(u0), off[i + 1].min(u1));
    if a < b {
        a - off[i]..b - off[i]
    } else {
        0..0
    }
}

/// Stage 3 with one owner per aux-shell task (module doc). Returns this
/// rank's strips (its own partners' shape) as [`BatchOut`]s carrying the
/// owned tasks' counters, so the summed counters over ranks are the serial
/// ones.
pub(super) fn owned_aux_major_pass(
    ctx: &BatchCtx<'_>,
    stripe: &RankStripe,
    doms: (&[Vec<usize>], &[Vec<usize>]),
    budget: Stage3Budget,
    stats: &mut DirectStats,
) -> Result<Vec<BatchOut>, FerricError> {
    let pctx = stripe.ctx;
    let (me, size) = (pctx.rank, pctx.size);
    let no = ctx.c_occ.ncols();
    let (naux, nv) = (ctx.dfbs.nbasis(), ctx.spaces.nv);
    let (dims_df, offs_df) = (ctx.dfbs.shell_dims(), ctx.dfbs.shell_offsets());

    // The serial build's maps: every rank's partners together.
    let all_partners: Vec<Vec<usize>> = (0..no)
        .map(|i| sorted_union(stripe.partners_all.iter().map(|p| p[i].iter().copied())))
        .collect();
    let (g_aux, g_vir) = extended(&all_partners, doms);
    let gctx = BatchCtx {
        aux_ext: &g_aux,
        virt_ext: &g_vir,
        ..*ctx
    };
    let local: Vec<ExtSets> = stripe
        .partners_all
        .iter()
        .map(|p| extended(p, doms))
        .collect();
    let (my_aux, my_vir) = &local[me];

    // Task ownership: contiguous aux shells by slab size. The coefficient
    // blocks every rank replicates are sized from the maps and voted on
    // before they are built; they stay live beside the partial strips while
    // the tasks run.
    let coeffs: usize = (0..no).map(|i| own_coeffs_bytes(&gctx, i)).sum();
    let coeffs_fit = budget.total.is_none_or(|b| coeffs <= b);
    if !pctx.all_true(coeffs_fit, "LMP2 strip owner: the coefficients fit") {
        return Err(FerricError::MemoryExhausted(format!(
            "lmp2_direct: the stage-3 coefficient blocks ({:.3} GB, every occupied on every \
             rank) are over {} memory budget; raise [memory] budget_gb / \
             FERRIC_MEM_BUDGET_GB",
            coeffs as f64 / 1e9,
            if coeffs_fit {
                "another rank's"
            } else {
                "this rank's"
            }
        )));
    }
    let own = aux_own_coeffs(&gctx, stats);
    let occs = aux_shell_occupieds(&gctx);
    let tasks = aux_tasks(&gctx, &own, &occs);
    let cost: Vec<f64> = tasks
        .iter()
        .map(|(shells, _, ax)| {
            let np: usize = shells.iter().map(|&p| dims_df[p]).sum();
            (np * ax.nsf * ax.nnf) as f64
        })
        .collect();
    let cuts = ferric_tensors::dist::contiguous_cost_split(&cost, size);
    let mut owner_of = vec![usize::MAX; ctx.dfbs.nshells()];
    for (r, run) in cuts.windows(2).enumerate() {
        for t in &tasks[run[0]..run[1]] {
            t.0.iter().for_each(|&p| owner_of[p] = r);
        }
    }
    // This rank's strips: the partial ones it builds, the ones its pairs read.
    let partial_bytes: Vec<usize> = (0..no)
        .map(|i| {
            let rows: usize = g_aux[i]
                .iter()
                .filter(|&&sp| owner_of[sp] == me)
                .map(|&sp| dims_df[sp])
                .sum();
            if rows == 0 {
                0
            } else {
                strip_heap_bytes(rows, g_vir[i].len(), naux, nv)
            }
        })
        .collect();
    let held_bytes: Vec<usize> = (0..no)
        .map(|i| {
            if stripe.needed[i] {
                let rows: usize = my_aux[i].iter().map(|&sp| dims_df[sp]).sum();
                strip_heap_bytes(rows, my_vir[i].len(), naux, nv)
            } else {
                0
            }
        })
        .collect();
    let partial_total: usize = partial_bytes.iter().sum();
    let live_strips = strips_peak(&partial_bytes, &held_bytes);

    // The exchange plan, agreed before any strip exists.
    let in_set = |set: &[usize], sp: usize| set.binary_search(&sp).is_ok();
    let units: Vec<usize> = g_aux.iter().map(Vec::len).collect();
    let unit = |i: usize, k: usize, out: &mut Vec<(usize, usize)>| -> usize {
        let sp = g_aux[i][k];
        out.clear();
        for (r, (aux_r, vir_r)) in local.iter().enumerate() {
            if in_set(&aux_r[i], sp) {
                out.push((r, dims_df[sp] * vir_r[i].len()));
            }
        }
        owner_of[sp]
    };
    let left = |used: usize| {
        budget.total.map_or(budget.scratch, |b| {
            budget.scratch.min(b.saturating_sub(used))
        })
    };
    let (rounds, allowance) = agreed_rounds(&pctx, &units, &unit, left(live_strips))?;
    let buffers = rounds
        .iter()
        .map(|r| 8 * (r.mine.0 + r.mine.1))
        .max()
        .unwrap_or(0);
    let live = Stage3Live {
        live_strips,
        buffers,
        partial: partial_total,
        coeffs,
    };
    let peak = stage3_peak(live);
    let fits = stage3_admits(live, allowance, budget.total);
    if !pctx.all_true(fits, "LMP2 strip owner: the strips fit") {
        let gb = |b: usize| b as f64 / 1e9;
        return Err(FerricError::MemoryExhausted(match budget.total {
            None if !fits => format!(
                "lmp2_direct: rank {me}'s largest strip exchange round needs {buffers} bytes \
                 of send and receive buffers, over the {allowance}-byte exchange allowance \
                 (the stage-3 scratch cap, agreed over the ranks); a round over it moves one \
                 aux shell's block, which cannot be split, and no memory budget admits it \
                 beside the strips; raise DirectConfig::scratch_budget_bytes"
            ),
            Some(b) if !fits => format!(
                "lmp2_direct: rank {me}'s stage-3 peak ({:.3} GB) is over the memory budget \
                 of {:.3} GB: while building, {:.3} GB of partial strips beside {:.3} GB of \
                 coefficient blocks; while exchanging, {:.3} GB of strips at most at once \
                 ({:.3} GB it reads) beside its largest round's buffers ({:.3} GB); raise \
                 [memory] budget_gb / FERRIC_MEM_BUDGET_GB or run on more ranks",
                gb(peak),
                gb(b),
                gb(partial_total),
                gb(coeffs),
                gb(live_strips),
                gb(held_bytes.iter().sum()),
                gb(buffers),
            ),
            _ => "lmp2_direct: another rank's stage-3 strips and exchange buffers are over \
                  its budget"
                .to_string(),
        }));
    }

    // Partial strips: the serial strip on this rank's shells only.
    let partial: Vec<Mutex<Strip>> = (0..no)
        .map(|i| {
            let mine: Vec<usize> = g_aux[i]
                .iter()
                .copied()
                .filter(|&sp| owner_of[sp] == me)
                .collect();
            if mine.is_empty() {
                Strip::absent()
            } else {
                Strip::zeros(shell_funcs(ctx.dfbs, &mine), g_vir[i].clone(), naux, nv)
            }
        })
        .map(Mutex::new)
        .collect();
    // The tasks run beside the partial strips and the coefficient blocks
    // (the held strips come later); the scratch gets what those leave, which
    // sets only how many tasks run at once.
    let mut out = run_aux_tasks(
        &gctx,
        &own,
        &partial,
        &tasks[cuts[me]..cuts[me + 1]],
        left(partial_total + coeffs).max(1),
        stats,
    );
    drop(tasks);
    drop(own);
    let mut partial: Vec<Strip> = partial
        .into_iter()
        .map(|m| m.into_inner().expect("strip lock"))
        .collect();

    // This rank's strips, in the shape its own pairs read, allocated in the
    // round that first fills them (a partial strip is freed once its last
    // unit is packed, so the held strips grow while the partial ones shrink).
    let mut off = vec![0usize; no + 1];
    for i in 0..no {
        off[i + 1] = off[i] + units[i];
    }
    let mut mine: Vec<Option<Strip>> = (0..no).map(|_| None).collect();
    // A layout mismatch is recorded, not returned: every rank still joins
    // every round, and the ranks fail together after the last one.
    let mut bad: Option<String> = None;
    let t_x = Instant::now();
    let mut sent = 0usize;
    for round in &rounds {
        let (u0, u1) = round.units;
        let occ = off.partition_point(|&o| o <= u0).saturating_sub(1)
            ..off[..no].partition_point(|&o| o < u1);
        let mut send = Vec::with_capacity(round.mine.0);
        let mut counts = vec![0usize; size];
        for (r, (aux_r, vir_r)) in local.iter().enumerate() {
            let at = send.len();
            for i in occ.clone() {
                let p = &partial[i];
                let values = p.values();
                for &sp in &g_aux[i][span(&off, i, round.units)] {
                    if owner_of[sp] != me || !in_set(&aux_r[i], sp) {
                        continue;
                    }
                    for f in offs_df[sp]..offs_df[sp] + dims_df[sp] {
                        let row = values.row(p.row_pos[f]);
                        send.extend(vir_r[i].iter().map(|&a| row[p.col_pos[a]]));
                    }
                }
            }
            counts[r] = send.len() - at;
            if r != me {
                sent += 8 * counts[r];
            }
        }
        if send.len() != round.mine.0 && bad.is_none() {
            bad = Some(format!(
                "lmp2_direct: rank {me} packed {} strip values for round {:?}, the plan {}",
                send.len(),
                round.units,
                round.mine.0
            ));
        }
        for i in occ.clone() {
            if off[i] < off[i + 1] && off[i + 1] <= u1 {
                partial[i] = Strip::absent();
            }
        }
        let (recv, at) = pctx.all_to_all_v(&send, &counts)?;
        drop(send);
        for i in occ.clone() {
            if stripe.needed[i] && u0 <= off[i] && off[i] < u1 {
                let rows = shell_funcs(ctx.dfbs, &my_aux[i]);
                mine[i] = Some(Strip::zeros(rows, my_vir[i].clone(), naux, nv));
            }
        }
        for s in 0..size {
            let piece = &recv[at[s]..at[s + 1]];
            let mut k = 0usize;
            for i in occ.clone() {
                let Some(st) = mine[i].as_mut() else { continue };
                let ncol = st.cols.len();
                for &sp in &g_aux[i][span(&off, i, round.units)] {
                    if owner_of[sp] != s || !in_set(&my_aux[i], sp) {
                        continue;
                    }
                    for f in offs_df[sp]..offs_df[sp] + dims_df[sp] {
                        if let Some(vals) = piece.get(k..k + ncol) {
                            let row = st.row_pos[f];
                            st.values_mut()
                                .row_mut(row)
                                .as_slice_mut()
                                .expect("strip rows are contiguous")
                                .copy_from_slice(vals);
                        }
                        k += ncol;
                    }
                }
            }
            if k != piece.len() && bad.is_none() {
                bad = Some(format!(
                    "lmp2_direct: strip message from rank {s} has {} values, the layout {k}",
                    piece.len()
                ));
            }
        }
    }
    // Occupieds this rank reads with no unit at all (an empty aux set).
    for (i, slot) in mine.iter_mut().enumerate() {
        if stripe.needed[i] && slot.is_none() {
            let rows = shell_funcs(ctx.dfbs, &my_aux[i]);
            *slot = Some(Strip::zeros(rows, my_vir[i].clone(), naux, nv));
        }
    }
    if !pctx.all_true(bad.is_none(), "LMP2 strip owner: the received strips") {
        return Err(FerricError::General(bad.unwrap_or_else(|| {
            "lmp2_direct: another rank's strip exchange did not match its plan".to_string()
        })));
    }
    stats.t_strip_exchange_s += t_x.elapsed().as_secs_f64();
    stats.strip_exchange_bytes += sent;
    stats.strip_exchange_rounds += rounds.len();
    let built: Vec<(usize, Strip)> = mine
        .into_iter()
        .enumerate()
        .filter_map(|(i, s)| s.map(|s| (i, s)))
        .collect();
    attach_strips(&mut out, built);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        plan_hash, plan_rounds, round_cap, stage3_admits, stage3_peak, strips_peak, traffic_most,
        Round, Stage3Live,
    };

    /// The planner this module had before the unit split: whole occupieds,
    /// `elems[i][s][r]` = what `s` sends `r` for `i` (an occupied over `cap`
    /// goes alone). The reference the unit planner must reproduce whenever no
    /// occupied exceeds the cap.
    fn dense_rounds(elems: &[Vec<Vec<usize>>], cap: usize) -> Vec<(usize, usize)> {
        let no = elems.len();
        let size = elems.first().map_or(0, |e| e.len());
        let mut rounds = Vec::new();
        let (mut lo, mut send, mut recv) = (0, vec![0usize; size], vec![0usize; size]);
        for (i, m) in elems.iter().enumerate() {
            let over = (0..size).any(|s| send[s] + m[s].iter().sum::<usize>() > cap)
                || (0..size).any(|r| recv[r] + (0..size).map(|s| m[s][r]).sum::<usize>() > cap);
            if over && lo < i {
                rounds.push((lo, i));
                lo = i;
                send.iter_mut().for_each(|x| *x = 0);
                recv.iter_mut().for_each(|x| *x = 0);
            }
            for s in 0..size {
                for r in 0..size {
                    send[s] += m[s][r];
                    recv[r] += m[s][r];
                }
            }
        }
        if lo < no || no == 0 {
            rounds.push((lo, no));
        }
        rounds
    }

    /// `elems[i][s][r]` as units: occupied `i` has one unit per sender `s`
    /// (unit `k` is sent by rank `k`).
    fn as_units(
        elems: &[Vec<Vec<usize>>],
    ) -> (
        Vec<usize>,
        impl Fn(usize, usize, &mut Vec<(usize, usize)>) -> usize + '_,
    ) {
        let size = elems.first().map_or(0, |e| e.len());
        let unit = move |i: usize, k: usize, out: &mut Vec<(usize, usize)>| {
            out.clear();
            out.extend(elems[i][k].iter().copied().enumerate());
            k
        };
        (vec![size; elems.len()], unit)
    }

    /// Occupied `i`'s unit `k` occupies flat unit `offs[i] + k`; turn unit
    /// rounds back into occupied rounds (valid when no occupied is split).
    fn occupied_rounds(rounds: &[Round], per_occ: usize) -> Vec<(usize, usize)> {
        rounds
            .iter()
            .map(|r| (r.units.0 / per_occ, r.units.1 / per_occ))
            .collect()
    }

    fn elems(per_i: &[usize], size: usize) -> Vec<Vec<Vec<usize>>> {
        per_i.iter().map(|&e| vec![vec![e; size]; size]).collect()
    }

    /// The review's case: one rank, per-occupied payloads [2, 1, 1, 32]. Caps
    /// 2 and 3 give the same NUMBER of rounds but different boundaries, so
    /// comparing counts (the old cross-rank check) cannot tell two ranks'
    /// plans apart and a receiver would decode a layout its sender did not
    /// pack. The plan hash does tell them apart.
    #[test]
    fn rounds_with_equal_counts_can_have_different_boundaries() {
        let e = elems(&[2, 1, 1, 32], 1);
        let (a, b) = (dense_rounds(&e, 2), dense_rounds(&e, 3));
        assert_eq!(a, vec![(0, 1), (1, 3), (3, 4)]);
        assert_eq!(b, vec![(0, 2), (2, 3), (3, 4)]);
        assert_eq!(a.len(), b.len());
        let (units, unit) = as_units(&e);
        let (pa, pb) = (
            plan_rounds(&units, 1, 0, 2, &unit),
            plan_rounds(&units, 1, 0, 3, &unit),
        );
        assert_eq!(occupied_rounds(&pa, 1), a);
        assert_eq!(occupied_rounds(&pb, 1), b);
        assert_ne!(plan_hash(2, &pa), plan_hash(3, &pb));
        // Same cap, same maps: same plan, same hash (what every rank checks).
        assert_eq!(
            plan_hash(2, &pa),
            plan_hash(2, &plan_rounds(&units, 1, 0, 2, &unit))
        );
    }

    /// The cap is a function of the SMALLEST allowance only (the all-reduce
    /// min every rank feeds): two ranks with different allowances plan with
    /// the same cap.
    #[test]
    fn round_cap_follows_the_smallest_allowance() {
        let most = 1 << 20;
        assert_eq!(round_cap(most, usize::MAX), most / 8);
        assert_eq!(round_cap(most, 16 * 1000), 1000);
        assert_eq!(round_cap(most, 0), 1);
        assert_eq!(
            round_cap(usize::MAX / 2, usize::MAX),
            (i32::MAX as usize) / 2
        );
    }

    #[test]
    fn rounds_cover_every_unit_once_in_order() {
        for cap in [1, 5, 13, 1000] {
            let e = elems(&[3, 0, 7, 2, 2, 9, 1], 2);
            let (units, unit) = as_units(&e);
            let r = plan_rounds(&units, 2, 0, cap, &unit);
            assert_eq!(r.first().map(|x| x.units.0), Some(0));
            assert_eq!(r.last().map(|x| x.units.1), Some(14));
            assert!(r
                .windows(2)
                .all(|w| w[0].units.1 == w[1].units.0 && w[0].units.0 < w[0].units.1));
        }
        let (units, unit) = as_units(&[]);
        assert_eq!(
            plan_rounds(&units, 1, 0, 10, &unit),
            vec![Round {
                units: (0, 0),
                max_count: 0,
                mine: (0, 0)
            }]
        );
    }

    /// Whenever every occupied fits the cap the unit planner groups whole
    /// occupieds exactly as the dense one did, and its totals are the dense
    /// ones (without the dense matrix).
    #[test]
    fn unit_rounds_match_the_dense_planner_when_occupieds_fit() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m) as usize
        };
        for _ in 0..200 {
            let (no, size) = (1 + next(12), 1 + next(5));
            let e: Vec<Vec<Vec<usize>>> = (0..no)
                .map(|_| {
                    (0..size)
                        .map(|_| (0..size).map(|_| next(9)).collect())
                        .collect()
                })
                .collect();
            let (units, unit) = as_units(&e);
            let most = traffic_most(&units, size, &unit);
            let occ_max = e
                .iter()
                .map(|m| {
                    let s = (0..size).map(|s| m[s].iter().sum::<usize>()).max().unwrap();
                    let r = (0..size)
                        .map(|r| (0..size).map(|s| m[s][r]).sum())
                        .max()
                        .unwrap();
                    s.max(r)
                })
                .max()
                .unwrap();
            for cap in [occ_max.max(1), occ_max + next(40), most.max(1)] {
                let me = next(size as u64);
                let p = plan_rounds(&units, size, me, cap, &unit);
                assert_eq!(occupied_rounds(&p, size), dense_rounds(&e, cap));
                for r in &p {
                    let (u0, u1) = (r.units.0 / size, r.units.1 / size);
                    let send: usize = (u0..u1).map(|i| e[i][me].iter().sum::<usize>()).sum();
                    let recv: usize = (u0..u1)
                        .map(|i| (0..size).map(|s| e[i][s][me]).sum::<usize>())
                        .sum();
                    assert_eq!(r.mine, (send, recv));
                    assert!(r.max_count <= cap);
                }
            }
            let send_tot =
                (0..size).map(|s| e.iter().map(|m| m[s].iter().sum::<usize>()).sum::<usize>());
            let recv_tot = (0..size).map(|r| {
                e.iter()
                    .map(|m| (0..size).map(|s| m[s][r]).sum::<usize>())
                    .sum::<usize>()
            });
            assert_eq!(most, send_tot.chain(recv_tot).max().unwrap());
        }
    }

    /// An occupied whose payload exceeds the cap is split by unit, so no
    /// round's per-rank send or receive passes the cap unless the round is a
    /// single unit; the occupieds around it keep their whole-occupied rounds.
    #[test]
    fn an_oversized_occupied_is_split_within_the_cap() {
        // One rank; per occupied, its units' payloads (aux-shell blocks).
        let occ: Vec<Vec<usize>> = vec![vec![3], vec![3], vec![4, 4, 4, 4, 4], vec![3]];
        let units: Vec<usize> = occ.iter().map(Vec::len).collect();
        let unit = |i: usize, k: usize, out: &mut Vec<(usize, usize)>| {
            out.clear();
            out.push((0, occ[i][k]));
            0
        };
        let cap = 8;
        let p = plan_rounds(&units, 1, 0, cap, &unit);
        // Occupieds 0 and 1 stay together, occupied 2 (20) goes 8 / 8 / 4,
        // and occupied 3 joins its last piece.
        let bounds: Vec<(usize, usize)> = p.iter().map(|r| r.units).collect();
        assert_eq!(bounds, vec![(0, 2), (2, 4), (4, 6), (6, 8)]);
        assert!(p.iter().all(|r| r.max_count <= cap), "{p:?}");
        // The dense planner put occupied 2's 20 values in ONE round.
        let e = elems(&[3, 3, 20, 3], 1);
        assert!(dense_rounds(&e, cap).contains(&(2, 3)));
        // Several ranks: no round passes the cap unless it is one unit.
        let e = elems(&[3, 3, 3, 20, 3], 3);
        let (units, unit) = as_units(&e);
        for r in plan_rounds(&units, 3, 0, 18, &unit) {
            assert!(
                r.max_count <= 18 || r.units.1 - r.units.0 == 1,
                "round {:?} moves {}",
                r.units,
                r.max_count
            );
        }
        // A single unit over the cap goes alone (the one-aux-shell floor).
        let big = elems(&[50], 1);
        let (units, unit) = as_units(&big);
        assert_eq!(plan_rounds(&units, 1, 0, 10, &unit).len(), 1);
    }

    /// The live-strip bound: partial strips shrink in occupied order while
    /// held strips grow.
    #[test]
    fn strips_peak_bounds_partial_beside_held() {
        assert_eq!(strips_peak(&[], &[]), 0);
        assert_eq!(strips_peak(&[10, 0, 0], &[0, 0, 0]), 10);
        assert_eq!(strips_peak(&[0, 0], &[4, 5]), 9);
        // At i = 2 every held strip (6) sits beside occupied 2's partial
        // strip (3), whose last unit is still to be packed.
        assert_eq!(strips_peak(&[1, 2, 3], &[1, 2, 3]), 9);
        assert_eq!(strips_peak(&[5, 0, 0], &[1, 1, 1]), 6);
    }

    /// The review's case: 240 MiB of partial strips beside 96 MiB of
    /// coefficient blocks is over a 320 MiB gate while the exchange phase
    /// (strips plus buffers) fits it; the peak must see the build phase.
    #[test]
    fn stage3_peak_counts_the_coefficients_while_building() {
        let mib = 1usize << 20;
        let build = Stage3Live {
            live_strips: 280 * mib,
            buffers: 30 * mib,
            partial: 240 * mib,
            coeffs: 96 * mib,
        };
        assert_eq!(stage3_peak(build), 336 * mib);
        assert!(stage3_peak(build) > 320 * mib);
        // The exchange phase dominates when the coefficients are small.
        let exchange = Stage3Live {
            coeffs: mib,
            ..build
        };
        assert_eq!(stage3_peak(exchange), 310 * mib);
    }

    /// CodeRabbit 4729548755: a round of one aux shell's block over the
    /// scratch cap. Ungated it was admitted unchecked; now the scratch cap,
    /// the only budget, refuses it. Gated, the memory budget decides, with
    /// the block charged beside the strips.
    #[test]
    fn a_floor_round_over_the_scratch_cap_needs_a_memory_budget() {
        let floor = Stage3Live {
            live_strips: 1000,
            buffers: 4096,
            partial: 600,
            coeffs: 100,
        };
        let scratch = 1024;
        assert!(!stage3_admits(floor, scratch, None));
        assert!(stage3_admits(floor, scratch, Some(5096)));
        assert!(!stage3_admits(floor, scratch, Some(5095)));
        // Within the cap, ungated, it goes ahead as before.
        assert!(stage3_admits(floor, 4096, None));
        // The planner's side of the contract: with the cap derived from the
        // allowance, a round of several units stays within the allowance
        // (8 bytes each way), so only a single unit can be over it.
        let occ: Vec<Vec<usize>> = vec![vec![10, 10, 10, 200, 10], vec![10, 10]];
        let units: Vec<usize> = occ.iter().map(Vec::len).collect();
        let unit = |i: usize, k: usize, out: &mut Vec<(usize, usize)>| {
            out.clear();
            out.push((0, occ[i][k]));
            0
        };
        let cap = round_cap(traffic_most(&units, 1, &unit), scratch);
        let rounds = plan_rounds(&units, 1, 0, cap, &unit);
        assert!(
            rounds.iter().any(|r| r.units.1 - r.units.0 > 1),
            "{rounds:?}"
        );
        assert!(
            rounds.iter().any(|r| 8 * (r.mine.0 + r.mine.1) > scratch),
            "{rounds:?}"
        );
        for r in rounds {
            assert!(
                8 * (r.mine.0 + r.mine.1) <= scratch || r.units.1 - r.units.0 == 1,
                "{r:?}"
            );
        }
    }
}
