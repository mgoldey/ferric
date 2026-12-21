//! MPI distribution of the screened XC grid: which batches a rank owns, and
//! the one collective that puts the per-rank partial sums back together.
//!
//! # Design
//!
//! * **Ownership.** Every rank partitions the WHOLE grid into the same spatial
//!   batches (`partition_points` is a pure function of the point coordinates
//!   and `max_batch_pts`), gives each batch a cost from the radius prefilter
//!   alone ([`batch_cost`]: no AO evaluation), and assigns the batches to
//!   ranks longest-processing-time first ([`balanced_owners`]). The inputs
//!   are identical on every rank and the arithmetic is serial, so every rank
//!   derives the same map with no communication. The exact screening, the AO
//!   blocks (resident or recomputed), the density, the functional and the
//!   V_xc/E_xc accumulation then run on the owned batches only.
//! * **Why LPT and not contiguous ranges.** Measured on real grids
//!   (`scripts/prototypes/xc_grid_partition_proto.py`, per-batch timings of
//!   C12H26 and sulfamethoxazole, def2-SVP): the prefilter proxy predicts a
//!   batch's time to 7–8% (summed |residual|), but its error is spatially
//!   correlated, so contiguous ranges of the bisection's leaf order (spatial
//!   subtrees) inherit it — 4.0–6.6% imbalance at 6 ranks — while LPT
//!   averages it over each rank's scattered batches (1.0–1.9% at 6). Contiguity would buy nothing
//!   here: a rank's AO blocks are per batch either way, and every rank
//!   accumulates the full `nbf × nbf` matrix.
//! * **Local points.** A rank keeps its owned points, in ascending ORIGINAL
//!   order, as its own small grid, and the owned batches index into it. All
//!   per-point arrays (two-pass density/kernel vectors, the f_xc response's
//!   kernel data) are therefore sized for the rank's points, not the grid's.
//! * **Reduction.** Each Fock build sums its owned batches in the fixed group
//!   order (a function of the LOCAL batch count, never of the thread count),
//!   then issues ONE all-reduce carrying the upper triangle of every V matrix
//!   (they are exactly symmetric: `scatter_sym` adds the same increment to
//!   `(i,j)` and `(j,i)`) followed by the scalars ([`all_reduce_packed`]).
//!   The collective is issued by the integration's caller thread after every
//!   rayon region of the build has joined, in the same order on every rank.
//! * **The grid itself.** The Becke partition weights are the whole cost of
//!   building the grid and are distributed too
//!   (`grid::build_atomic_grid_pruned_on`: contiguous bands of points, one
//!   all-reduce), so every rank holds the identical whole grid; replicated,
//!   the serial weight pass was 1.3 s per rank of a 5 s C12H26 PBE run at 6
//!   ranks x 1 thread. The whole grid stays on every rank (40 bytes a point,
//!   6.4 MB for C12H26), since the batching is a function of all of it.
//! * **Memory.** A rank's resident AO blocks and per-point arrays cover only
//!   its batches. Its storage decision is made against its share of the node
//!   (`ks.rs`: the working budget divided by the ranks sharing the node), and
//!   an `Auto` grid whose working set exceeds that share recomputes instead.
//! * **Single rank.** `size == 1` takes none of this: the batches, the point
//!   order and the summation are the historical ones, bit for bit.

use ferric_core::parallel::ParallelContext;
use ndarray::Array2;

/// Relative per-point weight of the point-local work (libxc, the factor and
/// density row reductions) against one kept function's share of the GEMMs,
/// in [`batch_cost`]. Chosen in `scripts/prototypes/xc_grid_partition_proto.py`
/// on measured per-batch times (C12H26 and sulfamethoxazole, def2-SVP):
/// under LPT, 0 and 16 tie (≤1.9% imbalance at 2/3/6 ranks); the
/// least-squares fits of the times (95–133) balance no better and worse on
/// C12H26 (2.4% at 6), so the proxy ranks batches, it is not a time model.
pub(crate) const POINT_COST_FUNCS: f64 = 16.0;

/// Cost proxy of one batch with `nb` points and `nfunc` functions passing the
/// radius prefilter: `nb · nfunc · (nfunc + POINT_COST_FUNCS)`. The two GEMMs
/// of a build are `O(nb · nact²)` and the per-point work is `O(nb)`; `nfunc`
/// is the prefilter's upper bound on the exactly screened `nact`, available
/// before any AO evaluation (so the ownership map costs no screening).
pub(crate) fn batch_cost(nb: usize, nfunc: usize) -> f64 {
    let (nb, nf) = (nb as f64, nfunc as f64);
    nb * nf * (nf + POINT_COST_FUNCS) + nb
}

/// The rank that owns each of `costs.len()` items: longest-processing-time
/// first. Items are taken in descending cost (ties: ascending index) and each
/// goes to the rank with the least summed cost so far (ties: lowest rank).
/// Every item gets exactly one owner in `0..parts`. A pure, serial function of
/// `(costs, parts)` — the comparisons are on the exact `f64` values, and the
/// loads are summed in one fixed order — so every rank gets the same answer
/// from the same input with no communication. Negative or NaN costs count as
/// zero.
pub fn balanced_owners(costs: &[f64], parts: usize) -> Vec<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let parts = parts.max(1);
    let clean = |c: f64| if c > 0.0 { c } else { 0.0 };
    let mut order: Vec<usize> = (0..costs.len()).collect();
    order.sort_by(|&a, &b| clean(costs[b]).total_cmp(&clean(costs[a])).then(a.cmp(&b)));
    // Min-heap on (load, rank). Loads are >= 0, where the IEEE bit pattern
    // orders like the value, so `to_bits` is an exact total order.
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = (0..parts)
        .map(|r| Reverse((0.0_f64.to_bits(), r)))
        .collect();
    let mut owner = vec![0usize; costs.len()];
    for i in order {
        let Reverse((bits, r)) = heap.pop().expect("parts >= 1");
        owner[i] = r;
        heap.push(Reverse((
            (f64::from_bits(bits) + clean(costs[i])).to_bits(),
            r,
        )));
    }
    owner
}

/// All-reduce-sum the symmetric matrices `mats` and the `scalars` across
/// `ctx`'s world in ONE collective: the upper triangles (row-major, `i <= j`)
/// of every matrix in order, then the scalars. The lower triangle is
/// mirrored back from the reduced upper one, which is exact because every
/// rank's partial is exactly symmetric (asserted in debug builds).
///
/// A no-op when `ctx` reduces nothing (one rank, the `mpi` feature off, or a
/// `ParallelContext::for_rank` simulation), so the single-rank path never
/// touches the numbers. Call it only from a serial point, never inside a
/// rayon worker, in the same order on every rank.
pub(crate) fn all_reduce_packed(
    ctx: &ParallelContext,
    mats: &mut [&mut Array2<f64>],
    scalars: &mut [f64],
) {
    if !ctx.reduces() {
        return;
    }
    let tri = |m: &Array2<f64>| m.nrows() * (m.nrows() + 1) / 2;
    let len = mats.iter().map(|m| tri(m)).sum::<usize>() + scalars.len();
    let mut buf = Vec::with_capacity(len);
    for m in mats.iter() {
        let n = m.nrows();
        assert_eq!(m.ncols(), n, "packed reduction needs square matrices");
        for i in 0..n {
            for j in i..n {
                debug_assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "packed reduction needs exactly symmetric partials"
                );
                buf.push(m[(i, j)]);
            }
        }
    }
    buf.extend_from_slice(scalars);
    ctx.all_reduce_sum(&mut buf);
    let mut it = buf.into_iter();
    for m in mats.iter_mut() {
        let n = m.nrows();
        for i in 0..n {
            for j in i..n {
                let v = it.next().expect("packed length");
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
    }
    for s in scalars.iter_mut() {
        *s = it.next().expect("packed length");
    }
}

/// The error every rank but the failing one returns from a distributed XC
/// stage that failed somewhere (`agree`).
pub const OTHER_RANK_FAILED: &str = "XC evaluation failed on another rank";

/// A distributed XC stage whose rank-local outcome the ranks vote on
/// (`agree`); also where a test may inject a failure ([`fault`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XcStage {
    /// The rank's band of Becke partition weights.
    BeckeWeights,
    /// Screening, localizing and (non-deferred) storing the rank's batches.
    Construct,
    /// The deferred storage decision (`commit_storage`).
    Commit,
    /// One V_xc / E_xc (or electron-count) integration.
    Integrate,
    /// The f_xc response kernel's construction or one product with it.
    Fxc,
}

impl XcStage {
    /// The stage's name: the tag of its vote (`agree`).
    pub fn name(self) -> &'static str {
        match self {
            XcStage::BeckeWeights => "XC: the Becke weights",
            XcStage::Construct => "XC: the screened-grid construction",
            XcStage::Commit => "XC: the storage commit",
            XcStage::Integrate => "XC: an integration",
            XcStage::Fxc => "XC: the f_xc response",
        }
    }
}

/// Agree on `local` across `ranks` BEFORE any data reduction: one
/// `ParallelContext::all_true` vote at the caller's serial point. When every
/// rank succeeded, `local` comes back unchanged; otherwise EVERY rank returns
/// an error and none enters the reduction that follows, so a failure on one
/// rank cannot leave the others waiting in a collective: the failing rank
/// its own error, the others `lift(OTHER_RANK_FAILED)`. With nothing to
/// reduce (one rank) the vote is `local` itself and costs nothing, so the
/// single-rank path is unchanged. Same call-site rule as
/// [`all_reduce_packed`]: every rank calls it, in the same order.
pub(crate) fn agree<T, E>(
    ranks: &ParallelContext,
    stage: XcStage,
    local: Result<T, E>,
    lift: impl Fn(String) -> E,
) -> Result<T, E> {
    let local = match local {
        Ok(_) if fault::hit(stage, ranks.rank) => Err(lift(fault::message(stage, ranks.rank))),
        r => r,
    };
    if ranks.all_true(local.is_ok(), stage.name()) {
        local
    } else {
        local.and_then(|_| Err(lift(OTHER_RANK_FAILED.to_string())))
    }
}

/// Test-only failure injection into a distributed XC stage on one rank (the
/// `fault-injection` feature, which no shipped build enables): `agree`
/// turns that rank's success at the armed stage into an error, so a test can
/// show every rank returns one promptly. Thread-local, so a test arms only
/// the thread it runs on.
#[doc(hidden)]
pub mod fault {
    use super::XcStage;

    #[cfg(feature = "fault-injection")]
    thread_local! {
        static ARMED: std::cell::Cell<Option<(XcStage, usize)>> =
            const { std::cell::Cell::new(None) };
    }

    /// Fail `stage` on `rank` (this thread) until [`disarm`].
    #[cfg(feature = "fault-injection")]
    pub fn arm(stage: XcStage, rank: usize) {
        ARMED.with(|a| a.set(Some((stage, rank))));
    }

    /// Clear any armed fault on this thread.
    #[cfg(feature = "fault-injection")]
    pub fn disarm() {
        ARMED.with(|a| a.set(None));
    }

    /// The error the injected fault returns.
    pub fn message(stage: XcStage, rank: usize) -> String {
        format!("injected {stage:?} fault on rank {rank}")
    }

    #[cfg(feature = "fault-injection")]
    pub(crate) fn hit(stage: XcStage, rank: usize) -> bool {
        ARMED.with(|a| a.get() == Some((stage, rank)))
    }

    #[cfg(not(feature = "fault-injection"))]
    #[inline(always)]
    pub(crate) fn hit(_: XcStage, _: usize) -> bool {
        false
    }
}

/// Bytes the packed XC all-reduce (`all_reduce_packed`) sends per call for `nmats` `nbf × nbf`
/// matrices and `nscalars` scalars.
pub fn packed_reduce_bytes(nbf: usize, nmats: usize, nscalars: usize) -> usize {
    8 * (nmats * nbf * (nbf + 1) / 2 + nscalars)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: an item with no owner or an owner out of range, and a map
    /// that depends on anything but its input (it is recomputed and must
    /// match) — for even, skewed, tiny, all-zero and NaN cost lists, and more
    /// ranks than items.
    #[test]
    fn owners_are_a_deterministic_partition() {
        let skew: Vec<f64> = (0..97).map(|i| ((i * 37) % 11) as f64 + 0.1).collect();
        let cases: Vec<Vec<f64>> = vec![
            vec![1.0; 10],
            skew,
            vec![5.0],
            vec![],
            vec![0.0; 7],
            vec![1e6, 1.0, f64::NAN, -3.0],
        ];
        for c in &cases {
            for parts in [1usize, 2, 3, 6, 13] {
                let o = balanced_owners(c, parts);
                assert_eq!(o.len(), c.len());
                assert!(o.iter().all(|&r| r < parts));
                assert_eq!(o, balanced_owners(c, parts));
            }
        }
    }

    /// Catches: a cost-blind deal (round-robin, equal counts) and a heap that
    /// does not hand the next item to the least-loaded rank. LPT's classic
    /// guarantee: every rank's load is within the largest item of the mean.
    #[test]
    fn owners_balance_within_one_item() {
        let c: Vec<f64> = (0..500).map(|i| 1.0 + ((i * 7919) % 101) as f64).collect();
        let total: f64 = c.iter().sum();
        let cmax = c.iter().cloned().fold(0.0, f64::max);
        for parts in [2usize, 3, 6] {
            let o = balanced_owners(&c, parts);
            let mut load = vec![0.0; parts];
            for (i, &r) in o.iter().enumerate() {
                load[r] += c[i];
            }
            for l in load {
                assert!(
                    (l - total / parts as f64).abs() <= cmax,
                    "parts {parts}: {l}"
                );
            }
        }
        // A skewed head: round-robin would give rank 0 both large items.
        let o = balanced_owners(&[10.0, 1.0, 10.0, 1.0], 2);
        assert_ne!(o[0], o[2]);
    }

    /// Catches: the single-rank context touching the numbers (it must not
    /// even repack them, so a not-quite-symmetric input comes back as is).
    #[test]
    fn packed_reduce_is_inert_on_one_rank() {
        let mut m = Array2::from_shape_fn((3, 3), |(i, j)| (i * 3 + j) as f64);
        let before = m.clone();
        let mut s = [1.5];
        all_reduce_packed(&ParallelContext::for_rank(0, 1), &mut [&mut m], &mut s);
        assert_eq!(m, before);
        assert_eq!(s, [1.5]);
        assert_eq!(packed_reduce_bytes(3, 2, 1), 8 * 13);
    }
}
