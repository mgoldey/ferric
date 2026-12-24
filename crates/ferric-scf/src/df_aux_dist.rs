//! The aux-major RI-JK tensors of several MPI ranks from one distributed fill.
//!
//! When the pair-major tensor ([`crate::df_pair`]) declines (a named `jk_storage`,
//! an f32 RI-K, a non-Cholesky metric, `FERRIC_DF_LAYOUT=aux`, ...), an RI-JK
//! SCF on `R` ranks holds per rank the aux band `[p0, p1)`
//! ([`ParallelContext::aux_band`](ferric_core::parallel::ParallelContext::aux_band)) of the packed raw tensor `(P|μν)` for
//! RI-J and of DF-K's dressed tensor `M (P|μν)` (`M` the metric factor of
//! [`crate::df_k`]). Before this module each rank computed the WHOLE raw
//! tensor to dress its band (`R` times the integrals and the memory of one
//! rank; C12H26/def2-SVP at 6x1: 7.3 s of set-up, 6.7 GB summed RSS).
//!
//! Here each rank fills the raw columns `(P|μν)`, every `P`, `ν ≤ μ`, of a
//! contiguous range of orbital shells (the pair-major fill,
//! `LowerColumns::fill`, on a layout that keeps every pair, whose `ν ≤ μ`
//! columns are exactly the packed `(μ, ν ≤ μ)` order), sends each rank its
//! band rows of them (one `MPI_Alltoallv`), dresses the same columns in
//! place by `M` (DTRMM for the Cholesky `L⁻¹`, GEMM for the eigen route's
//! `V^{-1/2}`) and sends the dressed band rows the same way. Each rank ends
//! with both bands, row-major `(band, n(n+1)/2)`, exactly the packed in-core
//! tier's layout, so RI-J and DF-K run their existing kernels on them. J and
//! K share the one fill.
//!
//! When the filled columns, their send copy and the receive buffer do not fit
//! a rank's budget beside the two bands, every rank cuts its shells into the
//! same number of rounds (`Plan::agreed`, the fewest that fit every rank),
//! one exchange pair each. The two bands are charged to each rank's memory
//! pool before the fill, and the route is taken only when every rank's
//! charge succeeded (`reserve_agreed`).
//!
//! The values: every integral is computed once, by the same shell-triple
//! kernel as the pair-major fill; the dressing sums over `Q` in a different
//! order than the single-rank packed dressing, so the dressed band agrees
//! with it to summation order (the one-rank and world energies to ~1e-13 Ha
//! measured, water/def2-SVP).

use crate::df_pair::{LowerColumns, PairLayout};
use crate::rank_agree::agree_ok;
use ferric_core::memory::pool::Reservation;
use ferric_core::parallel::{aux_band_for, ParallelContext};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::{packed_index, packed_len};
use ndarray::Array2;
use rayon::prelude::*;

thread_local! {
    /// RI-JK set-ups on THIS thread that built the aux-major tensors over
    /// the ranks.
    static TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many RI-JK set-ups on this thread built the aux-major tensors from
/// one distributed fill. Test hook.
#[doc(hidden)]
pub fn aux_distributed_count_for_test() -> usize {
    TAKEN.with(std::cell::Cell::get)
}

/// Count a set-up that took this route ([`aux_distributed_count_for_test`]).
pub(crate) fn note_taken() {
    TAKEN.with(|c| c.set(c.get() + 1));
}

/// Most rounds the fill is cut into before the route declines.
const MAX_ROUNDS: usize = 64;

/// The pair layout that keeps every pair of `obs`: its `ν ≤ μ` columns are
/// the packed `(μ, ν ≤ μ)` order of the aux-major tensors. Held implicitly
/// ([`PairLayout::full`]): linear in the basis, not one partner entry per
/// AO pair.
pub(crate) fn full_layout(obs: &PreparedBasis) -> PairLayout {
    PairLayout::full(obs.shell_dims(), obs.shell_offsets())
}

/// The shells each rank fills in each round: `ranges[r][t]`.
pub(crate) struct Plan {
    ranges: Vec<Vec<(usize, usize)>>,
    rounds: usize,
}

impl Plan {
    /// The full layout of `obs` and the fewest rounds `k` with which EVERY
    /// rank of `ctx` holds its two f64 bands, the filled columns of a round,
    /// their send copy, the dressing's output and the round's receive buffer
    /// within its `budget_bytes`, and every count of the exchanges fits an
    /// MPI `int`; `None` (every rank alike) when no `k ≤ MAX_ROUNDS` does.
    ///
    /// The shell cuts move with `k`, so a rank that fits in `k` rounds need
    /// not fit in `k + 1`: each rank votes on every candidate and the first
    /// candidate every rank fits is taken. A rank whose two resident bands
    /// alone exceed its budget (they bound every candidate from below) votes
    /// no on all of them without building the layout. Collective: one
    /// sum-reduction of the votes.
    pub(crate) fn agreed(
        ctx: &ParallelContext,
        obs: &PreparedBasis,
        naux: usize,
        budget_bytes: usize,
    ) -> Option<(PairLayout, Self)> {
        let size = ctx.size.max(1);
        let layout = bands_bytes(obs.nbasis(), naux, ctx.rank, size)
            .is_some_and(|b| b <= budget_bytes)
            .then(|| full_layout(obs));
        let mut votes = layout.as_ref().map_or_else(
            || vec![0.0; MAX_ROUNDS],
            |l| fit_votes(l, naux, ctx.rank, size, budget_bytes),
        );
        ctx.all_reduce_sum(&mut votes);
        let rounds = first_fitting_everywhere(&votes, size)?;
        // Every rank voted for `rounds`, this one included, so it built the
        // layout.
        let layout = layout?;
        let ranges = split_rounds(&layout, size, rounds);
        Some((layout, Self { ranges, rounds }))
    }
}

/// Bytes of `rank`'s two f64 bands (raw and dressed, `(band, n(n+1)/2)`),
/// held for the whole fill; `None` on overflow.
fn bands_bytes(nao: usize, naux: usize, rank: usize, size: usize) -> Option<usize> {
    let (p0, p1) = aux_band_for(naux, rank, size);
    let pair = nao.checked_mul(nao + 1)? / 2;
    (p1 - p0).checked_mul(pair)?.checked_mul(16)
}

/// Every rank's shells cut into `k` rounds: `[r][t]`.
fn split_rounds(layout: &PairLayout, size: usize, k: usize) -> Vec<Vec<(usize, usize)>> {
    layout
        .shell_ranges(size)
        .iter()
        .map(|&r| layout.split_shells(r, k))
        .collect()
}

/// `rank`'s vote on each candidate round count `1..=MAX_ROUNDS`: 1 when its
/// peak ([`peak_bytes`]) fits `budget_bytes` with that many rounds, else 0.
fn fit_votes(
    layout: &PairLayout,
    naux: usize,
    rank: usize,
    size: usize,
    budget_bytes: usize,
) -> Vec<f64> {
    (1..=MAX_ROUNDS)
        .map(|k| {
            let fits = peak_bytes(layout, naux, &split_rounds(layout, size, k), rank, size)
                .is_some_and(|b| b <= budget_bytes);
            f64::from(u8::from(fits))
        })
        .collect()
}

/// The first round count all `size` ranks voted for, from the summed votes.
fn first_fitting_everywhere(votes: &[f64], size: usize) -> Option<usize> {
    votes.iter().position(|&v| v == size as f64).map(|i| i + 1)
}

/// The round count [`Plan::agreed`] picks when rank `r` of `budgets.len()`
/// has the budget `budgets[r]`, without a world (the reduction done here).
#[cfg(test)]
fn agreed_rounds_over(layout: &PairLayout, naux: usize, budgets: &[usize]) -> Option<usize> {
    let size = budgets.len();
    let mut votes = vec![0.0; MAX_ROUNDS];
    for (rank, &b) in budgets.iter().enumerate() {
        if bands_bytes(layout.nao(), naux, rank, size).is_some_and(|x| x <= b) {
            for (v, mine) in votes.iter_mut().zip(fit_votes(layout, naux, rank, size, b)) {
                *v += mine;
            }
        }
    }
    first_fitting_everywhere(&votes, size)
}

/// A pool charge every rank of `ctx` holds or none does: this rank's
/// `reserve(label, bytes)`, kept only when every rank's succeeded (one
/// vote), else released. The distributed fill holds its two bands from its
/// first round to the end, so a rank whose pool cannot hold them must
/// decline with the others, before any of them fills, not fail alone later.
pub(crate) fn reserve_agreed(
    ctx: &ParallelContext,
    label: &str,
    bytes: usize,
    reserve: impl FnOnce(&str, usize) -> Option<Reservation>,
) -> Option<Reservation> {
    reserve_agreed_with(reserve(label, bytes), |ok| ctx.all_true(ok, label))
}

/// [`reserve_agreed`] with the reservation made and the vote injected.
fn reserve_agreed_with(
    mine: Option<Reservation>,
    agree: impl FnOnce(bool) -> bool,
) -> Option<Reservation> {
    let everywhere = agree(mine.is_some());
    // Dropping a reservation the other ranks did not match releases it.
    mine.filter(|_| everywhere)
}

/// The most `rank` holds at once with the rounds `ranges`, in bytes, or
/// `None` when an exchange count would not fit an MPI `int`.
fn peak_bytes(
    layout: &PairLayout,
    naux: usize,
    ranges: &[Vec<(usize, usize)>],
    rank: usize,
    size: usize,
) -> Option<usize> {
    let (p0, p1) = aux_band_for(naux, rank, size);
    let w = p1 - p0;
    let widest = (0..size)
        .map(|r| {
            let (a, b) = aux_band_for(naux, r, size);
            b - a
        })
        .max()
        .unwrap_or(0);
    let fits = |n: usize| i32::try_from(n).is_ok();
    let mut peak = 0usize;
    for t in 0..ranges[rank].len() {
        let cols = layout.lower_in(ranges[rank][t]);
        let round_cols: usize = ranges.iter().map(|r| layout.lower_in(r[t])).sum();
        let filled = cols.checked_mul(naux)?;
        let recv = round_cols.checked_mul(w)?;
        if !(fits(filled) && fits(recv) && fits(cols.checked_mul(widest)?)) {
            return None;
        }
        // The columns, their send copy (or the dressing's output) and the
        // received rows.
        peak = peak.max(filled.checked_mul(2)?.checked_add(recv)?);
    }
    // Both f64 bands, held for the whole fill, beside the round's buffers.
    bands_bytes(layout.nao(), naux, rank, size)?.checked_add(peak.checked_mul(8)?)
}

/// Fill, exchange and dress the RI-JK tensors over the ranks of `ctx` by
/// `plan`: this rank's raw and dressed bands, `(band, n(n+1)/2)` row-major.
/// `factor` is the metric factor `M` (lower triangular when `cholesky`).
pub(crate) fn fill_and_exchange(
    ctx: &ParallelContext,
    op: Operator,
    bases: (&PreparedBasis, &PreparedBasis),
    (layout, plan): (&PairLayout, &Plan),
    (factor, cholesky): (&Array2<f64>, bool),
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let naux = bases.1.nbasis();
    let size = ctx.size.max(1);
    let bands: Vec<(usize, usize)> = (0..size).map(|r| aux_band_for(naux, r, size)).collect();
    let (p0, p1) = bands[ctx.rank];
    let w = p1 - p0;
    let pair = packed_len(layout.nao());
    let mut raw = Array2::<f64>::zeros((w, pair));
    let mut dressed = Array2::<f64>::zeros((w, pair));
    for t in 0..plan.rounds {
        let round: Vec<(usize, usize)> = plan.ranges.iter().map(|r| r[t]).collect();
        // A rank whose fill or dressing fails must not leave the others in
        // the exchange: each step is agreed before the exchange that follows.
        let what = "aux-major MPI set-up";
        let mut cols = agree_ok(
            ctx,
            LowerColumns::fill(op, bases, layout, round[ctx.rank]),
            what,
        )?;
        let send_counts: Vec<usize> = bands
            .iter()
            .map(|&(a, b)| cols.columns() * (b - a))
            .collect();
        let recv_counts: Vec<usize> = round.iter().map(|&s| layout.lower_in(s) * w).collect();
        // Send this rank's columns' band rows, place what arrives (the
        // buffers are freed before the next exchange).
        let exchange = |cols: &LowerColumns, out: &mut Array2<f64>| -> Result<(), FerricError> {
            let recv = ctx.all_to_all_varcount(
                cols.pack_bands(layout, &bands),
                &send_counts,
                &recv_counts,
            )?;
            place(layout, &round, w, &recv, out);
            Ok(())
        };
        exchange(&cols, &mut raw)?;
        let dressing = if cholesky {
            cols.dress(layout, factor)
        } else {
            cols.dress_dense(factor)
        };
        agree_ok(ctx, dressing, what)?;
        exchange(&cols, &mut dressed)?;
    }
    Ok((raw, dressed))
}

/// Place one exchange's received rows into the band `out` (`w` rows): `recv`
/// holds, for each source rank's shells `round[q]` in rank order, its `ν ≤ μ`
/// columns in packed order, `w` values each ([`LowerColumns::pack_bands`]).
fn place(
    layout: &PairLayout,
    round: &[(usize, usize)],
    w: usize,
    recv: &[f64],
    out: &mut Array2<f64>,
) {
    // Each source's first packed column and its offset in `recv`.
    let mut segs = Vec::with_capacity(round.len());
    let mut at = 0usize;
    for &s in round {
        let (f0, f1) = layout.shell_functions(s);
        let n = layout.lower_in(s);
        debug_assert_eq!(n, packed_len(f1) - packed_len(f0));
        segs.push((packed_index(f0, 0), n, at));
        at += n * w;
    }
    debug_assert_eq!(at, recv.len());
    let pair = out.ncols();
    out.as_slice_mut()
        .expect("a fresh band is contiguous")
        .par_chunks_mut(pair.max(1))
        .enumerate()
        .for_each(|(p, row)| {
            for &(c0, n, off) in &segs {
                for c in 0..n {
                    row[c0 + c] = recv[off + c * w + p];
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fill-everything layout's `ν ≤ μ` columns are the packed order:
    /// every shell range starts at `f0(f0+1)/2` and holds its functions'
    /// `μ + 1` entries.
    #[test]
    fn the_full_layout_is_the_packed_order() {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
            0,
            1,
        )
        .unwrap();
        let obs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
        let layout = full_layout(&obs);
        let n = obs.nbasis();
        assert_eq!(layout.stored_lower(), packed_len(n));
        for mu in 0..n {
            assert_eq!(layout.lower_count(mu), mu + 1);
            assert!(layout.partners(mu).iter().copied().eq(0..n as u32));
        }
        let nsh = obs.shell_dims().len();
        for k in [1, 2, 3, 5] {
            let parts = layout.split_shells((1, nsh), k);
            assert_eq!(parts.len(), k);
            assert_eq!((parts[0].0, parts[k - 1].1), (1, nsh));
            assert!(parts.windows(2).all(|p| p[0].1 == p[1].0));
        }
        assert_eq!(layout.split_shells((0, nsh), 4), layout.shell_ranges(4));
    }

    /// The implicit full layout ([`PairLayout::full`]) is the explicit one
    /// that keeps every pair (`from_shell_bounds` at `thresh` 0) accessor by
    /// accessor, and the fill on it gives the same columns bit for bit, while
    /// its index is linear in the basis (the explicit one holds `n²` partner
    /// entries). cc-pVDZ water: shells of several sizes.
    #[test]
    fn the_implicit_full_layout_is_the_explicit_one_in_linear_memory() {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
            0,
            1,
        )
        .unwrap();
        let obs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(
            &mol,
            &ferric_core::basis::bundled("def2-universal-jkfit").unwrap(),
        )
        .unwrap();
        let nsh = obs.shell_dims().len();
        let explicit = PairLayout::from_shell_bounds(
            &Array2::zeros((nsh, nsh)),
            obs.shell_dims(),
            obs.shell_offsets(),
            0.0,
            0.0,
        );
        let full = full_layout(&obs);
        let n = obs.nbasis();
        assert_eq!(full.nao(), explicit.nao());
        assert_eq!(full.stored(), explicit.stored());
        assert_eq!(full.stored_lower(), explicit.stored_lower());
        assert_eq!(full.kept_shell_pairs(), explicit.kept_shell_pairs());
        assert!(full.matches(&obs));
        for mu in 0..n {
            assert_eq!(full.partners(mu), explicit.partners(mu), "partners of {mu}");
            assert_eq!(full.lower_count(mu), explicit.lower_count(mu));
        }
        for s in 0..nsh {
            assert_eq!(full.lower_in((s, s + 1)), explicit.lower_in((s, s + 1)));
        }
        for k in 1..=4 {
            assert_eq!(full.shell_ranges(k), explicit.shell_ranges(k));
        }
        let all = (0, nsh);
        let op = Operator::coulomb();
        let a = LowerColumns::fill(op, (&obs, &dfbs), &full, all).unwrap();
        let b = LowerColumns::fill(op, (&obs, &dfbs), &explicit, all).unwrap();
        let bits = |c: &LowerColumns| {
            c.pack_bands(&full, &[(0, dfbs.nbasis())])
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(&a),
            bits(&b),
            "the fill differs on the implicit layout"
        );
        assert!(explicit.index_bytes() >= 4 * n * n);
        assert!(
            full.index_bytes() <= 32 * (n + nsh) + 256,
            "the full layout holds {} index bytes at n = {n}",
            full.index_bytes()
        );
    }

    /// The pool charge of the two bands is all ranks' or none's: a pool that
    /// holds one band but not two refuses it (and keeps nothing), a charge
    /// this rank got but another rank did not is released, and one every
    /// rank got is kept.
    #[test]
    fn the_band_charge_is_kept_only_when_every_rank_got_it() {
        use ferric_core::memory::pool::MemoryPool;
        let band = 1_000_000usize;
        let pool = MemoryPool::with_capacity_bytes(band * 3 / 2);
        let reserve = |l: &str, b: usize| pool.try_reserve(l, b);
        let ctx = ParallelContext::for_rank(0, 1);
        assert!(reserve_agreed(&ctx, "bands", 2 * band, reserve).is_none());
        assert_eq!(
            pool.outstanding_bytes(),
            0,
            "a refused charge holds nothing"
        );
        let lone = reserve_agreed_with(reserve("bands", band), |mine| {
            assert!(mine);
            false
        });
        assert!(lone.is_none());
        assert_eq!(
            pool.outstanding_bytes(),
            0,
            "an unmatched charge is released"
        );
        let kept = reserve_agreed(&ctx, "bands", band, reserve).expect("fits");
        assert_eq!(pool.outstanding_bytes(), band);
        drop(kept);
        assert_eq!(pool.outstanding_bytes(), 0);
    }

    /// The round count the ranks agree on fits EVERY rank's budget, although
    /// the shell boundaries move with the round count (so fitting at `k`
    /// rounds does not imply fitting at `k + 1`). The reviewer's case
    /// (PR #726): shells of 6, 1, 3, 1, 1, 1, 1 functions, 20 aux rows on two
    /// ranks (ten each), budgets 30,880 and 28,800 bytes. Rank 0 fits in 2
    /// rounds (30,880 bytes) but not in 3 (31,440), rank 1 first fits in 3
    /// (27,680); the largest of the per-rank minima, 3, overruns rank 0, and
    /// 4 rounds is the first count that fits both (28,720 and 27,680). Also:
    /// one round when both fit one, and no plan when no count up to the cap
    /// fits (a budget below the two resident bands).
    #[test]
    fn the_agreed_round_count_fits_every_rank() {
        let dims = [6usize, 1, 3, 1, 1, 1, 1];
        let mut offs = vec![0usize; dims.len()];
        for s in 1..dims.len() {
            offs[s] = offs[s - 1] + dims[s - 1];
        }
        let nsh = dims.len();
        let layout =
            PairLayout::from_shell_bounds(&Array2::zeros((nsh, nsh)), &dims, &offs, 0.0, 0.0);
        let (naux, size) = (20usize, 2usize);
        let peak = |k: usize, rank: usize| {
            let ranges: Vec<_> = layout
                .shell_ranges(size)
                .iter()
                .map(|&r| layout.split_shells(r, k))
                .collect();
            peak_bytes(&layout, naux, &ranges, rank, size).unwrap()
        };
        // The reviewer's numbers, as this module computes them.
        assert_eq!(
            (peak(2, 0), peak(3, 0), peak(4, 0)),
            (30_880, 31_440, 28_720)
        );
        assert_eq!(
            (peak(2, 1), peak(3, 1), peak(4, 1)),
            (33_440, 27_680, 27_680)
        );
        let budgets = [30_880usize, 28_800];
        let k = agreed_rounds_over(&layout, naux, &budgets).expect("4 rounds fit both");
        for (rank, &b) in budgets.iter().enumerate() {
            assert!(
                peak(k, rank) <= b,
                "{k} rounds: rank {rank} needs {} > its budget {b}",
                peak(k, rank)
            );
        }
        assert_eq!(k, 4, "the first count that fits both");
        assert_eq!(agreed_rounds_over(&layout, naux, &[usize::MAX; 2]), Some(1));
        let bands = 2 * 10 * (14 * 15 / 2) * 8;
        assert_eq!(
            agreed_rounds_over(&layout, naux, &[bands, usize::MAX]),
            None
        );
    }

    /// One rank: the fill cut into rounds by a small budget gives the bands
    /// of one round bit for bit (the rounds only regroup columns), the raw
    /// band is the packed in-core raw tensor bit for bit (the same
    /// shell-triple integrals), and both dressings (DTRMM by `L⁻¹`, GEMM by
    /// the same `L⁻¹` held dense) agree to rounding.
    #[test]
    fn rounds_regroup_columns_and_the_raw_band_is_the_packed_tensor() {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
            0,
            1,
        )
        .unwrap();
        let obs =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(
            &mol,
            &ferric_core::basis::bundled("def2-universal-jkfit").unwrap(),
        )
        .unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::for_rank(0, 1);
        let (nao, naux) = (obs.nbasis(), dfbs.nbasis());
        let layout = full_layout(&obs);
        let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
        let one = Plan::agreed(&ctx, &obs, naux, usize::MAX).unwrap().1;
        assert_eq!(one.rounds, 1);
        let pair = packed_len(nao);
        // Room for the bands and about a third of the columns per round.
        let tight = 8 * (2 * naux * pair + naux * pair);
        let cut = Plan::agreed(&ctx, &obs, naux, tight).unwrap().1;
        assert!(cut.rounds > 1, "the budget did not cut the fill");
        let run = |plan: &Plan, cholesky: bool| {
            fill_and_exchange(&ctx, op, (&obs, &dfbs), (&layout, plan), (&linv, cholesky)).unwrap()
        };
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (raw1, dr1) = run(&one, true);
        let (raw_k, dr_k) = run(&cut, true);
        assert_eq!(bits(&raw1), bits(&raw_k), "raw band moved with the rounds");
        assert_eq!(
            bits(&dr1),
            bits(&dr_k),
            "dressed band moved with the rounds"
        );
        let reference = ferric_integrals::three_index_source::ThreeIndexSource::build_band(
            op,
            &obs,
            &dfbs,
            usize::MAX / 4,
            0,
            naux,
        )
        .unwrap();
        // The square in-core tier at an ample budget, its packed lower triangle.
        let sq = reference
            .incore_flat()
            .expect("an ample budget holds it in core");
        let packed = Array2::from_shape_fn((naux, pair), |(p, k)| {
            let mu = (((8 * k + 1) as f64).sqrt() as usize - 1) / 2;
            let mu = (mu.saturating_sub(1)..=mu + 1)
                .rev()
                .find(|&m| m * (m + 1) / 2 <= k)
                .unwrap();
            sq[(p, mu * nao + (k - mu * (mu + 1) / 2))]
        });
        assert_eq!(
            bits(&raw1),
            bits(&packed),
            "raw band is not the in-core tensor"
        );
        // |L⁻¹ x| summed two ways: within 2γ_naux of Σ|L⁻¹||x|.
        let (_, dense) = run(&one, false);
        let scale = linv.mapv(f64::abs).dot(&raw1.mapv(f64::abs));
        let u = f64::EPSILON / 2.0;
        let gamma = 2.0 * (naux as f64 * u) / (1.0 - naux as f64 * u);
        let worst = dr1
            .iter()
            .zip(dense.iter())
            .zip(scale.iter())
            .map(|((a, b), s)| (a - b).abs() / (gamma * s).max(f64::MIN_POSITIVE))
            .fold(0.0f64, f64::max);
        assert!(
            worst <= 1.0,
            "DTRMM and GEMM dressings differ by {worst} x the bound"
        );
    }
}
