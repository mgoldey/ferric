//! The in-place sum reductions (`ParallelContext::all_reduce_sum` and
//! `all_reduce_sum_array`) give the bits the two-buffer `MPI_Allreduce` gives,
//! on every rank, and need no MPI call at one rank.
//!
//! `all_reduce_sum` hands MPI the caller's buffer as both send and receive
//! buffer (`MPI_IN_PLACE`) instead of reducing into a scratch copy. The tests
//! below pin what that may not change:
//!
//! * the result is BIT-IDENTICAL to rsmpi's `all_reduce_into` from a separate
//!   send buffer (the route `all_reduce_sum` used before), for random data
//!   whose sums round, at every length tried;
//! * every rank holds the same bits (rank 0's copy is broadcast and compared);
//! * one rank (`mpirun -np 1`, or no launcher) leaves the data untouched;
//! * a reduction split into count-limited chunks (the `i32` count limit) sums
//!   every element exactly once, chunk edges included;
//! * an array in any memory layout reduces in LOGICAL element order;
//! * `memory::node_plan_per_rank` gives every rank the rounded-up mean of
//!   the ranks' plans, and an equal plan unchanged.
//!
//! Build and launch, as CI does:
//!   cargo test -p ferric-core --features mpi --test mpi_reduce_in_place --no-run
//!   mpirun -np 3 <binary> --nocapture --test-threads=1
#![cfg(feature = "mpi")]

use ferric_core::parallel::ParallelContext;
use mpi::collective::SystemOperation;
use mpi::traits::{Communicator, CommunicatorCollectives, Root};
use ndarray::{Array2, ShapeBuilder};

/// xorshift64* in `[-1, 1)` with full mantissas, seeded per rank, so the
/// cross-rank sums round and a different summation order would show.
fn seeded(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let r = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (r >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// Number of elements of `a` whose bits differ from `b`.
fn bit_mismatches(a: &[f64], b: &[f64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// Max over ranks of the number of elements whose bits differ from rank 0's.
fn cross_rank_mismatches(ctx: &ParallelContext, data: &[f64]) -> usize {
    let Some(world) = ctx.world() else {
        return 0;
    };
    let mut reference = data.to_vec();
    world.process_at_rank(0).broadcast_into(&mut reference[..]);
    let (worst, _) = ctx.all_reduce_extremes(bit_mismatches(data, &reference) as f64);
    worst as usize
}

#[test]
fn in_place_sum_is_bit_identical_to_the_two_buffer_allreduce() {
    let ctx = ParallelContext::new();
    // 1 and 7: tiny; 4096+3: odd; 90_000 / 360_000 / 1_440_000: the n x n of
    // n = 300, 600, 1200, the sizes an SCF reduces every iteration.
    for len in [1usize, 7, 4099, 90_000, 360_000, 1_440_000] {
        let input = seeded(len, 7919 * (ctx.rank as u64 + 1) + len as u64);
        let mut data = input.clone();
        ctx.all_reduce_sum(&mut data);

        match ctx.world() {
            None => {
                // One rank: nothing to reduce and no MPI call; untouched bits.
                assert_eq!(ctx.size, 1);
                assert_eq!(
                    bit_mismatches(&data, &input),
                    0,
                    "len {len}: np 1 changed data"
                );
            }
            Some(world) => {
                let mut reference = vec![0.0; len];
                world.all_reduce_into(&input[..], &mut reference[..], SystemOperation::sum());
                let local = bit_mismatches(&data, &reference);
                let (worst, _) = ctx.all_reduce_extremes(local as f64);
                assert_eq!(
                    worst, 0.0,
                    "len {len}: in-place sum differs from the two-buffer Allreduce in \
                     {worst} elements on some rank (this rank: {local})"
                );
            }
        }
        let worst = cross_rank_mismatches(&ctx, &data);
        assert_eq!(worst, 0, "len {len}: ranks disagree in {worst} elements");
        if ctx.is_root() {
            eprintln!(
                "[in-place] np {} len {len}: bit-identical to the two-buffer Allreduce \
                 and across ranks",
                ctx.size
            );
        }
    }
}

#[test]
fn chunked_sum_covers_every_element_exactly_once() {
    let ctx = ParallelContext::new();
    // Small integers: every partial sum is exact, so the expected total is
    // known on every rank whatever order MPI combines the ranks in.
    let len = 1003;
    let value = |rank: usize, i: usize| ((rank * 31 + i * 7) % 97) as f64;
    for max_count in [1usize, 2, 7, 1000, 1003, 1004, usize::MAX] {
        let mut data: Vec<f64> = (0..len).map(|i| value(ctx.rank, i)).collect();
        ctx.all_reduce_sum_in_chunks(&mut data, max_count);
        for (i, got) in data.iter().enumerate() {
            let want: f64 = (0..ctx.size).map(|r| value(r, i)).sum();
            assert_eq!(*got, want, "max_count {max_count}: element {i}");
        }
    }
    // Empty input is not an error and issues nothing.
    ctx.all_reduce_sum_in_chunks(&mut [], 7);
    ctx.all_reduce_sum(&mut []);
}

#[test]
fn array_sum_reduces_in_logical_order_for_any_layout() {
    let ctx = ParallelContext::new();
    let (rows, cols) = (5, 3);
    let value = |rank: usize, i: usize, j: usize| (rank * 100 + i * 10 + j) as f64;
    let want = |i: usize, j: usize| -> f64 { (0..ctx.size).map(|r| value(r, i, j)).sum() };

    // Standard (row-major) layout.
    let mut c = Array2::from_shape_fn((rows, cols), |(i, j)| value(ctx.rank, i, j));
    ctx.all_reduce_sum_array(&mut c);
    // Column-major layout: contiguous, but not in logical order.
    let mut f = Array2::from_shape_fn((rows, cols).f(), |(i, j)| value(ctx.rank, i, j));
    ctx.all_reduce_sum_array(&mut f);
    // A strided view (every other row of a larger array): not contiguous.
    let mut big = Array2::from_shape_fn((2 * rows, cols), |(i, j)| {
        if i % 2 == 0 {
            value(ctx.rank, i / 2, j)
        } else {
            -1.0
        }
    });
    {
        let mut view = big.slice_mut(ndarray::s![..;2, ..]);
        ctx.all_reduce_sum_array(&mut view);
    }

    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(c[[i, j]], want(i, j), "row-major ({i},{j})");
            assert_eq!(f[[i, j]], want(i, j), "column-major ({i},{j})");
            assert_eq!(big[[2 * i, j]], want(i, j), "strided view ({i},{j})");
            assert_eq!(big[[2 * i + 1, j]], -1.0, "strided view touched a gap row");
        }
    }
}

#[test]
fn node_plan_per_rank_is_the_rounded_up_mean_of_the_ranks_plans() {
    use ferric_core::memory::node_plan_per_rank;
    let ctx = ParallelContext::new();
    // Plans that differ per rank and do not divide evenly.
    let plan = |r: usize| (11usize << 30) - r * (3 << 30) + r;
    let got = node_plan_per_rank(&ctx, plan(ctx.rank));
    let want = (0..ctx.size).map(plan).sum::<usize>().div_ceil(ctx.size);
    assert_eq!(got, want, "rank {} of {}", ctx.rank, ctx.size);
    // Equal plans: the plan itself, on every rank.
    assert_eq!(node_plan_per_rank(&ctx, 6 << 30), 6 << 30);
    assert_eq!(node_plan_per_rank(&ctx, 0), 0);
}
