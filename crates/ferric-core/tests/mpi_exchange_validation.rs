//! The ragged exchanges (`ParallelContext::all_to_all_v` and
//! `all_to_all_varcount`) refuse bad input on EVERY rank, together, when only
//! ONE rank's input is bad, and move the same bits as before when it is good.
//!
//! A rank that returned its error alone would leave its peers waiting in the
//! exchange: a hang, not an error. Each injected fault below is given to the
//! LAST rank only (at one rank: the only one), and every rank must come back
//! with an `Err` within the watchdog's deadline; a following valid exchange
//! proves the ranks are still in step. The faults:
//!
//! * `all_to_all_v`: counts that do not sum to the send length, one count too
//!   few, and counts whose sum overflows `usize`;
//! * `all_to_all_varcount`: a send sum that does not match, count vectors one
//!   entry short of the rank count (equal lengths, so a length-equality check
//!   alone passes them; at one rank, empty vectors), a receive count that is
//!   not what the peer sends (locally consistent, so only the count exchange
//!   sees it), and a count over MPI's `int` (simulated with the
//!   test-only `set_exchange_count_limit_for_tests` on that rank, rather than
//!   a 16 GB message).
//!
//! Without a multi-rank world (`-np 1`) the exchanges make no MPI call and
//! keep their documented local behaviour, which the tests check instead where
//! it differs.
//!
//! Build and launch, as CI does:
//!   cargo test -p ferric-core --features mpi --test mpi_exchange_validation --no-run
//!   mpirun -np 3 <binary> --nocapture --test-threads=1
#![cfg(feature = "mpi")]

use ferric_core::parallel::{set_exchange_count_limit_for_tests, ParallelContext};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Ends the process (and with it the `mpirun` job) if the test holding it has
/// not finished within `secs`: a rank stuck in an exchange its peers left
/// must fail the run, not hang it.
struct Watchdog(Arc<AtomicBool>);

impl Watchdog {
    fn arm(what: &'static str, secs: u64) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&done);
        std::thread::spawn(move || {
            let start = Instant::now();
            while !flag.load(Ordering::SeqCst) {
                if start.elapsed() > Duration::from_secs(secs) {
                    eprintln!("WATCHDOG: {what} still running after {secs} s: a rank is stuck");
                    std::process::exit(124);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        Self(done)
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Values rank `src` sends rank `dst`: how many, and their (exact, rank- and
/// index-dependent) bits.
fn count(src: usize, dst: usize) -> usize {
    1 + (src + 2 * dst) % 3
}
fn value(src: usize, dst: usize, i: usize) -> f64 {
    (src * 1_000_003 + dst * 1009 + i) as f64 * std::f64::consts::PI
}

/// This rank's send buffer and per-destination counts, and the counts and
/// buffer it must receive.
fn payload(ctx: &ParallelContext) -> (Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>) {
    let (me, n) = (ctx.rank, ctx.size);
    let send_counts: Vec<usize> = (0..n).map(|d| count(me, d)).collect();
    let send: Vec<f64> = (0..n)
        .flat_map(|d| (0..count(me, d)).map(move |i| value(me, d, i)))
        .collect();
    let recv_counts: Vec<usize> = (0..n).map(|s| count(s, me)).collect();
    let want: Vec<f64> = (0..n)
        .flat_map(|s| (0..count(s, me)).map(move |i| value(s, me, i)))
        .collect();
    (send, send_counts, recv_counts, want)
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// One valid exchange of each kind delivers exactly the expected bits, and
/// every rank agrees it did.
fn assert_valid_exchanges(ctx: &ParallelContext, after: &str) {
    let (send, send_counts, recv_counts, want) = payload(ctx);
    let multi = ctx.world().is_some();
    let (recv, offsets) = ctx
        .all_to_all_v(&send, &send_counts)
        .unwrap_or_else(|e| panic!("{after}: valid all_to_all_v refused: {e}"));
    let v_ok = if multi {
        let mut at = vec![0usize];
        for c in &recv_counts {
            at.push(at.last().unwrap() + c);
        }
        same_bits(&recv, &want) && offsets == at
    } else {
        same_bits(&recv, &send) && offsets == vec![0, send.len()]
    };
    let recv = ctx
        .all_to_all_varcount(send.clone(), &send_counts, &recv_counts)
        .unwrap_or_else(|e| panic!("{after}: valid all_to_all_varcount refused: {e}"));
    let var_ok = same_bits(&recv, if multi { &want } else { &send });
    assert!(
        ctx.all_true(v_ok && var_ok, "test: exchanges ok"),
        "{after}: a valid exchange delivered other bits on some rank \
         (this rank: all_to_all_v {v_ok}, all_to_all_varcount {var_ok})"
    );
}

/// `outcome` is an error on every rank; the ranks are still in step after it.
fn assert_refused_everywhere<T: std::fmt::Debug>(
    ctx: &ParallelContext,
    what: &str,
    outcome: Result<T, ferric_core::FerricError>,
) {
    let refused = outcome.is_err();
    if let Err(e) = &outcome {
        eprintln!("[rank {}] {what}: {e}", ctx.rank);
    }
    assert!(
        ctx.all_true(refused, "test: refused"),
        "{what}: some rank was not refused (this rank: {outcome:?})"
    );
    assert_valid_exchanges(ctx, what);
}

fn is_faulty(ctx: &ParallelContext) -> bool {
    ctx.rank + 1 == ctx.size
}

#[test]
fn valid_exchanges_deliver_the_expected_bits() {
    let _dog = Watchdog::arm("valid_exchanges_deliver_the_expected_bits", 120);
    let ctx = ParallelContext::new();
    assert_valid_exchanges(&ctx, "valid");
    // An empty exchange is valid too.
    let zeros = vec![0usize; ctx.size];
    let (recv, offsets) = ctx.all_to_all_v(&[], &zeros).expect("empty all_to_all_v");
    assert!(recv.is_empty() && offsets == vec![0; ctx.size + 1]);
    let recv = ctx
        .all_to_all_varcount(Vec::new(), &zeros, &zeros)
        .expect("empty all_to_all_varcount");
    assert!(recv.is_empty());
}

#[test]
fn all_to_all_v_refuses_one_ranks_bad_counts_everywhere() {
    let _dog = Watchdog::arm("all_to_all_v_refuses_one_ranks_bad_counts_everywhere", 120);
    let ctx = ParallelContext::new();
    let (send, mut counts, _, _) = payload(&ctx);
    let faulty = is_faulty(&ctx);

    // Counts summing to one more than the send length.
    let mut bad = counts.clone();
    if faulty {
        bad[0] += 1;
    }
    assert_refused_everywhere(&ctx, "sum != len", ctx.all_to_all_v(&send, &bad));

    // One count too few.
    let mut short = counts.clone();
    if faulty {
        short.pop();
    }
    let short_send = if faulty {
        &send[..short.iter().sum::<usize>()]
    } else {
        &send[..]
    };
    assert_refused_everywhere(&ctx, "too few counts", ctx.all_to_all_v(short_send, &short));

    // Counts whose sum overflows usize (a checked sum, not a wrap or a panic).
    if faulty {
        counts[0] = usize::MAX;
        if let Some(c) = counts.get_mut(1) {
            *c = 2;
        }
    }
    assert_refused_everywhere(&ctx, "overflowing sum", ctx.all_to_all_v(&send, &counts));
}

#[test]
fn all_to_all_v_refuses_one_ranks_oversized_count_everywhere() {
    let _dog = Watchdog::arm("all_to_all_v_refuses_one_ranks_oversized_count", 120);
    let ctx = ParallelContext::new();
    let (send, counts, _, _) = payload(&ctx);
    if is_faulty(&ctx) {
        set_exchange_count_limit_for_tests(0);
    }
    let outcome = ctx.all_to_all_v(&send, &counts);
    set_exchange_count_limit_for_tests(usize::MAX);
    if ctx.world().is_some() {
        assert_refused_everywhere(&ctx, "count over the limit", outcome);
    } else {
        // No MPI call at one rank, so no MPI count to exceed.
        assert!(outcome.is_ok());
    }
}

#[test]
fn all_to_all_varcount_refuses_one_ranks_bad_counts_everywhere() {
    let _dog = Watchdog::arm("all_to_all_varcount_refuses_one_ranks_bad_counts", 120);
    let ctx = ParallelContext::new();
    let (send, send_counts, recv_counts, _) = payload(&ctx);
    let faulty = is_faulty(&ctx);

    // A send sum that does not match the send length.
    let mut bad = send_counts.clone();
    if faulty {
        bad[0] += 1;
    }
    assert_refused_everywhere(
        &ctx,
        "varcount sum != len",
        ctx.all_to_all_varcount(send.clone(), &bad, &recv_counts),
    );

    // Both vectors one entry short of the rank count (equal lengths).
    let (mut s, mut r) = (send_counts.clone(), recv_counts.clone());
    if faulty {
        s.pop();
        r.pop();
    }
    let sent = if faulty {
        send[..s.iter().sum::<usize>()].to_vec()
    } else {
        send.clone()
    };
    // At one rank the vectors are empty: still one count too few per side.
    let outcome = ctx.all_to_all_varcount(sent, &s, &r);
    assert_refused_everywhere(&ctx, "varcount short vectors", outcome);

    // Locally consistent counts, but one more value expected from rank 0
    // than rank 0 sends here.
    let mut expect_more = recv_counts.clone();
    if faulty {
        expect_more[0] += 1;
    }
    assert_refused_everywhere(
        &ctx,
        "varcount receive count != peer's send count",
        ctx.all_to_all_varcount(send.clone(), &send_counts, &expect_more),
    );
}

#[test]
fn all_to_all_varcount_refuses_one_ranks_oversized_count_everywhere() {
    let _dog = Watchdog::arm("all_to_all_varcount_refuses_one_ranks_oversized_count", 120);
    let ctx = ParallelContext::new();
    let (send, send_counts, recv_counts, _) = payload(&ctx);
    if is_faulty(&ctx) {
        set_exchange_count_limit_for_tests(0);
    }
    let outcome = ctx.all_to_all_varcount(send, &send_counts, &recv_counts);
    set_exchange_count_limit_for_tests(usize::MAX);
    if ctx.world().is_some() {
        assert_refused_everywhere(&ctx, "varcount count over the limit", outcome);
    } else {
        assert!(outcome.is_ok());
    }
}
