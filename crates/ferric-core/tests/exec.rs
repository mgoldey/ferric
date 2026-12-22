//! [`ferric_core::exec`]: the order and bits of tiles at any pool size, the
//! bound on waiting results, nested regions, panics, and several callers at
//! once.

use ferric_core::blas_threads::{
    current_blas_threads, effective_blas_threads, init_threading, opt_in_blas_threads,
    set_serial_blas_threads, with_blas_threads,
};
use ferric_core::exec::{in_pool, may_use_device, on_driver, Exec, WorkerWidth};
use ndarray::Array2;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

const POOLS: [usize; 3] = [1, 2, 6];

/// OpenBLAS's count and the serial-section setting belong to the process, and
/// the harness runs the tests of this file on parallel threads.
fn alone() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_threading();
    guard
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// The `i`-th partial of a sum whose value depends on the order it is added in.
fn partial(i: usize) -> Array2<f64> {
    let a = Array2::from_shape_fn((31, 47), |(r, c)| ((r * 7 + c * 3 + i) as f64).sin());
    let scale = 10f64.powi((i * 5 % 13) as i32 - 6);
    a.dot(&a.t()) * scale
}

fn bits(a: &Array2<f64>) -> Vec<u64> {
    a.iter().map(|v| v.to_bits()).collect()
}

/// `tiles` consumes in index order and gives the bits of a plain loop at every
/// pool size and every width. FAILS if results are consumed as they finish, or
/// if a wave is consumed out of order.
#[test]
fn tiles_sum_in_index_order_with_the_same_bits_at_any_pool_size() {
    let _g = alone();
    let n = 17;
    let sum = |order: &mut dyn Iterator<Item = usize>| {
        let mut s = Array2::<f64>::zeros((31, 31));
        order.for_each(|i| s += &partial(i));
        s
    };
    let want = sum(&mut (0..n));
    assert_ne!(
        bits(&want),
        bits(&sum(&mut (0..n).rev())),
        "the terms cannot tell one order from another"
    );
    for threads in POOLS {
        for held in [1, 3, 8, usize::MAX] {
            let width = WorkerWidth::beside(1, 0, held);
            let (got, seen) = in_pool(&pool(threads), || {
                let (mut s, mut seen) = (Array2::<f64>::zeros((31, 31)), Vec::new());
                Exec::driver().tiles("test", n, width, partial, |i, p| {
                    seen.push(i);
                    s += &p;
                });
                (s, seen)
            });
            assert_eq!(
                seen,
                (0..n).collect::<Vec<_>>(),
                "{threads} threads, {held}"
            );
            assert_eq!(bits(&got), bits(&want), "{threads} threads, {held} held");
        }
    }
}

/// `tiles_into` runs every job once on its own piece at every pool size.
#[test]
fn tiles_into_writes_every_piece_once() {
    let _g = alone();
    for threads in POOLS {
        let mut out = vec![0.0f64; 1000];
        in_pool(&pool(threads), || {
            let jobs = out.chunks_mut(7).enumerate().collect();
            Exec::driver().tiles_into(jobs, |(k, piece): (usize, &mut [f64])| {
                for (j, x) in piece.iter_mut().enumerate() {
                    *x += (k * 7 + j) as f64;
                }
            });
        });
        assert!(
            out.iter().enumerate().all(|(i, &x)| x == i as f64),
            "{threads} threads"
        );
    }
}

/// No more results exist at once than the width holds, whether the pool is
/// narrower or wider than it. FAILS with `WorkerWidth::wave_len` in place of
/// `held_wave`: a width of 5 on 2 threads then holds all 40.
#[test]
fn waiting_results_are_bounded_by_the_width() {
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);
    struct Held;
    impl Held {
        fn new() -> Self {
            MOST.fetch_max(LIVE.fetch_add(1, SeqCst) + 1, SeqCst);
            Self
        }
    }
    impl Drop for Held {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, SeqCst);
        }
    }
    let _g = alone();
    for (threads, held) in [(1, 3), (2, 5), (6, 4), (6, 1)] {
        MOST.store(0, SeqCst);
        let mut consumed = 0;
        in_pool(&pool(threads), || {
            Exec::driver().tiles(
                "test",
                40,
                WorkerWidth::beside(10, 0, 10 * held),
                |_| Held::new(),
                |_, r| {
                    drop(r);
                    consumed += 1;
                },
            );
        });
        assert_eq!((consumed, LIVE.load(SeqCst)), (40, 0));
        let most = MOST.load(SeqCst);
        assert!(
            (1..=held).contains(&most),
            "{most} results at once on {threads} threads, the width holds {held}"
        );
    }
}

/// A failing tile ends the run, and `consume` has seen a prefix only.
#[test]
fn a_failure_ends_the_run_after_a_prefix() {
    let _g = alone();
    for threads in POOLS {
        let mut seen = Vec::new();
        let got = in_pool(&pool(threads), || {
            Exec::driver().try_tiles(
                "test",
                20,
                WorkerWidth::beside(1, 0, 3),
                || (),
                |_, i| if i == 7 { Err(i) } else { Ok(i) },
                |i, _| seen.push(i),
            )
        });
        assert_eq!(got, Err(7));
        assert!(seen.iter().copied().eq(0..seen.len()) && seen.len() <= 7);
    }
}

/// The message of the panic `f` must end in.
#[cfg(debug_assertions)]
fn panic_of(f: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("no panic");
    match payload.downcast::<String>() {
        Ok(s) => *s,
        Err(p) => p.downcast_ref::<&str>().unwrap_or(&"?").to_string(),
    }
}

/// Both forms are refused in a tile (also on the pool's driver thread, which
/// runs tiles too: that is the 1-thread pool here), in a plain rayon job and
/// under a plain `install`.
#[cfg(debug_assertions)]
#[test]
fn a_nested_region_is_a_debug_assertion() {
    let _g = alone();
    let wide = || Exec::driver().wide(|| ());
    let tiles = || Exec::driver().tiles_into(vec![(); 2], |()| ());
    let forms: [(&str, &(dyn Fn() + Sync)); 2] = [("wide", &wide), ("tiles", &tiles)];
    for (name, nested) in forms {
        let mut said = vec![panic_of(|| pool(2).install(nested))];
        for threads in POOLS {
            said.push(panic_of(|| {
                in_pool(&pool(threads), || {
                    Exec::driver().tiles_into(vec![(); 3], |()| nested())
                })
            }));
        }
        for s in said {
            assert!(
                s.contains(&format!("Exec::driver().{name} inside a rayon worker")),
                "{s}"
            );
        }
        // Allowed again where the driver is.
        nested();
        in_pool(&pool(2), nested);
    }
}

/// A kernel's tiles run on the thread of the tile that calls it, and do not
/// touch the BLAS count from there; on the driver they fan out. FAILS if the
/// driver mark of `in_pool` survives into the tiles that thread runs.
#[test]
fn a_kernel_opens_no_region_inside_a_tile() {
    let _g = alone();
    for threads in POOLS {
        in_pool(&pool(threads), || {
            assert!(on_driver());
            assert_eq!(Exec::kernel().fans_out(), threads > 1);
            for exec in [Exec::kernel(), Exec::until_migrated()] {
                Exec::driver().tiles_into(vec![(); 12], |()| {
                    let me = std::thread::current().id();
                    assert!(!on_driver() && !exec.fans_out());
                    exec.tiles_into(vec![(); 5], |()| {
                        assert_eq!(std::thread::current().id(), me)
                    });
                    exec.wide(|| assert_eq!(std::thread::current().id(), me));
                });
            }
            assert!(on_driver());
        });
        // On a worker this module did not send there.
        pool(threads).install(|| {
            assert!(!on_driver() && !Exec::kernel().fans_out());
            assert_eq!(Exec::until_migrated().fans_out(), threads > 1);
        });
    }
}

/// Device use is refused everywhere inside a pool, so the choice cannot follow
/// which worker takes a job. FAILS with `on_driver()` as the test: the driver of
/// an `in_pool` pool also runs jobs of a plain loop, and those then say yes while
/// the same loop's other jobs say no (asserted for the 1-thread pool, where the
/// driver runs them all).
#[test]
fn a_device_is_used_outside_every_pool_only() {
    use rayon::prelude::*;
    let _g = alone();
    assert!(may_use_device());
    // One tile runs on the calling thread, outside any pool.
    Exec::driver().tiles_into(vec![()], |()| assert!(!may_use_device()));
    for threads in POOLS {
        let p = pool(threads);
        let plain_loop = || -> (Vec<bool>, Vec<bool>) {
            assert!(!may_use_device(), "{threads} threads");
            (0..200)
                .into_par_iter()
                .map(|_| (may_use_device(), on_driver()))
                .unzip()
        };
        let (device, driver) = in_pool(&p, plain_loop);
        assert!(!device.contains(&true), "{threads} threads");
        assert!(
            threads > 1 || !driver.contains(&false),
            "no leak to guard against"
        );
        assert!(
            !p.install(plain_loop).0.contains(&true),
            "{threads} threads"
        );
    }
    assert!(may_use_device());
}

/// `wide` runs at the serial-section count, tiles inside it at one thread, and
/// both put back what they found. On Windows every count here is 1.
#[test]
fn counts_are_set_and_restored() {
    let _g = alone();
    let base = current_blas_threads();
    set_serial_blas_threads(Some(3));
    let raised = effective_blas_threads(3);
    let seen = Exec::driver().wide(|| {
        let inside = current_blas_threads();
        let most = AtomicUsize::new(0);
        Exec::driver().tiles_into(vec![(); 8], |()| {
            most.fetch_max(current_blas_threads(), SeqCst);
        });
        (inside, most.into_inner(), current_blas_threads())
    });
    let in_a_pool = in_pool(&pool(2), || Exec::driver().wide(current_blas_threads));
    assert_eq!(raised, opt_in_blas_threads());
    set_serial_blas_threads(None);
    assert_eq!(seen, (raised, 1, raised));
    assert_eq!(in_a_pool, 1);
    assert_eq!(current_blas_threads(), base);
}

/// A panicking tile reaches the caller; the count, the driver mark and the pool
/// are as before, and no later result was consumed.
#[test]
fn a_panic_in_one_tile_restores_the_count_and_propagates() {
    let _g = alone();
    let base = current_blas_threads();
    for threads in POOLS {
        in_pool(&pool(threads), || {
            let mut seen = Vec::new();
            let caught = with_blas_threads(1, || {
                catch_unwind(AssertUnwindSafe(|| {
                    Exec::driver().tiles(
                        "test",
                        9,
                        WorkerWidth::beside(1, 0, 2),
                        |i| assert!(i != 5, "tile five"),
                        |i, ()| seen.push(i),
                    )
                }))
            });
            assert!(caught.is_err());
            assert!(seen.iter().copied().eq(0..seen.len()) && seen.len() <= 5);
            assert!(on_driver(), "a tile's mark outlived it");
            Exec::driver().tiles_into(vec![(); 9], |()| ());
        });
    }
    // Outside a pool, under a raised count.
    set_serial_blas_threads(Some(3));
    let after = Exec::driver().wide(|| {
        let caught = catch_unwind(AssertUnwindSafe(|| {
            Exec::driver().tiles_into((0..9).collect(), |i: usize| assert!(i != 5, "tile five"))
        }));
        assert!(caught.is_err());
        current_blas_threads()
    });
    let wide_panics = catch_unwind(AssertUnwindSafe(|| {
        Exec::driver().wide::<()>(|| panic!("in wide"))
    }));
    set_serial_blas_threads(None);
    assert!(wide_panics.is_err());
    assert_eq!(after, effective_blas_threads(3));
    assert_eq!(current_blas_threads(), base);
}

/// Whole rounds of the pool, and nothing when the width is narrower than it.
#[test]
fn full_rounds_leave_no_short_round() {
    let _g = alone();
    for (threads, n, held, want) in [
        (1, 5, 1, 5),
        (2, 5, 9, 4),
        (6, 5, 9, 0),
        (6, 14, 9, 12),
        (6, 14, 5, 0),
        (6, 0, 9, 0),
    ] {
        let width = WorkerWidth::beside(1, 0, held);
        let got = in_pool(&pool(threads), || Exec::driver().full_rounds(n, &width));
        assert_eq!(got, want, "{n} jobs on {threads} threads, width {held}");
    }
}

/// Four callers at once, `wide` and `tiles` mixed, on the shared global pool:
/// all finish, with the values of a run alone, and the count ends at the
/// baseline. The values are compared to rounding: a tile may run at the count
/// another caller has raised.
///
/// Needs the BLAS worker pool to stay up between raised scopes. While
/// `with_blas_threads` stops it at the last raised exit, this can hang; the
/// watchdog then ends the process.
#[test]
fn concurrent_callers_finish_with_the_same_values() {
    let _g = alone();
    let base = current_blas_threads();
    let n = 24;
    let a = Array2::from_shape_fn((220, 220), |(i, j)| ((i * 3 + j * 5) as f64).sin());
    let product = a.dot(&a);
    let sum_alone = (0..n).fold(Array2::<f64>::zeros((31, 31)), |s, i| s + partial(i));
    let close = |x: &Array2<f64>, y: &Array2<f64>, scale: f64| {
        x.iter().zip(y).all(|(p, q)| (p - q).abs() <= 1e-12 * scale)
    };
    let largest = sum_alone.iter().fold(0.0f64, |m, v| m.max(v.abs()));

    let finished = AtomicBool::new(false);
    let end = Instant::now() + Duration::from_secs(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            let limit = Instant::now() + Duration::from_secs(60);
            while !finished.load(SeqCst) {
                if Instant::now() > limit {
                    eprintln!("HANG: concurrent Exec callers did not finish in 60 s");
                    std::process::abort();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        let callers: Vec<_> = (0..4)
            .map(|k| {
                let (a, product, sum_alone, close) = (&a, &product, &sum_alone, &close);
                s.spawn(move || {
                    let mut runs = 0;
                    while runs == 0 || Instant::now() < end {
                        if (k + runs) % 2 == 0 {
                            let p = with_blas_threads(4, || a.dot(a));
                            assert!(close(&p, product, 220.0), "a wide product changed");
                            let p = Exec::driver().wide(|| a.dot(a));
                            assert!(close(&p, product, 220.0), "a wide product changed");
                        } else {
                            let mut sum = Array2::<f64>::zeros((31, 31));
                            let mut next = 0;
                            let width = WorkerWidth::beside(1, 0, 5);
                            Exec::driver().tiles("test", n, width, partial, |i, p| {
                                assert_eq!(i, next, "consumed out of order");
                                next += 1;
                                sum += &p;
                            });
                            assert_eq!(next, n);
                            assert!(close(&sum, sum_alone, largest), "a sum of tiles changed");
                        }
                        runs += 1;
                    }
                })
            })
            .collect();
        let results: Vec<_> = callers.into_iter().map(|c| c.join()).collect();
        finished.store(true, SeqCst);
        for r in results {
            r.unwrap();
        }
    });
    assert_eq!(
        current_blas_threads(),
        base,
        "a raised count was left behind"
    );
}
