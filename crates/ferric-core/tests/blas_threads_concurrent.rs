//! Concurrent BLAS from several threads of one process: raised serial
//! sections, 1-thread scopes and calls in no scope at all, at once.
//!
//! The failure this guards against is a hang, not a wrong number: stopping the
//! OpenBLAS workers (`blas_thread_shutdown_`) while another thread's call is
//! still running on them loses the stop request, and the join waits for ever.
//! A watchdog therefore ends the process when the calls stop finishing.
//!
//! `FERRIC_BLAS_STRESS_SECONDS` (default 3) sets how long the stress runs.
#![cfg(unix)]

use ferric_core::blas_ffi::dgemm_;
use ferric_core::blas_threads::{init_threading, with_blas_threads};
use ferric_core::linalg::{eigh_dc, Uplo};
use ndarray::Array2;
use ndarray_linalg::Inverse;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The tests of this file share the process's OpenBLAS pool, and one of them
/// reads the process CPU clock.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// No call finishing for this long is a hang (one call takes milliseconds).
const STALL: Duration = Duration::from_secs(30);

/// A symmetric, diagonally dominant matrix.
fn matrix(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        let d = if i == j { n as f64 } else { 0.0 };
        d + ((i * j) as f64 * 0.37 + (i + j) as f64).sin()
    })
}

fn gemm(a: &Array2<f64>) -> Array2<f64> {
    let n = a.nrows() as i32;
    let mut c = Array2::<f64>::zeros(a.raw_dim());
    let (one, zero, t) = (1.0f64, 0.0f64, b'N');
    // SAFETY: square column-major n x n operands, `c` aliases nothing.
    unsafe {
        dgemm_(
            &t,
            &t,
            &n,
            &n,
            &n,
            &one,
            a.as_ptr(),
            &n,
            a.as_ptr(),
            &n,
            &zero,
            c.as_mut_ptr(),
            &n,
        );
    }
    c
}

fn close(a: &Array2<f64>, b: &Array2<f64>, scale: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-11 * scale)
}

#[test]
fn concurrent_scopes_and_unscoped_calls_neither_hang_nor_change_results() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    init_threading();
    let seconds = std::env::var("FERRIC_BLAS_STRESS_SECONDS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(3.0);
    let a = matrix(160);
    let scale = (160.0f64).powi(2);
    let product = gemm(&a);
    let inverse = a.inv().expect("inverse");
    let levels = eigh_dc(&a, Uplo::Lower).expect("eigh").0;

    let gemm_ok = || assert!(close(&gemm(&a), &product, scale), "GEMM changed");
    let inv_ok = || assert!(close(&a.inv().unwrap(), &inverse, 1.0), "inverse changed");
    let eigh_ok = || {
        let w = eigh_dc(&a, Uplo::Lower).unwrap().0;
        let ok = w
            .iter()
            .zip(&levels)
            .all(|(x, y)| (x - y).abs() < 1e-10 * scale);
        assert!(ok, "eigenvalues changed");
    };
    type Job<'a> = (&'a str, Box<dyn Fn() + Sync + Send + 'a>);
    let jobs: Vec<Job> = vec![
        ("raised eigh", Box::new(|| with_blas_threads(4, eigh_ok))),
        ("raised gemm", Box::new(|| with_blas_threads(3, gemm_ok))),
        (
            "raised, nested 1-thread scope",
            Box::new(|| {
                with_blas_threads(6, || {
                    inv_ok();
                    with_blas_threads(1, gemm_ok);
                    gemm_ok();
                })
            }),
        ),
        (
            "1-thread scope around a parallel region",
            Box::new(|| with_blas_threads(1, || (0..8).into_par_iter().for_each(|_| gemm_ok()))),
        ),
        (
            "parallel region in no scope",
            Box::new(|| (0..8).into_par_iter().for_each(|_| gemm_ok())),
        ),
        ("gemm in no scope", Box::new(gemm_ok)),
        ("inverse in no scope", Box::new(inv_ok)),
    ];
    let calls: Vec<AtomicUsize> = jobs.iter().map(|_| AtomicUsize::new(0)).collect();
    let running = AtomicUsize::new(jobs.len());
    let end = Instant::now() + Duration::from_secs_f64(seconds);
    std::thread::scope(|s| {
        for ((_, job), count) in jobs.iter().zip(&calls) {
            let running = &running;
            s.spawn(move || {
                // Counts down on a panic too, so a failed check is reported as
                // itself and not as a hang.
                struct Done<'a>(&'a AtomicUsize);
                impl Drop for Done<'_> {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::SeqCst);
                    }
                }
                let _done = Done(running);
                // At least once, however late this thread starts.
                loop {
                    job();
                    count.fetch_add(1, Ordering::SeqCst);
                    if Instant::now() >= end {
                        break;
                    }
                }
            });
        }
        // Every job must keep finishing calls: one stuck thread is a hang even
        // while the others go on.
        let mut last: Vec<(usize, Instant)> = calls.iter().map(|_| (0, Instant::now())).collect();
        while running.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(20));
            for (count, seen) in calls.iter().zip(&mut last) {
                let now = count.load(Ordering::SeqCst);
                if now != seen.0 {
                    *seen = (now, Instant::now());
                }
            }
            // A job that finished its time is idle, not stuck: only judge
            // while `end` is ahead, or when nothing at all moves after it.
            let stuck = |t: &(usize, Instant)| t.1.elapsed() > STALL;
            let hung = if Instant::now() < end {
                last.iter().any(stuck)
            } else {
                last.iter().all(stuck)
            };
            if hung {
                eprintln!("HANG: calls finished per job:");
                for ((name, _), c) in jobs.iter().zip(&calls) {
                    eprintln!("  {name}: {}", c.load(Ordering::SeqCst));
                }
                // The stuck threads cannot be joined, and `exit` would run
                // OpenBLAS's destructor, which waits for its pool.
                // SAFETY: ends the process at once.
                unsafe { libc::_exit(101) };
            }
        }
    });
    let counts: Vec<usize> = calls.iter().map(|c| c.load(Ordering::SeqCst)).collect();
    println!("calls finished per job: {counts:?}");
}

/// User + system CPU seconds of this process.
fn cpu_seconds() -> f64 {
    // SAFETY: plain libc query into a zeroed struct.
    let ru = unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        ru
    };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    t(ru.ru_utime) + t(ru.ru_stime)
}

/// After a serial section the OpenBLAS workers must leave the cores to the
/// rayon region that follows. At OpenBLAS's default timeout the 5 workers here
/// poll for about 75 ms each: 0.3 CPU seconds or so on an idle machine.
#[cfg(target_os = "linux")]
#[test]
fn idle_workers_stop_using_the_cpu_after_a_serial_section() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    init_threading();
    if !ferric_core::blas_threads::worker_timeout_shortened()
        || ferric_core::blas_threads::current_blas_threads() > 1
    {
        eprintln!(
            "skipped: the worker timeout is not ferric's (set by the user, a raised \
             baseline, or an OpenBLAS that cannot change it)"
        );
        return;
    }
    let a = matrix(400);
    // The least of a few tries: a loaded machine only adds time.
    let burned = (0..5)
        .map(|_| {
            with_blas_threads(6, || std::hint::black_box(gemm(&a)));
            let t0 = cpu_seconds();
            std::thread::sleep(Duration::from_millis(100));
            cpu_seconds() - t0
        })
        .fold(f64::MAX, f64::min);
    println!("idle CPU in 100 ms after a 6-thread GEMM: {burned:.4} s");
    assert!(
        burned < 0.02,
        "idle workers used {burned:.3} CPU s in 100 ms"
    );
}
