//! `init_threading` stops OpenBLAS's start-up workers and shrinks the pool to
//! the serial width, once, when it is the first thing to use BLAS. After that
//! a scope that asks for more threads must still work, alone and next to other
//! threads' calls, and a call of `init_threading` after BLAS has run must not
//! stop a pool that is in use.
//!
//! One process, one test each: both depend on what ran before in the process.
//! A hang is what a wrong stop looks like (see `blas_threads_concurrent.rs`),
//! so a watchdog ends the process.
#![cfg(target_os = "linux")]

use ferric_core::blas_ffi::dgemm_;
use ferric_core::blas_threads::{
    blas_max_threads, init_threading, opt_in_blas_threads, with_blas_threads,
};
use ferric_core::linalg::{eigh_dc, Uplo};
use ndarray::Array2;
use std::ffi::CStr;
use std::time::Duration;

/// The address of a data symbol of the OpenBLAS in this process.
fn int_symbol(name: &CStr) -> Option<*const i32> {
    // SAFETY: a plain symbol lookup in the global scope.
    let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!p.is_null()).then_some(p as *const i32)
}

fn read(p: *const i32) -> i32 {
    // SAFETY: OpenBLAS's `int` globals, read while no ferric call changes them.
    unsafe { std::ptr::read_volatile(p) }
}

fn watchdog(seconds: u64) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(seconds));
        eprintln!("HANG: no result after {seconds} s");
        // SAFETY: ends the process at once; `exit` would wait for the pool.
        unsafe { libc::_exit(101) };
    });
}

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

#[test]
fn the_parked_pool_grows_again_and_gives_the_same_results() {
    watchdog(300);
    // The default path of `init_threading`: baseline 1, no user timeout.
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("OPENBLAS_NUM_THREADS") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("OPENBLAS_THREAD_TIMEOUT") };
    let (Some(num), Some(avail)) = (
        int_symbol(c"blas_num_threads"),
        int_symbol(c"blas_server_avail"),
    ) else {
        eprintln!("skipped: this OpenBLAS does not export its pool size");
        return;
    };
    let before = read(num);
    init_threading();
    let width = opt_in_blas_threads();
    let after = read(num);
    assert_eq!(read(avail), 0, "the workers were not stopped");
    assert_eq!(
        after as usize,
        (before as usize).min(width),
        "pool size {before} at load, serial width {width}"
    );

    // Results at one thread are the reference.
    let a = matrix(200);
    let scale = 200.0f64 * 200.0;
    let (product, levels) =
        with_blas_threads(1, || (gemm(&a), eigh_dc(&a, Uplo::Lower).unwrap().0));
    let check = |what: &str| {
        let p = gemm(&a);
        let w = eigh_dc(&a, Uplo::Lower).unwrap().0;
        assert!(
            p.iter()
                .zip(&product)
                .all(|(x, y)| (x - y).abs() <= 1e-11 * scale),
            "{what}: GEMM changed"
        );
        assert!(
            w.iter()
                .zip(&levels)
                .all(|(x, y)| (x - y).abs() <= 1e-10 * scale),
            "{what}: eigenvalues changed"
        );
    };

    // Above the shrunken size, one thread at a time and then several at once.
    let cap = blas_max_threads().unwrap_or(64);
    let above = [width + 1, width + 3, 2 * width + 2].map(|n| n.min(cap));
    for n in above {
        with_blas_threads(n, || check(&format!("{n} threads")));
        assert!(
            read(avail) == 1,
            "pool not running after a {n}-thread scope"
        );
        assert!(read(num) as usize >= n.min(cap), "pool did not grow to {n}");
    }
    std::thread::scope(|s| {
        for n in above {
            let check = &check;
            s.spawn(move || {
                for _ in 0..5 {
                    with_blas_threads(n, || check("concurrent"));
                }
            });
        }
    });
}
