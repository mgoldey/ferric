//! Cost of one serial-section BLAS raise, against the size of the call it wraps.
//!
//! Usage: `blas_raise_crossover [op] [rounds]` (op: gemm | eigh | both; default both, 3 rounds).
//! Run with `RAYON_NUM_THREADS` set to the serial-section width you want to price.
//!
//! Every sample is one call inside its own `with_blas_threads(w, ..)` scope,
//! exactly as a call site that raises per call does it: at a baseline of 1
//! each scope restarts OpenBLAS's thread server on entry and parks it on exit
//! (see `ferric_core::blas_threads`). The same call inside
//! `with_blas_threads(1, ..)` (no raise, no park) is the reference. Blocks of
//! the two alternate, `rounds` times; the line per size reports the minimum
//! over rounds of the per-call wall and CPU (user + system) time of each.
//!
//! The crossover is the smallest size at which the raised call's wall time
//! beats the single-threaded one; below it a per-call raise only costs. The
//! last column says whether the raised call returned the single-threaded bits.

use ferric_core::blas_ffi::dgemm_;
use ferric_core::blas_threads::{init_threading, opt_in_blas_threads, with_blas_threads};
use ferric_core::linalg::{eigh_dc, Uplo};
use ndarray::Array2;
use std::time::Instant;

fn matrix(n: usize, seed: u64) -> Array2<f64> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let b = Array2::from_shape_fn((n, n), |_| next());
    &b + &b.t()
}

/// (user, system) CPU seconds of this process.
#[cfg(unix)]
fn cpu_seconds() -> (f64, f64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let t = |tv: libc::timeval| tv.tv_sec as f64 + tv.tv_usec as f64 * 1e-6;
    (t(ru.ru_utime), t(ru.ru_stime))
}

/// No process CPU clock is read on this platform; the CPU columns show NaN.
#[cfg(not(unix))]
fn cpu_seconds() -> (f64, f64) {
    (f64::NAN, f64::NAN)
}

fn gemm(a: &Array2<f64>, b: &Array2<f64>, c: &mut Array2<f64>) {
    let n = a.nrows() as i32;
    let (one, zero) = (1.0f64, 0.0f64);
    let t = b'N';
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
            b.as_ptr(),
            &n,
            &zero,
            c.as_mut_ptr(),
            &n,
        );
    }
}

/// (wall s, user s, sys s) per call over `reps` calls, each in its own scope.
fn block(width: usize, reps: usize, f: &mut dyn FnMut()) -> (f64, f64, f64) {
    let (u0, s0) = cpu_seconds();
    let t0 = Instant::now();
    for _ in 0..reps {
        with_blas_threads(width, &mut *f);
    }
    let wall = t0.elapsed().as_secs_f64();
    let (u1, s1) = cpu_seconds();
    let r = reps as f64;
    (wall / r, (u1 - u0) / r, (s1 - s0) / r)
}

fn main() {
    init_threading();
    let args: Vec<String> = std::env::args().collect();
    let op = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("both")
        .to_string();
    let rounds: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    let width = opt_in_blas_threads();
    println!("# serial width {width}; per-call microseconds, min over {rounds} rounds");
    println!("op\tn\tflops\twall_raised\twall_1\tcpu_raised\tcpu_1\tsys_raised\tsys_1\twall_ratio\tsame_bits");
    let sizes = [
        8usize, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512,
    ];
    let ops: Vec<&str> = match op.as_str() {
        "gemm" => vec!["gemm"],
        "eigh" => vec!["eigh"],
        _ => vec!["gemm", "eigh"],
    };
    for &op in &ops {
        for &n in &sizes {
            let a = matrix(n, 1);
            let b = matrix(n, 2);
            let mut c = Array2::<f64>::zeros((n, n));
            let mut sink = 0.0f64;
            let flops = match op {
                "gemm" => 2.0 * (n as f64).powi(3),
                _ => 9.0 * (n as f64).powi(3),
            };
            let mut call = || match op {
                "gemm" => gemm(&a, &b, &mut c),
                _ => {
                    let (w, _) = eigh_dc(&a, Uplo::Lower).expect("eigh");
                    sink += w[0];
                }
            };
            // Size the block to ~40 ms at one thread.
            let (probe, _, _) = block(1, 3, &mut call);
            let reps = ((0.04 / probe.max(1e-7)) as usize).clamp(5, 20000);
            let mut best_r = (f64::MAX, f64::MAX, f64::MAX);
            let mut best_1 = (f64::MAX, f64::MAX, f64::MAX);
            for _ in 0..rounds {
                let r = block(width, reps, &mut call);
                let o = block(1, reps, &mut call);
                best_r = (
                    best_r.0.min(r.0),
                    best_r.1.min(r.1 + r.2),
                    best_r.2.min(r.2),
                );
                best_1 = (
                    best_1.0.min(o.0),
                    best_1.1.min(o.1 + o.2),
                    best_1.2.min(o.2),
                );
            }
            // Does the raised call give the single-threaded bits?
            let result = || -> Vec<f64> {
                if op == "gemm" {
                    let mut c = Array2::<f64>::zeros((n, n));
                    gemm(&a, &b, &mut c);
                    c.into_raw_vec_and_offset().0
                } else {
                    let (w, v) = eigh_dc(&a, Uplo::Lower).expect("eigh");
                    w.into_iter().chain(v.iter().copied()).collect()
                }
            };
            let raised = with_blas_threads(width, result);
            let single = with_blas_threads(1, result);
            let same_bits = raised
                .iter()
                .zip(&single)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            let us = 1e6;
            println!(
                "{op}\t{n}\t{flops:.3e}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.2}\t{same_bits}",
                best_r.0 * us,
                best_1.0 * us,
                best_r.1 * us,
                best_1.1 * us,
                best_r.2 * us,
                best_1.2 * us,
                best_r.0 / best_1.0
            );
            std::hint::black_box(sink);
        }
    }
}
