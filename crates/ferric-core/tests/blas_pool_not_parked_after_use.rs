//! `init_threading` does not stop the OpenBLAS pool when BLAS has been used
//! before it: workers may be computing, and a stop request they do not see
//! hangs the join for ever. Only the first use of BLAS in the process may
//! park (`blas_pool_parking.rs`).
//! The same holds for the other stop in `init_threading`, the one that shortens
//! the workers' timeout: `OPENBLAS_THREAD_TIMEOUT` is unset here, so it would run.
#![cfg(target_os = "linux")]

use ferric_core::blas_ffi::dgemm_;
use ferric_core::blas_threads::{init_threading, with_blas_threads};
use ndarray::Array2;

fn int_symbol(name: &std::ffi::CStr) -> Option<*const i32> {
    // SAFETY: a plain symbol lookup in the global scope.
    let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!p.is_null()).then_some(p as *const i32)
}

fn read(p: *const i32) -> i32 {
    // SAFETY: OpenBLAS's `int` globals; nothing changes them while this reads.
    unsafe { std::ptr::read_volatile(p) }
}

#[test]
fn a_pool_in_use_is_left_running() {
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("OPENBLAS_THREAD_TIMEOUT") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("OPENBLAS_NUM_THREADS") };
    let (Some(num), Some(avail)) = (
        int_symbol(c"blas_num_threads"),
        int_symbol(c"blas_server_avail"),
    ) else {
        eprintln!("skipped: this OpenBLAS does not export its pool size");
        return;
    };
    // BLAS first: a threaded GEMM starts the pool.
    let n = 200i32;
    let a = Array2::<f64>::from_elem((n as usize, n as usize), 0.5);
    let mut c = Array2::<f64>::zeros(a.raw_dim());
    with_blas_threads(3, || {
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
    });
    if read(avail) != 1 {
        eprintln!("skipped: this OpenBLAS ran the GEMM without a pool");
        return;
    }
    let size = read(num);
    init_threading();
    assert_eq!(
        read(avail),
        1,
        "init_threading stopped a pool that was in use"
    );
    assert_eq!(
        read(num),
        size,
        "init_threading resized a pool that was in use"
    );
}
