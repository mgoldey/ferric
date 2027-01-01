//! Real-env FERRIC_BLAS_THREADS raise tests for the B4 wrapped site
//! (the projection route of static_eigs.rs) and its operator route.
//!
//! These tests live in their own integration-test binary — NOT in the lib
//! test binary — because they raise the *process-global* OpenBLAS thread
//! count (via FERRIC_BLAS_THREADS → with_blas_threads). OpenBLAS in
//! multi-threaded mode is not safe against concurrent callers in the same
//! process: a raised count live while any other test thread runs GEMM/eigh
//! concurrently silently corrupts results. Here the process runs only the
//! tests in this file, and every test takes ENV_LOCK for its whole body.
//! (2026-11-08: concurrent callers at a raised count did NOT corrupt results
//! on OpenBLAS 0.3.26 — 2-4 threads plus a thread flipping the count stayed
//! within 1.2e-14 of the 1-thread reference.
//! The serialization below is kept so each test compares one count at a time.)

use ferric_rpa::static_eigs::{operator_static_eigs, projected_static_eigs};
use ndarray::{array, Array2};
use std::sync::Mutex;

// Serialize ALL tests in this binary: the harness still runs tests on
// parallel threads within one binary, and a raised BLAS count must never be
// live while another test computes.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn toy_dielectric(v_mat: &Array2<f64>) -> Array2<f64> {
    let fixed = array![[2.0f64, 0.5], [0.5, 3.0]];
    v_mat.t().dot(&fixed.dot(v_mat))
}

/// FERRIC_BLAS_THREADS=2 (umbrella var; the eigensolve's own var unset) must
/// reproduce the exact same eigenpairs as the default (1 thread) —
/// this exercises the B4 wrapped site (operator_static_eigs'
/// with_blas_threads scope) end-to-end through the real env resolver.
/// Bit-identical is expected HERE because the 2×2 problem is far below
/// OpenBLAS's threading threshold (it stays single-threaded regardless of
/// the count). At production sizes multi-threaded BLAS changes the reduction
/// order (~1e-15 drift) — see ferric-gw/tests/blas_raise_identity.rs, which
/// measures that.
#[test]
fn projection_route_identical_across_blas_thread_counts() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_BLAS_THREADS") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_LANCZOS_BLAS_THREADS") };

    let run = || projected_static_eigs(2, 20, None, toy_dielectric).unwrap();

    let baseline = run();

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_BLAS_THREADS", "2") };
    let raised = run();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_BLAS_THREADS") };

    assert_eq!(baseline.eigenvalues, raised.eigenvalues);
    assert_eq!(baseline.eigenvectors, raised.eigenvectors);
}

/// Same check for the operator route.
#[test]
fn operator_route_identical_across_blas_thread_counts_via_umbrella() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_BLAS_THREADS") };
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_LANCZOS_BLAS_THREADS") };

    let a = array![[2.0f64, 0.5, 0.0], [0.5, 3.0, 0.1], [0.0, 0.1, 1.5]];
    let matvec = |v: &Array2<f64>| a.dot(v);

    let run = || operator_static_eigs(3, 3, matvec).unwrap();

    let baseline = run();

    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_BLAS_THREADS", "2") };
    let raised = run();
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_BLAS_THREADS") };

    assert_eq!(baseline.eigenvalues, raised.eigenvalues);
    assert_eq!(baseline.eigenvectors, raised.eigenvectors);
}
