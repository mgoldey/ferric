//! `ferric_core::linalg::gemm` on views with an axis cut to one element.
//!
//! `ndarray` gives such an axis the stride 0 and then runs `general_mat_mul` in
//! `matrixmultiply`, which packs a copy of an operand on the Rust heap. The
//! counting allocator shows that copy, and that `gemm` makes none.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_core::linalg::{contraction_tolerance, gemm};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every method forwards to `System` unchanged; the counter allocates
// nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            ALLOCATED.fetch_add(l.size(), SeqCst);
            System.alloc(l)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            System.dealloc(p, l);
        }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocated(f: impl FnOnce()) -> usize {
    let before = ALLOCATED.load(SeqCst);
    f();
    ALLOCATED.load(SeqCst) - before
}

type Gemm = fn(f64, &ArrayView2<'_, f64>, &ArrayView2<'_, f64>, f64, &mut ArrayViewMut2<'_, f64>);

#[test]
fn a_one_element_axis_stays_in_blas_and_off_the_heap() {
    let mat = |m: usize, n: usize, seed: f64| {
        Array2::from_shape_fn((m, n), |(i, j)| {
            ((i * 37 + j * 11) as f64 * 0.731 + seed).sin()
        })
    };
    let k = 70;
    let ndarray_gemm: Gemm = |x, a, b, y, c| general_mat_mul(x, a, b, y, c);
    let ferric_gemm: Gemm = |x, a, b, y, c| gemm(x, a, b, y, c);
    for (m, n) in [(1, 225), (225, 1)] {
        let (a, b, c0) = (
            mat(m + 2, k, 0.3),
            mat(k, n + 2, 1.1),
            mat(m + 2, n + 2, 2.0),
        );
        let (av, bv) = (a.slice(s![1..=m, ..]), b.slice(s![.., 1..=n]));
        let cut = if m == 1 {
            av.strides()[0]
        } else {
            bv.strides()[1]
        };
        assert_eq!(cut, 0, "ndarray keeps the stride of a one-element axis");
        let run = |f: Gemm| {
            let mut c = c0.clone();
            let bytes = {
                let mut cv = c.slice_mut(s![1..=m, 1..=n]);
                allocated(|| f(0.5, &av, &bv, 2.0, &mut cv))
            };
            (bytes, c)
        };
        let (packed, _) = run(ndarray_gemm);
        let (ours, c) = run(ferric_gemm);
        // One row: all of `b` is packed. One column: `a`, a block at a time.
        let least = if m == 1 { k * n * 8 } else { 1 };
        assert!(
            packed >= least,
            "{m}x{n}: ndarray allocated {packed} B, not {least}"
        );
        assert_eq!(ours, 0, "{m}x{n}: gemm allocated");
        for i in 0..m {
            for j in 0..n {
                let terms = (0..k).map(|x| 0.5 * a[[i + 1, x]] * b[[x, j + 1]]);
                let start = 2.0 * c0[[i + 1, j + 1]];
                let want = start + terms.clone().sum::<f64>();
                let size = start.abs() + terms.map(f64::abs).sum::<f64>();
                let off = (c[[i + 1, j + 1]] - want).abs();
                let bar = contraction_tolerance(k + 1, 3, size);
                assert!(off <= bar, "{m}x{n} [{i},{j}]: off by {off:e}, bar {bar:e}");
            }
        }
    }
}
