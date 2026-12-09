//! [`ferric_core::linalg::CholeskyFactor::solve_in_place`]: `B ← V⁻¹ B` by two
//! right-side triangular solves on `B`'s own buffer, in fixed column blocks on
//! the rayon pool.
//!
//! Oracle: [`CholeskyFactor::solve_by_dpotrs`], the replaced schedule
//! (transposed copy, `dpotrs_`, copy back): an independent schedule of the
//! same backward-stable solve.
//!
//! Stability: on an ill-conditioned metric (κ = 1e10) with right-hand sides
//! in its large modes (a fitted RI integral against its Coulomb metric), a
//! backward-stable solve leaves a normwise residual
//! `‖V X − B‖ / (‖V‖ ‖X‖)` of a few ε, while multiplying by an explicit `V⁻¹`
//! leaves ~κ ε. That rounding is what moved the DF gradient's own-gradient FD
//! Hessians by 100x (2026-12-06), so the bar here is the backward-stability
//! one, `8 n ε`.

use ferric_core::linalg::{CholeskyFactor, CHOL_SOLVE_COL_BLOCK};
use ndarray::{s, Array2};

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

fn random(n: usize, k: usize, seed: u64) -> Array2<f64> {
    let mut r = lcg(seed);
    Array2::from_shape_fn((n, k), |_| r())
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn frob(a: &Array2<f64>) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// A well-conditioned SPD matrix `M Mᵀ + n I`.
fn spd(n: usize, seed: u64) -> Array2<f64> {
    let m = random(n, n, seed);
    m.dot(&m.t()) + Array2::<f64>::eye(n) * (n as f64)
}

/// Agrees with the `dpotrs_` oracle for a width with several blocks and a
/// ragged last one, on a whole array and on a strided column band (row
/// stride > band width), and is bit-identical on 1 and 4 threads.
/// FAILS if a block is skipped or paired with the wrong columns, if only one
/// of the two triangular solves runs, if the transposes are swapped, or if
/// the leading dimension is the band width instead of the row stride.
#[test]
fn solve_in_place_matches_dpotrs_and_ignores_thread_count() {
    let (n, k) = (97, 2 * CHOL_SOLVE_COL_BLOCK + 37);
    let v = spd(n, 3);
    let b = random(n, k, 4);
    let chol = CholeskyFactor::new(&v).unwrap();
    let want = chol.solve_by_dpotrs(b.clone()).unwrap();
    let scale = max_abs(&want);

    let mut got = b.clone();
    chol.solve_in_place(got.view_mut()).unwrap();
    let d = max_abs(&(&got - &want)) / scale;
    assert!(d < 1e-13, "whole array vs dpotrs: {d:e}");

    let (c0, c1) = (5, k - 3);
    let mut banded = b.clone();
    chol.solve_in_place(banded.slice_mut(s![.., c0..c1]))
        .unwrap();
    let d = max_abs(&(&banded.slice(s![.., c0..c1]) - &want.slice(s![.., c0..c1]))) / scale;
    assert!(d < 1e-13, "column band vs dpotrs: {d:e}");
    assert_eq!(
        banded.slice(s![.., ..c0]),
        b.slice(s![.., ..c0]),
        "columns outside the band were written"
    );
    assert_eq!(banded.slice(s![.., c1..]), b.slice(s![.., c1..]));

    let run_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut x = b.clone();
        pool.install(|| chol.solve_in_place(x.view_mut())).unwrap();
        x
    };
    assert_eq!(
        run_on(1),
        run_on(4),
        "the solve must not depend on the thread count"
    );

    assert!(chol.solve_in_place(b.t().to_owned().view_mut()).is_err());
}

/// Backward stability on an ill-conditioned metric (κ = 1e10, right-hand
/// sides `B = V X` in its large modes): residual `‖V X̂ − B‖_F /
/// (‖V‖_F ‖X̂‖_F) < 8 n ε`. FAILS when the solve multiplies by an explicit
/// inverse (Cholesky `L⁻ᵀ L⁻¹`), which leaves ~κ ε.
#[test]
fn solve_in_place_is_backward_stable_on_an_ill_conditioned_metric() {
    let (n, k) = (120, CHOL_SOLVE_COL_BLOCK + 41);
    // Q from the QR of a random matrix (modified Gram-Schmidt twice).
    let mut q = random(n, n, 21);
    for _ in 0..2 {
        for j in 0..n {
            for i in 0..j {
                let d = q.column(i).dot(&q.column(j));
                let qi = q.column(i).to_owned();
                q.column_mut(j).scaled_add(-d, &qi);
            }
            let nrm = q.column(j).dot(&q.column(j)).sqrt();
            q.column_mut(j).mapv_inplace(|x| x / nrm);
        }
    }
    let lam: Vec<f64> = (0..n)
        .map(|i| 10f64.powf(-10.0 * i as f64 / (n - 1) as f64))
        .collect();
    let mut ql = q.clone();
    for (mut col, &l) in ql.columns_mut().into_iter().zip(&lam) {
        col *= l;
    }
    let mut v = ql.dot(&q.t());
    let vt = v.t().to_owned();
    v = 0.5 * (&v + &vt);
    let b = v.dot(&random(n, k, 22));

    let chol = CholeskyFactor::new(&v).unwrap();
    let mut x = b.clone();
    chol.solve_in_place(x.view_mut()).unwrap();
    let res = frob(&(v.dot(&x) - &b)) / (frob(&v) * frob(&x));
    let bar = 8.0 * n as f64 * f64::EPSILON;
    eprintln!("ill-conditioned metric: normwise residual {res:.2e} (bar {bar:.2e})");
    assert!(res < bar, "normwise residual {res:.3e} >= {bar:.3e}");
}
