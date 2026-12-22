//! Seeded symmetric matrices for the eigensolver tests.

use ndarray::Array2;

/// Marsaglia's 64-bit xorshift.
struct Xorshift64(u64);

impl Xorshift64 {
    /// Uniform in `[-1, 1)`.
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A symmetric matrix whose eigenvalues are `spectrum`: `diag(spectrum)` turned
/// by one plane rotation per index pair, of an angle uniform in `±angle`. The
/// spectrum is exact up to about `n · ε · ‖A‖`. A small angle leaves the matrix
/// diagonally dominant, as a Davidson preconditioner wants it.
pub fn with_spectrum(spectrum: &[f64], angle: f64, seed: u64) -> Array2<f64> {
    let n = spectrum.len();
    let mut rng = Xorshift64(seed);
    let mut a = Array2::zeros((n, n));
    for (k, &w) in spectrum.iter().enumerate() {
        a[(k, k)] = w;
    }
    for p in 0..n {
        for q in p + 1..n {
            let (s, c) = (angle * rng.next_f64()).sin_cos();
            for k in 0..n {
                let (x, y) = (a[(k, p)], a[(k, q)]);
                a[(k, p)] = c * x - s * y;
                a[(k, q)] = s * x + c * y;
            }
            for k in 0..n {
                let (x, y) = (a[(p, k)], a[(q, k)]);
                a[(p, k)] = c * x - s * y;
                a[(q, k)] = s * x + c * y;
            }
        }
    }
    // The two sides round differently.
    0.5 * (&a + &a.t())
}

/// Two uncoupled blocks. The first (20 rows, diagonal from 0.5) holds the
/// smallest diagonal elements, so every unit start vector lies in it. The
/// second (40 rows, diagonal 8, all off-diagonal elements -q) holds the lowest
/// root, 8 - 39 q = 0.2975 for q = 7.9/40, and only the dense start vector
/// reaches it (the start block of the orbital-Hessian Davidson). Returns the matrix and that root.
pub fn hidden_lowest_root() -> (Array2<f64>, f64) {
    let (n1, n2, hi) = (20usize, 40usize, 8.0);
    let q = 7.9 / n2 as f64;
    let a = Array2::from_shape_fn((n1 + n2, n1 + n2), |(i, j)| {
        match (i < n1, j < n1, i == j) {
            (true, true, true) => 0.5 + 0.3 * i as f64,
            (true, true, false) => 1e-3 / (1.0 + i.abs_diff(j) as f64),
            (false, false, true) => hi,
            (false, false, false) => -q,
            _ => 0.0,
        }
    });
    (a, hi - (n2 - 1) as f64 * q)
}

/// `n` values with the lowest `n_low` set by `low(k)` and the rest spread from
/// `rest` upward by `step`.
pub fn spectrum(
    n: usize,
    n_low: usize,
    low: impl Fn(usize) -> f64,
    rest: f64,
    step: f64,
) -> Vec<f64> {
    (0..n)
        .map(|k| {
            if k < n_low {
                low(k)
            } else {
                rest + step * (k - n_low) as f64
            }
        })
        .collect()
}
