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
