//! [`dense_from_operator`], [`rayleigh_ritz`] and [`power_lower_bound`] on
//! matrices of known spectrum.

use ferric_core::FerricError;
use ferric_solve::{
    dense_from_operator, dense_symmetric, power_lower_bound, rayleigh_ritz, DensePairs, Projected,
    Wanted,
};
use ferric_testkit::matrices::with_spectrum;
use ndarray::{s, Array1, Array2, ShapeBuilder};

const N: usize = 40;

/// `1 + Π` with eigenvalues from 1 (four times) up to 5.
fn dielectric() -> (Vec<f64>, Array2<f64>) {
    let w: Vec<f64> = (0..N)
        .map(|k| 1.0 + 4.0 * (k.saturating_sub(3) as f64 / (N - 4) as f64).powi(3))
        .collect();
    let a = with_spectrum(&w, 0.4, 0x5851_F42D_4C95_7F2D);
    (w, a)
}

fn all() -> Wanted {
    Wanted::Farthest {
        centre: 1.0,
        count: N,
    }
}

/// `n ε ‖A‖`, LAPACK's backward error with room.
const ROUNDING: f64 = N as f64 * f64::EPSILON * 5.0 * 4.0;

fn check(p: &DensePairs, w: &[f64], a: &Array2<f64>) {
    for (k, (&got, &want)) in p.eigenvalues.iter().zip(w.iter().rev()).enumerate() {
        assert!((got - want).abs() <= ROUNDING, "{k}: {got} vs {want}");
        let x = p.vectors.column(k);
        let r = a.dot(&x) - got * &x;
        assert!(r.dot(&r).sqrt() <= ROUNDING, "{k}: residual");
    }
}

/// Any panel width gives the spectrum, farthest from 1 first, and the bits of
/// the whole matrix solved at once; an operator that is not quite symmetric is
/// averaged.
#[test]
fn assembly_by_panels_is_the_dense_solve() {
    let (w, a) = dielectric();
    let whole = dense_symmetric(a.clone(), all()).unwrap();
    check(&whole, &w, &a);
    for panel in [0, 1, 7, N, 3 * N] {
        let mut widest = 0;
        // Column selection, so that the panels hold exactly `a`'s elements.
        let pick = |unit: &Array2<f64>| {
            widest = widest.max(unit.ncols());
            let first = unit.column(0).iter().position(|&x| x == 1.0).unwrap();
            Ok(a.slice(s![.., first..first + unit.ncols()]).to_owned())
        };
        let got = dense_from_operator(N, panel, all(), pick).unwrap();
        assert_eq!(widest, panel.clamp(1, N));
        assert_eq!(got.eigenvalues, whole.eigenvalues, "panel {panel}");
        assert_eq!(got.vectors, whole.vectors, "panel {panel}");
    }
    let mut skew = a.clone();
    skew[(0, N - 1)] += 1e-3;
    skew[(N - 1, 0)] -= 1e-3;
    let got = dense_from_operator(N, 9, all(), |x| Ok(skew.dot(x))).unwrap();
    check(&got, &w, &a);

    let two = Wanted::Beyond {
        centre: 1.0,
        distance: w[N - 3] - 1.0 + 1e-6,
    };
    let got = dense_symmetric(a, two).unwrap();
    assert_eq!(got.eigenvalues.len(), 2);
    assert_eq!(got.vectors.dim(), (N, 2));
}

#[test]
fn a_failed_or_misshapen_product_is_an_error() {
    let e = dense_from_operator(5, 2, all(), |_| Err(FerricError::General("mine".into())));
    assert!(e.unwrap_err().to_string().contains("mine"));
    let e = dense_from_operator(5, 2, all(), |_| Ok(Array2::zeros((5, 1))));
    assert!(e.unwrap_err().to_string().contains("returned"));
}

/// Only the whole space gives eigenpairs, and only it is called whole; a
/// smaller subspace gives Ritz values between the extreme eigenvalues, and is
/// called truncated although every residual inside it is zero.
#[test]
fn a_projected_operator_is_solved_only_on_the_whole_space() {
    let (w, a) = dielectric();
    let project = |v: &Array2<f64>| Ok(v.t().dot(&a.dot(v)));
    for space in [N, N + 5] {
        let start = || panic!("the start vectors are not needed");
        let Projected::Whole(p) = rayleigh_ritz(N, space, all(), start, project).unwrap() else {
            panic!("the whole space was called truncated");
        };
        check(&p, &w, &a);
    }
    // Three start vectors, two of them equal.
    let start = || {
        Ok(Array2::from_shape_fn((N, 3), |(i, k)| {
            (i * (1 + k / 2)) as f64
        }))
    };
    let got = rayleigh_ritz(N, 12, all(), start, project).unwrap();
    let Projected::Truncated { pairs, space, dim } = got else {
        panic!("a 12-dimensional subspace was called whole");
    };
    assert_eq!((space, dim, pairs.eigenvalues.len()), (12, N, 12));
    assert_eq!(pairs.vectors.dim(), (N, 12));
    let overlap = pairs.vectors.t().dot(&pairs.vectors) - Array2::<f64>::eye(12);
    assert!(overlap.iter().all(|x| x.abs() < 1e-13));
    // Cauchy interlacing.
    for (k, &t) in pairs.eigenvalues.iter().enumerate() {
        assert!(
            t <= w[N - 1 - k] + ROUNDING && t >= w[11 - k] - ROUNDING,
            "{k}: {t}"
        );
    }
    assert!(
        w[N - 1] - pairs.eigenvalues[0] > 1e-3,
        "premise: truncation costs"
    );
}

/// A lower bound at every step count, closing on the largest eigenvalue; and
/// the refusals.
#[test]
fn the_power_bound_rises_to_the_largest_eigenvalue() {
    let (w, a) = dielectric();
    let start = || Array1::from_shape_fn(N, |k| 1.0 + (k % 7) as f64 * 0.1);
    let mut last = 0.0;
    for steps in [1, 5, 40, 400] {
        let q = power_lower_bound(start(), steps, |x| a.dot(x)).unwrap();
        assert!(
            q >= last - ROUNDING && q <= w[N - 1] + ROUNDING,
            "{steps}: {q}"
        );
        last = q;
    }
    // The second eigenvalue is 0.32 below 5: the error shrinks by at least
    // (4.68/5)^2 per step, 1e-22 of the start after 400.
    assert!(w[N - 1] - last <= ROUNDING, "{last}");
    assert!(power_lower_bound(start(), 0, |x| a.dot(x)).is_none());
    assert!(power_lower_bound(start(), 3, |x| x * 0.0).is_none());
    assert!(power_lower_bound(start(), 3, |x| x * f64::NAN).is_none());
}

/// `dense_symmetric` reads the upper triangle whatever the memory order: what
/// stands below the diagonal changes nothing. Planted mistake: leave the lower
/// triangle as it came (a row-major array is then solved from it).
#[test]
fn only_the_upper_triangle_is_read_in_both_memory_orders() {
    let n = 6;
    let full = Array2::from_shape_fn((n, n), |(i, j)| {
        1.0 / (1.0 + (i + j) as f64) + if i == j { i as f64 } else { 0.0 }
    });
    let want = dense_symmetric(full.clone(), all()).unwrap();
    let upper = Array2::from_shape_fn((n, n), |(i, j)| if i <= j { full[[i, j]] } else { 7.0 });
    let mut column_major = Array2::zeros((n, n).f());
    column_major.assign(&upper);
    for a in [upper, column_major] {
        let got = dense_symmetric(a, all()).unwrap();
        for k in 0..n {
            assert!((got.eigenvalues[k] - want.eigenvalues[k]).abs() < 1e-13);
            let v = got.vectors.column(k);
            let r = full.dot(&v) - &v * got.eigenvalues[k];
            assert!(r.iter().all(|x| x.abs() < 1e-13), "pair {k}: {r}");
        }
    }
}
