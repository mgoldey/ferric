//! The vectors a linear solver works on.

use crate::vecops::{axpy, zip_apply};
use ferric_tensors::store::LaneDot;
use ndarray::{Array2, Zip};
use std::marker::PhantomData;

/// Arithmetic of one kind of vector, for solvers that touch their vectors only
/// through it ([`pcg`](crate::pcg::pcg)). A space may carry context (block
/// ownership, the ranks a dot product is summed over).
pub trait VectorSpace {
    /// One vector.
    type Vector;

    /// A zero vector of `v`'s shape.
    fn zeros_like(&self, v: &Self::Vector) -> Self::Vector;

    /// `x · y`. The order of summation may depend on the shape only.
    fn dot(&self, x: &Self::Vector, y: &Self::Vector) -> f64;

    /// `y += alpha x`.
    fn axpy(&self, alpha: f64, x: &Self::Vector, y: &mut Self::Vector);

    /// `y = x + beta y`.
    fn xpby(&self, x: &Self::Vector, beta: f64, y: &mut Self::Vector);

    /// `x += alpha p` and `r -= alpha ap`. Override it where one pass over the
    /// four vectors is cheaper than two.
    fn step(
        &self,
        alpha: f64,
        p: &Self::Vector,
        ap: &Self::Vector,
        x: &mut Self::Vector,
        r: &mut Self::Vector,
    ) {
        self.axpy(alpha, p, x);
        self.axpy(-alpha, ap, r);
    }
}

/// Flat vectors, `Vec<f64>`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Dense;

impl VectorSpace for Dense {
    type Vector = Vec<f64>;

    fn zeros_like(&self, v: &Vec<f64>) -> Vec<f64> {
        vec![0.0; v.len()]
    }

    fn dot(&self, x: &Vec<f64>, y: &Vec<f64>) -> f64 {
        LaneDot::dot(x, y)
    }

    fn axpy(&self, alpha: f64, x: &Vec<f64>, y: &mut Vec<f64>) {
        axpy(alpha, x, y);
    }

    fn xpby(&self, x: &Vec<f64>, beta: f64, y: &mut Vec<f64>) {
        zip_apply(y, x, |b, a| *b = a + beta * *b);
    }
}

/// A vector made of matrices, `V = [Array2<f64>; N]` or `Vec<Array2<f64>>`:
/// the rotation blocks of one or more spins or shells, solved as one system.
#[derive(Debug, Clone, Copy)]
pub struct Blocks<V>(PhantomData<fn() -> V>);

impl<V> Blocks<V> {
    /// The space of such vectors.
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<V> Default for Blocks<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> VectorSpace for Blocks<V>
where
    V: Clone + AsRef<[Array2<f64>]> + AsMut<[Array2<f64>]>,
{
    type Vector = V;

    fn zeros_like(&self, v: &V) -> V {
        let mut z = v.clone();
        z.as_mut().iter_mut().for_each(|b| b.fill(0.0));
        z
    }

    fn dot(&self, x: &V, y: &V) -> f64 {
        x.as_ref()
            .iter()
            .zip(y.as_ref())
            .map(|(a, b)| dot_matrix(a, b))
            .sum()
    }

    fn axpy(&self, alpha: f64, x: &V, y: &mut V) {
        for (b, a) in y.as_mut().iter_mut().zip(x.as_ref()) {
            update(b, a, |b, a| *b += alpha * a);
        }
    }

    fn xpby(&self, x: &V, beta: f64, y: &mut V) {
        for (b, a) in y.as_mut().iter_mut().zip(x.as_ref()) {
            update(b, a, |b, a| *b = a + beta * *b);
        }
    }
}

/// `Σ a_ij b_ij`: a [`LaneDot`] when both are in standard layout.
fn dot_matrix(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    debug_assert_eq!(a.dim(), b.dim());
    match (a.as_slice(), b.as_slice()) {
        (Some(x), Some(y)) => LaneDot::dot(x, y),
        _ => Zip::from(a).and(b).fold(0.0, |s, x, y| s + x * y),
    }
}

/// `f(&mut y_ij, x_ij)` for every element.
fn update(y: &mut Array2<f64>, x: &Array2<f64>, f: impl Fn(&mut f64, f64) + Sync) {
    debug_assert_eq!(y.dim(), x.dim());
    if let (Some(ys), Some(xs)) = (y.as_slice_mut(), x.as_slice()) {
        return zip_apply(ys, xs, f);
    }
    Zip::from(y).and(x).for_each(|b, &a| f(b, a));
}

/// `out = r / diag` element by element, block by block.
pub fn divide_blocks(r: &[Array2<f64>], diag: &[&Array2<f64>], out: &mut [Array2<f64>]) {
    for ((o, r), d) in out.iter_mut().zip(r).zip(diag) {
        Zip::from(o).and(r).and(*d).for_each(|o, &r, &d| *o = r / d);
    }
}

/// `max |x_i|`; NaN if any element is, so that a broken vector cannot pass for
/// a small one.
pub fn max_abs<'a>(x: impl IntoIterator<Item = &'a f64>) -> f64 {
    x.into_iter().fold(0.0, |m, v| {
        let a = v.abs();
        if a > m || a.is_nan() {
            a
        } else {
            m
        }
    })
}

/// [`max_abs`] over the matrices of a blocked vector.
pub fn max_abs_blocks(x: &[Array2<f64>]) -> f64 {
    max_abs(x.iter().flatten())
}
