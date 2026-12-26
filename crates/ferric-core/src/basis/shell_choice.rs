//! Which shells of a fitting set a weaker interaction needs.
//!
//! A fitting set made for the Coulomb interaction holds sharp functions that
//! a long-range interaction hardly sees. [`choose`] picks, for one element,
//! the shells that reproduce the one-centre block of the long-range
//! interaction to a threshold, by a pivoted Cholesky decomposition that takes
//! whole shells. Whole shells keep the set independent of the axes, and the
//! one-centre block keeps it independent of the geometry, so an energy
//! computed in the set is a smooth function of the nuclear positions.
//!
//! The integrals come from the caller
//! (`ferric_integrals::long_range_aux::long_range_auxiliary`). Derivation:
//! `book/src/26-rs-mp2-rpa/09-small-set.md`.

use super::pivoted::{first_largest, Residual};
use crate::FerricError;
use ndarray::ArrayView2;
use std::ops::Range;

/// The shells to keep, ascending, of one element.
///
/// `metric` is the one-centre block of the long-range interaction,
/// `self_energy` the Coulomb self-repulsion of each function, and `shells`
/// the functions of each shell. With every function scaled to unit Coulomb
/// self-repulsion, the shell with the largest residual is taken, all its
/// functions with it, until no function keeps more than `threshold` outside
/// the space. `threshold` is so the share of a function's Coulomb
/// self-repulsion that may be missed.
///
/// # Errors
/// Shapes that do not match, a shell that ends before it starts, or a
/// self-repulsion that is not positive.
pub fn choose(
    metric: ArrayView2<'_, f64>,
    self_energy: &[f64],
    shells: &[Range<usize>],
    threshold: f64,
) -> Result<Vec<usize>, FerricError> {
    let n = self_energy.len();
    if metric.dim() != (n, n) || shells.iter().any(|s| s.start > s.end || s.end > n) {
        return Err(FerricError::Basis(format!(
            "shell choice: a {:?} metric and shells {shells:?} for {n} functions",
            metric.dim()
        )));
    }
    if let Some(v) = self_energy.iter().find(|v| !(v.is_finite() && **v > 0.0)) {
        return Err(FerricError::Basis(format!(
            "shell choice: a Coulomb self-repulsion of {v} is not positive"
        )));
    }
    let scale: Vec<f64> = self_energy.iter().map(|v| 1.0 / v.sqrt()).collect();
    let element = |p: usize, q: usize| metric[(p, q)] * scale[p] * scale[q];
    let mut residual = Residual::new((0..n).map(|p| element(p, p)).collect());
    let mut kept: Vec<usize> = Vec::new();
    loop {
        let largest: Vec<f64> = shells
            .iter()
            .enumerate()
            .map(|(s, functions)| {
                if kept.contains(&s) {
                    return 0.0;
                }
                let of_shell = residual.diagonal[functions.clone()].iter();
                of_shell.copied().fold(0.0, f64::max)
            })
            .collect();
        match first_largest(largest.iter().copied()) {
            Some((s, r)) if r > threshold => {
                for k in shells[s].clone() {
                    residual.eliminate(k, || (0..n).map(|p| element(p, k)).collect());
                }
                kept.push(s);
            }
            _ => break,
        }
    }
    kept.sort_unstable();
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    /// Two s-like functions with an overlap of 0.9 and a p-like shell: the
    /// first s covers all but 0.19 of the second.
    fn block() -> (Array2<f64>, Vec<f64>, [Range<usize>; 3]) {
        let mut m = Array2::<f64>::eye(5);
        m[(0, 1)] = 0.9;
        m[(1, 0)] = 0.9;
        (m, vec![1.0; 5], [0..1, 1..2, 2..5])
    }

    #[test]
    fn a_shell_is_taken_while_it_keeps_more_than_the_threshold() {
        let (m, d, shells) = block();
        let at = |t| choose(m.view(), &d, &shells, t).unwrap();
        // Residuals after the first s and the p shell: 1 - 0.81 = 0.19.
        assert_eq!(at(0.20), [0, 2]);
        assert_eq!(at(0.18), [0, 1, 2]);
        assert_eq!(at(1.0), [0usize; 0]);
    }

    /// Two p-like shells whose members overlap by 0.9 each: the first covers
    /// the second only if all three members are taken out.
    #[test]
    fn a_shell_is_taken_out_whole() {
        let m = Array2::from_shape_fn((6, 6), |(p, q)| match (p % 3 == q % 3, p == q) {
            (_, true) => 1.0,
            (true, false) => 0.9,
            _ => 0.0,
        });
        assert_eq!(
            choose(m.view(), &[1.0; 6], &[0..3, 3..6], 0.20).unwrap(),
            [0]
        );
    }

    #[test]
    fn the_scale_of_a_function_does_not_choose() {
        let (m, _, shells) = block();
        let s = [3.0, 0.01, 7.0, 7.0, 7.0];
        let scaled = Array2::from_shape_fn((5, 5), |(p, q)| m[(p, q)] * s[p] * s[q]);
        let d: Vec<f64> = s.iter().map(|x| x * x).collect();
        assert_eq!(choose(scaled.view(), &d, &shells, 0.20).unwrap(), [0, 2]);
    }

    /// The residual is taken relative to the Coulomb self-repulsion, so a
    /// shell the interaction hardly sees is left out although it is the only
    /// one of its angular momentum.
    #[test]
    fn a_shell_the_interaction_hardly_sees_is_left_out() {
        let (mut m, d, shells) = block();
        for k in 2..5 {
            m[(k, k)] = 0.05;
        }
        assert_eq!(choose(m.view(), &d, &shells, 0.1).unwrap(), [0, 1]);
        assert_eq!(choose(m.view(), &d, &shells, 0.04).unwrap(), [0, 1, 2]);
    }

    #[test]
    fn bad_shapes_and_self_repulsions_are_refused() {
        let (m, d, shells) = block();
        assert!(choose(m.view(), &d[..4], &shells, 0.1).is_err());
        assert!(choose(m.view(), &d, std::slice::from_ref(&(0..6)), 0.1).is_err());
        let reversed = Range { start: 1, end: 0 };
        assert!(choose(m.view(), &d, &[reversed], 0.1).is_err());
        let err = choose(
            array![[1.0]].view(),
            &[0.0],
            std::slice::from_ref(&(0..1)),
            0.1,
        )
        .unwrap_err();
        assert!(err.to_string().contains("not positive"), "{err}");
    }
}
