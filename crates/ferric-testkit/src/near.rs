//! The gate of a smooth cutoff, averaged over the hard virtuals of one atom
//! that are close in energy, written out as the four-fold sum of the book
//! (`lmp2-smooth-cutoff-near-levels`). It shares no code with ferric-mp2, whose
//! tests check themselves against it.

use ndarray::Array2;

/// `ḡ` of every element of `g`, whose rows and columns are `i·nv + a`. `e` holds
/// the energies of the `nv` virtuals, the last of which are the hard ones on the
/// atoms `hard_atom`; two of them share from 0.1 Ha apart on nothing.
pub fn shared_gate(g: &Array2<f64>, e: &[f64], hard_atom: &[usize]) -> Array2<f64> {
    let nv = e.len();
    let first = nv - hard_atom.len();
    let share = |a: usize, b: usize| -> f64 {
        if a == b {
            return 1.0;
        }
        if a < first || b < first || hard_atom[a - first] != hard_atom[b - first] {
            return 0.0;
        }
        let u = ((e[a] - e[b]).abs() / 0.1).min(1.0);
        1.0 - (6.0 * u.powi(5) - 15.0 * u.powi(4) + 10.0 * u.powi(3))
    };
    let k = Array2::from_shape_fn((nv, nv), |(a, b)| {
        share(a, b) / (0..nv).map(|c| share(a, c)).sum::<f64>()
    });
    Array2::from_shape_fn(g.dim(), |(r, c)| {
        let mut sum = 0.0;
        for a in 0..nv {
            for b in 0..nv {
                let x = g[(r / nv * nv + a, c / nv * nv + b)];
                sum += k[(r % nv, a)] * k[(c % nv, b)] * x * x;
            }
        }
        sum.sqrt()
    })
}
