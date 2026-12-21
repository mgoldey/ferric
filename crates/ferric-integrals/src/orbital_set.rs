//! Orbital columns with their first and second moments, optionally sorted on
//! the spatial curve (design `ordering-sparsity.md` §4.6).
//!
//! Localized orbitals come out of a localizer in whatever order its rotations
//! leave them; sorting them by centroid on the same [`CurveFrame`](ferric_core::layout::CurveFrame) as the
//! atoms makes orbital index ranges spatially compact, so orbital × AO tiles
//! and orbital domains become a few contiguous runs.

use ferric_core::layout::{rows_as_points, spatial_order, CurveFrame, Permutation};
use ferric_core::FerricError;
use ndarray::{Array2, Axis};

use crate::basis_bridge::PreparedBasis;
use crate::oneelectron::orbital_moments;

/// Columns of `C` with their centroids ⟨p|r|p⟩ and spreads
/// σ_p = sqrt(⟨p|r²|p⟩ − |⟨p|r|p⟩|²) (bohr), from [`orbital_moments`].
#[derive(Clone, Debug)]
pub struct OrbitalSet {
    /// Coefficients (nbasis × n), columns in the current order.
    pub c: Array2<f64>,
    /// Centroid of each column (bohr, lab frame).
    pub centers: Vec<[f64; 3]>,
    /// Spread of each column (bohr; origin independent).
    pub spreads: Vec<f64>,
    /// Column permutation, current ← as produced: column k is produced
    /// column `order.old_of(k)`. Identity until [`Self::sorted`].
    pub order: Permutation,
}

impl OrbitalSet {
    /// Wrap `c` and compute its moments (columns stay in the given order).
    pub fn with_moments(prep: &PreparedBasis, c: Array2<f64>) -> Result<Self, FerricError> {
        if c.nrows() != prep.nbasis() {
            return Err(FerricError::General(format!(
                "OrbitalSet::with_moments: C has {} rows for {} basis functions",
                c.nrows(),
                prep.nbasis()
            )));
        }
        let (centers, spreads) = orbital_moments(prep, &c)?;
        let n = c.ncols();
        Ok(Self {
            c,
            centers: rows_as_points(centers.view()),
            spreads,
            order: Permutation::identity(n),
        })
    }

    /// Number of orbitals.
    pub fn len(&self) -> usize {
        self.spreads.len()
    }

    /// Whether the set has no orbitals.
    pub fn is_empty(&self) -> bool {
        self.spreads.is_empty()
    }

    /// Reorder the columns by [`spatial_order`] of the centroids on `frame`
    /// (ties by current column index). Data movement only: every column,
    /// centroid and spread is copied unchanged; `order` composes the new
    /// permutation after the old one.
    pub fn sorted(self, frame: &CurveFrame) -> Self {
        let p = spatial_order(&self.centers, frame);
        Self {
            c: p.gather_axis(self.c.view(), Axis(1)),
            centers: p.gather(&self.centers),
            spreads: p.gather(&self.spreads),
            order: self.order.then(&p),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    fn water_sto3g() -> (Molecule, PreparedBasis) {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        (mol, prep)
    }

    /// AO unit vectors: each column is one AO, whose centroid is its atom.
    #[test]
    fn sorted_moves_columns_with_their_moments() {
        let (mol, prep) = water_sto3g();
        let n = prep.nbasis();
        let s = crate::oneelectron::overlap(&prep);
        // Normalized AO unit vectors, reversed so the input order is not sorted.
        let c = Array2::from_shape_fn((n, n), |(m, p)| {
            let ao = n - 1 - p;
            if m == ao {
                1.0 / s[(ao, ao)].sqrt()
            } else {
                0.0
            }
        });
        let set = OrbitalSet::with_moments(&prep, c.clone()).unwrap();
        let (centers, spreads) = orbital_moments(&prep, &c).unwrap();
        assert_eq!(set.spreads, spreads);
        assert_eq!(set.centers, rows_as_points(centers.view()));
        assert!(set.order.is_identity());

        let atoms: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
        let frame = CurveFrame::around(&atoms, 2.0).unwrap();
        let sorted = set.clone().sorted(&frame);
        for k in 0..n {
            let old = sorted.order.old_of(k);
            assert_eq!(sorted.c.column(k), set.c.column(old));
            assert_eq!(sorted.centers[k], set.centers[old]);
            assert_eq!(sorted.spreads[k], set.spreads[old]);
        }
        // Keys never decrease; sorting again changes nothing.
        let keys: Vec<u64> = sorted.centers.iter().map(|&p| frame.key(p)).collect();
        assert!(keys.windows(2).all(|w| w[0] <= w[1]));
        let again = sorted.clone().sorted(&frame);
        assert_eq!(again.order, sorted.order);
        assert_eq!(again.c, sorted.c);
        // Scattering the sorted columns restores the input exactly.
        assert_eq!(sorted.order.scatter_axis(sorted.c.view(), Axis(1)), c);
    }

    #[test]
    fn with_moments_checks_the_row_count() {
        let (_, prep) = water_sto3g();
        assert!(OrbitalSet::with_moments(&prep, Array2::zeros((3, 2))).is_err());
    }

    #[test]
    fn ao_maps_agree_with_the_shell_tables() {
        let (_, prep) = water_sto3g();
        let a2a = prep.ao_to_atom();
        assert_eq!(a2a.len(), prep.nbasis());
        let ranges = prep.atom_ao_ranges();
        assert_eq!(ranges.len(), prep.natoms());
        for (a, r) in ranges.iter().enumerate() {
            assert!(r.clone().all(|mu| a2a[mu] == a));
            assert_eq!(r.len(), a2a.iter().filter(|&&x| x == a).count());
        }
        // Water/STO-3G: O has 5 functions, each H one.
        assert_eq!(ranges, vec![0..5, 5..6, 6..7]);
    }
}
