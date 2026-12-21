//! A basis whose atoms (and so shells and AOs) are permuted into a spatial
//! order, carrying the [`Permutation`](ferric_core::layout::Permutation)s that un-permute it at the AO boundary.
//!
//! Design: `docs/design/ordering-sparsity.md` §4.7. The sorted basis is the
//! [`PreparedBasis`](crate::basis_bridge::PreparedBasis) of the atom-permuted molecule. Shells stay grouped by
//! atom and in basis-file order, so the shell and AO permutations are block
//! expansions of the atom permutation. Data is stored sorted; only the API
//! boundary un-permutes ([`SortedBasis::to_input`](crate::sorted_basis::SortedBasis::to_input), or one axis with
//! [`SortedBasis::aos`](crate::sorted_basis::SortedBasis::aos)'s `scatter_axis`).
//!
//! Every loader paired with [`SortedBasis::prep`](crate::sorted_basis::SortedBasis::prep) must read that
//! `PreparedBasis`, or take [`SortedBasis::mol`](crate::sorted_basis::SortedBasis::mol) (the permuted molecule) with
//! the basis set; never the INPUT molecule's atoms × `BasisSet::for_element`.

use crate::basis_bridge::PreparedBasis;
use ferric_core::basis::{num_functions, BasisSet};
use ferric_core::layout::{spatial_order, CurveFrame, Permutation};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::{Array2, ArrayView2, Axis};

/// A [`PreparedBasis`] built on the atom-permuted molecule, with the atom,
/// shell and AO permutations (`sorted[k] = input[old_of(k)]`).
#[derive(Debug)]
pub struct SortedBasis {
    prep: PreparedBasis,
    mol: Molecule,
    atoms: Permutation,
    shells: Permutation,
    aos: Permutation,
}

impl PreparedBasis {
    /// The basis of `mol` with its atoms in curve order on `frame`
    /// ([`spatial_order`] of the atom positions: integer curve keys, ties by
    /// input index, so a pure function of geometry and frame).
    pub fn sorted(
        mol: &Molecule,
        bs: &BasisSet,
        frame: &CurveFrame,
    ) -> Result<SortedBasis, FerricError> {
        let pts: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
        Self::sorted_by(mol, bs, spatial_order(&pts, frame))
    }

    /// The basis of `mol` with its atoms permuted by `atoms`
    /// (sorted atom `k` = `mol.atoms[atoms.old_of(k)]`).
    ///
    /// The sorted basis holds the same shells with the same data, so an AO
    /// quantity built on it equals the input-order one permuted, up to
    /// rounding: a symmetric build computes the (a, b) shell block where the
    /// input order computed (b, a), and sums over shells change order.
    pub fn sorted_by(
        mol: &Molecule,
        bs: &BasisSet,
        atoms: Permutation,
    ) -> Result<SortedBasis, FerricError> {
        let natoms = mol.atoms.len();
        if atoms.len() != natoms {
            return Err(FerricError::General(format!(
                "PreparedBasis::sorted_by: a permutation of {} atoms for a molecule of {natoms}",
                atoms.len()
            )));
        }
        let (mut nsh, mut nao) = (vec![0; natoms], vec![0; natoms]);
        for (a, sh) in bs.shells_on(mol)? {
            nsh[a] += 1;
            nao[a] += num_functions(sh.l, sh.pure);
        }
        let sorted_mol = Molecule {
            atoms: atoms.gather(&mol.atoms),
            ..mol.clone()
        };
        Ok(SortedBasis {
            prep: PreparedBasis::new(&sorted_mol, bs)?,
            mol: sorted_mol,
            shells: atoms.expand(&nsh),
            aos: atoms.expand(&nao),
            atoms,
        })
    }
}

impl SortedBasis {
    /// The basis in sorted order.
    pub fn prep(&self) -> &PreparedBasis {
        &self.prep
    }
    /// The atom-permuted molecule the basis was built on. Pass THIS (not the
    /// input molecule) to any `(mol, basis)` loader paired with [`prep`](Self::prep).
    pub fn mol(&self) -> &Molecule {
        &self.mol
    }
    /// Atom permutation: sorted atom `k` is input atom `atoms().old_of(k)`.
    pub fn atoms(&self) -> &Permutation {
        &self.atoms
    }
    /// Shell permutation (block expansion of [`atoms`](Self::atoms)).
    pub fn shells(&self) -> &Permutation {
        &self.shells
    }
    /// AO permutation (block expansion of [`atoms`](Self::atoms)).
    pub fn aos(&self) -> &Permutation {
        &self.aos
    }
    /// An input-order AO matrix (both axes AO, e.g. S or D) in sorted order.
    pub fn to_sorted(&self, m: ArrayView2<f64>) -> Array2<f64> {
        let rows = self.aos.gather_axis(m, Axis(0));
        self.aos.gather_axis(rows.view(), Axis(1))
    }
    /// A sorted AO matrix (both axes AO) back in input order.
    pub fn to_input(&self, m: ArrayView2<f64>) -> Array2<f64> {
        let rows = self.aos.scatter_axis(m, Axis(0));
        self.aos.scatter_axis(rows.view(), Axis(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oneelectron;
    use ferric_core::basis;
    use ferric_core::layout::DEFAULT_CELL_BOHR;

    fn water() -> (Molecule, BasisSet) {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        (mol, basis::bundled("cc-pvdz").unwrap())
    }

    #[test]
    fn wrong_length_permutation_is_refused() {
        let (mol, bs) = water();
        let e = PreparedBasis::sorted_by(&mol, &bs, Permutation::identity(2)).unwrap_err();
        assert!(e.to_string().contains("2 atoms"), "{e}");
    }

    /// The identity rebuilds the input basis: identity permutations and a
    /// bitwise identical overlap.
    #[test]
    fn identity_is_the_input_basis() {
        let (mol, bs) = water();
        let sb = PreparedBasis::sorted_by(&mol, &bs, Permutation::identity(3)).unwrap();
        assert!(sb.aos().is_identity() && sb.shells().is_identity());
        let s0 = oneelectron::overlap(&PreparedBasis::new(&mol, &bs).unwrap());
        let s1 = oneelectron::overlap(sb.prep());
        assert!(s0.iter().zip(&s1).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// A cycled atom order: the sorted overlap is the input overlap gathered
    /// on both axes (to rounding: transposed shell blocks), the matrix
    /// round-trips bitwise, and shell `k` carries input shell `old_of(k)`.
    #[test]
    fn permuted_overlap_matches_gathered_input() {
        let (mol, bs) = water();
        let input = PreparedBasis::new(&mol, &bs).unwrap();
        let p = Permutation::from_order(vec![2, 0, 1]).unwrap();
        let sb = PreparedBasis::sorted_by(&mol, &bs, p).unwrap();
        assert_eq!(sb.mol().atoms[0].z, mol.atoms[2].z);
        let s_in = oneelectron::overlap(&input);
        let s_sorted = oneelectron::overlap(sb.prep());
        let gathered = sb.to_sorted(s_in.view());
        let dev = gathered
            .iter()
            .zip(&s_sorted)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(dev < 1e-14, "max |P S P^T - S_sorted| = {dev:e}");
        let back = sb.to_input(gathered.view());
        assert!(back
            .iter()
            .zip(&s_in)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let (li, ls) = (input.located_shells(), sb.prep().located_shells());
        for (k, s) in ls.iter().enumerate() {
            let o = &li[sb.shells().old_of(k)];
            assert_eq!((s.exponents, s.center), (o.exponents, o.center));
        }
    }

    /// `sorted` on a frame is `sorted_by` the atoms' `spatial_order`: a
    /// chain given out of order comes back in chain order.
    #[test]
    fn curve_order_sorts_a_shuffled_chain() {
        let xyz = "4\nH4\nH 0 0 0\nH 0 0 6\nH 0 0 2\nH 0 0 4\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let pts: Vec<[f64; 3]> = mol.atoms.iter().map(|a| [a.x, a.y, a.zpos]).collect();
        let frame = CurveFrame::around(&pts, DEFAULT_CELL_BOHR).unwrap();
        let sb = PreparedBasis::sorted(&mol, &bs, &frame).unwrap();
        let z: Vec<f64> = sb.mol().atoms.iter().map(|a| a.zpos).collect();
        assert!(z.windows(2).all(|w| w[0] < w[1]), "{z:?}");
        assert_eq!(sb.atoms(), &spatial_order(&pts, &frame));
    }
}
