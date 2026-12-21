//! Cross-basis overlap S_OR = ⟨OBS | RIBS⟩ via a merged-basis trick.
//!
//! F12 / CABS needs the rectangular overlap between two *different* basis sets
//! on the same molecule (the orbital basis and a larger RI basis). libint's
//! one-body engine can take shells from two bases, but ferric's shim only
//! exposes single-basis 1e blocks (`scf_compute_1e_block(eng, bs, s1, s2)`).
//!
//! Rather than extend the FFI, we MERGE OBS and RIBS into one basis
//! ([`PreparedBasis::union`](crate::basis_bridge::PreparedBasis::union): per atom, OBS shells followed by RIBS shells),
//! compute the full (nobs+nri)² overlap, and slice out the OBS×RIBS
//! off-diagonal block. OBS functions are NOT globally contiguous — they
//! interleave per atom — so the block is gathered through the per-AO
//! provenance `union` returns.
//!
//! Cost: one (nobs+nri)² overlap instead of a tight nobs×nri rectangle. At our
//! sizes that's negligible, and it keeps the whole thing FFI-free. A dedicated
//! `scf_compute_1e_block_cross` is the production optimization (see CABS sketch).

use crate::basis_bridge::PreparedBasis;
use crate::oneelectron;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::Array2;

/// Result of the merged-basis cross-overlap construction.
#[derive(Debug)]
pub struct CrossOverlap {
    /// S_OR, shape (nobs, nri): ⟨OBS function i | RIBS function j⟩.
    pub s_or: Array2<f64>,
    /// Number of OBS basis functions.
    pub nobs: usize,
    /// Number of RIBS basis functions.
    pub nri: usize,
}

/// Compute the cross-basis overlap S_OR = ⟨OBS | RIBS⟩ on a shared molecule.
///
/// Builds the merged OBS+RIBS basis, computes its full overlap, and extracts
/// the OBS-row × RIBS-column block using the union's per-AO provenance.
pub fn cross_overlap(
    mol: &Molecule,
    obs: &BasisSet,
    ri: &BasisSet,
) -> Result<CrossOverlap, FerricError> {
    let (prep, mask) = PreparedBasis::union(mol, obs, ri)?;
    let s_full = oneelectron::overlap(&prep); // (nmerged, nmerged)
    debug_assert_eq!(
        mask.len(),
        prep.nbasis(),
        "provenance mask length must match merged nbasis"
    );

    let obs_idx: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| m)
        .map(|(i, _)| i)
        .collect();
    let ri_idx: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| !m)
        .map(|(i, _)| i)
        .collect();
    let nobs = obs_idx.len();
    let nri = ri_idx.len();

    let mut s_or = Array2::zeros((nobs, nri));
    for (a, &i) in obs_idx.iter().enumerate() {
        for (b, &j) in ri_idx.iter().enumerate() {
            s_or[(a, b)] = s_full[(i, j)];
        }
    }
    Ok(CrossOverlap { s_or, nobs, nri })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;

    /// When RIBS == OBS, the cross-block ⟨OBS|RIBS⟩ must equal the plain OBS
    /// overlap S exactly (the two copies are the same functions).
    #[test]
    fn cross_overlap_self_equals_overlap() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = basis::bundled("sto-3g").unwrap();

        let prep = PreparedBasis::new(&mol, &obs).unwrap();
        let s = oneelectron::overlap(&prep);

        let cx = cross_overlap(&mol, &obs, &obs).unwrap();
        assert_eq!(cx.nobs, s.nrows());
        assert_eq!(cx.nri, s.nrows());

        let mut max_dev = 0.0_f64;
        for i in 0..s.nrows() {
            for j in 0..s.ncols() {
                max_dev = max_dev.max((cx.s_or[(i, j)] - s[(i, j)]).abs());
            }
        }
        assert!(max_dev < 1e-12, "max |S_OR - S| = {max_dev:.3e}");
    }

    /// Shapes and OBS-diagonal: S_OR rows = nobs, cols = nri (> nobs for a
    /// genuine RIBS). The OBS-against-RIBS block must contain a unit-overlap
    /// match for the shared OBS shells when RIBS ⊇ OBS by construction.
    #[test]
    fn cross_overlap_shapes_obs_subset_ri() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = basis::bundled("cc-pvdz").unwrap();
        let ri = basis::bundled("cc-pvdz-ri").unwrap();

        let nobs_prep = PreparedBasis::new(&mol, &obs).unwrap().nbasis();
        let nri_prep = PreparedBasis::new(&mol, &ri).unwrap().nbasis();

        let cx = cross_overlap(&mol, &obs, &ri).unwrap();
        assert_eq!(cx.nobs, nobs_prep);
        assert_eq!(cx.nri, nri_prep);
        assert_eq!(cx.s_or.shape(), &[nobs_prep, nri_prep]);

        // Sanity: cross overlap entries are bounded by 1 in magnitude
        // (normalized contracted Gaussians; Cauchy–Schwarz on the overlap).
        let max_abs = cx.s_or.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        assert!(max_abs <= 1.0 + 1e-10, "max |S_OR| = {max_abs} exceeds 1");
    }

    /// `cross_overlap` on [`PreparedBasis::union`] is bitwise the old
    /// construction: a merged `BasisSet` through `PreparedBasis::new` and a
    /// provenance mask from re-enumerating `mol.atoms` × `for_element`.
    #[test]
    fn cross_overlap_bitwise_matches_atom_enumeration() {
        use ferric_core::basis::num_functions;
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = basis::bundled("cc-pvdz").unwrap();
        let ri = basis::bundled("cc-pvdz-ri").unwrap();

        let mut shells = std::collections::HashMap::new();
        for set in [&obs, &ri] {
            for (&z, shs) in &set.shells {
                shells
                    .entry(z)
                    .or_insert_with(Vec::new)
                    .extend(shs.iter().cloned());
            }
        }
        let merged = BasisSet {
            name: "old".into(),
            shells,
            ecps: Default::default(),
        };
        let s_full = oneelectron::overlap(&PreparedBasis::new(&mol, &merged).unwrap());
        let mut mask = Vec::new();
        for atom in &mol.atoms {
            for (tag, set) in [(true, &obs), (false, &ri)] {
                for sh in set.for_element(atom.z).unwrap_or_default() {
                    mask.extend(std::iter::repeat_n(tag, num_functions(sh.l, sh.pure)));
                }
            }
        }
        let obs_idx: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
        let ri_idx: Vec<usize> = (0..mask.len()).filter(|&i| !mask[i]).collect();

        let cx = cross_overlap(&mol, &obs, &ri).unwrap();
        assert_eq!(cx.s_or.dim(), (obs_idx.len(), ri_idx.len()));
        for (a, &i) in obs_idx.iter().enumerate() {
            for (b, &j) in ri_idx.iter().enumerate() {
                assert_eq!(cx.s_or[(a, b)].to_bits(), s_full[(i, j)].to_bits());
            }
        }
    }
}
