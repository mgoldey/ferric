//! Active orbital-space partition shared across post-HF methods.
//!
//! Correlated methods (MP2, OO-MP2, RPA, GW, …) all index a *correlated*
//! subset of the molecular orbitals — the occupied/virtual orbitals that
//! survive any frozen-core truncation — and repeatedly need to map a
//! correlated index back into the full MO list. [`OrbitalSpace`] bundles the
//! four quantities that describe that partition so they travel together
//! instead of as four loose `usize` arguments.
//!
//! The module also owns the one convention for a linearly dependent basis:
//! the SCF retains fewer MOs than there are basis functions and pads the MO
//! matrix with trailing zero columns ([`retained_mo_count`]).

use std::borrow::Cow;

use ndarray::{s, Array2};

use crate::error::FerricError;

/// Orbital energy (Ha) given to a padded zero column of an MO matrix. It is a
/// placeholder, never an eigenvalue: no denominator, frequency range or
/// spectrum may read it.
pub const PADDED_ORBITAL_ENERGY: f64 = 1e6;

/// Molecular orbitals an SCF result actually retained.
///
/// A near-linearly-dependent basis makes the SCF drop functions (the
/// canonical orthogonalizer's `LINDEP_THRESH`) and pad the MO matrix back to
/// `nbas` columns with trailing ZERO columns of orbital energy
/// [`PADDED_ORBITAL_ENERGY`]. This counts the leading nonzero columns and
/// errors if a zero column is followed by a nonzero one (padding must trail).
pub fn retained_mo_count(c: &Array2<f64>) -> Result<usize, FerricError> {
    let is_zero = |p: usize| c.column(p).iter().all(|&x| x == 0.0);
    let nmo = (0..c.ncols()).take_while(|&p| !is_zero(p)).count();
    if (nmo..c.ncols()).any(|p| !is_zero(p)) {
        return Err(FerricError::General(format!(
            "MO coefficients have a zero column at {nmo} followed by nonzero columns; \
             the dropped linear-dependence columns must trail the retained ones"
        )));
    }
    Ok(nmo)
}

/// Virtual orbitals of the MO set `c` above `nocc_total` occupied ones,
/// excluding the padded zero columns ([`retained_mo_count`]). Use it, never
/// `nbas - nocc_total`: the padded columns are not orbitals. They add exactly
/// zero to an MP2-type sum but cost transform and pair work, and they break
/// anything that orthonormalizes, inverts or takes an energy range over the
/// virtual space.
pub fn active_vir(c: &Array2<f64>, nocc_total: usize) -> Result<usize, FerricError> {
    let nmo = retained_mo_count(c)?;
    nmo.checked_sub(nocc_total).ok_or_else(|| {
        FerricError::General(format!(
            "{nocc_total} occupied orbitals but the reference retains only {nmo} MOs"
        ))
    })
}

/// `c` without its padded columns: `c` itself, borrowed, when nothing was
/// dropped.
pub fn retained_mos(c: &Array2<f64>) -> Result<Cow<'_, Array2<f64>>, FerricError> {
    Ok(leading_columns(c, retained_mo_count(c)?))
}

/// The first `nmo` columns of `c`; `c` itself, borrowed, when that is all of
/// them.
pub fn leading_columns(c: &Array2<f64>, nmo: usize) -> Cow<'_, Array2<f64>> {
    if nmo == c.ncols() {
        Cow::Borrowed(c)
    } else {
        Cow::Owned(c.slice(s![.., ..nmo]).to_owned())
    }
}

/// The leading `nmo × nmo` block of an operator in the MO basis: what
/// [`leading_columns`] of the same MOs would have given. `m` itself, borrowed,
/// when it is already that size.
pub fn leading_block(m: &Array2<f64>, nmo: usize) -> Cow<'_, Array2<f64>> {
    if m.dim() == (nmo, nmo) {
        Cow::Borrowed(m)
    } else {
        Cow::Owned(m.slice(s![..nmo, ..nmo]).to_owned())
    }
}

/// `c` with trailing zero columns appended up to `n` columns: the inverse of
/// [`retained_mos`].
pub fn pad_mo_columns(c: Array2<f64>, n: usize) -> Array2<f64> {
    if c.ncols() >= n {
        return c;
    }
    let mut out = Array2::<f64>::zeros((c.nrows(), n));
    out.slice_mut(s![.., ..c.ncols()]).assign(&c);
    out
}

/// Orbital energies padded to `n` with [`PADDED_ORBITAL_ENERGY`], for the
/// zero columns [`pad_mo_columns`] adds.
pub fn pad_orbital_energies(mut eps: Vec<f64>, n: usize) -> Vec<f64> {
    if eps.len() < n {
        eps.resize(n, PADDED_ORBITAL_ENERGY);
    }
    eps
}

/// The active occupied/virtual orbital partition for a correlated calculation.
///
/// `nocc`/`nvir` count the correlated occupied/virtual orbitals. `first_occ`
/// is the full-MO index of the first correlated occupied orbital (i.e. the
/// number of frozen-core orbitals), and `nocc_total` is the full-MO index of
/// the first virtual orbital (the total number of occupied orbitals,
/// including frozen core). A correlated occupied index `i` maps to full-MO
/// index `first_occ + i`; a correlated virtual index `a` maps to
/// `nocc_total + a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalSpace {
    /// Number of correlated (non-frozen) occupied orbitals.
    pub nocc: usize,
    /// Number of correlated virtual orbitals.
    pub nvir: usize,
    /// Full-MO index of the first virtual orbital (total occupied count).
    pub nocc_total: usize,
    /// Full-MO index of the first correlated occupied orbital (frozen-core count).
    pub first_occ: usize,
}

impl OrbitalSpace {
    /// Construct an orbital-space partition.
    pub fn new(nocc: usize, nvir: usize, nocc_total: usize, first_occ: usize) -> Self {
        Self {
            nocc,
            nvir,
            nocc_total,
            first_occ,
        }
    }

    /// Number of occupied-virtual pairs (`nocc * nvir`) — the dimension of the
    /// orbital-response / amplitude vectors.
    #[inline]
    pub fn nov(&self) -> usize {
        self.nocc * self.nvir
    }

    /// Full-MO index of correlated occupied orbital `i`.
    #[inline]
    pub fn occ_mo(&self, i: usize) -> usize {
        self.first_occ + i
    }

    /// Full-MO index of correlated virtual orbital `a`.
    #[inline]
    pub fn vir_mo(&self, a: usize) -> usize {
        self.nocc_total + a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn padded_example() -> Array2<f64> {
        ndarray::array![[1.0, 2.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]]
    }

    #[test]
    fn padding_is_counted_trimmed_and_restored() {
        let c = padded_example();
        assert_eq!(retained_mo_count(&c).unwrap(), 2);
        assert_eq!(active_vir(&c, 1).unwrap(), 1);
        assert!(active_vir(&c, 3).is_err());
        let kept = retained_mos(&c).unwrap();
        assert_eq!(kept.dim(), (2, 2));
        assert_eq!(pad_mo_columns(kept.into_owned(), 4), c);
        assert_eq!(
            pad_orbital_energies(vec![-1.0, 0.5], 4),
            vec![-1.0, 0.5, PADDED_ORBITAL_ENERGY, PADDED_ORBITAL_ENERGY]
        );
    }

    /// Nothing dropped: the same matrix, not a copy, and padding to the size
    /// it already has changes nothing.
    #[test]
    fn a_full_set_is_borrowed() {
        let c = ndarray::array![[1.0, 2.0], [0.0, 3.0]];
        assert!(matches!(retained_mos(&c).unwrap(), Cow::Borrowed(_)));
        assert_eq!(pad_mo_columns(c.clone(), 2), c);
        assert_eq!(pad_orbital_energies(vec![1.0, 2.0], 2), vec![1.0, 2.0]);
    }

    #[test]
    fn padding_in_front_of_an_orbital_is_refused() {
        let c = ndarray::array![[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]];
        assert!(retained_mo_count(&c).is_err());
        assert!(retained_mos(&c).is_err());
    }
}
