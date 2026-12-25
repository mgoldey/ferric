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
//!
//! A reference as a whole is an [`OrbitalSpaces`]: one [`OrbitalSpace`] per
//! spin, counted from the electrons, the retained orbitals and the frozen
//! core. Kernels take a named [`Window`] of it, so a density-like quantity
//! (which needs [`AllOccupied`]) cannot be given the correlated orbitals
//! ([`ActiveOccupied`]) by mistake.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::ops::Range;

use ndarray::{s, Array2, ArrayView2};

use crate::error::FerricError;
use crate::mol::Molecule;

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

/// Number of active (correlated) occupied orbitals after freezing
/// `frozen_core`. Errors instead of underflowing when the freeze covers the
/// whole occupied space — `frozen_core` comes straight from user config.
/// (`frozen_core == 0` with zero occupied orbitals is allowed: an empty spin
/// channel, e.g. β of a hydrogen atom, is legitimate.)
pub fn active_occ(nocc_total: usize, frozen_core: usize) -> Result<usize, FerricError> {
    if frozen_core != 0 && frozen_core >= nocc_total {
        return Err(FerricError::General(format!(
            "frozen_core = {frozen_core} freezes all {nocc_total} occupied orbitals — nothing left to correlate"
        )));
    }
    Ok(nocc_total - frozen_core)
}

/// A contiguous range of full-MO indices that knows what it is: `K` is one of
/// the markers in [`window`]. Only an [`OrbitalSpace`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window<K> {
    start: usize,
    end: usize,
    kind: PhantomData<K>,
}

/// Markers of [`Window`].
pub mod window {
    /// Every occupied orbital, frozen core included.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum All {}
    /// The occupied orbitals that are correlated.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Active {}
    /// The virtual orbitals.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Virtual {}
}

/// The orbitals the density is made of: what exchange, v_xc and every other
/// density-like quantity sums over. A frozen orbital is still in the density.
///
/// ```
/// use ferric_core::orbitals::{AllOccupied, OrbitalSpace};
/// fn exchange_terms(occupied: AllOccupied) -> usize {
///     occupied.len()
/// }
/// let space = OrbitalSpace::checked(5, 24, 1).unwrap();
/// assert_eq!(exchange_terms(space.all_occupied()), 5);
/// ```
///
/// The correlated orbitals are another type, so an exchange without the core
/// does not compile:
///
/// ```compile_fail,E0308
/// use ferric_core::orbitals::{AllOccupied, OrbitalSpace};
/// fn exchange_terms(occupied: AllOccupied) -> usize {
///     occupied.len()
/// }
/// let space = OrbitalSpace::checked(5, 24, 1).unwrap();
/// exchange_terms(space.active_occupied());
/// ```
pub type AllOccupied = Window<window::All>;

/// The occupied orbitals that are correlated: what amplitudes, χ₀ and the
/// screened interaction sum over.
///
/// ```
/// use ferric_core::orbitals::{ActiveOccupied, OrbitalSpace};
/// fn amplitudes(occupied: ActiveOccupied) -> usize {
///     occupied.len()
/// }
/// let space = OrbitalSpace::checked(5, 24, 1).unwrap();
/// assert_eq!(amplitudes(space.active_occupied()), 4);
/// ```
///
/// ```compile_fail,E0308
/// use ferric_core::orbitals::{ActiveOccupied, OrbitalSpace};
/// fn amplitudes(occupied: ActiveOccupied) -> usize {
///     occupied.len()
/// }
/// let space = OrbitalSpace::checked(5, 24, 1).unwrap();
/// amplitudes(space.all_occupied());
/// ```
pub type ActiveOccupied = Window<window::Active>;

/// The virtual orbitals the SCF retained; the padding of a linearly dependent
/// basis is not among them.
pub type Virtuals = Window<window::Virtual>;

impl<K> Window<K> {
    fn new(range: Range<usize>) -> Self {
        Self {
            start: range.start,
            end: range.end,
            kind: PhantomData,
        }
    }

    /// The full-MO indices.
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    /// Number of orbitals.
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether there is no orbital.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }

    /// These columns of the full MO matrix `c`. Panics when `c` has fewer
    /// columns; [`OrbitalSpace::check_columns`] tests that.
    pub fn columns<'a>(&self, c: &'a Array2<f64>) -> ArrayView2<'a, f64> {
        c.slice(s![.., self.range()])
    }

    /// These entries of the full orbital-energy list `eps`. Panics when `eps`
    /// is shorter.
    pub fn energies<'a>(&self, eps: &'a [f64]) -> &'a [f64] {
        &eps[self.range()]
    }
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

    /// The partition of `nmo` orbitals of which the first `nocc_total` are
    /// occupied and the first `frozen_core` are not correlated. `nmo` is the
    /// retained count ([`retained_mo_count`]), never the number of basis
    /// functions, except before the SCF, when the latter is an upper bound for
    /// memory planning.
    ///
    /// # Errors
    ///
    /// Those of [`active_occ`], and fewer than `nocc_total` orbitals.
    pub fn checked(nocc_total: usize, nmo: usize, frozen_core: usize) -> Result<Self, FerricError> {
        let nocc = active_occ(nocc_total, frozen_core)?;
        let nvir = nmo.checked_sub(nocc_total).ok_or_else(|| {
            FerricError::General(format!(
                "{nocc_total} occupied orbitals but the reference retains only {nmo} MOs"
            ))
        })?;
        Ok(Self::new(nocc, nvir, nocc_total, frozen_core))
    }

    /// The space of the closed-shell molecule `mol` with `nmo` orbitals (see
    /// [`Self::checked`] for what `nmo` must be).
    ///
    /// # Errors
    ///
    /// An odd electron count, and the errors of [`Self::checked`].
    pub fn of_closed_shell(
        mol: &Molecule,
        nmo: usize,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        let nelec = mol.nelec();
        if nelec < 0 || nelec % 2 != 0 {
            return Err(FerricError::General(format!(
                "a closed-shell reference needs an even, non-negative electron count; this \
                 molecule has {nelec}"
            )));
        }
        Self::checked((nelec / 2) as usize, nmo, frozen_core)
    }

    /// Number of frozen occupied orbitals.
    #[inline]
    pub fn frozen_core(&self) -> usize {
        self.first_occ
    }

    /// Number of orbitals, frozen ones included.
    #[inline]
    pub fn nmo(&self) -> usize {
        self.nocc_total + self.nvir
    }

    /// Every occupied orbital, for density-like quantities.
    #[inline]
    pub fn all_occupied(&self) -> AllOccupied {
        Window::new(0..self.nocc_total)
    }

    /// The correlated occupied orbitals.
    #[inline]
    pub fn active_occupied(&self) -> ActiveOccupied {
        Window::new(self.first_occ..self.first_occ + self.nocc)
    }

    /// The virtual orbitals.
    #[inline]
    pub fn virtuals(&self) -> Virtuals {
        Window::new(self.nocc_total..self.nmo())
    }

    /// An error unless `c` has at least [`Self::nmo`] columns.
    pub fn check_columns(&self, c: &Array2<f64>) -> Result<(), FerricError> {
        if c.ncols() < self.nmo() {
            return Err(FerricError::General(format!(
                "an orbital space of {} MOs does not fit {} MO columns",
                self.nmo(),
                c.ncols()
            )));
        }
        Ok(())
    }

    /// Copies of the active occupied and the virtual columns of `c`.
    pub fn active_blocks(
        &self,
        c: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        self.check_columns(c)?;
        Ok((
            self.active_occupied().columns(c).to_owned(),
            self.virtuals().columns(c).to_owned(),
        ))
    }

    /// The active occupied and the virtual entries of the full
    /// orbital-energy list `eps`. Panics when `eps` is shorter.
    pub fn active_energies<'a>(&self, eps: &'a [f64]) -> (&'a [f64], &'a [f64]) {
        (
            self.active_occupied().energies(eps),
            self.virtuals().energies(eps),
        )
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

/// Occupied orbitals of each spin, `(n_α, n_β) = ((N + 2S)/2, (N − 2S)/2)`.
///
/// # Errors
///
/// An electron count that the multiplicity does not allow.
pub fn spin_occupations(mol: &Molecule) -> Result<(usize, usize), FerricError> {
    let nelec = i64::from(mol.nelec());
    let two_s = mol.multiplicity as i64 - 1;
    if two_s < 0 || nelec < two_s || (nelec - two_s) % 2 != 0 {
        return Err(FerricError::General(format!(
            "{nelec} electrons cannot have multiplicity {}",
            mol.multiplicity
        )));
    }
    Ok((
        ((nelec + two_s) / 2) as usize,
        ((nelec - two_s) / 2) as usize,
    ))
}

/// The orbital spaces of a reference: one [`OrbitalSpace`] for a closed shell,
/// two (α, β) otherwise. Both spins freeze the same number of orbitals.
///
/// `ferric_scf::ScfResult::orbital_spaces` builds it from a converged
/// reference. There is no frozen-virtual space: truncated virtual spaces are
/// rotated orbitals, passed as a shorter MO matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalSpaces {
    alpha: OrbitalSpace,
    beta: Option<OrbitalSpace>,
}

impl OrbitalSpaces {
    /// The closed-shell space of `mol` with `nmo` orbitals (see
    /// [`OrbitalSpace::checked`] for what `nmo` must be).
    ///
    /// # Errors
    ///
    /// An odd electron count, and the errors of [`OrbitalSpace::checked`].
    pub fn restricted(mol: &Molecule, nmo: usize, frozen_core: usize) -> Result<Self, FerricError> {
        Ok(Self {
            alpha: OrbitalSpace::of_closed_shell(mol, nmo, frozen_core)?,
            beta: None,
        })
    }

    /// The α and β spaces of `mol` with `nmo = [n_α, n_β]` orbitals.
    ///
    /// # Errors
    ///
    /// Those of [`spin_occupations`] and [`OrbitalSpace::checked`].
    pub fn unrestricted(
        mol: &Molecule,
        nmo: [usize; 2],
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        let (na, nb) = spin_occupations(mol)?;
        Ok(Self {
            alpha: OrbitalSpace::checked(na, nmo[0], frozen_core)?,
            beta: Some(OrbitalSpace::checked(nb, nmo[1], frozen_core)?),
        })
    }

    /// The one space of a closed-shell reference; an error for two spins.
    pub fn closed_shell(&self) -> Result<&OrbitalSpace, FerricError> {
        match self.beta {
            None => Ok(&self.alpha),
            Some(_) => Err(FerricError::General(
                "a closed-shell method was given the orbital spaces of an open-shell reference"
                    .into(),
            )),
        }
    }

    /// The `[α, β]` spaces; an error for a closed-shell reference.
    pub fn alpha_beta(&self) -> Result<[&OrbitalSpace; 2], FerricError> {
        match &self.beta {
            Some(beta) => Ok([&self.alpha, beta]),
            None => Err(FerricError::General(
                "an open-shell method was given the orbital spaces of a closed-shell reference"
                    .into(),
            )),
        }
    }

    /// The spaces in order: α (or the closed shell), then β if there is one.
    pub fn spins(&self) -> impl Iterator<Item = &OrbitalSpace> {
        std::iter::once(&self.alpha).chain(&self.beta)
    }

    /// Frozen occupied orbitals of each spin.
    pub fn frozen_core(&self) -> usize {
        self.alpha.first_occ
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn molecule(xyz: &str, charge: i32, multiplicity: usize) -> Molecule {
        Molecule::parse_xyz(xyz, charge, multiplicity).unwrap()
    }

    const NH2: &str = "3\nNH2\nN 0 0 0.14\nH 0 0.80 -0.49\nH 0 -0.80 -0.49\n";

    #[test]
    fn windows_split_frozen_active_and_virtual() {
        let sp = OrbitalSpace::checked(5, 24, 1).unwrap();
        assert_eq!(sp, OrbitalSpace::new(4, 19, 5, 1));
        assert_eq!(sp.all_occupied().range(), 0..5);
        assert_eq!(sp.active_occupied().range(), 1..5);
        assert_eq!(sp.virtuals().range(), 5..24);
        assert_eq!((sp.frozen_core(), sp.nmo()), (1, 24));
        assert!(OrbitalSpace::checked(5, 24, 5).is_err());
        assert!(OrbitalSpace::checked(5, 4, 0).is_err());
        // An empty spin channel is legitimate.
        let empty = OrbitalSpace::checked(0, 5, 0).unwrap();
        assert!(empty.active_occupied().is_empty());
    }

    /// The virtual block stops at the retained orbitals, so a dropped function
    /// is never a virtual.
    #[test]
    fn blocks_leave_the_padding_out() {
        let c = padded_example();
        let sp = OrbitalSpace::checked(1, retained_mo_count(&c).unwrap(), 0).unwrap();
        let (occ, vir) = sp.active_blocks(&c).unwrap();
        assert_eq!(occ, ndarray::array![[1.0], [0.0]]);
        assert_eq!(vir, ndarray::array![[2.0], [3.0]]);
        let wide = OrbitalSpace::checked(1, 5, 0).unwrap();
        assert!(wide.active_blocks(&c).is_err());
    }

    #[test]
    fn spaces_of_closed_and_open_shells() {
        let closed = OrbitalSpaces::restricted(&molecule(NH2, -1, 1), 24, 1).unwrap();
        assert_eq!(closed.closed_shell().unwrap().active_occupied().len(), 4);
        assert!(closed.alpha_beta().is_err());
        assert_eq!(closed.spins().count(), 1);

        let radical = molecule(NH2, 0, 2);
        assert!(OrbitalSpaces::restricted(&radical, 24, 1).is_err());
        let open = OrbitalSpaces::unrestricted(&radical, [24, 23], 1).unwrap();
        assert!(open.closed_shell().is_err());
        let [a, b] = open.alpha_beta().unwrap();
        assert_eq!((a.nocc, a.nvir, b.nocc, b.nvir), (4, 19, 3, 19));
        assert_eq!(open.frozen_core(), 1);
        // Freezing all of the smaller spin is an error of the whole reference.
        assert!(OrbitalSpaces::unrestricted(&radical, [24, 24], 4).is_err());
        let mut mismatched = radical;
        mismatched.multiplicity = 1;
        assert!(spin_occupations(&mismatched).is_err());
    }

    /// The one-space constructor agrees with the closed-shell spaces, and the
    /// energies follow the windows and stop before the padding.
    #[test]
    fn a_closed_shell_space_and_its_energies() {
        let water = molecule("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1);
        let space = OrbitalSpace::of_closed_shell(&water, 7, 1).unwrap();
        let spaces = OrbitalSpaces::restricted(&water, 7, 1).unwrap();
        assert_eq!(&space, spaces.closed_shell().unwrap());
        let mut eps: Vec<f64> = (0..7).map(f64::from).collect();
        eps.push(PADDED_ORBITAL_ENERGY);
        let (occ, vir) = space.active_energies(&eps);
        assert_eq!((occ, vir), (&eps[1..5], &eps[5..7]));
        assert!(OrbitalSpace::of_closed_shell(&water, 7, 6).is_err());
        let cation = molecule("3\n\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 1, 2);
        assert!(OrbitalSpace::of_closed_shell(&cation, 7, 0).is_err());
    }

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
