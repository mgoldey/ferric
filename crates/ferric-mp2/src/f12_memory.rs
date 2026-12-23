//! Memory plan of an MP2-F12 correction ([`crate::f12_mp2`]).
//!
//! Every array below is dense. In `f64`s, with `n` union (RIBS) functions, `b`
//! orbital functions, `p = b + ncabs <= n` RIBS orbitals, `o` occupied
//! orbitals and `x` fitting functions:
//!
//! | array | size | live |
//! |---|---|---|
//! | Coulomb and `F` tensors `(P i\|Q j)` | `p² o²` each | the whole correction |
//! | `F²` tensor; `F/r12` and `(F')²` | `p o³`; `o⁴` each | the whole correction |
//! | Fock, exchange and kinetic matrices | `p²` each | the whole correction |
//! | half-transformed Coulomb or `F` integrals | `n² o²`, twice | one family at a time |
//! | pair rows in `V`, `X`, `B` (three at a time) | `p² o²` each | the intermediates |
//! | fitted route: metric; `(A\|μ i)`; `(A\|P i)` | `x²`; `x n o`; `x p o` | one operator at a time |
//!
//! Beyond the smallest systems the peak is the tensors plus the three pair rows,
//! about `5 p² o²`. A
//! rayon worker's shell-quartet scratch and the `o² v²` coupling matrices
//! (smaller than one pair row, formed after those are freed) are not listed.

use crate::f12::{build_cabs, Cabs};
use crate::f12_mp2::{F12Config, COULOMB_BATCH_SHELLS};
use ferric_core::basis::BasisSet;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;

/// The dimensions the F12 arrays are sized by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F12Shapes {
    /// Orbital-basis functions (equal to the orbitals: the CABS needs the full span).
    pub nobs: usize,
    /// Union (RIBS) functions.
    pub nri: usize,
    /// Retained CABS functions.
    pub ncabs: usize,
    /// Occupied orbitals, frozen ones included (they stay in the projector).
    pub nocc: usize,
    /// Fitting functions; `None` for exact four-index integrals.
    pub nfit: Option<usize>,
}

impl F12Shapes {
    /// The arrays of the correction as a plan against the global memory pool,
    /// or against `budget_bytes` (else the resolved budget) without a pool.
    pub fn plan(&self, budget_bytes: Option<usize>) -> MemoryPlan {
        let (n, o) = (self.nri, self.nocc);
        let p = self.nobs.saturating_add(self.ncabs);
        let mul = |f: &[usize]| f.iter().fold(1usize, |a, &b| a.saturating_mul(b));
        let sum = |t: &[usize]| t.iter().fold(0usize, |a, &b| a.saturating_add(b));
        let pair = mul(&[p, p, o, o]);
        let (p2, n2, o4) = (mul(&[p, p]), mul(&[n, n]), mul(&[o, o, o, o]));
        let small = sum(&[mul(&[p, o, o, o]), mul(&[2, o4])]);

        let mut plan = MemoryPlan::from_global_pool(budget_bytes, "MP2-F12 correction");
        plan.reserve(
            "Coulomb and F tensors (P i|Q j)",
            mul(&[2, pair]),
            Lifetime::Resident,
        );
        plan.reserve("F^2, F/r12 and (F')^2 tensors", small, Lifetime::Resident);
        plan.reserve(
            "Fock, exchange and kinetic matrices",
            mul(&[3, p2]),
            Lifetime::Resident,
        );
        // Three pair rows at once, the three p x p products that dress one
        // row, and five occupied-pair matrices.
        plan.reserve(
            "pair rows of the V, X and B intermediates",
            sum(&[mul(&[3, pair]), mul(&[3, p2]), mul(&[5, o4])]),
            Lifetime::Transient,
        );
        // The integral stages run before the tensors are complete: count what
        // they hold beyond the resident lines above.
        let resident = sum(&[mul(&[2, pair]), small, mul(&[3, p2])]);
        let stage = match self.nfit {
            None => {
                let half = mul(&[n2, o, o]);
                sum(&[pair, mul(&[2, half])])
                    .max(sum(&[mul(&[2, pair]), half, n2, p2, mul(&[n, p])]))
                    .max(sum(&[mul(&[2, pair]), mul(&[2, n, self.nobs, o, o])]))
            }
            Some(x) => {
                let (x2, ao, mo) = (mul(&[x, x]), mul(&[x, n, o]), mul(&[x, p, o]));
                let occ = mul(&[x, o, o]);
                [
                    // the metric and its pseudo-inverse
                    mul(&[4, x2]),
                    // the fit coefficients
                    sum(&[mul(&[2, x2]), mul(&[2, ao]), mo]),
                    // the robust fit of F, then the rows of F^2 beside both tensors
                    sum(&[mul(&[3, pair]), mul(&[3, mo]), x2]),
                    sum(&[mul(&[2, pair]), mo, x2, mul(&[2, ao]), occ]),
                    // the Coulomb matrix, a batch of fitting shells at a time
                    sum(&[
                        mul(&[2, pair]),
                        small,
                        occ,
                        mul(&[COULOMB_BATCH_SHELLS.min(x) + 1, n2]),
                    ]),
                ]
                .into_iter()
                .max()
                .unwrap_or(0)
            }
        }
        // the Fock matrix over the RIBS orbitals, from three AO matrices
        .max(sum(&[mul(&[2, pair]), small, mul(&[3, n2]), mul(&[6, p2])]));
        plan.reserve(
            "integral stage beyond the tensors",
            sum(&[stage, mul(&[n, p])]).saturating_sub(resident),
            Lifetime::Transient,
        );
        plan
    }
}

/// Refuse a correction that does not fit the memory budget, from the molecule
/// and the basis sets alone, for a driver to call before the reference SCF.
/// It builds the CABS (one-electron overlaps only), so the shapes, and with
/// them the verdict, are those [`crate::f12_mp2::mp2_f12_correction`] uses.
pub fn mp2_f12_preflight(
    mol: &Molecule,
    obs: &BasisSet,
    cabs_aux: &BasisSet,
    cfg: &F12Config,
) -> Result<(), FerricError> {
    let cabs = build_cabs(mol, obs, cabs_aux)?;
    let nocc = usize::try_from(mol.nelec() / 2).unwrap_or(0);
    f12_shapes(mol, &cabs, nocc, cfg)?
        .plan(cfg.memory_budget_bytes)
        .check()
}

/// The shapes of a correction on an already built CABS.
pub(crate) fn f12_shapes(
    mol: &Molecule,
    cabs: &Cabs,
    nocc: usize,
    cfg: &F12Config,
) -> Result<F12Shapes, FerricError> {
    let nfit = cfg
        .fit_aux
        .as_ref()
        .map(|b| PreparedBasis::new(mol, b).map(|p| p.nbasis()))
        .transpose()?;
    Ok(F12Shapes {
        nobs: cabs.nobs,
        nri: cabs.nri,
        ncabs: cabs.ncabs,
        nocc,
        nfit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes(nfit: Option<usize>) -> F12Shapes {
        F12Shapes {
            nobs: 144,
            nri: 474,
            ncabs: 330,
            nocc: 13,
            nfit,
        }
    }

    /// Dimethyl ether in cc-pVDZ-F12: five pair arrays set the peak on both routes.
    #[test]
    fn the_peak_is_five_pair_arrays_plus_the_small_terms() {
        let pair = 474 * 474 * 13 * 13;
        let small = 474 * 13usize.pow(3) + 7 * 13usize.pow(4) + 6 * 474 * 474;
        for nfit in [None, Some(423)] {
            let plan = shapes(nfit).plan(Some(usize::MAX));
            assert_eq!(plan.peak_bytes(), 8 * (5 * pair + small), "{nfit:?}");
        }
    }

    /// Unusably large shapes saturate instead of wrapping to a plan that fits.
    #[test]
    fn huge_shapes_saturate() {
        let s = F12Shapes {
            nobs: usize::MAX / 4,
            ncabs: usize::MAX / 4,
            nri: usize::MAX / 2,
            ..shapes(Some(1000))
        };
        assert_eq!(s.plan(Some(1 << 40)).peak_bytes(), usize::MAX);
        assert!(s.plan(Some(1 << 40)).check().is_err());
    }
}
