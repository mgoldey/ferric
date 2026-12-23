//! The second-order single-excitation energy of a reference whose per-spin
//! occupied–virtual Fock blocks do not vanish.
//!
//! ```text
//! E_S = Σ_σ Σ_{i active, a} |f^σ_ia|² / (ε^σ_i − ε^σ_a)
//! ```
//!
//! in the semicanonical orbitals of `f^σ`, the Fock matrix of the zeroth-order
//! Hamiltonian. It is zero for a UHF or RHF reference (Brillouin) and
//! negative for a ROHF one, where it belongs to the second-order energy
//! beside the MP2 doubles, and to a dRPA energy beside the ring sum. The term
//! contains no two-electron integral of the correlation operator, so it does
//! not change with attenuation or spin-component scaling. Derivation:
//! `book/src/10-mp2/02-unrestricted-ri-mp2.md#unrestricted-ri-mp2-singles`.
//!
//! One implementation for ROHF-MP2, the OP-MP3 `E_NBS` and the RPA methods.

use crate::result::{ScfResult, Spin};
use crate::semicanonical::{has_rohf_orbitals, occupations, semicanonicalize_spin};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::{Array2, ArrayView2};

/// The singles energy of each spin (Hartree).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SinglesEnergy {
    /// α contribution.
    pub alpha: f64,
    /// β contribution.
    pub beta: f64,
}

impl SinglesEnergy {
    /// `alpha + beta`.
    pub fn total(&self) -> f64 {
        self.alpha + self.beta
    }

    /// The total of an optional singles energy
    /// ([`rohf_singles_energy`]): 0 where the reference has none.
    pub fn total_or_zero(singles: Option<SinglesEnergy>) -> f64 {
        singles.map_or(0.0, |s| s.total())
    }
}

/// `Σ_{i ≥ frozen_core, a} f_ia² / (ε_i − ε_a)` of one spin.
///
/// `f_ov` is the occupied–virtual Fock block `(nocc, nvir)`, frozen core
/// included, and `eps` the diagonal of the Fock matrix over the `nocc`
/// occupied then the `nvir` virtual orbitals, which must diagonalize its two
/// diagonal blocks.
///
/// # Errors
///
/// `frozen_core` freezes every occupied orbital of the spin, or `eps` is
/// shorter than `nocc + nvir`.
pub fn spin_singles_energy(
    eps: &[f64],
    f_ov: ArrayView2<'_, f64>,
    frozen_core: usize,
) -> Result<f64, FerricError> {
    let (nocc, nvir) = f_ov.dim();
    if frozen_core != 0 && frozen_core >= nocc {
        return Err(FerricError::General(format!(
            "singles energy: frozen_core = {frozen_core} freezes all {nocc} occupied orbitals"
        )));
    }
    if eps.len() < nocc + nvir {
        return Err(FerricError::General(format!(
            "singles energy: {} orbital energies for {nocc} occupied and {nvir} virtual orbitals",
            eps.len()
        )));
    }
    let mut e = 0.0;
    for i in frozen_core..nocc {
        for (a, &f) in f_ov.row(i).iter().enumerate() {
            // An exact zero (a dropped, zero-padded orbital) has no
            // denominator to speak of.
            if f != 0.0 {
                e += f * f / (eps[i] - eps[nocc + a]);
            }
        }
    }
    Ok(e)
}

/// One spin's singles energy from its orbitals `c` `(nao, nmo)`, `nocc`
/// occupied first, and its AO Fock matrix `f_ao`: semicanonicalize, then
/// [`spin_singles_energy`]. Only the two spans of `c` matter.
///
/// # Errors
///
/// Shapes that do not fit, a diagonalization failure, and those of
/// [`spin_singles_energy`].
pub fn singles_from_fock(
    c: &Array2<f64>,
    f_ao: &Array2<f64>,
    nocc: usize,
    frozen_core: usize,
) -> Result<f64, FerricError> {
    let nao = c.nrows();
    if f_ao.dim() != (nao, nao) || nocc > c.ncols() {
        return Err(FerricError::General(format!(
            "singles energy: Fock matrix {:?} and {nocc} occupied orbitals do not fit MO \
             coefficients {:?}",
            f_ao.dim(),
            c.dim()
        )));
    }
    let s = semicanonicalize_spin(c, f_ao, nocc)?;
    spin_singles_energy(&s.eps, s.f_ov.view(), frozen_core)
}

/// The singles energy of `reference` with the per-spin AO Fock matrices
/// `focks = [F_α, F_β]`, `frozen_core` lowest occupied orbitals of each spin
/// excluded.
///
/// Only the occupied and virtual SPANS of the reference matter: each spin's
/// orbitals are semicanonicalized against `focks[σ]` here, so a raw ROHF
/// result, its semicanonical form ([`crate::semicanonical`]) and a UHF result
/// are all accepted. A UHF result with its own Fock matrices gives zero to
/// round-off and SCF convergence by the formula; nothing tests for it.
///
/// # Errors
///
/// A restricted (closed-shell) reference, inconsistent electron counts or
/// matrix shapes, a diagonalization failure, or a frozen core that covers a
/// spin's occupied space.
pub fn singles_energy(
    mol: &Molecule,
    reference: &ScfResult,
    focks: [&Array2<f64>; 2],
    frozen_core: usize,
) -> Result<SinglesEnergy, FerricError> {
    let mos = match reference.spin {
        Spin::Unrestricted => [reference.mos_a(), reference.mos_b()],
        Spin::RestrictedOpen => [&reference.mos_alpha, &reference.mos_alpha],
        Spin::Restricted => {
            return Err(FerricError::General(
                "singles_energy: needs an open-shell (UHF or ROHF) reference".into(),
            ))
        }
    };
    let (na, nb) = occupations(mol)?;
    Ok(SinglesEnergy {
        alpha: singles_from_fock(mos[0], focks[0], na, frozen_core)?,
        beta: singles_from_fock(mos[1], focks[1], nb, frozen_core)?,
    })
}

/// The singles energy a second-order or RPA energy on `scf` includes:
/// `Some` for ROHF orbitals, raw or semicanonicalized, with the spin Fock
/// matrices the SCF stored; `None` for every other reference.
///
/// A UHF reference has no such term (its value is round-off, see
/// [`singles_energy`]). A Kohn-Sham reference gets none either: the methods
/// that take one (double hybrids, RPA and GW on Kohn-Sham orbitals) are
/// defined without it.
///
/// # Errors
///
/// A ROHF result without its spin Fock matrices, and the errors of
/// [`singles_energy`].
pub fn rohf_singles_energy(
    mol: &Molecule,
    scf: &ScfResult,
    frozen_core: usize,
) -> Result<Option<SinglesEnergy>, FerricError> {
    if !has_rohf_orbitals(scf) || scf.xc.is_some() {
        return Ok(None);
    }
    let (f_a, f_b) = scf.rohf_spin_focks.as_ref().ok_or_else(|| {
        FerricError::General(
            "ROHF result carries no spin Fock matrices (ScfResult::rohf_spin_focks is None), so \
             its singles energy cannot be computed; use a result from solve_rohf"
                .into(),
        )
    })?;
    singles_energy(mol, scf, [f_a, f_b], frozen_core).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rhf::RhfConfig;
    use crate::screening::SchwarzBounds;
    use crate::semicanonical::unrestricted_reference;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ndarray::array;
    use ndarray_linalg::Solve;

    fn oh() -> (Molecule, ScfResult, ScfResult) {
        let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n", 0, 2).unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let cfg = RhfConfig {
            energy_conv: 1e-11,
            density_conv: 1e-10,
            max_iter: 300,
            ..Default::default()
        };
        let uhf = crate::uhf::solve_uhf(&ctx, &mol, &prep, &bounds, &cfg).unwrap();
        let rohf = crate::rohf::solve_rohf(&ctx, &mol, &prep, op, &bounds, &cfg).unwrap();
        assert!(uhf.converged && rohf.converged);
        (mol, uhf, rohf)
    }

    /// `−Σ_σ f_σᵀ A_σ⁻¹ f_σ` with `A_ia,jb = δ_ij F_ab − δ_ab F_ij`, in the
    /// raw ROHF orbitals (diagonal blocks not diagonalized): the orbital
    /// invariant form, which shares no step with the semicanonical sum.
    fn by_linear_solve(rohf: &ScfResult, nocc: [usize; 2]) -> f64 {
        let (fa, fb) = rohf.rohf_spin_focks.as_ref().unwrap();
        let c = &rohf.mos_alpha;
        let mut e = 0.0;
        for (f_ao, no) in [(fa, nocc[0]), (fb, nocc[1])] {
            let f = c.t().dot(f_ao).dot(c);
            let nv = c.ncols() - no;
            let a = Array2::from_shape_fn((no * nv, no * nv), |(x, y)| {
                let (i, a, j, b) = (x / nv, x % nv, y / nv, y % nv);
                (if i == j { f[(no + a, no + b)] } else { 0.0 })
                    - (if a == b { f[(i, j)] } else { 0.0 })
            });
            let rhs = ndarray::Array1::from_shape_fn(no * nv, |x| f[(x / nv, no + x % nv)]);
            e -= rhs.dot(&a.solve_into(rhs.clone()).unwrap());
        }
        e
    }

    /// ROHF: raw and semicanonical forms agree with the linear-solve form.
    /// The three share the stored Focks, so the bar is linear-algebra
    /// round-off: `cond(A) ≲ 50/0.3 ≈ 200`, `|E_S| ~ 3e-3`, dimension ~50,
    /// `≲ 200 · 50 · 2e-16 · 3e-3 ≈ 6e-15`; bar 1e-12 Ha. Not vacuous: the
    /// term is negative and above 1e-4 Ha.
    #[test]
    fn rohf_singles_match_the_orbital_invariant_form() {
        let (mol, _, rohf) = oh();
        let raw = rohf_singles_energy(&mol, &rohf, 0).unwrap().unwrap();
        let semi = unrestricted_reference(&mol, &rohf).unwrap();
        let view = rohf_singles_energy(&mol, &semi, 0).unwrap().unwrap();
        let solve = by_linear_solve(&rohf, [5, 4]);
        eprintln!("E_S: raw {raw:?}, semi {view:?}, solve {solve:.12e}");
        assert!(raw.total() < -1e-4, "{raw:?}");
        assert!(raw.alpha < 0.0 && raw.beta < 0.0);
        assert!((raw.total() - solve).abs() < 1e-12);
        assert!((view.total() - solve).abs() < 1e-12);
        // The oxygen 1s contributes, but less than everything.
        let fc = rohf_singles_energy(&mol, &rohf, 1).unwrap().unwrap();
        assert!(fc.total() > raw.total() && fc.total() < 0.0);
        assert!(rohf_singles_energy(&mol, &rohf, 4).is_err());
    }

    /// UHF: no term is reported, and the formula itself gives the squared
    /// orbital gradient over a gap: `f_ia ~ 1e-9` at `density_conv = 1e-10`,
    /// so `E_S ≲ 100 · 1e-18 / 0.1`; bar 1e-13 Ha.
    #[test]
    fn uhf_singles_vanish_through_the_formula() {
        let (mol, uhf, rohf) = oh();
        assert!(rohf_singles_energy(&mol, &uhf, 0).unwrap().is_none());
        let f_b = uhf.fock_beta.as_ref().unwrap();
        let e = singles_energy(&mol, &uhf, [&uhf.fock_alpha, f_b], 0).unwrap();
        eprintln!("UHF E_S = {e:?}");
        assert!(e.total().abs() < 1e-13, "{e:?}");
        // A Kohn-Sham reference has none either.
        let mut ks = rohf.clone();
        ks.xc = Some("PBE".into());
        assert!(rohf_singles_energy(&mol, &ks, 0).unwrap().is_none());
    }

    #[test]
    fn one_spin_sum_and_its_refusals() {
        let f = array![[0.0, 3.0], [0.2, -0.1]];
        let eps = [-2.0, -1.0, 1.0, 3.0];
        let all = 9.0 / -5.0 + 0.04 / -2.0 + 0.01 / -4.0;
        let active = 0.04 / -2.0 + 0.01 / -4.0;
        let got = |fc| spin_singles_energy(&eps, f.view(), fc);
        assert!((got(0).unwrap() - all).abs() < 1e-15);
        assert!((got(1).unwrap() - active).abs() < 1e-15);
        assert!(got(2).is_err());
        assert!(spin_singles_energy(&eps[..3], f.view(), 0).is_err());
    }
}
