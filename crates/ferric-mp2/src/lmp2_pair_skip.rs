//! Provable-empty pair skip for the integral-direct amplitude-threshold LMP2
//! (`crate::lmp2_direct`). Book: chapter 13, "Proving a pair empty"
//! (`book/src/13-local-mp2/02-integral-direct.md`); sympy proofs
//! `scripts/lmp2_robust_local_fit_sympy.py` (the bound) and
//! `scripts/lmp2_attenuated_pair_skip_sympy.py` (the Fock-dressed gate).
//!
//! The integrals of a pair are bounded shell by shell by the norms of the fits
//! ([`crate::robust_fit::FitNorms::bound`]), before the pair is made. The retention
//! test reads `max(|g|, |g̃|/κ) > ε` with `g = scale·J` and the optional Fock-dressed
//! `g̃` ([`crate::ragged::fock_dressed_gate`]); a pair is skipped iff [`proved_empty`]
//! shows every element of both is `≤ ε`. The skip never changes an energy: the mask
//! would remove every element of a skipped pair.
//!
//! The bound holds for every operator the fit takes. It reaches pairs early only for
//! an attenuated kernel, whose integrals have a Gaussian tail, so [`PairSkip::Auto`]
//! turns it on for `erfc` and `terfc` only.

use ferric_integrals::operator::{Operator, OperatorKind};
use ndarray::Array2;

use crate::ragged::{fock_bound_keeps, fock_bound_weights};

/// The pair-skip switch of the integral-direct path
/// ([`crate::lmp2_direct::DirectConfig::pair_skip`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PairSkip {
    /// Fit every pair (the anchor limit).
    #[default]
    Off,
    /// [`PairSkip::On`] for an attenuated positive-definite kernel (`erfc`,
    /// `terfc`), [`PairSkip::Off`] otherwise. The production default.
    Auto,
    /// Skip every pair the bound proves empty, whatever the kernel (it must be
    /// positive definite: Coulomb, erf, erfc or terfc).
    On,
    /// Evaluate the bound on every pair but fit them all, and record the
    /// largest ratio of the fitted retention quantities to their bounds
    /// (`DirectStats::pair_skip_audit_*`). Never changes a result.
    Audit,
}

impl PairSkip {
    /// Strict parser for the user-facing spelling: `"auto"`, `"on"`, `"off"`
    /// or `"audit"`.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "audit" => Ok(Self::Audit),
            other => Err(format!(
                "unknown pair_skip {other:?}: expected \"auto\", \"on\", \"off\" or \"audit\""
            )),
        }
    }

    /// The user-facing spelling ([`Self::parse_config_str`] round-trips it).
    pub fn as_config_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
            Self::Audit => "audit",
        }
    }

    /// The mode a run with operator `op` uses: `Auto` resolves to `On` for
    /// [`is_attenuated_pd`] kernels and `Off` otherwise. `On` and `Audit`
    /// with a kernel that is not positive definite (terf, a composite, a
    /// geminal) are an error: the bound does not hold there.
    pub fn resolve(self, op: &Operator) -> Result<Self, String> {
        match self {
            Self::Off => Ok(Self::Off),
            Self::Auto if is_attenuated_pd(op) => Ok(Self::On),
            Self::Auto => Ok(Self::Off),
            Self::On | Self::Audit if is_pd_kernel(op) => Ok(self),
            Self::On | Self::Audit => Err(format!(
                "pair_skip = \"{}\" needs a positive-definite kernel (Coulomb, erf, erfc, \
                 terfc); operator {:?} is not one",
                self.as_config_str(),
                op.kind
            )),
        }
    }

    /// Whether the bound is evaluated (`On` or `Audit`, after [`Self::resolve`]).
    pub fn evaluates(self) -> bool {
        matches!(self, Self::On | Self::Audit)
    }
}

/// A short-range attenuated kernel the skip is on for by default: `erfc` or
/// `terfc`, not composite.
pub fn is_attenuated_pd(op: &Operator) -> bool {
    !op.is_composite() && matches!(op.kind, OperatorKind::ErfcCoulomb | OperatorKind::Terfc)
}

/// A positive-definite kernel the bound holds for (its Fourier transform is
/// positive): Coulomb, erf, erfc, terfc, not composite.
pub fn is_pd_kernel(op: &Operator) -> bool {
    !op.is_composite()
        && matches!(
            op.kind,
            OperatorKind::Coulomb
                | OperatorKind::ErfCoulomb
                | OperatorKind::ErfcCoulomb
                | OperatorKind::Terfc
        )
}

/// The Fock-dressed gate's worst-case weight `w_max = max_a Σ_{c≠a}
/// max(|F_ac|, |F_ca|)/D_c` over the FULL virtual space: the
/// [`fock_bound_weights`] of a unit Schwarz factor. `None` when some
/// `D_c ≤ 0` (no dressed bound).
pub fn unit_fock_weight(f_vv: &Array2<f64>, fo: &[f64], fv: &[f64]) -> Option<f64> {
    let ones = vec![1.0; fv.len()];
    fock_bound_weights(&ones, 1, f_vv, fo, fv).map(|(_, wmax)| wmax[0])
}

/// Whether a pair whose every fitted element obeys `|g_ab| ≤ g_max` (scaled)
/// is proved empty at threshold `eps`. With the Fock screen on
/// (`fock = Some((κ, w_max))`) the dressed gate is bounded by
/// [`fock_bound_keeps`] on a constant Schwarz factor `s = √g_max`
/// (`q_ia q_jb = g_max ≥ |g_ab|`, weights `s·w_max`): that bound is
/// `g_max (1 + 2 w_max)`, the same for every virtual, so one call with one
/// virtual decides the whole pair. The mask keeps `> eps`, so a proof is
/// `keeps == false`.
pub fn proved_empty(g_max: f64, eps: f64, fock: Option<(f64, f64)>) -> bool {
    if !(g_max.is_finite() && eps > 0.0) {
        return false;
    }
    let s = g_max.sqrt();
    let (kappa, wmax) = fock.unwrap_or((f64::INFINITY, 0.0));
    let q = [s, s];
    let w = [s * wmax, s * wmax];
    // fock_bound_keeps tests `>= eps`; the mask keeps `> eps`, so `false`
    // here is a proof (and a stricter one)
    !fock_bound_keeps(&q, &q, &w, &w, 1, 0, 1, 0, eps, kappa)
}

/// The worst retention quantity the dressed gate can see given the bound
/// `g_max` (what [`proved_empty`] compares with `eps`): `g_max` when the
/// Fock screen is off, `g_max · max(1, (1 + 2 w_max)/κ)` when it is on.
pub fn gate_bound(g_max: f64, fock: Option<(f64, f64)>) -> f64 {
    match fock {
        None => g_max,
        Some((kappa, wmax)) => g_max * (1.0f64).max((1.0 + 2.0 * wmax) / kappa),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proved_empty_matches_the_dressed_bound() {
        let (eps, w, kappa) = (1e-4, 0.8, 1.0);
        let gb = |g| gate_bound(g, Some((kappa, w)));
        // just under and just over eps after dressing
        let g_under = 0.99 * eps / (1.0 + 2.0 * w);
        let g_over = 1.01 * eps / (1.0 + 2.0 * w);
        assert!(gb(g_under) < eps && proved_empty(g_under, eps, Some((kappa, w))));
        assert!(gb(g_over) > eps && !proved_empty(g_over, eps, Some((kappa, w))));
        // screen off: the bare bound
        assert!(proved_empty(0.99 * eps, eps, None));
        assert!(!proved_empty(1.01 * eps, eps, None));
        assert!(!proved_empty(f64::NAN, eps, None));
        assert!(!proved_empty(0.0, 0.0, None), "eps = 0 keeps everything");
    }

    /// CodeRabbit's near-degenerate toy (PR #716 review): `f_o = 1 − 2⁻⁵³`
    /// for both occupieds, `f_v = 1` for both virtuals, `F_01 = −2⁻⁵⁴`,
    /// κ = 1, a constant fitted block `g = 2⁻²⁰`. The square gate rounds
    /// its denominator to `2⁻⁵³` and keeps the block at `ε = 1.75 g` (its
    /// value is `2g`); a weight built on the other rounding order (`2⁻⁵²`)
    /// would bound it by `1.5 g` and skip a pair `Off` fits.
    #[test]
    fn proof_never_skips_a_pair_the_gate_keeps_at_a_rounding_scale_gap() {
        use crate::ragged::fock_dressed_gate;
        let fo_e = 1.0 - f64::EPSILON / 2.0;
        let (fo, fv) = ([fo_e, fo_e], [1.0, 1.0]);
        let f = -(2.0f64).powi(-54);
        let f_vv = Array2::from_shape_vec((2, 2), vec![1.0, f, f, 1.0]).unwrap();
        let g_max = (2.0f64).powi(-20);
        let eps = 1.75 * g_max;
        let g = Array2::from_elem((2, 2), g_max);
        let gate = fock_dressed_gate(&g, &[0, 1], &f_vv, fo[0], fo[1], &fv, 1.0);
        let kept = gate.iter().any(|&x| x > eps);
        assert!(kept, "toy is vacuous: the gate keeps nothing ({gate:?})");
        let w = unit_fock_weight(&f_vv, &fo, &fv).expect("a positive floor");
        assert!(
            !proved_empty(g_max, eps, Some((1.0, w))),
            "the proof skips a block the gate keeps: w = {w}, gate max {:.3e}",
            gate.fold(0.0f64, |m, &x| m.max(x))
        );
    }

    #[test]
    fn pair_skip_parses_strictly_and_resolves_per_kernel() {
        for m in [PairSkip::Off, PairSkip::Auto, PairSkip::On, PairSkip::Audit] {
            assert_eq!(PairSkip::parse_config_str(m.as_config_str()), Ok(m));
        }
        assert!(PairSkip::parse_config_str("On").is_err());
        assert!(PairSkip::parse_config_str("").is_err());
        let auto = PairSkip::Auto;
        assert_eq!(auto.resolve(&Operator::erfc(0.2223)), Ok(PairSkip::On));
        assert_eq!(auto.resolve(&Operator::terfc(1.5)), Ok(PairSkip::On));
        assert_eq!(auto.resolve(&Operator::coulomb()), Ok(PairSkip::Off));
        assert_eq!(auto.resolve(&Operator::terf(1.5)), Ok(PairSkip::Off));
        assert_eq!(PairSkip::On.resolve(&Operator::coulomb()), Ok(PairSkip::On));
        assert!(PairSkip::On.resolve(&Operator::terf(1.5)).is_err());
        assert!(PairSkip::Audit.resolve(&Operator::terfc_fit(1.5)).is_err());
    }
}
