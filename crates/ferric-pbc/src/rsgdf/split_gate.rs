//! The request gate of the range-split RS-GDF forces and stress, shared by
//! the Python bindings and the CLI (so the two cannot diverge), run before any
//! integral is built.
//!
//! A build with [`crate::rsgdf::RsGdfConfig::range_split`] is differentiated
//! along its partition (`split::deriv`, `kderiv`, `kstrain`); this gate lists
//! exactly the routes whose split derivative has a library anchor (a central
//! finite difference of the route's own split energy, or the split supercell
//! force / stress per cell), and refuses the others by name:
//!
//! | route                      | Gamma point                    | k-point mesh |
//! |----------------------------|--------------------------------|--------------|
//! | RHF, UHF                   | force + stress                 | force + stress |
//! | ROHF                       | refused (no anchor)            | force + stress |
//! | RKS / ROKS, `PBE0`         | refused (no anchor)            | force + stress |
//! | RKS / ROKS, other          | refused                        | refused (no anchor) |
//! | UKS                        | refused (no anchor)            | refused (no anchor) |
//!
//! Anchors: `tests/pbc_grad_rsgdf_split.rs` (Gamma RHF / UHF force and stress;
//! its doc says "NOT covered: KS/XC with a split"), `tests/pbc_krsgdf_split.rs`
//! and `tests/pbc_kstress.rs` (k RHF / UHF force and stress),
//! `tests/pbc_kuxcstress_ro_rsgdf.rs` (k ROHF and ROKS PBE0 force and stress),
//! `tests/pbc_kxcgrad_hybrid.rs` and `tests/pbc_kxcstress_hybrid.rs` (k RKS
//! PBE0 force and stress). A split above `lambda = 1` is refused for every
//! derivative (the k stress refuses it by itself, `kstress`; no force or
//! Gamma anchor exists above 1). A range-separated hybrid with a split is
//! refused before this gate (`gamma_rsh::check_range_split`; the energy
//! bindings refuse it at the k-point too).

use crate::kxcgrad::Deriv;
use ferric_core::FerricError;

/// The SCF route a range-split derivative is requested on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitDerivRoute {
    /// Closed-shell Hartree-Fock.
    Rhf,
    /// Unrestricted Hartree-Fock.
    Uhf,
    /// Restricted open-shell Hartree-Fock.
    Rohf,
    /// Closed-shell Kohn-Sham.
    Rks,
    /// Unrestricted Kohn-Sham.
    Uks,
    /// Restricted open-shell Kohn-Sham.
    Roks,
}

impl SplitDerivRoute {
    fn label(self) -> &'static str {
        match self {
            SplitDerivRoute::Rhf => "RHF",
            SplitDerivRoute::Uhf => "UHF",
            SplitDerivRoute::Rohf => "ROHF",
            SplitDerivRoute::Rks => "RKS",
            SplitDerivRoute::Uks => "UKS",
            SplitDerivRoute::Roks => "ROKS",
        }
    }
}

/// A range-split derivative request: the route, its functional (`None` for
/// the Hartree-Fock routes), the split's lambda and whether the run is the
/// Gamma-point entry (a k-point mesh, 1x1x1 included, is `false`).
#[derive(Debug, Clone, Copy)]
pub struct SplitDerivRequest<'a> {
    /// The SCF route.
    pub route: SplitDerivRoute,
    /// The functional of a Kohn-Sham route.
    pub functional: Option<&'a str>,
    /// The split's `lambda` ([`crate::rsgdf::RangeSplit::lambda`]).
    pub lambda: f64,
    /// `true` for the Gamma-point entries, `false` for a k-point mesh.
    pub gamma_point: bool,
}

/// The only Kohn-Sham functional whose split derivative has a library anchor
/// (RKS and ROKS k-point force and stress).
fn is_anchored_functional(functional: &str) -> bool {
    functional.eq_ignore_ascii_case("PBE0")
}

/// Refuse a range-split force or stress no anchored library entry serves.
/// `derivs` lists the requested derivatives (empty = energy only: passes).
/// Force and stress share the table in the module doc.
pub fn check_range_split_deriv(
    req: &SplitDerivRequest<'_>,
    derivs: &[Deriv],
) -> Result<(), FerricError> {
    if derivs.is_empty() {
        return Ok(());
    }
    let unsupported = |why: String| {
        Err(FerricError::General(format!(
            "range_split with a force or stress is not supported on the {} {}: {why}",
            if req.gamma_point {
                "Gamma-point"
            } else {
                "k-point"
            },
            req.route.label()
        )))
    };
    if req.lambda > 1.0 {
        return unsupported(format!(
            "the split derivatives are validated for lambda <= 1 (got {}); a larger split moves \
             blocks whose Fourier transform need not converge in the sphere",
            req.lambda
        ));
    }
    use SplitDerivRoute as R;
    match (req.route, req.gamma_point) {
        (R::Rhf | R::Uhf, _) | (R::Rohf, false) => Ok(()),
        (R::Rohf, true) => unsupported(
            "the Gamma-point range-split RS-GDF force and stress are validated for RHF and UHF \
             only; use a k-point mesh (1x1x1 is the Gamma point)"
                .into(),
        ),
        (R::Uks, _) => unsupported(
            "the range-split RS-GDF force and stress are validated for RHF, UHF, ROHF, and the \
             RKS / ROKS PBE0 (k-point) routes; UKS has no split anchor"
                .into(),
        ),
        (R::Rks | R::Roks, true) => unsupported(
            "the Gamma-point range-split RS-GDF force and stress are validated for RHF and UHF \
             only (no Kohn-Sham split anchor); use a k-point mesh (1x1x1 is the Gamma point)"
                .into(),
        ),
        (R::Rks | R::Roks, false) => match req.functional {
            Some(f) if is_anchored_functional(f) => Ok(()),
            f => unsupported(format!(
                "{}: the k-point range-split RS-GDF {} force and stress are validated for PBE0 \
                 only",
                f.unwrap_or("LDA"),
                req.route.label()
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOTH: [Deriv; 2] = [Deriv::Force, Deriv::Stress];

    fn req(
        route: SplitDerivRoute,
        f: Option<&str>,
        lambda: f64,
        gamma: bool,
    ) -> SplitDerivRequest<'_> {
        SplitDerivRequest {
            route,
            functional: f,
            lambda,
            gamma_point: gamma,
        }
    }

    #[test]
    fn energy_only_always_passes() {
        for r in [SplitDerivRoute::Uks, SplitDerivRoute::Roks] {
            assert!(check_range_split_deriv(&req(r, Some("PBE"), 9.0, true), &[]).is_ok());
        }
    }

    #[test]
    fn anchored_routes_pass_for_both_derivatives() {
        use SplitDerivRoute as R;
        for (r, f, gamma) in [
            (R::Rhf, None, true),
            (R::Uhf, None, true),
            (R::Rhf, None, false),
            (R::Uhf, None, false),
            (R::Rohf, None, false),
            (R::Rks, Some("pbe0"), false),
            (R::Roks, Some("PBE0"), false),
        ] {
            for d in BOTH {
                check_range_split_deriv(&req(r, f, 1.0, gamma), &[d])
                    .unwrap_or_else(|e| panic!("{r:?} gamma={gamma} {d:?}: {e}"));
            }
        }
    }

    #[test]
    fn unanchored_routes_are_refused_with_their_route_named() {
        use SplitDerivRoute as R;
        for (r, f, gamma, needle) in [
            (R::Rohf, None, true, "Gamma-point ROHF"),
            (R::Rks, Some("PBE0"), true, "Gamma-point RKS"),
            (R::Roks, Some("PBE0"), true, "Gamma-point ROKS"),
            (R::Uks, Some("PBE0"), false, "k-point UKS"),
            (R::Uks, Some("PBE0"), true, "Gamma-point UKS"),
            (R::Rks, Some("B3LYP"), false, "validated for PBE0 only"),
            (R::Roks, Some("PBE"), false, "validated for PBE0 only"),
        ] {
            let e = check_range_split_deriv(&req(r, f, 1.0, gamma), &BOTH)
                .expect_err("must refuse")
                .to_string();
            assert!(e.contains(needle), "{r:?}: {e}");
        }
    }

    #[test]
    fn a_split_above_one_is_refused_everywhere() {
        let e = check_range_split_deriv(
            &req(SplitDerivRoute::Rhf, None, 1.5, false),
            &[Deriv::Force],
        )
        .expect_err("lambda 1.5")
        .to_string();
        assert!(e.contains("lambda <= 1"), "{e}");
    }
}
