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
//! | ROHF                       | force + stress                 | force + stress |
//! | RKS, UKS (non-meta-GGA)    | force + stress                 | force + stress |
//! | ROKS (non-meta-GGA)        | force + stress                 | force + stress |
//! | pure SCAN / r2SCAN / TPSS  | force + stress (RKS, UKS, ROKS) | force + stress (RKS, UKS, ROKS) |
//! | SCAN0 / TPSSh (RKS)        | force + stress                 | force + stress |
//! | other hybrid meta-GGA      | refused (no split anchor)      | refused (no split anchor) |
//!
//! The Gamma ROHF / ROKS stress on a split RS-GDF J has no native entry; it is
//! the 1x1x1 k-point stress on the SCF's own fit
//! ([`crate::gamma_mgga::gamma_rohf_stress_jk`] /
//! [`crate::gamma_mgga::gamma_roks_stress_jk`]), which runs this gate with
//! `gamma_point = true` before the fit is rebuilt.
//!
//! The functional is not a rule here beyond the other-hybrid / unvalidated
//! meta-GGA exclusion. The SCAN0 / TPSSh hybrids are anchored closed shell too
//! (`tests/pbc_kmgga_hybrid_split.rs`, #731: FD of the split energy and the
//! split-only mutants, `SplitGammaKernel` included, which only the exchange K
//! at `q != 0` makes visible); their open-shell derivatives are refused by the
//! functional gate. The pure meta-GGAs are anchored (`tests/pbc_kmgga_split.rs`: a
//! central FD of the split energy at lambda 1 and 2, force and strain, plus
//! the split-only mutants): tau enters only `V_xc` on the grid and the per-spin
//! tau Pulay / strain terms, none of which touches the J fit the split reshapes. The split
//! enters the derivative only through the fit pass (the kept SR walks, the
//! moved G-space blocks with `v_SR`, the smooth-piece overlap, the split
//! G = 0 term), which sees the functional only through the exact-exchange
//! fraction `a` that scales the fit's K pieces; the XC term is the unsplit
//! one. The anchors cover `a = 0` (LDA, PBE), `a = 0.25` (PBE0) and
//! `a = 0.2` (B3LYP); what a functional beyond the global GGAs and hybrids is
//! allowed to do is the functional gate's decision
//! (`kxcgrad::check_deriv_functional`, `dft::check_gamma_*_request`), run
//! beside this one.
//!
//! A range-separated hybrid (HSE06, CAM-B3LYP) with a split is a supported
//! pair: the split partitions the SHORT-RANGE real-space sums of the
//! full-Coulomb fit of the exchange (and of the Gamma J); the erf-attenuated
//! fit is a pure G-space fit with no short-range sum, so it has nothing to
//! move and stays as it is (`GammaRshSizing::range_split`,
//! `KRsGdf::build_rsh`). The energy equals the unsplit one to the fit's
//! truncation (4e-14 Ha on the anchored cells) and the force and stress,
//! routed at the Gamma point through the 1x1x1 k-point derivative, are the
//! derivatives of the split energy (anchors `tests/pbc_grsh_split.rs`,
//! `tests/pbc_krsh_split.rs`, `tests/pbc_kuks_rsh_split.rs`). Before 2026-11-30
//! the pair was refused ("range_split would shape only the Gamma J, never the
//! attenuated K"): that described the missing wiring of the split into the
//! exchange's own fit, not a property of the attenuated kernel.
//!
//! # `lambda` is not a rule
//!
//! An earlier version refused `lambda > 1` ("a larger split moves blocks whose
//! Fourier transform need not converge in the sphere"). That is a statement
//! about the ACCURACY of the split energy against the unsplit one, not about
//! the derivative: the force and stress are the exact derivatives of the split
//! energy that was built, whatever `lambda`. MEASURED
//! (`tests/pbc_grad_rsgdf_split_ks.rs`, `tests/pbc_kuks_split.rs`): the Gamma
//! RKS PBE0 force matches a central FD of the split energy to 7.4e-10 at
//! `lambda` = 1, 2, 5, 7 and 12 (even-tempered aux whose widest exponents move
//! only at the larger lambda), the Gamma stress to 7.7e-10 at `lambda` = 2, 5
//! and 12, and the k-point UKS PBE0 force and stress (1x1x3) to 3.6e-10 and
//! 1.3e-9 at `lambda` = 2 and 5. What grows with `lambda` is the distance of
//! the split result from the unsplit one: the Gamma energy by 5.6e-9
//! (`lambda` 5) to 8.7e-9 (12) and the force by 1.5e-8 to 1.2e-7, the k-point
//! UKS stress by 3e-7 between `lambda` 1 and 5. The energy path accepts every
//! `lambda > 0` (its metric guard rejects a split that has broken the fit), so
//! a derivative request is no more permissive than the energy it
//! differentiates. The k-point energy is piecewise in the strain where a moved
//! block still has weight at the edge of the sphere (the sphere is filtered in
//! the strained frame): the analytic stress is the derivative inside the
//! piece, and a finite difference that straddles a jump is not an error of it.
//!
//! Anchors: `tests/pbc_grad_rsgdf_split.rs` (Gamma RHF / UHF force and stress),
//! `tests/pbc_grad_rsgdf_split_ks.rs` (Gamma RKS, UKS, ROHF, ROKS force; RKS
//! and UKS stress), `tests/pbc_gamma_ro_rsgdf_stress.rs` (Gamma ROHF, ROKS PBE0
//! stress on the split fit, vs FD of the split Gamma energy), `tests/pbc_krsgdf_split.rs` and `tests/pbc_kstress.rs` (k
//! RHF / UHF), `tests/pbc_kuxcstress_ro_rsgdf.rs` (k ROHF, ROKS PBE0, LDA, PBE,
//! B3LYP), `tests/pbc_kxcgrad_hybrid.rs` and `tests/pbc_kxcstress_hybrid.rs`
//! (k RKS PBE0, LDA, PBE, B3LYP), `tests/pbc_kuks_split.rs` (k UKS, all four
//! functionals, `lambda` 1, 2, 5), and for the range-separated hybrids the
//! three files named above.

use crate::kxcgrad::Deriv;
use crate::rsgdf::RangeSplit;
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

/// The meta-GGAs whose split derivative is anchored: the pure SCAN / r2SCAN /
/// TPSS (`tests/pbc_kmgga_split.rs`) and, closed shell, the SCAN0 / TPSSh
/// hybrids (`tests/pbc_kmgga_hybrid_split.rs`, #731: FD of the split energy and
/// the split-only force and stress mutants on the K fit too). Their open-shell
/// derivatives are refused by the functional gate (`check_deriv_functional`),
/// which every entry runs. The range-separated LC-TMLYP and every other hybrid
/// meta-GGA with a split stay refused (no anchor).
fn split_meta_gga_anchored(route: SplitDerivRoute, f: &str) -> bool {
    if crate::kxcgrad::is_validated_hybrid_mgga(f) {
        return route == SplitDerivRoute::Rks;
    }
    crate::kxcgrad::is_validated_mgga_deriv(f)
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
    if !req.lambda.is_finite() || req.lambda < 0.0 {
        return unsupported(format!(
            "the split's lambda must be finite and >= 0 (got {})",
            req.lambda
        ));
    }
    use SplitDerivRoute as R;
    match req.route {
        R::Rhf | R::Uhf | R::Rohf => Ok(()),
        R::Rks | R::Uks | R::Roks => match req.functional {
            Some(f)
                if crate::dft::is_meta_gga_name(f) && !split_meta_gga_anchored(req.route, f) =>
            {
                unsupported(format!(
                    "{f}: the range-split derivatives are anchored for LDA, GGA, global-hybrid \
                     functionals and the pure meta-GGAs SCAN / r2SCAN / TPSS; a hybrid or other \
                     meta-GGA with a split has no anchor"
                ))
            }
            _ => Ok(()),
        },
    }
}

/// The library entries' form of [`check_range_split_deriv`]: the same refusal
/// (same rule, same message) for a derivative entry that is handed a build,
/// so a direct library caller cannot reach a split derivative the front ends
/// refuse. `split` is the build's `range_split` (`None` = unsplit or dense:
/// passes); `functional` is the entry's own.
pub(crate) fn check_library_split(
    route: SplitDerivRoute,
    functional: &str,
    split: Option<RangeSplit>,
    gamma_point: bool,
) -> Result<(), FerricError> {
    let Some(split) = split else {
        return Ok(());
    };
    check_range_split_deriv(
        &SplitDerivRequest {
            route,
            functional: Some(functional),
            lambda: split.lambda,
            gamma_point,
        },
        &[Deriv::Force, Deriv::Stress],
    )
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
            assert!(check_range_split_deriv(&req(r, Some("SCAN0"), 9.0, true), &[]).is_ok());
        }
    }

    #[test]
    fn every_route_and_anchored_functional_passes_for_both_derivatives() {
        use SplitDerivRoute as R;
        for r in [R::Rhf, R::Uhf, R::Rohf, R::Rks, R::Uks, R::Roks] {
            for f in [
                None,
                Some("LDA"),
                Some("PBE"),
                Some("pbe0"),
                Some("B3LYP"),
                Some("SCAN"),
                Some("r2SCAN"),
                Some("TPSS"),
            ] {
                for gamma in [true, false] {
                    for lambda in [1.0, 2.0, 5.0] {
                        for d in BOTH {
                            check_range_split_deriv(&req(r, f, lambda, gamma), &[d])
                                .unwrap_or_else(|e| panic!("{r:?} {f:?} gamma={gamma}: {e}"));
                        }
                    }
                }
            }
        }
    }

    /// SCAN0 / TPSSh with a split are anchored closed shell only: the open-shell
    /// routes name themselves in the refusal.
    #[test]
    fn the_hybrid_meta_ggas_with_a_split_are_anchored_for_rks_only() {
        use SplitDerivRoute as R;
        for f in ["SCAN0", "TPSSh"] {
            for gamma in [true, false] {
                check_range_split_deriv(&req(R::Rks, Some(f), 1.0, gamma), &BOTH)
                    .unwrap_or_else(|e| panic!("{f} gamma={gamma}: {e}"));
                for (r, needle) in [(R::Uks, "UKS"), (R::Roks, "ROKS")] {
                    let e = check_range_split_deriv(&req(r, Some(f), 1.0, gamma), &BOTH)
                        .expect_err("open shell")
                        .to_string();
                    assert!(e.contains(needle) && e.contains("meta-GGA"), "{f}: {e}");
                }
            }
        }
    }

    #[test]
    fn a_hybrid_or_unvalidated_meta_gga_with_a_split_is_refused_with_its_route_named() {
        use SplitDerivRoute as R;
        for (r, gamma, needle) in [
            (R::Rks, true, "Gamma-point RKS"),
            (R::Uks, false, "k-point UKS"),
            (R::Roks, false, "k-point ROKS"),
        ] {
            for f in ["M06-2X", "r2SCAN0", "HYB_MGGA_XC_LC_TMLYP", "MGGA_X_TPSS"] {
                let e = check_range_split_deriv(&req(r, Some(f), 1.0, gamma), &BOTH)
                    .expect_err("must refuse")
                    .to_string();
                assert!(
                    e.contains(needle) && e.contains("meta-GGA"),
                    "{r:?} {f}: {e}"
                );
            }
        }
    }

    #[test]
    fn the_library_form_refuses_a_split_hybrid_meta_gga_and_passes_the_rest() {
        use SplitDerivRoute as R;
        let split = Some(RangeSplit::new(2.0));
        for f in ["M06-2X", "r2SCAN0"] {
            let e = check_library_split(R::Rks, f, split, false)
                .expect_err("a split meta-GGA has no anchor")
                .to_string();
            assert!(
                e.contains("k-point RKS") && e.contains("meta-GGA"),
                "{f}: {e}"
            );
        }
        // No split (or a non-meta functional) is not this gate's business.
        assert!(check_library_split(R::Roks, "SCAN0", None, true).is_ok());
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            assert!(check_library_split(R::Roks, f, split, true).is_ok(), "{f}");
        }
        assert!(check_library_split(R::Uks, "PBE0", split, false).is_ok());
    }

    #[test]
    fn a_split_above_one_is_not_a_rule_but_a_bad_lambda_is_refused() {
        let ok = check_range_split_deriv(
            &req(SplitDerivRoute::Rhf, None, 1.5, false),
            &[Deriv::Force],
        );
        assert!(ok.is_ok(), "{ok:?}");
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let e = check_range_split_deriv(
                &req(SplitDerivRoute::Rhf, None, bad, false),
                &[Deriv::Force],
            )
            .expect_err("bad lambda")
            .to_string();
            assert!(e.contains("finite and >= 0"), "{e}");
        }
    }
}
