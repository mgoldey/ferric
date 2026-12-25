//! Certificates of the CASSCF and SC-NEVPT2 results, shared by the CLI kinds
//! `casscf` / `nevpt2` and the Python `run_casscf` / `run_nevpt2`.
//!
//! The grade is the kind's row of
//! [`METHOD_KIND_GRADES`](ferric_core::certificate::METHOD_KIND_GRADES). An
//! unconverged CASSCF is capped to not graded and warns; SC-NEVPT2 on a
//! CAS-CI reference is capped to not graded (its PySCF comparison runs on a
//! CASSCF reference only). The active space is recorded as an
//! approximation. The caller stamps the build.
//!
//! The second-order check ([`CasScfConfig::stability`]) is evidence about
//! the result, not a setting: its lowest CI-relaxed orbital Hessian
//! eigenvalue is recorded as the `stability` route, and a converged point
//! whose verdict is UNSTABLE (a saddle: `λ_min` below minus the noise floor)
//! is capped to not graded with a warning and leaves the anchor scope, as an
//! unconverged run does. The anchors are minima (`casscf_vs_pyscf.rs`
//! asserts `λ_min > 0` on each), so a saddle is outside what they measure.
//! A MARGINAL or INDETERMINATE verdict warns and keeps the grade: it proves
//! neither a minimum nor a saddle. With `stability = "off"` nothing is
//! recorded. SC-NEVPT2 on a saddle CASSCF reference is capped the same way.
//!
//! The RI route ([`CasScfIntegrals::Ri`]) is a different Hamiltonian: it
//! records the `ri` approximation with its auxiliary basis, is outside the
//! scope of both exact-integral anchors (`casscf_vs_pyscf.rs`, `nevpt2.rs`
//! run the exact integrals), and is capped to Proven (narrow): its evidence is
//! `crates/ferric-ci/tests/casscf_ri.rs`, the RI route against the dense route
//! fed its reconstructed block and against PySCF `density_fit()` CASSCF and
//! NEVPT2 on three systems at 6-31G with def2-universal-jkfit.

use crate::casscf::{CasScfIntegrals, CasScfStability};
use crate::driver::Nevpt2On;
use crate::{CasScfConfig, CasScfResult};
use ferric_core::certificate::{with_anchor_in_scope, Certificate, Grade};
use ferric_scf::stability::StabilityVerdict;

/// `CAS(n_el, n_act)` with the sector and the core count.
fn active_space_detail(cas: &CasScfConfig) -> String {
    let (na, nb) = cas.n_elec_active;
    format!(
        "CAS({}, {}): {na} alpha and {nb} beta electrons in {} orbitals above {} core",
        na + nb,
        cas.n_active,
        cas.n_active,
        cas.n_core
    )
}

/// The warning of an unconverged CASSCF run, naming the TOML keys.
pub fn casscf_unconverged_warning(r: &CasScfResult, cas: &CasScfConfig) -> String {
    casscf_unconverged_warning_prefixed(r, cas, "")
}

/// The warning of an unconverged CASSCF run with every tolerance named by
/// `prefix` + its config key: the Python entry points pass `"casscf_"` so the
/// text names the keyword the caller wrote (`casscf_grad_tol`), not the
/// library field.
pub fn casscf_unconverged_warning_prefixed(
    r: &CasScfResult,
    cas: &CasScfConfig,
    prefix: &str,
) -> String {
    let text = format!(
        "CASSCF did not converge in {} macro iterations (|g| = {:.2e}, {prefix}grad_tol {:e}, \
         {prefix}energy_tol {:e})",
        r.iterations, r.grad_norm, cas.grad_tol, cas.energy_tol
    );
    with_root_changes(text, r)
}

/// `text`, followed by the changes of the CI state if there were any.
fn with_root_changes(text: String, r: &CasScfResult) -> String {
    match root_changes_detail(r) {
        Some(changes) => format!("{text}; {changes}"),
        None => text,
    }
}

/// How often the run changed its CI state, `None` for never.
fn root_changes_detail(r: &CasScfResult) -> Option<String> {
    (r.root_changes > 0).then(|| {
        format!(
            "the CI state changed {} time(s) on the way to the lowest root",
            r.root_changes
        )
    })
}

/// Whether `cas` is what the energy anchors' evidence runs: a gradient and
/// energy tolerance no looser than the default the evidence runs (a looser one
/// leaves a larger orbital error than the anchor records). The evidence
/// canonicalizes, and `canonicalize` is not part of the scope because
/// canonicalization leaves the energy unchanged
/// (`crates/ferric-ci/tests/casscf_canonical.rs` asserts it on three of the
/// four anchor systems).
fn in_casscf_anchor_scope(cas: &CasScfConfig) -> bool {
    in_casscf_tolerances(cas) && cas.integrals.aux().is_none()
}

/// The reason an RI run is capped to Proven (narrow).
pub const RI_GRADE_REASON: &str = "the RI route is compared against PySCF density_fit() on three \
     systems at 6-31G/def2-universal-jkfit (crates/ferric-ci/tests/casscf_ri.rs), not the \
     exact-integral anchor";

/// `c` with the RI record of `integrals`: the `ri` approximation and the
/// Proven (narrow) cap ([`RI_GRADE_REASON`]); unchanged on the exact routes.
fn with_ri_record(c: Certificate, integrals: CasScfIntegrals) -> Certificate {
    match integrals.aux() {
        Some(aux) => c
            .with_ri(aux)
            .cap_grade(Grade::ProvenNarrow, RI_GRADE_REASON),
        None => c,
    }
}

/// The reason a saddle is capped.
pub const SADDLE_GRADE_REASON: &str = "the converged CASSCF point is a saddle (negative \
     CI-relaxed orbital Hessian eigenvalue); the anchors are minima";

/// Whether the check proved the point a saddle.
fn is_saddle(st: Option<&CasScfStability>) -> bool {
    st.is_some_and(|s| s.verdict() == StabilityVerdict::Unstable)
}

/// `c` with the `stability` record of `st` (module documentation); `what`
/// names the point ("CASSCF" or "SC-NEVPT2 reference").
fn with_stability_record(c: Certificate, st: Option<&CasScfStability>, what: &str) -> Certificate {
    let Some(s) = st else { return c };
    let c = c.with_route("stability", s.summary());
    match s.verdict() {
        StabilityVerdict::Stable => c,
        StabilityVerdict::Unstable => c
            .warn(format!("{what} point is a saddle: {}", s.summary()))
            .cap_grade(Grade::Ungraded, SADDLE_GRADE_REASON),
        StabilityVerdict::Marginal | StabilityVerdict::Indeterminate => {
            c.warn(format!("{what} second-order check: {}", s.summary()))
        }
    }
}

/// Whether `cas` converges the orbitals as tightly as the evidence runs. The
/// SC-NEVPT2 anchor needs only this: the driver canonicalizes the core and
/// virtual orbitals itself and the energy does not depend on the gauge of the
/// active orbitals.
fn in_casscf_tolerances(cas: &CasScfConfig) -> bool {
    let d = CasScfConfig::default();
    cas.grad_tol <= d.grad_tol && cas.energy_tol <= d.energy_tol
}

/// The certificate of `method.kind = "casscf"` for result `r` of config
/// `cas`. A converged run in the scope of `casscf_vs_pyscf.rs` (see
/// `in_casscf_anchor_scope`) carries the CASSCF energy anchor.
pub fn casscf_certificate(r: &CasScfResult, cas: &CasScfConfig) -> Certificate {
    casscf_certificate_prefixed(r, cas, "")
}

/// [`casscf_certificate`] whose warning names the tolerances with `prefix`
/// (see [`casscf_unconverged_warning_prefixed`]).
pub fn casscf_certificate_prefixed(
    r: &CasScfResult,
    cas: &CasScfConfig,
    prefix: &str,
) -> Certificate {
    let c = Certificate::for_method_kind("casscf")
        .with_approximation("active-space", active_space_detail(cas));
    let c = with_ri_record(c, r.integrals);
    let st = r.stability.as_ref();
    let c = with_anchor_in_scope(
        c,
        "CASSCF",
        r.converged && !is_saddle(st) && in_casscf_anchor_scope(cas) && r.integrals.aux().is_none(),
    );
    let c = with_stability_record(c, st, "CASSCF");
    let c = match root_changes_detail(r) {
        Some(changes) => c.with_route("ci-root", changes),
        None => c,
    };
    if r.converged {
        c
    } else {
        c.warn(casscf_unconverged_warning_prefixed(r, cas, prefix))
            .cap_grade(Grade::Ungraded, "the CASSCF did not converge")
    }
}

/// The certificate of `method.kind = "nevpt2"` on reference `on` with
/// config `cas` and the CASSCF reference's second-order check `stability`
/// (`None` on a CAS-CI reference or with `stability = "off"`). SC-NEVPT2 on
/// a CASSCF reference with a closed-shell active space converged to the
/// CASSCF evidence's tolerances, not proven a saddle, carries the SC-NEVPT2
/// anchor (`nevpt2.rs` compares class energies with PySCF on three singlets).
pub fn nevpt2_certificate(
    on: Nevpt2On,
    cas: &CasScfConfig,
    stability: Option<&CasScfStability>,
) -> Certificate {
    let c = Certificate::for_method_kind("nevpt2")
        .with_approximation("active-space", active_space_detail(cas))
        .with_approximation("reference", on.as_str());
    let c = with_ri_record(c, cas.integrals);
    let c = with_anchor_in_scope(
        c,
        "SC-NEVPT2",
        on == Nevpt2On::Casscf
            && cas.n_elec_active.0 == cas.n_elec_active.1
            && in_casscf_tolerances(cas)
            && cas.integrals.aux().is_none()
            && !is_saddle(stability),
    );
    let c = with_stability_record(c, stability, "SC-NEVPT2 reference");
    match on {
        Nevpt2On::Casscf => c,
        Nevpt2On::Casci => c.cap_grade(
            Grade::Ungraded,
            "SC-NEVPT2 on a CAS-CI reference is not compared against PySCF",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CasCiRdms;
    use ndarray::{Array2, Array4};

    fn cas() -> CasScfConfig {
        CasScfConfig {
            n_active: 6,
            n_elec_active: (5, 3),
            n_core: 4,
            ..Default::default()
        }
    }

    fn result(converged: bool) -> CasScfResult {
        CasScfResult {
            e_total: -149.6,
            e_core: -100.0,
            mo_coeff: Array2::zeros((1, 1)),
            mo_energy: None,
            ci_vector: vec![1.0],
            rdms: CasCiRdms {
                dm1: Array2::zeros((1, 1)),
                dm2: Array4::zeros((1, 1, 1, 1)),
            },
            n_determinants: 1,
            iterations: 300,
            grad_norm: 3.0e-5,
            converged,
            ci_residual_norm: 0.0,
            root_changes: 0,
            integrals: CasScfIntegrals::Dense,
            stability: None,
        }
    }

    fn checked(lambda: f64) -> CasScfStability {
        CasScfStability {
            lowest_eigenvalue: lambda,
            eigenvector: vec![1.0],
            residual: 1e-7,
            iterations: 5,
            products: 30,
            converged: true,
            lowest_confirmed: true,
            block_residuals: vec![1e-7, 1e-6],
            extension: None,
            ci_response_residual: 1e-11,
            noise_floor: crate::casscf_stability::STABILITY_NOISE_FLOOR,
            follow_steps: 0,
            energy_before_follow: None,
        }
    }

    #[test]
    fn a_saddle_is_capped_and_leaves_the_anchor_scope() {
        let stable = CasScfResult {
            stability: Some(checked(0.04)),
            ..result(true)
        };
        let c = casscf_certificate(&stable, &cas());
        assert_eq!(c.grade, Grade::Proven);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert!(c.measured_error.is_some());
        let rec = c.routes.iter().find(|a| a.name == "stability").unwrap();
        assert!(rec.detail.contains("STABLE"), "{}", rec.detail);
        let saddle = CasScfResult {
            stability: Some(checked(-0.01)),
            ..result(true)
        };
        let c = casscf_certificate(&saddle, &cas());
        assert_eq!(c.grade, Grade::Ungraded);
        assert!(c.measured_error.is_none(), "anchor on a saddle");
        assert!(c.warnings[0].starts_with("CASSCF point is a saddle"));
        assert!(c.warnings.iter().any(|w| w.contains(SADDLE_GRADE_REASON)));
        let marginal = CasScfResult {
            stability: Some(checked(1e-8)),
            ..result(true)
        };
        let c = casscf_certificate(&marginal, &cas());
        assert_eq!(c.grade, Grade::Proven);
        assert!(c.measured_error.is_some());
        assert_eq!(c.warnings.len(), 1);
        assert!(c.warnings[0].contains("MARGINAL"), "{:?}", c.warnings);
        // A positive value the block did not confirm is not called stable; a
        // negative one is a saddle whatever the block says.
        let unconfirmed = |lambda: f64| CasScfStability {
            lowest_confirmed: false,
            block_residuals: vec![1e-7, 3e-4],
            ..checked(lambda)
        };
        let c = casscf_certificate(
            &CasScfResult {
                stability: Some(unconfirmed(0.04)),
                ..result(true)
            },
            &cas(),
        );
        assert_eq!(c.warnings.len(), 1);
        for part in [
            "INDETERMINATE",
            "3.0e-4",
            "[cas] stability_max_iter",
            "casscf_stability_max_subspace",
        ] {
            assert!(c.warnings[0].contains(part), "{part}: {:?}", c.warnings);
        }
        assert_eq!(
            unconfirmed(-0.01).verdict(),
            StabilityVerdict::Unstable,
            "a negative eigenvalue proves the saddle"
        );
        let singlet = CasScfConfig {
            n_elec_active: (3, 3),
            ..cas()
        };
        let n = nevpt2_certificate(Nevpt2On::Casscf, &singlet, Some(&checked(-0.01)));
        assert_eq!(n.grade, Grade::Ungraded);
        assert!(n.measured_error.is_none());
        let n = nevpt2_certificate(Nevpt2On::Casscf, &singlet, Some(&checked(0.04)));
        assert_eq!(n.grade, Grade::Proven);
        assert!(n.measured_error.is_some());
    }

    #[test]
    fn a_converged_casscf_carries_the_kind_grade_and_the_active_space() {
        let c = casscf_certificate(&result(true), &cas());
        assert_eq!(c.capability, "casscf");
        assert_eq!(c.grade, Grade::Proven);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(c.approximations.len(), 1);
        assert_eq!(c.approximations[0].name, "active-space");
        assert_eq!(
            c.approximations[0].detail,
            "CAS(8, 6): 5 alpha and 3 beta electrons in 6 orbitals above 4 core"
        );
    }

    #[test]
    fn casscf_anchor_is_attached_inside_the_evidence_scope_only() {
        let canonical = CasScfConfig {
            canonicalize: true,
            ..cas()
        };
        let c = casscf_certificate(&result(true), &canonical);
        let m = c.measured_error.as_ref().expect("anchor attached");
        assert_eq!(
            *m,
            ferric_core::certificate::energy_anchor("CASSCF")
                .unwrap()
                .measured_error()
        );
        assert_eq!(m.evidence, "crates/ferric-ci/tests/casscf_vs_pyscf.rs");
        let plain = CasScfConfig {
            canonicalize: false,
            ..canonical
        };
        let c = casscf_certificate(&result(true), &plain);
        assert!(c.measured_error.is_some(), "not canonical: anchor missing");
        let d = CasScfConfig::default();
        let outside = [
            (
                "loose gradient",
                CasScfConfig {
                    grad_tol: d.grad_tol * 10.0,
                    ..canonical
                },
                true,
            ),
            (
                "loose energy",
                CasScfConfig {
                    energy_tol: d.energy_tol * 10.0,
                    ..canonical
                },
                true,
            ),
            ("unconverged", canonical, false),
        ];
        for (what, cfg, converged) in outside {
            let c = casscf_certificate(&result(converged), &cfg);
            assert!(c.measured_error.is_none(), "{what}: anchor attached");
        }
    }

    #[test]
    fn nevpt2_anchor_is_attached_inside_the_evidence_scope_only() {
        let singlet = CasScfConfig {
            n_elec_active: (3, 3),
            canonicalize: false,
            ..cas()
        };
        let c = nevpt2_certificate(Nevpt2On::Casscf, &singlet, None);
        let m = c.measured_error.as_ref().expect("anchor attached");
        assert_eq!(
            *m,
            ferric_core::certificate::energy_anchor("SC-NEVPT2")
                .unwrap()
                .measured_error()
        );
        assert_eq!(m.evidence, "crates/ferric-ci/tests/nevpt2.rs");
        let outside = [
            ("casci reference", Nevpt2On::Casci, singlet),
            (
                "open-shell active space",
                Nevpt2On::Casscf,
                CasScfConfig {
                    n_elec_active: (4, 2),
                    ..singlet
                },
            ),
            (
                "loose gradient",
                Nevpt2On::Casscf,
                CasScfConfig {
                    grad_tol: CasScfConfig::default().grad_tol * 10.0,
                    ..singlet
                },
            ),
        ];
        for (what, on, cfg) in outside {
            let c = nevpt2_certificate(on, &cfg, None);
            assert!(c.measured_error.is_none(), "{what}: anchor attached");
        }
    }

    #[test]
    fn the_ri_route_records_its_aux_basis_and_stays_outside_both_anchors() {
        let ri = CasScfIntegrals::Ri {
            aux: "def2-universal-jkfit",
        };
        let cfg = CasScfConfig {
            integrals: ri,
            ..cas()
        };
        let r = CasScfResult {
            integrals: ri,
            ..result(true)
        };
        let c = casscf_certificate(&r, &cfg);
        assert!(c.measured_error.is_none(), "exact-integral anchor on RI");
        assert_eq!(c.grade, Grade::ProvenNarrow);
        let ri_rec = c
            .approximations
            .iter()
            .find(|a| a.name == "ri")
            .expect("ri approximation");
        assert_eq!(ri_rec.detail, "aux def2-universal-jkfit");
        assert!(c.warnings.iter().any(|w| w.contains(RI_GRADE_REASON)));
        let singlet = CasScfConfig {
            n_elec_active: (3, 3),
            ..cfg
        };
        let n = nevpt2_certificate(Nevpt2On::Casscf, &singlet, None);
        assert!(n.measured_error.is_none(), "exact-integral anchor on RI");
        assert_eq!(n.grade, Grade::ProvenNarrow);
        assert!(n.approximations.iter().any(|a| a.name == "ri"));
    }

    /// MUTATION: not reading `root_changes` in either place: RED.
    #[test]
    fn a_change_of_the_lowest_root_is_recorded() {
        let changed = |converged| CasScfResult {
            root_changes: 2,
            ..result(converged)
        };
        let c = casscf_certificate(&changed(true), &cas());
        let rec = c.routes.iter().find(|a| a.name == "ci-root").unwrap();
        assert!(rec.detail.contains("changed 2 time"), "{}", rec.detail);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let c = casscf_certificate(&changed(false), &cas());
        assert!(c.warnings[0].contains("CI state changed 2"));
        let c = casscf_certificate(&result(true), &cas());
        assert!(c.routes.iter().all(|a| a.name != "ci-root"));
    }

    #[test]
    fn an_unconverged_casscf_is_capped_and_warns() {
        let c = casscf_certificate(&result(false), &cas());
        assert_eq!(c.grade, Grade::Ungraded);
        assert_eq!(
            c.warnings,
            vec![
                casscf_unconverged_warning(&result(false), &cas()),
                "grade capped from Proven to not graded: the CASSCF did not converge".to_string(),
            ]
        );
        assert!(c.warnings[0].starts_with("CASSCF did not converge in 300 macro iterations"));
    }

    #[test]
    fn nevpt2_is_graded_on_casscf_and_capped_on_casci() {
        let on_casscf = nevpt2_certificate(Nevpt2On::Casscf, &cas(), None);
        assert_eq!(on_casscf.capability, "nevpt2");
        assert_eq!(on_casscf.grade, Grade::Proven);
        let names: Vec<&str> = on_casscf
            .approximations
            .iter()
            .map(|a| a.name.as_str())
            .collect();
        assert_eq!(names, ["active-space", "reference"]);
        assert_eq!(on_casscf.approximations[1].detail, "casscf");
        let on_casci = nevpt2_certificate(Nevpt2On::Casci, &cas(), None);
        assert_eq!(on_casci.grade, Grade::Ungraded);
        assert_eq!(on_casci.approximations[1].detail, "casci");
    }
}
