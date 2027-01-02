//! [`Certificate`]s of the coupled-cluster results (`ccsd`, `ccd`,
//! `ccsd(t)`, `linlccd`): capability and grade from
//! `ferric_core::certificate::METHOD_KIND_GRADES`, folded with the SCF
//! reference ([`Certificate::for_post_scf`]), plus the settings of the run.
//! The build stamp comes from the reference.

use ferric_core::certificate::{with_anchor_in_scope, Certificate};
use ferric_mp2::certificate::{with_amplitude_threshold, with_direct_maps};
use ferric_mp2::lmp2_direct::DirectConfig;

use crate::ccsd_closed_shell::LadderRoute;
use crate::double_hybrid::DoubleHybridConfig;
use crate::linlccd::LadderVariant;
use crate::{CcConfig, CcResult};

/// Whether the run is what `validation_cc.rs` runs: `ccsd` on RHF with every
/// electron correlated.
fn in_ccsd_anchor_scope(kind: &str, reference: &Certificate, cfg: &CcConfig) -> bool {
    kind == "ccsd" && reference.capability == "rhf" && cfg.frozen_core == 0
}

/// CCSD / CCD / CCSD(T) (`kind`) run with `cfg`. `r` names the VVVV ladder
/// route the spin-adapted solver took (the spin-orbital solvers record none).
/// `ccsd` on an RHF `reference` with every electron correlated carries the
/// CCSD energy anchor: `validation_cc.rs` runs both drivers and both ladder
/// routes there (its frozen-core run is one system, which a certificate
/// cannot tell apart). `ccd` and `ccsd(t)` carry none.
pub fn cc_certificate(
    kind: &str,
    reference: &Certificate,
    aux: &str,
    cfg: &CcConfig,
    r: &CcResult,
) -> Certificate {
    let c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_frozen_core(cfg.frozen_core);
    let c = with_anchor_in_scope(c, "CCSD", in_ccsd_anchor_scope(kind, reference, cfg));
    match r.ladder_route {
        Some(LadderRoute::Ri { block }) => c.with_approximation(
            "ri-ladder",
            format!("integral-direct VVVV ladder, block {block}"),
        ),
        Some(LadderRoute::Dense) | None => c,
    }
}

/// The amplitude-threshold local method `kind` (`ccd`, `lccsd`) on `reference` at threshold `eps` with the
/// kept fraction `keep`. The canonical energy anchor does not cover a
/// truncated run, so none is attached. `direct` is the maps of the
/// integral-direct route ([`with_direct_maps`]), `None` in core.
pub fn local_cc_certificate(
    kind: &str,
    (reference, aux): (&Certificate, &str),
    frozen_core: usize,
    (eps, keep): (f64, f64),
    direct: Option<&DirectConfig>,
) -> Certificate {
    let c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_frozen_core(frozen_core);
    let c = with_amplitude_threshold(c, eps, keep);
    match direct {
        Some(d) => with_direct_maps(c, d),
        None => c,
    }
}

/// [`cc_certificate`] for a run whose virtual space was truncated to frozen
/// natural orbitals (`fno`): the energy anchor does not cover it, so none is
/// attached, and the truncation is listed as an approximation with what it kept
/// and the ΔMP2 it added back. `None` is exactly [`cc_certificate`].
pub fn cc_certificate_fno(
    kind: &str,
    reference: &Certificate,
    aux: &str,
    cfg: &CcConfig,
    r: &CcResult,
    fno: Option<&crate::fno::FnoResult>,
) -> Certificate {
    let Some(f) = fno else {
        return cc_certificate(kind, reference, aux, cfg, r);
    };
    let c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_frozen_core(cfg.frozen_core);
    let c = match r.ladder_route {
        Some(LadderRoute::Ri { block }) => c.with_approximation(
            "ri-ladder",
            format!("integral-direct VVVV ladder, block {block}"),
        ),
        Some(LadderRoute::Dense) | None => c,
    };
    c.with_approximation(
        "fno",
        format!(
            "{} of {} virtuals kept ({:.4}% of the virtual occupation); DeltaMP2 {:.3e} Hartree added",
            f.nv_kept,
            f.nv_full,
            100.0 * f.retained_fraction,
            f.delta_mp2
        ),
    )
}

/// Spin-blocked UCCSD / UCCSD(T) (`kind` = `ccsd` or `ccsd(t)`) on a UHF
/// `reference`, run with `cfg`. The CCSD energy anchor covers the RHF route
/// only, so this certificate is outside it.
pub fn u_cc_certificate(
    kind: &str,
    reference: &Certificate,
    aux: &str,
    cfg: &CcConfig,
) -> Certificate {
    let c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_frozen_core(cfg.frozen_core);
    with_anchor_in_scope(c, "CCSD", false)
}

/// LinLCCD (`linlccd`) with `variant`; `aux` is the RI basis (`None` for
/// the exact-integral route, which fits nothing); `local` is
/// `(eps, keep_fraction)` under `[local]`, `None` for the canonical method;
/// `direct` is the maps of the integral-direct route ([`with_direct_maps`]),
/// `None` in core. A local PCG that did not converge is a warning (the run still reports
/// its energy).
pub fn linlccd_certificate(
    reference: &Certificate,
    aux: Option<&str>,
    frozen_core: usize,
    variant: LadderVariant,
    local: Option<(f64, f64)>,
    direct: Option<&DirectConfig>,
    cg_converged: bool,
) -> Certificate {
    let c = Certificate::for_post_scf("linlccd", reference);
    let mut c = match aux {
        Some(aux) => c.with_ri(aux),
        None => c,
    }
    .with_frozen_core(frozen_core)
    .with_approximation("variant", variant.as_str());
    if let Some((eps, keep)) = local {
        c = with_amplitude_threshold(c, eps, keep);
    }
    if let Some(d) = direct {
        c = with_direct_maps(c, d);
    }
    if !cg_converged {
        c.push_warning("local LinLCCD PCG did not converge");
    }
    c
}

/// ωB97X-L-V (`wb97x-l-v`) run with `cfg`: λ-scaled short-range LinLCCD on
/// the functional's own Kohn-Sham `reference`. The long-range correlation is
/// VV10 inside the functional, so the amplitudes see only erfc(ωr)/r.
pub fn wb97x_l_v_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &DoubleHybridConfig,
) -> Certificate {
    Certificate::for_post_scf("wb97x-l-v", reference)
        .with_ri(aux)
        .with_frozen_core(cfg.cc.frozen_core)
        .with_approximation(
            "double-hybrid",
            format!(
                "lambda = {}, omega = {} Bohr^-1, erfc-attenuated LinLCCD",
                cfg.lambda, cfg.omega
            ),
        )
        .with_approximation("variant", cfg.variant.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::certificate::Grade;
    use ndarray::Array4;

    fn cc(route: Option<LadderRoute>) -> CcResult {
        CcResult {
            correlation_energy: -0.2,
            t1: None,
            t2: Array4::zeros((0, 0, 0, 0)),
            ladder_route: route,
        }
    }

    #[test]
    fn cc_kinds_carry_their_table_grades() {
        let rhf = Certificate::for_method_kind("rhf");
        let cfg = CcConfig {
            frozen_core: 1,
            ..Default::default()
        };
        for (kind, g) in [
            ("ccsd", Grade::Proven),
            ("ccd", Grade::ProvenNarrow),
            ("ccsd(t)", Grade::ProvenNarrow),
        ] {
            let c = cc_certificate(kind, &rhf, "cc-pvdz-ri", &cfg, &cc(None));
            assert_eq!(c.capability, kind);
            assert_eq!(c.grade, g, "{kind}");
            let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
            assert_eq!(names, ["ri", "frozen-core"]);
        }
        let ri = cc_certificate(
            "ccsd",
            &rhf,
            "a",
            &CcConfig::default(),
            &cc(Some(LadderRoute::Ri { block: 8 })),
        );
        assert_eq!(
            ri.approximations[1].detail,
            "integral-direct VVVV ladder, block 8"
        );
    }

    /// Only `ccsd`, on RHF, all-electron, carries the anchor.
    #[test]
    fn ccsd_anchor_is_attached_inside_the_evidence_scope_only() {
        let rhf = Certificate::for_method_kind("rhf");
        let run = |kind: &str, reference: &Certificate, frozen_core: usize| {
            let cfg = CcConfig {
                frozen_core,
                ..Default::default()
            };
            cc_certificate(kind, reference, "cc-pvdz-ri", &cfg, &cc(None))
        };
        let inside = run("ccsd", &rhf, 0);
        let m = inside.measured_error.as_ref().expect("anchor attached");
        assert_eq!(
            *m,
            ferric_core::certificate::energy_anchor("CCSD")
                .unwrap()
                .measured_error()
        );
        assert_eq!(m.evidence, "crates/ferric-cc/tests/validation_cc.rs");
        let outside = [
            ("frozen core", run("ccsd", &rhf, 1)),
            ("ccd", run("ccd", &rhf, 0)),
            ("ccsd(t)", run("ccsd(t)", &rhf, 0)),
            (
                "uhf reference",
                run("ccsd", &Certificate::for_method_kind("uhf"), 0),
            ),
            (
                "ks reference",
                run("ccsd", &Certificate::for_method_kind("ksdft"), 0),
            ),
        ];
        for (what, c) in outside {
            assert!(c.measured_error.is_none(), "{what}: anchor attached");
        }
    }

    /// Only the direct maps that truncate and screen nothing keep the grade
    /// of an ε = 0 run.
    #[test]
    fn local_ccd_direct_maps_are_recorded_and_capped() {
        let rhf = Certificate::for_method_kind("rhf");
        let run =
            |d: Option<&DirectConfig>| local_cc_certificate("ccd", (&rhf, "a"), 0, (0.0, 1.0), d);
        assert_eq!(run(None).grade, Grade::ProvenNarrow);
        // the exactness-anchor configuration, with a global fit domain
        let anchor = DirectConfig {
            aux_radius_bohr: 1e6,
            ..Default::default()
        };
        let c = run(Some(&anchor));
        assert_eq!(c.grade, Grade::ProvenNarrow);
        assert_eq!(c.approximations.last().unwrap().name, "integral-direct");
        let c = run(Some(&DirectConfig::production()));
        assert_eq!(c.grade, Grade::Ungraded);
        let detail = &c.approximations.last().unwrap().detail;
        assert!(
            detail.contains("aux_radius = 10") && detail.contains("virt_radius = 20"),
            "{detail}"
        );
    }

    /// The direct dRPA and LinLCCD certificates follow the local CCD rule.
    #[test]
    fn local_linlccd_and_drpa_direct_maps_are_recorded_and_capped() {
        let rhf = Certificate::for_method_kind("rhf");
        let op = ferric_integrals::operator::Operator::coulomb();
        let (v, local) = (LadderVariant::Hh, Some((0.0, 1.0)));
        let both = |d: Option<&DirectConfig>| {
            [
                linlccd_certificate(&rhf, Some("a"), 0, v, local, d, true),
                ferric_mp2::certificate::drpa_certificate(
                    &rhf, "a", 0, &op, local, d, true, 9, 1e-9,
                ),
            ]
        };
        let anchor = DirectConfig {
            aux_radius_bohr: 1e6,
            ..Default::default()
        };
        let runs = [
            both(None),
            both(Some(&anchor)),
            both(Some(&DirectConfig::production())),
        ];
        for ((in_core, exact), screened) in runs[0].iter().zip(&runs[1]).zip(&runs[2]) {
            assert_eq!(in_core.grade, Grade::ProvenNarrow);
            assert_eq!(exact.grade, Grade::ProvenNarrow);
            assert_eq!(exact.approximations.last().unwrap().name, "integral-direct");
            assert_eq!(screened.grade, Grade::Ungraded);
            let detail = &screened.approximations.last().unwrap().detail;
            assert!(detail.contains("virt_radius = 20"), "{detail}");
        }
    }

    #[test]
    fn linlccd_exact_and_local() {
        let rhf = Certificate::for_method_kind("rhf");
        let v = LadderVariant::Hh;
        let exact = linlccd_certificate(&rhf, Some("a"), 0, v, None, None, true);
        assert_eq!(exact.grade, Grade::ProvenNarrow);
        assert_eq!(exact.approximations[1].detail, v.as_str());
        let local = linlccd_certificate(&rhf, Some("a"), 0, v, Some((1e-5, 0.5)), None, false);
        assert_eq!(local.grade, Grade::Ungraded);
        assert_eq!(local.warnings.len(), 2, "{:?}", local.warnings);
        assert!(local.warnings[1].contains("PCG did not converge"));
    }

    #[test]
    fn wb97x_l_v_is_proven_narrow_with_lambda_and_omega() {
        let ks = Certificate::for_method_kind("ksdft");
        let cfg = DoubleHybridConfig {
            lambda: 0.5,
            omega: 0.2,
            ..Default::default()
        };
        let c = wb97x_l_v_certificate(&ks, "cc-pvdz-ri", &cfg);
        assert_eq!(c.capability, "wb97x-l-v");
        assert_eq!(c.grade, Grade::ProvenNarrow);
        let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["ri", "double-hybrid", "variant"]);
        assert!(c.approximations[1]
            .detail
            .starts_with("lambda = 0.5, omega = 0.2 Bohr^-1"));
        let bad = ks.cap_grade(Grade::Ungraded, "SCF did not converge");
        assert_eq!(
            wb97x_l_v_certificate(&bad, "a", &cfg).grade,
            Grade::Ungraded
        );
    }
}
