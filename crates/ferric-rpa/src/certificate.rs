//! [`Certificate`]s of PDEP-RPA and range-separated MP2+RPA results:
//! capability and grade from `ferric_core::certificate::METHOD_KIND_GRADES`,
//! folded with the SCF reference ([`Certificate::for_post_scf`]), plus the
//! settings of the run. The build stamp comes from the reference.

use ferric_core::certificate::{with_anchor_in_scope, Certificate};
use ferric_scf::certificate::ri_correlation_certificate;

use crate::config::{
    Chi0Backend, Chi0Sparsity, Eigensolver, PdepRpaConfig, QuadratureConfig, QuadratureScheme,
};
use crate::rs_mp2_rpa::Attenuator;
use crate::{PdepRpaResult, RpaEnergyRoute, RsMp2RpaConfig};

/// The quadrature sizes `validation_rpa_gradient.rs` compares with PySCF's
/// `gw.rpa.RPA`: the 40-point grid and the matched 6-point control.
const EVIDENCE_N_POINTS: [usize; 2] = [6, 40];

/// Whether `cfg` on `reference` is what the PDEP-RPA anchor's evidence runs: an
/// RHF reference, all electrons correlated, every dielectric mode kept
/// (`trunc_thresh <= 0`, the one dense `eigh` of [`Eigensolver::Dense`]), the dense
/// χ₀, and a frequency grid of `in_evidence_grids`.
fn in_pdep_anchor_scope(reference: &Certificate, cfg: &PdepRpaConfig) -> bool {
    reference.capability == "rhf"
        && cfg.frozen_core == 0
        && cfg.trunc_thresh <= 0.0
        && cfg.eigensolver == Eigensolver::Dense
        && cfg.chi0_backend == Chi0Backend::Dense
        && cfg.chi0_sparsity == Chi0Sparsity::Dense
        && in_evidence_grids(&cfg.quadrature, &EVIDENCE_N_POINTS)
}

/// The frozen-core counts `validation_drpa_frequency.rs` compares with its
/// numpy references.
const LOG_DET_EVIDENCE_FROZEN_CORE: [usize; 4] = [0, 1, 4, 8];

/// Whether `cfg` on `reference` is what the RPA anchor's evidence
/// (`validation_drpa_frequency.rs`) runs on the log-determinant route: an RHF
/// reference, the dense χ₀, the default elliptic grid, and one of its
/// frozen-core counts.
fn in_log_det_anchor_scope(reference: &Certificate, cfg: &PdepRpaConfig) -> bool {
    reference.capability == "rhf"
        && LOG_DET_EVIDENCE_FROZEN_CORE.contains(&cfg.frozen_core)
        && cfg.chi0_backend == Chi0Backend::Dense
        && cfg.quadrature == QuadratureConfig::elliptic_default()
}

/// The energy anchor of the route `r` took, attached inside the scope of that
/// route's own evidence.
fn with_route_anchor(
    c: Certificate,
    reference: &Certificate,
    cfg: &PdepRpaConfig,
    r: &PdepRpaResult,
) -> Certificate {
    let in_scope = match r.route {
        RpaEnergyRoute::StaticEigenbasis => in_pdep_anchor_scope(reference, cfg),
        RpaEnergyRoute::AuxBasisLogDet => in_log_det_anchor_scope(reference, cfg),
    };
    with_anchor_in_scope(c, rpa_anchor_name(rpa_kind_of(r)), in_scope)
}

/// The frequency grids the evidence tests compare with PySCF's
/// Gauss-Legendre ones: the same grid (u₀ = 0.5, one of `n_points`), and the
/// default elliptic rule against the 40-point reference.
fn in_evidence_grids(q: &QuadratureConfig, n_points: &[usize]) -> bool {
    *q == QuadratureConfig::elliptic_default()
        || (q.scheme == QuadratureScheme::GaussLegendre
            && q.u0 == 0.5
            && n_points.contains(&q.n_points))
}

/// The `method.kind` a direct-RPA run is reported as: `pdep-rpa` when it
/// solved for the eigenmodes of the static dielectric matrix, `rpa` when it
/// did not (the log-determinant route, which keeps the whole response).
pub fn rpa_kind_of(r: &PdepRpaResult) -> &'static str {
    match r.route {
        RpaEnergyRoute::StaticEigenbasis => "pdep-rpa",
        RpaEnergyRoute::AuxBasisLogDet => "rpa",
    }
}

/// The energy anchor of `kind` (`rpa` or `pdep-rpa`), by name. Each rests on
/// the evidence of its own route; the anchor a certificate carries is the one
/// of the route the run took, `rpa_anchor_name(rpa_kind_of(r))`.
pub fn rpa_anchor_name(kind: &str) -> &'static str {
    if kind == "pdep-rpa" {
        "PDEP-RPA"
    } else {
        "RPA"
    }
}

/// [`rpa_certificate`] under the kind of the route `r` took ([`rpa_kind_of`]).
pub fn pdep_rpa_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &PdepRpaConfig,
    r: &PdepRpaResult,
) -> Certificate {
    rpa_certificate(rpa_kind_of(r), reference, aux, cfg, r)
}

/// Direct RPA (`kind` is `rpa` or `pdep-rpa`) run with `cfg`. The energy
/// anchor is that of the route `r` took, attached inside the scope of its
/// evidence (`with_route_anchor`).
pub fn rpa_certificate(
    kind: &str,
    reference: &Certificate,
    aux: &str,
    cfg: &PdepRpaConfig,
    r: &PdepRpaResult,
) -> Certificate {
    let mut c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_frozen_core(cfg.frozen_core)
        .with_approximation("frequency-quadrature", cfg.quadrature.label());
    c = with_route_anchor(c, reference, cfg, r).with_route("rpa-energy", r.route.describe());
    c = with_denominator(c, cfg);
    // The aux-basis route runs only when every mode is kept, so nothing is
    // truncated there whatever the threshold says.
    let truncates = cfg.trunc_thresh > 0.0 && r.route == RpaEnergyRoute::StaticEigenbasis;
    if truncates {
        c = c.with_approximation(
            "pdep-truncation",
            format!(
                "eigenpotentials below {:e} dropped, {} of {} kept",
                cfg.trunc_thresh,
                r.n_eigenpotentials,
                r.n_aux_modes()
            ),
        );
    }
    if !r.eigensolver_converged {
        c.push_warning(
            "PDEP eigensolver was confined to part of the auxiliary space: Ritz pairs of unknown \
             error",
        );
    }
    c
}

/// RPAx (`method.kind = "rpax"`, [`crate::run_rpax`]): the dense plasmon
/// formula over the two exchange-kernel channels of `r` (singlet and triplet,
/// or spin-conserving and spin-flip of an open shell), with nothing truncated. No energy anchor: the evidence is the identities and
/// the prototype comparison in `tests/rpa_exchange_variants.rs`.
pub fn rpax_certificate(
    reference: &Certificate,
    aux: &str,
    frozen_core: usize,
    op: &ferric_integrals::operator::Operator,
    r: &crate::RpaxResult,
) -> Certificate {
    let sum = if r.unrestricted {
        "1/2 [E_pl(spin-conserving) + E_pl(spin-flip)]"
    } else {
        "1/2 [E_pl(singlet) + 3 E_pl(triplet)]"
    };
    ri_correlation_certificate("rpax", reference, aux, frozen_core, op)
        .with_route("rpa-energy", format!("dense plasmon formula, {sum}"))
}

/// Exact dRPA (`method.kind = "drpa"` without `[local]`) on the frequency
/// route: [`crate::exact_drpa_config`] run through
/// [`crate::run_pdep_rpa_energy`], which names its route in `r`.
pub fn exact_drpa_certificate(
    reference: &Certificate,
    aux: &str,
    op: &ferric_integrals::operator::Operator,
    cfg: &PdepRpaConfig,
    r: &PdepRpaResult,
) -> Certificate {
    let fc = cfg.frozen_core;
    let c = ri_correlation_certificate("drpa", reference, aux, fc, op)
        .with_approximation("frequency-quadrature", cfg.quadrature.label())
        .with_route("rpa-energy", r.route.describe());
    with_denominator(c, cfg)
}

/// [`exact_drpa_certificate`] of a Coulomb run that keeps every mode, with the
/// energy anchor of the route `r` took (`with_route_anchor`).
pub fn full_rpa_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &PdepRpaConfig,
    r: &PdepRpaResult,
) -> Certificate {
    let op = ferric_integrals::operator::Operator::coulomb();
    let c = exact_drpa_certificate(reference, aux, &op, cfg, r);
    with_route_anchor(c, reference, cfg, r)
}

/// dRPA by the plasmon formula ([`crate::plasmon`]).
pub fn plasmon_certificate(reference: &Certificate, aux: &str, frozen_core: usize) -> Certificate {
    let op = ferric_integrals::operator::Operator::coulomb();
    ri_correlation_certificate("drpa", reference, aux, frozen_core, &op).with_route(
        "rpa-energy",
        "dense plasmon formula, 1/2 [sum Omega - tr A]",
    )
}

/// Full-range dRPA in imaginary time ([`crate::imaginary_time`]).
pub fn imaginary_time_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &PdepRpaConfig,
    setting: &crate::imaginary_time::ImaginaryTime,
    r: &crate::imaginary_time::ImaginaryTimeEnergy,
) -> Certificate {
    let op = ferric_integrals::operator::Operator::coulomb();
    let c = ri_correlation_certificate("drpa", reference, aux, cfg.frozen_core, &op)
        .with_approximation("frequency-quadrature", cfg.quadrature.label())
        .with_approximation("imaginary-time", r.counts.describe_grid())
        .with_route(
            "rpa-energy",
            "aux-basis log-det of the response function summed over imaginary times",
        );
    match setting.describe() {
        Some(windows) => c.with_approximation("local-rpa", windows),
        None => c,
    }
}

/// Record a Laplace energy denominator; the exact one is not an approximation.
fn with_denominator(c: Certificate, cfg: &PdepRpaConfig) -> Certificate {
    match cfg.chi0_backend {
        Chi0Backend::Dense => c,
        Chi0Backend::Laplace { n_quad } => c.with_approximation(
            "chi0-denominator",
            format!("{n_quad}-point Laplace quadrature at low frequencies, exact above them"),
        ),
    }
}

/// Whether `cfg` on `reference` is what the RS-MP2-RPA anchor's evidence
/// (`validation_rs_mp2_rpa_pyscf.rs`) runs: an RHF reference with exact J and
/// K (no approximation on the reference certificate), the erf/erfc split at
/// the default omega (0.420 Angstrom^-1), all electrons correlated, either
/// formulation in the full fitting set, and the dRPA settings of [`in_pdep_anchor_scope`] on the
/// grids that test runs (`in_evidence_grids`).
fn in_rs_mp2_rpa_anchor_scope(reference: &Certificate, cfg: &RsMp2RpaConfig) -> bool {
    let d = &cfg.drpa;
    reference.capability == "rhf"
        && reference.approximations.is_empty()
        && cfg.attenuator == Attenuator::Erf
        && cfg.omega == RsMp2RpaConfig::default().omega
        && cfg.frozen_core == 0
        && cfg.lr_aux_threshold.is_none()
        && d.trunc_thresh <= 0.0
        && d.eigensolver == Eigensolver::Dense
        && d.chi0_backend == Chi0Backend::Dense
        && d.chi0_sparsity == Chi0Sparsity::Dense
        && in_evidence_grids(&d.quadrature, &RS_EVIDENCE_N_POINTS)
}

/// The quadrature sizes `validation_rs_mp2_rpa_pyscf.rs` compares with
/// PySCF's `gw.rpa.RPA`.
const RS_EVIDENCE_N_POINTS: [usize; 2] = [20, 40];

/// Record the PDEP truncation of the dRPA rings; a threshold of 0 keeps every
/// mode. Runs whose rings have no modes to drop (terf, `lr_propagator`) refuse a
/// threshold above 0.
fn with_ring_truncation(c: Certificate, drpa: &PdepRpaConfig) -> Certificate {
    if drpa.trunc_thresh <= 0.0 {
        return c;
    }
    c.with_approximation(
        "pdep-truncation",
        format!("eigenpotentials below {:e} dropped", drpa.trunc_thresh),
    )
}

/// Range-separated MP2 + long-range RPA (`rs-mp2-rpa`) run with `cfg`. The
/// RS-MP2-RPA anchor is attached inside the scope of its evidence (see
/// `in_rs_mp2_rpa_anchor_scope`).
pub fn rs_mp2_rpa_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &RsMp2RpaConfig,
) -> Certificate {
    let split = match cfg.attenuator {
        Attenuator::Erf => format!("erf/erfc split, omega = {} Bohr^-1", cfg.omega),
        Attenuator::Terf => format!("terf/terfc split, r0 = {} Bohr", cfg.r0),
    };
    let c = Certificate::for_post_scf("rs-mp2-rpa", reference)
        .with_ri(aux)
        .with_frozen_core(cfg.frozen_core)
        .with_approximation(
            "range-separation",
            format!("{split}, {}", cfg.formulation.name()),
        )
        .with_approximation("frequency-quadrature", cfg.drpa.quadrature.label());
    let c = with_ring_truncation(c, &cfg.drpa);
    let c = match &cfg.lr_local_fit {
        Some(local) => c.with_approximation("local-long-range", local.describe()),
        None => c,
    };
    with_anchor_in_scope(c, "RS-MP2-RPA", in_rs_mp2_rpa_anchor_scope(reference, cfg))
}

/// Record the ε local approximation of `rs_mp2_rpa_local` on an RS-MP2-RPA
/// certificate: the threshold and the masked ranges, through the shared
/// [`ferric_mp2::certificate::with_local_masked_ranges`] (which also caps a
/// finite ε to [`ferric_core::certificate::Grade::Ungraded`]).
pub fn with_rs_mp2_rpa_local(c: Certificate, eps: f64) -> Certificate {
    ferric_mp2::certificate::with_local_masked_ranges(
        c,
        eps,
        "Coulomb, erf, erfc (MP2 and dRPA ring; RI fit unchanged)",
    )
}

/// Record the smaller fitting set of the long-range numbers and the local
/// approximation the result `r` was computed with, if any.
pub fn with_rs_mp2_rpa_result(c: Certificate, r: &crate::RsMp2RpaResult) -> Certificate {
    let c = with_long_range_numbers(c, r);
    match (&r.matched, r.local_eps) {
        (Some(m), _) => with_rs_mp2_rpa_matched(c, m),
        (None, Some(eps)) => with_rs_mp2_rpa_local(c, eps),
        (None, None) => c,
    }
}

/// Record the matched local second order of `rs_mp2_rpa_matched`: the cutoff,
/// the switch and what was kept. A finite cutoff is capped to
/// [`ferric_core::certificate::Grade::Ungraded`].
pub fn with_rs_mp2_rpa_matched(
    c: Certificate,
    m: &crate::rs_mp2_rpa_matched::MatchedStats,
) -> Certificate {
    let text = format!("matched subtraction, dRPA not masked: {m}");
    ferric_mp2::certificate::cap_finite_eps(c.with_approximation("local", text), m.local.eps)
}

/// The small fitting set of the long range and the times of its local response.
fn with_long_range_numbers(c: Certificate, r: &crate::RsMp2RpaResult) -> Certificate {
    let c = match &r.lr_aux {
        Some(s) => c.with_approximation("long-range-ri", s.to_string()),
        None => c,
    };
    match &r.lr.local_response {
        Some(counts) => c.with_approximation("imaginary-time", counts.describe_grid()),
        None => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::certificate::Grade;

    /// The dRPA beside a matched second order has no mask, but may have a PDEP
    /// truncation: the certificate lists it, and the matched entry does not deny it.
    #[test]
    fn a_matched_certificate_lists_the_pdep_truncation() {
        use crate::rs_mp2_rpa_matched::{MatchedLocal, MatchedStats};
        let stats = |eps| MatchedStats {
            local: MatchedLocal::new(eps),
            pairs: 1,
            pairs_total: 1,
            mean_domain: 2.0,
            n_vir: 2,
            kept_fraction: 1.0,
            iterations: [1, 1],
        };
        let cert = |eps, trunc_thresh| {
            let mut cfg = RsMp2RpaConfig::default();
            cfg.drpa.trunc_thresh = trunc_thresh;
            let c = rs_mp2_rpa_certificate(&Certificate::for_method_kind("rhf"), "a", &cfg);
            with_rs_mp2_rpa_matched(c, &stats(eps))
        };
        let truncation = |c: &Certificate| {
            let mut of = c.approximations.iter();
            of.find(|a| a.name == "pdep-truncation")
                .map(|a| a.detail.clone())
        };
        assert_eq!(
            truncation(&cert(1e-4, 1e-3)).as_deref(),
            Some("eigenpotentials below 1e-3 dropped")
        );
        assert_eq!(truncation(&cert(1e-4, 0.0)), None);
        let text = |eps| cert(eps, 1e-3).to_string();
        let finite = text(1e-4);
        assert!(finite.contains("dRPA not masked"), "{finite}");
        assert!(!finite.contains("not truncated"), "{finite}");
        // the switch is stated where it acts
        assert!(finite.contains("switch_ratio") && !text(0.0).contains("switch_ratio"));
    }

    fn result(converged: bool) -> PdepRpaResult {
        PdepRpaResult {
            e_rpa: -0.1,
            e_singles: None,
            // As the static route returns them: the kept modes only, out
            // of a 5-function dressed basis. (The denominator once read
            // `eigenvalues_static.len()`, which is the kept count: every
            // production run printed "n of n" whatever it dropped.)
            n_eigenpotentials: 3,
            eigenvalues_static: vec![0.0; 3],
            eigenpotentials: Default::default(),
            dressed_eigenvectors: ndarray::Array2::zeros((5, 3)),
            quad_freqs: vec![],
            quad_weights: vec![],
            eigenvalues_freq: Default::default(),
            inv_dielectric_freq: None,
            e_rpa_dft_diag: None,
            eigensolver_converged: converged,
            route: crate::RpaEnergyRoute::StaticEigenbasis,
        }
    }

    #[test]
    fn pdep_rpa_grade_settings_and_eigensolver_warning() {
        let rhf = Certificate::for_method_kind("rhf");
        let cfg = PdepRpaConfig {
            trunc_thresh: 1e-4,
            ..Default::default()
        };
        let c = pdep_rpa_certificate(&rhf, "cc-pvdz-ri", &cfg, &result(true));
        assert_eq!(c.capability, "pdep-rpa");
        assert_eq!(c.grade, Grade::Proven);
        let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["ri", "frequency-quadrature", "pdep-truncation"]);
        assert!(c.approximations[2].detail.ends_with("3 of 5 kept"));
        assert!(c.warnings.is_empty());
        let full = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let u = pdep_rpa_certificate(&rhf, "a", &full, &result(false));
        assert_eq!(u.approximations.len(), 2, "full rank: no truncation entry");
        assert_eq!(u.warnings.len(), 1);
        assert!(u.warnings[0].starts_with("PDEP eigensolver was confined"));
    }

    /// The certificate names the route, and the aux-basis route (which runs
    /// only when every mode is kept) carries no truncation entry whatever the
    /// threshold says.
    #[test]
    fn pdep_rpa_certificate_names_the_energy_route() {
        let rhf = Certificate::for_method_kind("rhf");
        let cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let route = |c: &Certificate| {
            let r: Vec<_> = c.routes.iter().filter(|r| r.name == "rpa-energy").collect();
            assert_eq!(r.len(), 1, "exactly one rpa-energy route line");
            r[0].detail.clone()
        };
        let eig = pdep_rpa_certificate(&rhf, "a", &cfg, &result(true));
        assert!(route(&eig).starts_with("static eigenbasis"));
        let aux = PdepRpaResult {
            route: RpaEnergyRoute::AuxBasisLogDet,
            ..result(true)
        };
        let c = pdep_rpa_certificate(&rhf, "a", &cfg, &aux);
        assert!(route(&c).starts_with("aux-basis log-det"));
        assert!(route(&c).contains("every mode kept"));
        let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["ri", "frequency-quadrature"]);
    }

    /// Each setting outside the evidence's drops the anchor on its own.
    #[test]
    fn pdep_rpa_anchor_is_attached_inside_the_evidence_scope_only() {
        let rhf = Certificate::for_method_kind("rhf");
        let base = || PdepRpaConfig {
            trunc_thresh: 0.0,
            quadrature: QuadratureConfig {
                n_points: 40,
                ..Default::default()
            },
            ..Default::default()
        };
        let cert = |reference: &Certificate, cfg: &PdepRpaConfig| {
            pdep_rpa_certificate(reference, "cc-pvdz-ri", cfg, &result(true))
        };
        let m = cert(&rhf, &base()).measured_error.expect("anchor attached");
        assert_eq!(
            m,
            ferric_core::certificate::energy_anchor("PDEP-RPA")
                .unwrap()
                .measured_error()
        );
        assert_eq!(
            m.evidence,
            "crates/ferric-rpa/tests/validation_rpa_gradient.rs"
        );
        assert!(cert(&rhf, &PdepRpaConfig::default())
            .measured_error
            .is_some());
        let mut coarse = base();
        coarse.quadrature.n_points = 6;
        assert!(cert(&rhf, &coarse).measured_error.is_some());
        let with = |f: &dyn Fn(&mut PdepRpaConfig)| {
            let mut c = base();
            f(&mut c);
            c
        };
        let outside = [
            ("frozen core", with(&|c| c.frozen_core = 1)),
            ("truncation", with(&|c| c.trunc_thresh = 1e-4)),
            ("n_points", with(&|c| c.quadrature.n_points = 20)),
            ("u0", with(&|c| c.quadrature.u0 = 0.7)),
            (
                "scheme",
                with(&|c| c.quadrature.scheme = QuadratureScheme::MiniMax),
            ),
            (
                "projected",
                with(&|c| c.eigensolver = Eigensolver::Projected),
            ),
            (
                "laplace chi0",
                with(&|c| c.chi0_backend = Chi0Backend::Laplace { n_quad: 7 }),
            ),
        ];
        for (what, cfg) in outside {
            assert!(
                cert(&rhf, &cfg).measured_error.is_none(),
                "{what}: anchor attached"
            );
        }
        let uhf = Certificate::for_method_kind("uhf");
        assert!(cert(&uhf, &base()).measured_error.is_none());
    }

    /// The log-determinant route cites its own evidence, and only inside it.
    #[test]
    fn log_det_route_cites_the_log_det_evidence() {
        let rhf = Certificate::for_method_kind("rhf");
        let aux = || PdepRpaResult {
            route: RpaEnergyRoute::AuxBasisLogDet,
            ..result(true)
        };
        let base = || crate::exact_drpa_config(0, None);
        let evidence = |reference: &Certificate, cfg: &PdepRpaConfig, r: &PdepRpaResult| {
            let full = full_rpa_certificate(reference, "cc-pvdz-ri", cfg, r).measured_error;
            let kind = rpa_certificate("rpa", reference, "cc-pvdz-ri", cfg, r).measured_error;
            assert_eq!(full, kind, "the two certificates cite the same evidence");
            full.map(|m| m.evidence)
        };
        let log_det = "crates/ferric-rpa/tests/validation_drpa_frequency.rs";
        for fc in LOG_DET_EVIDENCE_FROZEN_CORE {
            let cfg = crate::exact_drpa_config(fc, None);
            assert_eq!(evidence(&rhf, &cfg, &aux()).as_deref(), Some(log_det));
        }
        // The static route keeps the eigenmode evidence, whatever the kind.
        assert_eq!(
            evidence(&rhf, &base(), &result(true)).as_deref(),
            Some("crates/ferric-rpa/tests/validation_rpa_gradient.rs")
        );
        let with = |f: &dyn Fn(&mut PdepRpaConfig)| {
            let mut c = base();
            f(&mut c);
            c
        };
        let outside = [
            ("frozen core", with(&|c| c.frozen_core = 2)),
            ("n_points", with(&|c| c.quadrature.n_points = 40)),
            (
                "Gauss-Legendre grid",
                with(&|c| c.quadrature = QuadratureConfig::default()),
            ),
            (
                "laplace chi0",
                with(&|c| c.chi0_backend = Chi0Backend::Laplace { n_quad: 7 }),
            ),
        ];
        for (what, cfg) in outside {
            assert_eq!(evidence(&rhf, &cfg, &aux()), None, "{what}");
        }
        let uhf = Certificate::for_method_kind("uhf");
        assert_eq!(evidence(&uhf, &base(), &aux()), None, "uhf");
    }

    #[test]
    fn rs_mp2_rpa_is_proven_with_its_split() {
        let cfg = RsMp2RpaConfig {
            omega: 0.2,
            attenuator: Attenuator::Erf,
            r0: 3.0,
            terf_omega: None,
            frozen_core: 0,
            drpa: PdepRpaConfig::default(),
            formulation: crate::RsMp2RpaFormulation::LrRings,
            rings: crate::RingSelection::Needed,
            lr_aux_threshold: None,
            lr_local_fit: None,
        };
        let c = rs_mp2_rpa_certificate(&Certificate::for_method_kind("rhf"), "a", &cfg);
        assert_eq!(c.grade, Grade::Proven);
        assert_eq!(
            c.approximations[1].detail,
            "erf/erfc split, omega = 0.2 Bohr^-1, lr-rings"
        );
        assert!(
            c.measured_error.is_none(),
            "omega 0.2 is outside the evidence"
        );
    }

    /// Each setting outside the evidence's drops the anchor on its own.
    #[test]
    fn rs_mp2_rpa_anchor_is_attached_inside_the_evidence_scope_only() {
        let rhf = Certificate::for_method_kind("rhf");
        let base = || {
            let mut c = RsMp2RpaConfig::default();
            c.drpa.quadrature = QuadratureConfig::default();
            c
        };
        let cert = |reference: &Certificate, cfg: &RsMp2RpaConfig| {
            rs_mp2_rpa_certificate(reference, "cc-pvdz-ri", cfg)
        };
        let m = cert(&rhf, &base()).measured_error.expect("anchor attached");
        assert_eq!(
            m,
            ferric_core::certificate::energy_anchor("RS-MP2-RPA")
                .unwrap()
                .measured_error()
        );
        let with = |f: &dyn Fn(&mut RsMp2RpaConfig)| {
            let mut c = base();
            f(&mut c);
            c
        };
        let inside = [
            (
                "the default elliptic grid",
                with(&|c| c.drpa.quadrature = QuadratureConfig::elliptic_default()),
            ),
            (
                "mixed rings",
                with(&|c| c.formulation = crate::RsMp2RpaFormulation::MixedRings),
            ),
            ("40 points", with(&|c| c.drpa.quadrature.n_points = 40)),
        ];
        for (what, cfg) in inside {
            assert!(
                cert(&rhf, &cfg).measured_error.is_some(),
                "{what}: no anchor"
            );
        }
        let outside = [
            (
                "a smaller long-range set",
                with(&|c| c.lr_aux_threshold = Some(1e-2)),
            ),
            (
                "elliptic, 12 points",
                with(&|c| {
                    c.drpa.quadrature = QuadratureConfig {
                        n_points: 12,
                        ..QuadratureConfig::elliptic_default()
                    }
                }),
            ),
            ("omega", with(&|c| c.omega = 0.42)),
            ("terf", with(&|c| c.attenuator = Attenuator::Terf)),
            ("frozen core", with(&|c| c.frozen_core = 1)),
            ("truncation", with(&|c| c.drpa.trunc_thresh = 1e-4)),
            ("n_points", with(&|c| c.drpa.quadrature.n_points = 30)),
            ("u0", with(&|c| c.drpa.quadrature.u0 = 0.7)),
            (
                "scheme",
                with(&|c| c.drpa.quadrature.scheme = QuadratureScheme::MiniMax),
            ),
            (
                "projected",
                with(&|c| c.drpa.eigensolver = Eigensolver::Projected),
            ),
        ];
        for (what, cfg) in outside {
            assert!(
                cert(&rhf, &cfg).measured_error.is_none(),
                "{what}: anchor attached"
            );
        }
        let ri_jk = Certificate::for_method_kind("rhf").with_approximation("ri-k", "aux x");
        assert!(
            cert(&ri_jk, &base()).measured_error.is_none(),
            "RI-JK reference"
        );
        let uhf = Certificate::for_method_kind("uhf");
        assert!(cert(&uhf, &base()).measured_error.is_none());
    }
}
