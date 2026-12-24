//! [`Certificate`](ferric_core::certificate::Certificate)s of GW, BSE-TDA and RPAx static-polarizability results:
//! capability and grade from `ferric_core::certificate::METHOD_KIND_GRADES`,
//! folded with the SCF reference ([`Certificate::for_post_scf`](ferric_core::certificate::Certificate::for_post_scf)), plus the
//! settings and convergence state of the run.
//!
//! The `bse-tda` row of `site/src/reference/validation.md` grades agreement
//! with PySCF at matched settings (`n_quad = 100`, `trunc_thresh = 0`); a run
//! at other settings carries a warning naming its own. The `gw` row also
//! grades the measured error of the GW defaults against those settings, so a
//! `gw` run warns only outside that calibrated envelope: `trunc_thresh ≤ 1e-4`
//! on Gauss–Legendre with u₀ = 1 and `n_quad ≥ DEFAULT_N_QUAD`, or u₀ = 0.5
//! and `n_quad ≥ 40`. The build
//! stamp comes from the reference certificate.

use ferric_core::certificate::{Certificate, Grade};
use ferric_rpa::config::{PdepRpaConfig, QuadratureScheme};

use crate::bse::BseResult;
use crate::{GwConfig, GwMethod, GwResult, UGwResult};

/// The quadrature size of the matched-settings PySCF comparison.
pub const MATCHED_N_QUAD: usize = 100;

/// The largest PDEP truncation inside GW's calibrated envelope.
pub const CALIBRATED_TRUNC_THRESH: f64 = 1e-4;

/// The Gauss–Legendre maps of GW's calibrated envelope: (u₀, fewest points).
const CALIBRATED_GRIDS: [(f64, usize); 2] =
    [(crate::DEFAULT_QUAD_U0, crate::DEFAULT_N_QUAD), (0.5, 40)];

/// The settings envelope a screening certificate is graded on.
#[derive(Clone, Copy)]
enum Envelope {
    /// Only the matched PySCF settings (`bse-tda`).
    Matched,
    /// GW: Gauss–Legendre on one of `CALIBRATED_GRIDS`,
    /// `trunc_thresh ≤ CALIBRATED_TRUNC_THRESH`. Inside it the error
    /// against the matched settings is measured at ≤ 10 meV on HOMO/LUMO
    /// (`crate::default_quadrature`).
    GwCalibrated,
}

/// Approximations and the settings warning of the PDEP screening a GW-type
/// result is built on.
fn screening(c: Certificate, aux: &str, rpa: &PdepRpaConfig, env: Envelope) -> Certificate {
    let q = &crate::self_energy_quadrature(&rpa.quadrature);
    let mut c = c
        .with_ri(aux)
        .with_frozen_core(rpa.frozen_core)
        .with_approximation(
            "frequency-quadrature",
            format!("{:?}, {} points", q.scheme, q.n_points).to_lowercase(),
        );
    if rpa.trunc_thresh > 0.0 {
        c = c.with_approximation(
            "pdep-truncation",
            format!("eigenpotentials below {:e} dropped", rpa.trunc_thresh),
        );
    }
    match env {
        Envelope::Matched => {
            if q.n_points != MATCHED_N_QUAD || q.u0 != 0.5 || rpa.trunc_thresh != 0.0 {
                c.push_warning(format!(
                    "agreement with PySCF is recorded at n_quad = {MATCHED_N_QUAD}, \
                     u0 = 0.5, trunc_thresh = 0; this run uses n_quad = {}, u0 = {}, \
                     trunc_thresh = {:e}",
                    q.n_points, q.u0, rpa.trunc_thresh
                ));
            }
        }
        Envelope::GwCalibrated => {
            let inside = q.scheme == QuadratureScheme::GaussLegendre
                && CALIBRATED_GRIDS
                    .iter()
                    .any(|&(u0, n)| q.u0 == u0 && q.n_points >= n)
                && rpa.trunc_thresh <= CALIBRATED_TRUNC_THRESH;
            if !inside {
                c.push_warning(format!(
                    "the error against the PySCF-matched settings (n_quad = {MATCHED_N_QUAD}, \
                     trunc_thresh = 0) is measured at <= 10 meV on HOMO/LUMO only for \
                     Gauss-Legendre with u0 = {} and n_quad >= {}, or u0 = {} and n_quad >= {}, \
                     and trunc_thresh <= {:e}; this run uses {:?}, u0 = {}, n_quad = {}, \
                     trunc_thresh = {:e}",
                    CALIBRATED_GRIDS[0].0,
                    CALIBRATED_GRIDS[0].1,
                    CALIBRATED_GRIDS[1].0,
                    CALIBRATED_GRIDS[1].1,
                    CALIBRATED_TRUNC_THRESH,
                    q.scheme,
                    q.u0,
                    q.n_points,
                    rpa.trunc_thresh
                ));
            }
        }
    }
    c
}

/// Warnings for unconverged quasiparticle Newton roots, and the cap for an
/// unconverged eigenvalue self-consistency (evGW / evGW0).
fn gw_convergence(
    mut c: Certificate,
    gw: &GwConfig,
    mo_indices: &[usize],
    channels: &[(&str, &[bool])],
    n_ev_iter: usize,
    outer_converged: bool,
) -> Certificate {
    for (label, flags) in channels {
        let bad: Vec<usize> = mo_indices
            .iter()
            .zip(flags.iter())
            .filter(|(_, &ok)| !ok)
            .map(|(&m, _)| m)
            .collect();
        if !bad.is_empty() {
            c.push_warning(format!(
                "QP Newton solve did not converge for {label}MO(s) {bad:?}; those QP energies \
                 are best-effort"
            ));
        }
    }
    if outer_converged {
        c
    } else {
        c.cap_grade(
            Grade::Ungraded,
            format!(
                "{:?} eigenvalue self-consistency did not converge in {n_ev_iter} iterations \
                 (thresh {:e})",
                gw.method, gw.ev_conv_thresh
            ),
        )
    }
}

fn gw_base(reference: &Certificate, aux: &str, rpa: &PdepRpaConfig, gw: &GwConfig) -> Certificate {
    let mut c = screening(
        Certificate::for_post_scf("gw", reference),
        aux,
        rpa,
        Envelope::GwCalibrated,
    )
    .with_approximation("gw-method", format!("{:?}", gw.method));
    if gw.pade_npts > 0 {
        c = c.with_approximation(
            "analytic-continuation",
            format!("Pade on {} points", gw.pade_npts),
        );
    }
    c
}

/// Closed-shell GW (`gw`).
pub fn gw_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    gw: &GwConfig,
    r: &GwResult,
) -> Certificate {
    gw_convergence(
        gw_base(reference, aux, rpa, gw),
        gw,
        &r.mo_indices,
        &[("", &r.qp_converged)],
        r.n_ev_iter,
        r.outer_converged,
    )
}

/// The warning of an open-shell GW run on a KS reference outside what is
/// compared: a ROKS reference, or eigenvalue self-consistency (U-evGW₀,
/// U-evGW) or U-COHSEX on a UKS reference. U-G0W0 on a UKS reference is
/// compared against the grid-free U-dRPA pole sum (OH, CH3, NH2 / cc-pVDZ)
/// and converged in n_quad at the default (`tests/validation_gw_defaults.rs`),
/// so it carries no warning.
pub const OPEN_SHELL_KS_WARNING: &str =
    "U-GW on an open-shell KS reference is compared only for U-G0W0 on a UKS reference \
     (OH, CH3, NH2 / cc-pVDZ, against the grid-free U-dRPA pole sum); a ROKS reference and \
     U-evGW0 / U-evGW / U-COHSEX on a KS reference are not compared";

/// Open-shell GW (`gw`, multiplicity > 1). `ks_reference` is whether the
/// reference is UKS or ROKS (a v_xc diagonal entered the QP equation); the
/// reference certificate's capability (`uhf` / `rohf`) tells the two apart.
pub fn u_gw_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    gw: &GwConfig,
    r: &UGwResult,
    ks_reference: bool,
) -> Certificate {
    let mut base = gw_base(reference, aux, rpa, gw);
    if ks_reference && (reference.capability != "uhf" || gw.method != GwMethod::G0W0) {
        base.push_warning(OPEN_SHELL_KS_WARNING);
    }
    gw_convergence(
        base,
        gw,
        &r.mo_indices,
        &[("alpha ", &r.qp_converged_a), ("beta ", &r.qp_converged_b)],
        r.n_ev_iter,
        r.outer_converged,
    )
}

/// What a BSE run's solver and solvent add to its certificate.
///
/// A Davidson solve is an approximation to the dense one (agreement to the
/// iteration's tolerance, pinned in `tests/bse_davidson_matches_dense.rs`). A PCM
/// response is the exchange-like local-field term of the TDDFT kernel on a
/// solvated reference and nothing more: the GW self-energy and the screened direct
/// term see no solvent, so the result is not a state-specific PCM-GW/BSE and no
/// BSE+PCM number is compared with another code.
fn bse_solver_and_solvent(mut c: Certificate, r: &BseResult) -> Certificate {
    let roots = (r.method.label(), &r.nonpositive_roots);
    let left_out = r.solver == "davidson";
    if let Some(text) = ferric_core::davidson::nonpositive_text(roots.0, roots.1, left_out) {
        c.push_warning(text);
    }
    if r.solver == "davidson" {
        c = c.with_approximation(
            "eigensolver",
            "matrix-free block Davidson for the lowest roots (RI and PDEP-mode products, no (ia) matrix)",
        );
    }
    if let Some(eps) = r.pcm_response_epsilon {
        c = c.with_approximation(
            "pcm-response",
            format!(
                "IEF-PCM response term of the kernel at epsilon = {eps} on a solvated reference"
            ),
        );
        if r.pcm_state_specific {
            c = c.with_approximation(
                "pcm-state-specific",
                "diagonal polarisation self-energy shift of the quasiparticle energies \
                 (first order, times Z) and the solvent's screening of the direct term, both at \
                 the response dielectric"
                    .to_string(),
            );
            if r.pcm_full_self_energy {
                c = c.with_approximation(
                    "pcm-full-cohsex",
                    "the polarisation self-energy of every orbital is the full static COHSEX \
                     direct sum over the window's orbitals (screened exchange plus Coulomb hole), \
                     not its n = p term"
                        .to_string(),
                );
                c.push_warning(
                    "BSE with the full static COHSEX solvent self-energy has no off-diagonal \
                     self-energy, no frequency dependence of the solvent response, no solute \
                     screening of the reaction field, and its Coulomb-hole sum depends on the \
                     basis; the reference's ground-state reaction field is not subtracted from \
                     the orbital energies, and the result is compared with no other code",
                );
            } else {
                c.push_warning(
                    "BSE with a state-specific PCM response is a diagonal-in-orbitals \
                     approximation: no off-diagonal polarisation self-energy, no frequency \
                     dependence of the solvent response, the reference's ground-state reaction \
                     field is not subtracted from the orbital energies, and the result is \
                     compared with no other code",
                );
            }
        } else {
            c.push_warning(
                "BSE with a PCM response adds the solvent only as the exchange-like local-field \
                 term of the TDDFT kernel and through the solvated reference orbitals: the G0W0 \
                 self-energy and the screened direct term carry no solvent, and no BSE+PCM result \
                 is compared with another code",
            );
        }
    }
    c
}

/// BSE-TDA (`bse-tda`) on G0W0 quasiparticle energies.
pub fn bse_tda_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    r: &BseResult,
) -> Certificate {
    let mut c = screening(
        Certificate::for_post_scf("bse-tda", reference),
        aux,
        rpa,
        Envelope::Matched,
    )
    .with_approximation("tda", "Tamm-Dancoff, statically screened kernel");
    if !r.qp_suspect_mos.is_empty() {
        c.push_warning(format!(
            "quasiparticle energies of MO(s) {:?} are suspect (QP solve flagged them)",
            r.qp_suspect_mos
        ));
    }
    bse_solver_and_solvent(c, r)
}

/// Full (non-Tamm-Dancoff) BSE (`bse`) on G0W0 quasiparticle energies.
///
/// `bse` has no row in the `method.kind` matrix, so the certificate is
/// [`Grade::Ungraded`] with that said: the A block and the QP energies are
/// those of the graded BSE-TDA, the B block, the Casida solve and the
/// full-spectrum oscillator strengths are compared with an independent numpy
/// BSE on the same QP energies (`tests/validation_bse_full.rs`, H2O and NH3 in
/// cc-pVDZ, H2O in aug-cc-pVDZ), not with a BSE code.
pub fn bse_full_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    r: &BseResult,
) -> Certificate {
    let mut c = screening(
        Certificate::for_post_scf("bse", reference),
        aux,
        rpa,
        Envelope::Matched,
    )
    .with_approximation(
        "full-bse",
        "non-Tamm-Dancoff: A and B blocks, static screened kernel, Casida form",
    );
    c.push_warning(
        "full BSE is not in the graded method.kind matrix: validated against an independent \
         numpy BSE on the same quasiparticle energies (H2O, NH3 / cc-pVDZ, H2O / aug-cc-pVDZ) \
         and PySCF TDHF for the A/B/Casida conventions, not against a published BSE code",
    );
    if !r.qp_suspect_mos.is_empty() {
        c.push_warning(format!(
            "quasiparticle energies of MO(s) {:?} are suspect (QP solve flagged them)",
            r.qp_suspect_mos
        ));
    }
    bse_solver_and_solvent(c, r)
}

/// BSE (`bse-ks`, TDA or full per `r.method`) on G0W0@KS quasiparticle
/// energies, the Kohn–Sham-reference route of `run_bse_tda`/`run_bse_full`
/// (`xc=`).
///
/// `bse-ks` has no row in the `method.kind` matrix, so the certificate is
/// [`Grade::Ungraded`] with that said. What is checked: the G0W0@PBE0 and
/// G0W0@CAM-B3LYP quasiparticle energies against PySCF `gw_ac`
/// (`tests/gw_hybrid_reference.rs`), and that the BSE assembly on a KS
/// reference is the one the HF route runs (shared driver, only the QP energies,
/// orbitals and screening change). What is not: the excitation energies are
/// not compared with any BSE code, and the choice of a hybrid-functional
/// starting point is a methodological one that moves the result.
pub fn bse_ks_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    r: &BseResult,
) -> Certificate {
    let (approx, note) = match r.method {
        crate::bse::BseMethod::Tda => ("tda", "Tamm-Dancoff, statically screened kernel"),
        crate::bse::BseMethod::Full => (
            "full-bse",
            "non-Tamm-Dancoff: A and B blocks, static screened kernel, Casida form",
        ),
    };
    let mut c = screening(
        Certificate::for_post_scf("bse-ks", reference),
        aux,
        rpa,
        Envelope::Matched,
    )
    .with_approximation(approx, note)
    .with_approximation(
        "bse-starting-point",
        "G0W0@KS quasiparticle energies on Kohn-Sham orbitals (Sigma_x - v_mf in the QP equation)",
    );
    c.push_warning(
        "BSE on a Kohn-Sham reference is not in the graded method.kind matrix: the G0W0@KS \
         quasiparticle energies are checked against PySCF gw_ac (H2O, PBE0 and CAM-B3LYP), the \
         excitation energies are not compared with any BSE code, and the choice of starting \
         point moves them",
    );
    if !r.qp_suspect_mos.is_empty() {
        c.push_warning(format!(
            "quasiparticle energies of MO(s) {:?} are suspect (QP solve flagged them)",
            r.qp_suspect_mos
        ));
    }
    bse_solver_and_solvent(c, r)
}

/// Statically screened RPAx polarizability (`tdhf-static-polarizability`).
/// `scissor` is the `[gw] scissor` shift (Ha) applied to the gaps.
pub fn tdhf_static_polarizability_certificate(
    reference: &Certificate,
    aux: &str,
    rpa: &PdepRpaConfig,
    scissor: f64,
) -> Certificate {
    let mut c = Certificate::for_post_scf("tdhf-static-polarizability", reference)
        .with_ri(aux)
        .with_frozen_core(rpa.frozen_core)
        .with_approximation("kernel", "statically screened RPAx");
    if rpa.trunc_thresh > 0.0 {
        c = c.with_approximation(
            "pdep-truncation",
            format!("eigenpotentials below {:e} dropped", rpa.trunc_thresh),
        );
    }
    if scissor != 0.0 {
        c = c.with_approximation("scissor", format!("{scissor} Ha gap shift"));
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_rpa::config::QuadratureConfig;

    fn rhf() -> Certificate {
        Certificate::for_method_kind("rhf")
    }

    fn rpa(n_points: usize, trunc: f64) -> PdepRpaConfig {
        PdepRpaConfig {
            trunc_thresh: trunc,
            quadrature: QuadratureConfig {
                n_points,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn names(c: &Certificate) -> Vec<&str> {
        c.approximations.iter().map(|a| a.name.as_str()).collect()
    }

    /// The CLI / Python GW defaults.
    fn base_gw() -> Certificate {
        gw_base(
            &rhf(),
            "cc-pvdz-ri",
            &PdepRpaConfig {
                quadrature: crate::default_quadrature(),
                ..Default::default()
            },
            &GwConfig::default(),
        )
    }

    #[test]
    fn gw_grade_settings_and_calibrated_envelope_warning() {
        let c = base_gw();
        assert_eq!(c.capability, "gw");
        assert_eq!(c.grade, Grade::ProvenNarrow);
        assert_eq!(names(&c), ["ri", "frequency-quadrature", "gw-method"]);
        assert_eq!(
            c.approximations[1].detail, "gausslegendre, 48 points",
            "the library default reads as the grid that runs"
        );
        assert_eq!(c.approximations[2].detail, "G0W0");
        // `PdepRpaConfig::default()` runs, and is graded, as the GW default.
        let lib = gw_base(
            &rhf(),
            "cc-pvdz-ri",
            &PdepRpaConfig::default(),
            &GwConfig::default(),
        );
        assert_eq!(lib.approximations[1], c.approximations[1]);
        assert!(lib.warnings.is_empty(), "{:?}", lib.warnings);
        let cut = gw_base(&rhf(), "a", &rpa(40, 1e-4), &GwConfig::default());
        assert_eq!(
            names(&cut),
            ["ri", "frequency-quadrature", "pdep-truncation", "gw-method"]
        );
        // The defaults are inside the calibrated envelope: no caveat.
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        // Inside the envelope, matched settings included: no caveat.
        for (n, t) in [(100, 0.0), (40, 0.0), (60, 1e-5)] {
            let m = gw_base(&rhf(), "a", &rpa(n, t), &GwConfig::default());
            assert!(
                m.warnings.is_empty(),
                "n_quad = {n}, trunc = {t}: {:?}",
                m.warnings
            );
        }
        let m = gw_base(&rhf(), "a", &rpa(100, 0.0), &GwConfig::default());
        assert_eq!(names(&m), ["ri", "frequency-quadrature", "gw-method"]);
        // Each setting alone outside the envelope warns, naming the run's.
        let coarse = gw_base(&rhf(), "a", &rpa(20, 1e-4), &GwConfig::default());
        assert_eq!(coarse.warnings.len(), 1);
        assert!(coarse.warnings[0].contains("n_quad = 20, trunc_thresh = 1e-4"));
        for (n, t) in [(39, 0.0), (100, 1e-3)] {
            let one = gw_base(&rhf(), "a", &rpa(n, t), &GwConfig::default());
            assert_eq!(one.warnings.len(), 1, "n_quad = {n}, trunc_thresh = {t}");
        }
        let mut mm = rpa(100, 0.0);
        mm.quadrature.scheme = QuadratureScheme::MiniMax;
        assert_eq!(
            gw_base(&rhf(), "a", &mm, &GwConfig::default())
                .warnings
                .len(),
            1
        );
        // Each map scale has its own fewest points; no other scale is calibrated.
        let first = crate::DEFAULT_N_QUAD;
        for (u0, n, warns) in [
            (crate::DEFAULT_QUAD_U0, first, 0),
            (crate::DEFAULT_QUAD_U0, first - 1, 1),
            (2.0, 100, 1),
        ] {
            let mut r = rpa(n, 0.0);
            r.quadrature.u0 = u0;
            let c = gw_base(&rhf(), "a", &r, &GwConfig::default());
            assert_eq!(c.warnings.len(), warns, "u0 = {u0}, {n} points");
        }
    }

    #[test]
    fn gw_convergence_failures_warn_and_cap() {
        let gw = GwConfig::default();
        let ok = gw_convergence(base_gw(), &gw, &[3, 4], &[("", &[true, true])], 1, true);
        assert_eq!(ok.grade, Grade::ProvenNarrow);
        let qp = gw_convergence(
            base_gw(),
            &gw,
            &[3, 4],
            &[("alpha ", &[true, false]), ("beta ", &[true, true])],
            1,
            true,
        );
        assert_eq!(
            qp.grade,
            Grade::ProvenNarrow,
            "a QP root failure warns only"
        );
        assert!(qp
            .warnings
            .iter()
            .any(|w| w.starts_with("QP Newton solve did not converge for alpha MO(s) [4]")));
        assert!(!qp.warnings.iter().any(|w| w.contains("beta MO")));
        let outer = gw_convergence(base_gw(), &gw, &[3], &[("", &[true])], 20, false);
        assert_eq!(outer.grade, Grade::Ungraded);
        assert!(outer
            .warnings
            .iter()
            .any(|w| w.contains("self-consistency did not converge in 20 iterations")));
    }

    #[test]
    fn bse_and_rpax_grades_and_settings() {
        let r = BseResult {
            method: crate::bse::BseMethod::Tda,
            omega: vec![],
            nonpositive_roots: vec![],
            nocc: 1,
            nvir: 1,
            eps_qp: vec![],
            oscillator_strength: vec![],
            qp_suspect_mos: vec![2],
            solver: "dense",
            iterations: 0,
            residuals: Vec::new(),
            pcm_response_epsilon: None,
            pcm_state_specific: false,
            pcm_full_self_energy: false,
        };
        let b = bse_tda_certificate(&rhf(), "a", &rpa(100, 0.0), &r);
        assert_eq!(b.capability, "bse-tda");
        assert_eq!(b.grade, Grade::Smoke);
        assert_eq!(b.warnings.len(), 1);
        assert!(b.warnings[0].contains("MO(s) [2] are suspect"));
        // BSE-TDA is graded at the matched settings only: its defaults
        // still warn.
        let r_ok = BseResult {
            qp_suspect_mos: vec![],
            ..r.clone()
        };
        let below = BseResult {
            nonpositive_roots: vec![-0.01],
            qp_suspect_mos: vec![],
            ..r
        };
        let c = bse_tda_certificate(&rhf(), "a", &rpa(100, 0.0), &below);
        assert_eq!(c.warnings.len(), 1);
        assert!(c.warnings[0].contains("1 root(s) at or below zero (lowest -0.010000 Ha)"));
        let bd = bse_tda_certificate(&rhf(), "a", &PdepRpaConfig::default(), &r_ok);
        assert_eq!(bd.warnings.len(), 1);
        assert!(bd.warnings[0].contains("agreement with PySCF is recorded at n_quad = 100"));
        let t = tdhf_static_polarizability_certificate(&rhf(), "a", &rpa(20, 1e-4), 0.36);
        assert_eq!(t.capability, "tdhf-static-polarizability");
        assert_eq!(t.grade, Grade::Smoke);
        assert_eq!(names(&t), ["ri", "kernel", "pdep-truncation", "scissor"]);
    }
}
