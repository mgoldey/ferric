//! [`Certificate`] of a TDA / Casida TDDFT result: capability and grade from
//! `ferric_core::certificate::METHOD_KIND_GRADES` (`tda`, `tddft`), folded with
//! the SCF reference ([`Certificate::for_post_scf`]), plus the settings of the
//! run and the eigensolver that produced the roots, with their residuals. The
//! build stamp comes from the reference.
//!
//! The Proven (narrow) grade holds where a PySCF reference exists: singlets
//! of any accepted functional that is not range-separated, range-separated
//! singlets of the functionals in [`VALIDATED_RSH`], triplets of the
//! references in [`VALIDATED_TRIPLET`], and spin-conserving roots on an
//! unrestricted (UHF / UKS) reference of the references in
//! [`VALIDATED_UNRESTRICTED`]. Any other combination is capped at
//! Smoke with the reason. A functional enters an envelope by name, with its
//! reference data.

use ferric_core::certificate::{Certificate, Grade};
use ferric_dft::grid::AtomicGridConfig;

use crate::{ResponseKernel, ResponseSpin, TddftConfig, TddftMethod, TddftResult, TddftSolver};

/// Range-separated hybrids whose singlet TDA and Casida roots have a PySCF
/// reference (`tests/validation_tddft_rsh.rs`), compared by [`functional_key`].
pub const VALIDATED_RSH: &[&str] = &["HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X"];

/// References (`"HF"` for none) whose triplet TDA and Casida roots have a
/// PySCF reference (`tests/validation_tddft_rsh.rs`), compared by
/// [`functional_key`].
pub const VALIDATED_TRIPLET: &[&str] = &[
    "HF",
    "LDA",
    "PBE",
    "B3LYP",
    "r2SCAN",
    "HYB_GGA_XC_CAM_B3LYP",
    "HYB_GGA_XC_WB97X",
];

/// References (`"HF"` for none) whose spin-conserving TDA and Casida roots
/// on an unrestricted (UHF / UKS) reference have a PySCF reference
/// (`tests/validation_tddft_open_shell.rs`), compared by [`functional_key`].
pub const VALIDATED_UNRESTRICTED: &[&str] = &[
    "HF",
    "LDA",
    "PBE",
    "B3LYP",
    "r2SCAN",
    "TPSSh",
    "HYB_GGA_XC_CAM_B3LYP",
];

/// References (`"HF"` for none) whose Hartree-kernel (direct RPA) singlet TDA
/// and Casida roots have a PySCF reference
/// (`tests/validation_drpa.rs`: `tdscf.rhf.get_ab` on a zero-functional RKS
/// object carrying the reference's orbitals, plus a direct `2(ia|jb)`
/// construction; water and formaldehyde / 6-31G), compared by
/// [`functional_key`].
pub const VALIDATED_HARTREE_KERNEL: &[&str] = &["HF", "PBE"];

/// SRSH-PBE short-range exact-exchange fractions α with a PySCF reference
/// (`tests/validation_tddft_pcm.rs`, `srsh_matrix_*`: every corner of
/// α × (α + β) × ω, gas and IEF-PCM, RKS singlets and triplets, UKS).
pub const SRSH_VALIDATED_ALPHA: (f64, f64) = (0.0, 0.5);

/// SRSH-PBE range-separation parameters ω (Bohr⁻¹) with a PySCF reference
/// (as [`SRSH_VALIDATED_ALPHA`]). This is the ω the response actually used,
/// so an `xc_omega` override is graded too.
pub const SRSH_VALIDATED_OMEGA: (f64, f64) = (0.1, 0.4);

/// Why an SRSH-PBE parameter set lies outside the validated box, or `None`.
fn srsh_outside_box(alpha: f64, omega: f64) -> Option<String> {
    let (a0, a1) = SRSH_VALIDATED_ALPHA;
    let (w0, w1) = SRSH_VALIDATED_OMEGA;
    let eps = 1e-12;
    if alpha < a0 - eps || alpha > a1 + eps {
        Some(format!(
            "SRSH alpha = {alpha} is outside the validated [{a0}, {a1}]"
        ))
    } else if omega < w0 - eps || omega > w1 + eps {
        Some(format!(
            "SRSH omega = {omega} is outside the validated [{w0}, {w1}] bohr^-1"
        ))
    } else {
        None
    }
}

/// A functional name as the envelope compares it: upper case, without `-`
/// and `_` (the friendly-name normalization of `ferric_dft::libxc`).
pub fn functional_key(name: &str) -> String {
    name.to_uppercase()
        .chars()
        .filter(|c| *c != '-' && *c != '_')
        .collect()
}

/// Why `(xc, spin)` (with long-range ω of the resolved exchange) is outside
/// the validated envelope, or `None` inside it.
fn outside_envelope(xc: Option<&str>, spin: Option<ResponseSpin>, omega: f64) -> Option<String> {
    let name = xc.unwrap_or("HF");
    let key = functional_key(name);
    // SRSH-PBE(...) is listed inside the parameter box its PySCF matrix
    // covers ([`SRSH_VALIDATED_ALPHA`], [`SRSH_VALIDATED_OMEGA`]; α + β over
    // its whole range [0, 1]); outside the box it is Smoke with the reason.
    let srsh = match ferric_dft::srsh::parse_srsh_name(name) {
        Ok(Some(p)) => {
            if let Some(why) = srsh_outside_box(p.alpha, omega) {
                return Some(format!("{name}: {why}"));
            }
            true
        }
        _ => false,
    };
    let listed = |list: &[&str]| srsh || list.iter().any(|f| functional_key(f) == key);
    match spin {
        None if !listed(VALIDATED_UNRESTRICTED) => Some(format!(
            "unrestricted response on {name} has no PySCF reference (validated: {})",
            VALIDATED_UNRESTRICTED.join(", ")
        )),
        None => None,
        Some(ResponseSpin::Triplet) if !listed(VALIDATED_TRIPLET) => Some(format!(
            "triplet response on {name} has no PySCF reference (validated: {})",
            VALIDATED_TRIPLET.join(", ")
        )),
        Some(ResponseSpin::Singlet) if omega != 0.0 && !listed(VALIDATED_RSH) => Some(format!(
            "range-separated response on {name} has no PySCF reference (validated: {})",
            VALIDATED_RSH.join(", ")
        )),
        _ => None,
    }
}

/// The grid of a KS TDDFT run as text, with why it was chosen: the reference
/// SCF and the f_xc kernel share it. `explicit` is true when the caller set a
/// grid; with none set, a meta-GGA `xc` has the finer default.
pub fn response_grid_label(xc: &str, g: &AtomicGridConfig, explicit: bool) -> String {
    let prune = g
        .prune
        .map_or("flat".to_string(), |p| format!("{p:?}").to_lowercase());
    let cut = g
        .weight_cut
        .map_or("no weight cut".to_string(), |w| format!("weight cut {w:e}"));
    let why = if explicit {
        "explicit grid keys"
    } else if ferric_dft::grid::is_meta_gga(xc) {
        "meta-GGA default"
    } else {
        "default"
    };
    let partition = g.partition.certificate_suffix();
    format!(
        "({}, {}), {prune}, {cut}{partition} [{why}]",
        g.n_radial, g.n_angular
    )
}

/// The `eigensolver` approximation of `result`: which solver, how many roots
/// and the largest root residual (and, for Davidson, the tolerance it was
/// converged to and the iteration count).
pub fn eigensolver_label(result: &TddftResult, cfg: &TddftConfig) -> String {
    let max_res = result.residuals.iter().fold(0.0_f64, |m, &r| m.max(r));
    let n = result.residuals.len();
    match result.solver {
        TddftSolver::Davidson => format!(
            "davidson, {n} roots, max residual {max_res:.2e} (conv_tol {:.0e}), {} iterations",
            cfg.davidson.conv_tol, result.iterations
        ),
        _ => format!("dense, {n} roots, max residual {max_res:.2e}"),
    }
}

/// The approximation note and validation cap of a Hartree-kernel (direct RPA) result.
fn hartree_kernel_note(mut c: Certificate, cfg: &TddftConfig, result: &TddftResult) -> Certificate {
    if result.kernel != ResponseKernel::Hartree {
        return c;
    }
    c = c.with_approximation(
        "kernel",
        "Hartree only (direct RPA / TD-Hartree): A = de + 2(ia|jb), B = 2(ia|jb); no exact \
         exchange and no f_xc, on the orbitals and orbital energies of the reference",
    );
    let key = functional_key(cfg.xc.as_deref().unwrap_or("HF"));
    if !VALIDATED_HARTREE_KERNEL
        .iter()
        .any(|f| functional_key(f) == key)
    {
        c = c.cap_grade(
            Grade::Smoke,
            format!(
                "Hartree-kernel response on {} has no PySCF reference (validated: {})",
                cfg.xc.as_deref().unwrap_or("HF"),
                VALIDATED_HARTREE_KERNEL.join(", ")
            ),
        );
    }
    c
}

/// TDA (`tda`) or Casida TDDFT (`tddft`), per `cfg.method`, run with `cfg` on
/// `reference`, giving `result`. `grid_explicit` says whether the caller set
/// the KS grid.
///
/// A KS run records the `response-grid` (the reference SCF's and the f_xc
/// kernel's shared grid) and the exact-exchange fraction; a meta-GGA run also
/// warns that its roots are grid-sensitive. An HF reference (CIS / TDHF) has
/// no grid and no kernel. Every run records the `eigensolver` and its root
/// residuals ([`eigensolver_label`]); a triplet run records `spin`, a
/// range-separated one its `long-range-exchange`. A combination outside the
/// validated envelope (module docs) is capped at Smoke.
pub fn tddft_certificate(
    reference: &Certificate,
    aux: &str,
    cfg: &TddftConfig,
    result: &TddftResult,
    grid_explicit: bool,
) -> Certificate {
    let kind = match cfg.method {
        TddftMethod::Tda => "tda",
        TddftMethod::Casida => "tddft",
    };
    let mut c = Certificate::for_post_scf(kind, reference)
        .with_ri(aux)
        .with_approximation("eigensolver", eigensolver_label(result, cfg));
    if let Some(xc) = cfg.xc.as_deref() {
        if let Some(g) = result.grid.as_ref() {
            c = c.with_approximation("response-grid", response_grid_label(xc, g, grid_explicit));
        }
        if ferric_dft::grid::is_meta_gga(xc) {
            c.push_warning(format!(
                "{xc} is a meta-GGA: its TDDFT roots depend on the integration grid. The \
                 validated cases are r2SCAN on water/6-31G on the flat (75, 110) grid; SCAN is \
                 not grid-converged at 1e-4 eV on any grid tested"
            ));
        }
    }
    c = c.with_approximation("memory", memory_label(&result.memory));
    c = with_exchange_and_spin(c, aux, cfg, result);
    if let Some(p) = result.pcm.as_ref() {
        c = c.with_approximation("pcm-response", pcm_label(p));
    }
    c = hartree_kernel_note(c, cfg, result);
    let roots = &result.nonpositive_roots;
    if let Some(text) = ferric_core::davidson::nonpositive_text("TDA", roots, true) {
        c.push_warning(text);
    }
    if let Some(why) = outside_envelope(cfg.xc.as_deref(), result.spin, result.omega) {
        c = c.cap_grade(Grade::Smoke, why);
    }
    c
}

/// The `memory` approximation: the declared peak of the response's own
/// tensors, the ceiling it was checked against and where that ceiling came
/// from, and the largest single term.
///
/// The wording says "declared" because that is what it is: the sum of the
/// plan's reservations, which is a lower bound on the process peak. It does
/// not include the reference SCF's residency or the integral engine's
/// buffers, so a launcher sizing `n_workers × peak` should use the measured
/// ratio on the TDDFT page, not this number alone.
pub fn memory_label(m: &crate::ResponseMemory) -> String {
    let source = if m.budget_explicit {
        "caller budget"
    } else {
        "resolved default (env / cgroup / RAM)"
    };
    let largest = match m.largest.as_ref() {
        Some((label, bytes)) => format!("; largest term {label} {:.3} GB", *bytes as f64 / 1e9),
        None => String::new(),
    };
    format!(
        "declared peak {:.3} GB of {:.3} GB [{source}]{largest}; response tensors only, \
         excludes the reference SCF and integral buffers",
        m.projected_peak_gb(),
        m.budget_gb(),
    )
}

/// The `pcm-response` approximation: which variant, the two dielectrics and
/// the cavity size.
pub fn pcm_label(p: &crate::PcmResponseRecord) -> String {
    let term = if p.kernel_term {
        format!(
            "solvent response to the transition density at eps = {} in A and B",
            p.epsilon_response
        )
    } else {
        "no kernel term (a restricted triplet transition density has no charge)".to_string()
    };
    format!(
        "IEF-PCM linear response, {}: ground-state reaction field at eps = {}, {term}; \
         {} tesserae; no state-specific (corrected linear-response) term",
        p.solvation.name(),
        p.epsilon,
        p.n_tesserae
    )
}

/// The model choices of [`tddft_certificate`] beyond the reference: a
/// `c-hf-override`, the `long-range-exchange` of a range-separated hybrid and
/// the `spin` of a triplet run.
fn with_exchange_and_spin(
    mut c: Certificate,
    aux: &str,
    cfg: &TddftConfig,
    result: &TddftResult,
) -> Certificate {
    if let Some(c_hf) = cfg.c_hf_override {
        c = c.with_approximation("c-hf-override", format!("exact-exchange fraction {c_hf}"));
    }
    if result.omega != 0.0 {
        c = c.with_approximation(
            "long-range-exchange",
            format!(
                "c_sr {} K[1/r] + (c_lr {} - c_sr) K[erf({} r)/r]; erf integrals fitted in \
                 the erf metric over {aux}",
                result.c_hf, result.c_lr, result.omega
            ),
        );
    }
    match result.spin {
        Some(ResponseSpin::Triplet) => {
            c = c.with_approximation(
                "spin",
                "M_S = 0 triplet, f_aa - f_ab kernel, no Coulomb term",
            );
        }
        None => {
            let s2 = result.s2.iter().fold(f64::NAN, |m: f64, &x| m.max(x));
            c = c.with_approximation(
                "spin",
                format!(
                    "unrestricted reference (<S^2> = {:.4}), spin-conserving excitations; \
                     roots are not spin-adapted (largest root <S^2> {s2:.4}{})",
                    result.s2_reference,
                    if cfg.method == TddftMethod::Casida {
                        ", from the renormalized X part"
                    } else {
                        ""
                    }
                ),
            );
        }
        Some(ResponseSpin::Singlet) => {}
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ks() -> Certificate {
        Certificate::for_method_kind("ksdft")
    }

    fn result(solver: TddftSolver) -> TddftResult {
        TddftResult {
            excitation_energies: vec![0.3, 0.4],
            nonpositive_roots: Vec::new(),
            oscillator_strengths: vec![0.0, 0.1],
            transition_dipoles: vec![[0.0; 3]; 2],
            method: TddftMethod::Tda,
            c_hf: 0.0,
            c_lr: 0.0,
            omega: 0.0,
            spin: Some(ResponseSpin::Singlet),
            reference: ferric_scf::Spin::Restricted,
            s2: vec![0.0; 2],
            s2_reference: 0.0,
            fxc_included: false,
            grid: None,
            kernel: crate::ResponseKernel::Full,
            solver,
            residuals: vec![2e-7, 5e-7],
            iterations: if solver == TddftSolver::Davidson {
                9
            } else {
                0
            },
            pcm: None,
            amplitudes: crate::RootAmplitudes {
                spaces: vec![(1, 2)],
                x: ndarray::Array2::zeros((2, 2)),
                y: None,
            },
            atom_character: Vec::new(),
            memory: crate::ResponseMemory {
                projected_peak_bytes: 2_000_000_000,
                budget_bytes: 8_000_000_000,
                budget_explicit: true,
                largest: Some(("B(P|ia) [b_ov]".to_string(), 1_500_000_000)),
                report: String::new(),
            },
        }
    }

    #[test]
    fn eigensolver_and_residuals_are_recorded() {
        let cfg = TddftConfig::new(2, TddftMethod::Tda);
        let rhf = Certificate::for_method_kind("rhf");
        for (solver, want) in [
            (
                TddftSolver::Davidson,
                "davidson, 2 roots, max residual 5.00e-7 (conv_tol 1e-6), 9 iterations",
            ),
            (TddftSolver::Dense, "dense, 2 roots, max residual 5.00e-7"),
        ] {
            let c = tddft_certificate(&rhf, "a", &cfg, &result(solver), false);
            let e = c
                .approximations
                .iter()
                .find(|a| a.name == "eigensolver")
                .expect("eigensolver");
            assert_eq!(e.detail, want);
        }
    }

    fn grid_detail(c: &Certificate) -> &str {
        &c.approximations
            .iter()
            .find(|a| a.name == "response-grid")
            .expect("response-grid")
            .detail
    }

    #[test]
    fn grade_follows_the_method_and_caps_at_the_reference() {
        let tda = TddftConfig::new(3, TddftMethod::Tda);
        let rhf_cert = |cfg: &TddftConfig| {
            let r = result(TddftSolver::Dense);
            tddft_certificate(&Certificate::for_method_kind("rhf"), "a", cfg, &r, false)
        };
        let c = rhf_cert(&tda);
        assert_eq!(c.capability, "tda");
        assert_eq!(c.grade, Grade::ProvenNarrow);
        let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            names,
            ["ri", "eigensolver", "memory"],
            "an HF reference has no grid"
        );
        let cas = TddftConfig::new(3, TddftMethod::Casida);
        assert_eq!(rhf_cert(&cas).capability, "tddft");
        let bad = ks().cap_grade(Grade::Ungraded, "SCF did not converge");
        assert_eq!(
            tddft_certificate(&bad, "a", &tda, &result(TddftSolver::Dense), false).grade,
            Grade::Ungraded
        );
    }

    #[test]
    fn memory_entry_names_the_peak_the_ceiling_and_where_it_came_from() {
        let cfg = TddftConfig::new(3, TddftMethod::Tda);
        let c = tddft_certificate(
            &Certificate::for_method_kind("rhf"),
            "a",
            &cfg,
            &result(TddftSolver::Dense),
            false,
        );
        let detail = &c
            .approximations
            .iter()
            .find(|a| a.name == "memory")
            .expect("memory")
            .detail;
        assert!(
            detail.contains("declared peak 2.000 GB of 8.000 GB"),
            "{detail}"
        );
        assert!(detail.contains("[caller budget]"), "{detail}");
        assert!(
            detail.contains("largest term B(P|ia) [b_ov] 1.500 GB"),
            "{detail}"
        );
        // The scope disclaimer is the point: this is not a process-peak guard.
        assert!(detail.contains("excludes the reference SCF"), "{detail}");
        // A resolved ceiling says so instead.
        let mut r = result(TddftSolver::Dense);
        r.memory.budget_explicit = false;
        let c = tddft_certificate(&Certificate::for_method_kind("rhf"), "a", &cfg, &r, false);
        assert!(c
            .approximations
            .iter()
            .any(|a| a.name == "memory" && a.detail.contains("resolved default")));
    }

    #[test]
    fn ks_run_records_its_grid_and_the_meta_gga_default() {
        let mut cfg = TddftConfig::new(3, TddftMethod::Tda);
        cfg.xc = Some("PBE".to_string());
        let on = |grid| TddftResult {
            grid: Some(grid),
            ..result(TddftSolver::Dense)
        };
        let pbe = on(AtomicGridConfig::production());
        let c = tddft_certificate(&ks(), "a", &cfg, &pbe, false);
        let g = c
            .approximations
            .iter()
            .find(|a| a.name == "response-grid")
            .expect("response-grid");
        assert!(g.detail.ends_with("[default]"), "{}", g.detail);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let explicit = tddft_certificate(&ks(), "a", &cfg, &pbe, true);
        assert!(grid_detail(&explicit).ends_with("[explicit grid keys]"));

        cfg.xc = Some("r2SCAN".to_string());
        let r2scan = on(AtomicGridConfig::meta_gga());
        let m = tddft_certificate(&ks(), "a", &cfg, &r2scan, false);
        let d = grid_detail(&m);
        assert!(
            d.starts_with("(150, 434)") && d.ends_with("[meta-GGA default]"),
            "{d}"
        );
        assert_eq!(m.warnings.len(), 1);
        assert!(m.warnings[0].contains("depend on the integration grid"));
    }

    /// Validated combinations keep Proven (narrow); a triplet or a
    /// range-separated singlet without a reference is capped at Smoke, by
    /// name.
    #[test]
    fn envelope_caps_unvalidated_combinations_by_name() {
        let rhf = Certificate::for_method_kind("rhf");
        let grade = |xc: Option<&str>, spin, omega| {
            let mut cfg = TddftConfig::new(3, TddftMethod::Tda);
            cfg.xc = xc.map(str::to_string);
            let mut r = result(TddftSolver::Dense);
            r.spin = Some(spin);
            r.omega = omega;
            let base = if xc.is_some() { ks() } else { rhf.clone() };
            tddft_certificate(&base, "a", &cfg, &r, false).grade
        };
        use ResponseSpin::{Singlet, Triplet};
        assert_eq!(grade(Some("PBE"), Singlet, 0.0), Grade::ProvenNarrow);
        assert_eq!(grade(Some("cam-b3lyp"), Singlet, 0.33), Grade::Smoke);
        assert_eq!(
            grade(Some("HYB_GGA_XC_CAM_B3LYP"), Singlet, 0.33),
            Grade::ProvenNarrow
        );
        assert_eq!(grade(Some("HYB_GGA_XC_HSE06"), Singlet, 0.11), Grade::Smoke);
        assert_eq!(grade(None, Triplet, 0.0), Grade::ProvenNarrow);
        assert_eq!(
            grade(Some("hyb-gga-xc-wb97x"), Triplet, 0.3),
            Grade::ProvenNarrow
        );
        assert_eq!(grade(Some("BLYP"), Triplet, 0.0), Grade::Smoke);
        let srsh = "SRSH-PBE(alpha=0.2, eps=4, omega=0.3)";
        assert_eq!(grade(Some(srsh), Singlet, 0.3), Grade::ProvenNarrow);
        assert_eq!(grade(Some(srsh), Triplet, 0.3), Grade::ProvenNarrow);
        // Corners and edges of the box are inside; beyond them, Smoke.
        for (name, w) in [
            ("SRSH-PBE(alpha=0, eps=1, omega=0.1)", 0.1),
            ("SRSH-PBE(alpha=0.5, eps=78.4, omega=0.4)", 0.4),
            ("SRSH-PBE(alpha=0.25, beta=-0.25, omega=0.11)", 0.11),
        ] {
            assert_eq!(grade(Some(name), Singlet, w), Grade::ProvenNarrow, "{name}");
        }
        for (name, w) in [
            ("SRSH-PBE(alpha=0.6, eps=4, omega=0.3)", 0.3),
            ("SRSH-PBE(alpha=0.2, eps=4, omega=0.05)", 0.05),
            ("SRSH-PBE(alpha=0.2, eps=4, omega=0.5)", 0.5),
        ] {
            assert_eq!(grade(Some(name), Singlet, w), Grade::Smoke, "{name}");
            assert_eq!(grade(Some(name), Triplet, w), Grade::Smoke, "{name}");
        }
        // The ω the response used is graded (an xc_omega override).
        assert_eq!(grade(Some(srsh), Singlet, 0.6), Grade::Smoke);
        // A malformed SRSH name is not the validated family.
        assert_eq!(
            grade(Some("SRSH-PBE(alpha=0.2)"), Singlet, 0.3),
            Grade::Smoke
        );
    }

    /// An unrestricted run is graded against [`VALIDATED_UNRESTRICTED`], not
    /// the restricted lists: a functional validated for restricted singlets
    /// only (BLYP) is capped at Smoke, a listed one keeps Proven (narrow), and
    /// the certificate records the reference and root `<S^2>`.
    ///
    /// Mutation (applied and reverted, 2026-11-14): the unrestricted
    /// envelope check disabled (`None if false && ...`) leaves BLYP at Proven
    /// (narrow) and fails the Smoke assertion.
    #[test]
    fn unrestricted_runs_use_their_own_envelope_and_record_s2() {
        let run = |xc: Option<&str>, omega| {
            let mut cfg = TddftConfig::new(3, TddftMethod::Tda);
            cfg.xc = xc.map(str::to_string);
            let mut r = result(TddftSolver::Dense);
            r.spin = None;
            r.reference = ferric_scf::Spin::Unrestricted;
            r.s2 = vec![0.76, 1.83];
            r.s2_reference = 0.7553;
            r.omega = omega;
            let base = if xc.is_some() {
                ks()
            } else {
                Certificate::for_method_kind("uhf")
            };
            tddft_certificate(&base, "a", &cfg, &r, false)
        };
        assert_eq!(run(None, 0.0).grade, Grade::ProvenNarrow);
        assert_eq!(run(Some("tpssh"), 0.0).grade, Grade::ProvenNarrow);
        assert_eq!(
            run(Some("HYB_GGA_XC_CAM_B3LYP"), 0.33).grade,
            Grade::ProvenNarrow
        );
        assert_eq!(run(Some("BLYP"), 0.0).grade, Grade::Smoke);
        assert_eq!(run(Some("HYB_GGA_XC_WB97X"), 0.3).grade, Grade::Smoke);
        assert_eq!(
            run(Some("SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)"), 0.192).grade,
            Grade::ProvenNarrow
        );
        let c = run(Some("PBE"), 0.0);
        let spin = c
            .approximations
            .iter()
            .find(|a| a.name == "spin")
            .expect("spin approximation");
        assert!(
            spin.detail.contains("<S^2> = 0.7553") && spin.detail.contains("1.8300"),
            "{}",
            spin.detail
        );
    }
}
