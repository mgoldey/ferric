//! Which construction evaluates a closed-shell RPA correlation energy.
//!
//! Both routes integrate the same quantity,
//!
//! ```text
//! E_c = (1/2π) Σ_k w_k [ ln det ε̃(iω_k) + tr(I − ε̃(iω_k)) ],   ε̃(iω) = I + Π(iω),
//! ```
//!
//! with `Π(iω) = B̃ S(iω)² B̃ᵀ` in the dressed auxiliary basis
//! (`S² = 4 e_ia / (ω² + e_ia²)`).
//!
//! * [`RpaEnergyRoute::StaticEigenbasis`]: diagonalize `ε̃(0)` (the PDEP
//!   eigensolve), keep the modes with `|λ − 1| > trunc_thresh`, and assemble
//!   `ε̃(iω)` in the kept eigenbasis. The route for truncation, eigenpotentials,
//!   NPZ/cube export and GW.
//! * [`RpaEnergyRoute::AuxBasisLogDet`]: assemble `ε̃(iω)` in the auxiliary
//!   basis itself. With `trunc_thresh <= 0` every mode is kept, the eigenbasis
//!   is a full orthogonal rotation and both traces are invariant under it, so
//!   the energy is the same up to rounding, without the static eigensolve.
//!
//! [`run_pdep_rpa_energy`] takes the second route when the configuration asks
//! for the energy only with `trunc_thresh <= 0`, and the first otherwise.
//!
//! # A positive threshold that drops nothing
//!
//! With `trunc_thresh > 0` (the PDEP default `1e-4`) and an otherwise
//! energy-only configuration on the dense Lanczos eigensolve, the aux route
//! still runs when it can PROVE that the threshold drops no mode: the
//! smallest quadrature node's `ε̃(iω_min)` is assembled first and
//! `Π(iω_min) − (trunc_thresh + margin)·I` is Cholesky-factored
//! (`energy::eval_trace_log_summands_aux_certified`; `Π(iω) ⪯ Π(0)`, so
//! success bounds every static mode). That node's summand is kept and the
//! other nodes follow on the aux route. When the factorization fails, the run
//! continues on the static route exactly as before, having spent one
//! `ε̃(iω)` assembly.
//!
//! Whether a threshold drops anything depends on the system. Measured:
//! `λ_min(0) − 1` at −3e-16 on water/cc-pVDZ with and without frozen core,
//! 5.7e-7 on n-octane and 6.1e-7 on n-hexadecane at cc-pVDZ/cc-pVDZ-RI with
//! frozen core (2026-11-14), so those truncate at `1e-4`; n-dodecane at
//! cc-pVDZ/cc-pVDZ-RI all-electron keeps 848 of 848 modes at `1e-4`
//! (2026-12-05), and there the eigensolve was 45-55% of the RPA stage.

use crate::config::{Chi0Backend, Chi0Sparsity, Eigensolver, PdepRpaConfig};
use crate::{energy, quadrature, PdepRpaResult};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::{compute_rpa_intermediates, RiMp2Config, RpaIntermediates};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ndarray::Array2;

/// Gauss-Legendre points of the exact dRPA ([`exact_drpa_config`]).
///
/// From the convergence table in `tests/validation_drpa_frequency.rs`: the
/// smallest order at which the error against the plasmon formula (which has
/// no quadrature) reaches the rounding floor on every system there, frozen
/// core 0 included. All-electron runs need it: the core excitations push the
/// integrand out to large `ω`, and 32 points still miss by 1.4e-8 Eh on
/// water/cc-pVDZ. Past the floor the mapped rule's growing weights amplify
/// rounding, so more points move the energy by about 1e-9 Eh at 200 points.
pub const EXACT_DRPA_QUAD_POINTS: usize = 48;

/// The configuration under which [`run_pdep_rpa_energy`] returns the exact
/// closed-shell dRPA energy: nothing truncated, energy only, dense χ₀,
/// Gauss-Legendre with [`EXACT_DRPA_QUAD_POINTS`] points at `u0 = 0.5`. It
/// always takes the aux-basis log-det route. The CLI's `method.kind = "drpa"`
/// without `[local]` runs exactly this.
pub fn exact_drpa_config(frozen_core: usize, memory_budget_bytes: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        trunc_thresh: 0.0,
        quadrature: crate::config::QuadratureConfig {
            scheme: crate::config::QuadratureScheme::GaussLegendre,
            n_points: EXACT_DRPA_QUAD_POINTS,
            u0: 0.5,
        },
        chi0_backend: Chi0Backend::Dense,
        chi0_sparsity: Chi0Sparsity::Dense,
        memory_budget_bytes,
        need_inv_dielectric_freq: false,
        need_eigenvalues_freq: false,
        ..Default::default()
    }
}

/// [`aux_route_charge_bytes`] on the system `aux` was prepared on (see [`PreparedAux`]).
pub fn aux_route_charge_bytes_on(
    aux: &PreparedAux<'_>,
    config: &PdepRpaConfig,
) -> Result<usize, FerricError> {
    let sys = aux.system();
    aux_route_charge_bytes(sys.mol(), sys.basis(), aux.basis(), config)
}

/// The bytes [`run_pdep_rpa_energy`]'s preflight charges on the aux-basis
/// route, so a caller can refuse a run that cannot fit before its SCF.
pub fn aux_route_charge_bytes(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<usize, FerricError> {
    let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
    Ok(crate::closed_shell_charge(mol, obs, dfbs, config, planes)?
        .1
        .total)
}

/// The construction that produced a [`PdepRpaResult::e_rpa`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpaEnergyRoute {
    /// The PDEP eigensolve at ω = 0, then the frequency loop in the kept modes.
    StaticEigenbasis,
    /// `ln det(I + Π) − tr Π` per frequency in the auxiliary basis, with no
    /// static eigensolve and no mode dropped (`trunc_thresh <= 0`).
    AuxBasisLogDet,
}

impl RpaEnergyRoute {
    /// Stable short name (the Python `PdepRpaResult.route`).
    pub fn as_str(&self) -> &'static str {
        match *self {
            Self::StaticEigenbasis => "static-eigenbasis",
            Self::AuxBasisLogDet => "aux-basis-log-det",
        }
    }

    /// One line for the log and the certificate.
    pub fn describe(&self) -> String {
        match *self {
            Self::StaticEigenbasis => {
                "static eigenbasis (PDEP eigensolve of eps(0), frequency loop in the kept modes)"
                    .to_string()
            }
            Self::AuxBasisLogDet => "aux-basis log-det (ln det(1 + Pi) - tr Pi per frequency, \
                 no static eigensolve, every mode kept)"
                .to_string(),
        }
    }
}

/// How an energy-only closed-shell run of `config` is evaluated, decided from
/// the configuration alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoutePlan {
    /// The aux-basis log-det route: nothing is truncated.
    Aux,
    /// `trunc_thresh > 0` is the only obstacle: certify that it drops nothing
    /// and take the aux route, else the static route.
    CertifyKeepAll,
    /// The static-eigenbasis route, for the reason given.
    Static(&'static str),
}

fn route_plan(config: &PdepRpaConfig, n_atoms: usize) -> RoutePlan {
    if config.need_eigenvalues_freq {
        RoutePlan::Static("the caller asked for the per-frequency eigenvalues")
    } else if config.need_inv_dielectric_freq {
        RoutePlan::Static("the caller asked for the inverse-dielectric stack")
    } else if !matches!(config.chi0_backend, Chi0Backend::Dense) {
        RoutePlan::Static("the Laplace chi0 backend has no aux-basis evaluator")
    } else if !matches!(config.chi0_sparsity.resolve(n_atoms), Chi0Sparsity::Dense) {
        RoutePlan::Static("chi0_sparsity selects the Boys-screened eigensolve")
    } else if config.trunc_thresh > 0.0 {
        // The certificate stands in for the dense eigh's mode count; the
        // Davidson eigensolve converges its modes only to a tolerance, so its
        // runs keep the route they were written for.
        if matches!(config.eigensolver, Eigensolver::Lanczos) && config.trunc_thresh.is_finite() {
            RoutePlan::CertifyKeepAll
        } else {
            RoutePlan::Static("trunc_thresh > 0 with the Davidson eigensolve")
        }
    } else {
        RoutePlan::Aux
    }
}

/// [`run_pdep_rpa_energy`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn run_pdep_rpa_energy_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("run_pdep_rpa_energy_on", rhf)?;
    run_pdep_rpa_energy(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, config)
}

/// Energy-only closed-shell PDEP-RPA: [`crate::run_pdep_rpa`]'s energy, by the
/// aux-basis log-det route when the configuration asks for the energy only
/// with `trunc_thresh <= 0`, the dense χ₀ backend and dense sparsity, or with
/// `trunc_thresh > 0` on the Lanczos eigensolve when the keep-all certificate
/// proves the threshold drops nothing (see the module doc); else by
/// [`crate::run_pdep_rpa`] itself (the reason goes to stderr).
///
/// For a caller that reads `e_rpa` (and `e_rpa_dft_diag`) only: on the
/// aux-basis route the eigenpotential fields are empty (see
/// [`PdepRpaResult::route`]).
pub fn run_pdep_rpa_energy(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    match route_plan(config, mol.atoms.len()) {
        RoutePlan::Static(reason) => {
            note_static_route(reason);
            return crate::run_pdep_rpa(mol, obs, dfbs, op, rhf, config);
        }
        RoutePlan::CertifyKeepAll => {
            // The static route's preflight and intermediates (a fallback must
            // be what `run_pdep_rpa` runs), then the certificate.
            let (pool_charge, inter) = crate::closed_shell_intermediates(
                mol,
                obs,
                dfbs,
                op,
                rhf,
                config,
                &ferric_mp2::omega_ri::RiFit::Coulomb,
            )?;
            return keep_all_or_static(
                &inter,
                (mol, obs, dfbs, op, rhf),
                (config, pool_charge.freq),
                true,
            );
        }
        RoutePlan::Aux => {}
    }
    let pool_charge = crate::preflight_check_closed_shell(
        mol,
        obs,
        dfbs,
        config,
        "PDEP-RPA",
        crate::budget::EnergyRoutePlanes::AuxBasisLogDet,
    )?;
    let mp2_cfg = RiMp2Config {
        frozen_core: config.frozen_core,
        memory_budget_bytes: config.memory_budget_bytes,
        ..Default::default()
    };
    let t_setup = crate::timing::Stage::start("pdep:rpa_intermediates(ERI3+metric+MOtransform)");
    let inter = compute_rpa_intermediates(mol, obs, dfbs, op, rhf, &mp2_cfg)?;
    t_setup.end();
    let (eps_occ, eps_vir) = active_energies(&inter, rhf);
    aux_basis_log_det_energy(&inter, eps_occ, eps_vir, config, pool_charge.freq)
}

/// [`run_pdep_rpa_energy`] from pre-built intermediates (the same contract as
/// [`crate::run_pdep_rpa_from_intermediates`], whose route it falls back to).
#[allow(clippy::too_many_arguments)]
pub fn run_pdep_rpa_energy_from_intermediates(
    inter: &RpaIntermediates,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    energy_from_intermediates_panelled(
        inter,
        (mol, obs, dfbs, op, rhf),
        (config, config.memory_budget_bytes.into()),
        true,
    )
}

/// The system an energy entry runs on: molecule, orbital and aux bases, the
/// operator the intermediates were built with, and the reference.
type SystemRefs<'a> = (
    &'a Molecule,
    &'a PreparedBasis,
    &'a PreparedBasis,
    Operator,
    &'a ScfResult,
);

/// [`run_pdep_rpa_energy_from_intermediates`] with the frequency loop's panel
/// sized by `freq` (the rs-mp2-rpa scan passes what its budget leaves beside
/// its resident planes). `note` prints the stderr line when the static route
/// runs.
pub(crate) fn energy_from_intermediates_panelled(
    inter: &RpaIntermediates,
    sys: SystemRefs<'_>,
    (config, freq): (&PdepRpaConfig, energy::PanelAllowance),
    note: bool,
) -> Result<PdepRpaResult, FerricError> {
    let (mol, obs, dfbs, op, rhf) = sys;
    match route_plan(config, mol.atoms.len()) {
        RoutePlan::Static(reason) => {
            if note {
                note_static_route(reason);
            }
            crate::run_pdep_rpa_from_intermediates_panelled(
                inter,
                mol,
                obs,
                dfbs,
                op,
                rhf,
                (config, freq),
            )
        }
        RoutePlan::CertifyKeepAll => keep_all_or_static(inter, sys, (config, freq), note),
        RoutePlan::Aux => {
            let (eps_occ, eps_vir) = active_energies(inter, rhf);
            aux_basis_log_det_energy(inter, eps_occ, eps_vir, config, freq)
        }
    }
}

/// The active occupied and virtual orbital energies of `inter`.
fn active_energies<'a>(inter: &RpaIntermediates, rhf: &'a ScfResult) -> (&'a [f64], &'a [f64]) {
    let e = rhf.eps_r();
    (
        &e[inter.first_occ..inter.first_occ + inter.nocc],
        &e[inter.nocc_total..inter.nocc_total + inter.nvir],
    )
}

/// [`RoutePlan::CertifyKeepAll`]: the aux route when
/// [`energy::eval_trace_log_summands_aux_certified`] proves `trunc_thresh`
/// drops no static mode, else the static route on the same intermediates
/// (what [`crate::run_pdep_rpa_from_intermediates_panelled`] runs today).
fn keep_all_or_static(
    inter: &RpaIntermediates,
    sys: SystemRefs<'_>,
    (config, freq): (&PdepRpaConfig, energy::PanelAllowance),
    note: bool,
) -> Result<PdepRpaResult, FerricError> {
    let (mol, obs, dfbs, op, rhf) = sys;
    let (eps_occ, eps_vir) = active_energies(inter, rhf);
    let (quad_freqs, quad_weights) = quadrature::build_quadrature(&config.quadrature);
    let t_quad =
        crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet, keep-all certified)");
    let certified = energy::eval_trace_log_summands_aux_certified(
        &inter.b_ov,
        (eps_occ, eps_vir),
        &quad_freqs,
        freq,
        config.trunc_thresh,
    )?;
    t_quad.end();
    match certified {
        Some(summands) => aux_basis_result(
            inter,
            (eps_occ, eps_vir),
            config,
            (quad_freqs, quad_weights),
            &summands,
        ),
        None => {
            if note {
                note_static_route("a static mode lies within trunc_thresh of 1");
            }
            crate::run_pdep_rpa_from_intermediates_panelled(
                inter,
                mol,
                obs,
                dfbs,
                op,
                rhf,
                (config, freq),
            )
        }
    }
}

/// The aux-basis log-det route itself, once it is known to apply.
fn aux_basis_log_det_energy(
    inter: &RpaIntermediates,
    eps_occ: &[f64],
    eps_vir: &[f64],
    config: &PdepRpaConfig,
    freq: energy::PanelAllowance,
) -> Result<PdepRpaResult, FerricError> {
    let (quad_freqs, quad_weights) = quadrature::build_quadrature(&config.quadrature);
    let t_quad = crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet)");
    let summands = energy::eval_trace_log_summands_aux_panelled(
        &inter.b_ov,
        eps_occ,
        eps_vir,
        &quad_freqs,
        freq,
    )?;
    t_quad.end();
    aux_basis_result(
        inter,
        (eps_occ, eps_vir),
        config,
        (quad_freqs, quad_weights),
        &summands,
    )
}

/// The [`PdepRpaResult`] of the aux route from its per-node summands.
fn aux_basis_result(
    inter: &RpaIntermediates,
    (eps_occ, eps_vir): (&[f64], &[f64]),
    config: &PdepRpaConfig,
    (quad_freqs, quad_weights): (Vec<f64>, Vec<f64>),
    summands: &[f64],
) -> Result<PdepRpaResult, FerricError> {
    let e_rpa = energy::rpa_correlation_energy_from_summands(&quad_weights, summands);
    let e_rpa_dft_diag = if config.run_diagnostics {
        Some(crate::diagnostics::ri_drpa_energy(
            &inter.b_ov,
            eps_occ,
            eps_vir,
            &quad_freqs,
            &quad_weights,
            config.memory_budget_bytes,
        )?)
    } else {
        None
    };
    let naux = inter.naux;
    Ok(PdepRpaResult {
        e_rpa,
        n_eigenpotentials: naux,
        eigenvalues_static: Vec::new(),
        eigenpotentials: Array2::zeros((naux, 0)),
        dressed_eigenvectors: Array2::zeros((naux, 0)),
        quad_freqs,
        quad_weights,
        eigenvalues_freq: Array2::zeros((0, 0)),
        inv_dielectric_freq: None,
        e_rpa_dft_diag,
        eigensolver_converged: true,
        route: RpaEnergyRoute::AuxBasisLogDet,
    })
}

/// One stderr line when an energy-only call keeps the static route.
fn note_static_route(reason: &str) {
    eprintln!("[ferric] RPA energy route: static eigenbasis ({reason})");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Water in `basis_name` (STO-3G: 7 functions, 6-31G: 13), with its
    /// converged RHF, for the reference-check tests of the `*_on` entries.
    fn reference_check_water(basis_name: &str) -> (ferric_scf::PreparedSystem, ScfResult) {
        let mol = Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled(basis_name).unwrap();
        let sys = ferric_scf::PreparedSystem::new(mol, &bs).unwrap();
        let rhf = sys
            .solve_rhf(&ferric_scf::rhf::RhfConfig::default())
            .unwrap();
        (sys, rhf)
    }

    fn assert_reference_refused<T>(who: &str, r: Result<T, FerricError>) {
        let msg = r.map(|_| ()).unwrap_err().to_string();
        assert!(
            msg.contains("does not belong to this system"),
            "{who}: {msg}"
        );
    }

    #[test]
    fn on_entries_refuse_a_reference_of_another_system() {
        let (small, _) = reference_check_water("sto-3g");
        let (_large, rhf_large) = reference_check_water("6-31g");
        let aux = small
            .prepare_aux(&ferric_core::basis::bundled("cc-pvdz-ri").unwrap())
            .unwrap();
        let cfg = PdepRpaConfig::default();
        assert_reference_refused(
            "run_pdep_rpa_energy_on",
            run_pdep_rpa_energy_on(&aux, &rhf_large, &cfg),
        );
        assert_reference_refused(
            "run_pdep_rpa_on",
            crate::run_pdep_rpa_on(&aux, &rhf_large, &cfg),
        );
        assert_reference_refused(
            "run_pdep_rpa_fitted_on",
            crate::run_pdep_rpa_fitted_on(
                &aux,
                &rhf_large,
                &cfg,
                &ferric_mp2::omega_ri::RiFit::Coulomb,
            ),
        );
        assert_reference_refused(
            "rpa_analytic_gradient_on",
            crate::gradient_analytic::rpa_analytic_gradient_on(
                &aux,
                &rhf_large,
                &cfg,
                crate::gradient_analytic::RingOrder::Full,
            ),
        );
        assert_reference_refused(
            "rs_mp2_lr_rpa_on",
            crate::rs_mp2_rpa::rs_mp2_lr_rpa_on(&aux, &rhf_large, &Default::default()),
        );
    }
}
