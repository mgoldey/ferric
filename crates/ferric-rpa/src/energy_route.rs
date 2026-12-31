//! Which construction evaluates an RPA correlation energy.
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
//! A positive threshold keeps the static route even when it would drop nothing:
//! `Π(0)` is close to singular in practice (`λ_min(0) − 1` measured at
//! −3e-16 on water/cc-pVDZ with and without frozen core, 5.7e-7 on n-octane
//! and 6.1e-7 on n-hexadecane at cc-pVDZ/cc-pVDZ-RI, 2026-11-14; 9.1e-7 on
//! n-dodecane all-electron, naux 1036 of which 848 clear `1e-4`, 2026-12-05),
//! so a test that every mode clears `1e-4` would fail on every
//! system and cost one more `ε̃` build. Built and measured 2026-12-05 as a
//! Cholesky certificate at the smallest node: it failed at n-dodecane and
//! cost 0.11-0.15 s per run, so it was withdrawn. (The CLI printed that run
//! as "848 / 848" kept: the denominator was the kept list's own length;
//! [`PdepRpaResult::n_aux_modes`] is the total now.)

use crate::config::{Chi0Backend, Chi0Sparsity, PdepRpaConfig};
use crate::{energy, quadrature, PdepRpaResult};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::intermediates::{compute_rpa_intermediates, RpaIntermediates};
use ferric_mo::omega_ri::RiFit;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ndarray::Array2;

/// The configuration under which [`run_pdep_rpa_energy`] returns the exact
/// closed-shell dRPA energy: the defaults (nothing truncated, dense χ₀, the
/// elliptic frequency rule), energy only. It always takes the aux-basis log-det route. The CLI's `method.kind = "drpa"`
/// without `[local]` runs exactly this.
pub fn exact_drpa_config(frozen_core: usize, memory_budget_bytes: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core,
        memory_budget_bytes,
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
    Ok(aux_route_charge(mol, obs, dfbs, config)?.total)
}

/// [`aux_route_charge_bytes`] with its phases and the AO tier the run takes
/// ([`crate::budget::ScanCharge`]): the persistent planes plus the largest of
/// the build phase (AO tensor at the tier the budget admits, plus the stream
/// chunk) and the dRPA phase. The charge of the rs-mp2-rpa scan's Coulomb
/// stage less its spin phase, by construction
/// ([`crate::budget::phased_run_charge`]).
pub fn aux_route_charge(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<crate::budget::ScanCharge, FerricError> {
    let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
    Ok(crate::closed_shell_charge(mol, obs, obs.nbasis(), dfbs, config, planes)?.1)
}

/// [`aux_route_charge`] on the system `aux` was prepared on.
pub fn aux_route_charge_on(
    aux: &PreparedAux<'_>,
    config: &PdepRpaConfig,
) -> Result<crate::budget::ScanCharge, FerricError> {
    let sys = aux.system();
    aux_route_charge(sys.mol(), sys.basis(), aux.basis(), config)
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

/// Why `config` must keep the static-eigenbasis route, decided from the
/// configuration alone; `None` when the aux-basis log-det route may run.
pub(crate) fn static_route_required(config: &PdepRpaConfig) -> Option<&'static str> {
    if config.need_eigenvalues_freq {
        Some("the caller asked for the per-frequency eigenvalues")
    } else if config.need_inv_dielectric_freq {
        Some("the caller asked for the inverse-dielectric stack")
    } else if !matches!(config.chi0_backend, Chi0Backend::Dense) {
        Some("the Laplace chi0 backend has no aux-basis evaluator")
    } else if !matches!(config.chi0_sparsity, Chi0Sparsity::Dense) {
        Some("chi0_sparsity selects the Boys-screened eigensolve")
    } else if config.trunc_thresh > 0.0 {
        Some("trunc_thresh > 0 truncates the static modes")
    } else {
        None
    }
}

/// `config` with the exact energy denominator: what the plan, the memory
/// charge and the route choice of an energy-only run read. The log-det loops
/// take the Laplace form of the denominator as per-`ia` factors
/// ([`crate::laplace_chi0::backend_scale_factors`]), so it changes neither
/// their cost nor their memory.
fn with_exact_denominator(config: &PdepRpaConfig) -> PdepRpaConfig {
    PdepRpaConfig {
        chi0_backend: Chi0Backend::Dense,
        ..config.clone()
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

/// [`run_pdep_rpa_energy_on`] with an explicit RI fitting metric (see
/// [`crate::run_pdep_rpa_fitted`]).
///
/// # Errors
/// As [`crate::run_pdep_rpa_fitted_on`].
pub fn run_pdep_rpa_energy_fitted_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &ferric_mo::omega_ri::RiFit,
) -> Result<PdepRpaResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("run_pdep_rpa_energy_fitted_on", rhf)?;
    let refs = (sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf);
    crate::fitted_rpa(refs, config, fit, true)
}

/// Energy-only closed-shell PDEP-RPA: [`crate::run_pdep_rpa`]'s energy, by the
/// aux-basis log-det route when the configuration asks for the energy only
/// with `trunc_thresh <= 0` and dense sparsity (either χ₀ backend), else by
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
    ferric_scf::occupations::require_gap(mol, rhf, "RPA")?;
    let kernel = config.chi0_backend;
    let requested = config;
    let config = &with_exact_denominator(config);
    if let Some(reason) = static_route_required(config) {
        note_static_route(reason);
        let config = requested;
        return crate::run_pdep_rpa(mol, obs, dfbs, op, rhf, config);
    }
    // B(P|ia) on the tensor store when the in-core plan does not fit (or
    // under `storage = "disk"`): see `crate::b_ov_store`.
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    if let Some(plan) = crate::b_ov_store::plan_stored_route(mol, obs, nmo, dfbs, config)? {
        let (summands, naux, grid) = crate::b_ov_store::stored_aux_summands(
            (mol, obs, dfbs, op, rhf),
            (config, kernel),
            &plan,
        )?;
        let e_rpa = energy::rpa_correlation_energy_from_summands(&grid.weights, &summands);
        return Ok(aux_route_result(naux, e_rpa, grid, None));
    }
    let mut pool_charge = crate::preflight_check_closed_shell(
        mol,
        obs,
        nmo,
        dfbs,
        config,
        "RPA",
        crate::budget::EnergyRoutePlanes::AuxBasisLogDet,
    )?;
    // The AO tier's budget (what the persistent planes leave).
    let ao_budget =
        crate::b_ov_store::ao_source_budget(pool_charge.ao_budget(), dfbs.nbasis(), obs.nbasis())?;
    let t_setup = crate::timing::Stage::start("pdep:rpa_intermediates(ERI3+metric+MOtransform)");
    let inter = compute_rpa_intermediates(
        obs,
        dfbs,
        op,
        rhf,
        &rhf.orbital_spaces(mol, config.frozen_core)?,
        Some(ao_budget),
    )?;
    t_setup.end();
    let freq = pool_charge.reserve_drpa_phase()?;
    let eps = inter.orbital_space().active_energies(rhf.eps_r());
    aux_basis_log_det_energy(&inter, eps, (config, kernel), freq)
}

/// [`run_u_pdep_rpa_energy`] on the system `aux` was prepared on (see
/// [`PreparedAux`]): `scf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn run_u_pdep_rpa_energy_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    let bases = (sys.mol(), sys.basis(), aux.basis());
    run_u_pdep_rpa_energy(bases, sys.op(), scf, config, fit)
}

/// Energy-only open-shell dRPA (UHF or ROHF reference): the energy of
/// [`crate::run_u_pdep_rpa_fitted`], by the aux-basis log-det route under the
/// conditions of [`run_pdep_rpa_energy`] and the Coulomb fit, else by that
/// function (the reason goes to stderr).
///
/// The log-det route keeps both spins' `B(P|ia)` on the tensor store
/// ([`crate::u_b_ov_store`]): one plan puts them in memory, on disk or
/// recomputes them, with the same bits on every tier. The spin-summed
/// `ε̃ = I + Π_α + Π_β` comes from the closed-shell panel loop with two
/// channels. ROHF singles are reported apart
/// ([`PdepRpaResult::e_singles`]). The eigenpotential fields are empty (see
/// [`PdepRpaResult::route`]).
pub fn run_u_pdep_rpa_energy(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    scf: &ScfResult,
    config: &PdepRpaConfig,
    fit: &RiFit,
) -> Result<PdepRpaResult, FerricError> {
    let kernel = config.chi0_backend;
    let requested = config;
    let config = &with_exact_denominator(config);
    let reason = if !fit.is_coulomb() {
        Some("the fit is not the Coulomb one")
    } else if config.run_diagnostics {
        Some("run_diagnostics reads the dense B(P|ia)")
    } else {
        static_route_required(config)
    };
    // The static route also words the refusal of a restricted reference.
    if reason.is_some() || matches!(scf.spin, ferric_scf::Spin::Restricted) {
        if let Some(reason) = reason {
            note_static_route(reason);
        }
        return crate::run_u_pdep_rpa_fitted(mol, obs, dfbs, op, scf, requested, fit);
    }
    let e_singles = crate::reference_singles(mol, scf, config.frozen_core)?;
    let view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let store = crate::u_b_ov_store::UStore::new(
        format!("U-dRPA aux log-det (naux={})", dfbs.nbasis()),
        (mol, obs, dfbs, &view),
        config.frozen_core,
        (Default::default(), config.quadrature.n_points),
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )?;
    crate::refuse_ungapped_spins(store.energies())?;
    let grid = quadrature::build_quadrature(&config.quadrature, &store.energies())?;
    let mut b = store.build(op, false, &RiFit::Coulomb)?;
    let t = crate::timing::Stage::start("updep:freq_quad(aux-basis logdet, stored B)");
    let summands = store.trace_log_summands_on(kernel, &mut b, None, &grid.freqs)?;
    t.end();
    let e_rpa = energy::rpa_correlation_energy_from_summands(&grid.weights, &summands);
    let r = aux_route_result(dfbs.nbasis(), e_rpa, grid, None);
    Ok(PdepRpaResult { e_singles, ..r })
}

/// The [`crate::u_b_ov_store::UStorePlan`] [`run_u_pdep_rpa_energy`] makes for
/// this system and `config` on the log-det route.
pub fn u_aux_route_plan(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &PdepRpaConfig,
) -> Result<crate::u_b_ov_store::UStorePlan, FerricError> {
    let shape = crate::u_b_ov_store::u_store_shape(
        (mol, obs, dfbs),
        [obs.nbasis(); 2],
        config.frozen_core,
        config.quadrature.n_points,
    )?;
    crate::u_b_ov_store::UStorePlan::decide(
        "U-dRPA aux log-det",
        shape,
        Default::default(),
        ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes),
    )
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
pub(crate) type SystemRefs<'a> = (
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
    ferric_scf::occupations::require_gap(mol, rhf, "RPA")?;
    if let Some(reason) = static_route_required(config) {
        if note {
            note_static_route(reason);
        }
        return crate::run_pdep_rpa_from_intermediates_panelled(
            inter,
            mol,
            obs,
            dfbs,
            op,
            rhf,
            (
                config,
                freq,
                crate::inverse_dielectric::placement(
                    (config.quadrature.n_points, inter.naux),
                    true,
                )?,
            ),
        );
    }
    let eps = inter.orbital_space().active_energies(rhf.eps_r());
    aux_basis_log_det_energy(inter, eps, (config, Chi0Backend::Dense), freq)
}

/// The aux-basis log-det route itself, once it is known to apply.
fn aux_basis_log_det_energy(
    inter: &RpaIntermediates,
    (eps_occ, eps_vir): (&[f64], &[f64]),
    (config, kernel): (&PdepRpaConfig, Chi0Backend),
    freq: energy::PanelAllowance,
) -> Result<PdepRpaResult, FerricError> {
    let grid = quadrature::build_quadrature(&config.quadrature, &[(eps_occ, eps_vir)])?;
    let t_quad = crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet)");
    let summands = energy::eval_trace_log_summands_aux_on(
        kernel,
        &inter.b_ov,
        (eps_occ, eps_vir),
        &grid.freqs,
        freq,
    )?;
    t_quad.end();
    let e_rpa = energy::rpa_correlation_energy_from_summands(&grid.weights, &summands);
    let e_rpa_dft_diag = if config.run_diagnostics {
        Some(crate::diagnostics::ri_drpa_energy(
            &inter.b_ov,
            eps_occ,
            eps_vir,
            &grid.freqs,
            &grid.weights,
            config.memory_budget_bytes,
        )?)
    } else {
        None
    };
    Ok(aux_route_result(inter.naux, e_rpa, grid, e_rpa_dft_diag))
}

/// The [`PdepRpaResult`] of the aux-basis log-det route: the energy, the
/// quadrature, and empty eigenpotential fields (see
/// [`PdepRpaResult::route`]).
pub(crate) fn aux_route_result(
    naux: usize,
    e_rpa: f64,
    grid: quadrature::FrequencyGrid,
    e_rpa_dft_diag: Option<f64>,
) -> PdepRpaResult {
    PdepRpaResult {
        e_rpa,
        e_singles: None,
        n_eigenpotentials: naux,
        eigenvalues_static: Vec::new(),
        eigenpotentials: Array2::zeros((naux, 0)),
        dressed_eigenvectors: Array2::zeros((naux, 0)),
        quad_freqs: grid.freqs,
        quad_weights: grid.weights,
        eigenvalues_freq: Array2::zeros((0, 0)),
        inv_dielectric_freq: None,
        e_rpa_dft_diag,
        eigensolver_converged: true,
        route: RpaEnergyRoute::AuxBasisLogDet,
    }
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
                &ferric_mo::omega_ri::RiFit::Coulomb,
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
