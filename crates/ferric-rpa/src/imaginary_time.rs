//! Full-range direct RPA in imaginary time, closed shell.
//!
//! The energy denominator of the response function is a sum of decaying exponentials,
//! `d/(d² + ω²) ≈ Σ_k g_k(ω) exp(−d τ_k)` ([`crate::time_quadrature`]), so the response function
//! is `χ(iω) = Σ_k g_k(ω) χ(τ_k)`, and at one time the occupied and virtual orbitals enter as two
//! separate factors ([`crate::lr_local_response`]). The energy is the frequency integral of
//! `ln det(1 + χ) − tr χ` of the log-det route.
//!
//! Without windows the only approximation beyond that route is the sum of exponentials.
//! [`ImaginaryTime::local_fit`] fits each localized occupied on the auxiliary shells near it,
//! and [`ImaginaryTime::propagator`] fades the occupied propagator with distance.
//! Derivation: `book/src/26-rs-mp2-rpa/10-imaginary-time.md`.

use crate::lr_local_fit::{FitOf, LrLocalFit};
use crate::lr_local_response::{
    local_ring, local_terms, LrLocalResponse, ResponseCounts, ResponseData,
};
use crate::quadrature::{grid_of_reference, FrequencyGrid};
use crate::time_quadrature::FULL_RANGE_TARGET;
use crate::PdepRpaConfig;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::FerricError;
use ferric_mo::intermediates::{compute_rpa_intermediates, RpaIntermediates};
use ferric_mo::omega_ri::RiFit;
use ferric_mp2::local_fit_factor::OccupiedCoefficients;
use ferric_scf::{PreparedAux, ScfResult};
use ndarray::{s, Array2};

/// The windows (Ångström) of the imaginary-time route, both absent by default.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImaginaryTime {
    /// Auxiliary shells count whole within the first distance of an occupied orbital's centre
    /// and not at all beyond the second.
    pub local_fit: Option<(f64, f64)>,
    /// The same for the pairs of occupied orbitals of the propagator. Needs `local_fit`.
    pub propagator: Option<(f64, f64)>,
}

impl ImaginaryTime {
    /// Each window with `0 < inner < outer`, and no propagator window without a local fit.
    pub fn validate(&self) -> Result<(), FerricError> {
        for (name, window) in [
            ("local-fit", self.local_fit),
            ("propagator", self.propagator),
        ] {
            let ok = window.is_none_or(|(a, b)| a > 0.0 && a < b && b.is_finite());
            if !ok {
                let (a, b) = window.unwrap_or_default();
                return Err(FerricError::General(format!(
                    "imaginary-time RPA: {name} window ({a}, {b}) A: need 0 < inner < outer"
                )));
            }
        }
        if self.propagator.is_some() && self.local_fit.is_none() {
            return Err(FerricError::General(
                "imaginary-time RPA: the propagator window needs the local-fit window: the \
                 propagator is local in the localized orbitals of that fit"
                    .into(),
            ));
        }
        Ok(())
    }

    /// The windows for a certificate or a printout; `None` without any.
    pub fn describe(&self) -> Option<String> {
        let (a, b) = self.local_fit?;
        let fit = format!("local fit {a} to {b} A");
        Some(match self.propagator {
            Some((c, d)) => format!("{fit}, propagator {c} to {d} A"),
            None => fit,
        })
    }
}

/// An imaginary-time energy, Eh.
#[derive(Debug, Clone)]
pub struct ImaginaryTimeEnergy {
    /// dRPA correlation energy.
    pub e_rpa: f64,
    /// The frequency grid of the energy integral.
    pub grid: FrequencyGrid,
    /// The exponential sum and the work done.
    pub counts: ResponseCounts,
    /// Wall time of the localization, the integrals and the fits before the response, s (0
    /// without a local fit).
    pub setup_seconds: f64,
}

/// The canonical occupieds on every auxiliary function: the metric-dressed integrals themselves.
struct WholeFactor {
    b_ov: Array2<f64>,
    functions: Vec<usize>,
    nocc: usize,
    nvir: usize,
}

impl OccupiedCoefficients for WholeFactor {
    fn occupieds(&self) -> usize {
        self.nocc
    }
    fn virtuals(&self) -> usize {
        self.nvir
    }
    fn functions(&self, _: usize) -> &[usize] {
        &self.functions
    }
    fn coefficients(&self, k: usize) -> Result<Array2<f64>, FerricError> {
        let columns = s![.., k * self.nvir..(k + 1) * self.nvir];
        Ok(self.b_ov.slice(columns).to_owned())
    }
}

/// Bytes the run holds at least, whatever the windows: the response function at every time.
fn least_bytes(naux: usize) -> usize {
    crate::time_quadrature::DEFAULT_TIMES
        .saturating_mul(naux)
        .saturating_mul(naux)
        .saturating_mul(8)
}

/// Bytes of the run without windows: the integrals and their copy by function, and the response
/// function at every time.
fn whole_bytes((nocc, nvir): (usize, usize), naux: usize) -> usize {
    nocc.saturating_mul(nvir)
        .saturating_mul(naux)
        .saturating_mul(16)
        .saturating_add(least_bytes(naux))
}

/// The memory check from the molecule and the sizes alone, for a driver to make before the
/// reference SCF. `nmo` counts the orbitals the SCF will keep.
///
/// # Errors
/// A frozen core that leaves nothing to correlate, or a run over the budget.
pub fn imaginary_time_preflight(
    mol: &Molecule,
    (nmo, naux): (usize, usize),
    frozen_core: usize,
    setting: &ImaginaryTime,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let spaces = OrbitalSpaces::restricted(mol, nmo, frozen_core)?;
    let space = spaces.closed_shell()?;
    let need = match setting.local_fit {
        Some(_) => least_bytes(naux),
        None => whole_bytes((space.nocc, space.nvir), naux),
    };
    ferric_core::memory::check_alloc(
        &format!("imaginary-time RPA (naux {naux})"),
        need,
        ferric_core::memory::resolve_budget_bytes(budget),
    )
}

/// The dRPA correlation energy of the closed-shell `rhf` in imaginary time, with the Coulomb
/// interaction in the fitting set of `aux`. Reads the frozen core, the frequency grid and the
/// memory budget of `config`.
///
/// # Errors
/// A reference of another system or an open shell, no virtual orbitals, a closed gap, a bad
/// window, or a run over the budget.
pub fn imaginary_time_rpa_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    setting: &ImaginaryTime,
) -> Result<ImaginaryTimeEnergy, FerricError> {
    setting.validate()?;
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    aux.check_virtual_orbitals("imaginary_time_rpa_on", rhf)?;
    ferric_scf::occupations::require_gap(sys.mol(), rhf, "dRPA")?;
    let spaces = rhf.orbital_spaces(sys.mol(), config.frozen_core)?;
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    let sizes = (nmo, aux.basis().nbasis());
    let budget = config.memory_budget_bytes;
    imaginary_time_preflight(sys.mol(), sizes, config.frozen_core, setting, budget)?;
    let grid = grid_of_reference(&config.quadrature, sys.mol(), rhf, config.frozen_core)?;
    let budget = ferric_core::memory::resolve_budget_bytes(budget);
    let ring = match setting.local_fit {
        Some((inner, outer)) => {
            let response = setting
                .propagator
                .map(|propagator| LrLocalResponse { propagator });
            let fit = LrLocalFit {
                inner,
                outer,
                response,
            };
            let of = FitOf {
                op: sys.op(),
                metric: RiFit::Coulomb,
                key: "imaginary-time RPA local fit",
                kernel_target: FULL_RANGE_TARGET,
            };
            local_terms(
                (sys.basis(), aux.basis()),
                of,
                (rhf, &spaces, sys.mol()),
                (&fit, response.as_ref(), &config.quadrature),
                (budget, config.frozen_core),
            )?
        }
        None => {
            let space = spaces.closed_shell()?;
            let _held = ferric_core::memory::pool::reserve_global(
                "imaginary-time RPA (integrals)",
                8 * space.nocc * space.nvir * aux.basis().nbasis(),
            )?;
            let inter = compute_rpa_intermediates(
                sys.basis(),
                aux.basis(),
                sys.op(),
                rhf,
                &spaces,
                Some(budget),
            )?;
            whole_ring(inter, rhf.eps_r(), &grid)?
        }
    };
    Ok(ImaginaryTimeEnergy {
        e_rpa: ring.ring,
        grid,
        counts: ring.counts,
        setup_seconds: ring.setup_seconds,
    })
}

/// The ring from the metric-dressed integrals of the canonical orbitals, nothing left out.
fn whole_ring(
    inter: RpaIntermediates,
    eps: &[f64],
    grid: &FrequencyGrid,
) -> Result<crate::lr_local_response::LocalRing, FerricError> {
    let space = inter.orbital_space();
    let eps_vir = space.virtuals().energies(eps).to_vec();
    let eps_occ = space.active_occupied().energies(eps);
    let f_oo = Array2::from_diag(&ndarray::aview1(eps_occ));
    let centres = vec![[0.0; 3]; inter.nocc];
    let identity = Array2::eye(inter.naux);
    let factor = WholeFactor {
        functions: (0..inter.naux).collect(),
        nocc: inter.nocc,
        nvir: inter.nvir,
        b_ov: inter.b_ov,
    };
    let data = ResponseData {
        coefficients: &factor,
        dress: identity.view(),
        f_oo: f_oo.view(),
        eps_vir: &eps_vir,
        occupied_centres: &centres,
        kernel_target: FULL_RANGE_TARGET,
    };
    local_ring(&data, None, grid)
}
