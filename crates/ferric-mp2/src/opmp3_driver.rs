//! One OP-MP3 run, shared by the CLI (`method.kind = "opmp3"`) and Python
//! (`ferric.run_opmp3`): the restricted reference SCF (RHF/ROHF, or RKS/ROKS
//! for a functional), the HF-Fock semicanonical reference with `E_HF[ρ]` and
//! `E_NBS` ([`crate::opmp3_reference`]), the MP3 amplitudes, `W^(2)`,
//! `W^(3)` and every model ([`crate::opmp3`]).
//!
//! The amplitude stage takes one of two routes ([`Opmp3Route`](crate::opmp3_driver::Opmp3Route)): a
//! closed-shell (RHF/RKS) reference with RI integrals takes the spin-adapted
//! spatial route of [`crate::opmp3_closed_shell`]; every other run (open
//! shell, exact integrals) takes the spin-blocked unrestricted MP3 of
//! [`crate::u_mp3`], which is also the closed-shell route's test oracle.
//!
//! Every total is `E_HF[ρ] + E_NBS + E_c(model)` (the paper's definition).
//!
//! The drivers take the [`PreparedSystem`](ferric_scf::PreparedSystem)
//! (molecule with the basis set's ECP applied, prepared basis, Coulomb
//! Schwarz bounds, context) and a fitting basis prepared on it
//! ([`PreparedAux`](ferric_scf::PreparedAux)), so the reference, the HF Fock
//! build and the amplitudes all see one molecule and one basis.

use crate::opmp3::{paper_x_ss, Opmp3Models, WMatrices, PAPER_X_SS};
use crate::opmp3_closed_shell::{cs_opmp3_plan, cs_opmp3_w, CsOpmp3Shape};
use crate::opmp3_reference::{occupations, opmp3_reference, Opmp3Reference};
use crate::third_order::Output;
use crate::u_mp3::{
    u_mp3_plan, u_mp3_w, UMp3Channels, UMp3Config, UMp3Dims, UMp3Eri, UMp3EriKind,
    UMp3SpinReference,
};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::{PreparedAux, PreparedSystem, ScfResult, Spin};
use ferric_tensors::store::{storage_policy, StoragePolicy};

/// SCF density-change threshold of the reference when none is given. The
/// correlation energy moves to first order with the orbitals, so the run's
/// floor is about `|E_c| · density_conv` (≈ 1e-9 Ha here).
pub const OPMP3_DENSITY_CONV: f64 = 1e-8;
/// SCF energy-change threshold of the reference when none is given.
pub const OPMP3_ENERGY_CONV: f64 = 1e-10;
/// Schwarz threshold of the exact J/K build of the HF Fock matrices.
pub const OPMP3_FOCK_THRESH: f64 = 1e-12;

/// Which reference determinant to start from.
#[derive(Debug, Clone, PartialEq)]
pub enum Opmp3RefKind {
    /// RHF (singlet) or ROHF (open shell).
    Hf,
    /// RKS (singlet) or ROKS (open shell) with this libxc functional name.
    Dft(String),
}

impl Opmp3RefKind {
    /// `"hf"` → [`Self::Hf`], anything else a functional name. Empty is an error.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.is_empty() {
            return Err(
                "reference must be \"hf\" or a functional name, got an empty string".into(),
            );
        }
        Ok(if t.eq_ignore_ascii_case("hf") {
            Self::Hf
        } else {
            Self::Dft(t.to_string())
        })
    }

    /// The name used to look up the paper's `x_ss` (`"hf"` or the functional).
    pub fn name(&self) -> &str {
        match self {
            Self::Hf => "hf",
            Self::Dft(f) => f,
        }
    }
}

/// Integrals of the amplitude and W stage (the reference Fock is always exact).
#[derive(Debug, Clone, Copy)]
pub enum Opmp3Integrals<'a> {
    /// Exact four-centre (the paper's choice).
    Exact,
    /// Coulomb-metric RI with this auxiliary basis, prepared on the run's
    /// system ([`PreparedAux::basis_for`] refuses one of another system).
    Ri(&'a PreparedAux<'a>),
}

/// Settings of [`run_opmp3`].
#[derive(Debug, Clone)]
pub struct Opmp3Config {
    /// Reference determinant.
    pub reference: Opmp3RefKind,
    /// Same-spin damping of SSD-OPMP3. `None` = the paper's printed value for
    /// the reference ([`paper_x_ss`]); a reference without one is an error.
    pub x_ss: Option<f64>,
    /// Lowest occupied orbitals of each spin left out of the correlation and
    /// of `E_NBS` (the paper correlates every electron).
    pub frozen_core: usize,
    /// SCF iteration cap (`None` = the library default).
    pub scf_max_iter: Option<usize>,
    /// SCF energy-change threshold (`None` = [`OPMP3_ENERGY_CONV`]).
    pub scf_energy_conv: Option<f64>,
    /// SCF density-change threshold (`None` = [`OPMP3_DENSITY_CONV`]).
    pub scf_density_conv: Option<f64>,
    /// Memory budget in bytes (`None` = the resolved process budget).
    pub memory_budget_bytes: Option<usize>,
}

impl Opmp3Config {
    /// The paper's SSD-OPMP3 run on `reference`: its printed `x_ss`,
    /// all electrons, default SCF thresholds.
    pub fn new(reference: Opmp3RefKind) -> Self {
        Opmp3Config {
            reference,
            x_ss: None,
            frozen_core: 0,
            scf_max_iter: None,
            scf_energy_conv: None,
            scf_density_conv: None,
            memory_budget_bytes: None,
        }
    }

    /// The `x_ss` of this run, or why there is none.
    pub fn resolved_x_ss(&self) -> Result<f64, FerricError> {
        let x = self
            .x_ss
            .or_else(|| paper_x_ss(self.reference.name()))
            .ok_or_else(|| {
                let printed = PAPER_X_SS
                    .iter()
                    .map(|(k, x)| format!("{k} {x}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                FerricError::General(format!(
                    "opmp3: the paper prints no SSD-OPMP3 x_ss for reference {:?}; give x_ss \
                     explicitly (printed: {printed})",
                    self.reference.name()
                ))
            })?;
        if !x.is_finite() {
            return Err(FerricError::General(format!(
                "opmp3: x_ss must be finite, got {x}"
            )));
        }
        Ok(x)
    }
}

/// Result of [`run_opmp3`]. Every energy in Hartree.
#[derive(Debug, Clone)]
pub struct Opmp3Result {
    /// The reference SCF energy as converged (the KS energy for DFT).
    pub e_scf: f64,
    /// HF energy of the reference density.
    pub e_hf: f64,
    /// Non-Brillouin singles energy (active occupied, both spins).
    pub e_nbs: f64,
    /// Second-order doubles energy by spin channel.
    pub e2: UMp3Channels,
    /// Third-order energy by spin channel.
    pub e3: UMp3Channels,
    /// `W^(2)` and `W^(3)` per spin and channel.
    pub w: WMatrices,
    /// Model correlation energies.
    pub models: Opmp3Models,
    /// `max |F_ia|` per spin in the semicanonical basis.
    pub max_ov: [f64; 2],
    /// Orbital counts of the amplitude stage.
    pub dims: UMp3Dims,
    /// Bytes the amplitude stage pre-flighted at its peak.
    pub peak_bytes: usize,
    /// SCF iterations of the reference.
    pub scf_iterations: usize,
}

impl Opmp3Result {
    /// `E_HF + E_NBS + e_c`, the total of a model correlation energy.
    pub fn total(&self, e_c: f64) -> f64 {
        self.e_hf + self.e_nbs + e_c
    }
}

/// The SCF settings of [`opmp3_scf`]: exact J/K, the thresholds of `config`
/// (or [`OPMP3_ENERGY_CONV`] / [`OPMP3_DENSITY_CONV`]), the functional of a
/// DFT reference.
pub fn opmp3_scf_config(config: &Opmp3Config) -> RhfConfig {
    let mut cfg = RhfConfig::default()
        .with_energy_conv(config.scf_energy_conv.unwrap_or(OPMP3_ENERGY_CONV))
        .with_density_conv(config.scf_density_conv.unwrap_or(OPMP3_DENSITY_CONV));
    cfg.three_index_budget_bytes = config.memory_budget_bytes.unwrap_or(0);
    cfg.max_iter = config.scf_max_iter.unwrap_or(cfg.max_iter);
    if let Opmp3RefKind::Dft(f) = &config.reference {
        cfg.xc = Some(f.clone());
    }
    // An unset fit next to a functional is RI-J/RI-K in the restricted solver.
    ferric_scf::scf_jk::defaults::fill_omitted_fits(&mut cfg)
        .expect("no J/K setting is named, so none can contradict another");
    cfg
}

/// The reference SCF of `config` on `sys` (restricted: RHF/RKS for a
/// singlet, ROHF/ROKS otherwise), exact J/K, screening with the system's
/// kind ([`PreparedSystem::screening`]). Unconverged is an error.
pub fn opmp3_scf(sys: &PreparedSystem, config: &Opmp3Config) -> Result<ScfResult, FerricError> {
    let mut cfg = opmp3_scf_config(config);
    cfg.screening = sys.screening();
    let scf = if sys.mol().multiplicity == 1 {
        sys.solve_rhf(&cfg)?
    } else {
        sys.solve_rohf(&cfg)?
    };
    if !scf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: scf.iterations,
            last_energy: scf.energy,
        });
    }
    Ok(scf)
}

/// Which amplitude stage an OP-MP3 run takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opmp3Route {
    /// Closed-shell (RHF/RKS) reference, RI integrals: the spin-adapted
    /// spatial route ([`crate::opmp3_closed_shell`]).
    ClosedShellRi,
    /// The spin-blocked unrestricted MP3 ([`crate::u_mp3`]): any reference,
    /// exact or RI integrals.
    SpinBlocked,
}

impl Opmp3Route {
    /// The default route: [`Self::ClosedShellRi`] for a restricted
    /// closed-shell reference with RI integrals, else [`Self::SpinBlocked`].
    pub fn select(scf: &ScfResult, integrals: Opmp3Integrals<'_>) -> Self {
        match (scf.spin, integrals) {
            (Spin::Restricted, Opmp3Integrals::Ri(_)) => Self::ClosedShellRi,
            _ => Self::SpinBlocked,
        }
    }

    /// The default route of a run planned from shapes alone (before the SCF):
    /// [`opmp3_scf`] solves RHF/RKS for a singlet.
    pub fn select_planned(mol: &Molecule, ri: bool) -> Self {
        if ri && mol.multiplicity == 1 {
            Self::ClosedShellRi
        } else {
            Self::SpinBlocked
        }
    }
}

/// OP-MP3 on an existing converged reference `scf` (any spin type), on the
/// default route ([`Opmp3Route::select`]).
pub fn opmp3_on(
    sys: &PreparedSystem,
    scf: &ScfResult,
    integrals: Opmp3Integrals<'_>,
    config: &Opmp3Config,
) -> Result<Opmp3Result, FerricError> {
    let route = Opmp3Route::select(scf, integrals);
    opmp3_on_route(sys, scf, integrals, config, route)
}

/// The amplitude-stage output both routes produce.
struct Amplitudes {
    w: WMatrices,
    e2: UMp3Channels,
    e3: UMp3Channels,
    dims: UMp3Dims,
    peak_bytes: usize,
}

/// The amplitude stage of `route` on the semicanonical reference `r`.
fn amplitudes(
    sys: &PreparedSystem,
    r: &Opmp3Reference,
    integrals: Opmp3Integrals<'_>,
    config: &Opmp3Config,
    route: Opmp3Route,
) -> Result<Amplitudes, FerricError> {
    let spin = |s: usize| UMp3SpinReference {
        mos: &r.spins[s].mos,
        eps: &r.spins[s].eps,
        nocc: r.spins[s].nocc,
    };
    let aux = match integrals {
        Opmp3Integrals::Exact => None,
        Opmp3Integrals::Ri(aux) => Some(aux.basis_for(sys)?),
    };
    match (route, aux) {
        (Opmp3Route::ClosedShellRi, None) => Err(FerricError::General(
            "opmp3: the closed-shell route is RI only; exact integrals take the spin-blocked \
             route"
                .into(),
        )),
        (Opmp3Route::ClosedShellRi, Some(aux)) => {
            let cs = cs_opmp3_w(
                sys.basis(),
                aux,
                Operator::coulomb(),
                spin(0),
                config.frozen_core,
                config.memory_budget_bytes,
            )?;
            Ok(Amplitudes {
                w: cs.w,
                e2: cs.e2,
                e3: cs.e3,
                dims: cs.dims,
                peak_bytes: cs.peak_bytes,
            })
        }
        (Opmp3Route::SpinBlocked, aux) => {
            let u = u_mp3_w(
                sys.basis(),
                Operator::coulomb(),
                [spin(0), spin(1)],
                aux.map_or(UMp3Eri::Exact, |aux| UMp3Eri::Ri { aux }),
                &UMp3Config {
                    frozen_core: config.frozen_core,
                    memory_budget_bytes: config.memory_budget_bytes,
                },
            )?;
            Ok(Amplitudes {
                w: u.w,
                e2: u.e2,
                e3: u.e3,
                dims: u.dims,
                peak_bytes: u.peak_bytes,
            })
        }
    }
}

/// [`opmp3_on`] on an explicit `route`. [`Opmp3Route::ClosedShellRi`] on a
/// reference that is not restricted closed shell, or with exact integrals,
/// is refused with the reason; [`Opmp3Route::SpinBlocked`] runs anything.
pub fn opmp3_on_route(
    sys: &PreparedSystem,
    scf: &ScfResult,
    integrals: Opmp3Integrals<'_>,
    config: &Opmp3Config,
    route: Opmp3Route,
) -> Result<Opmp3Result, FerricError> {
    sys.check_reference(scf)?;
    ferric_scf::occupations::check_perturbative_reference(
        sys.mol(),
        scf,
        config.frozen_core,
        "OP-MP3",
    )?;
    let x_ss = config.resolved_x_ss()?;
    if route == Opmp3Route::ClosedShellRi && scf.spin != Spin::Restricted {
        return Err(FerricError::General(format!(
            "opmp3: the closed-shell RI route needs a restricted closed-shell (RHF/RKS) \
             reference, got a {:?} one; open-shell references take the spin-blocked route",
            scf.spin
        )));
    }
    let prep = sys.basis();
    let r: Opmp3Reference = opmp3_reference(
        sys.ctx(),
        sys.mol(),
        prep,
        sys.bounds(),
        OPMP3_FOCK_THRESH,
        scf,
    )?;
    let e_nbs = r.e_nbs(config.frozen_core)?;
    let a = amplitudes(sys, &r, integrals, config, route)?;
    let models = Opmp3Models::evaluate(&a.w, x_ss)?;
    Ok(Opmp3Result {
        e_scf: r.e_scf,
        e_hf: r.e_hf,
        e_nbs,
        e2: a.e2,
        e3: a.e3,
        w: a.w,
        models,
        max_ov: [r.spins[0].max_ov(), r.spins[1].max_ov()],
        dims: a.dims,
        peak_bytes: a.peak_bytes,
        scf_iterations: scf.iterations,
    })
}

/// The amplitude-stage peak (bytes) of an OP-MP3 run on `mol` with `nbas`
/// basis functions, `naux` auxiliary functions (`None` = exact integrals)
/// and `frozen_core`, from shapes alone (before the SCF), on the route the
/// run will take ([`Opmp3Route::select_planned`]), checked against
/// `budget_bytes`. Every basis function counts as an orbital (a linearly
/// dependent basis drops some, so this can refuse a run the post-SCF check
/// admits, never the reverse).
///
/// # Errors
///
/// The route's minimum (every store out of memory at the narrowest widths)
/// does not fit, or impossible occupations.
pub fn opmp3_preflight(
    mol: &Molecule,
    nbas: usize,
    naux: Option<usize>,
    frozen_core: usize,
    budget_bytes: usize,
) -> Result<usize, FerricError> {
    let (na, nb) = occupations(mol)?;
    let active = |n: usize| crate::rimp2::active_occ(n, frozen_core);
    if Opmp3Route::select_planned(mol, naux.is_some()) == Opmp3Route::ClosedShellRi {
        let shape = CsOpmp3Shape {
            no: active(na)?,
            nv: nbas.saturating_sub(na),
            nbas,
            naux: naux.unwrap_or(0),
        };
        let (_, plan) = cs_opmp3_plan(shape, budget_bytes);
        plan.check()?;
        return Ok(plan.peak_bytes());
    }
    let dims = UMp3Dims {
        no_a: active(na)?,
        no_b: active(nb)?,
        nv_a: nbas.saturating_sub(na),
        nv_b: nbas.saturating_sub(nb),
        nbas,
        naux: naux.unwrap_or(0),
        frozen_core,
    };
    let kind = if naux.is_some() {
        UMp3EriKind::Ri
    } else {
        UMp3EriKind::Exact
    };
    let on = (storage_policy().unwrap_or(StoragePolicy::Auto), None);
    let (_, plan) = u_mp3_plan(dims, kind, Output::W, budget_bytes, on);
    plan.check()?;
    Ok(plan.peak_bytes())
}

/// The whole run: [`opmp3_scf`], then [`opmp3_on`].
pub fn run_opmp3(
    sys: &PreparedSystem,
    integrals: Opmp3Integrals<'_>,
    config: &Opmp3Config,
) -> Result<Opmp3Result, FerricError> {
    config.resolved_x_ss()?;
    let scf = opmp3_scf(sys, config)?;
    opmp3_on(sys, &scf, integrals, config)
}
