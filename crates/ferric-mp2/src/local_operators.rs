//! The ε-local (amplitude-threshold) terms of a closed-shell RI reference
//! under ANY number of operators, on one shared localization.
//!
//! A method that needs the local MP2 and the local dRPA of several Coulomb-like
//! operators (the range-separated SR-MP2 + LR-RPA scan today; a local RPAx, an
//! attenuated-MP2 + ring hybrid or an operator scan tomorrow) repeats the same
//! three stages per operator. None of them is specific to a method, so they
//! live here once:
//!
//! 1. [`LocalOperatorSession::new`] builds the operator- and
//!    point-independent part ONCE: the λ-Boys occupied localization, the
//!    VV-HV virtual space and the localized Fock blocks
//!    ([`localized_spaces_lambda`]), after the shared early memory check
//!    ([`crate::local_memory::local_memory_check`]);
//! 2. [`LocalOperatorSession::terms`] takes one [`Operator`]: its RI factor
//!    `(P|op|ia)` with its own metric on the shared spaces
//!    ([`assemble_basis_on_spaces`], the same `V_op^{-1/2}` fit the exact RI
//!    code uses, so ε → 0 is the RI number and not an exact-ERI one), its
//!    local MP2 ([`amplitude_lmp2_from_basis`]) and its masked dRPA ring with
//!    the masked second-order term of the SAME problem
//!    ([`amplitude_drpa_on_basis`], whose ε pattern is the ring's, so the
//!    second-order loss cancels inside `ring - dmp2`);
//! 3. the caller assembles the terms (the formulation tables of the method).
//!
//! ## Why here
//!
//! The pieces it composes ([`crate::lmp2_amplitude`], [`crate::drpa_amplitude`])
//! live in this crate, and every local method (`rimp2`, `att-rimp2`, `drpa`,
//! `opmp3`, rs-mp2-rpa) already depends on it, whereas a home in a method
//! crate would make the next local method depend on that method. The
//! certificate line is [`crate::certificate::with_local_masked_ranges`].
//!
//! ## Approximations (what a caller inherits)
//!
//! RI with the global fit (the local fitting-domain knobs `fit_radius_bohr` /
//! `aux_tail_frac` are NOT enabled); ε cutoffs on `(ia|jb)` and its Fock-dressed
//! value in the λ-Boys localized basis, one pattern per operator; dense VV-HV virtuals. The
//! amplitude solvers are closed shell, so an open-shell reference is refused
//! by the checks of the callers' `PreparedAux`.
//!
//! Local errors are one-sided and superlinear in ε; no bound is claimed here.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ScfResult;

use crate::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use crate::drpa_amplitude::{amplitude_drpa_on_basis, AmplitudeDrpaConfig, LocalDrpaMemory};
use crate::lmp2_amplitude::{
    amplitude_lmp2_from_basis, assemble_basis_on_spaces, checked_vvhv, localized_spaces_lambda,
    AmplitudeLmp2Config, CgEnergyTarget, LocalizedSpaces, VvHv, FOCK_SCREEN_KAPPA_DEFAULT,
};
use crate::local_memory::{local_memory_check, LocalShapes};

/// DIIS subspace of the local dRPA Riccati solve, as every production
/// amplitude-dRPA run (the plain damped iteration misses 1e-12 inside 500
/// steps on water).
pub const DRPA_DIIS_SUBSPACE: usize = 6;

/// The explicit ε setting of a local run. There is no default: a local
/// approximation is never on unless the caller states its ε.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalEps {
    /// Amplitude threshold ε on `|(ia|jb)|` (finite, ≥ 0); 0 keeps every
    /// amplitude and reproduces the RI number.
    pub eps: f64,
    /// Width of the smooth cutoff ([`crate::cutoff`]), finite and ≥ 1: 1 is the
    /// sharp mask. Default [`SWITCH_RATIO_DEFAULT`].
    pub switch_ratio: f64,
    /// κ of the Fock-propagated screen ([`AmplitudeLmp2Config::fock_screen`]) in
    /// the MP2 and dRPA terms; `None` reads the integrals alone.
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied orbitals ([`AmplitudeLmp2Config::lambda_boys`]);
    /// 0 is plain Boys.
    pub lambda_boys: f64,
    /// [`AmplitudeLmp2Config::lambda_boys_solver`]. A run that misses its
    /// targets goes on with a warning ([`AmplitudeLmp2Config::family`]).
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The occupied localization ([`AmplitudeLmp2Config::localization`]).
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// Stop of the local-MP2 PCG (its own tolerance, independent of ε).
    pub cg_energy_target: CgEnergyTarget,
}

impl LocalEps {
    /// The settings beside ε that define the energy.
    pub fn maps(&self) -> crate::certificate::LocalMaps {
        crate::certificate::LocalMaps {
            switch_ratio: self.switch_ratio,
            fock_screen: self.fock_screen,
            lambda_boys: self.lambda_boys,
        }
    }

    /// Local at threshold `eps`, the default switch and Fock screen, and the PCG at the library's default energy target.
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            localization: Default::default(),
            cg_energy_target: CgEnergyTarget::default(),
        }
    }

    /// ε must be finite and ≥ 0, the ratio finite and ≥ 1. `who` names the method in the error.
    pub fn validate(&self, who: &str) -> Result<(), FerricError> {
        Cutoff {
            eps: self.eps,
            ratio: self.switch_ratio,
        }
        .validate(&format!("{who} local"))
    }
}

/// The local terms of ONE operator on the shared localization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOperatorTerms {
    /// The local MP2 correlation energy (total; the amplitude solver does not
    /// split spin components).
    pub e_mp2: f64,
    /// The masked second-order term of the dRPA problem (`dMP2`).
    pub dmp2: f64,
    /// The masked dRPA ring correlation energy.
    pub ring: f64,
}

/// One localization shared by every operator and every point of a local run
/// (see the module docs).
pub struct LocalOperatorSession<'a> {
    mol: &'a Molecule,
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    rhf: &'a ScfResult,
    lcfg: AmplitudeLmp2Config,
    dcfg: AmplitudeDrpaConfig,
    vvhv: VvHv,
    spaces: LocalizedSpaces,
    budget: Option<usize>,
    t_loc_s: f64,
}

impl<'a> LocalOperatorSession<'a> {
    /// Validate ε, take the early memory check, and localize once.
    ///
    /// `system` is the molecule, the orbital basis (prepared and as a
    /// [`BasisSet`]) and the aux basis; `who` names the method in errors and
    /// the pre-flight label. The reference must be closed shell (the caller's
    /// `PreparedAux::check_restricted_reference`).
    pub fn new(
        who: &str,
        system: (
            &'a Molecule,
            &'a PreparedBasis,
            &BasisSet,
            &'a PreparedBasis,
        ),
        rhf: &'a ScfResult,
        local: &LocalEps,
        (frozen_core, budget): (usize, Option<usize>),
    ) -> Result<Self, FerricError> {
        let (mol, obs, obs_set, dfbs) = system;
        local.validate(who)?;
        let dcfg = AmplitudeDrpaConfig {
            eps: local.eps,
            switch_ratio: local.switch_ratio,
            fock_screen: local.fock_screen,
            lambda_boys: local.lambda_boys,
            lambda_boys_solver: local.lambda_boys_solver,
            localization: local.localization,
            frozen_core,
            eri3_budget_bytes: budget,
            diis: Some(DRPA_DIIS_SUBSPACE),
            ..Default::default()
        };
        // The dRPA's own assembly config, plus the PCG stop for the MP2.
        let lcfg = AmplitudeLmp2Config {
            cg_energy_target: local.cg_energy_target,
            ..dcfg.assembly_config()
        };
        // One operator's basis is held at a time (dropped before the next),
        // and the dRPA terms are the larger of the two on it.
        let shapes = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), frozen_core)?;
        let model = LocalDrpaMemory {
            direct: None,
            eps: local.eps,
            diis: dcfg.diis,
        };
        local_memory_check(who, &model, &shapes, budget)?;
        // The localization is operator- and point-independent: built once.
        let (vvhv, _) = checked_vvhv(mol, obs, obs_set, rhf, who)?;
        let t_loc = std::time::Instant::now();
        let spaces =
            localized_spaces_lambda(mol, obs, rhf, frozen_core, &vvhv, lcfg.lambda_boys_spec())?;
        Ok(Self {
            mol,
            obs,
            dfbs,
            rhf,
            lcfg,
            dcfg,
            vvhv,
            spaces,
            budget,
            t_loc_s: t_loc.elapsed().as_secs_f64(),
        })
    }

    /// What the occupied localization did.
    pub fn lambda_boys(&self) -> ferric_mo::boys::LambdaBoysReport {
        self.spaces.lambda_boys
    }

    /// The local MP2, the masked second-order term and the masked dRPA ring of
    /// `op`, on the shared spaces and with `op`'s own RI factor and metric.
    pub fn terms(&self, op: Operator) -> Result<LocalOperatorTerms, FerricError> {
        let sys = (self.mol, self.obs, self.dfbs);
        let lb = assemble_basis_on_spaces(
            (self.obs, self.dfbs),
            op,
            (&self.spaces, &self.vvhv),
            self.budget,
            self.t_loc_s,
        )?;
        let mp2 = amplitude_lmp2_from_basis(
            sys,
            op,
            self.rhf,
            (&self.lcfg, &self.vvhv),
            &lb,
            std::time::Instant::now(),
        )?;
        let (ring, second) = amplitude_drpa_on_basis(sys, op, self.rhf, &self.dcfg, &lb, true)?;
        Ok(LocalOperatorTerms {
            e_mp2: mp2.e_corr,
            dmp2: second.expect("second order requested"),
            ring: ring.e_corr,
        })
    }
}
