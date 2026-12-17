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
//!    point-independent part ONCE: the plain-Boys occupied localization, the
//!    VV-HV virtual space and the localized Fock blocks
//!    ([`localized_spaces_lambda`]), after the memory pre-flight
//!    ([`local_operator_preflight`]);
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
//! `aux_tail_frac` are NOT enabled); ε masks on `|(ia|jb)|` in the plain-Boys
//! localized basis, one pattern per operator; dense VV-HV virtuals. The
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

use crate::drpa_amplitude::{amplitude_drpa_on_basis, exact_drpa_peak_bytes, AmplitudeDrpaConfig};
use crate::lmp2_amplitude::{
    amplitude_lmp2_from_basis, assemble_basis_on_spaces, checked_vvhv, localized_spaces_lambda,
    AmplitudeLmp2Config, CgEnergyTarget, LocalizedSpaces, VvHv,
};

/// DIIS subspace of the local dRPA Riccati solve, as every production
/// amplitude-dRPA run (the plain damped iteration misses 1e-12 inside 500
/// steps on water).
const DRPA_DIIS_SUBSPACE: usize = 6;

/// The explicit ε setting of a local run. There is no default: a local
/// approximation is never on unless the caller states its ε.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalEps {
    /// Amplitude threshold ε on `|(ia|jb)|` (finite, ≥ 0); 0 keeps every
    /// amplitude and reproduces the RI number.
    pub eps: f64,
    /// Stop of the local-MP2 PCG (its own tolerance, independent of ε).
    pub cg_energy_target: CgEnergyTarget,
}

impl LocalEps {
    /// Local at threshold `eps`, the PCG at the library's default energy target.
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            cg_energy_target: CgEnergyTarget::default(),
        }
    }

    /// ε must be finite and ≥ 0. `who` names the method in the error.
    pub fn validate(&self, who: &str) -> Result<(), FerricError> {
        if self.eps.is_finite() && self.eps >= 0.0 {
            Ok(())
        } else {
            Err(FerricError::General(format!(
                "{who} local: eps must be finite and >= 0 (got {})",
                self.eps
            )))
        }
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

/// The pre-flight a local run takes before any 3-index tensor exists: refuse
/// a run whose resident planes cannot fit the budget.
///
/// `(no, nv)` are the active occupied and localized virtual counts. Charged:
/// the RI factor `(P|op|ia)` and metric of ONE operator (a session holds one
/// operator's basis at a time and drops it before the next), and, at ε = 0
/// where the pattern keeps everything, the dRPA Riccati peak
/// ([`exact_drpa_peak_bytes`], the closed form the exact local-dRPA callers
/// use). At ε > 0 the ragged sets and the solve are smaller than that bound
/// and are charged by the solvers themselves when they are built
/// (`charge_mo_side` in `riccati_masked_solve` and the LMP2 assembly), so
/// charging the bound there would refuse runs that fit.
pub fn local_operator_preflight(
    who: &str,
    (naux, nbasis): (usize, usize),
    (no, nv): (usize, usize),
    (eps, diis, budget): (f64, Option<usize>, Option<usize>),
) -> Result<(), FerricError> {
    let factor = naux.saturating_mul(no).saturating_mul(nv).saturating_mul(8);
    let metric = naux.saturating_mul(naux).saturating_mul(8);
    let ring = if eps == 0.0 {
        exact_drpa_peak_bytes(no, nv, diis)
    } else {
        0
    };
    ferric_core::memory::check_alloc(
        &format!(
            "{who} local preflight (naux={naux}, no={no}, nv={nv}, nbasis={nbasis}, eps={eps:e}; \
             RI factor + metric of one operator{})",
            if ring > 0 { " + exact dRPA peak" } else { "" }
        ),
        factor.saturating_add(metric).saturating_add(ring),
        ferric_core::memory::resolve_budget_bytes(budget),
    )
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
    /// Validate ε, take the pre-flight, and localize once.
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
        let lcfg = AmplitudeLmp2Config {
            cg_energy_target: local.cg_energy_target,
            fock_screen: None,
            ..AmplitudeLmp2Config::plain_boys(local.eps, frozen_core, budget)
        };
        let dcfg = AmplitudeDrpaConfig {
            eps: local.eps,
            frozen_core,
            eri3_budget_bytes: budget,
            diis: Some(DRPA_DIIS_SUBSPACE),
            ..Default::default()
        };
        // The localization is operator- and point-independent: built once.
        let (vvhv, _) = checked_vvhv(mol, obs, obs_set, rhf, who)?;
        let nocc = (mol.nelec() as usize) / 2;
        let no = crate::rimp2::active_occ(nocc, frozen_core)?;
        local_operator_preflight(
            who,
            (dfbs.nbasis(), obs.nbasis()),
            (no, vvhv.c_vloc.ncols()),
            (local.eps, dcfg.diis, budget),
        )?;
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
