//! Two-step CASSCF: CAS-CI with RDMs, then a quasi-Newton orbital step.
//!
//! Single root, spin-summed RDMs, real orbitals, chemist notation. The start
//! is a closed-shell RHF reference; the active space is the `n_active`
//! orbitals above the `n_core` doubly occupied ones. Equations and the
//! validation record: `book/src/17-multireference/05-casscf.md#casscf`.
//!
//! One macro iteration at orbitals `C = [C_c | C_a | C_v]`:
//!
//! ```text
//!   D^c   = 2 C_c C_cᵀ          F^I = h + J[D^c] − ½ K[D^c]
//!   E_core = E_nuc + ½ Tr[D^c (h + F^I)]
//!   CAS-CI on  h_eff = C_aᵀ F^I C_a,  (tu|vw)        → γ, Γ, E
//!   D^a   = C_a γ C_aᵀ          F^A = J[D^a] − ½ K[D^a]
//!   F_pi  = 2 (F^I_pi + F^A_pi)                       (core column i)
//!   F_pt  = Σ_u F^I_pu γ_ut + Σ_uvw (pu|vw) Γ_tuvw    (active column t)
//!   g_pq  = 2 (F_pq − F_qp),   p > q nonredundant
//! ```
//!
//! with `F^I`, `F^A` in the MO basis on the right-hand sides. The rotation is
//! `C' = C exp(K)`, `K_pq = κ_pq = −K_qp` for `p > q`, and `g_pq = ∂E/∂κ_pq`.
//! The nonredundant pairs are core-active `(t, i)`, core-virtual `(a, i)` and
//! active-virtual `(a, t)`.
//!
//! The step is inverse BFGS in the current orbital frame (no transport of
//! earlier steps), started from the reciprocal of an approximate diagonal
//! Hessian ([`crate::casscf::CasScfProblem::approx_hessian_diag`], floored), with the
//! largest step element capped and a reset to the diagonal whenever the
//! energy rises. This is the optimizer of `scripts/prototypes/casscf_proto.py`.
//!
//! Optionally ([`CasScfConfig::canonicalize`]) the returned orbitals are
//! canonical: the core and virtual blocks of `F^I + F^A` are diagonal and the
//! active orbitals are natural orbitals (see [`crate::casscf::canonicalize`]).
//!
//! The active space may have `n_alpha != n_beta`: the energy and gradient
//! depend on the spin-summed RDMs only, and the CI root is the lowest of the
//! `(n_alpha, n_beta)` sector. The orbitals stay one restricted set.
//!
//! The two-electron integrals come from [`CasScfConfig::integrals`]: the
//! dense `nbas^4` AO block when it fits in half of the numeric budget,
//! otherwise direct J/K builds and a direct `(pu|vw)` half transform every
//! iteration with no `nbas^4` array (see [`crate::casscf_ints`]). With
//! `FERRIC_TIMING=1`, [`crate::casscf::optimize`] prints a phase table.

use crate::canonical::{eigh, BlockCanonicalizer};
pub use crate::casscf_ints::CasScfIntegrals;
use crate::casscf_ints::IntegralBackend;
pub use crate::casscf_stability::{CasScfStability, CasScfStabilityMode};
use crate::granularity::{self, Region};
use crate::integrals::ActiveSpaceIntegrals;
use crate::panel_rows::place;
use crate::{
    has_lower_root, run_cas_ci_on_integrals_timed, CasCiConfig, CasCiRdms, CasCiResult, RootStart,
};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::Reservation;
use ferric_core::mol::Molecule;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::hcore_ecp;
use ferric_mp2::ao_eri::AoEri;
use ferric_scf::ScfResult;
use ferric_tensors::store::{memory_only_notice, Panels, Residency, Tier};
use ndarray::{s, Array2, ArrayView2};

/// Settings of a two-step CASSCF run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasScfConfig {
    /// Number of active spatial orbitals.
    pub n_active: usize,
    /// Active electrons `(n_alpha, n_beta)`. The CI root is the lowest state
    /// of that `M_s` sector.
    pub n_elec_active: (usize, usize),
    /// Doubly occupied inactive orbitals below the active space.
    pub n_core: usize,
    /// Convergence: `‖g‖₂` below this ...
    pub grad_tol: f64,
    /// ... and `|E_k − E_{k−1}|` below this (Ha), both at the same iteration.
    pub energy_tol: f64,
    /// Macro-iteration cap. A run that reaches it returns with
    /// [`CasScfResult::converged`] false.
    pub max_iter: usize,
    /// Cap on `max_k |s_k|` of each orbital step (radians), for both
    /// optimizers.
    pub max_step: f64,
    /// Floor on `|H_diag|` of the approximate diagonal Hessian: the initial
    /// inverse Hessian of BFGS, the Davidson preconditioner of the AH step.
    pub hdiag_floor: f64,
    /// Residual threshold of every CAS-CI solve (Davidson, or the dense
    /// eigensolve on spaces of at most [`crate::DENSE_SOLVE_MAX_DETS`]
    /// determinants).
    pub ci_conv_thresh: f64,
    /// Davidson subspace size.
    pub ci_max_subspace: usize,
    /// Davidson iteration cap. A CI solve that misses `ci_conv_thresh` is an
    /// error at any macro iteration.
    pub ci_max_iter: usize,
    /// Memory ceiling in bytes (see [`CasCiConfig::memory_budget_bytes`]).
    /// The integral route's arrays, the transform chain and the CI are
    /// charged to it.
    pub memory_budget_bytes: Option<usize>,
    /// Return canonical orbitals ([`canonicalize()`]) and
    /// [`CasScfResult::mo_energy`].
    pub canonicalize: bool,
    /// Where the two-electron integrals come from ([`CasScfIntegrals::Auto`]
    /// by default).
    pub integrals: CasScfIntegrals,
    /// The orbital step ([`CasScfOptimizer::AugmentedHessian`] by default).
    pub optimizer: CasScfOptimizer,
    /// Stopping rule of the Davidson solve of each augmented-Hessian step
    /// ([`AhForcing::Quadratic`] by default); unused by BFGS.
    pub ah_forcing: AhForcing,
    /// Second-order check of the converged point
    /// ([`CasScfStabilityMode::Follow`] by default: a saddle is followed
    /// down, never returned as converged; see
    /// [`crate::casscf_stability`]).
    pub stability: CasScfStabilityMode,
    /// Iteration and subspace limits of that check's eigensolve; one that
    /// reaches them is extended once
    /// ([`ferric_scf::stability::davidson_lowest_confirmed`]) before its
    /// verdict is INDETERMINATE.
    pub stability_limits: ferric_scf::stability::StabilityLimits,
    /// Contraction rotation of the [`CasScfIntegrals::Direct`] J/K builds
    /// (`ferric_scf::direct_jk::gc_rotation`), with the meaning of
    /// `RhfConfig::gc_rotation`: `None` = `FERRIC_GC_ROTATE`, then `auto`.
    /// Pass the reference SCF's value so the CASSCF builds follow it (the
    /// CLI passes `[scf] gc_rotation`). The other integral routes ignore it.
    pub gc_rotation: Option<ferric_scf::direct_jk::GcRotate>,
    /// J/K digest of the [`CasScfIntegrals::Direct`] builds
    /// (`ferric_scf::quartet_scatter::JkDigest`), with the meaning of
    /// `RhfConfig::jk_digest`: `None` = `FERRIC_JK_DIGEST`, then `pair`. The
    /// CLI passes `[scf] jk_digest`. The other integral routes ignore it.
    pub jk_digest: Option<ferric_scf::quartet_scatter::JkDigest>,
    /// Shared-primitive kernel of the [`CasScfIntegrals::Direct`] builds
    /// (`ferric_scf::direct_jk::GcKernel`), with the meaning of
    /// `RhfConfig::gc_kernel`: `None` = `FERRIC_GC_KERNEL`, then `off`. The
    /// CLI passes `[scf] gc_kernel`. The other integral routes ignore it.
    pub gc_kernel: Option<ferric_scf::direct_jk::GcKernel>,
}

/// Residual at which the Davidson solve of an augmented-Hessian step stops:
/// `‖(H − λ) s + g‖ <= η ‖g‖`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AhForcing {
    /// `η = min(0.1, ‖g‖)`: the step is solved more tightly as the gradient
    /// falls (the inexact-Newton forcing term of quadratic convergence).
    #[default]
    Quadratic,
    /// A constant `η` in `(0, 1)`: fewer Hessian-vector products per step
    /// for a less exact step.
    Constant(f64),
}

impl AhForcing {
    /// The relative residual `η` at the gradient norm `gn`.
    pub fn eta(&self, gn: f64) -> f64 {
        match *self {
            AhForcing::Quadratic => gn.min(0.1),
            AhForcing::Constant(eta) => eta,
        }
    }
}

/// The orbital step of the two-step macro iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CasScfOptimizer {
    /// Augmented-Hessian step on the exact fixed-RDM orbital Hessian, with a
    /// trust radius ([`crate::casscf_newton`]): 1/5 to 3/4 of the macro
    /// iterations of BFGS on the tested systems. The Hessian-vector products come from a
    /// kernel over occupied MO integrals built once per macro iteration.
    #[default]
    AugmentedHessian,
    /// Inverse BFGS from the approximate diagonal Hessian (no Hessian
    /// products; more macro iterations).
    Bfgs,
}

impl CasScfOptimizer {
    /// Strict parse of a config value: `"ah"` or `"bfgs"`.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "ah" => Ok(CasScfOptimizer::AugmentedHessian),
            "bfgs" => Ok(CasScfOptimizer::Bfgs),
            other => Err(format!(
                "optimizer must be \"ah\" or \"bfgs\", got {other:?}"
            )),
        }
    }

    /// `"ah"` or `"bfgs"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            CasScfOptimizer::AugmentedHessian => "ah",
            CasScfOptimizer::Bfgs => "bfgs",
        }
    }
}

impl Default for CasScfConfig {
    fn default() -> Self {
        CasScfConfig {
            n_active: 0,
            n_elec_active: (0, 0),
            n_core: 0,
            grad_tol: 1e-7,
            energy_tol: 1e-12,
            max_iter: 300,
            max_step: 0.2,
            hdiag_floor: 0.05,
            ci_conv_thresh: 1e-10,
            ci_max_subspace: 50,
            ci_max_iter: 200,
            memory_budget_bytes: None,
            canonicalize: false,
            integrals: CasScfIntegrals::default(),
            optimizer: CasScfOptimizer::default(),
            ah_forcing: AhForcing::default(),
            stability: CasScfStabilityMode::default(),
            stability_limits: Default::default(),
            gc_rotation: None,
            jk_digest: None,
            gc_kernel: None,
        }
    }
}

/// Class of a nonredundant orbital rotation `(p, q)`, `p > q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationClass {
    /// `(t, i)`: active `t`, core `i`.
    CoreActive,
    /// `(a, i)`: virtual `a`, core `i`.
    CoreVirtual,
    /// `(a, t)`: virtual `a`, active `t`.
    ActiveVirtual,
}

/// Everything evaluated at one set of orbitals.
#[derive(Debug, Clone)]
pub struct CasScfPoint {
    /// CAS-CI energy `E_core + E_active` (Ha).
    pub e_total: f64,
    /// Orbital gradient over [`CasScfProblem::pairs`], `g_k = ∂E/∂κ_k`.
    pub gradient: Vec<f64>,
    /// The full matrix `2 (F − Fᵀ)` (`nmo x nmo`), including the redundant
    /// core-core and active-active blocks.
    pub gradient_matrix: Array2<f64>,
    /// Inactive Fock matrix `F^I` in the MO basis.
    pub f_inactive: Array2<f64>,
    /// Active Fock matrix `F^A` in the MO basis.
    pub f_active: Array2<f64>,
    /// Generalized Fock matrix `F` (columns of virtual orbitals are zero).
    pub f_general: Array2<f64>,
    /// The CAS-CI solve at these orbitals (CI vector, RDMs, residual).
    pub ci: CasCiResult,
}

impl CasScfPoint {
    /// The spin-summed RDMs of the CI root.
    pub fn rdms(&self) -> &CasCiRdms {
        // `evaluate` always requests RDMs.
        self.ci
            .rdms
            .as_ref()
            .expect("CasScfPoint is built with compute_rdms = true")
    }
}

/// The CAS energy functional of one molecule and active-space partition:
/// AO integrals, partition and the nonredundant rotation pairs.
pub struct CasScfProblem<'a> {
    pub(crate) prep: &'a PreparedBasis,
    mol: Molecule,
    h_ao: Array2<f64>,
    pub(crate) ints: IntegralBackend,
    route: CasScfIntegrals,
    nbas: usize,
    pub(crate) nmo: usize,
    e_nuc: f64,
    pub(crate) n_core: usize,
    pub(crate) n_active: usize,
    pub(crate) ci_config: CasCiConfig,
    /// The settings the problem was built from (`optimize` checks that its
    /// own config agrees on the partition and the CI settings).
    pub(crate) config: CasScfConfig,
    pub(crate) pairs: Vec<(usize, usize)>,
    classes: Vec<RotationClass>,
    _mem: Reservation,
}

/// The active space, the electron counts and the step controls against `nmo`
/// orbitals of `mol`.
fn check_partition(mol: &Molecule, nmo: usize, config: &CasScfConfig) -> Result<(), FerricError> {
    let (na, nb) = config.n_elec_active;
    let (nc, nact) = (config.n_core, config.n_active);
    if nact == 0 {
        return Err(FerricError::General(
            "CASSCF: n_active must be >= 1".to_string(),
        ));
    }
    if nact > crate::strings::MAX_ACTIVE_ORBITALS {
        return Err(FerricError::General(format!(
            "CASSCF: n_active = {nact} exceeds the {}-orbital CI string limit",
            crate::strings::MAX_ACTIVE_ORBITALS
        )));
    }
    check_step_controls(config)?;
    if na > nact || nb > nact {
        return Err(FerricError::General(format!(
            "CASSCF: active electrons per spin (α={na}, β={nb}) exceed n_active ({nact})"
        )));
    }
    if nc + nact > nmo {
        return Err(FerricError::General(format!(
            "CASSCF: n_core({nc}) + n_active({nact}) exceeds the number of MOs ({nmo})"
        )));
    }
    let nelec = mol.nelec() as usize;
    if 2 * nc + na + nb != nelec {
        return Err(FerricError::General(format!(
            "CASSCF: 2*n_core({nc}) + active(α={na}+β={nb}) = {} != molecule nelec {nelec}",
            2 * nc + na + nb
        )));
    }
    Ok(())
}

/// What the orbital optimizer holds, with `w` rows of the integral tensor read
/// at once.
fn reserve_optimizer(
    plan: &mut MemoryPlan,
    route: &CasScfIntegrals,
    optimizer: CasScfOptimizer,
    [nbas, nmo, nc, nact, naux]: [usize; 5],
    w: usize,
) {
    let npair = nact * nc + (nmo - nc - nact) * (nc + nact);
    match optimizer {
        CasScfOptimizer::Bfgs => {
            plan.reserve(
                "inverse BFGS Hessian",
                npair.saturating_mul(npair),
                Lifetime::Resident,
            );
        }
        CasScfOptimizer::AugmentedHessian => {
            let nocc = nc + nact;
            let blocks = nmo.saturating_mul(nmo).saturating_mul(nact * nact);
            let kernel = nmo.saturating_mul(nocc).saturating_pow(2);
            plan.reserve(
                "orbital Hessian W and occupied kernel L, Davidson subspace",
                blocks
                    .saturating_add(kernel)
                    .saturating_add(
                        (2 * crate::casscf_newton::AH_MAX_DAVIDSON + 8).saturating_mul(npair),
                    )
                    .saturating_add(8 * nbas * nbas),
                Lifetime::Resident,
            );
            // (pq|jk), (pj|qk) over the occupied orbitals, then beside
            // them their active blocks and the Γ contractions of W.
            plan.reserve(
                "(pq|jk), (pj|qk), their active blocks and Γ contractions",
                route
                    .hessian_transient_elems((nbas, nmo, nocc), naux, w)
                    .max(
                        kernel
                            .saturating_mul(2)
                            .saturating_add(blocks.saturating_mul(3)),
                    ),
                Lifetime::Transient,
            );
        }
    }
}

impl<'a> CasScfProblem<'a> {
    /// Set up the functional for `nmo` orbitals (the column count of the
    /// orbitals later passed in). Validates the partition and the electron
    /// count, charges the integral route's arrays ([`CasScfIntegrals`]) to
    /// the memory budget, then builds `h` and the integral source (the dense
    /// AO block, or the Schwarz table and engines of the direct route).
    pub fn new(
        mol: &Molecule,
        prep: &'a PreparedBasis,
        nmo: usize,
        config: &CasScfConfig,
    ) -> Result<Self, FerricError> {
        Self::build(mol, prep, nmo, config, None)
    }

    /// [`Self::new`] on the dense route with the AO block `eri` (row-major
    /// `nbas^4`, `(mn|ls)`) in place of the exact integrals: the oracle that
    /// the RI route equals when fed its own reconstructed block
    /// ([`crate::ri::RiTensor::reconstruct_ao_eri`]). `config.integrals`
    /// must be [`CasScfIntegrals::Dense`].
    #[doc(hidden)]
    pub fn new_with_ao_eri(
        mol: &Molecule,
        prep: &'a PreparedBasis,
        nmo: usize,
        config: &CasScfConfig,
        eri: Vec<f64>,
    ) -> Result<Self, FerricError> {
        let n = prep.nbasis();
        if config.integrals != CasScfIntegrals::Dense || eri.len() != n.pow(4) {
            return Err(FerricError::General(format!(
                "CASSCF: an AO block needs integrals = dense and nbas^4 = {} elements, got {} \
                 and {}",
                n.pow(4),
                config.integrals.as_str(),
                eri.len()
            )));
        }
        Self::build(mol, prep, nmo, config, Some(eri))
    }

    fn build(
        mol: &Molecule,
        prep: &'a PreparedBasis,
        nmo: usize,
        config: &CasScfConfig,
        eri: Option<Vec<f64>>,
    ) -> Result<Self, FerricError> {
        let (nc, nact) = (config.n_core, config.n_active);
        check_partition(mol, nmo, config)?;
        config.integrals.validate()?;
        let nbas = prep.nbasis();
        let npair = nact * nc + (nmo - nc - nact) * (nc + nact);
        let budget =
            MemoryPlan::from_global_pool(config.memory_budget_bytes, String::new()).budget_bytes();
        let route = config
            .integrals
            .resolve(nbas, nmo, nact, (config.memory_budget_bytes, budget));
        let naux = match route.aux() {
            Some(aux) => crate::ri::aux_prepared(mol, aux)?.nbasis(),
            None => 0,
        };
        // Everything beside the integral tensor, `w` rows of it read at once.
        let plan_for = |w: usize| {
            let (resident, transient) = route.plan_elems((nbas, nmo, nact, nc.max(nact)), naux, w);
            let mut plan = MemoryPlan::from_global_pool(
                config.memory_budget_bytes,
                format!(
                    "CASSCF {} integrals + (pu|vw) (nbas={nbas}, n_active={nact})",
                    route.as_str()
                ),
            );
            if route.want(nbas, naux, w).is_none() {
                plan.reserve("Schwarz table", resident, Lifetime::Resident);
            }
            plan.reserve(
                "(pu|vw) transform intermediates",
                transient,
                Lifetime::Transient,
            );
            plan.reserve(
                "(pu|vw), J/K and MO Fock matrices",
                nmo.saturating_mul(nact.saturating_pow(3))
                    .saturating_add(8 * nbas * nbas),
                Lifetime::Resident,
            );
            reserve_optimizer(
                &mut plan,
                &route,
                config.optimizer,
                [nbas, nmo, nc, nact, naux],
                w,
            );
            plan
        };
        let ci_config = CasCiConfig {
            n_active: nact,
            n_elec_active: config.n_elec_active,
            active_start: nc,
            conv_thresh: config.ci_conv_thresh,
            max_subspace: config.ci_max_subspace,
            max_iter: config.ci_max_iter,
            memory_budget_bytes: config.memory_budget_bytes,
            held_bytes: 0,
            compute_rdms: true,
        };
        let (plan, residency) = match (route.want(nbas, naux, nbas), &eri) {
            (None, _) => (plan_for(nbas), Residency::memory(nbas)),
            // A caller's block is in memory already.
            (Some(want), Some(_)) => {
                let mut plan = plan_for(nbas);
                let held = want.charged_elems(Tier::Memory);
                plan.reserve(&want.label, held, Lifetime::Resident);
                (plan, Residency::memory(nbas))
            }
            (Some(_), None) => place(
                "casscf-integral-panels",
                route.row_shape(nbas, naux),
                config.memory_budget_bytes,
                (plan_for, crate::ci_floor_bytes(&ci_config)),
                |w| {
                    route
                        .want(nbas, naux, w)
                        .expect("the dense and RI routes keep a tensor")
                },
            )?,
        };
        let mem = plan.commit()?;
        let h_ao = hcore_ecp(prep, mol, prep.basis_set());
        let ints = match eri {
            Some(eri) => IntegralBackend::Dense(AoEri::from_vec(nbas, nbas, eri)?),
            None => IntegralBackend::new(
                mol,
                prep,
                route,
                residency,
                config.gc_rotation,
                config.jk_digest,
                config.gc_kernel,
            )?,
        };

        let mut pairs = Vec::with_capacity(npair);
        let mut classes = Vec::with_capacity(npair);
        for t in nc..nc + nact {
            for i in 0..nc {
                pairs.push((t, i));
                classes.push(RotationClass::CoreActive);
            }
        }
        for a in nc + nact..nmo {
            for i in 0..nc {
                pairs.push((a, i));
                classes.push(RotationClass::CoreVirtual);
            }
        }
        for a in nc + nact..nmo {
            for t in nc..nc + nact {
                pairs.push((a, t));
                classes.push(RotationClass::ActiveVirtual);
            }
        }
        let ci_config = CasCiConfig {
            // The AO reservation stays held for the problem's lifetime; the CI
            // gets what is left of the same ceiling, so the two stages cannot
            // each claim the whole budget (with no pool installed `commit`
            // debits nothing, and with a pool an explicit budget still binds).
            memory_budget_bytes: config.memory_budget_bytes,
            held_bytes: plan.peak_bytes(),
            ..ci_config
        };
        if config.optimizer == CasScfOptimizer::AugmentedHessian {
            // Read by every product of the step; an AO J/K build replaces it
            // only to rounding, so it is not a tier of the same tensor.
            let kernel = nmo.saturating_mul(nc + nact).saturating_pow(2);
            memory_only_notice(
                "CASSCF: the occupied kernel of the orbital Hessian",
                kernel.saturating_mul(std::mem::size_of::<f64>()),
            )?;
        }
        crate::ci_storage_notice(&ci_config)?;
        Ok(CasScfProblem {
            mol: mol.clone(),
            prep,
            h_ao,
            ints,
            route,
            nbas,
            nmo,
            e_nuc: mol.nuclear_repulsion(),
            n_core: nc,
            n_active: nact,
            ci_config,
            config: *config,
            pairs,
            classes,
            _mem: mem,
        })
    }

    /// Nonredundant rotation pairs `(p, q)`, `p > q`: core-active, then
    /// core-virtual, then active-virtual.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// Class of each entry of [`Self::pairs`].
    pub fn classes(&self) -> &[RotationClass] {
        &self.classes
    }

    pub(crate) fn check_orbitals(&self, c: &Array2<f64>) -> Result<(), FerricError> {
        if c.dim() != (self.nbas, self.nmo) {
            return Err(FerricError::General(format!(
                "CASSCF: orbitals have shape {:?}, expected ({}, {})",
                c.dim(),
                self.nbas,
                self.nmo
            )));
        }
        Ok(())
    }

    /// The integral route the problem was built with (`Auto` resolved to
    /// `Dense` or `Direct`).
    pub fn integrals(&self) -> CasScfIntegrals {
        self.route
    }

    /// `F^I` (AO basis) and `E_core` at orbitals `c`.
    fn inactive(&self, c: &Array2<f64>) -> Result<(Array2<f64>, f64), FerricError> {
        let nc = self.n_core;
        if nc == 0 {
            return Ok((self.h_ao.clone(), self.e_nuc));
        }
        let cc = c.slice(s![.., 0..nc]);
        let dc = 2.0 * cc.dot(&cc.t());
        let two = 2.0 * Array2::<f64>::eye(nc);
        let (j, k) = self.ints.jk_factored(self.prep, &dc, cc, two.view())?;
        let fi = &self.h_ao + &j - &(0.5 * &k);
        let e_core = self.e_nuc + 0.5 * (&dc * &(&self.h_ao + &fi)).sum();
        Ok((fi, e_core))
    }

    fn solve_ci(
        &self,
        ca: ArrayView2<'_, f64>,
        fi_ao: &Array2<f64>,
        eri_act: Vec<f64>,
        e_core: f64,
        compute_rdms: bool,
        root: RootStart<'_>,
        acc: &mut PhaseAccumulator,
    ) -> Result<CasCiResult, FerricError> {
        let ints = ActiveSpaceIntegrals {
            n_active: self.n_active,
            h: ca.t().dot(fi_ao).dot(&ca),
            eri: eri_act,
            e_core,
        };
        let cfg = CasCiConfig {
            compute_rdms,
            ..self.ci_config
        };
        let ci = run_cas_ci_on_integrals_timed(ints, &cfg, root, acc)?;
        // The CI flag is the residual criterion ‖Hc − Ec‖ < ci_conv_thresh
        // (when Davidson's correction vector vanishes it stops and reports
        // unconverged; the dense fallback sets the flag from the residual
        // alone). The
        // gradient error is first order in the residual, so the returned
        // root must itself meet ci_conv_thresh.
        if !ci_root_accepted(ci.converged, ci.residual_norm, self.ci_config.conv_thresh) {
            return Err(FerricError::General(format!(
                "CASSCF: CAS-CI residual {:.2e} did not reach ci_conv_thresh {:e} \
                 in {} iterations (raise ci_max_iter or ci_max_subspace)",
                ci.residual_norm, self.ci_config.conv_thresh, ci.iterations
            )));
        }
        Ok(ci)
    }

    /// Active Fock matrix `F^A = J[D^a] − ½ K[D^a]`, `D^a = C_a γ C_aᵀ`, in
    /// the MO basis of `c`, for any symmetric active 1-RDM `gamma`. Linear in
    /// `gamma` (to the integral screening of the direct route).
    pub fn active_fock(
        &self,
        c: &Array2<f64>,
        gamma: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        self.check_orbitals(c)?;
        let (nc, na) = (self.n_core, self.n_active);
        if gamma.dim() != (na, na) {
            return Err(FerricError::General(format!(
                "CASSCF: active 1-RDM has shape {:?}, expected ({na}, {na})",
                gamma.dim()
            )));
        }
        let ca = c.slice(s![.., nc..nc + na]);
        let da = ca.dot(gamma).dot(&ca.t());
        let (j, k) = self.ints.jk_factored(self.prep, &da, ca, gamma.view())?;
        let fa_ao = &j - &(0.5 * &k);
        Ok(c.t().dot(&fa_ao).dot(c))
    }

    /// `(pu|vw)` at orbitals `c`, `p` over all MOs and `u, v, w` active,
    /// flat `[((p n_a + u) n_a + v) n_a + w]`, from the problem's integral
    /// route.
    pub fn paaa(&self, c: &Array2<f64>) -> Result<Vec<f64>, FerricError> {
        self.check_orbitals(c)?;
        let (nc, na) = (self.n_core, self.n_active);
        self.ints
            .paaa(self.prep, c.view(), c.slice(s![.., nc..nc + na]))
    }

    /// CI-relaxed CAS-CI energy at orbitals `c` (no RDMs, no gradient).
    pub fn energy(&self, c: &Array2<f64>) -> Result<f64, FerricError> {
        self.check_orbitals(c)?;
        let (nc, na) = (self.n_core, self.n_active);
        let (fi_ao, e_core) = self.inactive(c)?;
        let ca = c.slice(s![.., nc..nc + na]);
        let eri = self.ints.paaa(self.prep, ca, ca)?;
        let mut acc = PhaseAccumulator::new();
        Ok(self
            .solve_ci(ca, &fi_ao, eri, e_core, false, RootStart::Lowest, &mut acc)?
            .e_total)
    }

    /// Energy, orbital gradient and intermediates at orbitals `c`.
    pub fn evaluate(&self, c: &Array2<f64>) -> Result<CasScfPoint, FerricError> {
        self.evaluate_timed(c, &mut PhaseAccumulator::new())
    }

    /// [`Self::evaluate`], with each phase's time added to `acc` (inert
    /// unless `FERRIC_TIMING` is set).
    pub fn evaluate_timed(
        &self,
        c: &Array2<f64>,
        acc: &mut PhaseAccumulator,
    ) -> Result<CasScfPoint, FerricError> {
        self.evaluate_root(c, RootStart::Lowest, acc)
    }

    /// [`Self::evaluate_timed`] at the root `root` names.
    pub(crate) fn evaluate_root(
        &self,
        c: &Array2<f64>,
        root: RootStart<'_>,
        acc: &mut PhaseAccumulator,
    ) -> Result<CasScfPoint, FerricError> {
        self.check_orbitals(c)?;
        let (nc, na) = (self.n_core, self.n_active);
        let na3 = na * na * na;
        let (fi_ao, e_core) = acc.time("inactive Fock (J/K of D^c)", || self.inactive(c))?;
        let ca = c.slice(s![.., nc..nc + na]);
        // (pu|vw), p over all MOs: the active rows are the CI integrals.
        let paaa = acc.time("(pu|vw) transform", || {
            self.ints.paaa(self.prep, c.view(), ca)
        })?;
        let eri_act = paaa[nc * na3..(nc + na) * na3].to_vec();
        let ci = self.solve_ci(ca, &fi_ao, eri_act, e_core, true, root, acc)?;
        let rdms = ci
            .rdms
            .as_ref()
            .ok_or_else(|| FerricError::General("CASSCF: CAS-CI returned no RDMs".to_string()))?;
        let gamma = &rdms.dm1;
        let fa = acc.time("active Fock (J/K of D^a)", || self.active_fock(c, gamma))?;
        let tok = acc.begin("generalized Fock + gradient");
        let fi = c.t().dot(&fi_ao).dot(c);
        let (f, gmat) = self.generalized_fock(&fi, &fa, &paaa, gamma, &rdms.dm2)?;
        let gradient = self.pairs.iter().map(|&(p, q)| gmat[(p, q)]).collect();
        acc.stop(tok);
        Ok(CasScfPoint {
            e_total: ci.e_total,
            gradient,
            gradient_matrix: gmat,
            f_inactive: fi,
            f_active: fa,
            f_general: f,
            ci,
        })
    }

    /// Generalized Fock matrix `F` and the full `2 (F − Fᵀ)` from `F^I`,
    /// `F^A` (MO basis), `(pu|vw)` (flat, `p` over all MOs) and the RDMs.
    pub(crate) fn generalized_fock(
        &self,
        fi: &Array2<f64>,
        fa: &Array2<f64>,
        paaa: &[f64],
        gamma: &Array2<f64>,
        dm2: &ndarray::Array4<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let (nc, na, nmo) = (self.n_core, self.n_active, self.nmo);
        let na3 = na * na * na;
        let mut f = Array2::<f64>::zeros((nmo, nmo));
        for p in 0..nmo {
            for i in 0..nc {
                f[(p, i)] = 2.0 * (fi[(p, i)] + fa[(p, i)]);
            }
        }
        // Active columns: F^I γ plus the (pu|vw) Γ_tuvw contraction, the
        // latter one GEMM of (nmo x na³) by (na³ x na).
        let one = fi.slice(s![.., nc..nc + na]).dot(gamma);
        let p_mat = ArrayView2::from_shape((nmo, na3), paaa)
            .map_err(|e| FerricError::General(format!("CASSCF (pu|vw) shape: {e}")))?;
        let g2 = dm2
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((na, na3))
            .map_err(|e| FerricError::General(format!("CASSCF dm2 shape: {e}")))?;
        let two = p_mat.dot(&g2.t());
        f.slice_mut(s![.., nc..nc + na]).assign(&(&one + &two));
        let gmat = 2.0 * (&f - &f.t());
        Ok((f, gmat))
    }

    /// Packed gradient over [`Self::pairs`] at orbitals `c` with the RDMs
    /// held fixed (`gamma`, `dm2`; no CI solve). At the RDMs of the CI root
    /// in `c` it is [`CasScfPoint::gradient`]; its frame derivative is
    /// [`Self::hessian_vector_frame`].
    pub fn gradient_at_fixed_rdms(
        &self,
        c: &Array2<f64>,
        gamma: &Array2<f64>,
        dm2: &ndarray::Array4<f64>,
    ) -> Result<Vec<f64>, FerricError> {
        self.check_orbitals(c)?;
        let (nc, na) = (self.n_core, self.n_active);
        let (fi_ao, _) = self.inactive(c)?;
        let paaa = self
            .ints
            .paaa(self.prep, c.view(), c.slice(s![.., nc..nc + na]))?;
        let fa = self.active_fock(c, gamma)?;
        let fi = c.t().dot(&fi_ao).dot(c);
        let (_, gmat) = self.generalized_fock(&fi, &fa, &paaa, gamma, dm2)?;
        Ok(self.pairs.iter().map(|&(p, q)| gmat[(p, q)]).collect())
    }

    /// `C exp(K)` with `K_pq = κ_k = −K_qp` for `(p, q) = pairs[k]`.
    pub fn rotate(&self, c: &Array2<f64>, kappa: &[f64]) -> Result<Array2<f64>, FerricError> {
        self.check_orbitals(c)?;
        if kappa.len() != self.pairs.len() {
            return Err(FerricError::General(format!(
                "CASSCF: rotation vector has {} entries, expected {}",
                kappa.len(),
                self.pairs.len()
            )));
        }
        let mut k = Array2::<f64>::zeros((self.nmo, self.nmo));
        for (&(p, q), &x) in self.pairs.iter().zip(kappa) {
            k[(p, q)] = x;
            k[(q, p)] = -x;
        }
        Ok(c.dot(&expm_antisymmetric(&k)))
    }

    /// Approximate diagonal orbital Hessian over [`Self::pairs`]
    /// (Chaban, Schmidt and Gordon, Theor. Chem. Acc. 97, 88 (1997)), with
    /// `F^T = F^I + F^A`:
    ///
    /// ```text
    ///   (a, i): 4 (F^T_aa − F^T_ii)
    ///   (a, t): 2 γ_tt F^T_aa − 2 F_tt
    ///   (t, i): 4 (F^T_tt − F^T_ii) + 2 γ_tt F^T_ii − 2 F_tt
    /// ```
    ///
    /// A preconditioner only: it is not an anchored Hessian.
    pub fn approx_hessian_diag(&self, pt: &CasScfPoint) -> Vec<f64> {
        let ft = &pt.f_inactive + &pt.f_active;
        let fg = &pt.f_general;
        let gamma = &pt.rdms().dm1;
        let nc = self.n_core;
        self.pairs
            .iter()
            .zip(&self.classes)
            .map(|(&(p, q), cl)| match cl {
                RotationClass::CoreVirtual => 4.0 * (ft[(p, p)] - ft[(q, q)]),
                RotationClass::ActiveVirtual => {
                    let gtt = gamma[(q - nc, q - nc)];
                    2.0 * gtt * ft[(p, p)] - 2.0 * fg[(q, q)]
                }
                RotationClass::CoreActive => {
                    let gtt = gamma[(p - nc, p - nc)];
                    4.0 * (ft[(p, p)] - ft[(q, q)]) + 2.0 * gtt * ft[(q, q)] - 2.0 * fg[(p, p)]
                }
            })
            .collect()
    }
}

/// `J[D]` and `K[D]` from the AO block `(mn|ls)` in panels of its rows `m`
/// ([`ferric_mp2::ao_eri::AoEri`]), `J_mn = Σ (mn|ls) D_ls`,
/// `K_mn = Σ (ml|ns) D_ls`.
///
/// Parallel over the rows `m` of a panel: row `m` of `J` is the GEMV of the
/// `(n, n²)` slab `(m ·|··)` with `vec(D)`, and row `m` of `K` is `Σ_l (m l|·
/// ·) D[l, :]ᵀ`, `n` GEMVs of the contiguous `(n, n)` blocks `(m l|n s)`. Each
/// row is written by one task from its own slab, so the result depends
/// neither on the thread count nor on the panels.
pub(crate) fn dense_jk(
    ao: &mut Panels<'_>,
    d: &Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let n = ao.rows();
    let n2 = n * n;
    let d_std = d.as_standard_layout().into_owned();
    let dvec = ndarray::ArrayView1::from_shape(n2, d_std.as_slice().expect("standard layout"))
        .expect("D is n x n");
    let mut j = Array2::<f64>::zeros((n, n));
    let mut k = Array2::<f64>::zeros((n, n));
    for_each_slab(
        ao,
        1,
        |slab| {
            let jm = slab.dot(&dvec);
            let slab = slab.to_slice().expect("a row of a panel is contiguous");
            let mut km = ndarray::Array1::<f64>::zeros(n);
            for l in 0..n {
                let blk = ArrayView2::from_shape((n, n), &slab[l * n2..(l + 1) * n2])
                    .expect("(m l|n s) block is n x n");
                km += &blk.dot(&d_std.row(l));
            }
            (jm, km)
        },
        |m, (jm, km)| {
            j.row_mut(m).assign(&jm);
            k.row_mut(m).assign(&km);
        },
    )?;
    Ok((j, k))
}

/// `put(m, row(slab))` for every row `m` of the AO block, `slab` its `(n, n²)`
/// matrix `(m n|l s)`: `row` in parallel over the rows of a panel, `put` in
/// order. `ndens` densities scale the work estimate.
fn for_each_slab<R: Send>(
    ao: &mut Panels<'_>,
    ndens: usize,
    row: impl Fn(ArrayView2<'_, f64>) -> R + Sync,
    mut put: impl FnMut(usize, R),
) -> Result<(), FerricError> {
    use rayon::prelude::*;
    let n = ao.rows();
    let n3 = n * n * n;
    ao.for_each_panel(|m0, v| {
        let eri = v
            .to_slice()
            .ok_or_else(|| FerricError::General("CASSCF J/K: AO panel layout".to_string()))?;
        let w = v.nrows();
        let work = (w * n3).saturating_mul(ndens);
        let rows: Vec<R> = granularity::run(Region::DenseJk, work, |split| {
            split
                .apply((0..w).into_par_iter())
                .map(|m| {
                    let slab = ArrayView2::from_shape((n, n * n), &eri[m * n3..(m + 1) * n3])
                        .expect("(m n|l s) slab is n x n²");
                    row(slab)
                })
                .collect()
        });
        for (m, r) in rows.into_iter().enumerate() {
            put(m0 + m, r);
        }
        Ok(())
    })
}

/// [`dense_jk`] for several densities in one pass over the block. With
/// `(ml|ab) = (ml|ba)`, the slab `(m ·|··)` is both the `(n, n²)` matrix
/// `[l, (a b)]` of `J` and the `(n², n)` matrix `[(l b), a]` of `K`, so row
/// `m` of every `J_i` and of every `K_i` is one GEMM each with the `(n², k)`
/// matrix of the vectorized densities. Any `D_i` (not only symmetric). Each
/// row is written by one task from its own slab, as in [`dense_jk`].
pub(crate) fn dense_jk_multi(
    ao: &mut Panels<'_>,
    ds: &[Array2<f64>],
) -> Result<Vec<(Array2<f64>, Array2<f64>)>, FerricError> {
    let n = ao.rows();
    let (n2, nd) = (n * n, ds.len());
    // dmat[(l n + b), i] = D_i[l, b].
    let mut dmat = Array2::<f64>::zeros((n2, nd));
    for (i, d) in ds.iter().enumerate() {
        for ((l, b), &x) in d.indexed_iter() {
            dmat[(l * n + b, i)] = x;
        }
    }
    let mut out = vec![(Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n))); nd];
    for_each_slab(
        ao,
        nd,
        |slab| {
            let jm = slab.dot(&dmat);
            let km = slab
                .into_shape_with_order((n2, n))
                .expect("(m l|b a) slab is n² x n")
                .t()
                .dot(&dmat);
            (jm, km)
        },
        |m, (jm, km)| {
            for (i, (j, k)) in out.iter_mut().enumerate() {
                j.row_mut(m).assign(&jm.column(i));
                k.row_mut(m).assign(&km.column(i));
            }
        },
    )?;
    Ok(out)
}

/// The scalar-loop form of [`dense_jk`], kept as its test oracle.
#[cfg(test)]
fn dense_jk_scalar(eri: &[f64], n: usize, d: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let mut j = Array2::<f64>::zeros((n, n));
    let mut k = Array2::<f64>::zeros((n, n));
    for m in 0..n {
        for l in 0..n {
            let base = (m * n + l) * n * n;
            let mut jml = 0.0;
            for a in 0..n {
                for b in 0..n {
                    let v = eri[base + a * n + b];
                    jml += v * d[(a, b)];
                    // (m l|a b) D[l b] -> K[m, a]
                    k[(m, a)] += v * d[(l, b)];
                }
            }
            j[(m, l)] = jml;
        }
    }
    (j, k)
}

/// `exp(K)` for a real antisymmetric `K`, by scaling and squaring a Taylor
/// series: `K / 2^s` has ∞-norm at most 1/2, where the series reaches
/// machine precision within 20 terms. The result is orthogonal to rounding.
pub fn expm_antisymmetric(k: &Array2<f64>) -> Array2<f64> {
    let n = k.nrows();
    let norm = k
        .rows()
        .into_iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut squarings = 0u32;
    while norm / f64::powi(2.0, squarings as i32) > 0.5 {
        squarings += 1;
    }
    let a = k / f64::powi(2.0, squarings as i32);
    let mut sum = Array2::<f64>::eye(n);
    let mut term = Array2::<f64>::eye(n);
    for j in 1..=30 {
        term = term.dot(&a) / j as f64;
        sum += &term;
        if term.iter().all(|x| x.abs() < 1e-18) {
            break;
        }
    }
    for _ in 0..squarings {
        sum = sum.dot(&sum);
    }
    sum
}

/// Result of a two-step CASSCF run.
#[derive(Debug, Clone)]
#[must_use]
pub struct CasScfResult {
    /// CASSCF energy at [`Self::mo_coeff`] (Ha).
    pub e_total: f64,
    /// Core energy `E_nuc + ½ Tr[D^c (h + F^I)]` at those orbitals.
    pub e_core: f64,
    /// Optimized orbitals, `nbas x nmo`: core, active, virtual columns.
    /// Canonical ([`canonicalize()`]) when [`CasScfConfig::canonicalize`] is
    /// set, otherwise not canonicalized within any block.
    pub mo_coeff: Array2<f64>,
    /// With [`CasScfConfig::canonicalize`], the diagonal of `F^I + F^A` in
    /// [`Self::mo_coeff`] (Ha): orbital energies of the core and virtual
    /// orbitals, and the Fock diagonal of the natural active orbitals.
    /// `None` otherwise.
    pub mo_energy: Option<Vec<f64>>,
    /// CI vector of the root in [`Self::mo_coeff`], indexed
    /// `ia * n_beta_str + ib`.
    pub ci_vector: Vec<f64>,
    /// Spin-summed RDMs of the root over the active orbitals.
    pub rdms: CasCiRdms,
    /// Determinants in the CI expansion.
    pub n_determinants: usize,
    /// Macro iterations (gradient evaluations) taken.
    pub iterations: usize,
    /// `‖g‖₂` at the returned orbitals.
    pub grad_norm: f64,
    /// Both convergence criteria met before [`CasScfConfig::max_iter`].
    pub converged: bool,
    /// `‖Hc − Ec‖` of the final CI vector.
    pub ci_residual_norm: f64,
    /// Times the CI state changed during the optimization: at an orbital step
    /// after which the CI vectors overlap by less than one half, or because the
    /// check at the converged orbitals found a lower root. The energy is that of
    /// the lowest root at the final orbitals either way.
    pub root_changes: usize,
    /// The integral route the run used (`Auto` resolved to `Dense` or
    /// `Direct`). On [`CasScfIntegrals::Ri`] the energy, orbitals and RDMs
    /// are those of the density-fitted Hamiltonian.
    pub integrals: CasScfIntegrals,
    /// The lowest eigenpair of the CI-relaxed orbital Hessian at
    /// [`Self::mo_coeff`] ([`CasScfConfig::stability`]); `None` with
    /// [`CasScfStabilityMode::Off`], for an unconverged run, or without
    /// nonredundant rotations.
    pub stability: Option<CasScfStability>,
}

/// Canonical orbitals at the point `pt` evaluated at orbitals `c`.
///
/// The core and virtual blocks of `F^T = F^I + F^A` (MO basis) are
/// diagonalized, eigenvalues ascending and degenerate orbitals oriented by the
/// molecule's axes ([`crate::canonical`]), and the active orbitals become the
/// eigenvectors of the 1-RDM `γ`, occupations descending. Each new column
/// is signed by [`sign_reference`]: its first AO coefficient within a
/// relative 1e-6 of the largest magnitude is positive (the first index
/// breaks the ties between symmetry-equivalent atoms). All three rotations
/// are within the redundant blocks, so the energy and the norm of the
/// nonredundant gradient are unchanged.
///
/// The CAS-CI is solved again in the new orbitals (one
/// [`CasScfProblem::evaluate`]): the returned point carries the CI vector,
/// RDMs and Fock matrices in the new orbitals, with the CI vector signed the
/// same way. `F^I` depends on the core block only through `D^c`, which the
/// core rotation leaves unchanged, and `F^A` through `D^a = C_a γ C_aᵀ`,
/// which the active rotation and the transformed CI vector leave unchanged;
/// so `F^T` in the new orbitals is the rotated `F^T` up to the CI error of
/// the second solve.
pub fn canonicalize(
    problem: &CasScfProblem,
    c: &Array2<f64>,
    pt: &CasScfPoint,
) -> Result<(Array2<f64>, CasScfPoint), FerricError> {
    problem.check_orbitals(c)?;
    let (nc, na, nmo) = (problem.n_core, problem.n_active, problem.nmo);
    let ft = &pt.f_inactive + &pt.f_active;
    let mut u = Array2::<f64>::zeros((nmo, nmo));
    let canonicalizer = BlockCanonicalizer::new(&problem.mol, problem.prep);
    for (lo, hi) in [(0, nc), (nc + na, nmo)] {
        if hi > lo {
            let v =
                canonicalizer.rotation(ft.slice(s![lo..hi, lo..hi]), c.slice(s![.., lo..hi]))?;
            u.slice_mut(s![lo..hi, lo..hi]).assign(&v);
        }
    }
    let (occ, v) = eigh(&pt.rdms().dm1)?;
    let mut order: Vec<usize> = (0..na).collect();
    order.sort_by(|&a, &b| occ[b].total_cmp(&occ[a]));
    for (k, &j) in order.iter().enumerate() {
        u.slice_mut(s![nc..nc + na, nc + k]).assign(&v.column(j));
    }
    let mut c_new = c.dot(&u);
    for mut col in c_new.columns_mut() {
        if sign_reference(col.iter().copied()) < 0.0 {
            col.mapv_inplace(|x| -x);
        }
    }
    let mut pt_new = problem.evaluate(&c_new)?;
    if sign_reference(pt_new.ci.ci_vector.iter().copied()) < 0.0 {
        pt_new.ci.ci_vector.iter_mut().for_each(|x| *x = -*x);
    }
    Ok((c_new, pt_new))
}

/// The first element whose magnitude is within a relative 1e-6 of the
/// largest; its sign fixes the sign of a vector. Elements equal in magnitude
/// by symmetry (an orbital on two equivalent atoms) resolve to the first
/// index, so the choice does not depend on rounding.
pub fn sign_reference(v: impl Iterator<Item = f64> + Clone) -> f64 {
    let big = v.clone().fold(0.0f64, |m, x| m.max(x.abs()));
    v.into_iter()
        .find(|x| x.abs() >= big * (1.0 - 1e-6))
        .unwrap_or(0.0)
}

/// Two-step CASSCF from the canonical orbitals of a restricted RHF result.
///
/// The Hamiltonian is the molecule's: `h = T + V_nuc + V_ECP` (the ECP of
/// `prep`'s basis, as the RHF builds it; apply it to `mol` with
/// `Molecule::apply_ecp` first) and the exact AO ERIs. An external potential,
/// solvation or embedding term of the reference is not part of it and is not
/// recorded on [`ScfResult`], so the reference must be a vacuum RHF.
pub fn run_casscf(
    mol: &Molecule,
    prep: &PreparedBasis,
    rhf: &ScfResult,
    config: &CasScfConfig,
) -> Result<CasScfResult, FerricError> {
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "CASSCF requires a restricted (closed-shell) RHF reference".to_string(),
        ));
    }
    // A lindep-padded zero column is not an orbital: rotating an occupied or
    // active orbital into it only shrinks that orbital's norm.
    let c0 = ferric_core::orbitals::retained_mos(rhf.mos_r())?.into_owned();
    let problem = CasScfProblem::new(mol, prep, c0.ncols(), config)?;
    optimize(&problem, c0, config)
}

/// The two-step macro-iteration loop from starting orbitals `c0`.
///
/// `config` supplies the loop controls (`grad_tol`, `energy_tol`,
/// `max_iter`, `max_step`, `hdiag_floor`, `canonicalize`). Its active
/// partition (`n_active`, `n_elec_active`, `n_core`), CI settings
/// (`ci_conv_thresh`, `ci_max_subspace`, `ci_max_iter`) and
/// `memory_budget_bytes` are fixed when `problem` is built; a config that
/// differs in any of them is an error before the first evaluation.
pub fn optimize(
    problem: &CasScfProblem,
    c0: Array2<f64>,
    config: &CasScfConfig,
) -> Result<CasScfResult, FerricError> {
    check_step_controls(config)?;
    check_problem_settings(&problem.config, config)?;
    let canon = |c: Array2<f64>, pt: CasScfPoint| {
        if config.canonicalize {
            canonicalize(problem, &c, &pt)
        } else {
            Ok((c, pt))
        }
    };
    let mut acc = PhaseAccumulator::new().report_on_drop("CASSCF");
    let mut watch = RootWatch::default();
    let (pt, c, mut it, mut converged) =
        optimize_lowest_root(problem, c0, config, &mut watch, &mut acc)?;
    let (mut c, mut pt) = canon(c, pt)?;
    let mut stability = None;
    if converged && config.stability != CasScfStabilityMode::Off && !problem.pairs.is_empty() {
        let e_first = pt.e_total;
        let mut follow_steps = 0usize;
        loop {
            let mut st = acc.time("stability (CI-relaxed Hessian)", || {
                problem.stability_within(&c, &pt, true, config.stability_limits)
            })?;
            st.follow_steps = follow_steps;
            st.energy_before_follow = (follow_steps > 0).then_some(e_first);
            let unstable = st.verdict() == ferric_scf::stability::StabilityVerdict::Unstable;
            if config.stability == CasScfStabilityMode::Follow
                && unstable
                && follow_steps < crate::casscf_stability::MAX_FOLLOW
            {
                let down = acc.time("stability (step along the mode)", || {
                    problem.follow_step(&c, pt.e_total, &st.eigenvector)
                })?;
                if let Some(c_down) = down {
                    let (p2, c2, i2, conv2) =
                        optimize_lowest_root(problem, c_down, config, &mut watch, &mut acc)?;
                    it += i2;
                    follow_steps += 1;
                    converged = conv2;
                    (c, pt) = canon(c2, p2)?;
                    if !converged {
                        break;
                    }
                    continue;
                }
            }
            // `Follow` never reports a saddle as converged: one still
            // unstable after `MAX_FOLLOW` steps, or where no step along the
            // mode lowers the energy, is returned unconverged.
            if config.stability == CasScfStabilityMode::Follow && unstable {
                converged = false;
            }
            stability = Some(st);
            break;
        }
    }
    drop(acc);
    let mo_energy = config
        .canonicalize
        .then(|| (&pt.f_inactive + &pt.f_active).diag().to_vec());
    let grad_norm = norm(&pt.gradient);
    let ci = pt.ci;
    let rdms = ci
        .rdms
        .ok_or_else(|| FerricError::General("CASSCF: CAS-CI returned no RDMs".to_string()))?;
    Ok(CasScfResult {
        e_total: ci.e_total,
        e_core: ci.e_core,
        mo_coeff: c,
        mo_energy,
        ci_vector: ci.ci_vector,
        rdms,
        n_determinants: ci.n_determinants,
        iterations: it,
        grad_norm,
        converged,
        ci_residual_norm: ci.residual_norm,
        root_changes: watch.changes,
        integrals: problem.integrals(),
        stability,
    })
}

/// How often one run changed the CI state it optimizes the orbitals for: at an
/// orbital step where the followed root turned into another state, or because
/// the check at the final orbitals found a lower root.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RootWatch {
    changes: usize,
}

/// Overlap of the CI vectors of two consecutive points below which the lowest
/// root is another state. One state followed through an orbital step keeps an
/// overlap near 1 and two states have one near 0.
const SAME_ROOT_OVERLAP: f64 = 0.5;

impl RootWatch {
    /// Compare the CI vectors of two consecutive accepted points. The active
    /// orbitals are not mixed among each other by a step, so the determinants
    /// keep their meaning.
    pub(crate) fn step(&mut self, before: &[f64], after: &[f64]) {
        let overlap: f64 = before.iter().zip(after).map(|(a, b)| a * b).sum();
        if overlap.abs() < SAME_ROOT_OVERLAP {
            self.changes += 1;
        }
    }
}

/// Times one optimization goes on with a lower root found at its final
/// orbitals. The energy falls at every switch, so a cycle is impossible; the
/// cap bounds the work where many states cross.
pub const MAX_ROOT_SWITCHES: usize = 5;

/// [`run_optimizer`] for the lowest root of the sector. The optimizer takes the
/// lowest root at its first orbitals and follows it. At the final orbitals the
/// root is compared with the lowest one there, and where a lower one exists the
/// optimization goes on from those orbitals with it. The point returned holds
/// the lowest root at its orbitals, converged or not; one that still changed
/// after [`MAX_ROOT_SWITCHES`] switches is returned as not converged.
fn optimize_lowest_root(
    problem: &CasScfProblem,
    mut c: Array2<f64>,
    config: &CasScfConfig,
    watch: &mut RootWatch,
    acc: &mut PhaseAccumulator,
) -> Result<(CasScfPoint, Array2<f64>, usize, bool), FerricError> {
    let mut iterations = 0;
    let mut switches = 0;
    loop {
        let (pt, c_end, it, converged) = run_optimizer(problem, c, config, watch, acc)?;
        iterations += it;
        // One evaluation: the root of `pt` was checked when it was solved for.
        let lower = it > 1
            && acc.time("check for a lower CI root", || {
                has_lower_root(&pt.ci, &problem.ci_config)
            })?;
        if !lower {
            return Ok((pt, c_end, iterations, converged));
        }
        watch.changes += 1;
        switches += 1;
        c = c_end;
        if !converged || switches > MAX_ROOT_SWITCHES {
            let pt = problem.evaluate_timed(&c, acc)?;
            return Ok((pt, c, iterations, false));
        }
    }
}

/// One run of the configured optimizer from `c0`: the final point, its
/// orbitals, the macro iterations and whether it converged.
fn run_optimizer(
    problem: &CasScfProblem,
    c0: Array2<f64>,
    config: &CasScfConfig,
    watch: &mut RootWatch,
    acc: &mut PhaseAccumulator,
) -> Result<(CasScfPoint, Array2<f64>, usize, bool), FerricError> {
    match config.optimizer {
        CasScfOptimizer::AugmentedHessian => {
            crate::casscf_newton::optimize_ah(problem, c0, config, watch, acc)
        }
        CasScfOptimizer::Bfgs => optimize_bfgs(problem, c0, config, watch, acc),
    }
}

/// The inverse-BFGS macro-iteration loop ([`CasScfOptimizer::Bfgs`]).
fn optimize_bfgs(
    problem: &CasScfProblem,
    c0: Array2<f64>,
    config: &CasScfConfig,
    watch: &mut RootWatch,
    acc: &mut PhaseAccumulator,
) -> Result<(CasScfPoint, Array2<f64>, usize, bool), FerricError> {
    let npair = problem.pairs().len();
    let mut c = c0;
    let mut e_old: Option<f64> = None;
    let mut g_old: Vec<f64> = Vec::new();
    let mut s_old: Vec<f64> = Vec::new();
    let mut hinv: Option<Array2<f64>> = None;
    let mut root_old: Vec<f64> = Vec::new();
    let mut it = 0usize;
    loop {
        it += 1;
        let root = if it == 1 {
            RootStart::Lowest
        } else {
            RootStart::Follow(&root_old)
        };
        let mut pt = problem.evaluate_root(&c, root, acc)?;
        if it > 1 {
            watch.step(&root_old, &pt.ci.ci_vector);
        }
        let e = pt.e_total;
        let g = pt.gradient.clone();
        let gn = norm(&g);
        let done = npair == 0
            || e_old.is_some_and(|eo| (e - eo).abs() < config.energy_tol && gn < config.grad_tol);
        if done {
            return Ok((pt, c, it, true));
        }
        if it >= config.max_iter {
            return Ok((pt, c, it, false));
        }
        let tok = acc.begin("BFGS update + step");
        let hd: Vec<f64> = problem
            .approx_hessian_diag(&pt)
            .into_iter()
            .map(|h| h.abs().max(config.hdiag_floor))
            .collect();
        let rose = e_old.is_some_and(|eo| e > eo + 1e-10);
        let b = match hinv.take() {
            Some(mut b) if !rose => {
                bfgs_inverse_update(&mut b, &s_old, &g, &g_old);
                b
            }
            _ => Array2::from_diag(&ndarray::Array1::from_iter(hd.iter().map(|h| 1.0 / h))),
        };
        let mut step: Vec<f64> = (0..npair)
            .map(|r| -(0..npair).map(|k| b[(r, k)] * g[k]).sum::<f64>())
            .collect();
        let smax = step.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if smax > config.max_step {
            let f = config.max_step / smax;
            step.iter_mut().for_each(|x| *x *= f);
        }
        acc.stop(tok);
        c = acc.time("orbital rotation", || problem.rotate(&c, &step))?;
        hinv = Some(b);
        e_old = Some(e);
        g_old = g;
        s_old = step;
        root_old = std::mem::take(&mut pt.ci.ci_vector);
    }
}

/// The settings `CasScfProblem::new` consumed must match `config`: the
/// problem evaluates with its own partition and CI settings, so a differing
/// config would report convergence for a calculation it did not describe.
/// Floats compare by bit pattern, so a NaN is a mismatch only against a
/// different value.
fn check_problem_settings(built: &CasScfConfig, config: &CasScfConfig) -> Result<(), FerricError> {
    let mut diffs: Vec<String> = Vec::new();
    let mut usize_field = |name: &str, a: usize, b: usize| {
        if a != b {
            diffs.push(format!("{name}: problem {a}, config {b}"));
        }
    };
    usize_field("n_active", built.n_active, config.n_active);
    usize_field("n_core", built.n_core, config.n_core);
    usize_field(
        "ci_max_subspace",
        built.ci_max_subspace,
        config.ci_max_subspace,
    );
    usize_field("ci_max_iter", built.ci_max_iter, config.ci_max_iter);
    if built.n_elec_active != config.n_elec_active {
        diffs.push(format!(
            "n_elec_active: problem {:?}, config {:?}",
            built.n_elec_active, config.n_elec_active
        ));
    }
    if built.ci_conv_thresh.to_bits() != config.ci_conv_thresh.to_bits() {
        diffs.push(format!(
            "ci_conv_thresh: problem {:e}, config {:e}",
            built.ci_conv_thresh, config.ci_conv_thresh
        ));
    }
    if built.integrals != config.integrals {
        diffs.push(format!(
            "integrals: problem {}, config {}",
            built.integrals.as_str(),
            config.integrals.as_str()
        ));
    }
    if built.optimizer != config.optimizer {
        diffs.push(format!(
            "optimizer: problem {}, config {}",
            built.optimizer.as_str(),
            config.optimizer.as_str()
        ));
    }
    if built.memory_budget_bytes != config.memory_budget_bytes {
        diffs.push(format!(
            "memory_budget_bytes: problem {:?}, config {:?}",
            built.memory_budget_bytes, config.memory_budget_bytes
        ));
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(FerricError::General(format!(
            "CASSCF: optimize config differs from the one the problem was built with ({})",
            diffs.join("; ")
        )))
    }
}

/// A CI root is used only when Davidson converged and its recomputed
/// residual `‖Hc − Ec‖` is below the requested threshold (Davidson tests the
/// Ritz residual, which differs from the recomputed one at round-off).
fn ci_root_accepted(converged: bool, residual_norm: f64, conv_thresh: f64) -> bool {
    converged && residual_norm < conv_thresh
}

/// A step cap or Hessian floor that is not a positive finite number makes
/// every step zero (or NaN): an infinite floor gives a zero inverse Hessian,
/// a zero or NaN floor a NaN step where `H_diag` vanishes. The loop would
/// then repeat the same CI solve until `max_iter`.
fn check_step_controls(config: &CasScfConfig) -> Result<(), FerricError> {
    if !(config.max_step.is_finite() && config.max_step > 0.0) {
        return Err(FerricError::General(format!(
            "CASSCF: max_step must be a positive finite number of radians, got {}",
            config.max_step
        )));
    }
    if !(config.hdiag_floor.is_finite() && config.hdiag_floor > 0.0) {
        return Err(FerricError::General(format!(
            "CASSCF: hdiag_floor must be a positive finite number, got {}",
            config.hdiag_floor
        )));
    }
    if let AhForcing::Constant(eta) = config.ah_forcing {
        if !(eta > 0.0 && eta < 1.0) {
            return Err(FerricError::General(format!(
                "CASSCF: ah_forcing constant must lie in (0, 1), got {eta}"
            )));
        }
    }
    Ok(())
}

/// Inverse BFGS update `B⁺ = V B Vᵀ + ρ s sᵀ`, `V = I − ρ s yᵀ`,
/// `ρ = 1/(sᵀy)`, with `y = g − g_old`; skipped when `sᵀy <= 1e-14`.
///
/// Applied in place as the expanded rank-two form
/// `B⁺ = B − ρ u sᵀ − ρ s wᵀ + (ρ² yᵀu + ρ) s sᵀ`, `u = B y`, `w = Bᵀ y`,
/// so the only `npair × npair` buffer is `b` itself (the one the memory
/// plan reserves).
fn bfgs_inverse_update(b: &mut Array2<f64>, s: &[f64], g: &[f64], g_old: &[f64]) {
    let n = s.len();
    let y: Vec<f64> = g.iter().zip(g_old).map(|(a, b)| a - b).collect();
    let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
    if sy <= 1e-14 {
        return;
    }
    let rho = 1.0 / sy;
    let u: Vec<f64> = (0..n)
        .map(|r| (0..n).map(|k| b[(r, k)] * y[k]).sum())
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|r| (0..n).map(|k| b[(k, r)] * y[k]).sum())
        .collect();
    let yu: f64 = y.iter().zip(&u).map(|(a, b)| a * b).sum();
    let css = rho * rho * yu + rho;
    for r in 0..n {
        for k in 0..n {
            b[(r, k)] += -rho * (u[r] * s[k] + s[r] * w[k]) + css * s[r] * s[k];
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn antisym(n: usize, seed: u64) -> Array2<f64> {
        let mut st = seed;
        let mut k = Array2::<f64>::zeros((n, n));
        for p in 0..n {
            for q in 0..p {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                k[(p, q)] = x;
                k[(q, p)] = -x;
            }
        }
        k
    }

    /// The CI stage is charged against what the AO reservation leaves of the
    /// same ceiling: with no pool installed the AO guard debits nothing, so
    /// handing the CI the full budget would let the two stages sum past it.
    #[test]
    fn ci_budget_is_the_ceiling_minus_the_ao_reservation() {
        let mol = Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let budget = 64 << 20;
        let cfg = CasScfConfig {
            n_active: 4,
            n_elec_active: (2, 2),
            n_core: 3,
            memory_budget_bytes: Some(budget),
            integrals: CasScfIntegrals::Dense,
            ..Default::default()
        };
        let problem = CasScfProblem::new(&mol, &prep, prep.nbasis(), &cfg).unwrap();
        assert_eq!(problem.ci_config.memory_budget_bytes, Some(budget));
        let ci = budget - problem.ci_config.held_bytes;
        let ao_bytes = prep.nbasis().pow(4) * std::mem::size_of::<f64>();
        assert!(
            ci + ao_bytes <= budget,
            "CI budget {ci} + dense AO block {ao_bytes} exceeds the {budget}-byte ceiling"
        );
    }

    /// The in-place update equals the explicit `V B Vᵀ + ρ s sᵀ` on a
    /// non-symmetric `B` (so both the `B y` and `Bᵀ y` terms are exercised).
    /// Bar: entries are O(1) sums of O(n) products, rounding ~ n ε ≈ 1e-14.
    #[test]
    fn bfgs_inverse_update_in_place_matches_explicit_form() {
        let n = 7;
        let b0 = antisym(n, 3) + Array2::<f64>::eye(n) * 2.0 + antisym(n, 11).mapv(f64::abs);
        let v = |seed: u64| antisym(n + 1, seed).row(n).slice(s![..n]).to_vec();
        let (s, g, g_old) = (v(5), v(9), v(13));
        let y: Vec<f64> = g.iter().zip(&g_old).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        let (s, sy) = if sy < 0.0 {
            (s.iter().map(|x| -x).collect::<Vec<_>>(), -sy)
        } else {
            (s, sy)
        };
        assert!(sy > 1e-3, "test vectors must give a well-defined update");
        let rho = 1.0 / sy;
        let mut vm = Array2::<f64>::eye(n);
        for r in 0..n {
            for k in 0..n {
                vm[(r, k)] -= rho * s[r] * y[k];
            }
        }
        let mut want = vm.dot(&b0).dot(&vm.t());
        for r in 0..n {
            for k in 0..n {
                want[(r, k)] += rho * s[r] * s[k];
            }
        }
        let mut got = b0.clone();
        bfgs_inverse_update(&mut got, &s, &g, &g_old);
        let d = (&got - &want).iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(
            d < 1e-12,
            "in-place vs explicit inverse BFGS differ by {d:e}"
        );
    }

    /// A root flagged converged with a recomputed residual at or above the
    /// threshold is refused; one below the threshold is kept; an unconverged
    /// or NaN residual is refused.
    #[test]
    fn ci_root_must_meet_the_requested_residual() {
        let t = 1e-10;
        assert!(ci_root_accepted(true, 0.5 * t, t));
        assert!(!ci_root_accepted(true, 5.0 * t, t));
        assert!(!ci_root_accepted(true, t, t));
        assert!(!ci_root_accepted(false, 0.5 * t, t));
        assert!(!ci_root_accepted(true, f64::NAN, t));
    }

    /// The GEMV form of `dense_jk` equals the scalar loops on a real AO block
    /// and a nonsymmetric `D` (so a transposed `D` in either contraction
    /// shows). Bar: each element is a sum of `n²` terms of magnitude
    /// at most `max|eri| max|D|`, so the two orders differ by at most
    /// `2 n² ε Σ|t| <= 2 n⁴ ε max|eri| max|D|`.
    #[test]
    fn dense_jk_gemv_matches_the_scalar_loops() {
        let mol = Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        let eri = crate::integrals::dense_ao_eri(&prep).unwrap();
        let d = antisym(n, 5) + antisym(n, 9).mapv(f64::abs);
        let (j0, k0) = dense_jk_scalar(&eri, n, &d);
        let mut ao = crate::integrals::one_panel(eri.clone(), n);
        let (j1, k1) = dense_jk(&mut ao, &d).unwrap();
        let emax = eri.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let dmax = d.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let bar = 2.0 * (n as f64).powi(4) * f64::EPSILON * emax * dmax;
        let dj = (&j1 - &j0).iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let dk = (&k1 - &k0).iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(j0.iter().any(|x| x.abs() > 1e-2) && k0.iter().any(|x| x.abs() > 1e-2));
        assert!(dj <= bar, "|ΔJ| = {dj:e} > {bar:e}");
        assert!(dk <= bar, "|ΔK| = {dk:e} > {bar:e}");
    }

    /// `dense_jk_multi` equals the scalar loops for each of several
    /// nonsymmetric densities (a transposed `D` or a mixed-up density
    /// column shows). Bar as in `dense_jk_gemv_matches_the_scalar_loops`.
    #[test]
    fn dense_jk_multi_matches_the_scalar_loops() {
        let mol = Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        let eri = crate::integrals::dense_ao_eri(&prep).unwrap();
        let ds = [
            antisym(n, 5) + antisym(n, 9).mapv(f64::abs),
            antisym(n, 21) * 2.0 + Array2::<f64>::eye(n),
        ];
        let mut ao = crate::integrals::one_panel(eri.clone(), n);
        let got = dense_jk_multi(&mut ao, &ds).unwrap();
        let emax = eri.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (d, (j1, k1)) in ds.iter().zip(&got) {
            let (j0, k0) = dense_jk_scalar(&eri, n, d);
            let dmax = d.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let bar = 2.0 * (n as f64).powi(4) * f64::EPSILON * emax * dmax;
            let dj = (j1 - &j0).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let dk = (k1 - &k0).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(j0.iter().any(|x| x.abs() > 1e-2) && k0.iter().any(|x| x.abs() > 1e-2));
            assert!(dj <= bar, "|ΔJ| = {dj:e} > {bar:e}");
            assert!(dk <= bar, "|ΔK| = {dk:e} > {bar:e}");
        }
    }

    /// `exp(K)` is orthogonal, `exp(K) exp(−K) = I`, and two half steps
    /// compose to the full step. A truncated series or a missing squaring
    /// fails the composition check at the 1e-6 level.
    #[test]
    fn expm_antisymmetric_is_orthogonal_and_composes() {
        for (n, scale) in [(5usize, 0.1), (9, 1.0), (13, 3.0)] {
            let k = antisym(n, 7 + n as u64) * scale;
            let u = expm_antisymmetric(&k);
            let ortho = (u.t().dot(&u) - Array2::<f64>::eye(n))
                .iter()
                .fold(0.0f64, |m, x| m.max(x.abs()));
            let half = expm_antisymmetric(&(&k * 0.5));
            let comp = (half.dot(&half) - &u)
                .iter()
                .fold(0.0f64, |m, x| m.max(x.abs()));
            let inv = (u.dot(&expm_antisymmetric(&(-&k))) - Array2::<f64>::eye(n))
                .iter()
                .fold(0.0f64, |m, x| m.max(x.abs()));
            assert!(ortho < 1e-13, "n={n}: |UᵀU − I| = {ortho:e}");
            assert!(comp < 1e-13, "n={n}: |U(K/2)² − U(K)| = {comp:e}");
            assert!(inv < 1e-13, "n={n}: |U(K)U(−K) − I| = {inv:e}");
        }
        // 2x2 closed form: exp([[0, −θ], [θ, 0]]) is the rotation by θ.
        let th = 0.7f64;
        let mut k = Array2::<f64>::zeros((2, 2));
        k[(1, 0)] = th;
        k[(0, 1)] = -th;
        let u = expm_antisymmetric(&k);
        assert!((u[(0, 0)] - th.cos()).abs() < 1e-15);
        assert!((u[(1, 0)] - th.sin()).abs() < 1e-15);
    }
}
