//! Amplitude-threshold LinLCCD in the localized basis — the ladder member
//! of the single-threshold family (MP2: `ferric_mp2::lmp2_amplitude`;
//! rings/dRPA: `ferric_mp2::drpa_amplitude`; ladders: here, applied by
//! `ferric_mp2::ladders`).
//!
//! The equations, whose spatial form equals the spin-orbital residual
//! (`book/src/16-coupled-cluster/05-linlccd.md`, proved by
//! `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`):
//!
//! ```text
//! R_iajb = (ia|jb) + F(T)_iajb + Σ_kl (ik|jl) T_kalb   [hh ladder]
//!                              + Σ_cd (ac|bd) T_icjd   [pp ladder]
//! E      = Σ (ia|jb) (2 T_iajb − T_ibja)
//! ```
//!
//! and that the system is linear with a symmetric PD operator (Fock part PD
//! for gapped systems; both ladder blocks are RI Gram matrices, hence PSD),
//! so a Hylleraas (stationary) functional of the masked solve WOULD make the
//! solver error enter quadratically. NOTE: the energy computed here is the
//! LINEAR form E = Σ (ia|jb)(2T − T̃) (see `masked_solve`), whose solver
//! error is FIRST order in the CG residual; switching it to the stationary
//! form (as the molecular LMP2 drivers did in perf Stage D) is an open
//! decision, alongside ferric-pbc's Gamma LMP2.
//!
//! MEASURED CORRECTION to the notebook's PSD claim (2026-09-06,
//! scripts/queue/proto_linlccd_pp_psd.py): in the
//! exchange pairing the ladder supermatrices are Σ_P Y_P ⊗ Y_P with Y_P
//! symmetric — NOT a manifest Gram. The exact-integral operator is PSD by
//! pointwise kernel positivity, but the RI projection breaks that
//! argument, and the RI blocks were MEASURED slightly indefinite for the
//! attenuated operator (erfc ω=1, alkane_4: λ_min = −6.9e-4) and
//! size-decreasing for Coulomb (+0.199 water → +0.045 C8). The OPERATIVE
//! CG license — global and direct paths alike — is that this bounded
//! indefiniteness stays orders below the Fock denominator floor (~2.4 Ha
//! on the measured systems), so the full operator remains SPD by Weyl.
//!
//! The canonical anchor is [`crate::linlccd::linlccd`] — ferric's
//! spin-orbital einsum implementation (Carter-Fenk JPCA 2025), an
//! independent formulation sharing only the RI integrals. `LadderVariant`
//! is reused directly so each tier (DriversOnly ≡ RI-MP2 / Hh / Full)
//! anchors against its canonical counterpart.
//!
//! V1 SCOPE: dense masked CG over the (no·nv)² compound space (prototype
//! parity with the MP2/dRPA rigs); the OOOO/VVVV ladder blocks are kept
//! DENSE — thresholding them is future work, so no cost or scaling claim
//! attaches to this module. Closed-shell RHF, library-only. `Hh` never
//! forms the VVVV block, matching the canonical implementation's memory
//! shape.

use ferric_scf::PreparedAux;
use ndarray::Array2;

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{try_reserve_global, Reservation as PoolReservation};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::ScfResult;

use crate::linlccd::LadderVariant;
use ferric_mo::mo_transform::{dressed_setup_elems, whitened_oo_vv, AoSetup};
use ferric_mp2::cutoff::{Cutoff, SWITCH_RATIO_DEFAULT};
use ferric_mp2::ladders::{apply_ladder_operator_into, HoleHole, LadderOperator, PpSource};
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, checked_vvhv, localized_spaces_lambda,
    AmplitudeLmp2Config, LocalizedSpaces, VvHv, FOCK_SCREEN_KAPPA_DEFAULT,
};
use ferric_mp2::lmp2_direct::{
    assemble_boo_direct, assemble_pp_fitted_direct_at, assemble_ragged_direct_local_screened,
    boo_direct_bytes, boo_factor_bytes, boo_listed_bytes, pp_fitted_bytes, DirectBytes,
    DirectConfig, DirectStats, FitBlocks, OoGram, PpFitted, PpPlace, PP_FACTORS,
};
use ferric_mp2::local_memory::{
    decide_local_stores, local_memory_check, reserve_own_full_pattern, LocalMemoryModel,
    LocalRoute, LocalShapes,
};
use ferric_mp2::pair_product::{check_system, PairProduct, Parity};
use ferric_mp2::ragged::{
    kept_fraction, note_solve_over_budget, pcg_place, solve_bytes_at, solve_least_bytes,
    solve_ragged_into, PcgPlace, Ragged,
};
use ferric_tensors::store::{StoreWant, Tier};

/// Configuration for amplitude-threshold LinLCCD.
#[derive(Debug, Clone)]
pub struct AmplitudeLinLccdConfig {
    /// Threshold ε on |(ia|jb)| (Eq-8 symmetric test, swap-closed); 0 keeps
    /// everything (the exactness-anchor limit).
    pub eps: f64,
    /// Width of the smooth cutoff ([`ferric_mp2::cutoff`]): elements between
    /// `eps` and `eps / switch_ratio` are weighted down to 0. Default
    /// [`SWITCH_RATIO_DEFAULT`]; 1 is the sharp mask, whose energy jumps where
    /// an element crosses `eps`. Unused at `eps = 0`.
    pub switch_ratio: f64,
    /// The Fock-propagated screen of the local MP2
    /// ([`AmplitudeLmp2Config::fock_screen`]) at this κ, on by default: an element
    /// with a small integral and a large amplitude stays. `None` reads the
    /// integrals alone. No effect at ε = 0.
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied orbitals, as in the local MP2
    /// ([`AmplitudeLmp2Config::lambda_boys`]) and with its default; 0 is plain
    /// Boys. No effect at ε = 0.
    pub lambda_boys: f64,
    /// [`AmplitudeLmp2Config::lambda_boys_solver`]. A run that misses its
    /// targets goes on with a warning ([`AmplitudeLmp2Config::family`]).
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The localization of the occupied orbitals
    /// ([`AmplitudeLmp2Config::localization`]; default Boys).
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// Number of lowest occupied MOs excluded from the localized occupied
    /// space.
    pub frozen_core: usize,
    /// Relative residual tolerance of the ragged PCG amplitude solve. Strict
    /// by design: LinLCCD's energy is the LINEAR form, first order in
    /// the residual, so LMP2's relaxed Hylleraas default does not apply.
    pub cg_rtol: f64,
    /// PCG iteration cap; reaching it without meeting `cg_rtol` is an error.
    pub cg_max_iter: usize,
    /// Byte budget forwarded to the RI 3-index build blocking; `None`
    /// auto-resolves.
    pub eri3_budget_bytes: Option<usize>,
    /// Integral-free pair gate (see `lmp2_amplitude`); direct path only —
    /// gated pairs are never assembled, and the hh Gram's gated columns
    /// are exactly zero (the Gram/PSD license is unchanged). `None`
    /// (default) keeps every pair (the trivial-anchor limit).
    pub pair_gate_cal: Option<f64>,
}

impl AmplitudeLinLccdConfig {
    /// `eps` with `switch_ratio`, validated.
    fn cutoff(&self) -> Result<Cutoff, FerricError> {
        let cut = Cutoff {
            eps: self.eps,
            ratio: self.switch_ratio,
        };
        cut.validate("amplitude LinLCCD").map(|()| cut)
    }

    /// The localized-basis assembly configuration of this run, for the in-core
    /// and the integral-direct path.
    fn assembly_config(&self) -> AmplitudeLmp2Config {
        let maps = (
            self.eps,
            self.fock_screen,
            (self.lambda_boys, self.lambda_boys_solver),
        );
        AmplitudeLmp2Config {
            localization: self.localization,
            ..AmplitudeLmp2Config::family(maps, self.frozen_core, self.eri3_budget_bytes)
        }
    }
}

impl Default for AmplitudeLinLccdConfig {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            localization: Default::default(),
            frozen_core: 0,
            cg_rtol: 1e-11,
            cg_max_iter: 600,
            eri3_budget_bytes: None,
            pair_gate_cal: None,
        }
    }
}

/// Result of an amplitude-threshold LinLCCD calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct AmplitudeLinLccdResult {
    /// LinLCCD correlation energy (Hartree) from the linear energy form
    /// `Σ (ia|jb)(2 T_iajb − T_ibja)` over the kept pattern.
    pub e_corr: f64,
    /// Reference SCF energy plus `e_corr` (Hartree).
    pub e_total: f64,
    /// Kept `(ia, jb)` amplitude entries divided by `(no·nv)²`.
    pub keep_fraction: f64,
    /// PCG iterations taken by the amplitude solve.
    pub cg_iterations: usize,
    /// Final PCG relative residual `‖r‖ / ‖b‖`.
    pub cg_relres: f64,
    /// Always `true`: a solve that does not converge returns an error instead.
    pub cg_converged: bool,
    /// What the localization did; its
    /// [`warnings`](ferric_mo::boys::LambdaBoysReport::warnings) belong in the
    /// certificate ([`ferric_mp2::certificate::with_localization`]).
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// Where the direct route kept its particle-particle factors (`"memory"`
    /// or `"disk"`); `None` in core and without the particle-particle ladder.
    pub pp_factors: Option<&'static str>,
}

/// [`amplitude_linlccd`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn amplitude_linlccd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    variant: LadderVariant,
) -> Result<AmplitudeLinLccdResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    amplitude_linlccd(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        cfg,
        variant,
    )
}

/// Amplitude-threshold LinLCCD with the VV-HV space built internally.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_linlccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    variant: LadderVariant,
) -> Result<AmplitudeLinLccdResult, FerricError> {
    crate::helpers::require_converged_reference(rhf)?;
    linlccd_memory_check((mol, dfbs, rhf), cfg, variant)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "linlccd_amplitude")?;
    amplitude_linlccd_with_virtuals(mol, obs, dfbs, op, rhf, cfg, variant, &vvhv)
}

/// The ladder planes the in-core local LinLCCD and CCD hold beside the
/// localized basis, declared on `plan`: the hole-hole coefficients (a label and
/// their size, resident) and `bvv_t` (naux·nv²,
/// resident, `Full` only), and the whitened OO block beside them. What
/// [`whitened_oo_vv`](ferric_mo::mo_transform::whitened_oo_vv) holds to build
/// them is [`ladder_setup`], which the caller declares where it puts the AO
/// tensor.
pub(crate) fn reserve_ladders(
    plan: &mut MemoryPlan,
    s: &LocalShapes,
    variant: LadderVariant,
    (hole_hole, hole_hole_elems): (&str, usize),
) {
    let LocalShapes { naux, no, nv, .. } = *s;
    let oo = no.saturating_pow(2);
    plan.reserve(
        "whitened OO block beside its Gram",
        naux.saturating_mul(oo),
        Lifetime::Transient,
    );
    plan.reserve(hole_hole, hole_hole_elems, Lifetime::Resident);
    if variant.needs_vvvv_pub() {
        plan.reserve(
            "bvv_t whitened (naux, nv^2)",
            naux.saturating_mul(nv.saturating_pow(2)),
            Lifetime::Resident,
        );
    }
}

/// The dense `(ik|jl)` of local LinLCCD, as [`reserve_ladders`] takes it.
pub(crate) fn dense_hole_hole(s: &LocalShapes) -> (&'static str, usize) {
    let oo = s.no.saturating_pow(2);
    ("oo_g (ik|jl) whitened Gram", oo.saturating_mul(oo))
}

/// The stage that builds the whitened blocks: the AO tensor, on the tensor
/// store, beside the metric factor, the OO block and the MO chunk of the one
/// pass that fills both blocks. The `hole_hole_elems` of the coefficients come
/// later.
pub(crate) fn ladder_setup(
    s: &LocalShapes,
    variant: LadderVariant,
    hole_hole_elems: usize,
) -> AoSetup<'static> {
    let LocalShapes { nbas, naux, no, nv } = *s;
    let (oo, vv) = (no.saturating_pow(2), nv.saturating_pow(2));
    let vv = if variant.needs_vvvv_pub() { vv } else { 0 };
    AoSetup {
        label: "building the whitened blocks (P|mn, metric factor, OO block, MO chunk)",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, oo.saturating_add(vv))
            .saturating_sub(naux.saturating_mul(vv)),
        later: hole_hole_elems,
    }
}

/// The local LinLCCD's part of the early memory check
/// ([`ferric_mp2::local_memory::local_memory_check`]): on the global RI
/// factor, with the ladder planes of `reserve_ladders` at any ε.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalLinLccdMemory {
    /// The run's ε.
    pub eps: f64,
    /// The ladder variant (`Full` adds the VV block).
    pub variant: LadderVariant,
}

impl LocalMemoryModel for LocalLinLccdMemory {
    fn eps(&self) -> f64 {
        self.eps
    }

    fn reserve_minimum(&self, s: &LocalShapes, plan: &mut MemoryPlan) -> String {
        reserve_ladder_minimum(plan, s, self.variant, dense_hole_hole(s));
        format!("dense {:?} ladder blocks", self.variant)
    }
}

/// The ladder blocks at their least, with the hole-hole coefficients given.
pub(crate) fn reserve_ladder_minimum(
    plan: &mut MemoryPlan,
    s: &LocalShapes,
    variant: LadderVariant,
    hole_hole: (&str, usize),
) {
    reserve_ladders(plan, s, variant, hole_hole);
    // One recomputed row of the AO tensor, unless `storage = "memory"` keeps
    // it whole; a storage setting that does not parse is reported by the run
    // itself.
    let setup = ladder_setup(s, variant, hole_hole.1);
    setup.reserve_dense(plan);
    let _ = setup.reserve_least(plan);
}

/// The early memory check of a local LinLCCD run on the reference `rhf`,
/// before the VV-HV space, the localization and any integral.
fn linlccd_memory_check(
    (mol, dfbs, rhf): (&Molecule, &PreparedBasis, &ScfResult),
    cfg: &AmplitudeLinLccdConfig,
    variant: LadderVariant,
) -> Result<(), FerricError> {
    let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), cfg.frozen_core)?;
    let model = LocalLinLccdMemory {
        eps: cfg.eps,
        variant,
    };
    local_memory_check("amplitude LinLCCD", &model, &s, cfg.eri3_budget_bytes).map(drop)
}

/// The early memory check of an integral-direct local CC run
/// ([`ferric_mp2::local_memory::local_memory_check`]), before the localization
/// and the strips. The direct route builds no global RI factor, and its pair
/// space is known from the shapes only at ε = 0 with maps that keep every
/// element (no virtual radius, no pair gate).
pub(crate) struct DirectEarly {
    /// What the solve holds beside the pair blocks on the full pattern.
    iteration_bytes: usize,
}

impl DirectEarly {
    pub(crate) fn check(
        who: &str,
        (mol, dfbs, rhf): (&Molecule, &PreparedBasis, &ScfResult),
        (eps, frozen_core, budget): (f64, usize, Option<usize>),
        (dcfg, gate): (&DirectConfig, Option<f64>),
        iteration: impl FnOnce(&LocalShapes) -> usize,
    ) -> Result<(), FerricError> {
        // any other pattern is known only once the strips are built, and those
        // run over the budget rather than stop
        if eps != 0.0 || dcfg.virt_radius_bohr.is_some() || gate.is_some() {
            return Ok(());
        }
        let s = LocalShapes::of_reference(mol, rhf, dfbs.nbasis(), frozen_core)?;
        let model = DirectEarly {
            iteration_bytes: iteration(&s),
        };
        local_memory_check(who, &model, &s, budget).map(drop)
    }
}

impl LocalMemoryModel for DirectEarly {
    fn route(&self) -> LocalRoute {
        LocalRoute::OwnIntegrals
    }

    fn eps(&self) -> f64 {
        0.0
    }

    fn reserve_minimum(&self, s: &LocalShapes, plan: &mut MemoryPlan) -> String {
        reserve_own_full_pattern(plan, s);
        plan.reserve(
            "amplitude iteration on the full pattern",
            self.iteration_bytes / 8,
            Lifetime::Transient,
        );
        "the full integral-direct pattern".into()
    }
}

/// The integral-direct ladder tensors a run is about to build beside the pair
/// blocks of `rg`, and what its solve holds.
pub(crate) struct DirectLadders<'a> {
    pub(crate) system: (&'a Molecule, &'a PreparedBasis, &'a PreparedBasis),
    pub(crate) spaces: &'a LocalizedSpaces,
    pub(crate) rg: &'a Ragged,
    /// The maps, under the run's cutoff ([`DirectConfig::under`]).
    pub(crate) dcfg: &'a DirectConfig,
    /// The hole-hole coefficients, at this ε and pair gate: the dense Gram, or
    /// with `Some(n)` the `n` entries of an
    /// [`HhSources`](ferric_mp2::ladders::HhSources).
    pub(crate) hole_hole: Option<(f64, Option<f64>, Option<usize>)>,
    /// The particle-particle factors, and the blocks made with them.
    pub(crate) particle_particle: Option<FitBlocks>,
    /// What the solve holds beside these and the pair blocks.
    pub(crate) iteration_bytes: usize,
}

impl DirectLadders<'_> {
    /// Declare everything on `plan`, check it, and debit the pool. Returns the
    /// maps to build with, their scratch narrowed to what the budget leaves
    /// beside the tensors that stay, and where the particle-particle factors
    /// go: memory when the plan holds them, else scratch disk (or as
    /// `[memory] storage` says).
    pub(crate) fn admit(
        &self,
        plan: MemoryPlan,
    ) -> Result<(DirectConfig, PoolReservation, PpPlace), FerricError> {
        let (_, obs, dfbs) = self.system;
        let mut hh = self
            .hole_hole
            .map_or_else(DirectBytes::default, |(eps, gate, listed)| match listed {
                Some(n) => boo_listed_bytes(obs, dfbs, self.spaces, (eps, gate), self.dcfg, n),
                None => boo_direct_bytes(obs, dfbs, self.spaces, eps, gate, self.dcfg),
            });
        let mut pp = self
            .particle_particle
            .map_or_else(DirectBytes::default, |blocks| {
                pp_fitted_bytes(self.system, self.spaces, self.rg, self.dcfg, blocks)
            });
        if let (Some(FitBlocks::Singles), Some((eps, gate, _))) =
            (self.particle_particle, self.hole_hole)
        {
            // (P|ik) lives until the fits are done
            let factor = boo_factor_bytes(dfbs, self.spaces, eps, gate);
            hh.build += factor;
            pp.build += factor;
            pp.retained += factor;
        }
        let mut plan = plan;
        for (label, bytes) in [
            ("ragged pair blocks", self.rg.heap_bytes()),
            ("hole-hole Gram", hh.stored),
            ("row numbers of the pair fits", pp.stored - pp.movable),
        ] {
            plan.reserve(label, bytes.div_ceil(8), Lifetime::Resident);
        }
        for (label, bytes) in [
            ("building the hole-hole Gram", hh.build),
            ("fitting one aux domain", pp.build),
            (
                "amplitude iteration",
                self.iteration_bytes.saturating_add(pp.apply),
            ),
        ] {
            plan.reserve(label, bytes.div_ceil(8), Lifetime::Transient);
        }
        if let Some(pool) = ferric_core::memory::pool::global() {
            plan = plan.with_pool(&pool);
        }
        let place = match self.particle_particle {
            Some(_) => place_pp_factors(&mut plan, &pp)?,
            None => PpPlace::MEMORY,
        };
        let charge = plan.commit()?;
        let mut dcfg = self.dcfg.clone();
        // everything that stays, the caller's own reservations among it
        let resident = plan
            .reservations()
            .iter()
            .filter(|r| r.lifetime != Lifetime::Transient)
            .fold(0usize, |sum, r| sum.saturating_add(r.bytes()));
        // the returned blocks pile up beside the fits still running
        let left = plan
            .budget_bytes()
            .saturating_sub(resident.saturating_add(pp.retained));
        dcfg.scratch_budget_bytes = dcfg.scratch_budget_bytes.min(left);
        Ok((dcfg, charge, place))
    }
}

/// The first failure of the ladders in a solve whose operator returns
/// nothing: nothing is applied after it, and it ends the run.
struct FirstError(Option<FerricError>);

impl FirstError {
    fn run(&mut self, f: impl FnOnce() -> Result<(), FerricError>) {
        if self.0.is_none() {
            self.0 = f().err();
        }
    }

    /// The failure, or else `result`.
    fn then<T>(self, result: Result<T, FerricError>) -> Result<T, FerricError> {
        match self.0 {
            Some(e) => Err(e),
            None => result,
        }
    }
}

/// Where the half factors of `pp` go, declared on `plan`. In memory the plan
/// is as it was with them resident. On disk a pass holds two panels of whole
/// aux domains, and the build one domain's factor while it is written; panels
/// are widened into a quarter of what the plan leaves, each.
fn place_pp_factors(plan: &mut MemoryPlan, pp: &DirectBytes) -> Result<PpPlace, FerricError> {
    let (total, least) = (pp.movable / 8, pp.largest / 8);
    let want = StoreWant::new(PP_FACTORS, total, 1, least);
    let tier = decide_local_stores(plan, &[want])?[0].tier;
    let gb = pp.movable as f64 / 1e9;
    if tier == Tier::Memory {
        eprintln!("[ferric] {PP_FACTORS} ({gb:.3} GB): in memory");
        return Ok(PpPlace::MEMORY);
    }
    plan.reserve(
        "fitting one aux domain",
        (pp.build + pp.largest).div_ceil(8),
        Lifetime::Transient,
    );
    plan.check()?;
    let left = plan.budget_bytes().saturating_sub(plan.peak_bytes()) / 8;
    let panel_elems = (least + left / 4).min(total / 4).max(least);
    plan.reserve(PP_FACTORS, (2 * panel_elems).min(total), Lifetime::Resident);
    eprintln!(
        "[ferric] {PP_FACTORS} ({gb:.3} GB): on scratch disk, read in panels of {:.3} GB",
        8.0 * panel_elems as f64 / 1e9
    );
    Ok(PpPlace { tier, panel_elems })
}

/// Mutation-test entry point.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_linlccd_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    variant: LadderVariant,
    vvhv: &VvHv,
) -> Result<AmplitudeLinLccdResult, FerricError> {
    let cut = cfg.cutoff()?;
    let lcfg = cfg.assembly_config();
    let lb = assemble_basis(mol, obs, dfbs, op, rhf, &lcfg, vvhv)?;
    let (no, nv) = (lb.no, lb.nv);
    // (ia|jb) directly onto ragged blocks — the dense (no·nv)² tensor is
    // never formed (the lmp2 direct-assembly path, scale 1.0)
    let screen = cfg.fock_screen;
    let (rg, ..) =
        assemble_ragged_direct_aux(mol, dfbs, op, &lb, cut, 1.0, None, None, None, screen)?;

    // The ladder planes THIS function allocates beyond the localized basis
    // ([`reserve_ladders`], the planes the early check charged at entry),
    // debited from the pool where they are built. The mutation entry point
    // reaches here without the entry check, so this plan still checks the
    // ladders against the budget.
    let naux = dfbs.nbasis();
    let mut plan = MemoryPlan::resolve(
        cfg.eri3_budget_bytes,
        format!("amplitude LinLCCD {variant:?} (no={no}, nv={nv}, naux={naux})"),
    );
    let shapes = LocalShapes {
        nbas: obs.nbasis(),
        naux,
        no,
        nv,
    };
    reserve_ladders(&mut plan, &shapes, variant, dense_hole_hole(&shapes));
    // COMMIT against the process-global pool rather than merely CHECK against
    // a ceiling every other subsystem may re-read in full. `commit()` is
    // `check()` plus a DEBIT plus an RAII guard; with no pool installed it
    // degenerates to exactly the old `check()` plus an inert guard, which is
    // the trivial limit pinned by `mwe_cc_pool_is_inert_without_a_pool.rs`.
    //
    // HARD: every reservation on this plan is a dense tensor with no streaming
    // fallback in this driver but the AO tensor, whose tier is decided first, so
    // there is no None branch to take and a soft gate would be decoration.
    // The charge is the build's; the solve swaps it for its own
    // ([`linlccd_masked_solve`]).
    if let Some(pool) = ferric_core::memory::pool::global() {
        plan = plan.with_pool(&pool);
    }
    let hole_hole = dense_hole_hole(&shapes).1;
    let ao = ladder_setup(&shapes, variant, hole_hole).decide(&mut plan)?;
    let build_charge = plan.commit()?;

    // hh ladder coefficients (ik|jl): the OOOO block is no⁴ — tiny — via
    // the same whitened RI Gram as the canonical implementation. pp ladder:
    // whitened B over VV pairs, gathered per pair on demand — the (nv²)²
    // VVVV tensor is never formed.
    let (boo_t, bvv_t) = whitened_oo_vv(
        op,
        obs,
        dfbs,
        &lb.v2c,
        &lb.c_locc,
        variant.needs_vvvv_pub().then_some(&vvhv.c_vloc),
        ao,
    )?;
    let oo_g = boo_t.t().dot(&boo_t); // rows (i,k), cols (j,l): (ik|jl)
    drop(boo_t);
    drop(build_charge);

    let oo = if matches!(variant, LadderVariant::DriversOnly) {
        None
    } else {
        Some(OoGram::dense(oo_g, no))
    };
    let pp = match &bvv_t {
        Some(bvv) => PpSource::ladder_of(bvv, nv),
        None => PpSource::None,
    };
    // the localized RI factor and metric stay alive across the solve
    let held = 8 * (lb.b_flat.len() + lb.v2c.len());
    let (e_corr, it, relres) = linlccd_masked_solve(&rg, &lb.f_oo, oo.as_ref(), pp, cfg, held)?;

    let keep_fraction = kept_fraction(&rg, no, nv);
    Ok(AmplitudeLinLccdResult {
        e_corr,
        e_total: rhf.energy + e_corr,
        keep_fraction,
        cg_iterations: it,
        cg_relres: relres,
        cg_converged: true,
        lambda_boys: lb.lambda_boys,
        pp_factors: None,
    })
}

/// Masked ragged CG on the LinLCCD linear system, the solver
/// shared by the global-B path ([`amplitude_linlccd_with_virtuals`]) and
/// the integral-direct path ([`amplitude_linlccd_direct_with_virtuals`]),
/// extracted verbatim (the `riccati_masked_solve` pattern from the dRPA
/// port): F(t) + optional hh gather (coefficients via [`OoGram`]) +
/// optional pp per-pair domain Grams from a whitened global Bvv, then the
/// linear energy form Σ (ia|jb)(2T − T̃) on the pattern (not the stationary
/// Hylleraas functional: its solver error is first order in the residual).
/// Non-convergence is a hard error, so
/// `Ok` implies convergence.
///
/// The PCG vectors go where the budget beside the ladder factors and the pair
/// blocks puts them ([`pcg_place`]). The pool is debited for the ladder factors
/// and for the solve as long as there is room; a debit that does not fit is
/// not a refusal, because the pair blocks exist already. Without ladders
/// (drivers only) nothing refuses the run, so a solve over the budget is
/// printed and recorded ([`note_solve_over_budget`]), counting the
/// `caller_bytes` the caller holds across the solve.
fn linlccd_masked_solve(
    rg: &Ragged,
    f_oo: &Array2<f64>,
    oo: Option<&OoGram>,
    pp: PpSource<'_>,
    cfg: &AmplitudeLinLccdConfig,
    caller_bytes: usize,
) -> Result<(f64, usize, f64), FerricError> {
    let _timing = ferric_core::timing::Stage::scope("linlccd: solve");
    let ladders = oo.map_or(0, OoGram::heap_bytes) + pp.heap_bytes();
    let budget = ferric_core::memory::resolve_budget_bytes(cfg.eri3_budget_bytes);
    let place = solve_place(rg, ladders, &pp, budget);
    if oo.is_none() && matches!(pp, PpSource::None) {
        let who = "LinLCCD drivers-only";
        note_solve_over_budget(who, rg, cfg.cg_max_iter, caller_bytes, budget);
    }
    let _ladder_charge = try_reserve_global("LinLCCD ladder factors", ladders);
    let _solve_charge = try_reserve_global(
        "LinLCCD pair blocks and PCG vectors",
        solve_bytes_at(rg, cfg.cg_max_iter, place.tier),
    );
    // F(t) (rayon-parallel, deterministic), then the hh/pp ladders
    // (ferric_mp2::ladders: per-output-pair tasks, pattern-projected).
    check_system(rg, f_oo)?;
    let fock = PairProduct::new(rg, f_oo, &[], Parity::Even)?;
    let operator = LadderOperator {
        hole_hole: oo.map(HoleHole::Gram),
        pp: &pp,
        memory_budget_bytes: cfg.eri3_budget_bytes,
    };
    let mut ladders = FirstError(None);
    let solve = solve_ragged_into(
        rg,
        cfg.cg_rtol,
        cfg.cg_max_iter,
        place,
        |t, first, out, flops| {
            fock.apply_from(t, first, out, flops);
            ladders.run(|| apply_ladder_operator_into(rg, t, &operator, first, out, flops));
        },
    );
    let solve = ladders.then(solve)?;
    let (t, it, relres) = (solve.t, solve.iterations, solve.relres);
    if !solve.converged {
        return Err(FerricError::General(format!(
            "linlccd_amplitude(ragged): CG failed to converge (relres {relres:.2e} after {it} iters)"
        )));
    }

    Ok((linear_energy(rg, &t), it, relres))
}

/// E = Σ (ia|jb)(2 T_iajb − T_ibja) over the pattern (proof notebook §1): the
/// LINEAR form, exact at convergence but NOT stationary (its error is first
/// order in the CG residual, which `cg_rtol` must keep small). The stationary
/// Hylleraas form is an open decision (see the module doc).
fn linear_energy(rg: &Ragged, t: &[Array2<f64>]) -> f64 {
    let mut e_corr = 0.0;
    for (p, pb) in rg.pairs.iter().enumerate() {
        let (nbb, both) = (pb.db.len(), rg.weight(p));
        for (r_, &a) in pb.da.iter().enumerate() {
            for (c_, &b) in pb.db.iter().enumerate() {
                if !pb.pat[r_ * nbb + c_] {
                    continue;
                }
                let jv = both * pb.j_blk[(r_, c_)];
                let sr = pb.pos_da[b];
                let sc = pb.pos_db[a];
                let t_swap = if sr != usize::MAX && sc != usize::MAX {
                    t[p][(sr, sc)]
                } else {
                    0.0
                };
                e_corr += jv * (2.0 * t[p][(r_, c_)] - t_swap);
            }
        }
    }
    e_corr
}

/// [`pcg_place`] in what `budget` leaves beside the `ladders` bytes of factors
/// and one worker's application of `pp`, which runs inside the solve.
fn solve_place(rg: &Ragged, ladders: usize, pp: &PpSource<'_>, budget: usize) -> PcgPlace {
    let held = ladders.saturating_add(pp.worker_bytes(rg));
    pcg_place(rg, budget.saturating_sub(held))
}

/// [`amplitude_linlccd_direct`] on the system `aux` was prepared on.
pub fn amplitude_linlccd_direct_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    dcfg: &DirectConfig,
    variant: LadderVariant,
) -> Result<AmplitudeLinLccdResult, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    let r = amplitude_linlccd_direct(
        sys.mol(),
        sys.basis(),
        sys.basis_set(),
        aux.basis(),
        sys.op(),
        rhf,
        cfg,
        dcfg,
        variant,
    )?;
    Ok(r.0)
}

/// Integral-direct amplitude-threshold LinLCCD — the direct-path sibling
/// of [`amplitude_linlccd`] (the `amplitude_drpa_direct` pattern): the
/// global (naux, no·nv) B, the (naux, nao²) AO `eri3_tensor`, and the N⁵
/// whitening GEMM are never formed. RHS (ia|jb) via per-occupied sparse
/// strips ([`assemble_ragged_direct_local_screened`], scale = 1.0); the hh OOOO
/// block via the occ-occ direct pass ([`assemble_boo_direct`] — full aux
/// rows + GLOBAL whitening, so the hh matvec stays the exact Gram the
/// proof-notebook license requires). `Full` adds the pp ladder as
/// domain-FITTED factors, one per pair aux domain
/// ([`assemble_pp_fitted_direct_at`]) — that
/// block's SPD contract is the MEASURED one from the Phase-1 prototype
/// (scripts/queue/proto_linlccd_pp_psd.py),
/// not a Gram identity: re-run the measurement before extending it to new
/// operators or regimes.
#[allow(clippy::too_many_arguments)]
pub fn amplitude_linlccd_direct(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    dcfg: &DirectConfig,
    variant: LadderVariant,
) -> Result<(AmplitudeLinLccdResult, DirectStats), FerricError> {
    crate::helpers::require_converged_reference(rhf)?;
    let (vvhv, _) = checked_vvhv(mol, obs, obs_bs, rhf, "linlccd_amplitude(direct)")?;
    amplitude_linlccd_direct_with_virtuals(mol, obs, dfbs, op, rhf, cfg, dcfg, variant, &vvhv)
}

/// The ladders of a direct local LinLCCD run on `rg`: the hole-hole Gram and,
/// for `Full`, the fitted particle-particle factors, refused before either is
/// built when they do not fit the budget. `DriversOnly` builds none.
fn direct_ladders(
    (mol, obs, dfbs, op): (&Molecule, &PreparedBasis, &PreparedBasis, Operator),
    spaces: &LocalizedSpaces,
    rg: &Ragged,
    cfg: &AmplitudeLinLccdConfig,
    under: &DirectConfig,
    variant: LadderVariant,
) -> Result<(Option<OoGram>, Option<PpFitted>, PpPlace), FerricError> {
    if matches!(variant, LadderVariant::DriversOnly) {
        return Ok((None, None, PpPlace::MEMORY));
    }
    let floor = cfg.cutoff()?.floor();
    let plan = MemoryPlan::resolve(
        cfg.eri3_budget_bytes,
        format!(
            "direct amplitude LinLCCD {variant:?} (no={}, nv={}, naux={})",
            spaces.no,
            spaces.nv,
            dfbs.nbasis()
        ),
    );
    // held only while the tensors are built: the solve swaps the charge for
    // its own, as on the in-core path
    let (built, _charge, place) = DirectLadders {
        system: (mol, obs, dfbs),
        spaces,
        rg,
        dcfg: under,
        hole_hole: Some((floor, cfg.pair_gate_cal, None)),
        particle_particle: variant.needs_vvvv_pub().then_some(FitBlocks::Ladder),
        // the least the PCG solve holds beside the pair blocks and these
        // tensors, so that a run it cannot fit is refused here
        iteration_bytes: solve_least_bytes(rg, cfg.cg_max_iter).saturating_sub(rg.heap_bytes()),
    }
    .admit(plan)?;
    let oo = assemble_boo_direct(obs, dfbs, op, spaces, floor, cfg.pair_gate_cal, &built)?;
    // Full tier: domain-FITTED pp factors — ported on the
    // strength of the Phase-1 PSD measurement
    // (scripts/queue/proto_linlccd_pp_psd.py); see PpFitted's doc for the license.
    let pp = variant
        .needs_vvvv_pub()
        .then(|| {
            let system = (mol, obs, dfbs, op);
            assemble_pp_fitted_direct_at(system, spaces, rg, (&built, place))
        })
        .transpose()?;
    Ok((Some(oo), pp, place))
}

/// [`amplitude_linlccd_direct`] with a caller-supplied virtual space (the
/// mutation-test entry point, mirroring the global path).
#[allow(clippy::too_many_arguments)]
pub fn amplitude_linlccd_direct_with_virtuals(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeLinLccdConfig,
    dcfg: &DirectConfig,
    variant: LadderVariant,
    vvhv: &VvHv,
) -> Result<(AmplitudeLinLccdResult, DirectStats), FerricError> {
    let cut = cfg.cutoff()?;
    DirectEarly::check(
        "direct amplitude LinLCCD",
        (mol, dfbs, rhf),
        (cfg.eps, cfg.frozen_core, cfg.eri3_budget_bytes),
        (dcfg, cfg.pair_gate_cal),
        |_| 0,
    )?;
    let lambda = cfg.assembly_config().lambda_boys_spec();
    let spaces = localized_spaces_lambda(mol, obs, rhf, cfg.frozen_core, vvhv, lambda)?;
    let (rg, _n_gated, dstats) = assemble_ragged_direct_local_screened(
        mol,
        obs,
        dfbs,
        op,
        &spaces,
        cut,
        1.0,
        cfg.pair_gate_cal,
        dcfg,
        cfg.fock_screen,
        cfg.eri3_budget_bytes,
    )?;
    let system = (mol, obs, dfbs, op);
    let (oo, pp_factors, place) =
        direct_ladders(system, &spaces, &rg, cfg, &dcfg.under(cut), variant)?;
    let pp = match &pp_factors {
        Some(f) => PpSource::Fitted(f),
        None => PpSource::None,
    };
    let (e_corr, it, relres) = linlccd_masked_solve(&rg, &spaces.f_oo, oo.as_ref(), pp, cfg, 0)?;
    let keep_fraction = kept_fraction(&rg, spaces.no, spaces.nv);
    Ok((
        AmplitudeLinLccdResult {
            e_corr,
            e_total: rhf.energy + e_corr,
            keep_fraction,
            cg_iterations: it,
            cg_relres: relres,
            cg_converged: true,
            lambda_boys: spaces.lambda_boys,
            pp_factors: pp_factors.as_ref().map(|_| place.name()),
        },
        dstats,
    ))
}

impl LadderVariant {
    /// Public mirror of the crate-private `needs_vvvv` used by the canonical
    /// implementation, so the amplitude-threshold port keeps the same
    /// memory shape per variant.
    pub fn needs_vvvv_pub(self) -> bool {
        matches!(self, LadderVariant::Full)
    }
}

#[cfg(test)]
pub(crate) mod memory_tests {
    use super::*;
    use ferric_mp2::local_memory::with_storage_policy;
    use ferric_tensors::store::StoragePolicy;

    /// The build peak of the ladder blocks, plane by plane: the AO tensor,
    /// the metric factor, both whitened blocks and the MO chunk, with `oo_g`
    /// not built yet.
    #[test]
    fn the_ladder_plan_is_what_the_whitening_holds() {
        let (nbas, naux, no, nv) = (536usize, 1621usize, 49usize, 468usize);
        let s = LocalShapes { nbas, naux, no, nv };
        for (variant, bvv, chunk) in [
            (LadderVariant::Hh, 0, 256 * no * no),
            (
                LadderVariant::Full,
                naux * nv * nv,
                256 * (no * no + nv * nv),
            ),
        ] {
            let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "t");
            reserve_ladders(&mut plan, &s, variant, dense_hole_hole(&s));
            ladder_setup(&s, variant, dense_hole_hole(&s).1).reserve_dense(&mut plan);
            let building = naux * nbas * nbas + naux * naux + naux * no * no + bvv + chunk;
            assert_eq!(plan.peak_bytes(), building * 8, "{variant:?}");
        }
        // Many occupied, few AO functions: the Gram beside the OO block.
        let s = LocalShapes {
            nbas: 41,
            naux: 60,
            no: 40,
            nv: 1,
        };
        let mut plan = MemoryPlan::with_budget_bytes(usize::MAX, "t");
        reserve_ladders(&mut plan, &s, LadderVariant::Hh, dense_hole_hole(&s));
        ladder_setup(&s, LadderVariant::Hh, dense_hole_hole(&s).1).reserve_dense(&mut plan);
        assert_eq!(plan.peak_bytes(), (40usize.pow(4) + 60 * 1600) * 8);
    }

    /// Two occupied orbitals over six virtuals, every element kept.
    pub(crate) fn small_ragged() -> Ragged {
        let nv = 6;
        let all: Vec<usize> = (0..nv).collect();
        let pair = |(i, j): (usize, usize)| ferric_mp2::ragged::PairBlock {
            i,
            j,
            pat: vec![true; nv * nv],
            j_blk: Array2::zeros((nv, nv)),
            denom: ferric_mp2::ragged::Denominators {
                row: vec![1.0; nv],
                col: vec![1.0; nv],
                occ: [-1.0; 2],
                shift: Default::default(),
            },
            pos_da: all.clone(),
            pos_db: all.clone(),
            da: all.clone(),
            db: all.clone(),
        };
        let pairs = [(0, 0), (0, 1), (1, 1)].into_iter().map(pair).collect();
        Ragged::from_pairs(pairs, Array2::zeros((nv, nv)))
    }

    /// A budget that just holds the PCG vectors in memory does not hold them
    /// beside a pp application too.
    #[test]
    fn the_pcg_tier_leaves_room_for_the_pp_application() {
        // the placement is what is tested: FERRIC_STORAGE must not decide it
        with_storage_policy(StoragePolicy::Auto, || {
            let rg = small_ragged();
            let bvv = Array2::<f64>::zeros((500, 36));
            let pp = PpSource::ladder_of(&bvv, 6);
            let apply = pp.worker_bytes(&rg);
            assert!(apply > 0);
            let (mut lo, mut hi) = (0usize, 1usize << 30);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                match pcg_place(&rg, mid).tier {
                    Tier::Memory => hi = mid,
                    _ => lo = mid,
                }
            }
            assert_ne!(solve_place(&rg, 0, &pp, hi).tier, Tier::Memory);
            assert_eq!(solve_place(&rg, 0, &pp, hi + apply).tier, Tier::Memory);
            assert_eq!(solve_place(&rg, 0, &PpSource::None, hi).tier, Tier::Memory);
        });
    }
}
