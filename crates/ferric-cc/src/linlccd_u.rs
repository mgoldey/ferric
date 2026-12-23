//! Open-shell (unrestricted) LinLCCD(hh).
//!
//! Same amplitude equations as [`crate::linlccd`] — see that module for the physics —
//! but built from **per-spin** orbitals, so it accepts a UHF reference or a
//! semi-canonicalized ROHF one.
//!
//! # Equations
//!
//! The amplitudes are the spin blocks `t_aa`, `t_bb` (antisymmetric, held over
//! pairs `i<j`, `a<b`) and `t_ab`. With `[ij|ab] = (ia|jb) - (ib|ja)`,
//!
//! ```text
//! D t_aa[ij,ab] = [ij|ab] + Sum_{k<l} [ij|kl] t_aa[kl,ab] + Sum_{c<d} [ab|cd] t_aa[ij,cd]
//! D t_ab[iJ,aB] = (ia|JB) + Sum_kL (ik|JL) t_ab[kL,aB]    + Sum_cD (ac|BD) t_ab[iJ,cD]
//! E = Sum_{i<j,a<b} [ij|ab] t_aa + (bb) + Sum_iJaB (ia|JB) t_ab
//! ```
//!
//! which are the spin-orbital equations of [`crate::linlccd`] with the spins
//! summed: nothing mixes the three blocks. The hh term belongs to `Hh` and
//! `Full`, the pp term to `Full`.
//!
//! Without the pp term each block couples only its occupied pairs, so `Hh` and
//! `DriversOnly` are solved directly, one block at a time, by the kernel of the
//! closed-shell solver ([`crate::linlccd_hh_direct`]); `Full` iterates.
//!
//! # Memory
//!
//! The direct solution holds the amplitudes, `B_ov`, the occupied-pair
//! matrices and the buffers of one panel of virtuals, whose height the budget
//! sets. For `Full` the DIIS history goes to scratch disk, and the pp ladder's `(ac|bd)` blocks
//! are rebuilt from `B_vv` in panels, when [`u_linlccd_plan`](crate::linlccd_u::u_linlccd_plan) finds no room for
//! them. The energy has the same bits either way.
//!
//! # ROHF references
//!
//! A raw ROHF `ScfResult` carries no `eps_beta`, and ferric's other open-shell code
//! falls back to α eigenvalues for both spins — the *effective* Roothaan Fock's, which
//! belong to neither spin. Rather than silently repeat that, this function REJECTS a
//! ROHF reference and directs the caller to
//! [`ferric_scf::semicanonical::semicanonicalize`], which produces genuine per-spin
//! orbitals and eigenvalues.
//!
//! # Singles are omitted
//!
//! This is a doubles-only method. For a UHF reference `f_ia = 0`, so no
//! singles enter at this order. A semicanonicalized ROHF or ROKS reference is
//! not a UHF stationary point: its occupied-virtual Fock blocks do not
//! vanish, and the energy returned here leaves out the singles they would
//! drive (at lowest order `Sum_ia f_ia^2 / (e_i - e_a)` per spin). That is the
//! convention of the double hybrids that use it
//! ([`crate::double_hybrid`]). Do not read the result as the complete
//! correlation energy of a ROHF reference.

use crate::ccsd_closed_shell::{
    aux_store, decide_loop_then_ao, describe_panels, diis_jacobi_step, ladder_budget_bytes,
    plan_in_panels, plan_numeric_choice,
};
use crate::helpers::{commit_expansion, expansion_plan};
use crate::linlccd::LadderVariant;
use crate::linlccd_hh_direct::{
    buffer_elems, choose_panels, panel_rows, solve_spin_block, Extents, PairKind,
};
use crate::u_ccsd::{chem, spin_counts, take_stores, tr, RiBlock, SpinSpace};
use crate::{u_ladder, CcConfig, CcResult};
use ferric_core::memory::plan::{Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup, AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_scf::result::Spin;
use ferric_scf::{PreparedAux, ScfResult};
use ferric_tensors::contract::ladder::{npair_strict, VvSource};
use ferric_tensors::contract::spin_ladder::{
    add_ladder_rows, hole_ladder_into, hole_matrix, pack_strict, spin_rows_into,
    stored_spin_ladder, SpinPair,
};
use ferric_tensors::store::{storage_policy, Panels, Residency, Tier, VecHistory};
use ndarray::{Array2, Array3, Array4, ArrayD, ArrayView2, Ix2, IxDyn};

/// The dimensions the memory plan is a pure function of.
#[derive(Debug, Clone, Copy)]
pub struct ULinLccdShape {
    /// Active occupied orbitals per spin.
    pub no: [usize; 2],
    /// Virtual orbitals per spin.
    pub nv: [usize; 2],
    /// AO basis functions.
    pub nbas: usize,
    /// Auxiliary basis functions.
    pub naux: usize,
    /// DIIS subspace depth.
    pub diis_subspace: usize,
}

impl ULinLccdShape {
    /// Rows (occupied pairs) and columns (virtual pairs) of each amplitude
    /// block: aa, bb, ab.
    fn blocks(&self) -> [(usize, usize); 3] {
        let ([oa, ob], [va, vb]) = (self.no, self.nv);
        [
            (npair_strict(oa), npair_strict(va)),
            (npair_strict(ob), npair_strict(vb)),
            (oa.saturating_mul(ob), va.saturating_mul(vb)),
        ]
    }

    fn amp_elems(&self) -> usize {
        self.blocks()
            .iter()
            .fold(0, |n, &(r, c)| n.saturating_add(r.saturating_mul(c)))
    }
}

/// The plan of one open-shell LinLCCD run.
#[derive(Debug, Clone)]
pub struct ULinLccdPlan {
    /// The plan, with every store tensor charged at its tier. It fits.
    pub plan: MemoryPlan,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where the DIIS history lives (`Memory` for the variants without one).
    pub diis: Tier,
    /// Virtuals `a` per panel of the direct solve, by block (aa, bb, ab); None
    /// for `Full`.
    pub panel_virtuals: Option<[usize; 3]>,
    /// Where each pp-ladder block lives (aa, bb, ab); `Full` only.
    pub vvvv: Option<[Residency; 3]>,
}

/// The spins of the two electrons of each block: aa, bb, ab.
const BLOCK_SPINS: [[usize; 2]; 3] = [[0, 0], [1, 1], [0, 1]];

/// `n` of the two spins of block `x`.
fn of_block(n: [usize; 2], x: usize) -> [usize; 2] {
    BLOCK_SPINS[x].map(|s| n[s])
}

fn extents_of(shape: &ULinLccdShape, x: usize) -> Extents {
    Extents {
        naux: shape.naux,
        no: of_block(shape.no, x),
        nv: of_block(shape.nv, x),
    }
}

fn block_kind(x: usize) -> PairKind {
    if x == 2 {
        PairKind::All
    } else {
        PairKind::Strict
    }
}

/// f64 the direct solve holds beside its panel buffers: the amplitudes, `B_ov`
/// and, for hh, the operand of every block.
fn direct_held_elems(shape: &ULinLccdShape, variant: LadderVariant) -> usize {
    let ov = (0..2).fold(0usize, |n, s| {
        n.saturating_add(shape.no[s].saturating_mul(shape.nv[s]))
    });
    let w = shape
        .blocks()
        .iter()
        .filter(|_| variant.needs_oooo())
        .fold(0usize, |n, &(r, _)| n.saturating_add(r.saturating_mul(r)));
    shape
        .amp_elems()
        .saturating_add(shape.naux.saturating_mul(ov))
        .saturating_add(w)
}

/// The plan of a run: [`u_linlccd_run_plan`] of `Full` in `live` bytes, or the
/// direct solution with its panel heights from the numeric budget and recorded.
fn run_plan(
    shape: ULinLccdShape,
    variant: LadderVariant,
    cfg: &CcConfig,
    live: usize,
) -> Result<ULinLccdPlan, FerricError> {
    if variant.needs_vvvv() {
        return u_linlccd_run_plan(shape, variant, cfg.memory_budget_bytes, live);
    }
    let sites = [
        "u-linlccd-aa-virtual-panels",
        "u-linlccd-bb-virtual-panels",
        "u-linlccd-ab-virtual-panels",
    ];
    let held = direct_held_elems(&shape, variant);
    let most = std::array::from_fn(|x| {
        let budgets = (cfg.memory_budget_bytes, live);
        choose_panels(
            sites[x],
            block_kind(x),
            extents_of(&shape, x),
            held,
            budgets,
        )
    });
    direct_plan(shape, variant, live, most)
}

/// The plan of `Hh` and `DriversOnly`: the direct solution, one block at a
/// time, with the setup's AO tensor where it fits and panels of at most `most`
/// virtuals per block.
fn direct_plan(
    shape: ULinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
    most: [usize; 3],
) -> Result<ULinLccdPlan, FerricError> {
    let ULinLccdShape {
        no, nv, nbas, naux, ..
    } = shape;
    let both = |f: &dyn Fn(usize) -> usize| f(0).saturating_add(f(1));
    let t = shape.amp_elems();
    let ov = both(&|s| no[s].saturating_mul(nv[s]));
    let b_ov = naux.saturating_mul(ov);
    let (oo, w, widest) = if variant.needs_oooo() {
        let squares = shape.blocks().map(|(r, _)| r.saturating_mul(r));
        (
            both(&|s| no[s].saturating_mul(no[s])),
            squares.iter().fold(0usize, |n, &x| n.saturating_add(x)),
            // Forming one block, or diagonalizing it. `no⁴` also covers what
            // the antisymmetrized rows are formed through.
            no[0].max(no[1]).saturating_pow(4).saturating_mul(2),
        )
    } else {
        (0, 0, 0)
    };
    let held = direct_held_elems(&shape, variant);
    let spare = (budget_bytes / F64_BYTES).saturating_sub(held);
    let rows = [0, 1, 2].map(|x| panel_rows(block_kind(x), extents_of(&shape, x), spare, most[x]));
    let buffers = (0..3)
        .map(|x| buffer_elems(block_kind(x), extents_of(&shape, x), rows[x]))
        .max()
        .unwrap_or(0);

    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "U-LinLCCD {} (no_a={}, no_b={}, nv_a={}, nv_b={}; direct solve)",
            variant.as_str(),
            no[0],
            no[1],
            nv[0],
            nv[1]
        ),
    );
    plan.reserve("t_aa, t_bb, t_ab (the result)", t, Lifetime::Resident);
    plan.reserve("per-spin B_ov", b_ov, Lifetime::Resident);
    plan.reserve(
        &format!("[ij|ab] panel buffers ({rows:?} virtuals; the largest block)"),
        buffers,
        Lifetime::Resident,
    );
    if w > 0 {
        plan.reserve("hh operands [ij|kl]", w, Lifetime::Resident);
        plan.reserve(
            "forming the hh operands (B_oo, one block's copies), before t",
            naux.saturating_mul(oo)
                .saturating_add(widest)
                .saturating_sub(t.saturating_add(buffers)),
            Lifetime::Transient,
        );
    }
    let ao = AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo blocks",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, ov.saturating_add(oo)).saturating_sub(b_ov),
        later: t.saturating_add(buffers).saturating_add(w),
    }
    .decide(&mut plan)?;
    plan.check()?;
    Ok(ULinLccdPlan {
        plan,
        ao,
        diis: Tier::Memory,
        panel_virtuals: Some(rows),
        vvvv: None,
    })
}

/// Decide where the tensors of a run live: all in memory when they fit, else
/// the DIIS history and then the pp-ladder blocks out, the blocks first in
/// panels a share of the budget wide, then in single blocks of their GEMMs and
/// halves of them. `Hh` and `DriversOnly` have neither: theirs is the plan of the
/// direct solution.
///
/// # Errors
///
/// The plan's breakdown when it does not fit with all of them out of memory.
pub fn u_linlccd_plan(
    shape: ULinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
) -> Result<ULinLccdPlan, FerricError> {
    if !variant.needs_vvvv() {
        return direct_plan(shape, variant, budget_bytes, [usize::MAX; 3]);
    }
    let policy = storage_policy()?;
    let declare = |rows: &[usize; 3]| {
        let mut wants = vec![VecHistory::want(
            crate::DIIS_LABEL,
            shape.diis_subspace.max(1),
            shape.amp_elems(),
            2,
        )];
        wants.extend(
            u_ladder::wants(shape.nv, *rows, policy)
                .into_iter()
                .map(|(_, w)| w),
        );
        (base_plan(&shape, *rows, budget_bytes), wants)
    };
    let attempt = |rows: &[usize; 3]| {
        let (mut plan, wants) = declare(rows);
        let blocks = u_ladder::wants(shape.nv, *rows, policy);
        let (at, ao) = decide_loop_then_ao(&mut plan, &wants, shape.naux, shape.nbas)?;
        let mut vvvv = [Residency::memory(1); 3];
        for ((x, _), r) in blocks.iter().zip(&at[1..]) {
            vvvv[*x] = *r;
        }
        Ok(ULinLccdPlan {
            plan,
            ao,
            diis: at[0].tier,
            panel_virtuals: None,
            vvvv: Some(vvvv),
        })
    };
    let widths = std::iter::once(u_ladder::panel_rows(shape.nv, budget_bytes))
        .chain(u_ladder::narrow_rows(shape.nv))
        .collect();
    plan_in_panels(shape.nbas, widths, &declare, &attempt)
}

/// [`u_linlccd_plan`] of `Full` in `live` bytes, with the panels that cut a block
/// recorded ([`plan_numeric_choice`]).
fn u_linlccd_run_plan(
    shape: ULinLccdShape,
    variant: LadderVariant,
    explicit: Option<usize>,
    live: usize,
) -> Result<ULinLccdPlan, FerricError> {
    plan_numeric_choice(
        "u-linlccd-panels",
        explicit,
        live,
        &|_: Option<&ULinLccdPlan>, bytes| u_linlccd_plan(shape, variant, bytes),
        &|p| {
            let cut = p
                .vvvv
                .map_or_else(Vec::new, |at| u_ladder::cut_blocks(shape.nv, &at));
            describe_panels("the stores in whole blocks", &cut)
        },
    )
}

/// The part of `Full` that stays in memory, with the AO tensor whole.
fn base_plan(shape: &ULinLccdShape, rows: [usize; 3], budget_bytes: usize) -> MemoryPlan {
    let ULinLccdShape {
        no, nv, nbas, naux, ..
    } = *shape;
    let m = |xs: &[usize]| xs.iter().fold(1usize, |n, &x| n.saturating_mul(x));
    let both = |f: &dyn Fn(usize) -> usize| f(0).saturating_add(f(1));
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "U-LinLCCD full (no_a={}, no_b={}, nv_a={}, nv_b={})",
            no[0], no[1], nv[0], nv[1]
        ),
    );
    plan.reserve(AO_TENSOR_LABEL, m(&[naux, nbas, nbas]), Lifetime::Transient);
    let ri = both(&|s| {
        let pairs = no[s].saturating_mul(no[s].saturating_add(nv[s]));
        naux.saturating_mul(pairs.saturating_add(m(&[nv[s], nv[s]])))
    });
    plan.reserve(
        "hh operands [ij|kl]",
        shape
            .blocks()
            .iter()
            .fold(0, |n, &(r, _)| n.saturating_add(m(&[r, r]))),
        Lifetime::Resident,
    );
    plan.reserve(
        "pp ladder scratch (packed t, Z, one panel's (ac|bd))",
        u_ladder::scratch_elems(no, nv, rows),
        Lifetime::Transient,
    );
    plan.reserve("per-spin RI blocks", ri, Lifetime::Resident);
    plan.reserve(
        "[ij|ab], D, T, R + DIIS value/error/extrapolant (7 amplitude sets)",
        shape.amp_elems().saturating_mul(7),
        Lifetime::Resident,
    );
    let largest = no[0].max(no[1]).saturating_mul(nv[0].max(nv[1]));
    plan.reserve(
        "setup: (ia|jb) and its reorderings (4 x the largest block)",
        m(&[largest, largest, 4]),
        Lifetime::Transient,
    );
    plan
}

/// Converged open-shell LinLCCD amplitudes in spin blocks.
#[derive(Debug, Clone)]
#[must_use]
pub struct ULinLccdResult {
    /// Correlation energy (Hartree); no singles, see the module notes.
    pub correlation_energy: f64,
    /// `t[ij,ab]` over `i<j`, `a<b`: alpha, then beta.
    pub t2_same: [Array2<f64>; 2],
    /// `t[i,J,a,B]`.
    pub t2_ab: Array4<f64>,
}

impl ULinLccdResult {
    /// The spin-orbital `t[i,j,a,b]` with alpha at even and beta at odd
    /// indices; the slots of the spin with fewer orbitals are zero.
    pub fn spin_orbital_t2(&self) -> Array4<f64> {
        let (oa, ob, va, vb) = self.t2_ab.dim();
        let (no2, nv2) = (2 * oa.max(ob), 2 * va.max(vb));
        let mut t = Array4::<f64>::zeros((no2, no2, nv2, nv2));
        for (s, (no, nv)) in [(oa, va), (ob, vb)].into_iter().enumerate() {
            let list = |n: usize| {
                (0..n)
                    .flat_map(|p| (p + 1..n).map(move |q| (2 * p + s, 2 * q + s)))
                    .collect::<Vec<_>>()
            };
            let ab = list(nv);
            for ((i, j), row) in list(no).into_iter().zip(self.t2_same[s].rows()) {
                for (&(a, b), &v) in ab.iter().zip(row) {
                    t[[i, j, a, b]] = v;
                    t[[j, i, b, a]] = v;
                    t[[i, j, b, a]] = -v;
                    t[[j, i, a, b]] = -v;
                }
            }
        }
        for ((i, j, a, b), &v) in self.t2_ab.indexed_iter() {
            let (i, j, a, b) = (2 * i, 2 * j + 1, 2 * a, 2 * b + 1);
            t[[i, j, a, b]] = v;
            t[[j, i, b, a]] = v;
            t[[i, j, b, a]] = -v;
            t[[j, i, a, b]] = -v;
        }
        t
    }
}

/// [`u_linlccd_blocks`] with the amplitudes expanded to interleaved spin
/// orbitals ([`ULinLccdResult::spin_orbital_t2`]), about eight times the size
/// of the spin blocks. Callers that want the energy alone call
/// [`u_linlccd_blocks`].
///
/// # Errors
///
/// See [`u_linlccd_blocks`]; also an expansion over budget, before any integral.
pub fn u_linlccd(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<CcResult, FerricError> {
    let space = open_shell_space(mol, scf, cfg)?;
    let shape = shape_of(&space, obs, dfbs, cfg);
    let spin_orbitals = (
        2 * space.no[0].max(space.no[1]),
        2 * space.nv[0].max(space.nv[1]),
    );
    let plan = expansion_plan("U-LinLCCD", shape.amp_elems(), spin_orbitals, cfg)?;
    let r = u_linlccd_blocks(mol, obs, dfbs, op, scf, cfg, variant)?;
    let _charge = commit_expansion(plan)?;
    Ok(CcResult {
        correlation_energy: r.correlation_energy,
        t1: None,
        t2: r.spin_orbital_t2(),
        ladder_route: None,
    })
}

/// The orbital spaces of an unrestricted-form reference.
fn open_shell_space(
    mol: &Molecule,
    scf: &ScfResult,
    cfg: &CcConfig,
) -> Result<SpinSpace, FerricError> {
    match scf.spin {
        Spin::Unrestricted => {}
        Spin::RestrictedOpen => {
            return Err(FerricError::General(
                "u_linlccd: a raw ROHF reference has no per-spin orbital energies (its \
                 eps are the EFFECTIVE Roothaan Fock's, belonging to neither spin). \
                 Semi-canonicalize first: \
                 ferric_scf::semicanonical::semicanonicalize(..).to_unrestricted_result(..)"
                    .into(),
            ))
        }
        Spin::Restricted => {
            return Err(FerricError::General(
                "u_linlccd: restricted reference — use ferric_cc::linlccd::linlccd".into(),
            ))
        }
    }
    let (nocc, nmo) = spin_counts(mol, scf)?;
    SpinSpace::new(scf, cfg.frozen_core, nocc, nmo)
}

fn shape_of(
    space: &SpinSpace,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    cfg: &CcConfig,
) -> ULinLccdShape {
    ULinLccdShape {
        no: space.no,
        nv: space.nv,
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
        diis_subspace: cfg.diis_subspace,
    }
}

/// The variants the open-shell drivers (CLI and Python) expose: [`LadderVariant::Hh`]
/// and [`LadderVariant::DriversOnly`], which have an independent reference
/// test; the open-shell `Full` has only a recorded value. The one place the
/// refusal and its message live: [`u_linlccd_on`], [`u_linlccd_preflight`]
/// and the CLI's config check call it.
///
/// # Errors
///
/// `variant` is [`LadderVariant::Full`].
pub fn check_exposed_variant(variant: LadderVariant) -> Result<(), FerricError> {
    if variant == LadderVariant::Full {
        return Err(FerricError::General(
            "open-shell LinLCCD: variant \"full\" has no independent reference test and is not \
             exposed; use \"hh\" or \"drivers-only\""
                .into(),
        ));
    }
    Ok(())
}

/// The open-shell LinLCCD of the CLI and Python drivers, the sibling of
/// [`crate::linlccd::linlccd_on`]: the RI solver [`u_linlccd_blocks`] on the
/// system `aux` was prepared on (Coulomb operator, the system's), `scf`
/// checked against it ([`PreparedAux::check_reference`]).
///
/// The reference must be a converged UHF result
/// ([`ferric_scf::semicanonical::require_converged_uhf`]); the kernel also
/// takes semicanonicalized ROHF and Kohn-Sham orbitals for the double
/// hybrids, whose equations keep the `f_ia` terms this doubles-only method
/// drops, and this entry refuses them. Only [`LadderVariant::Hh`] and
/// [`LadderVariant::DriversOnly`] are admitted: they are the variants with an
/// independent reference test (PySCF and numpy, `tests/validation_linlccd.rs`);
/// the open-shell `Full` has only a recorded value.
pub fn u_linlccd_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<ULinLccdResult, FerricError> {
    check_exposed_variant(variant)?;
    let sys = aux.system();
    aux.check_reference(scf)?;
    ferric_scf::semicanonical::require_converged_uhf(scf, "U-LinLCCD")?;
    u_linlccd_blocks(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        scf,
        cfg,
        variant,
    )
}

/// [`u_linlccd_blocks`]' memory plan from the molecule and the basis sizes
/// alone, for a driver to call BEFORE the reference SCF: the occupied counts
/// are the electron counts of `mol` and its multiplicity less
/// `cfg.frozen_core`, the virtuals fill `nbas`. The shapes do not depend on
/// the SCF, so a refusal is the one the post-SCF plan returns, a retained
/// count short of `nbas` (linear dependence) only making the real run smaller.
///
/// # Errors
///
/// A variant [`check_exposed_variant`] refuses, an inconsistent electron
/// count, a frozen core that leaves nothing to correlate, or the plan's
/// breakdown when it does not fit `budget_bytes`.
pub fn u_linlccd_preflight(
    mol: &Molecule,
    nbas: usize,
    naux: usize,
    cfg: &CcConfig,
    variant: LadderVariant,
    budget_bytes: usize,
) -> Result<ULinLccdPlan, FerricError> {
    check_exposed_variant(variant)?;
    let spaces =
        ferric_core::orbitals::OrbitalSpaces::unrestricted(mol, [nbas; 2], cfg.frozen_core)?;
    let spins = spaces.alpha_beta()?;
    u_linlccd_plan(
        ULinLccdShape {
            no: spins.map(|s| s.nocc),
            nv: spins.map(|s| s.nvir),
            nbas,
            naux,
            diis_subspace: cfg.diis_subspace,
        },
        variant,
        budget_bytes,
    )
}

/// Solve the LinLCCD amplitude equations on per-spin orbitals.
///
/// `scf` must be `Spin::Unrestricted`. For a ROHF reference, semi-canonicalize
/// first (see the module docs); the singles its non-zero `f_ia` would drive are
/// omitted.
///
/// # Errors
///
/// Another reference, an unconverged SCF, a memory plan over budget
/// ([`u_linlccd_plan`], before any integral), or `FerricError::Convergence`.
pub fn u_linlccd_blocks(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    cfg: &CcConfig,
    variant: LadderVariant,
) -> Result<ULinLccdResult, FerricError> {
    ferric_scf::occupations::check_perturbative_reference(mol, scf, cfg.frozen_core, "U-LinLCCD")?;
    let space = open_shell_space(mol, scf, cfg)?;
    let shape = shape_of(&space, obs, dfbs, cfg);
    if shape.amp_elems() == 0 {
        // Fewer than two correlated electrons, or no virtuals for them.
        let ([oa, ob], [va, vb]) = (space.no, space.nv);
        return Ok(ULinLccdResult {
            correlation_energy: 0.0,
            t2_same: [0, 1].map(|x| Array2::zeros(shape.blocks()[x])),
            t2_ab: Array4::zeros((oa, ob, va, vb)),
        });
    }
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut p = run_plan(shape, variant, cfg, budget)?;
    if let Some(pool) = &pool {
        p.plan = p.plan.with_pool(pool);
    }
    let _charge = p.plan.commit()?;

    // Every block the variant reads, in one pass over the AO tensor.
    let mut kinds = vec![RiBlock::Ov];
    if variant.needs_oooo() {
        kinds.push(RiBlock::Oo);
    }
    if variant.needs_vvvv() {
        kinds.push(RiBlock::Vv);
    }
    let ri = DressedRi::with_tier(op, obs, dfbs, p.ao)?;
    let mut blocks = space.ri_blocks(ri, &kinds)?.into_iter();
    let mut next = || blocks.next().expect("one block per kind");
    let b_ov = next();
    let Some(vvvv) = &p.vvvv else {
        let hh = variant
            .needs_oooo()
            .then(|| hh_operands(next(), space.no))
            .transpose()?;
        let rows = p.panel_virtuals.expect("the direct plan sets it");
        return solve_directly(&space, &b_ov, hh, rows);
    };
    let v = drivers(b_ov)?;
    let hh = hh_operands(next(), space.no)?;
    let b_vv = take_stores(&mut next())?;
    let mut pp = u_ladder::build(&b_vv, space.nv, vvvv)?;
    let pairs = u_ladder::spin_pairs(space.no, space.nv);
    let d = denominators(&space);
    ferric_core::memory::warn_if_rss_over("U-LinLCCD MO blocks built", p.plan.budget_bytes(), 1.1);

    let mut t: [ArrayD<f64>; 3] = std::array::from_fn(|x| &v[x] / &d[x]);
    let mut diis = ferric_solve::diis::Diis::with_tier(cfg.diis_subspace.max(1), p.diis);
    let mut e_old = 0.0;
    for iter in 0..cfg.max_iter {
        let e_corr: f64 = v.iter().zip(&t).map(|(v, t)| dot(v, t)).sum();
        if iter > 0 && (e_corr - e_old).abs() < cfg.energy_conv {
            let [aa, bb, ab] = t;
            let ([oa, ob], [va, vb]) = (space.no, space.nv);
            let ab = reshape(ab, &[oa, ob, va, vb]);
            let two = |x: ArrayD<f64>| x.into_dimensionality::<Ix2>().expect("2-D");
            return Ok(ULinLccdResult {
                correlation_energy: e_corr,
                t2_same: [two(aa), two(bb)],
                t2_ab: ab.into_dimensionality().expect("4-D"),
            });
        }
        e_old = e_corr;

        let mut r = v.clone();
        for x in 0..3 {
            let (r, t) = (&mut r[x], view2(&t[x]));
            let r2 = r.view_mut().into_dimensionality().expect("2-D");
            hole_ladder_into(hh[x].view(), t, r2)?;
            let z = stored_spin_ladder(&mut pp[x], pairs[x], t)?;
            let r = r.as_slice_mut().expect("standard layout");
            add_ladder_rows(pairs[x], (0, 0), z.view(), r);
        }
        let parts: [_; 3] = std::array::from_fn(|x| (&r[x], &d[x], &t[x]));
        let next = diis_jacobi_step(&mut diis, &parts)?;
        t = next.try_into().expect("three blocks in, three out");
    }

    Err(FerricError::Convergence(format!(
        "U-LinLCCD {variant:?} did not converge in {} iterations",
        cfg.max_iter
    )))
}

/// `Hh` and `DriversOnly` (`hh = None`) without iterating.
fn solve_directly(
    space: &SpinSpace,
    b_ov: &[Array3<f64>; 2],
    hh: Option<[Array2<f64>; 3]>,
    rows: [usize; 3],
) -> Result<ULinLccdResult, FerricError> {
    let mut w = hh.map_or([None, None, None], |w| w.map(Some));
    let mut solve = |x: usize| {
        let s = BLOCK_SPINS[x];
        solve_spin_block(
            block_kind(x),
            s.map(|s| b_ov[s].view()),
            w[x].take(),
            s.map(|s| space.eo[s].as_slice()),
            s.map(|s| space.ev[s].as_slice()),
            rows[x],
        )
    };
    let ((ea, aa), (eb, bb), (eab, ab)) = (solve(0)?, solve(1)?, solve(2)?);
    let ([oa, ob], [va, vb]) = (space.no, space.nv);
    let ab = ab.into_shape_with_order((oa, ob, va, vb));
    Ok(ULinLccdResult {
        correlation_energy: ea + eb + eab,
        t2_same: [aa, bb],
        t2_ab: ab.map_err(|e| FerricError::General(format!("U-LinLCCD t_ab: {e}")))?,
    })
}

fn dot(x: &ArrayD<f64>, y: &ArrayD<f64>) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn reshape(x: ArrayD<f64>, shape: &[usize]) -> ArrayD<f64> {
    x.into_shape_with_order(IxDyn(shape))
        .expect("same element count")
}

fn view2(x: &ArrayD<f64>) -> ArrayView2<'_, f64> {
    x.view().into_dimensionality().expect("2-D")
}

/// `[ij|ab]` of the three blocks as `[pair][pair]`: `i<j`, `a<b` for the
/// same-spin ones, `(i,J)`, `(a,B)` for the opposite-spin one.
fn drivers(b: [Array3<f64>; 2]) -> Result<[ArrayD<f64>; 3], FerricError> {
    let same = |b: &Array3<f64>| {
        let g = tr(&chem(b, b), &[0, 2, 1, 3]);
        let g = &g - &tr(&g, &[0, 1, 3, 2]);
        Ok::<_, FerricError>(pack_strict(&g)?.into_dyn())
    };
    let ab = tr(&chem(&b[0], &b[1]), &[0, 2, 1, 3]);
    let (rows, cols) = (ab.shape()[0] * ab.shape()[1], ab.shape()[2] * ab.shape()[3]);
    Ok([same(&b[0])?, same(&b[1])?, reshape(ab, &[rows, cols])])
}

/// `[ij|kl]` as `[pair][pair]`, in the row order of [`drivers`]: the hh ladder
/// matrices. A same-spin one is the ladder's `W` over occupied orbitals, formed
/// from `B_oo` without the `no^4` image [`hole_matrix`] would need.
fn hh_operands(b: [Array3<f64>; 2], no: [usize; 2]) -> Result<[Array2<f64>; 3], FerricError> {
    let img = reshape(chem(&b[0], &b[1]), &[no[0] * no[0], no[1] * no[1]]);
    let ab = hole_matrix(SpinPair::Mixed { no, nv: [0; 2] }, view2(&img));
    drop(img);
    let [a, b] = b;
    let same = |b: Array3<f64>, no: usize| {
        let n = npair_strict(no);
        let mut w = Array2::zeros((n, n));
        let b = aux_store(b.into_dyn())?;
        let mut b = Panels::view(&b);
        let pair = SpinPair::Same { no, nv: no };
        spin_rows_into(VvSource::Same(&mut b), pair, 0, w.view_mut())?;
        Ok::<_, FerricError>(w)
    };
    Ok([same(a, no[0])?, same(b, no[1])?, ab])
}

/// `e_i + e_j - e_a - e_b` in the order of [`drivers`].
fn denominators(sp: &SpinSpace) -> [ArrayD<f64>; 3] {
    let strict = |e: &[f64]| -> Vec<f64> {
        (0..e.len())
            .flat_map(|p| (p + 1..e.len()).map(move |q| e[p] + e[q]))
            .collect()
    };
    let all = |x: &[f64], y: &[f64]| -> Vec<f64> {
        x.iter()
            .flat_map(|&p| y.iter().map(move |&q| p + q))
            .collect()
    };
    let block = |o: Vec<f64>, v: Vec<f64>| {
        Array2::from_shape_fn((o.len(), v.len()), |(r, c)| o[r] - v[c]).into_dyn()
    };
    [
        block(strict(&sp.eo[0]), strict(&sp.ev[0])),
        block(strict(&sp.eo[1]), strict(&sp.ev[1])),
        block(all(&sp.eo[0], &sp.eo[1]), all(&sp.ev[0], &sp.ev[1])),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::u_ccsd::URiBlocks;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::RhfConfig;
    use ferric_scf::screening::SchwarzBounds;

    fn worst(x: &ArrayD<f64>) -> f64 {
        x.iter().fold(0.0, |m, v| m.max(v.abs()))
    }

    /// The converged blocks, expanded, solve the spin-orbital equations
    /// `D t = <ij||ab> + <kl||ij> t_klab / 2 + <ab||cd> t_ijcd / 2` built from
    /// dense antisymmetrized integrals without any spin block, and give the
    /// energy `<ij||ab> t / 4`.
    fn solves_the_spin_orbital_equations(xyz: &str, mult: usize, rohf: bool) {
        let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
        let basis = |n| PreparedBasis::new(&mol, &ferric_core::basis::bundled(n).unwrap()).unwrap();
        let (obs, aux) = (basis("6-31g"), basis("cc-pvdz-ri"));
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let ctx = ParallelContext::default();
        let scf_cfg = RhfConfig::default()
            .with_density_conv(1e-9)
            .with_max_iter(300);
        let scf = if rohf {
            let r = ferric_scf::rohf::solve_rohf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();
            ferric_scf::semicanonical::semicanonicalize_from_spin_focks(&mol, &r)
                .unwrap()
                .to_unrestricted_result(&r)
        } else {
            ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &scf_cfg).unwrap()
        };
        let cfg = CcConfig {
            energy_conv: 1e-13,
            max_iter: 200,
            ..Default::default()
        };

        let space = open_shell_space(&mol, &scf, &cfg).unwrap();
        let mut b = space
            .ri_blocks(
                DressedRi::with_tier(op, &obs, &aux, AoTier::Dense).unwrap(),
                &[RiBlock::Ov, RiBlock::Oo, RiBlock::Vv],
            )
            .unwrap()
            .into_iter();
        let ri = URiBlocks {
            no: space.no,
            nv: space.nv,
            eo: space.eo.clone(),
            ev: space.ev.clone(),
            b_ov: b.next().unwrap(),
            b_oo: b.next().unwrap(),
            b_vv: b.next().unwrap(),
        };
        // Alpha spin orbitals first, then beta.
        let (oo, ov, _, vv, eo, ev) = crate::ccsd::so_uhf_tensors(&ri);
        let v = crate::ccsd::so_asym(&ov, &ov, &ov, &ov);
        let v_oooo = crate::ccsd::so_asym(&oo, &oo, &oo, &oo);
        let v_vvvv = crate::ccsd::so_asym(&vv, &vv, &vv, &vv);
        let interleaved = |n: [usize; 2]| -> Vec<usize> {
            (0..n[0])
                .map(|p| 2 * p)
                .chain((0..n[1]).map(|p| 2 * p + 1))
                .collect()
        };
        let (io, iv) = (interleaved(space.no), interleaved(space.nv));

        for variant in [
            LadderVariant::DriversOnly,
            LadderVariant::Hh,
            LadderVariant::Full,
        ] {
            let r = u_linlccd(&mol, &obs, &aux, op, &scf, &cfg, variant).unwrap();
            let t = ArrayD::from_shape_fn(v.raw_dim(), |k| {
                r.t2[[io[k[0]], io[k[1]], iv[k[2]], iv[k[3]]]]
            });
            let hh = crate::u_ccsd::ein("klij,klab->ijab", &[&v_oooo, &t]) * 0.5;
            let pp = crate::u_ccsd::ein("ijcd,abcd->ijab", &[&t, &v_vvvv]) * 0.5;
            let mut residual = v.clone();
            if variant.needs_oooo() {
                residual += &hh;
            }
            if variant.needs_vvvv() {
                residual += &pp;
            }
            residual.indexed_iter_mut().for_each(|(k, x)| {
                *x -= (eo[k[0]] + eo[k[1]] - ev[k[2]] - ev[k[3]]) * t[&k];
            });
            let e = 0.25 * dot(&v, &t);
            let context = format!("multiplicity {mult}, ROHF {rohf}, {variant:?}");
            // Each ladder is large beside the bar, so a missing one shows.
            assert!(worst(&hh) > 1e-4 && worst(&pp) > 1e-3, "{context}");
            // |dE| < 1e-13 leaves the amplitudes good to its square root.
            assert!(
                worst(&residual) < 1e-6,
                "{context}: residual {:.1e}",
                worst(&residual)
            );
            assert!(
                (e - r.correlation_energy).abs() < 1e-11,
                "{context}: {e} vs {}",
                r.correlation_energy
            );
        }
    }

    const OH: &str = "2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.9697\n";
    const NH: &str = "2\n\nN 0.0 0.0 0.0\nH 0.0 0.0 1.0362\n";

    #[test]
    fn uhf_doublet_solves_the_spin_orbital_equations() {
        solves_the_spin_orbital_equations(OH, 2, false);
    }

    #[test]
    fn uhf_triplet_solves_the_spin_orbital_equations() {
        solves_the_spin_orbital_equations(NH, 3, false);
    }

    /// Semicanonicalized ROHF orbitals: the doubles equations hold; the
    /// singles they leave out are the module's documented omission.
    #[test]
    fn rohf_doublet_and_triplet_solve_the_spin_orbital_equations() {
        solves_the_spin_orbital_equations(OH, 2, true);
        solves_the_spin_orbital_equations(NH, 3, true);
    }
}
