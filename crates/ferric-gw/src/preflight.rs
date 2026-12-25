//! Memory pre-flight for GW and BSE, run before the reference SCF.
//!
//! The guards that protect GW's large planes (`mo_b::guard_b_full_rows` beside
//! the inverse-dielectric stack, `bse::check_bse_dense_alloc`) evaluate their
//! inequality only when the plane is about to be built: after the reference
//! SCF, the PDEP-RPA screening and, for BSE, an all-MO G0W0. A job whose dense
//! BSE matrix cannot fit therefore spends all of that work before it is
//! refused.
//!
//! Every shape those guards read is known before the SCF except the MO count,
//! and `nmo <= nbf` (canonical orthogonalization only ever drops functions).
//! [`gw`] and [`bse`] evaluate the SAME inequalities with `nbf` in place of
//! `nmo`, so they refuse a job the late guards would accept only when the SCF
//! would drop enough linearly dependent functions to shrink the plane below the
//! budget. Raising the budget (`memory_budget_gb=` / `[memory] budget_gb` /
//! `FERRIC_MEM_BUDGET_GB`) is the override, exactly as it is for the late
//! guards.
//!
//! The PDEP-RPA screening's own entry check
//! (`ferric_rpa::preflight_ceiling_closed_shell`) already reads only the
//! molecule and the bases; [`gw`] and [`bse`] run it before the SCF too.
//!
//! The modes and the dressing factor, `4 naux²` at full rank, are carried by every
//! run: they help decide where the stack goes and refuse nothing.
//!
//! Only planes whose size is fixed by the inputs are counted. At full rank
//! (`trunc_thresh == 0`, the default) the mode count is `naux` and the
//! inverse-dielectric stack is counted beside `b_full`, as `run_gw` does: whole
//! where it fits, two of its matrices where it goes to scratch disk. The
//! projection onto the modes is `b_full` itself then, and what turns it in place
//! ([`crate::mo_b::MoB::rotate_to`]) is counted. The matrix-free BSE solver is
//! counted as its subspace and the fewest rows of `b_full` it can hold: the
//! tensor itself goes to scratch disk when it does not fit beside the subspace. With
//! a PDEP truncation (`trunc_thresh > 0`) the mode count is not known until the
//! screening runs, so the stack and the projected tensor are left to the late
//! guards.
//!
//! A refusal is [`FerricError::MemoryExhausted`] (Python: `MemoryBudgetError`,
//! also a `RuntimeError`), and names what would make the job fit.
//!
//! Closed-shell shapes only: U-GW sizes both spin channels from its own
//! reference and keeps its late guards.

use ferric_core::orbitals::OrbitalSpace;
use ferric_core::FerricError;
use ferric_rpa::inverse_dielectric::{placement, resident_bytes};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::PreparedAux;
use ferric_tensors::store::{storage_policy, StoragePolicy, Tier};

use crate::bse::{BseMethod, BseOptions, BseSolver};
use crate::{budget, GwConfig, GwMethod};

/// The sizes a pre-flight reads, taken from the prepared bases and the
/// molecule (ECP applied) before any SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Orbital basis functions: the upper bound on the MO count.
    pub nbf: usize,
    /// Auxiliary (RI) basis functions.
    pub naux: usize,
    /// Doubly occupied orbitals of the closed-shell reference.
    pub nocc: usize,
}

impl Shape {
    /// The shape of the system `aux` was prepared on.
    pub fn of(aux: &PreparedAux<'_>) -> Self {
        let sys = aux.system();
        Self {
            nbf: sys.basis().nbasis(),
            naux: aux.basis().nbasis(),
            nocc: (sys.mol().nelec().max(0) as usize) / 2,
        }
    }

    /// The orbital space before the SCF: `nbf`, the upper bound, stands in for
    /// the retained count.
    fn space(&self, frozen_core: usize) -> Result<OrbitalSpace, FerricError> {
        OrbitalSpace::checked(self.nocc, self.nbf, frozen_core)
    }
}

/// The GW quasiparticle window `run_gw` will use, with `nbf` standing in for
/// the MO count (`default_qp_range` clamps to `nmo`).
fn qp_window(shape: &Shape, gw_cfg: &GwConfig) -> std::ops::Range<usize> {
    gw_cfg.qp_mos.clone().unwrap_or_else(|| {
        let lo = shape.nocc.saturating_sub(3);
        let hi = (shape.nocc + 3).min(shape.nbf);
        lo..hi
    })
}

/// The inverse-dielectric stack when its size is fixed by the inputs (full
/// rank, `m_modes == naux`, at `trunc_thresh <= 0`): its tier beside `beside`
/// bytes in `budget_bytes`, as `budget::make_room` chooses it, and the bytes it
/// then holds. `None` for a truncated run.
fn full_rank_stack(
    shape: &Shape,
    pdep_cfg: &PdepRpaConfig,
    (beside, budget_bytes): (usize, usize),
) -> Result<Option<(Tier, usize)>, FerricError> {
    // `PdepRpaConfig::n_kept_modes` keeps every mode at `trunc_thresh <= 0`.
    if pdep_cfg.trunc_thresh > 0.0 {
        return Ok(None);
    }
    let nodes = crate::self_energy_quadrature(&pdep_cfg.quadrature).n_points;
    let held = |tier| resident_bytes(nodes, shape.naux, tier);
    let fits = held(Tier::Memory).saturating_add(beside) <= budget_bytes;
    let tier = placement((nodes, shape.naux), fits)?;
    Ok(Some((tier, held(tier))))
}

/// [`full_rank_stack`] beside `planes` and what every run carries: the modes and
/// one dressing factor. The run counts those and is not refused for them; here
/// they only send the stack to disk.
fn placed_stack(
    shape: &Shape,
    pdep_cfg: &PdepRpaConfig,
    planes: usize,
    budget_bytes: usize,
) -> Result<Option<(Tier, usize)>, FerricError> {
    let carried =
        budget::mode_bytes(shape.naux, shape.naux).saturating_add(budget::factor_bytes(shape.naux));
    full_rank_stack(
        shape,
        pdep_cfg,
        (planes.saturating_add(carried), budget_bytes),
    )
}

fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

const RAISE: &str = "raise the budget (memory_budget_gb= in Python, [memory] budget_gb in the \
                     CLI, or FERRIC_MEM_BUDGET_GB)";

/// What a full-rank run charges beside `b_full` once it is built: the copy of
/// the modes with the block `b_full` is rotated in, or with the three matrices
/// of the contour screening's check. 0 for a truncated run, whose projection
/// has a size not known here.
fn full_rank_turn(
    (naux, rows, n_act): (usize, usize, usize),
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
) -> usize {
    if pdep_cfg.trunc_thresh > 0.0 {
        return 0;
    }
    let contour = gw_cfg.qp_continuation.may_use_contour()
        && !matches!(gw_cfg.method, GwMethod::Cohsex | GwMethod::ScCohsex);
    budget::rotation_bytes((naux, rows, n_act), contour)
}

/// `b_full` (window rows x active MOs), with a frozen core the narrowest panel
/// of its exchange block or, when larger, what the rotation to the modes adds
/// ([`full_rank_turn`]), and the full-rank stack against the budget: what
/// `run_gw` charges after the screening.
fn check_b_full(
    who: &str,
    shape: &Shape,
    rows: usize,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let frozen_core = gw_cfg.frozen_core;
    let n_act = shape.nbf.saturating_sub(frozen_core);
    let b_full = budget::b_full_rows_bytes(shape.naux, rows, n_act);
    let core = budget::core_exchange_bytes(shape.naux, rows, frozen_core.min(1), 1);
    let turn = full_rank_turn((shape.naux, rows, n_act), pdep_cfg, gw_cfg);
    let planes = b_full.saturating_add(core.max(turn));
    let stack = placed_stack(shape, pdep_cfg, planes, budget_bytes)?;
    let need = planes.saturating_add(stack.map_or(0, |(_, bytes)| bytes));
    if need <= budget_bytes {
        return Ok(());
    }
    let core_note = if turn > core {
        format!(" plus its rotation to the modes ({:.2} GB)", gb(turn))
    } else if core > 0 {
        format!(
            " plus one frozen orbital's exchange block ({:.2} GB)",
            gb(core)
        )
    } else {
        String::new()
    };
    let stack_note = match stack {
        None => String::new(),
        Some((tier, bytes)) => format!(
            " plus the inverse-dielectric stack ({} x {n}x{n}, {}: {:.2} GB)",
            crate::self_energy_quadrature(&pdep_cfg.quadrature).n_points,
            match tier {
                Tier::Memory => "in memory",
                _ => "two of its matrices in memory, the rest on scratch disk",
            },
            gb(bytes),
            n = shape.naux,
        ),
    };
    Err(FerricError::MemoryExhausted(format!(
        "{who}: refused before the reference SCF: the dressed MO tensor b_full \
         ({}x{rows}x{n_act} f64 = {:.2} GB){core_note}{stack_note} needs {:.2} GB, but the memory budget \
         is {:.2} GB (estimated with nbf = {} in place of the MO count). To fit: a larger \
         frozen_core, a smaller orbital or auxiliary basis, or {RAISE}.",
        shape.naux,
        gb(b_full),
        gb(need),
        gb(budget_bytes),
        shape.nbf,
    )))
}

/// The screening's own entry check (`ferric_rpa::preflight_ceiling_closed_shell`,
/// with the inverse-dielectric stack GW forces on), before the reference SCF.
fn screening(
    who: &str,
    aux: &PreparedAux<'_>,
    pdep_cfg: &PdepRpaConfig,
) -> Result<(), FerricError> {
    let sys = aux.system();
    ferric_rpa::preflight_ceiling_closed_shell(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        &crate::with_inv_dielectric(pdep_cfg),
    )
    .map_err(|e| match e {
        // Only the budget refusal; a configuration error passes through.
        FerricError::MemoryExhausted(msg) => FerricError::MemoryExhausted(format!(
            "{who}: refused before the reference SCF: the PDEP-RPA screening it runs first \
                 does not fit: {msg}"
        )),
        other => other,
    })
}

/// Refuse a closed-shell GW run on `aux`'s system whose screening or
/// fixed-size planes cannot fit the budget, or whose `qp_mos` window runs past
/// the last orbital, before the reference SCF.
pub fn gw(
    aux: &PreparedAux<'_>,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
) -> Result<(), FerricError> {
    gw_planes(&Shape::of(aux), pdep_cfg, gw_cfg)?;
    screening("run_gw", aux, pdep_cfg)
}

/// Refuse a closed-shell BSE run on `aux`'s system whose screening or
/// fixed-size planes cannot fit the budget, before the reference SCF.
pub fn bse(
    aux: &PreparedAux<'_>,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    method: BseMethod,
    opts: &BseOptions,
) -> Result<(), FerricError> {
    bse_planes(&Shape::of(aux), pdep_cfg, frozen_core, method, opts)?;
    screening(method.driver(), aux, pdep_cfg)
}

/// The `qp_mos` window and plane checks of [`gw`], on a [`Shape`].
pub fn gw_planes(
    shape: &Shape,
    pdep_cfg: &PdepRpaConfig,
    gw_cfg: &GwConfig,
) -> Result<(), FerricError> {
    let qp_range = qp_window(shape, gw_cfg);
    if qp_range.end > shape.nbf {
        return Err(FerricError::General(format!(
            "run_gw: qp_mos upper bound {} exceeds the number of basis functions ({}), so it \
             exceeds the number of MOs; refused before the reference SCF",
            qp_range.end, shape.nbf
        )));
    }
    let occupied = shape.space(gw_cfg.frozen_core)?.active_occupied();
    let rows = crate::sigma_rows(&qp_range, occupied, gw_cfg);
    check_b_full(
        "run_gw",
        shape,
        rows.len(),
        pdep_cfg,
        gw_cfg,
        ferric_core::memory::resolve_budget_bytes(gw_cfg.memory_budget_bytes),
    )
}

/// The plane checks of [`bse`], on a [`Shape`]: the all-active-MO `b_full` its G0W0
/// step builds (beside the full-rank stack), and with the dense solver the
/// `(ia)` matrices `check_bse_dense_alloc` counts, with the matrix-free one its
/// subspace and what it must hold of `b_full`.
pub fn bse_planes(
    shape: &Shape,
    pdep_cfg: &PdepRpaConfig,
    frozen_core: usize,
    method: BseMethod,
    opts: &BseOptions,
) -> Result<(), FerricError> {
    let who = method.driver();
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(pdep_cfg.memory_budget_bytes);
    // The G0W0 step of `run_bse`: every active MO.
    let gw_cfg = crate::bse::bse_gw_config(shape.nbf, frozen_core, pdep_cfg);
    let space = shape.space(frozen_core)?;
    let window = qp_window(shape, &gw_cfg);
    let rows = crate::sigma_rows(&window, space.active_occupied(), &gw_cfg);
    check_b_full(who, shape, rows.len(), pdep_cfg, &gw_cfg, budget_bytes)?;
    let (nocc, nvir, n) = (space.nocc, space.nvir, space.nov());
    if let BseSolver::Davidson { n_roots, settings } = &opts.solver {
        let columns = ferric_core::davidson::workspace_columns(settings, *n_roots, n);
        return check_davidson(
            who,
            crate::bse::davidson_bytes(method, n, columns),
            (shape.naux, space.nmo() - frozen_core, columns),
            budget_bytes,
        );
    }
    // `check_dense_response_alloc` adds the eigensolver's output to the
    // matrices `dense_matrix_count` counts.
    let n_mats = crate::bse::dense_matrix_count(method, opts) + 1;
    let need = budget::dense_ab_bytes(n, n_mats);
    if need <= budget_bytes {
        return Ok(());
    }
    Err(FerricError::MemoryExhausted(format!(
        "{who}: refused before the reference SCF: the dense solver holds {n_mats} (ia) \
         matrices, the eigensolver's output included, of {n}x{n} f64 (nocc={nocc} x \
         nvir={nvir}, estimated with nbf = {} in place of the MO count) = {:.2} GB, but the memory budget is {:.2} GB. To fit: \
         solver=\"davidson\" in Python's run_bse_tda / run_bse_full (matrix-free, the lowest \
         n_roots roots), a larger frozen_core, a smaller basis, or {RAISE}.",
        shape.nbf,
        gb(need),
        gb(budget_bytes),
    )))
}

/// The matrix-free solver's subspace of `columns` vectors and the part of
/// `b_full` it must hold: all of it under `storage = "memory"`, else two rows
/// ([`crate::bse_factors`]).
fn check_davidson(
    who: &str,
    space_bytes: usize,
    (naux, n_act, columns): (usize, usize, usize),
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let factors = match storage_policy()? {
        StoragePolicy::Memory => budget::b_full_rows_bytes(naux, n_act, n_act),
        _ => crate::bse_factors::least_factor_bytes(naux, n_act),
    };
    let need = space_bytes.saturating_add(factors);
    if need <= budget_bytes {
        return Ok(());
    }
    Err(FerricError::MemoryExhausted(format!(
        "{who}: refused before the reference SCF: the matrix-free solver holds a subspace of \
         {columns} vectors ({:.2} GB) beside {:.2} GB of b_full, but the memory budget is \
         {:.2} GB (estimated with the basis size in place of the MO count). To fit: fewer \
         n_roots, a smaller max_space, a larger frozen_core, a smaller basis, or {RAISE}.",
        gb(space_bytes),
        gb(factors),
        gb(budget_bytes),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pdep(trunc: f64, budget: usize) -> PdepRpaConfig {
        let mut c = PdepRpaConfig {
            trunc_thresh: trunc,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        // Gauss-Legendre, 20 points.
        c.quadrature = ferric_rpa::config::QuadratureConfig::default();
        c
    }

    const WATER_TZ: Shape = Shape {
        nbf: 58,
        naux: 146,
        nocc: 5,
    };

    #[test]
    fn small_gw_and_bse_pass_a_gigabyte() {
        let p = pdep(1e-4, 1 << 30);
        let g = GwConfig {
            memory_budget_bytes: Some(1 << 30),
            ..Default::default()
        };
        assert!(gw_planes(&WATER_TZ, &p, &g).is_ok());
        for m in [BseMethod::Tda, BseMethod::Full] {
            assert!(bse_planes(&WATER_TZ, &p, 0, m, &BseOptions::default()).is_ok());
        }
    }

    #[test]
    fn dense_bse_is_refused_with_the_davidson_alternative() {
        // nocc*nvir = 100*900 = 90_000: one TDA matrix is 64.8 GB.
        let big = Shape {
            nbf: 1000,
            naux: 10,
            nocc: 100,
        };
        let p = pdep(1e-4, 8 << 30);
        let e = bse_planes(&big, &p, 0, BseMethod::Tda, &BseOptions::default()).unwrap_err();
        assert!(matches!(e, FerricError::MemoryExhausted(_)), "{e:?}");
        let msg = e.to_string();
        assert!(msg.contains("before the reference SCF"), "{msg}");
        assert!(msg.contains("solver=\"davidson\""), "{msg}");
        // The matrix-free solver skips the dense check (b_full is small here).
        let davidson = BseOptions {
            solver: BseSolver::Davidson {
                n_roots: 4,
                settings: Default::default(),
            },
            pcm: None,
        };
        assert!(bse_planes(&big, &p, 0, BseMethod::Tda, &davidson).is_ok());
    }

    #[test]
    fn the_dense_count_is_the_late_guards() {
        // Exactly at the TDA budget: accepted; one byte under: refused, the
        // same `n^2 * (n_mats + 1) * 8 <= budget` the post-SCF guard
        // (`check_dense_response_alloc`, eigensolver output included) evaluates.
        let s = Shape {
            nbf: 30,
            naux: 1,
            nocc: 10,
        };
        let n = 10 * 20;
        let at = budget::dense_ab_bytes(n, 2);
        let b_full = budget::b_full_rows_bytes(1, 30, 30);
        assert!(b_full < at);
        assert!(bse_planes(
            &s,
            &pdep(1e-4, at),
            0,
            BseMethod::Tda,
            &BseOptions::default()
        )
        .is_ok());
        assert!(bse_planes(
            &s,
            &pdep(1e-4, at - 1),
            0,
            BseMethod::Tda,
            &BseOptions::default()
        )
        .is_err());
    }

    /// The BSE `b_full` is square in the active MOs: a frozen core shrinks
    /// both of its orbital axes, and the bar moves with it.
    #[test]
    fn a_frozen_core_shrinks_both_axes_of_the_bse_b_full() {
        let s = Shape {
            nbf: 100,
            naux: 400,
            nocc: 10,
        };
        let davidson = BseOptions {
            solver: BseSolver::Davidson {
                n_roots: 4,
                settings: Default::default(),
            },
            pcm: None,
        };
        // Beside it, one frozen orbital's column of the exchange block.
        let at =
            budget::b_full_rows_bytes(400, 96, 96) + budget::core_exchange_bytes(400, 96, 1, 1);
        assert!(at < budget::b_full_rows_bytes(400, 100, 96));
        let fits =
            |budget, fc| bse_planes(&s, &pdep(1e-4, budget), fc, BseMethod::Tda, &davidson).is_ok();
        assert!(fits(at, 4));
        assert!(!fits(at - 1, 4));
        assert!(!fits(at, 0));
    }

    #[test]
    fn full_rank_counts_the_stack_beside_b_full() {
        let s = Shape {
            nbf: 100,
            naux: 400,
            nocc: 10,
        };
        let g = GwConfig::default();
        let occupied = s.space(0).unwrap().active_occupied();
        let rows = crate::sigma_rows(&qp_window(&s, &g), occupied, &g);
        let b_full = budget::b_full_rows_bytes(400, rows.len(), 100);
        // All 20 matrices do not fit beside b_full: two are held, the rest on disk.
        let stack = 2 * 400 * 400 * 8;
        let with_budget = |b: usize| GwConfig {
            memory_budget_bytes: Some(b),
            ..Default::default()
        };
        // Truncated PDEP: b_full alone.
        assert!(gw_planes(&s, &pdep(1e-4, 0), &with_budget(b_full)).is_ok());
        // A negative threshold keeps every mode too.
        assert!(gw_planes(&s, &pdep(-1.0, 0), &with_budget(b_full)).is_err());
        // Full rank: b_full and the two matrices.
        let e = gw_planes(&s, &pdep(0.0, 0), &with_budget(b_full)).unwrap_err();
        assert!(e.to_string().contains("inverse-dielectric stack"), "{e}");
        // And the copy of the modes with the contour check's three matrices.
        let turn = 4 * 400 * 400 * 8;
        let full = b_full + stack + turn;
        assert!(gw_planes(&s, &pdep(0.0, 0), &with_budget(full)).is_ok());
        assert!(gw_planes(&s, &pdep(0.0, 0), &with_budget(full - 8)).is_err());
    }

    /// The modes and `V^{-1/2}` (`4 naux²`) send the stack to disk and refuse
    /// nothing. Planted mistake: leave them out of the tier decision, or put
    /// them in the refused need.
    #[test]
    fn the_carried_matrices_only_place_the_stack() {
        let s = Shape {
            nbf: 100,
            naux: 400,
            nocc: 10,
        };
        let p = pdep(0.0, 0);
        let nodes = crate::self_energy_quadrature(&p.quadrature).n_points;
        let square = 400 * 400 * 8;
        let g = |b: usize| GwConfig {
            memory_budget_bytes: Some(b),
            ..Default::default()
        };
        let occupied = s.space(0).unwrap().active_occupied();
        let rows = crate::sigma_rows(&qp_window(&s, &g(0)), occupied, &g(0)).len();
        let planes =
            budget::b_full_rows_bytes(400, rows, 100) + full_rank_turn((400, rows, 100), &p, &g(0));
        let carried = budget::mode_bytes(400, 400) + budget::factor_bytes(400);
        assert_eq!(carried, 4 * square);
        let tier = |b| placed_stack(&s, &p, planes, b).unwrap().unwrap().0;
        let all = planes + nodes * square;
        assert_eq!(tier(all + carried), Tier::Memory);
        assert_eq!(tier(all + carried - 8), Tier::Disk);
        assert!(gw_planes(&s, &p, &g(all)).is_ok());
        assert!(gw_planes(&s, &p, &g(planes + 2 * square)).is_ok());
    }

    /// n-dodecane/cc-pVDZ, ten roots matrix-free: the check asks for `b_full`,
    /// two matrices of the stack, the copy of the modes and the block of the
    /// rotation. It passed at 754 MB, without the last two, and the run then
    /// held the blocks of `b_full` a second time (1.41 GB).
    #[test]
    fn matrix_free_bse_is_counted_as_it_runs() {
        let s = Shape {
            nbf: 298,
            naux: 1036,
            nocc: 49,
        };
        let opts = BseOptions {
            solver: BseSolver::Davidson {
                n_roots: 10,
                settings: Default::default(),
            },
            pcm: None,
        };
        let at = |b: usize| bse_planes(&s, &pdep(0.0, b), 0, BseMethod::Tda, &opts);
        let width = crate::mo_b::rotation_width(1036, 298 * 298);
        let need = 8 * 1036 * (298 * 298 + 2 * 1036 + 1036 + width);
        assert!(at(need).is_ok());
        assert!(at(need - 8).is_err());
        assert!((765_000_000..775_000_000).contains(&need), "{need}");
        // A subspace larger than everything the GW step holds is refused.
        let wide = BseOptions {
            solver: BseSolver::Davidson {
                n_roots: 10,
                settings: ferric_core::davidson::DavidsonSettings {
                    max_space: Some(4000),
                    ..Default::default()
                },
            },
            pcm: None,
        };
        let e = bse_planes(&s, &pdep(0.0, need), 0, BseMethod::Tda, &wide).unwrap_err();
        assert!(e.to_string().contains("subspace"), "{e}");
    }

    /// n-dodecane/cc-pVDZ with cc-pVDZ-RI. Full rank must run in no more memory
    /// than the earlier default (40 or 20 points, `trunc_thresh = 1e-4`) needed:
    /// `b_full`, a projection of `modes` rows beside it, and every matrix of the
    /// stack. `modes` is a lower estimate of what 1e-4 keeps, so the bar is low.
    #[test]
    fn full_rank_needs_no_more_than_the_truncated_default_did() {
        let s = Shape {
            nbf: 298,
            naux: 1036,
            nocc: 49,
        };
        let modes = 600;
        let rows_gw = {
            let g = GwConfig::default();
            crate::sigma_rows(
                &qp_window(&s, &g),
                s.space(0).unwrap().active_occupied(),
                &g,
            )
            .len()
        };
        for (rows, nodes) in [(rows_gw, 40), (s.nbf, 20)] {
            let shape = (s.naux, rows, s.nbf);
            let b_full = budget::b_full_rows_bytes(s.naux, rows, s.nbf);
            let before =
                b_full + budget::m_proj_rows_bytes(modes, rows, s.nbf) + nodes * modes * modes * 8;
            let now = b_full
                + budget::projection_shape_bytes(shape, s.naux)
                + resident_bytes(nodes, s.naux, Tier::Disk);
            assert!(now <= before, "{rows} rows: {now} B > {before} B");
        }
    }

    #[test]
    fn qp_window_past_the_basis_is_refused_up_front() {
        let g = GwConfig {
            qp_mos: Some(0..59),
            ..Default::default()
        };
        let e = gw_planes(&WATER_TZ, &pdep(1e-4, 1 << 30), &g).unwrap_err();
        assert!(e.to_string().contains("qp_mos upper bound 59"), "{e}");
    }
}
