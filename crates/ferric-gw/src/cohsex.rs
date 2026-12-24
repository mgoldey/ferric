//! COHSEX (static screened-exchange + Coulomb hole).
//!
//! Σ_SEX(m) = − Σ_i Σ_α [1/λ_α(0)]              M^α_{mi}²
//! Σ_COH(m) = +½ Σ_p Σ_α [1/λ_α(0) − 1]         M^α_{mp}²  (sum over ALL active MOs p)
//! ε^QP_m   = ε_m + ΔΣ_SEX(m) + Σ_COH(m) [+ Σ_x(m) − v_xc(m) for a KS reference]
//!
//! (ΔΣ_SEX = Σ_SEX − Σ_x; at an HF reference Σ_x − v_x = 0, so only the
//! correlation piece enters. The self-energy is static, so there is no QP
//! root search and the KS shift is a plain additive term.)
//!
//! Note: with the convention that W̃_total(0) = ε̃⁻¹(0) in the dressed basis,
//! the static *full* W̃ has eigenvalues 1/λ_α(0). The exchange piece of W̃(0)
//! (i.e., 1/λ_α = 1 modes) reproduces bare Σ_x; modes with 1/λ_α < 1 give the
//! screened exchange shift. We compute Σ_x separately (from bare B̃) and then
//! Σ_SEX uses the *reduced* weight (1/λ_α). Hedin's original convention is
//! equivalent up to a relabeling.

use crate::mo_b::MoB;
use crate::w_pdep;
use crate::{GwConfig, GwResult};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_rpa::PdepRpaResult;
use ferric_scf::ScfResult;
use ndarray::{Array1, Array2};
use std::sync::atomic::{AtomicBool, Ordering};

/// Gate the projected M tensor (m_modes, n_act, n_act) against the memory
/// budget.
///
/// # Why this returns `Err` instead of only printing
///
/// A warn-once `eprintln!` is a *diagnostic*, not a gate: the allocation goes
/// ahead regardless, one line of stderr scrolls past in a long GW log, and the
/// OOM killer arrives seconds later — the exact failure mode the budget
/// machinery exists to retire. A guard that cannot refuse is not a guard.
/// `project_b_into_pdep` is therefore fallible and every caller propagates.
///
/// The warn-once latch is kept for the *stderr* advice (the truncation hint is
/// worth printing once per process, not once per evGW iteration), but the
/// `Err` itself is unconditional.
///
/// # Why `budget` is a parameter
///
/// `resolve_budget_bytes(None)` would discard
/// [`GwConfig::memory_budget_bytes`](crate::GwConfig::memory_budget_bytes) and
/// substitute the env / cgroup / RAM-auto-detected ceiling instead — so a run
/// pinned to 4 GB could be gated against ~0.8× of a 23 GB box. The explicit
/// budget is threaded down, as in
/// `ferric_rpa::properties::pdep_polarizability_static`.
static M_PROJ_WARNED: AtomicBool = AtomicBool::new(false);
fn guard_m_proj(
    m_modes: usize,
    (n_rows, n_act): (usize, usize),
    naux: usize,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let budget = ferric_core::memory::resolve_budget_bytes(budget);
    // BOTH tensors, not just the one being allocated.
    //
    // `project_b_into_pdep` builds `m_proj` FROM `mo_b.b_full`, and `b_full`
    // stays live across the whole GEMM -- this guard runs before the reshape
    // at :130 and the product at :136, so at the peak both are resident. The
    // old charge counted only `m_proj`, a clean 2x under-count at full rank
    // where `m_modes == naux` makes them the same size:
    //
    //   system                naux  n_act    m_proj    b_full    true peak
    //   benzene/aug-cc-pVTZ   1512    300   1.09 GB   1.09 GB      2.18 GB
    //   GW100-scale           2000    500   4.00 GB   4.00 GB      8.00 GB
    //
    // Under truncation (`trunc_thresh > 0`) `m_modes < naux` and the two
    // differ, which is why they are summed rather than doubled.
    let m_proj_bytes = crate::budget::m_proj_rows_bytes(m_modes, n_rows, n_act);
    let b_full_bytes = crate::budget::b_full_rows_bytes(naux, n_rows, n_act);
    let need = m_proj_bytes.saturating_add(b_full_bytes);
    if need <= budget {
        return Ok(());
    }
    let msg = format!(
        "projected M tensor ({m_modes}×{n_rows}×{n_act}) plus the co-resident b_full \
         ({naux}×{n_rows}×{n_act}) = {:.2} GB exceeds the memory budget ({:.2} GB), and is \
         rebuilt every evGW iteration (×2 for U-GW). It needs a larger trunc_thresh or \
         trunc_thresh = 0 (every mode: b_full is then rotated in place and M needs no \
         memory), a smaller active space, or a larger budget.",
        need as f64 / 1e9,
        budget as f64 / 1e9,
    );
    if !M_PROJ_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("ferric-gw: {msg}");
    }
    Err(FerricError::General(format!("project_b_into_pdep: {msg}")))
}

/// Σ_x(m) = −Σ_i Σ_P B̃^P_{mi}² over EVERY occupied orbital of the channel (the
/// diagonal of the exact exchange in the MO basis), for every row `mo_b` holds:
/// entry `r` is active MO `mo_b.rows.start + r` (look an MO up with
/// [`MoB::row_of`]; for a full build, entry = active index).
///
/// The active orbitals' part is summed here from `b_full`; a frozen core's was
/// summed by the build (`MoB::core_sigma_x`), and a tensor built without it is
/// refused. Freezing the core leaves W and Σ_c without it, but the static shift
/// Σ_x − v_xc of a Kohn–Sham reference subtracts the v_xc of the whole density.
///
/// Elements are independent (each `sx[m]` is written exactly once by a
/// single `m`) — parallelize over `m`, order-preserving `par_iter` +
/// `collect` into the same-shape output (no reduction, bit-identical by
/// construction). No BLAS inside (scalar accumulation), so no
/// with_blas_threads guard. Serial below PAR_ROWS_THRESHOLD.
pub fn sigma_x_diag(mo_b: &MoB) -> Result<Array1<f64>, FerricError> {
    let core = mo_b.core_sigma_x()?;
    let t = crate::timing::Stage::start("gw:sigma_x");
    let mut sx = sigma_x_diag_untimed(mo_b);
    if let Some(core) = core {
        sx += core;
    }
    t.end();
    Ok(sx)
}

fn sigma_x_diag_untimed(mo_b: &MoB) -> Array1<f64> {
    let n_act = mo_b.n_rows();
    let naux = mo_b.naux;
    let n_occ = mo_b.n_occ_act;
    let compute_one = |m: usize| -> f64 {
        let mut acc = 0.0;
        for i in 0..n_occ {
            for p in 0..naux {
                let b = mo_b.b_full[(p, m, i)];
                acc += b * b;
            }
        }
        -acc
    };
    const PAR_ROWS_THRESHOLD: usize = 8;
    let sx: Vec<f64> = if n_act >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        (0..n_act).into_par_iter().map(compute_one).collect()
    } else {
        (0..n_act).map(compute_one).collect()
    };
    Array1::from_vec(sx)
}

/// Project B̃^P_{mn} onto PDEP dressed eigenpotentials V_α^P:
///   M[(α, m, n)] = Σ_P V_α^P · B̃^P_{mn}
///
/// Peak: a single (m_modes, n_act, n_act) f64 tensor beside `b_full`, REBUILT
/// every evGW outer iteration (and once per spin for U-GW). At full rank
/// (`trunc_thresh = 0`, the default) the drivers rotate `b_full` in place
/// instead ([`MoB::rotate_to`]) and read it through [`projection`].
///
/// Gated by `guard_m_proj` against `memory_budget_bytes` (the caller's
/// [`GwConfig::memory_budget_bytes`](crate::GwConfig::memory_budget_bytes), or
/// `None` to fall back to the env/auto ceiling). This function is FALLIBLE for
/// that reason — see `guard_m_proj`'s docs for why a warn-only form is
/// not a gate.
/// Pre-flight the BOTH-SPIN projection before either half is built.
///
/// U-GW allocates two `m_proj` tensors and holds them simultaneously
/// (`u_cohsex.rs:30-34` builds both, then calls `cohsex_pieces` on each; the
/// same shape repeats at `u_sigma.rs:41`, `:142` and `:325`, the last inside
/// the evGW iteration loop). Each `project_b_into_pdep` call gates
/// independently against the FULL budget, so both pass and the process holds
/// the sum -- a 4x under-count once `b_full` is counted too, on GW's largest
/// tensor pair.
///
/// Call this ONCE before the pair. The per-call guard inside
/// `project_b_into_pdep` still runs and is still correct for the closed-shell
/// path; this adds the spin-summed check that no single call can make.
pub fn guard_m_proj_both_spins(
    m_modes: usize,
    n_act_a: usize,
    n_act_b: usize,
    naux: usize,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    guard_m_proj_both_spins_rows(
        m_modes,
        (n_act_a, n_act_a),
        (n_act_b, n_act_b),
        naux,
        budget,
    )
}

/// [`guard_m_proj_both_spins`] for the two spins' `MoB`s as built (their
/// `b_full` may hold only the quasiparticle window's rows). Passes when both are
/// rotated to `v_dressed`: then [`projection`] allocates nothing.
pub(crate) fn guard_m_proj_both_mob(
    v_dressed: &Array2<f64>,
    mo_b_a: &MoB,
    mo_b_b: &MoB,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    if mo_b_a.is_rotated_to(v_dressed) && mo_b_b.is_rotated_to(v_dressed) {
        return Ok(());
    }
    guard_m_proj_both_spins_rows(
        v_dressed.ncols(),
        (mo_b_a.n_rows(), mo_b_a.n_act),
        (mo_b_b.n_rows(), mo_b_b.n_act),
        mo_b_a.naux,
        budget,
    )
}

fn guard_m_proj_both_spins_rows(
    m_modes: usize,
    (n_rows_a, n_act_a): (usize, usize),
    (n_rows_b, n_act_b): (usize, usize),
    naux: usize,
    budget: Option<usize>,
) -> Result<(), FerricError> {
    let pair = |n_rows: usize, n_act: usize| -> usize {
        crate::budget::m_proj_rows_bytes(m_modes, n_rows, n_act)
            .saturating_add(crate::budget::b_full_rows_bytes(naux, n_rows, n_act))
    };
    let need = pair(n_rows_a, n_act_a).saturating_add(pair(n_rows_b, n_act_b));
    let resolved = ferric_core::memory::resolve_budget_bytes(budget);
    if need <= resolved {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "U-GW holds BOTH spin projections at once (alpha {m_modes}x{n_rows_a}x{n_act_a} + \
         beta {m_modes}x{n_rows_b}x{n_act_b}, each with its co-resident b_full) = {:.2} GB, \
         exceeding the memory budget ({:.2} GB). Each spin's own guard passes because it \
         is checked against the whole budget independently. Needs trunc_thresh > 0, a \
         smaller active space, or a larger budget.",
        need as f64 / 1e9,
        resolved as f64 / 1e9,
    )))
}

/// The projected tensor `M[(α, m, n)]` together with the pool charge for its
/// bytes.
///
/// # Why a wrapper and not a bare `Array3`
///
/// The charge has to be released when the TENSOR is, not when
/// `project_b_into_pdep` returns. An evGW iteration builds `m_proj`, runs the
/// whole per-MO frequency sweep against it, and drops it at the end of the
/// iteration; a guard scoped to the constructor would credit ~12.5 GB back
/// while the tensor was still resident, and the next plane would be admitted
/// against bytes that are not there. Storing the guard beside the buffer -- the
/// `_charge: Reservation` pattern from
/// `ferric_integrals::three_index_source::ThreeIndexSource` -- makes
/// drop-of-tensor drop-of-charge.
///
/// `Deref<Target = Array3<f64>>` keeps all fourteen call sites unchanged:
/// `&m_proj` still coerces to `&Array3<f64>`, and `m_proj[(a, m, n)]` still
/// indexes. There is deliberately no `DerefMut` and no `into_inner`: handing
/// the buffer out without the guard is exactly the leak this type prevents.
#[derive(Debug)]
pub struct MProj {
    tensor: ndarray::Array3<f64>,
    _charge: ferric_core::memory::pool::Reservation,
}

impl std::ops::Deref for MProj {
    type Target = ndarray::Array3<f64>;
    fn deref(&self) -> &Self::Target {
        &self.tensor
    }
}

/// The projected tensor `M` as a self-energy or kernel reads it.
#[derive(Debug)]
pub enum Projection<'b> {
    /// `b_full` itself, rotated to the modes ([`MoB::rotate_to`]).
    InPlace(&'b ndarray::Array3<f64>),
    /// A tensor of its own beside `b_full`.
    Own(MProj),
}

impl std::ops::Deref for Projection<'_> {
    type Target = ndarray::Array3<f64>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::InPlace(b) => b,
            Self::Own(m) => m,
        }
    }
}

impl Projection<'_> {
    /// The tensor that lives beside `b_full`, `None` when `M` is `b_full`.
    pub fn beside_b_full(&self) -> Option<&ndarray::Array3<f64>> {
        match self {
            Self::InPlace(_) => None,
            Self::Own(m) => Some(m),
        }
    }

    /// [`Projection::beside_b_full`] by value, which ends the borrow of `b_full`.
    pub fn into_own(self) -> Option<MProj> {
        match self {
            Self::InPlace(_) => None,
            Self::Own(m) => Some(m),
        }
    }
}

/// `M = Vᵀ·B̃` for the modes `v_dressed`: a view of `b_full` when it is rotated
/// to them, else [`project_b_into_pdep`]'s own tensor.
///
/// # Errors
///
/// As [`project_b_into_pdep`].
pub fn projection<'b>(
    mo_b: &'b MoB,
    v_dressed: &Array2<f64>,
    memory_budget_bytes: Option<usize>,
) -> Result<Projection<'b>, FerricError> {
    if mo_b.is_rotated_to(v_dressed) {
        return Ok(Projection::InPlace(&mo_b.b_full));
    }
    project_b_into_pdep(mo_b, v_dressed, memory_budget_bytes).map(Projection::Own)
}

/// Projects the dressed MO tensor onto the PDEP modes:
/// `M[(α, m, n)] = Σ_P v_dressed[(P, α)] · b_full[(P, m, n)]`.
///
/// `v_dressed` has shape `(naux, m_modes)`; the result has shape
/// `(m_modes, n_act, n_act)` and carries a global memory-pool reservation for
/// its bytes, released when the returned [`MProj`] is dropped.
///
/// # Errors
///
/// Returns an error if `m_proj + b_full` exceeds the resolved memory budget
/// (`memory_budget_bytes`, or the auto-detected ceiling when `None`), or if
/// the global memory-pool reservation for `m_proj` is refused.
pub fn project_b_into_pdep(
    mo_b: &MoB,
    v_dressed: &Array2<f64>,
    memory_budget_bytes: Option<usize>,
) -> Result<MProj, FerricError> {
    let naux = mo_b.naux;
    let n_act = mo_b.n_act;
    let n_rows = mo_b.n_rows();
    let m_modes = v_dressed.ncols();
    // The historical ceiling check, UNCHANGED and first: it is the only gate on
    // the unbudgeted path, where the pool charge below is inert.
    guard_m_proj(m_modes, (n_rows, n_act), naux, memory_budget_bytes)?;
    // Debit the SHARED ledger for `m_proj` ALONE -- not `m_proj + b_full`,
    // which is what the ceiling check above compares.
    //
    // # Why only half of what the guard checks
    //
    // `b_full`'s bytes are ALREADY outstanding: `mo_b.rs` charges them into
    // this same pool and holds the guard inside the `MoB` the caller is passing
    // us by reference, so the `MoB` cannot have been dropped. Charging the sum
    // here would debit `b_full` a SECOND time -- an over-charge, which the
    // brief's rule 4 calls out as a bug in its own right because it refuses
    // jobs that would have fit. The pool's whole point is that the co-residency
    // is expressed by two live reservations, not by one gate summing what
    // another gate also counts.
    //
    // HARD (`reserve_global`), not soft. There is no fallback: this is a single
    // dense buffer produced by one GEMM and then indexed elementwise by
    // `cohsex_pieces` and `sigma_c_at_z`. The only way to shrink it is
    // `trunc_thresh > 0`, which changes the answer rather than the blocking, so
    // a `None` branch here could not stream anything -- and a soft gate whose
    // `None` branch does not actually stream is a lie.
    let charge = ferric_core::memory::pool::reserve_global(
        &format!("GW projected M tensor ({m_modes}x{n_rows}x{n_act})"),
        crate::budget::m_proj_rows_bytes(m_modes, n_rows, n_act),
    )?;
    // Reshape b_full (naux, n_rows, n_act) → (naux, n_rows*n_act) for one GEMM.
    let b_flat = mo_b
        .b_full
        .view()
        .into_shape_with_order((naux, n_rows * n_act))
        .expect("reshape b_full");
    // M_flat[(α, mn)] = Σ_P V[(P,α)] · b_flat[(P, mn)] = V^T · b_flat.
    // This (m_modes×naux)·(naux×n_act²) product is the single largest GEMM in
    // GW (rebuilt every evGW iteration, ×2 per spin for U-GW), so raise BLAS
    // threads on it under the opt-in guard.
    //
    // Call-path proof (this must NOT run inside a rayon parallel region — the
    // rayon-worker self-guard in opt_in_blas_threads() would silently degrade
    // the raise to 1 there, AND a raise inside a par region is a design error).
    // `project_b_into_pdep` is `pub` but every caller invokes it from serial
    // driver code, before any assembly/quadrature par_iter:
    //   * cohsex.rs::run_cohsex (:132) — before the row-parallel SEX/COH loops;
    //   * u_cohsex.rs::run_u_cohsex (:30-31) — before cohsex_pieces' par loops;
    //   * sigma.rs G0W0 (:245) / evGW outer `for it` loop (:508 — a plain
    //     serial for-loop, not rayon) — before the per-MO frequency work;
    //   * u_sigma.rs (:41-42,:142-143,:316-317) — same serial-driver placement;
    //   * bse.rs run_bse_tda/run_bse_c6/run_bse_c6_ks (:134,:420,:630) — before
    //     the row-parallel A-matrix assembly.
    // None of these enclose the call in a par_iter. opt_in_blas_threads()
    // additionally defaults to 1 (bit-identical to today) and self-guards to 1
    // from any rayon worker, so this is safe even if a future caller breaks the
    // assumption.
    let t = crate::timing::Stage::start("gw:m_proj(projection GEMM)");
    let m_flat: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || {
        mo_b.turn_to(v_dressed).t().dot(&b_flat)
    });
    t.end();
    Ok(MProj {
        tensor: m_flat
            .into_shape_with_order((m_modes, n_rows, n_act))
            .expect("reshape M"),
        _charge: charge,
    })
}

/// Per-MO static COHSEX pieces from a projected M tensor (one spin channel;
/// closed-shell RHF and each U-COHSEX spin call this with their own `mo_b`
/// and `m_proj`, sharing `w_static` — W is spin-independent):
///
///   ΔΣ_SEX(m) = −Σ_{i occ} Σ_α w_α M[(α,m,i)]²   (w_α = 1/λ_α(0) − 1)
///   Σ_COH(m)  = +½ Σ_{p all} Σ_α w_α M[(α,m,p)]²
///
/// One entry per row `mo_b` holds (entry `r` is active MO
/// `mo_b.rows.start + r`, see [`MoB::row_of`]); the sums over `i` and `p`
/// run over every active MO.
///
/// Independent per m_idx (each (delta_sex[m_idx], coh[m_idx]) pair is
/// written exactly once) — parallelize over m_idx, order-preserving
/// par_iter + collect (no reduction, bit-identical by construction). No
/// BLAS inside. Serial below PAR_ROWS_THRESHOLD.
pub(crate) fn cohsex_pieces(
    mo_b: &MoB,
    m_proj: &ndarray::Array3<f64>,
    w_static: &[f64],
) -> (Array1<f64>, Array1<f64>) {
    let t = crate::timing::Stage::start("gw:cohsex_pieces");
    let n_act = mo_b.n_act;
    let n_rows = mo_b.n_rows();
    let n_occ = mo_b.n_occ_act;
    let m_modes = w_static.len();
    const PAR_ROWS_THRESHOLD: usize = 8;
    let compute_one = |m_idx: usize| -> (f64, f64) {
        let mut delta_sex = 0.0;
        let mut coh = 0.0;
        for alpha in 0..m_modes {
            let w_a = w_static[alpha];
            // SEX: sum over occupied i.
            let mut sex_acc = 0.0;
            for i in 0..n_occ {
                let v = m_proj[(alpha, m_idx, i)];
                sex_acc += v * v;
            }
            delta_sex -= w_a * sex_acc;
            // COH: sum over ALL p (occ + vir).
            let mut coh_acc = 0.0;
            for p in 0..n_act {
                let v = m_proj[(alpha, m_idx, p)];
                coh_acc += v * v;
            }
            coh += 0.5 * w_a * coh_acc;
        }
        (delta_sex, coh)
    };
    let pieces: Vec<(f64, f64)> = if n_rows >= PAR_ROWS_THRESHOLD {
        use rayon::prelude::*;
        (0..n_rows).into_par_iter().map(compute_one).collect()
    } else {
        (0..n_rows).map(compute_one).collect()
    };
    let mut delta_sex = Array1::<f64>::zeros(n_rows);
    let mut coh = Array1::<f64>::zeros(n_rows);
    for (m_idx, (ds, c)) in pieces.into_iter().enumerate() {
        delta_sex[m_idx] = ds;
        coh[m_idx] = c;
    }
    t.end();
    (delta_sex, coh)
}

/// Run closed-shell COHSEX.
///
/// `vxc_diag`: absolute-MO-indexed v_xc diagonal for a KS (RKS) reference;
/// when given, Σ_x(m) − v_xc(m) is added to each QP energy. `None` ⇒ HF
/// reference, no shift.
#[allow(clippy::too_many_arguments)]
pub fn run_cohsex(
    mol: &Molecule,
    rhf: &ScfResult,
    mo_b: &MoB,
    v_dressed: &Array2<f64>,
    pdep: PdepRpaResult,
    qp_range: std::ops::Range<usize>,
    gw_cfg: &GwConfig,
    vxc_diag: Option<&Array1<f64>>,
) -> Result<GwResult, FerricError> {
    let _ = (mol, gw_cfg, rhf);
    let first_act = mo_b.first_act;
    let m_modes = v_dressed.ncols();

    // Σ_x for all active MOs (cheap), then we select qp_range at the end.
    let sigma_x_all = sigma_x_diag(mo_b)?;

    // Static reduced weights w_α = 1/λ_α(0) − 1.
    let w_static = w_pdep::static_weights(&pdep.eigenvalues_static);
    assert_eq!(w_static.len(), m_modes);

    // Project B̃ → M[(α,m,n)].
    let m_proj = projection(mo_b, v_dressed, gw_cfg.memory_budget_bytes)?;

    // ΔΣ_SEX(m) = −Σ_i Σ_α [1/λ_α(0) − 1] M[(α,m,i)]² = −Σ_i Σ_α w_α M²
    // Σ_COH(m)  = +½ Σ_p Σ_α  w_α                     M[(α,m,p)]²
    //
    // Hedin convention reconciliation: Σ_x already equals the bare-exchange
    // diagonal (=−Σ_i (mi|im) RI form). The *full* screened exchange
    // Σ_SEX_full(m) = −Σ_i Σ_α [1/λ_α(0)] M_{mi}² satisfies
    // Σ_x + ΔΣ_SEX = Σ_SEX_full (by linearity), so the QP equation only
    // needs the reduced-weight ΔΣ_SEX; Σ_x is reported separately.
    let (delta_sigma_sex, sigma_coh) = cohsex_pieces(mo_b, &m_proj, &w_static);

    // HF reference: Σ_x^GW − v_xc^HF = 0 exactly (the HF Fock already
    // contains Σ_x), so the QP correction is just the correlation piece
    // ΔΣ_SEX + Σ_COH. A KS reference adds the static Σ_x − v_xc below.
    //
    // Σ_x is reported either way — it equals the diagonal of the HF exchange
    // in the MO basis, used by the `sigma_x_matches_rhf_exchange` test.
    let mo_indices: Vec<usize> = qp_range.clone().collect();
    let mut eps_qp = Array1::<f64>::zeros(mo_indices.len());
    let mut eps_mf = Array1::<f64>::zeros(mo_indices.len());
    let mut sx_out = Array1::<f64>::zeros(mo_indices.len());
    let mut sc_out = Array1::<f64>::zeros(mo_indices.len());
    let z_out = Array1::<f64>::ones(mo_indices.len()); // Z=1 for static.

    for (idx, &mo_abs) in mo_indices.iter().enumerate() {
        if mo_abs < first_act {
            return Err(FerricError::General(format!(
                "qp_mos index {mo_abs} is in the frozen-core block"
            )));
        }
        let m_loc = mo_abs - first_act;
        let row = mo_b.row_of(m_loc)?;
        eps_mf[idx] = mo_b.eps_act[m_loc];
        sx_out[idx] = sigma_x_all[row];
        let dsex = delta_sigma_sex[row];
        let scoh = sigma_coh[row];
        sc_out[idx] = dsex + scoh;
        eps_qp[idx] = eps_mf[idx] + sc_out[idx];
        // KS reference: static Σ_x − v_xc. Skipped entirely (not "+ 0.0") for
        // an HF reference so that path is untouched (mirrors u_cohsex.rs).
        if let Some(v) = vxc_diag {
            eps_qp[idx] += sx_out[idx] - v[mo_abs];
        }
    }

    let n_states = mo_indices.len();
    Ok(GwResult {
        mo_indices,
        eps_mf,
        eps_qp,
        sigma_x: sx_out,
        sigma_c: sc_out,
        z_factor: z_out,
        qp_converged: vec![true; n_states], // closed-form static, no Newton solve
        n_ev_iter: 0,
        outer_converged: true,
        pdep,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    /// Deterministic synthetic dressed tensor (no RHF/PDEP build needed) —
    /// just needs plausible shapes for `sigma_x_diag` / the SEX-COH loops.
    fn synthetic_mo_b(naux: usize, n_act: usize, n_occ_act: usize) -> MoB {
        let mut b_full = Array3::<f64>::zeros((naux, n_act, n_act));
        for p in 0..naux {
            for m in 0..n_act {
                for n in 0..n_act {
                    // Arbitrary deterministic values, symmetric in (m,n) like a
                    // real dressed tensor for a fixed p (not required for the
                    // test, just plausible).
                    let v = ((p * 7 + m * 3 + n * 5 + 1) as f64).sin() * 0.1;
                    b_full[(p, m, n)] = v;
                }
            }
        }
        MoB::from_parts(
            b_full,
            Array2::<f64>::eye(naux),
            naux,
            n_act,
            0,
            n_occ_act,
            (0..n_act).map(|i| i as f64 * 0.1).collect(),
        )
        .expect("synthetic MoB charge (no pool installed in these unit tests)")
    }

    #[test]
    fn sigma_x_diag_bit_identical_across_thread_counts() {
        // P4: sigma_x_diag's per-m par_iter must be bit-identical regardless
        // of RAYON_NUM_THREADS — each element is written by exactly one
        // worker (map+collect, no reduction). n_act=12 exceeds
        // PAR_ROWS_THRESHOLD=8 so the parallel branch runs at 4 threads.
        let mo_b = synthetic_mo_b(10, 12, 5);
        let run_with_threads = |n: usize| -> Array1<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| sigma_x_diag(&mo_b).unwrap())
        };
        let r1 = run_with_threads(1);
        let r4 = run_with_threads(4);
        assert_eq!(r1.len(), r4.len());
        for (m, (a, b)) in r1.iter().zip(r4.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sigma_x_diag[{m}] not bit-identical: 1-thread={a:.17e}, 4-thread={b:.17e}"
            );
        }
    }

    #[test]
    fn cohsex_pieces_via_run_cohsex_bit_identical_across_thread_counts() {
        // Exercise the sex/coh and delta_sigma_sex row-parallel loops inside
        // run_cohsex end-to-end with a synthetic fixture (no RHF/PDEP-RPA
        // solve needed — those are integration-tested in
        // tests/h2o_g0w0_cohsex.rs). n_act=12 exceeds PAR_ROWS_THRESHOLD=8.
        let naux = 10;
        let n_act = 12;
        let mo_b = synthetic_mo_b(naux, n_act, 5);
        let v_dressed = Array2::<f64>::eye(naux);
        let eigenvalues_static: Vec<f64> =
            (0..naux).map(|k| 1.0 + 0.05 * (k as f64 + 1.0)).collect();
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let rhf_stub_pdep = || PdepRpaResult {
            e_rpa: 0.0,
            e_singles: None,
            n_eigenpotentials: naux,
            eigenvalues_static: eigenvalues_static.clone(),
            eigenpotentials: Array2::<f64>::eye(naux),
            dressed_eigenvectors: Array2::<f64>::eye(naux),
            quad_freqs: vec![],
            quad_weights: vec![],
            eigenvalues_freq: Array2::<f64>::zeros((0, naux)),
            inv_dielectric_freq: None,
            e_rpa_dft_diag: None,
            eigensolver_converged: true,
            route: ferric_rpa::RpaEnergyRoute::StaticEigenbasis,
        };
        // run_cohsex needs an rhf/gw_cfg but only for logging (`let _ = (mol,
        // gw_cfg, rhf)`), so any RHF result over the fixture molecule works —
        // build the cheapest one available.
        let obs = ferric_integrals::basis_bridge::PreparedBasis::new(
            &mol,
            &ferric_core::basis::bundled("sto-3g").unwrap(),
        )
        .unwrap();
        let op = ferric_integrals::operator::Operator::coulomb();
        let bounds = ferric_scf::screening::SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = ferric_scf::rhf::solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &ferric_scf::rhf::RhfConfig::default(),
        )
        .unwrap();
        let gw_cfg = GwConfig::default();

        let run_with_threads = |n: usize| -> GwResult {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                run_cohsex(
                    &mol,
                    &rhf,
                    &mo_b,
                    &v_dressed,
                    rhf_stub_pdep(),
                    0..n_act,
                    &gw_cfg,
                    None,
                )
                .unwrap()
            })
        };
        let r1 = run_with_threads(1);
        let r4 = run_with_threads(4);
        assert_eq!(r1.eps_qp.len(), r4.eps_qp.len());
        for (idx, (a, b)) in r1.eps_qp.iter().zip(r4.eps_qp.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "run_cohsex eps_qp[{idx}] not bit-identical: 1-thread={a:.17e}, 4-thread={b:.17e}"
            );
        }
        for (idx, (a, b)) in r1.sigma_c.iter().zip(r4.sigma_c.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "run_cohsex sigma_c[{idx}] not bit-identical: 1-thread={a:.17e}, 4-thread={b:.17e}"
            );
        }
    }

    /// The M-projection guard must REFUSE, not merely warn.
    ///
    /// `guard_m_proj` was a warn-once `eprintln!` returning `()`, justified in
    /// its own doc comment by `project_b_into_pdep` being infallible. A guard
    /// that cannot refuse is a diagnostic: the allocation proceeded, the line
    /// scrolled past in a long evGW log, and the OOM killer followed. This
    /// pins that the over-budget path is an `Err` reaching the caller.
    #[test]
    fn project_b_into_pdep_refuses_an_over_budget_projection() {
        let mo_b = synthetic_mo_b(8, 6, 3);
        let v_dressed = Array2::<f64>::eye(8);
        // 8 modes x 6 x 6 x 8 bytes = 2304 bytes. A 1 kB ceiling cannot hold it.
        let err = project_b_into_pdep(&mo_b, &v_dressed, Some(1_000))
            .expect_err("an over-budget M projection must be an Err, not a warning")
            .to_string();
        assert!(
            err.contains("project_b_into_pdep"),
            "must name the site: {err}"
        );
        assert!(
            err.contains("projected M tensor"),
            "must name the term: {err}"
        );
        assert!(
            err.contains("trunc_thresh"),
            "must keep the actionable advice: {err}"
        );
    }

    /// An over-estimating guard is also a bug. The SAME shape under an ample
    /// ceiling must run to completion and return the correct tensor, so the
    /// refusal above is attributable to the budget and not to the shape.
    #[test]
    fn project_b_into_pdep_still_runs_under_an_ample_budget() {
        let mo_b = synthetic_mo_b(8, 6, 3);
        let v_dressed = Array2::<f64>::eye(8);
        let m = project_b_into_pdep(&mo_b, &v_dressed, Some(1_000_000_000))
            .expect("an ample 1 GB budget must not be refused for a 2.3 kB tensor");
        assert_eq!(m.shape(), &[8, 6, 6]);
        // With v_dressed = I the projection is the identity on b_full, so this
        // also pins that adding the guard did not perturb the numerics.
        for p in 0..8 {
            for i in 0..6 {
                for j in 0..6 {
                    assert_eq!(m[(p, i, j)], mo_b.b_full[(p, i, j)]);
                }
            }
        }
    }

    /// The plumbing pin, distinct from the guard tests above: the ONLY
    /// difference between these two calls is `memory_budget_bytes`. A site
    /// passing `resolve_budget_bytes(None)` would discard
    /// `GwConfig::memory_budget_bytes` and substitute the env / cgroup /
    /// RAM-auto ceiling — under which both calls would have succeeded.
    #[test]
    fn project_b_into_pdep_honours_the_caller_budget_rather_than_discarding_it() {
        let mo_b = synthetic_mo_b(8, 6, 3);
        let v_dressed = Array2::<f64>::eye(8);
        assert!(project_b_into_pdep(&mo_b, &v_dressed, Some(1_000_000_000)).is_ok());
        assert!(
            project_b_into_pdep(&mo_b, &v_dressed, Some(1_000)).is_err(),
            "a caller-supplied 1 kB ceiling was ignored — the budget is not reaching the guard"
        );
    }
}
