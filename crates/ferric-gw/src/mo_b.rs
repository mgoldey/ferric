//! Full-MO dressed RI tensor B̃^P_{mn} = V^{-1/2}_{PQ} (Q | mn),
//! shape (naux, n_active_mo, n_active_mo).
//!
//! "Active" = MO indices `frozen_core..nmo`. The frozen-core indices are
//! excluded from the (m,n) pair list to match the PDEP intermediates that
//! were built with the same frozen_core.

use ferric_core::mol::Molecule;
use crate::GwSystem;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ferric_mp2::rimp2::cholesky_inverse_sqrt;
use ferric_scf::{ScfResult, Spin};
use ndarray::{s, Array2, Array3};

/// Dressed RI integrals over the full active-MO square.
///
/// # Why this is not `Clone`
///
/// It carries a [`ferric_core::memory::pool::Reservation`] for `b_full`'s
/// bytes (see the `_charge` field). A `Clone` would either duplicate the
/// tensor without duplicating the charge -- letting the pool hand out the same
/// bytes twice, which is the exact non-composition defect the pool exists to
/// fix -- or silently re-reserve and be able to fail, which `Clone` cannot
/// express. `MoB::clone()` has no callers (only field clones:
/// `mo_b.eps_act.clone()`), and the type is not used outside this crate.
#[derive(Debug)]
pub struct MoB {
    /// Shape (naux, rows.len(), n_act):
    /// `b_full[(P, r, n)] = Σ_Q V^{-1/2}_{PQ} (Q|mn)` with `m = rows.start + r`
    /// (active-MO indices). [`build_full_b`] keeps every row; the Σ drivers
    /// build only the quasiparticle window's rows ([`build_window_b`]), since
    /// Σ_x, Σ_c and COHSEX of state `m` read row `m` alone (the sums over `n`
    /// run along the second axis, which always spans every active MO).
    pub b_full: Array3<f64>,
    /// The active-MO rows `b_full` holds (`0..n_act` for a full build). Map an
    /// active index to its row with [`MoB::row_of`].
    pub rows: std::ops::Range<usize>,
    /// V^{-1/2}, shape (naux, naux). Same as `RpaIntermediates.v_inv_sqrt`.
    pub v_inv_sqrt: Array2<f64>,
    /// Number of auxiliary (RI) basis functions; leading dimension of `b_full`.
    pub naux: usize,
    /// Number of active MOs (= n_total_mo - frozen_core).
    pub n_act: usize,
    /// Absolute MO index of the first active MO (== frozen_core).
    pub first_act: usize,
    /// Number of doubly-occupied active MOs (= nocc_total - frozen_core).
    pub n_occ_act: usize,
    /// Mean-field orbital energies on the active block, length n_act.
    pub eps_act: Vec<f64>,
    /// The pool charge for `b_full`, held for exactly the tensor's lifetime.
    ///
    /// Storing the RAII guard IN the struct that owns the buffer is what turns
    /// drop-of-tensor into drop-of-charge with no signature churn -- the
    /// `_charge: Reservation` pattern
    /// `ferric_integrals::three_index_source::ThreeIndexSource` uses. An evGW
    /// run builds one `MoB` and holds it across every outer iteration, so the
    /// charge must live that long and no longer; a guard released at the end of
    /// `build_mo_b_from_source` would credit ~12.5 GB back to the pool while
    /// the tensor was still resident, and `m_proj` would then be admitted
    /// against bytes that are not there.
    ///
    /// Inert when no pool is installed -- the trivial limit that keeps the
    /// unbudgeted path bit-identical (`tests/mwe_gw_pool_is_inert_without_a_pool.rs`).
    _charge: ferric_core::memory::pool::Reservation,
}

/// Debit the shared pool for one `b_full` plane.
///
/// One function so the production path and the test fixtures charge the SAME
/// label and the SAME bytes; two open-coded `reserve_global` calls would drift,
/// which is the estimator-vs-allocator divergence `MemoryPlan`'s module doc
/// spends three paragraphs on.
///
/// HARD (`reserve_global`), not soft: there is no fallback. `b_full` is one
/// dense `(naux, n_act, n_act)` buffer that the whole crate indexes directly
/// (`mo_b.b_full[(p, m, i)]` in `sigma_x_diag`, reshaped for the projection
/// GEMM), and the only way to make it smaller is to shrink the active space or
/// truncate the rank -- both of which change the ANSWER, not the blocking. A
/// soft gate whose `None` branch cannot stream is a lie, so this one says what
/// it is: if the pool cannot cover it the job is refused up front, with the
/// occupancy breakdown naming whatever is holding the bytes, rather than
/// walking into the allocator.
fn charge_b_full(
    naux: usize,
    n_rows: usize,
    n_act: usize,
) -> Result<ferric_core::memory::pool::Reservation, FerricError> {
    ferric_core::memory::pool::reserve_global(
        &format!("GW dressed MO tensor b_full ({naux}x{n_rows}x{n_act})"),
        crate::budget::b_full_rows_bytes(naux, n_rows, n_act),
    )
}

impl MoB {
    /// Assemble a `MoB` around an already-built `b_full`, charging its bytes
    /// against the shared pool.
    ///
    /// The `_charge` field is private precisely so that no caller can own a
    /// `b_full` without owning its charge, which means struct-literal
    /// construction is not possible — including in tests, which build
    /// synthetic fixtures through this constructor. It takes the same fields and does the one thing the
    /// literal cannot, so a fixture is charged exactly as a real build is.
    /// That is deliberate, not a convenience: a fixture that skipped the
    /// charge would make the pool tests measure a different object from the
    /// one production uses.
    ///
    /// HARD, for the reason `build_mo_b_from_source` documents at length:
    /// `b_full` has no streamed alternative.
    pub fn from_parts(
        b_full: Array3<f64>,
        v_inv_sqrt: Array2<f64>,
        naux: usize,
        n_act: usize,
        first_act: usize,
        n_occ_act: usize,
        eps_act: Vec<f64>,
    ) -> Result<Self, FerricError> {
        let _charge = charge_b_full(naux, n_act, n_act)?;
        Ok(Self {
            b_full,
            rows: 0..n_act,
            v_inv_sqrt,
            naux,
            n_act,
            first_act,
            n_occ_act,
            eps_act,
            _charge,
        })
    }
}

impl MoB {
    /// Number of rows `b_full` holds.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// The `b_full` (and `m_proj`) row of active MO `m_loc`, or an error
    /// naming it when the build did not keep that row.
    pub fn row_of(&self, m_loc: usize) -> Result<usize, FerricError> {
        if self.rows.contains(&m_loc) {
            Ok(m_loc - self.rows.start)
        } else {
            Err(FerricError::General(format!(
                "GW: active MO {m_loc} is outside the rows {:?} the dressed MO tensor was \
                 built for (the quasiparticle window)",
                self.rows
            )))
        }
    }
}

/// Peak resident bytes of a dressed MO tensor `b_full` of shape
/// (naux, n_act, n_act). Used for the pre-allocation budget guard.
#[cfg(test)]
fn b_full_bytes(naux: usize, n_act: usize) -> usize {
    crate::budget::b_full_bytes(naux, n_act)
}

/// Fail-fast if the requested `b_full` allocation exceeds the memory budget.
/// The MoB peak is a single (naux, n_act, n_act) f64 buffer with the aux-blocked
/// transform (holding eri3_mm + b_flat simultaneously would double it). The AO
/// source is streamed aux-blocked under the same budget, so it is not the peak.
///
/// `memory_budget_bytes` is the caller's explicit ceiling
/// ([`GwConfig::memory_budget_bytes`](crate::GwConfig::memory_budget_bytes)),
/// threaded down rather than `resolve_budget_bytes(None)`. `None` would
/// silently DISCARD a pinned `[memory] budget_gb` and let
/// `resolve_budget` substitute the env / cgroup / RAM-auto-detected value
/// (~0.8× available RAM) instead, so a job pinned to 4 GB would be gated at ~18 GB
/// on a 23 GB box and the pin would do nothing (see also
/// `ferric_rpa::properties::pdep_polarizability_static`).
#[cfg(test)]
fn guard_b_full(
    naux: usize,
    n_act: usize,
    label: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<(), FerricError> {
    guard_b_full_rows(naux, n_act, n_act, label, memory_budget_bytes)
}

fn guard_b_full_rows(
    naux: usize,
    n_rows: usize,
    n_act: usize,
    label: &str,
    memory_budget_bytes: Option<usize>,
) -> Result<(), FerricError> {
    guard_b_full_at(
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
        naux,
        (n_rows, n_act),
        label,
    )
}

fn guard_b_full_at(
    budget: usize,
    naux: usize,
    (n_rows, n_act): (usize, usize),
    label: &str,
) -> Result<(), FerricError> {
    let need = crate::budget::b_full_rows_bytes(naux, n_rows, n_act);
    if need > budget {
        return Err(FerricError::General(format!(
            "{label}: dressed MO tensor b_full ({naux}×{n_rows}×{n_act} f64 = \
             {:.2} GB) exceeds the memory budget ({:.2} GB). Reduce the active \
             space (frozen_core / smaller basis) or raise the budget.",
            need as f64 / 1e9,
            budget as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Build B̃^P_{mn} over the full active-MO square (closed-shell RHF reference).
pub fn build_full_b(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<MoB, FerricError> {
    build_restricted_b(
        GwSystem::new(mol, obs, dfbs, op),
        rhf,
        frozen_core,
        memory_budget_bytes,
        None,
    )
}

/// [`build_full_b`] restricted to the rows `qp_mos` (absolute MO indices, the
/// quasiparticle window): `b_full` is `(naux, qp_mos.len(), n_act)`. Each
/// kept element is the one [`build_full_b`] computes, by the same streamed
/// transform with fewer left-hand orbitals.
///
/// What a Σ driver needs: Σ_x, Σ_c and COHSEX of state `m` read only row `m`
/// of `b_full` (and of the projection `m_proj` built from it), with the sums
/// over `n` along the full second axis. BSE reads every pair and keeps
/// [`build_full_b`].
pub fn build_window_b(
    sys: GwSystem<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: std::ops::Range<usize>,
) -> Result<MoB, FerricError> {
    build_restricted_b(
        sys,
        rhf,
        frozen_core,
        memory_budget_bytes,
        Some(qp_mos),
    )
}

fn build_restricted_b(
    sys: GwSystem<'_>,
    rhf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<MoB, FerricError> {
    let GwSystem { mol, obs, dfbs, op } = sys;
    if !matches!(rhf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b: closed-shell only — use build_full_b_spin for U/RO/UKS".into(),
        ));
    }
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    build_full_b_with_mos(
        obs,
        dfbs,
        op,
        rhf.mos_r(),
        rhf.eps_r(),
        nocc_total,
        frozen_core,
        memory_budget_bytes,
        qp_mos,
    )
}

/// Build per-spin B̃^P_{mn} for an open-shell reference (UHF, ROHF, UKS).
///
/// `is_alpha = true` uses α-MOs + α-eps; `false` uses β. A ROHF/ROKS
/// reference is semi-canonicalized first
/// (`ferric_scf::semicanonical::unrestricted_reference`), as `run_u_pdep_rpa`
/// and `run_u_gw` do, so each spin uses its own `F_σ` orbitals and energies.
///
/// `nocc_σ` is read from the molecule's nelec + 2S:
///   nocc_α = (nelec + 2S) / 2, nocc_β = (nelec − 2S) / 2.
#[allow(clippy::too_many_arguments)]
pub fn build_full_b_spin(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    is_alpha: bool,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<MoB, FerricError> {
    if matches!(scf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b_spin: use build_full_b for Restricted results".into(),
        ));
    }
    let scf_view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let scf: &ScfResult = &scf_view;
    let nelec = mol.nelec();
    let two_s = (mol.multiplicity as i32) - 1;
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;
    // `scf` is UHF-shaped here (a ROHF input was semi-canonicalized above).
    let (mos, eps_slice, nocc) = if is_alpha {
        (scf.mos_a(), scf.eps_a(), nocc_a)
    } else {
        (scf.mos_b(), scf.eps_b(), nocc_b)
    };
    build_full_b_with_mos(
        obs,
        dfbs,
        op,
        mos,
        eps_slice,
        nocc,
        frozen_core,
        memory_budget_bytes,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_full_b_with_mos(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c: &Array2<f64>,
    eps_full: &[f64],
    nocc_total: usize,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<MoB, FerricError> {
    let t = crate::timing::Stage::start("gw:mo_b:metric(V^-1/2)");
    let v2c = threeindex::coulomb_metric_2c(op, dfbs)?;
    let v_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
    t.end();
    // Stream the AO 3-index tensor aux-blocked under the SAME budget the
    // `b_full` guard uses, rather than materializing the dense (naux, nbf, nbf)
    // tensor (~37 GB at dimer/aTZ). The explicit budget is threaded in
    // (`resolve_budget_bytes(None)` would discard it).
    let t = crate::timing::Stage::start("gw:mo_b:ao_source(ERI3)");
    let mut ao_src = ThreeIndexSource::build(
        op,
        obs,
        dfbs,
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
    )?;
    t.end();
    build_mo_b_from_source(
        &mut ao_src,
        &v_inv_sqrt,
        SpinOrbitals {
            c,
            eps_full,
            nocc_total,
        },
        frozen_core,
        memory_budget_bytes,
        qp_mos,
    )
}

/// One spin channel's orbitals: every MO coefficient column `c`, every
/// orbital energy `eps_full`, and the number of occupied MOs `nocc_total`.
#[derive(Clone, Copy)]
struct SpinOrbitals<'a> {
    c: &'a Array2<f64>,
    eps_full: &'a [f64],
    nocc_total: usize,
}

/// Build MoB from an aux-blocked AO source and V^{-1/2}.
///
/// Delegates the streamed-transform-and-dress step to the shared canonical
/// streamer [`ferric_mp2::rimp2::stream_dressed_mo_band`] (promoted from
/// `oo_rimp2.rs::compute_b_full_mo_with`) with `c_left = c_right = c_act` (the
/// full active-MO square this function has always computed) and no output-band
/// restriction. That function's peak footprint is the SAME single dressed
/// `(naux, n_act, n_act)` tensor `guard_b_full` guards (the transient row-chunk
/// MO panel it streams through is `(≤256, n_act²)`, smaller than or comparable
/// to this function's former `(naux, cblk)` column-panel temp at typical
/// scales — in both cases dwarfed by the one big buffer the guard actually
/// accounts for) — so the documented peak-memory bound is unchanged.
fn build_mo_b_from_source(
    ao_src: &mut ThreeIndexSource,
    v_inv_sqrt: &Array2<f64>,
    orbitals: SpinOrbitals<'_>,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<MoB, FerricError> {
    let SpinOrbitals {
        c,
        eps_full,
        nocc_total,
    } = orbitals;
    let nbas = ao_src.nao();
    let nmo = nbas;
    if frozen_core > nocc_total {
        return Err(FerricError::General(
            "build_full_b: frozen_core exceeds occupied count".into(),
        ));
    }
    let n_act = nmo - frozen_core;
    let n_occ_act = nocc_total - frozen_core;
    let naux = v_inv_sqrt.nrows();
    if ao_src.naux() != naux {
        return Err(FerricError::General(format!(
            "build_full_b: AO source naux {} != metric naux {naux}",
            ao_src.naux()
        )));
    }

    // Guard the (single) b_full allocation against the byte budget before we
    // allocate it. The AO source is already budget-bounded (streamed).
    //
    // The ceiling check is kept UNCHANGED and runs first: it is what decides
    // whether the job is admissible at all, and it is the only gate on the
    // unbudgeted path, where the pool below is inert. Deleting it in favour of
    // the pool would RELAX the guard for every caller that does not install a
    // pool -- which today is every caller except the CLI.
    // The kept rows, as active-MO indices (`None`: all of them).
    let rows = match qp_mos {
        None => 0..n_act,
        Some(r) => {
            if r.start < frozen_core {
                return Err(FerricError::General(format!(
                    "qp_mos index {} is in the frozen-core block",
                    r.start
                )));
            }
            if r.end > nmo || r.start > r.end {
                return Err(FerricError::General(format!(
                    "build_window_b: qp_mos {r:?} is not a range of the {nmo} MOs"
                )));
            }
            (r.start - frozen_core)..(r.end - frozen_core)
        }
    };
    let n_rows = rows.len();
    guard_b_full_rows(naux, n_rows, n_act, "build_full_b", memory_budget_bytes)?;

    // Now debit the SHARED ledger, BEFORE the allocation below (brief rule 5:
    // answer "does this fit?" before walking into the allocator, not after).
    // See `charge_b_full` for why it is hard.
    //
    // The AO source's bytes are ALREADY outstanding by the time we get here
    // (`ThreeIndexSource::build` hard-charges the in-core tensor, at
    // three_index_source.rs:616) and that source is live across the
    // `stream_dressed_mo_band` call below -- so `available_bytes()` already
    // reflects the co-residency and must NOT have the AO bytes subtracted from
    // it a second time. `build_full_b_both_spins` makes that concrete: it
    // builds ONE source and streams it twice, so at the beta pass the pool
    // holds the AO source AND alpha's `b_full`, and a gate that re-subtracted
    // `ao_source_bytes` there would refuse a job that fits. That is the
    // orientation difference from the ferric-rpa starvation bug, where the
    // mandatory integrals plane asked AFTER an optional one; here it asks
    // FIRST, so the correct action is to subtract nothing.
    let charge = charge_b_full(naux, n_rows, n_act)?;

    let c_act = c.slice(s![.., frozen_core..nmo]).to_owned();
    // Left-hand orbitals: the kept rows only. Each kept element is the same
    // contraction as in the full square (`c_left` narrower, same streaming).
    let c_rows = c_act.slice(s![.., rows.clone()]).to_owned();

    let t = crate::timing::Stage::start("gw:mo_b:transform+dress");
    let b_flat = with_blas_threads(opt_in_blas_threads(), || {
        ferric_mp2::rimp2::stream_dressed_mo_band(ao_src, v_inv_sqrt, &c_rows, &c_act, None)
    })?;
    t.end();
    let b_full = b_flat
        .into_shape_with_order((naux, n_rows, n_act))
        .map_err(|e| FerricError::General(format!("build_full_b reshape: {e}")))?;

    let eps_act = eps_full[frozen_core..nmo].to_vec();

    Ok(MoB {
        b_full,
        rows,
        v_inv_sqrt: v_inv_sqrt.clone(),
        naux,
        n_act,
        first_act: frozen_core,
        n_occ_act,
        eps_act,
        _charge: charge,
    })
}

/// Build both α and β MoB in one shot, sharing the AO 3-index build and V^{-1/2}.
/// Returns (MoB_α, MoB_β).
pub fn build_full_b_both_spins(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<(MoB, MoB), FerricError> {
    build_b_both_spins(
        GwSystem::new(mol, obs, dfbs, op),
        scf,
        frozen_core,
        memory_budget_bytes,
        None,
    )
}

/// [`build_full_b_both_spins`] restricted to the rows `qp_mos` (absolute MO
/// indices, shared by both spins); see [`build_window_b`].
pub fn build_window_b_both_spins(
    sys: GwSystem<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: std::ops::Range<usize>,
) -> Result<(MoB, MoB), FerricError> {
    build_b_both_spins(
        sys,
        scf,
        frozen_core,
        memory_budget_bytes,
        Some(qp_mos),
    )
}

fn build_b_both_spins(
    sys: GwSystem<'_>,
    scf: &ScfResult,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
    qp_mos: Option<std::ops::Range<usize>>,
) -> Result<(MoB, MoB), FerricError> {
    let GwSystem { mol, obs, dfbs, op } = sys;
    if matches!(scf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "build_full_b_both_spins: not applicable to Restricted results".into(),
        ));
    }
    // ROHF/ROKS -> semi-canonical per-spin orbitals and energies; UHF borrowed.
    let scf_view = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let scf: &ScfResult = &scf_view;
    let nelec = mol.nelec();
    let two_s = (mol.multiplicity as i32) - 1;
    let nocc_a = ((nelec + two_s) / 2) as usize;
    let nocc_b = ((nelec - two_s) / 2) as usize;

    let t = crate::timing::Stage::start("gw:mo_b:metric(V^-1/2)");
    let v2c = threeindex::coulomb_metric_2c(op, dfbs)?;
    let v_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
    t.end();
    // One aux-blocked AO source, streamed twice (α then β) instead of a dense
    // (naux, nbf, nbf) tensor shared across both channels. Each channel's MoB is
    // a single dressed (naux, n_act, n_act) buffer; α and β MoBs still co-reside
    // (the caller holds both), but no separate MO intermediate is co-resident.
    // The AO source stays budget-bounded across both passes.
    let t = crate::timing::Stage::start("gw:mo_b:ao_source(ERI3)");
    let mut ao_src = ThreeIndexSource::build(
        op,
        obs,
        dfbs,
        ferric_core::memory::resolve_budget_bytes(memory_budget_bytes),
    )?;
    t.end();

    let mo_b_a = build_mo_b_from_source(
        &mut ao_src,
        &v_inv_sqrt,
        SpinOrbitals {
            c: scf.mos_a(),
            eps_full: scf.eps_a(),
            nocc_total: nocc_a,
        },
        frozen_core,
        memory_budget_bytes,
        qp_mos.clone(),
    )?;
    let (mos_b, eps_b_slice) = (scf.mos_b(), scf.eps_b());
    let mo_b_b = build_mo_b_from_source(
        &mut ao_src,
        &v_inv_sqrt,
        SpinOrbitals {
            c: mos_b,
            eps_full: eps_b_slice,
            nocc_total: nocc_b,
        },
        frozen_core,
        memory_budget_bytes,
        qp_mos,
    )?;
    Ok((mo_b_a, mo_b_b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;

    // NOTE: the real-env FERRIC_BLAS_THREADS=2 identity test for the wrapped
    // BLAS sites in this file lives in tests/blas_raise_identity.rs, a
    // dedicated integration-test binary: raising the process-global OpenBLAS
    // thread count inside this parallel lib test binary races other
    // BLAS-doing tests in the same process (observed as corrupted GEMM
    // output — OpenBLAS multi-thread mode is not safe against concurrent
    // callers).

    fn water_setup() -> (PreparedBasis, PreparedBasis, Operator) {
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        (obs, dfbs, Operator::coulomb())
    }

    /// The aux-blocked (spilled, multi-block) transform must reproduce the
    /// in-core single-block build up to the reassociation of its aux sum
    /// (bound derived below; the MO transforms agree bitwise). Uses an
    /// explicit tiny budget for the AO source (no env dependence); the MO
    /// coefficient matrix is arbitrary — both paths consume the same C so any
    /// full-rank choice validates equality.
    #[test]
    fn blocked_build_matches_incore() {
        let (obs, dfbs, op) = water_setup();
        let nbas = obs.nbasis();
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v_inv_sqrt = cholesky_inverse_sqrt(&v2c).unwrap();

        // Arbitrary well-conditioned C: identity + small off-diagonal ramp.
        let mut c = Array2::<f64>::eye(nbas);
        for i in 0..nbas {
            for j in 0..nbas {
                c[(i, j)] += 0.01 * ((i + 2 * j) % 7) as f64;
            }
        }
        let eps: Vec<f64> = (0..nbas).map(|k| -1.0 + 0.1 * k as f64).collect();
        let nocc_total = 5;
        let frozen_core = 1; // exercise the active-block slicing too

        // In-core: single aux block.
        let mut src_full = ThreeIndexSource::build(op, &obs, &dfbs, usize::MAX).unwrap();
        assert_eq!(src_full.n_blocks(), 1);
        let full = build_mo_b_from_source(
            &mut src_full,
            &v_inv_sqrt,
            SpinOrbitals {
                c: &c,
                eps_full: &eps,
                nocc_total,
            },
            frozen_core,
            None,
            None,
        )
        .unwrap();

        // Spilled: ~3 aux rows per block.
        let tiny = nbas * nbas * 8 * 3;
        let mut src_tiny = ThreeIndexSource::build(op, &obs, &dfbs, tiny).unwrap();
        assert!(src_tiny.n_blocks() > 1, "expected multi-block spill");
        let blocked = build_mo_b_from_source(
            &mut src_tiny,
            &v_inv_sqrt,
            SpinOrbitals {
                c: &c,
                eps_full: &eps,
                nocc_total,
            },
            frozen_core,
            None,
            None,
        )
        .unwrap();

        assert_eq!(full.b_full.dim(), blocked.b_full.dim());

        // The two builds are the same contraction b[P,mn] = sum_Q
        // V^{-1/2}[P,Q] (Q|mn)_MO, summed in a different order: the in-core
        // source dresses all naux rows in one GEMM (k = naux, at most
        // MO_STREAM_CHUNK per call), the spilled one accumulates (beta = 1)
        // one GEMM per ~3-row aux block. The MO transform of each aux row is
        // the same computation in both (checked bitwise below), so the only
        // difference is floating-point reassociation of a length-naux dot
        // product. Each order is within gamma_n * sum_Q |V[P,Q]| |(Q|mn)| of
        // the exact value (Higham, Accuracy and Stability of Numerical
        // Algorithms, 2nd ed., eq. 3.5: any summation order, FMA or not),
        // with gamma_n = n u / (1 - n u), u = eps / 2, so they differ by at
        // most twice that, element by element. A fixed absolute bar (1e-14
        // here before) is not a property of the algorithm: V^{-1/2} has large
        // entries of both signs, so |b| <= 0.61 is a cancellation of terms
        // whose absolute sum reaches 182. Measured (water/cc-pVDZ-RI, naux =
        // 84, debug build): max |diff| 1.13e-14, at most 1.7% of the bound
        // anywhere. An indexing error (a wrong block offset or row) moves an
        // element by O(|b|), orders of magnitude above the largest bound
        // (2 gamma_84 * 182 = 3.4e-12), so it still fails here.
        let identity = Array2::<f64>::eye(v_inv_sqrt.nrows());
        let undressed = |src: &mut ThreeIndexSource| {
            let c_act = c.slice(s![.., frozen_core..]).to_owned();
            ferric_mp2::rimp2::stream_dressed_mo_band(src, &identity, &c_act, &c_act, None).unwrap()
        };
        // An identity metric dresses exactly (1*x + 0*y + ... rounds to x).
        let mo = undressed(&mut src_full);
        assert_eq!(mo, undressed(&mut src_tiny), "MO transforms differ");
        let bound = v_inv_sqrt.mapv(f64::abs).dot(&mo.mapv(f64::abs));
        let n = v_inv_sqrt.nrows() as f64;
        let u = f64::EPSILON / 2.0;
        let gamma = n * u / (1.0 - n * u);
        // Sanity cap: the bound must stay a tight test. If the fixture ever
        // changed so that the largest tolerance grew past 1e-10 (it is
        // 3.4e-12 here), an O(|b|) indexing error could start to hide in it.
        let max_tol = 2.0 * gamma * bound.iter().fold(0.0_f64, |m, v| m.max(*v));
        assert!(
            max_tol < 1e-10,
            "reassociation bound too loose to test with: {max_tol:e}"
        );
        let (b_full_flat, b_blocked_flat) = (
            full.b_full
                .view()
                .into_shape_with_order(bound.dim())
                .unwrap(),
            blocked
                .b_full
                .view()
                .into_shape_with_order(bound.dim())
                .unwrap(),
        );
        for ((a, b), bnd) in b_full_flat
            .iter()
            .zip(b_blocked_flat.iter())
            .zip(bound.iter())
        {
            let (d, tol) = ((a - b).abs(), 2.0 * gamma * bnd);
            assert!(
                d <= tol,
                "blocked b_full != in-core b_full beyond reassociation: |diff|={d:e} > {tol:e}"
            );
        }
        assert_eq!(full.n_act, blocked.n_act);
        assert_eq!(full.n_occ_act, blocked.n_occ_act);
        assert_eq!(full.eps_act, blocked.eps_act);
    }

    /// The budget guard must reject a b_full that exceeds the byte budget and
    /// pass one that fits, with the GB numbers in the message.
    #[test]
    fn b_full_budget_guard() {
        // 100 aux × 50² act × 8 B = 2 MB.
        let need = b_full_bytes(100, 50);
        assert_eq!(need, 100 * 50 * 50 * 8);
        assert!(guard_b_full_at(need, 100, (50, 50), "test").is_ok());
        let err = guard_b_full_at(need - 1, 100, (50, 50), "test").unwrap_err();
        let msg = format!("{err}");
        // The message says "the memory budget" rather than naming
        // `FERRIC_ERI3_BUDGET_GB`, because the ceiling is not env-only:
        // `guard_b_full` takes the caller's explicit
        // `GwConfig::memory_budget_bytes` and only falls back to the env /
        // cgroup / RAM-auto chain when that is `None`. Naming one env var would
        // be misleading when a config budget sets it.
        assert!(
            msg.contains("memory budget") && msg.contains("100×50×50"),
            "unexpected guard message: {msg}"
        );
    }

    /// `guard_b_full` must honour the caller's explicit ceiling.
    ///
    /// It resolved `resolve_budget_bytes(None)` unconditionally, which
    /// DISCARDS `GwConfig::memory_budget_bytes` and substitutes the env /
    /// cgroup / RAM-auto-detected value (~0.8× available RAM). A run pinned to
    /// 4 GB was therefore gated at ~18 GB on a 23 GB box and the pin did
    /// nothing. Same defect and same fix as
    /// `ferric_rpa::properties::pdep_polarizability_static`.
    ///
    /// naux = 100, n_act = 50 → 100·50·50·8 = 2 MB. Under a 1 kB explicit
    /// ceiling it must fail; under a 1 GB ceiling it must pass. Both directions
    /// are asserted, because a guard that always fails is as broken as one that
    /// always passes.
    #[test]
    fn guard_b_full_honours_the_caller_budget_rather_than_discarding_it() {
        let err = guard_b_full(100, 50, "test", Some(1_000))
            .expect_err(
                "an explicit 1 kB ceiling was ignored — the budget is not reaching \
                         the guard",
            )
            .to_string();
        assert!(err.contains("b_full"), "must name the tensor: {err}");
        assert!(err.contains("100×50×50"), "must name the shape: {err}");
        assert!(
            guard_b_full(100, 50, "test", Some(1_000_000_000)).is_ok(),
            "an ample 1 GB budget must not refuse a 2 MB tensor — an over-estimating \
             guard is also a bug"
        );
    }
}
