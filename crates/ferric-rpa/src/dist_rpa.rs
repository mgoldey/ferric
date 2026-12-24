//! The closed-shell dRPA energy over MPI ranks, `B(P|ia)` distributed.
//!
//! [`run_pdep_rpa_energy_mpi`](crate::dist_rpa::run_pdep_rpa_energy_mpi) is [`crate::run_pdep_rpa_energy`] for a multi-rank
//! world. The route depends on the configuration and the number of ranks only,
//! and rank 0 prints it:
//!
//! | ranks | request | route |
//! |---|---|---|
//! | 1 | any | [`crate::run_pdep_rpa_energy`], the same bits as without MPI |
//! | 2 or more | energy only, nothing truncated | the ring of [`crate::ring_response`] |
//! | 2 or more | eigenpotentials, `W(iω)`, truncation, diagnostics | `crate::mpi_rpa` (copies `B` to every rank) |
//!
//! # Building the rows
//!
//! Each rank computes its own rows of the dressed `B = F (Q|ia)` with no
//! message, from the stream of all `(Q|μν)`
//! ([`ferric_mp2::rimp2::stream_dressed_mo_band`]). One producer serves the
//! three storage tiers, so they give the same bits. The price is that the AO
//! integrals and the half transform are repeated on every rank, as they were
//! before. The transform is about `2 naux nao² nocc` operations against
//! `n_quad naux² nocc nvir` for the response all ranks share, a ratio near
//! `2 nao / (n_quad naux)`: about 1/50 at 48 points and `naux = 2 nao`, so it
//! limits the useful number of ranks to some tens. (RI-MP2 distributes the
//! fill with one transpose, but its rows cannot be recomputed on one rank.)
//!
//! The reference and the metric factor are rank 0's, bit for bit.

use crate::config::PdepRpaConfig;
use crate::energy_route::{aux_route_result, static_route_required};
use crate::ring_response::{
    ring_log_det_summands, Finish, LocalRows, RingChannel, RingPlan, RingShape, RingWidths,
};
use crate::sternheimer::build_scale_factors;
use crate::PdepRpaResult;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_mp2::metric_factor::{signed_split, MetricFactor};
use ferric_mp2::mpi_rimp2::{on_rank_pool, share_reference};
use ferric_mp2::rimp2::{mo_stream_scratch_bytes, stream_dressed_mo_band};
use ferric_scf::ScfResult;
use ferric_tensors::dist::{Comm, Driver};
use ferric_tensors::store::{decide_all, Tier};
use ndarray::{s, Array2, ArrayViewMut2};
use std::cell::RefCell;

/// The vote (and fault-injection site) on every rank's stored rows.
pub const BUILD_VOTE: &str = "distributed dRPA: the B(P|ia) rows";
/// The vote (and fault-injection site) on every rank's memory plan.
pub const PLAN_VOTE: &str = "distributed dRPA: the memory plan";

/// How the ring ran on this rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingRun {
    /// The auxiliary rows `[p0, p1)` this rank stored (for a signed factor,
    /// rows of the stacked factor).
    pub aux_rows: (usize, usize),
    /// Where they were.
    pub tier: Tier,
    /// The widths, the same on every rank.
    pub widths: RingWidths,
    /// The memory budget in bytes each rank planned with, the same on every rank.
    pub budget_bytes: usize,
    /// Payload bytes this rank sent to other ranks (rows and tiles; not the
    /// sums that share the metric factor and the summands).
    pub bytes_sent: u64,
    /// This rank's planned peak memory in bytes, less the AO integral source.
    pub planned_peak_bytes: usize,
}

/// Result of [`run_pdep_rpa_energy_mpi`]: the energy, the same on every rank,
/// and this rank's share of the work.
#[derive(Debug, Clone)]
#[must_use]
pub struct DistRpaEnergy {
    /// The energy with its quadrature, as [`crate::run_pdep_rpa_energy`] returns it.
    pub result: PdepRpaResult,
    /// `None` when the energy did not come from the ring.
    pub ring: Option<RingRun>,
}

/// What [`ring_drpa_energy`] plans with: `naux` auxiliary functions, `nov`
/// active pairs and `parts` metric factors (2 for the signed terf, else 1).
pub fn drpa_ring_shape(naux: usize, nov: usize, n_freq: usize, parts: usize) -> RingShape {
    RingShape {
        rows: parts * naux,
        novs: vec![nov],
        n_freq,
        // The factors, and the metric with its working copy on rank 0.
        resident: (parts + 2) * naux * naux,
        producer: mo_stream_scratch_bytes(naux, nov) / 8,
    }
}

/// One operator's dressed rows: `F` and the source of its `(Q|μν)`.
struct OperatorRows {
    /// First row in the stacked factor.
    first: usize,
    factor: Array2<f64>,
    src: RefCell<ThreeIndexSource>,
}

/// Fill rows `[p0, p0 + out.nrows())` of the stacked `B`.
fn dressed_rows(
    parts: &[OperatorRows],
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    p0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let p1 = p0 + out.nrows();
    for part in parts {
        let lo = p0.max(part.first);
        let hi = p1.min(part.first + part.factor.nrows());
        if lo < hi {
            let band = Some((lo - part.first, hi - part.first));
            let mut src = part.src.borrow_mut();
            let rows = stream_dressed_mo_band(&mut src, &part.factor, c_occ, c_vir, band)?;
            out.slice_mut(s![lo - p0..hi - p0, ..]).assign(&rows);
        }
    }
    Ok(())
}

/// The metric factors of `ops`, computed on rank 0 and shared. Collective.
fn shared_factors(
    driver: &Driver<'_>,
    ops: &[Operator],
    dfbs: &PreparedBasis,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let naux = dfbs.nbasis();
    let mut out = Vec::with_capacity(ops.len());
    for &op in ops {
        let mut flat = vec![0.0; naux * naux];
        let mut local = Ok(());
        if driver.rank() == 0 {
            local = MetricFactor::for_operator(op, dfbs)
                .and_then(MetricFactor::into_matrix)
                .and_then(|f| {
                    if f.dim() != (naux, naux) {
                        return Err(FerricError::General(format!(
                            "distributed dRPA: a metric factor of shape {:?} for {naux} \
                             auxiliary functions",
                            f.dim()
                        )));
                    }
                    flat.iter_mut().zip(f.iter()).for_each(|(x, &v)| *x = v);
                    Ok(())
                });
        }
        driver.from_root(local, &mut flat, "distributed dRPA: the metric factor")?;
        let f = Array2::from_shape_vec((naux, naux), flat)
            .map_err(|e| FerricError::General(format!("metric factor: {e}")))?;
        out.push(f);
    }
    Ok(out)
}

/// The exact (untruncated) dRPA energy of `op` over the ranks of `comm`, whose
/// ranks all pass the same system, `rhf` and configuration.
/// `budget_bytes` is this rank's own budget; the smallest one counts.
/// Collective, from the one thread that drives `comm`. The signed factor of
/// terf is supported.
///
/// [`run_pdep_rpa_energy_mpi`] checks the configuration, shares the reference
/// and sizes the thread pool first.
pub fn ring_drpa_energy(
    comm: &dyn Comm,
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
    budget_bytes: usize,
) -> Result<DistRpaEnergy, FerricError> {
    // The caller may be the serial body of an installed rank pool.
    let driver = Driver::enter_installed(comm)?;
    let (me, size) = (driver.rank(), driver.size());
    // The same verdict on every rank: shared input only.
    let fc = config.frozen_core;
    let spaces = rhf.orbital_spaces(mol, fc)?;
    let space = spaces.closed_shell()?;
    let (nocc, nvir) = (space.nocc, space.nvir);
    let e = rhf.eps_r();
    let eps_occ = space.active_occupied().energies(e);
    let eps_vir = space.virtuals().energies(e);
    let homo = eps_occ.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lumo = eps_vir.iter().copied().fold(f64::INFINITY, f64::min);
    let gap = lumo - homo;
    if !gap.is_finite() || gap <= 0.0 {
        return Err(FerricError::General(format!(
            "distributed dRPA: no positive gap between {nocc} active occupied and {nvir} \
             virtual orbitals ({gap:.3e} Eh)"
        )));
    }
    let (c_occ, c_vir) = space.active_blocks(rhf.mos_r())?;
    let (naux, nov) = (dfbs.nbasis(), nocc * nvir);
    let (ops, finish) = match signed_split(op) {
        Some((pos, neg)) => (vec![pos, neg], Finish::Signed { n_pos: naux }),
        None => (vec![op], Finish::Dielectric),
    };
    let grid = crate::quadrature::build_quadrature(&config.quadrature, &[(eps_occ, eps_vir)])?;
    let (freqs, weights) = (&grid.freqs, &grid.weights);

    // One plan on every rank, from the smallest budget.
    let budgets = driver.all_values(
        Ok(budget_bytes.min(1 << 52) as f64),
        "distributed dRPA: the memory budgets",
    )?;
    let budget = budgets.into_iter().fold(f64::INFINITY, f64::min) as usize;
    let shape = drpa_ring_shape(naux, nov, freqs.len(), ops.len());
    let ring_plan = RingPlan::decide(&shape, size, budget)?;
    let mut memory = ring_plan.memory_plan(me);
    let placed = decide_all(&mut memory, &ring_plan.wants(me)).and_then(|r| {
        let charge =
            ferric_core::memory::pool::reserve_global(memory.label(), memory.peak_bytes())?;
        Ok((r[0], charge))
    });
    let (residency, _charge) = voted(&driver, placed, PLAN_VOTE)?;
    if me == 0 {
        let w = ring_plan.widths();
        let sent: Vec<String> = (0..size)
            .map(|r| format!("{:.3}", ring_plan.bytes_sent(r) as f64 / 1e9))
            .collect();
        eprintln!(
            "[ferric] dRPA over {size} ranks: B(P|ia) distributed by auxiliary rows ({} rows a \
             panel, {} of {} frequencies per ring); GB sent by each rank: {}",
            w.panel_rows,
            w.freq_batch,
            freqs.len(),
            sent.join(" ")
        );
        if ring_plan.cuts_blocks() {
            ferric_core::memory::choices::record_narrowed(
                "distributed dRPA auxiliary panel",
                format!("{} rows", w.panel_rows),
                ferric_core::memory::resolve_budget(Some(budget)),
                format!(
                    "one block of its products is {} rows",
                    ferric_tensors::grid::AUX_BLOCK
                ),
            );
        }
        if ring_plan.narrow_panels() {
            let passes = match residency.tier {
                Tier::Recompute => format!(
                    "; rank 0 passes over the AO integrals about {} times",
                    ring_plan.panel_loads(0)
                ),
                Tier::Memory | Tier::Disk => String::new(),
            };
            eprintln!(
                "warning: dRPA over {size} ranks: the memory budget leaves panels of {} rows \
                 only, which is slow{passes}; raise [memory] budget_gb or use more nodes",
                w.panel_rows
            );
        }
    }

    let t = crate::timing::Stage::start("pdep:b_ov_rows(ERI3+metric+MOtransform)");
    let factors = shared_factors(&driver, &ops, dfbs)?;
    let ao_budget = (budget.saturating_sub(memory.peak_bytes()) / ops.len()).max(1);
    let parts = ops
        .iter()
        .zip(factors)
        .enumerate()
        .map(|(k, (&op, factor))| {
            let share = ferric_mp2::mo_factors::ao_source_budget(ao_budget, naux, obs.nbasis())?;
            Ok(OperatorRows {
                first: k * naux,
                factor,
                src: RefCell::new(ThreeIndexSource::build(op, obs, dfbs, share)?),
            })
        })
        .collect::<Result<Vec<_>, FerricError>>();
    let parts = voted(&driver, parts, "distributed dRPA: the AO integrals")?;
    let fill =
        |p0: usize, out: ArrayViewMut2<'_, f64>| dressed_rows(&parts, (&c_occ, &c_vir), p0, out);
    let rows = LocalRows::build(ring_plan.layout(nov), me, residency, &fill);
    let rows = voted(&driver, rows, BUILD_VOTE)?;
    t.end();

    let t = crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet, ring)");
    let tier = rows.tier();
    let scales = freqs
        .iter()
        .map(|&w| build_scale_factors(eps_occ, eps_vir, w))
        .collect();
    let channels = [RingChannel { rows, scales }];
    let summands = ring_log_det_summands(&driver, &ring_plan, &channels, finish)?;
    t.end();
    let e_rpa = crate::energy::rpa_correlation_energy_from_summands(weights, &summands);
    Ok(DistRpaEnergy {
        result: aux_route_result(shape.rows, e_rpa, grid, None),
        ring: Some(RingRun {
            aux_rows: ring_plan.rows(me),
            tier,
            widths: ring_plan.widths(),
            budget_bytes: budget,
            bytes_sent: driver.bytes_sent(),
            planned_peak_bytes: memory.peak_bytes(),
        }),
    })
}

/// `local` when every rank's is `Ok`, else an error on every rank.
fn voted<T>(
    driver: &Driver<'_>,
    local: Result<T, FerricError>,
    what: &str,
) -> Result<T, FerricError> {
    let (value, vote) = match local {
        Ok(v) => (Some(v), Ok(())),
        Err(e) => (None, Err(e)),
    };
    driver.agree(vote, what)?;
    value.ok_or_else(|| FerricError::General(format!("{what}: no value after the vote")))
}

/// Closed-shell dRPA energy on every rank of `ctx` (see the module docs for the
/// routes). Collective: every rank calls it with the same arguments, outside
/// any rayon region. `rhf` is replaced by rank 0's.
///
/// `config.memory_budget_bytes` is per rank, as everywhere; an unset budget is
/// this rank's share of its node's memory (`ferric_core::memory`, "Under MPI").
pub fn run_pdep_rpa_energy_mpi(
    ctx: &ParallelContext,
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<DistRpaEnergy, FerricError> {
    if !matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        return Err(FerricError::General(
            "run_pdep_rpa_energy_mpi: needs a closed-shell restricted reference; the open-shell \
             dRPA is not distributed"
                .into(),
        ));
    }
    let replicated = |result| DistRpaEnergy { result, ring: None };
    if !ctx.reduces() {
        return crate::run_pdep_rpa_energy(mol, obs, dfbs, op, rhf, config).map(replicated);
    }
    let reason = if config.run_diagnostics {
        Some("run_diagnostics reads the dense B(P|ia)")
    } else {
        static_route_required(config)
    };
    let rhf = share_reference(ctx, rhf);
    if let Some(reason) = reason {
        if ctx.is_root() {
            eprintln!(
                "[ferric] dRPA over {} ranks: B(P|ia) is copied to every rank and only the \
                 frequencies are shared ({reason})",
                ctx.size
            );
        }
        let run = || replicated_energy(ctx, (mol, obs, dfbs), op, &rhf, config);
        return on_rank_pool(ctx, run)?.map(replicated);
    }
    let budget = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    on_rank_pool(ctx, || {
        ring_drpa_energy(ctx, (mol, obs, dfbs), op, &rhf, config, budget)
    })?
}

/// The routes that need `B` on every rank.
#[cfg(feature = "mpi")]
fn replicated_energy(
    ctx: &ParallelContext,
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    crate::mpi_rpa::run_pdep_rpa_mpi(ctx, mol, obs, dfbs, op, rhf, config)
}

/// Without this crate's `mpi` feature: the whole calculation on every rank.
#[cfg(not(feature = "mpi"))]
fn replicated_energy(
    _ctx: &ParallelContext,
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    op: Operator,
    rhf: &ScfResult,
    config: &PdepRpaConfig,
) -> Result<PdepRpaResult, FerricError> {
    crate::run_pdep_rpa_energy(mol, obs, dfbs, op, rhf, config)
}
