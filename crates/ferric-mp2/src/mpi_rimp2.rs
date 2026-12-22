//! MPI-distributed closed-shell RI-MP2 energy.
//!
//! [`run_mpi_ri_mp2`](crate::mpi_rimp2::run_mpi_ri_mp2) distributes every expensive stage of
//! [`crate::rimp2::ri_mp2_spin_components`] across the ranks of a
//! [`ParallelContext`](ferric_core::parallel::ParallelContext), each computed by exactly one rank, and calls the same
//! kernels the serial path does on the rank's share:
//!
//! | stage | serial kernel | partition |
//! |---|---|---|
//! | raw `(P|μν)` fill | `ThreeIndexSource::build_band` | contiguous AUX SHELLS, balanced on function count ([`aux_shell_bands`](crate::mpi_rimp2::aux_shell_bands)) |
//! | MO transform `c_occᵀ (P|μν) c_vir` | `rimp2::mo_transform_rows` | the same aux rows |
//! | transpose to occupied ownership | one ragged all-to-all | rank `r` receives `(P|ia)` for all `P` and its occupied columns |
//! | dressing `B = L⁻¹ (P|ia)` | `mo_factors::dress_mo_rows` | owned occupied columns ([`occupied_owners`](crate::mpi_rimp2::occupied_owners)), widened to the 128-column blocks of `par_gemm_into` |
//! | tail exchange | one ragged all-to-all, or (over budget) a ring of `size − 1` shifts | rank `r` receives the dressed columns `j ≥ i0_r` it does not own: all at once, or rank `r + k`'s block at step `k` |
//! | pair energies `B_iᵀ B_{j≥i}` | `rimp2::pair_partials_from_blocks`, or `rimp2::pair_energy_of_block` per ring block | owned occupied `i` |
//! | energy | `rimp2::sum_pair_partials` | per-`i` partials all-reduced (each has one nonzero owner) and summed in `i` order |
//!
//! ## Why this partition (numbers: `scripts/prototypes/mpi_rimp2_fill_proto.py`)
//!
//! `B = naux·nocc·nvir·8` bytes (101 MB at C12H26/cc-pVDZ: nocc 49, nvir 249,
//! naux 1036; 1 GB at nocc 100, nvir 500, naux 2500). Every candidate does the
//! serial FLOPs once in total; they differ in bytes moved and memory held.
//!
//! - **Aux-band B, per-`i` all-reduce of `g_i` (the previous code).** Ships
//!   `o²v²·8` bytes to EVERY rank (1.19 GB per rank at C12, 20 GB at the large
//!   shape) and replicated the whole AO fill on every rank.
//! - **Aux-band B, partial `g_ij` reduced to the pair owner.** Still
//!   `O(o²v²)`: 0.3-0.5 GB per rank at C12 (2-6 ranks), 5-8 GB at the large
//!   shape. The quadratic step needs the full-P `(ia|jb)`, so whichever rank
//!   squares it must receive everyone's partial.
//! - **Occupied ownership, ship `B` columns (chosen).** The transpose moves
//!   `(1 − 1/size)·B` once and the tail exchange the columns `j ≥ i0_r` a rank
//!   does not own: 0.12 / 0.20 / 0.42 GB IN TOTAL at 2 / 3 / 6 ranks for C12,
//!   1.2 / 2.0 / 4.2 GB at the large shape — 6-30x less than the alternatives.
//!   Cost: the rank owning `i = 0` holds the whole dressed `B` (twice, with
//!   the receive buffer) for its pair GEMMs. When that would pass a rank's
//!   share of the budget, the tail travels as a
//!   RING of owned blocks instead (same traffic, same bits): a rank holds its
//!   own block plus one in-flight block. It is not the default because the
//!   ring's steps are lockstep, so a step waits for the rank with the most
//!   pairs in it: at C12 / cc-pVDZ the stage went 1.6-1.8 → 2.0-3.4 s at
//!   2-6 ranks, while the process peak (the SCF's, ~1.5-1.8 GB a rank)
//!   did not move.
//!
//! Occupied ownership is a contiguous `i` range balanced on the per-`i` cost
//! `(nocc − i) + naux/(2·nvir)`: the pair GEMM of `i` is `2·naux·nvir²·(nocc − i)`
//! FLOPs and its share of the triangular dressing `naux²·nvir`.
//!
//! ## Exactness
//!
//! At one rank (`ctx.reduces()` false) this IS [`crate::rimp2::ri_mp2_energy_fitted`] (the bits of [`crate::rimp2::ri_mp2_spin_components`] in memory),
//! bit for bit. Across ranks every value is computed by the same kernel with
//! the same shapes: an MO row does not depend on its neighbours, the dressing
//! sees the serial k-chunks (`MO_STREAM_CHUNK` edges from 0, which are the
//! serial edges whenever the serial AO source is a single in-core block) and
//! the serial 128-column GEMM blocks, each `g_i` is the serial
//! `(nvir, naux)·(naux, (nocc−i)·nvir)` product split by columns into the
//! ring blocks, every per-`i` partial adds its pairs in ascending `j`, and
//! the total is summed in the serial `i` order. The energy is therefore
//! bit-identical to the serial one when OpenBLAS's result for a column does
//! not depend on the leading dimension or the column count of the operand
//! (its packing copies the panels and its K loop does not depend on N, so it
//! should not); the tests bound the difference at 1e-11 Eh and print the
//! bits. Above one rank the stage runs on the rank pool
//! ([`on_rank_pool`](crate::mpi_rimp2::on_rank_pool)), and whether the metric
//! factor runs on a pool worker or not moves its last bits, so a serial
//! reference is comparable bit for bit only when taken there too.
//!
//! The reference orbitals and the metric factor are BROADCAST from rank 0
//! ([`share_reference`](crate::mpi_rimp2::share_reference), [`ParallelContext::broadcast_from_root`](ferric_core::parallel::ParallelContext::broadcast_from_root)) so every
//! rank transforms with identical bits: a rank whose degenerate occupied
//! orbitals were rotated differently would otherwise mix two bases.
//!
//! ## Collectives
//!
//! Every collective runs from a serial point of this function, in the same
//! order on every rank, never inside a rayon worker. A rank that fails a local
//! step (an allocation refusal, a metric that is not positive definite) votes
//! before the next collective, so every rank returns the error instead of the
//! others blocking in an exchange.

use crate::rimp2::{
    active_mo_blocks, eri3_budget_bytes, metric_inverse_sqrt, mo_stream_budget,
    mo_stream_chunk_for, mo_transform_rows, pair_energy_of_block, pair_partials_from_blocks,
    ri_mp2_energy_fitted, rotated_three_index_basis, sum_pair_partials, RiFit, RiMp2Config,
    MO_STREAM_CHUNK,
};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex::coulomb_metric_2c;
use ferric_scf::ScfResult;
use ndarray::{s, Array2};

/// Refuse [`RiMp2Config`] knobs the MPI path does not implement.
///
/// `run_mpi_ri_mp2` builds the dressed `B^P_{ia}` band from the physical
/// operator's own metric, squares `(ia|jb)` with the plain MP2 denominator and
/// builds the 3-index tensor densely. A set `kappa`, `metric_op` or
/// `eri3_screen_thresh` would therefore be dropped without a word, so each is a
/// hard error rather than a silently different energy.
pub(crate) fn refuse_unsupported_mpi_config(
    config: &crate::rimp2::RiMp2Config,
) -> Result<(), ferric_core::FerricError> {
    let unsupported = unsupported_mpi_knobs(config);
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(ferric_core::FerricError::General(format!(
            "run_mpi_ri_mp2 does not implement: {}; run the serial RI-MP2 path or leave \
             these at their defaults (None)",
            unsupported.join(", ")
        )))
    }
}

fn unsupported_mpi_knobs(config: &RiMp2Config) -> Vec<&'static str> {
    let mut unsupported: Vec<&str> = Vec::new();
    if config.kappa.is_some() {
        unsupported.push("kappa (kappa-regularized MP2)");
    }
    if config.metric_op.is_some() {
        unsupported.push("metric_op (decoupled fitting metric)");
    }
    if config.eri3_screen_thresh.is_some() {
        unsupported.push("eri3_screen_thresh (3-index screening)");
    }
    unsupported
}

/// Whether [`run_mpi_ri_mp2`] implements `config` (the CLI's dispatch test:
/// a config it refuses runs the serial path on every rank instead).
pub fn mpi_ri_mp2_supports(config: &RiMp2Config) -> bool {
    unsupported_mpi_knobs(config).is_empty()
}

#[cfg(test)]
mod refuse_tests {
    use super::refuse_unsupported_mpi_config;
    use crate::rimp2::RiMp2Config;
    use ferric_integrals::operator::Operator;

    #[test]
    fn mpi_ri_mp2_refuses_knobs_it_would_ignore() {
        assert!(refuse_unsupported_mpi_config(&RiMp2Config::default()).is_ok());
        let kappa = RiMp2Config {
            kappa: Some(1.1),
            ..Default::default()
        };
        assert!(refuse_unsupported_mpi_config(&kappa).is_err());
        let metric = RiMp2Config {
            metric_op: Some(Operator::erfc(0.4)),
            ..Default::default()
        };
        assert!(refuse_unsupported_mpi_config(&metric).is_err());
        let screen = RiMp2Config {
            eri3_screen_thresh: Some(1e-10),
            ..Default::default()
        };
        assert!(refuse_unsupported_mpi_config(&screen).is_err());
    }
}

/// Result of [`run_mpi_ri_mp2`]. The energies are the same on every rank;
/// the ownership fields are this rank's share.
#[derive(Debug, Clone)]
#[must_use]
pub struct MpiMp2Result {
    /// MP2 correlation energy (e_os + e_ss).
    pub mp2_corr: f64,
    /// Opposite-spin correlation energy.
    pub e_os: f64,
    /// Same-spin correlation energy.
    pub e_ss: f64,
    /// Reference energy plus `mp2_corr`.
    pub total_energy: f64,
    /// Precision provenance of the energy kernel (as [`crate::rimp2::RiMp2Result`]).
    pub precision: ferric_core::gpu::provenance::PrecisionRecord,
    /// Whether the stage ran distributed (`false`: one rank, the serial path).
    pub distributed: bool,
    /// Aux shells `[s0, s1)` whose `(P|μν)` this rank filled and transformed.
    pub aux_shells: (usize, usize),
    /// The aux functions `[p0, p1)` of those shells.
    pub aux_rows: (usize, usize),
    /// Active occupied indices `[i0, i1)` whose pair energies this rank owns.
    pub occ_rows: (usize, usize),
}

/// Contiguous split of `weights` into `size` runs of near-equal summed weight:
/// returns `size + 1` cut points `0 = c_0 <= c_1 <= ... <= c_size = len`, run
/// `r` being `c_r..c_{r+1}` (possibly empty when there are fewer items than
/// ranks). Cut `r` is the first index whose prefix sum reaches `r/size` of the
/// total, so a run's excess over the ideal share is at most one item.
///
/// Weights summing to zero (no work anywhere) split on item count instead.
///
/// A pure function of `(weights, size)`: every rank computes the same cuts.
pub fn contiguous_cost_split(weights: &[f64], size: usize) -> Vec<usize> {
    let size = size.max(1);
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    if n > 0 && (total.is_nan() || total <= 0.0) {
        return contiguous_cost_split(&vec![1.0; n], size);
    }
    let mut cuts = Vec::with_capacity(size + 1);
    cuts.push(0);
    let mut prefix = 0.0;
    let mut k = 0;
    for r in 1..size {
        let target = total * r as f64 / size as f64;
        while k < n && prefix + 0.5 * weights[k] < target {
            prefix += weights[k];
            k += 1;
        }
        cuts.push(k);
    }
    cuts.push(n);
    cuts
}

/// Aux-shell ownership of the fill: `size` contiguous shell runs balanced on
/// function count, as `(shells [s0, s1), functions [p0, p1))` per rank. Shell
/// aligned, so no aux shell is evaluated by two ranks.
pub fn aux_shell_bands(dfbs: &PreparedBasis, size: usize) -> Vec<((usize, usize), (usize, usize))> {
    let dims = dfbs.shell_dims();
    let offs = dfbs.shell_offsets();
    let weights: Vec<f64> = dims.iter().map(|&d| d as f64).collect();
    let cuts = contiguous_cost_split(&weights, size);
    let start = |s: usize| {
        if s < offs.len() {
            offs[s]
        } else {
            dfbs.nbasis()
        }
    };
    cuts.windows(2)
        .map(|w| ((w[0], w[1]), (start(w[0]), start(w[1]))))
        .collect()
}

/// Occupied ownership of the dressing and the pair stage: `size` contiguous
/// ranges of active occupied indices balanced on `(nocc − i) + naux/(2·nvir)`
/// (see the module doc).
pub fn occupied_owners(nocc: usize, nvir: usize, naux: usize, size: usize) -> Vec<(usize, usize)> {
    let dress = naux as f64 / (2.0 * nvir.max(1) as f64);
    let weights: Vec<f64> = (0..nocc).map(|i| (nocc - i) as f64 + dress).collect();
    contiguous_cost_split(&weights, size)
        .windows(2)
        .map(|w| (w[0], w[1]))
        .collect()
}

/// The `B` columns a rank dresses for the occupied range `own`: its own
/// columns `[lo·nvir, hi·nvir)` widened outward to multiples of `block`
/// (capped at `width`), so the dressing GEMM's column blocks are the serial
/// ones. Empty for an empty range.
fn dressing_columns(
    own: (usize, usize),
    nvir: usize,
    width: usize,
    block: usize,
) -> (usize, usize) {
    if own.0 == own.1 {
        return (0, 0);
    }
    let c0 = own.0 * nvir / block * block;
    let c1 = (own.1 * nvir).div_ceil(block) * block;
    (c0, c1.min(width))
}

/// Return `res` on every rank only if every rank succeeded: a rank that
/// failed votes, and the others return an error naming it, so no rank enters
/// the next collective alone.
fn agree<T>(
    ctx: &ParallelContext,
    step: &str,
    res: Result<T, FerricError>,
) -> Result<T, FerricError> {
    agree_as(ctx, "distributed RI-MP2", step, res)
}

/// [`agree`] for another stage: the stage-tagged vote of
/// [`ferric_core::rank_agree::agree_ok`] on the stage "`{who}`: `{step}`",
/// whose error on the ranks that did not fail names it. Collective; a
/// mis-paired vote (two ranks at different stages) panics on every rank.
pub(crate) fn agree_as<T>(
    ctx: &ParallelContext,
    who: &str,
    step: &str,
    res: Result<T, FerricError>,
) -> Result<T, FerricError> {
    ferric_core::rank_agree::agree_ok(ctx, res, &format!("{who}: {step}"))
}

/// Run `f` on a rayon pool sized for this rank. When the current pool is
/// already no wider than [`ParallelContext::rayon_threads`] (a process-level
/// per-rank pool, or a caller's deliberately narrower one) `f` runs on it
/// directly; only a wider pool is replaced by one of
/// [`ParallelContext::rayon_threads`] threads (as
/// [`ParallelContext::with_rank_pool`] builds it), so a rank never
/// oversubscribes and a sized pool is never sized twice.
///
/// Collective: `f` is collective, so the pool is set up first (built or
/// reused) and every rank votes on it before any rank runs `f`. A rank whose
/// pool failed to build returns that error and its peers return an error
/// naming it, instead of waiting in `f`'s first reduction. Every rank must
/// therefore call this at the same point.
///
/// Where `f` runs moves the last bits of RI-MP2: the metric factor
/// ([`crate::rimp2::cholesky_inverse_sqrt`]) runs LAPACK at
/// [`opt_in_blas_threads`](ferric_core::blas_threads::opt_in_blas_threads),
/// which is 1 on a rayon worker (inside the rank pool) and the pool width (or
/// `FERRIC_BLAS_THREADS`) on a thread outside any pool. A caller comparing
/// [`run_mpi_ri_mp2`] bit for bit with the serial path runs the serial
/// reference through this function too, so both sides factor the metric on
/// the same BLAS width.
pub fn on_rank_pool<F, R>(ctx: &ParallelContext, f: F) -> Result<R, FerricError>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let pool = if FAIL_RANK_POOL.load(std::sync::atomic::Ordering::Relaxed) {
        Err(FerricError::Libint(
            "rank-aware rayon pool build failed: injected".into(),
        ))
    } else if rayon::current_num_threads() <= ctx.rayon_threads() {
        Ok(None)
    } else {
        rayon::ThreadPoolBuilder::new()
            .num_threads(ctx.rayon_threads())
            .build()
            .map(Some)
            .map_err(|e| FerricError::Libint(format!("rank-aware rayon pool build failed: {e}")))
    };
    Ok(match agree(ctx, "the rank pool", pool)? {
        Some(pool) => ferric_core::exec::in_pool(&pool, f),
        None => f(),
    })
}

// See `fail_rank_pool`.
static FAIL_RANK_POOL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only: this process's rank pool fails to build (as when rayon cannot
/// spawn its threads), whether or not the stage would have built one.
#[doc(hidden)]
pub fn fail_rank_pool(on: bool) {
    FAIL_RANK_POOL.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A copy of `rhf` whose orbitals, orbital energies, densities, Fock matrices
/// and energy are rank 0's on every rank, bit for bit
/// ([`ParallelContext::broadcast_from_root`]); a plain clone without a
/// multi-rank world.
///
/// The one reference hand-off of the distributed correlated stages (this
/// module's RI-MP2 and the integral-direct local MP2): ranks that each
/// solved, or each received, the SCF can still differ in the last bits of a
/// diagonalisation, and a degenerate occupied pair rotated differently on two
/// ranks would make their transformed blocks inconsistent.
pub fn share_reference(ctx: &ParallelContext, rhf: &ScfResult) -> ScfResult {
    let mut out = rhf.clone();
    if !ctx.reduces() {
        return out;
    }
    let bcast_mat = |m: &mut Array2<f64>| {
        let mut flat: Vec<f64> = m.iter().copied().collect();
        ctx.broadcast_from_root(&mut flat);
        for (v, x) in m.iter_mut().zip(flat) {
            *v = x;
        }
    };
    let mut scalars = [out.energy, if out.converged { 1.0 } else { 0.0 }];
    ctx.broadcast_from_root(&mut scalars);
    out.energy = scalars[0];
    out.converged = scalars[1] != 0.0;
    bcast_mat(&mut out.mos_alpha);
    ctx.broadcast_from_root(&mut out.eps_alpha);
    bcast_mat(&mut out.density_total);
    bcast_mat(&mut out.density_alpha);
    bcast_mat(&mut out.fock_alpha);
    if let Some(m) = out.mos_beta.as_mut() {
        bcast_mat(m);
    }
    if let Some(e) = out.eps_beta.as_mut() {
        ctx.broadcast_from_root(e);
    }
    if let Some(m) = out.density_beta.as_mut() {
        bcast_mat(m);
    }
    if let Some(m) = out.fock_beta.as_mut() {
        bcast_mat(m);
    }
    out
}

/// Closed-shell RI-MP2 correlation energy with the 3-index fill, MO
/// transform, dressing and pair energies distributed over the ranks of `ctx`
/// (see the module doc for the partition and its exactness). Collective:
/// every rank of the world calls it with the same arguments. One rank (or no
/// MPI world) runs the serial RI-MP2 energy ([`ri_mp2_energy_fitted`]: the aux-major bits in memory, and the occupied-panel tiers below the budget).
pub fn run_mpi_ri_mp2(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<MpiMp2Result, FerricError> {
    refuse_unsupported_mpi_config(config)?;
    let probe = ferric_core::gpu::provenance::PrecisionProbe::start();
    // `reference` is the one the correlation was computed from (the shared
    // copy under a reducing world), so its energy is the total's.
    let serial_result = |sc: crate::rimp2::SpinComponents,
                         reference: &ScfResult|
     -> Result<MpiMp2Result, FerricError> {
        let nocc = crate::rimp2::active_occ(mol.nelec() as usize / 2, config.frozen_core)?;
        Ok(MpiMp2Result {
            mp2_corr: sc.e_total,
            e_os: sc.e_os,
            e_ss: sc.e_ss,
            total_energy: reference.energy + sc.e_total,
            precision: ferric_core::gpu::provenance::PrecisionRecord::default(),
            distributed: false,
            aux_shells: (0, dfbs.nshells()),
            aux_rows: (0, dfbs.nbasis()),
            occ_rows: (0, nocc),
        })
    };
    let mut res = if ctx.reduces() {
        let rhf = share_reference(ctx, rhf);
        // `Serial`: some rank's panels do not fit its share but the serial
        // stage fits the budget, so every rank runs the serial stage (the
        // replicated pre-distribution behaviour) under the AGREED budget,
        // which fixes its chunking: the same bits on every rank.
        on_rank_pool(ctx, || {
            match distributed(ctx, mol, obs, dfbs, op, &rhf, config)? {
                Route::Distributed(r) => Ok(r),
                Route::Serial(budget) => {
                    let config = &RiMp2Config {
                        memory_budget_bytes: Some(budget),
                        ..config.clone()
                    };
                    let sc =
                        ri_mp2_energy_fitted(mol, obs, dfbs, op, &rhf, config, &RiFit::Coulomb)?;
                    serial_result(sc, &rhf)
                }
            }
        })??
    } else {
        let sc = ri_mp2_energy_fitted(mol, obs, dfbs, op, rhf, config, &RiFit::Coulomb)?;
        serial_result(sc, rhf)?
    };
    res.precision = probe.finish(ferric_core::gpu::provenance::RIMP2_KERNELS);
    Ok(res)
}

/// Memory figures of the distributed stage for this world (collective):
/// `(smallest, serial)` where `smallest` is the smallest memory budget at
/// which every rank's MO-side panels fit its node share (below it the stage
/// falls back to the replicated serial one) and `serial` is what the serial
/// stage's own budget check asks for (below it the stage is refused). Both
/// in bytes, for one worker per rank: neither reads the thread count.
#[doc(hidden)]
pub fn mpi_ri_mp2_memory_figures(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    config: &RiMp2Config,
) -> Result<(usize, usize), FerricError> {
    let nbas = obs.nbasis();
    let nocc_total = mol.nelec() as usize / 2;
    let nocc = crate::rimp2::active_occ(nocc_total, config.frozen_core)?;
    let shape = (dfbs.nbasis(), nocc, nbas - nocc_total);
    let mine = world_peaks(dfbs, shape, ctx.size)[ctx.rank];
    let serial = crate::rimp2::mo_side_need(shape.0, shape.1, shape.2, false).0;
    let local = ferric_core::parallel::local_ranks_per_node().max(1);
    let (full, _) = ctx.all_reduce_extremes(mine.full as f64);
    let (ring, _) = ctx.all_reduce_extremes(mine.ring as f64);
    let (serial, _) = ctx.all_reduce_extremes(serial as f64);
    let smallest = (full.min(ring) as usize).saturating_mul(local);
    Ok((smallest, serial as usize))
}

// See `distributed_runs`.
static DISTRIBUTED_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many distributed RI-MP2 stages this process completed: a caller
/// several layers up (the CLI) can tell that the stage ran distributed
/// rather than through the serial path on every rank.
#[doc(hidden)]
pub fn distributed_runs() -> usize {
    DISTRIBUTED_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

// See `force_tail_ring`.
static FORCE_TAIL_RING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Make every later distributed RI-MP2 in this process take the ring tail
/// whatever the budget says (tests: the ring must give the all-to-all
/// path's bits). Every rank must set the same value.
#[doc(hidden)]
pub fn force_tail_ring(on: bool) {
    FORCE_TAIL_RING.store(on, std::sync::atomic::Ordering::Relaxed);
}

// See `override_rank_budget`.
static RANK_BUDGET_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test-only: resolve THIS process's memory budget to `bytes` in the
/// distributed stage (`None`: the configured one), as an automatic budget on
/// a node with less memory would. It may differ by rank.
#[doc(hidden)]
pub fn override_rank_budget(bytes: Option<usize>) {
    RANK_BUDGET_OVERRIDE.store(bytes.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// Copy the `[c0, c1)` columns of `m` into a row-major flat buffer.
fn columns_flat(m: &Array2<f64>, (c0, c1): (usize, usize), out: &mut Vec<f64>) {
    for row in m.rows() {
        out.extend(row.slice(s![c0..c1]).iter());
    }
}

/// What a narrowed pair loop reports.
const PAIR_WIDTH: &str = "distributed RI-MP2 pair-energy g workers";

/// The pair energies of one rank's owned occupied range, accumulated one
/// ring block at a time.
struct RingPairs<'a> {
    own: (usize, usize),
    nvir: usize,
    eps: &'a [f64],
    first_occ: usize,
    nocc_total: usize,
    /// Pair blocks live at once.
    width: WorkerWidth,
}

impl RingPairs<'_> {
    /// Add the pairs `(i, j)`, `i` owned, `j ∈ from` with `j >= i`, to the
    /// per-`i` partials. `mine` is the owned dressed block `B[P, (i, a)]`,
    /// `blk` the owner of `from`'s block. Each `g = B_iᵀ B_blk` is the
    /// serial `g_i` restricted to `from`'s columns, and each pair adds in
    /// ascending `j`, so a ring that hands the blocks over in ascending
    /// order sums every partial exactly as
    /// [`pair_partials_from_blocks`](crate::rimp2::pair_partials_from_blocks)
    /// does.
    fn add(
        &self,
        mine: ndarray::ArrayView2<f64>,
        blk: ndarray::ArrayView2<f64>,
        from: (usize, usize),
        partials: &mut [(f64, f64)],
    ) {
        let nvir = self.nvir;
        let eps_vir = &self.eps[self.nocc_total..self.nocc_total + nvir];
        let tiles: Vec<_> = partials.iter_mut().enumerate().collect();
        self.width.for_each_tile(PAIR_WIDTH, tiles, |(k, acc)| {
            let i = self.own.0 + k;
            let j0 = from.0.max(i);
            if j0 >= from.1 {
                return;
            }
            let b_i = mine.slice(s![.., k * nvir..(k + 1) * nvir]);
            let b_j = blk.slice(s![.., (j0 - from.0) * nvir..]);
            let g = b_i.t().dot(&b_j);
            for j in j0..from.1 {
                let fac = if i == j { 1.0 } else { 2.0 };
                let c = (j - j0) * nvir;
                let (e_os, e_ss) = pair_energy_of_block(
                    &g.slice(s![.., c..c + nvir]),
                    self.eps[self.first_occ + i] + self.eps[self.first_occ + j],
                    eps_vir,
                    None,
                );
                acc.0 += fac * e_os;
                acc.1 += fac * e_ss;
            }
        });
    }
}

/// The `j ≥ i` tail stage of [`distributed`]: everything both tail paths
/// read, so each is a method instead of a long argument list.
struct Tail<'a> {
    ctx: &'a ParallelContext,
    owners: &'a [(usize, usize)],
    naux: usize,
    nvir: usize,
    /// This rank's owned columns inside its dressing columns.
    my_cols: (usize, usize),
    pairs: RingPairs<'a>,
}

impl Tail<'_> {
    /// One all-to-all: rank `r` receives the owned columns of every `s > r`
    /// and squares its whole tail at once.
    fn full(
        &self,
        b_loc: Array2<f64>,
        acc: &mut PhaseAccumulator,
        dims: (usize, usize, usize, usize),
    ) -> Result<Vec<(f64, f64)>, FerricError> {
        let (ctx, naux, nvir, my_cols) = (self.ctx, self.naux, self.nvir, self.my_cols);
        let (rank, own, nocc) = (ctx.rank, self.pairs.own, dims.0);
        let tok = acc.begin("tail exchange");
        let mut send = Vec::new();
        let counts: Vec<usize> = self
            .owners
            .iter()
            .enumerate()
            .map(|(r, &o)| {
                if r < rank && o.0 < o.1 && own.0 < own.1 {
                    columns_flat(&b_loc, my_cols, &mut send);
                    naux * (my_cols.1 - my_cols.0)
                } else {
                    0
                }
            })
            .collect();
        let (recv, offsets) = ctx.all_to_all_v(&send, &counts)?;
        drop(send);
        let tail_w = (nocc - own.0) * nvir;
        let mut tail: Array2<f64> =
            ferric_core::memory::zeros_huge_paged((naux, if own.0 < own.1 { tail_w } else { 0 }));
        if own.0 < own.1 {
            let n_own = my_cols.1 - my_cols.0;
            tail.slice_mut(s![.., 0..n_own])
                .assign(&b_loc.slice(s![.., my_cols.0..my_cols.1]));
            for (s_rank, &o) in self.owners.iter().enumerate().skip(rank + 1) {
                let cols = (o.1 - o.0) * nvir;
                let piece = &recv[offsets[s_rank]..offsets[s_rank + 1]];
                if piece.len() != naux * cols {
                    return Err(FerricError::General(format!(
                        "distributed RI-MP2: rank {s_rank} sent {} tail values, expected {}",
                        piece.len(),
                        naux * cols
                    )));
                }
                if cols > 0 {
                    let c0 = (o.0 - own.0) * nvir;
                    let blk = ndarray::ArrayView2::from_shape((naux, cols), piece).expect("shape");
                    tail.slice_mut(s![.., c0..c0 + cols]).assign(&blk);
                }
            }
        }
        drop(recv);
        drop(b_loc);
        acc.stop(tok);

        let tok = acc.begin("pair energies");
        let partials = pair_partials_from_blocks(
            |i| {
                let off = (i - own.0) * nvir;
                let b_i = tail.slice(s![.., off..off + nvir]);
                let b_tail = tail.slice(s![.., off..]);
                b_i.t().dot(&b_tail)
            },
            self.pairs.eps,
            dims,
            None,
            own.0..own.1,
            self.pairs.width,
        );
        acc.stop(tok);
        Ok(partials)
    }

    /// The ring: step `k` sends this rank's owned block to rank − k and
    /// receives rank + k's, so a rank holds its own block plus ONE in-flight
    /// block, and the blocks arrive in ascending `j`: each per-`i` partial
    /// adds its pairs in the serial `j` order ([`RingPairs::add`]).
    fn ring(&self, b_loc: Array2<f64>) -> Result<Vec<(f64, f64)>, FerricError> {
        let (ctx, naux, nvir, my_cols) = (self.ctx, self.naux, self.nvir, self.my_cols);
        let (rank, size, own) = (ctx.rank, ctx.size, self.pairs.own);
        let n_own = my_cols.1 - my_cols.0;
        let mut mine = Vec::with_capacity(naux * n_own);
        columns_flat(&b_loc, my_cols, &mut mine);
        drop(b_loc);
        let mine = Array2::from_shape_vec((naux, n_own), mine).expect("shape");
        let mut partials = vec![(0.0_f64, 0.0_f64); own.1 - own.0];
        self.pairs.add(mine.view(), mine.view(), own, &mut partials);
        // A short block is recorded, not returned: the other ranks are still
        // in the ring, and [`distributed`] votes on the result after it.
        let mut bad = None;
        for k in 1..size {
            let counts: Vec<usize> = (0..size)
                .map(|r| if r + k == rank { naux * n_own } else { 0 })
                .collect();
            let send: &[f64] = if rank >= k {
                mine.as_slice().expect("standard layout")
            } else {
                &[]
            };
            let (recv, _) = ctx.all_to_all_v(send, &counts)?;
            let Some(&from) = self.owners.get(rank + k) else {
                continue;
            };
            let cols = (from.1 - from.0) * nvir;
            if recv.len() != naux * cols {
                bad.get_or_insert(FerricError::General(format!(
                    "distributed RI-MP2: rank {} sent {} tail values, expected {}",
                    rank + k,
                    recv.len(),
                    naux * cols
                )));
                continue;
            }
            let blk = ndarray::ArrayView2::from_shape((naux, cols), &recv).expect("shape");
            self.pairs.add(mine.view(), blk, from, &mut partials);
        }
        bad.map_or(Ok(partials), Err)
    }
}

/// One rank's MO-side panels at their co-resident peaks (bytes), for each
/// tail path: every stage of [`distributed`] from the MO-transformed band to
/// the pair energies, with the exchange buffers live beside it. The AO band
/// is not here: its source keeps it under the band budget or spills it, as
/// the serial path's does. Panels are sized with
/// [`mo_side_alloc_bytes`](crate::rimp2::mo_side_alloc_bytes) and ONE pair
/// worker's `g` is counted, as in the serial `check_mo_side_alloc`: the peaks
/// pick the route (all-to-all, ring, serial), the routes differ in the last
/// bits, so no core count may enter. The pair loop then runs as many workers as
/// fit ([`PanelPeaks::pair_width`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PanelPeaks {
    /// With the one-shot all-to-all tail.
    full: usize,
    /// With the ring tail.
    ring: usize,
    /// The panels live during the pair energies and one worker's `g`, with the
    /// all-to-all tail and with the ring.
    pairs: [(usize, usize); 2],
}

impl PanelPeaks {
    /// The pair-loop width a share of `budget` bytes holds on the chosen tail.
    /// A schedule: every occupied orbital's partial is its own.
    fn pair_width(&self, ring: bool, budget: usize) -> WorkerWidth {
        let (resident, per_worker) = self.pairs[usize::from(ring)];
        WorkerWidth::beside(per_worker, resident, budget)
    }
}

/// Rank `rank`'s [`PanelPeaks`] (pure: shapes and ownership only).
fn panel_peaks(
    (naux, nocc, nvir): (usize, usize, usize),
    rows: usize,
    (dcols, owners): (&[(usize, usize)], &[(usize, usize)]),
    rank: usize,
) -> PanelPeaks {
    // `r x c` doubles.
    let p = |r: usize, c: usize| crate::rimp2::mo_side_alloc_bytes(r, 1, c, false);
    let width = nocc * nvir;
    let sent: usize = dcols.iter().map(|c| c.1 - c.0).sum();
    let w = dcols[rank].1 - dcols[rank].0;
    let own = owners[rank];
    let n = (own.1 - own.0) * nvir;
    let tail = if own.0 < own.1 {
        (nocc - own.0) * nvir
    } else {
        0
    };
    let common = [
        p(rows, width) + p(rows, sent), // the MO band beside the transpose's send buffer
        p(rows, sent) + p(naux, w),     // the transpose's send and receive buffers
        2 * p(naux, w),                 // receive + raw, then raw + dressed
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let lower = if own.0 < own.1 {
        owners[..rank].iter().filter(|o| o.0 < o.1).count()
    } else {
        0
    };
    let recv = p(naux, tail - n.min(tail));
    let block = owners[rank + 1..]
        .iter()
        .map(|o| (o.1 - o.0) * nvir)
        .max()
        .unwrap_or(0);
    let pairs = [
        (p(naux, tail), p(nvir, tail)),
        (p(naux, n) + p(naux, block), p(nvir, n.max(block))),
    ];
    let full = [
        p(naux, w) + lower * p(naux, n) + recv, // dressed + tail send + tail receive
        p(naux, w) + recv + p(naux, tail),      // ... + the assembled tail
        pairs[0].0 + pairs[0].1,                // tail + one worker's g
    ]
    .into_iter()
    .fold(common, usize::max);
    let ring = [
        p(naux, w) + p(naux, n), // dressed + the owned copy
        pairs[1].0 + pairs[1].1,
    ]
    .into_iter()
    .fold(common, usize::max);
    PanelPeaks { full, ring, pairs }
}

/// Every rank's [`PanelPeaks`] in a world of `size` ranks (the partition of
/// [`distributed`]).
fn world_peaks(
    dfbs: &PreparedBasis,
    (naux, nocc, nvir): (usize, usize, usize),
    size: usize,
) -> Vec<PanelPeaks> {
    let bands = aux_shell_bands(dfbs, size);
    let owners = occupied_owners(nocc, nvir, naux, size);
    let dcols = dressing_columns_all(&owners, nvir, nocc * nvir);
    (0..size)
        .map(|r| {
            let rows = bands[r].1 .1 - bands[r].1 .0;
            panel_peaks((naux, nocc, nvir), rows, (&dcols, &owners), r)
        })
        .collect()
}

/// [`dressing_columns`] of every owner, on the dressing GEMM's column blocks.
fn dressing_columns_all(
    owners: &[(usize, usize)],
    nvir: usize,
    width: usize,
) -> Vec<(usize, usize)> {
    let col_block = ferric_core::linalg::PAR_GEMM_COL_BLOCK;
    owners
        .iter()
        .map(|&o| dressing_columns(o, nvir, width, col_block))
        .collect()
}

/// The budget every rank plans with: the SMALLEST rank's resolved budget
/// (an automatic one is a fraction of each node's memory), so every rank makes
/// the same route decision.
/// Collective.
fn agreed_budget(ctx: &ParallelContext, config: &RiMp2Config) -> usize {
    let mine = match RANK_BUDGET_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => eri3_budget_bytes(config.memory_budget_bytes),
        b => b,
    };
    let (_, lo) = ctx.all_reduce_extremes(mine.min(1 << 52) as f64);
    lo as usize
}

/// What [`distributed`] did.
enum Route {
    /// The stage ran distributed.
    Distributed(MpiMp2Result),
    /// Every rank agreed to run the serial stage instead, at this (agreed)
    /// budget.
    Serial(usize),
}

/// The distributed stage, or [`Route::Serial`] when every rank agreed to run
/// the serial stage instead (some rank's panels are over its share of the
/// budget, the serial stage's are not). Nothing is allocated before that
/// decision. The serial stage's own refusal is returned on every rank.
fn distributed(
    ctx: &ParallelContext,
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    config: &RiMp2Config,
) -> Result<Route, FerricError> {
    let (rank, size) = (ctx.rank, ctx.size);
    let eps = rhf.eps_r();
    let (dims, c_occ, c_vir) = active_mo_blocks(mol, obs, rhf, config.frozen_core)?;
    let (nocc, nvir, _, _) = dims;
    let naux = dfbs.nbasis();
    let width = nocc * nvir;

    // The numeric budget fixes the dressing k-chunk, as on the serial path,
    // and is agreed for the same reason; the AO band and the MO panels are
    // budgeted per node-local rank (every rank of the node holds its own).
    let budget_bytes = agreed_budget(ctx, config);
    let stream = mo_stream_budget(config.memory_budget_bytes, naux, width);
    let (_, stream) = ctx.all_reduce_extremes(stream.min(1 << 52) as f64);
    let band_budget = budget_bytes / ferric_core::parallel::local_ranks_per_node().max(1);
    let bands = aux_shell_bands(dfbs, size);
    let (aux_shells, aux_rows) = bands[rank];
    let owners = occupied_owners(nocc, nvir, naux, size);
    let own = owners[rank];
    let dcols = dressing_columns_all(&owners, nvir, width);

    // The panels' plan, agreed before any of them exists. The ring runs when
    // some rank's full tail would pass its share (or a test forces it).
    let peaks = panel_peaks(
        (naux, nocc, nvir),
        aux_rows.1 - aux_rows.0,
        (&dcols, &owners),
        rank,
    );
    let forced = FORCE_TAIL_RING.load(std::sync::atomic::Ordering::Relaxed);
    let ring = !ctx.all_true(
        !forced && peaks.full <= band_budget,
        "RI-MP2: the full-band fit",
    );
    let need = if ring { peaks.ring } else { peaks.full };
    let (most, _) = ctx.all_reduce_extremes(need as f64);
    if !ctx.all_true(need <= band_budget, "RI-MP2: the ring fit") {
        // The serial stage's own check, with the largest need of any rank, so
        // every rank returns the same verdict (and message).
        let (serial, workers) = crate::rimp2::mo_side_need(naux, nocc, nvir, false);
        let (serial, _) = ctx.all_reduce_extremes(serial as f64);
        let (workers, _) = ctx.all_reduce_extremes(workers as f64);
        let serial = serial as usize;
        crate::rimp2::check_mo_side_need(
            "RI-MP2",
            (naux, nocc, nvir),
            (serial, workers as usize),
            budget_bytes,
        )?;
        if ctx.is_root() {
            eprintln!(
                "distributed RI-MP2: a rank's MO-side panels need {} bytes, over its share of \
                 {band_budget} bytes; the serial stage needs {} bytes of the {budget_bytes}-byte \
                 budget, so every rank runs the serial stage (replicated, as before \
                 distribution)",
                most as usize, serial
            );
        }
        return Ok(Route::Serial(budget_bytes));
    }
    let mut acc = PhaseAccumulator::new().report_on_drop("RI-MP2 energy (MPI)");

    // Metric factor: every rank factors, all agree it worked, rank 0's bits win.
    let tok = acc.begin("metric V^-1/2");
    let linv = coulomb_metric_2c(op, dfbs).and_then(|v| metric_inverse_sqrt(&v, op));
    let mut linv = agree(ctx, "the metric factor", linv)?;
    if let Some(flat) = linv.as_slice_mut() {
        ctx.broadcast_from_root(flat);
    } else {
        let mut std = linv.as_standard_layout().into_owned();
        ctx.broadcast_from_root(std.as_slice_mut().expect("standard layout"));
        linv = std;
    }
    acc.stop(tok);

    // Fill and MO-transform this rank's aux shells, on the rotated basis the
    // serial path uses for a generally contracted set.
    let fill = (|| -> Result<Array2<f64>, FerricError> {
        let rotated = rotated_three_index_basis(obs, config.gc_rotation, &[&c_occ, &c_vir])?;
        let rotated_prep;
        let (obs_r, c_occ_r, c_vir_r) = match rotated {
            Some((prep, mut cs)) => {
                let cv = cs.pop().expect("two coefficient blocks");
                let co = cs.pop().expect("two coefficient blocks");
                rotated_prep = prep;
                (&rotated_prep, co, cv)
            }
            None => (obs, c_occ.clone(), c_vir.clone()),
        };
        let rows = aux_rows.1 - aux_rows.0;
        let mut mo_band = Array2::<f64>::zeros((rows, width));
        if rows == 0 {
            return Ok(mo_band);
        }
        let tok = acc.begin("3c AO (P|mn)");
        let mut src =
            ThreeIndexSource::build_band(op, obs_r, dfbs, band_budget, aux_rows.0, aux_rows.1)?;
        acc.stop(tok);
        let tok = acc.begin("MO transform (own aux rows)");
        src.for_each_block(|blk| {
            let qb = blk.data.shape()[0];
            let mut q0 = 0;
            while q0 < qb {
                let q1 = (q0 + MO_STREAM_CHUNK).min(qb);
                let mo = mo_transform_rows(blk.data.slice(s![q0..q1, .., ..]), &c_occ_r, &c_vir_r);
                let r0 = blk.p0 - aux_rows.0 + q0;
                mo_band.slice_mut(s![r0..r0 + (q1 - q0), ..]).assign(&mo);
                q0 = q1;
            }
            Ok(())
        })?;
        acc.stop(tok);
        Ok(mo_band)
    })();
    let mo_band = agree(ctx, "the 3-index fill", fill)?;

    // Transpose: rank s gets my rows of its dressing columns.
    let tok = acc.begin("transpose (P|ia)");
    let mut send =
        Vec::with_capacity(mo_band.nrows() * dcols.iter().map(|c| c.1 - c.0).sum::<usize>());
    let counts: Vec<usize> = dcols
        .iter()
        .map(|&c| {
            columns_flat(&mo_band, c, &mut send);
            mo_band.nrows() * (c.1 - c.0)
        })
        .collect();
    drop(mo_band);
    let (recv, offsets) = ctx.all_to_all_v(&send, &counts)?;
    drop(send);
    let wloc = dcols[rank].1 - dcols[rank].0;
    let mut raw: Array2<f64> = ferric_core::memory::zeros_huge_paged((naux, wloc));
    let mut placed = Ok(());
    for (r, &(_, (p0, p1))) in bands.iter().enumerate() {
        let piece = &recv[offsets[r]..offsets[r + 1]];
        if piece.len() != (p1 - p0) * wloc {
            placed = Err(FerricError::General(format!(
                "distributed RI-MP2: rank {r} sent {} values, expected {}",
                piece.len(),
                (p1 - p0) * wloc
            )));
            break;
        }
        if wloc > 0 {
            let blk = ndarray::ArrayView2::from_shape((p1 - p0, wloc), piece).expect("shape");
            raw.slice_mut(s![p0..p1, ..]).assign(&blk);
        }
    }
    drop(recv);
    agree(ctx, "the transpose", placed)?;
    acc.stop(tok);

    // Dress the owned columns with the serial k-chunks.
    let tok = acc.begin("dress B[P,ia]");
    let chunk = mo_stream_chunk_for(width, stream as usize);
    let b_loc: Array2<f64> = if wloc > 0 {
        crate::mo_factors::dress_mo_rows(&linv, raw.view(), chunk)
    } else {
        ferric_core::memory::zeros_huge_paged((naux, wloc))
    };
    drop(raw);
    acc.stop(tok);

    // The j >= i tail: rank r needs the owned columns of every s >= r. One
    // all-to-all hands every rank its whole tail (fastest; the rank owning
    // i = 0 then holds all of B, twice while the receive buffer lives); the
    // ring holds one owned block plus one in-flight block instead (`ring`,
    // agreed with the panel plan above). A rank that owns no occupied has no
    // owned columns (and joins both with zero counts).
    let my_cols = if own.0 < own.1 {
        (own.0 * nvir - dcols[rank].0, own.1 * nvir - dcols[rank].0)
    } else {
        (0, 0)
    };
    let tail = Tail {
        ctx,
        owners: &owners,
        naux,
        nvir,
        my_cols,
        pairs: RingPairs {
            own,
            nvir,
            eps,
            first_occ: dims.2,
            nocc_total: dims.3,
            width: peaks.pair_width(ring, band_budget),
        },
    };
    let partials = if ring {
        let tok = acc.begin("tail ring + pair energies");
        let p = tail.ring(b_loc);
        acc.stop(tok);
        p
    } else {
        tail.full(b_loc, &mut acc, dims)
    };
    let partials = agree(ctx, "the tail exchange", partials)?;

    // Each per-i partial has one owner and zeros elsewhere: the all-reduce
    // returns it unchanged, and the i-ordered sum is the serial one.
    let mut flat = vec![0.0_f64; 2 * nocc];
    for (k, &(eo, es)) in partials.iter().enumerate() {
        flat[2 * (own.0 + k)] = eo;
        flat[2 * (own.0 + k) + 1] = es;
    }
    ctx.all_reduce_sum(&mut flat);
    let all: Vec<(f64, f64)> = flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0], p[1]))
        .collect();
    let sc = sum_pair_partials(&all);
    DISTRIBUTED_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Route::Distributed(MpiMp2Result {
        mp2_corr: sc.e_total,
        e_os: sc.e_os,
        e_ss: sc.e_ss,
        total_energy: rhf.energy + sc.e_total,
        precision: ferric_core::gpu::provenance::PrecisionRecord::default(),
        distributed: true,
        aux_shells,
        aux_rows,
        occ_rows: own,
    }))
}

#[cfg(test)]
mod partition_tests {
    use super::{
        contiguous_cost_split, dressing_columns, dressing_columns_all, occupied_owners,
        panel_peaks, world_peaks, RingPairs, WorkerWidth,
    };

    #[test]
    fn cost_split_is_a_contiguous_cover_for_any_size() {
        let w: Vec<f64> = (0..37).map(|i| 1.0 + (i % 5) as f64).collect();
        for size in 1..=40 {
            let c = contiguous_cost_split(&w, size);
            assert_eq!(c.len(), size + 1);
            assert_eq!((c[0], c[size]), (0, w.len()));
            assert!(c.windows(2).all(|p| p[0] <= p[1]), "cuts must not decrease");
        }
    }

    #[test]
    fn cost_split_of_no_work_splits_on_count() {
        assert_eq!(contiguous_cost_split(&[0.0; 6], 3), vec![0, 2, 4, 6]);
        assert_eq!(contiguous_cost_split(&[], 3), vec![0, 0, 0, 0]);
    }

    #[test]
    fn cost_split_balances_within_one_item() {
        let w: Vec<f64> = (0..49).map(|i| (49 - i) as f64 + 2.08).collect();
        let total: f64 = w.iter().sum();
        let wmax = w.iter().cloned().fold(0.0, f64::max);
        for size in [2, 3, 6] {
            let c = contiguous_cost_split(&w, size);
            for r in 0..size {
                let run: f64 = w[c[r]..c[r + 1]].iter().sum();
                assert!(
                    (run - total / size as f64).abs() <= wmax,
                    "size {size} run {r}: {run} vs ideal {}",
                    total / size as f64
                );
            }
        }
    }

    #[test]
    fn occupied_owners_cover_every_index_once() {
        for size in [1, 2, 3, 6, 60] {
            let own = occupied_owners(49, 249, 1036, size);
            let mut seen = [0; 49];
            for &(lo, hi) in &own {
                for s in &mut seen[lo..hi] {
                    *s += 1;
                }
            }
            assert!(seen.iter().all(|&s| s == 1), "size {size}");
        }
    }

    /// The review's shape: naux 2500, nocc 100, nvir 500 on two ranks under a
    /// 256 MiB budget. Rank 0's raw and dressed panels alone are over it, so
    /// no tail path fits and the plan must say so before any panel exists
    /// (the old check looked at the full tail only, after the panels).
    #[test]
    fn panel_peaks_see_the_raw_and_dressed_panels() {
        let (naux, nocc, nvir) = (2500, 100, 500);
        let owners = occupied_owners(nocc, nvir, naux, 2);
        let dcols = dressing_columns_all(&owners, nvir, nocc * nvir);
        let w0 = dcols[0].1 - dcols[0].0;
        let p0 = panel_peaks((naux, nocc, nvir), 1250, (&dcols, &owners), 0);
        let budget = 256usize << 20;
        assert!(
            2 * 8 * naux * w0 > budget,
            "raw + dressed: {}",
            16 * naux * w0
        );
        assert!(p0.full >= 2 * 8 * naux * w0 && p0.ring >= 2 * 8 * naux * w0);
        assert!(p0.full > budget && p0.ring > budget);
        // The full tail holds all of B on rank 0 (the old ring trigger).
        assert!(p0.full >= 2 * 8 * naux * nocc * nvir);
    }

    /// An empty owner (fewer occupieds than ranks) holds no panels beyond its
    /// share of the transpose.
    #[test]
    fn panel_peaks_of_an_empty_owner() {
        let (naux, nocc, nvir) = (84, 1, 9);
        let owners = occupied_owners(nocc, nvir, naux, 3);
        assert_eq!(owners[2], (1, 1));
        let dcols = dressing_columns_all(&owners, nvir, nocc * nvir);
        let p = panel_peaks((naux, nocc, nvir), 28, (&dcols, &owners), 2);
        let transpose = 8 * 28 * (nocc * nvir + dcols.iter().map(|c| c.1 - c.0).sum::<usize>());
        assert_eq!((p.full, p.ring), (transpose, transpose));
    }

    /// Not a check: prints the smallest budget at which C12H26 / cc-pVDZ
    /// (cc-pVDZ-RI, all electrons) runs distributed at 2 and at 6 ranks on one
    /// node, and the serial stage's own requirement.
    #[test]
    #[ignore = "prints memory figures"]
    fn c12_distributed_budget_figures() {
        let mol = ferric_core::mol::Molecule::load_xyz(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_12.xyz"
        ))
        .unwrap();
        let bs = |n: &str| {
            ferric_integrals::basis_bridge::PreparedBasis::new(
                &mol,
                &ferric_core::basis::bundled(n).unwrap(),
            )
            .unwrap()
        };
        let (obs, dfbs) = (bs("cc-pvdz"), bs("cc-pvdz-ri"));
        let nocc = mol.nelec() as usize / 2;
        let shape = (dfbs.nbasis(), nocc, obs.nbasis() - nocc);
        for ranks in [2, 6] {
            let peaks = world_peaks(&dfbs, shape, ranks);
            let full = peaks.iter().map(|p| p.full).max().unwrap();
            let ring = peaks.iter().map(|p| p.ring).max().unwrap();
            let serial = crate::rimp2::mo_side_need(shape.0, shape.1, shape.2, false).0;
            eprintln!(
                "C12H26/cc-pVDZ (naux, nocc, nvir) {shape:?} at {ranks} ranks: distributed \
                 from a budget of {:.1} MB (all-to-all tail {:.1} MB, ring {:.1} MB: the \
                 largest rank's peak x {ranks} ranks on the node); the serial stage's check \
                 {:.1} MB",
                (full.min(ring) * ranks) as f64 / 1e6,
                (full * ranks) as f64 / 1e6,
                (ring * ranks) as f64 / 1e6,
                serial as f64 / 1e6
            );
        }
    }

    /// The stage is the driver of its rank pool, so the einsum GEMMs in it may
    /// use that pool. FAILS with a plain `install`: they then run on one thread.
    #[test]
    fn the_rank_pool_is_entered_as_its_driver() {
        let ctx = ferric_core::parallel::ParallelContext::default();
        // Wider than the rank's share, so the stage builds its own pool.
        let wider = rayon::ThreadPoolBuilder::new()
            .num_threads(ctx.rayon_threads() + 1)
            .build()
            .unwrap();
        let on_driver = ferric_core::exec::on_driver;
        assert!(!wider.install(on_driver));
        assert!(wider.install(|| super::on_rank_pool(&ctx, on_driver).unwrap()));
    }

    /// Catches: the tail route decided by the worker count (the peaks charged
    /// one `g` per thread, so a share that ran the all-to-all at one thread ran
    /// the ring, or the serial stage, at 64), and a pair width that overruns the
    /// share or drops below one worker.
    #[test]
    fn the_tail_route_and_the_pair_width_come_from_the_share() {
        let (naux, nocc, nvir) = (300, 12, 40);
        let owners = occupied_owners(nocc, nvir, naux, 2);
        let dcols = dressing_columns_all(&owners, nvir, nocc * nvir);
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| panel_peaks((naux, nocc, nvir), 150, (&dcols, &owners), 0))
        };
        let peaks = on(1);
        for threads in [4, 64] {
            assert_eq!(on(threads), peaks, "{threads} threads");
        }
        for (ring, need) in [(false, peaks.full), (true, peaks.ring)] {
            let (resident, g) = peaks.pairs[usize::from(ring)];
            assert!(g > 0 && resident + g <= need);
            for budget in [need, resident + 5 * g + g / 2] {
                let w = peaks.pair_width(ring, budget).width;
                assert!(w >= 1 && resident + w * g <= budget, "{ring} {budget}: {w}");
            }
            assert_eq!(peaks.pair_width(ring, resident + 5 * g + g / 2).width, 5);
        }
    }

    /// One ring step gives the same partials at any width and on any pool.
    #[test]
    fn ring_pairs_have_the_same_bits_at_any_width() {
        let (naux, nocc, nvir) = (13usize, 7usize, 5usize);
        let b = ndarray::Array2::from_shape_fn((naux, nocc * nvir), |(p, c)| {
            ((p * 31 + c * 17) % 29) as f64 * 0.02 - 0.25
        });
        let eps: Vec<f64> = (0..nocc + nvir).map(|k| 0.27 * k as f64 - 2.0).collect();
        let at = |threads: usize, width: WorkerWidth| {
            let pairs = RingPairs {
                own: (0, nocc),
                nvir,
                eps: &eps,
                first_occ: 0,
                nocc_total: nocc,
                width,
            };
            let mut partials = vec![(0.0, 0.0); nocc];
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| pairs.add(b.view(), b.view(), (0, nocc), &mut partials));
            partials
                .iter()
                .flat_map(|p| [p.0.to_bits(), p.1.to_bits()])
                .collect::<Vec<u64>>()
        };
        let one = at(1, WorkerWidth::UNBOUNDED);
        assert!(one.iter().any(|&x| f64::from_bits(x).abs() > 1e-6));
        for threads in [1, 4, 64] {
            for width in [WorkerWidth::beside(8, 0, 8), WorkerWidth::UNBOUNDED] {
                assert_eq!(at(threads, width), one, "{threads} threads, {width:?}");
            }
        }
    }

    #[test]
    fn dressing_columns_are_block_aligned_and_cover_the_owned_columns() {
        let (nvir, width, blk) = (249, 49 * 249, 128);
        for own in [(0, 7), (7, 16), (16, 49), (3, 4)] {
            let (c0, c1) = dressing_columns(own, nvir, width, blk);
            assert_eq!(c0 % blk, 0);
            assert!(c1 % blk == 0 || c1 == width);
            assert!(c0 <= own.0 * nvir && own.1 * nvir <= c1);
        }
        assert_eq!(dressing_columns((5, 5), nvir, width, blk), (0, 0));
    }
}
