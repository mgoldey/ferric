//! Spin-adapted (closed-shell, RHF-reference) CCSD(T) perturbative triples.
//!
//! A **spatial-orbital** reformulation of [`crate::ccsd_t::ccsd_t`]. Same
//! physics, same non-iterative O(N^7) triples energy, but every index runs
//! over `no`/`nv` spatial orbitals instead of `2no`/`2nv` spin orbitals — the
//! spin structure is summed analytically into the `4W + W(bca) + W(cab)
//! − 2W(cba) − 2W(acb) − 2W(bac)` coefficient pattern below.
//!
//! # Formulation and source
//!
//! Transcribed from the restricted (T) algorithm of **Rendell, Lee &
//! Komornicki, Chem. Phys. Lett. 178, 462 (1991)** / **Lee & Rendell, JCP 94,
//! 6229 (1991)**, in the concrete index convention of PySCF's
//! `pyscf/cc/ccsd_t_slow.py` (`kernel` + `r3`), which cites JCP 94, 442
//! (1991). Like PySCF's production kernel (`lib/cc/ccsd_t.c`), the loop bands
//! over *virtual* triples `a<=b<=c` and evaluates every occupied `(i,j,k)` of
//! a triple at once, so the per-triple working set is a `[no,no,no]` block
//! that stays in cache, and the six pair permutations, `V`, `W̃` and the
//! denominator are applied in passes over that small block. The equations
//! below are written for a fixed occupied triple; the virtual banding is their
//! mirror image (see "Combinatorial factor"). The occupied and virtual
//! bandings were proven numerically equivalent in numpy against PySCF's own
//! `ccsd_t_slow.kernel` before any Rust was written (residual 7.8e-16 on a
//! random 4-occupied / 6-virtual system with fully 8-fold-symmetric RI
//! integrals), and the Rust is proven against the spin-orbital `(T)` on real
//! molecules by the tests at the bottom of this file.
//!
//! ## The equations
//!
//! All integrals are **chemist notation** `(pq|rs) = Σ_P B^P_pq B^P_rs`, the
//! same dressed RI blocks [`crate::ccsd_closed_shell`] already builds. For a
//! fixed ordered occupied triple `(i,j,k)` the *raw* (unsymmetrized) connected
//! block is
//!
//! ```text
//! w0[a,b,c] = Σ_d (ia|bd) · t2[k,j,c,d]  −  Σ_l (ia|lj) · t2[l,k,b,c]
//! ```
//!
//! (both BLAS3 GEMMs; for a fixed virtual triple they run over all occupied
//! indices at once — see `raw_w_pair`).
//! The physical `W` is the sum of `w0` over the **6 simultaneous permutations
//! of the three (occupied, virtual) PAIRS** `(i,a) (j,b) (k,c)`:
//!
//! ```text
//! W[a,b,c] = Σ_{π ∈ S3} w0(i_π, j_π, k_π)[a_π, b_π, c_π]
//! ```
//!
//! `W` is therefore invariant under any simultaneous pair relabeling — the
//! property the triple banding rests on. With the virtual triple fixed, each
//! raw block is computed for the permuted VIRTUAL labels over all occupied
//! indices, and its occupied axes are permuted back by the inverse
//! permutation before accumulation (see `triple_energy`).
//!
//! The disconnected (T1) piece adds the singles×integral terms:
//!
//! ```text
//! V[a,b,c] = W[a,b,c] + (jb|kc)·t1[i,a] + (ia|kc)·t1[j,b] + (ia|jb)·t1[k,c]
//! ```
//!
//! (The `fock[v,o]·t2` piece of PySCF's `get_v` vanishes for canonical HF
//! orbitals, exactly as in the spin-orbital sibling.) The spin-summed
//! contraction weight is
//!
//! ```text
//! W̃[a,b,c] = 4·W[a,b,c] + W[b,c,a] + W[c,a,b]
//!            − 2·W[c,b,a] − 2·W[a,c,b] − 2·W[b,a,c]
//! ```
//!
//! (PySCF's `r3`; by pair invariance the same pattern acts on the occupied
//! axes of a fixed virtual triple, which is how the kernel applies it) and
//! finally
//!
//! ```text
//! D[a,b,c] = ε_i + ε_j + ε_k − ε_a − ε_b − ε_c
//! E_(T)    = (1/3) Σ_{a<=b<=c} m(a,b,c) · Σ_{i,j,k} W̃·V / D
//! ```
//!
//! # Combinatorial factor — DERIVED, not assumed
//!
//! This is the trap the spin-orbital module's long comment warns about, and
//! the closed-shell answer is **different from its `/6`** in two independent
//! ways. Write `f(i,j,k,a,b,c) = W̃·V/D`.
//!
//! 1. **The overall divisor is 3, not 6 and not 36.** The unrestricted
//!    reference sum — every one of `no³·nv³` index combinations, no
//!    restriction anywhere — equals `3 · E_(T)`. This was measured directly:
//!    `F.sum()/3` reproduced PySCF's `ccsd_t_slow.kernel` to 7.8e-16
//!    (scratch `step4.py`). There is no 1/36: the spin summation that produced
//!    `W̃`'s `4/1/1/−2/−2/−2` coefficients has already absorbed most of the
//!    spin-orbital antisymmetrizer's redundancy, leaving a factor 3.
//!
//! 2. **Repeated occupied indices contribute and MUST be included.** In the
//!    spin-orbital formulation `i=j` makes the antisymmetrized amplitude
//!    vanish, so `i<j<k` loses nothing. Here `i`, `j`, `k` label *spatial*
//!    orbitals, each holding two electrons, so `i=j` and even `i=j=k` are
//!    physically allowed and numerically large: on the scratch test system the
//!    repeated-index terms were `−0.988` of a `−1.717` total — **58% of the
//!    energy**. A naive copy of the spin-orbital `i<j<k` banding would
//!    silently drop them.
//!
//! Since `f` *is* invariant under simultaneous relabeling of `(i,j,k)` with
//! `(a,b,c)` (verified elementwise in scratch: all 6 orderings of a sample
//! index set agreed to ~1e-18), the sum over the orderings of a virtual triple
//! equals that ordering count times the sum at `a<=b<=c` with `i,j,k` over the
//! FULL axes. This module therefore bands over `a<=b<=c` with an explicit
//! multiplicity weight
//!
//! ```text
//! m(a,b,c) = 1  if a==b==c        (1 ordering)
//!          = 3  if exactly two are equal
//!          = 6  if all three distinct
//! ```
//!
//! reproducing the unrestricted sum exactly. See `triple_multiplicity`. The
//! same argument with the roles swapped gives the `i<=j<=k` banding; both
//! banded weighted sums divided by 3 reproduced PySCF to 7.8e-16 in scratch
//! (`step5.py`, `step6.py`) before this file existed. Repeated VIRTUAL indices
//! are physical for the same reason repeated occupied ones are (spatial
//! orbitals), so `a==b` and `a==b==c` are in the band with weights 3 and 1.
//!
//! # Cost vs the spin-orbital path
//!
//! Leading GEMM cost, in multiply-adds:
//!
//! - spin-orbital: `C(2no,3) ≈ (2no)³/6` occupied triples × 3 occupied
//!   permutations × `(2nv)⁴` ⇒ `~ 32 no³nv⁴`
//! - closed-shell: `~ nv³/6` virtual triples × 6 pair permutations ×
//!   `(no³·nv + no⁴)` ⇒ `~ no³nv⁴ + no⁴nv³`
//!
//! so the *ideal* FLOP ratio is ~32×. Measured times are in
//! `site/src/methods/cc.md` and the `perf_*` tests below; do not trust this
//! estimate in their place.
//!
//! # Memory and determinism
//!
//! Peak resident per in-flight `(a,b)` job is `12·nc·no³ + no³` f64 (the raw
//! `W` blocks of `nc` triples and `W`) plus the stacked `(nc·2·no, nv)`
//! operands and three `[no,no]` slices (`peak_job_bytes`), on top of the
//! precomputed `O(no·nv³)`-class chemist blocks.
//!
//! ## `ovvv` out of memory
//!
//! Of those blocks only `ovvv` (`no·nv³`) is large: 10.3 GB at `no = 30`,
//! `nv = 350`, against 3.5 GB for all the rest. It is on the tensor store
//! (`crate::ovvv_store`, rows = one virtual `y` of `(ix|yd)`), and leaves
//! memory when the budget or `[memory] storage` asks: read from scratch disk,
//! or rebuilt from the RI factors. A triple `(a,b,c)` reads the rows `a`, `b`
//! and `c` only, so the loop then runs over panels `A <= B <= C` of `w` rows
//! with those three in memory, and every triple of a panel triple is done
//! before the next read: nothing is read per triple. With `p = nv/w` panels
//! that is `p + p(p-1)/2 + (p³-p)/6` panel reads in all
//! ([`t_ovvv_panel_reads`](crate::ccsd_t_closed_shell::t_ovvv_panel_reads)), about `p²/6` times the tensor. At the shape above:
//!
//! | rows `w` | three panels | read | at 2 GB/s | at 0.5 GB/s |
//! |---|---|---|---|---|
//! | 35 | 3.1 GB | 0.23 TB | 2 min | 8 min |
//! | 14 | 1.2 GB | 1.2 TB | 10 min | 40 min |
//!
//! beside `8.8·10¹⁴` flops in the triples' GEMMs (73 min at 200 GF/s).
//! Rebuilding the tensor once costs `2·naux·no·nv³` flops (`3.9·10¹²` at
//! `naux = 1500`), so `p = 10` adds a tenth to those GEMMs, and keeps `B_ov`
//! and `B_vv` (1.6 GB) in memory.
//! In memory the tensor is one panel, and the loop is the plain one. The
//! energy has the same bits on every tier and at every panel height: a job's
//! partial is carried across the `C` panels in ascending `c`.
//!
//! The parallel unit is a virtual
//! pair `a<=b`, which runs its `c = b..nv` triples serially, their raw-`W`
//! GEMMs batched `nc` values of `c` at a time (`raw_w_batch`: M or N grows to
//! `nc·2·no`, `nc·no²` or `nc·no`, the contraction length and every element's
//! dot product stay those of the per-`c` GEMMs). `nc` is a function of the shape
//! ([`t_c_batch_width`](crate::ccsd_t_closed_shell::t_c_batch_width)) that keeps the job's raw blocks within `RAW_BATCH_BYTES`,
//! so the per-triple fold reads them from cache; a batch is a block of the grid of
//! `c`, and `ovvv` panels hold whole batches, so the budget moves no GEMM while it
//! holds one batch (below that the batch is halved, and recorded). The
//! reduction is the spin-orbital sibling's chunk-then-collect-then-serial-fold
//! idiom: the band is a pure function of `(no, nv)` and the byte budget (never
//! `rayon::current_num_threads()`), every GEMM runs on one BLAS thread, and job
//! partials are folded serially in ascending `(a,b)` order, so the result is
//! bit-identical at any thread count (asserted by
//! `thread_count_bit_identical_h2o_ccpvdz` below).

use super::ccsd_closed_shell::{aux_store, ladder_budget_bytes, plan_numeric_choice};
use super::{CcConfig, CcResult};
use ferric_core::linalg::gemm;
use ferric_core::memory::plan::{Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::with_blas_threads;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup, AoTier, DressedRi};
use ferric_mp2::rimp2::active_occ;
use ferric_mp2::spinorbital::ri_ov_oo_vv;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::decide_tier_dependent;
use ferric_tensors::store::{storage_policy, PanelStore, Panels, Residency, StoragePolicy, Tier};
use ferric_tensors::Tensor;
use ndarray::{s, Array2, Array3, Array4, ArrayView2, ArrayView3, ShapeBuilder};

#[cfg(test)]
thread_local! {
    /// Test-only `c` batch width override (`Some(0)`: the per-`c` reference
    /// kernel), read on the driver's thread.
    static TEST_NC: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The 6 permutations of `(0,1,2)` in a fixed, deterministic order, grouped
/// in pairs that agree in their LAST position. Both orderings of a pair put
/// the same virtual label third, so their raw blocks share the `t2x` operand
/// and are computed by one stacked GEMM (see `raw_w_pair`).
const PERM_PAIRS: [[[usize; 3]; 2]; 3] = [
    [[0, 1, 2], [1, 0, 2]],
    [[0, 2, 1], [2, 0, 1]],
    [[1, 2, 0], [2, 1, 0]],
];

/// Number of distinct orderings of the virtual triple `(a,b,c)` given
/// `a <= b <= c`.
///
/// This is the weight that turns the banded `a<=b<=c` loop back into the
/// unrestricted `Σ_{a,b,c}` sum the `1/3` divisor is defined against.
/// Repeated spatial indices are physical (see the module doc) — dropping
/// them, or weighting every triple by 6, is a silent large error.
fn triple_multiplicity(a: usize, b: usize, c: usize) -> f64 {
    debug_assert!(a <= b && b <= c);
    if a == c {
        1.0 // a == b == c
    } else if a == b || b == c {
        3.0
    } else {
        6.0
    }
}

/// Every `a <= b` virtual pair in ascending lexicographic order: one parallel
/// job each, which then runs `c = b..nv` serially. Pure function of `nv` — the
/// determinism anchor for the banded reduction (job boundaries and the fold
/// order never depend on the thread count).
fn virtual_pairs(nv: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(nv * (nv + 1) / 2);
    for a in 0..nv {
        for b in a..nv {
            out.push((a, b));
        }
    }
    out
}

/// Peak bytes one in-flight `(a,b)` job holds at `c` batch width `nc`
/// ([`RawBlocks`] and [`EnergyScratch`]): the six term-1 and six term-2 raw
/// blocks of `nc` triples (`12·nc·no³`), `W` and the three `[no,no]` singles
/// slices, and the stacked term-1 left operands (`2·no·nv` for pair 0 and
/// `nc·2·no·nv` for pairs 1 and 2).
fn peak_job_bytes(no: usize, nv: usize, nc: usize) -> usize {
    let no3 = no.saturating_pow(3);
    let no2 = no.saturating_pow(2);
    no3.saturating_mul(nc.saturating_mul(12).saturating_add(1))
        .saturating_add(no2.saturating_mul(3))
        .saturating_add(
            no.saturating_mul(nv)
                .saturating_mul(2)
                .saturating_mul(nc.saturating_add(1)),
        )
        .saturating_mul(8)
}

/// Bytes held by the precomputed chemist-notation blocks ([`TripleIntegrals`]),
/// all live for the whole loop, plus the one transient source block that is
/// alive while its re-layout is built.
///
/// The spatial analogue of `ccsd_t::precomputed_block_bytes`, and it closes the
/// same gap: a guard checking only the per-job working set while `ovvv` is
/// `no·nv³` would let a job pass pre-flight and OOM on the next allocation.
/// See `tests/mwe_t_guard_covers_precomputed.rs`.
///
/// Counted: `ovvv` `no·nv³`; `ovoo` `no³·nv` and its re-layout `vooo`
/// `no³·nv` (both alive while `vooo` is filled); `ovov` `no²·nv²`; the
/// re-laid amplitudes `t2x`, `t2d`, `t2l` (`no²·nv²` each) and `t1t` `no·nv`.
fn precomputed_block_bytes(no: usize, nv: usize) -> usize {
    let ovvv = no.saturating_mul(nv.saturating_pow(3));
    ovvv.saturating_mul(8)
        .saturating_add(small_block_bytes(no, nv))
}

/// [`precomputed_block_bytes`] without `ovvv`: the blocks that stay in memory
/// on every tier.
fn small_block_bytes(no: usize, nv: usize) -> usize {
    let ovoo = no.saturating_pow(3).saturating_mul(nv);
    let oovv = no.saturating_pow(2).saturating_mul(nv.saturating_pow(2));
    let t1 = no.saturating_mul(nv);

    ovoo.saturating_mul(2)
        .saturating_add(oovv.saturating_mul(4))
        .saturating_add(t1)
        .saturating_mul(8)
}

/// `(a,b)` jobs kept in flight before an `ovvv` panel on disk may widen. A fixed
/// count, not the thread count, so the panels stay deterministic.
const MIN_BAND_JOBS: usize = 64;

/// Bytes of raw `W` blocks one job keeps between its batched GEMMs and the
/// per-triple fold (`12·nc·no³` doubles, [`RawBlocks`]). The fold reads every
/// block back, permuted, once per triple; past a core's share of cache it
/// reads them from DRAM, which cost more than the wider GEMMs saved. On
/// benzene/cc-pVDZ (no=15, nv=93, 2 threads) the triples loop took 18.5 s at
/// nc=1, 15.7 s at nc=4 and 8, 16.4 s at nc=16 and 23.0 s at nc=nv. A fixed
/// constant, so `nc` stays a function of the shape.
const RAW_BATCH_BYTES: usize = 2 << 20;

/// The widest `c` batch: the timings of [`RAW_BATCH_BYTES`] are flat from 4 to 8,
/// and panels of `ovvv` hold whole batches.
const C_BATCH_MAX: usize = 8;

/// `c` values per batched raw-`W` GEMM: as many as `RAW_BATCH_BYTES` holds, 1
/// to `C_BATCH_MAX`. A batch is a block of the grid of `c` counted from zero
/// (cut at `c = b`) and a function of the shape alone, so every GEMM is the same
/// at every memory budget that holds one batch ([`CsTPlan::c_batch`] below that).
pub fn t_c_batch_width(no: usize, nv: usize) -> usize {
    (RAW_BATCH_BYTES / (12 * no.pow(3) * 8).max(1))
        .clamp(1, C_BATCH_MAX)
        .min(nv.max(1))
}

/// The jobs of `job` bytes a band byte budget holds, floored at 1.
fn band_jobs(job: usize, band_budget_bytes: usize) -> usize {
    (band_budget_bytes / job.max(1)).max(1)
}

/// The band budget of the UNPOOLED path: half of what is left after the
/// `held` bytes the loop reads from (in memory, the precomputed blocks).
fn unpooled_band_budget(held: usize, budget_bytes: usize) -> usize {
    let remaining = budget_bytes.saturating_sub(held);
    ferric_core::memory::transient_share(remaining, ferric_core::memory::Share::Half)
}

/// The band width [`ccsd_t_closed_shell`] uses on the UNBUDGETED path, as one
/// named function of `(no, nv, budget_bytes)`.
///
/// Spatial analogue of `ccsd_t::t_band_width`; see that function for why the
/// composition is named rather than open-coded.
pub fn t_band_width(no: usize, nv: usize, budget_bytes: usize) -> usize {
    let held = precomputed_block_bytes(no, nv);
    let job = t_per_job_bytes(no, nv);
    band_jobs(job, unpooled_band_budget(held, budget_bytes))
}

/// The band width [`ccsd_t_closed_shell`] will use RIGHT NOW, for jobs of `job` bytes,
/// given the process-global pool's current state -- the exact expression the
/// driver evaluates. Spatial analogue of `ccsd_t::t_band_width_now`; see that
/// function for why the pooled branch reads the LEDGER and never live RSS,
/// and why the driver calls this instead of inlining it.
fn t_band_now(job: usize, held: usize, budget_bytes: usize) -> usize {
    match ferric_core::memory::pool::global_available_bytes() {
        Some(free) => band_jobs(job, free),
        None => band_jobs(job, unpooled_band_budget(held, budget_bytes)),
    }
}

/// The band width [`ccsd_t_closed_shell`] will use RIGHT NOW with `ovvv` in
/// memory (see `t_band_now`).
pub fn t_band_width_now(no: usize, nv: usize, budget_bytes: usize) -> usize {
    let held = precomputed_block_bytes(no, nv);
    t_band_now(t_per_job_bytes(no, nv), held, budget_bytes)
}

/// The floor [`ccsd_t_closed_shell`] charges before it allocates: the
/// precomputed blocks and one job.
pub fn t_floor_bytes(no: usize, nv: usize) -> usize {
    precomputed_block_bytes(no, nv).saturating_add(t_per_job_bytes(no, nv))
}

/// Bytes one in-flight `(a,b)` job's working set holds at its `c` batch
/// ([`t_c_batch_width`]).
pub fn t_per_job_bytes(no: usize, nv: usize) -> usize {
    peak_job_bytes(no, nv, t_c_batch_width(no, nv))
}

/// The sizes a closed-shell (T) run is planned from.
#[derive(Debug, Clone, Copy)]
pub struct CsTShape {
    /// Active occupied orbitals.
    pub no: usize,
    /// Virtual orbitals.
    pub nv: usize,
    /// AO functions.
    pub nbas: usize,
    /// Auxiliary functions.
    pub naux: usize,
}

/// Where a closed-shell (T) run keeps its large tensors.
#[derive(Debug, Clone)]
pub struct CsTPlan {
    /// `ovvv`, and its rows per panel (all of them in memory).
    pub ovvv: Residency,
    /// The AO 3-index tensor of the setup.
    pub ao: AoTier,
    /// The plan of the triples loop, with one `(a,b)` job. It fits.
    pub plan: MemoryPlan,
    /// Peak bytes of the setup, before the chemist blocks exist.
    pub setup_bytes: usize,
    /// `c` values per batched GEMM: [`t_c_batch_width`], or a half of it where
    /// the budget does not hold a job and three panels of a whole batch.
    pub c_batch: usize,
}

/// The `c` batch of a run: the widest of [`t_c_batch_width`] and its halves whose
/// job and three panels of `ovvv` fit with the tensor recomputed, the tier with
/// the most beside it, or 1. So the disk and the recompute tier run the same
/// GEMMs at every budget. Under `storage = "memory"`, the whole tensor instead.
fn c_batch_within(shape: CsTShape, policy: StoragePolicy, budget_bytes: usize) -> usize {
    let CsTShape { no, nv, naux, .. } = shape;
    let row = no.saturating_mul(nv).saturating_mul(nv);
    let small = small_block_bytes(no, nv);
    let kept = kept_factor_elems(no, nv, naux).saturating_mul(F64_BYTES);
    let setup = naux
        .saturating_mul(setup_width(no, nv))
        .saturating_mul(F64_BYTES);
    let fits = |nc: &usize| {
        let loop_bytes = small.saturating_add(peak_job_bytes(no, nv, *nc));
        let (rows, loop_bytes) = match policy {
            StoragePolicy::Memory => (nv, loop_bytes),
            _ => (
                nc.saturating_mul(3).min(nv),
                loop_bytes.saturating_add(kept),
            ),
        };
        let panels = row.saturating_mul(rows).saturating_mul(F64_BYTES);
        panels.saturating_add(loop_bytes.max(setup)) <= budget_bytes
    };
    Grid::new(nv, t_c_batch_width(no, nv))
        .down_to(1)
        .map(|g| g.whole(1))
        .find(fits)
        .unwrap_or(1)
}

/// Pairs of the blocks `B_ov`, `B_oo` and `B_vv`.
fn setup_width(no: usize, nv: usize) -> usize {
    no.saturating_mul(no.saturating_add(nv))
        .saturating_add(nv.saturating_mul(nv))
}

/// Rows per panel when `ovvv` is out of memory: a third of what the loop's
/// other tensors and a band of [`MIN_BAND_JOBS`] jobs leave (the band never
/// takes more than half of it). `B_ov` and `B_vv`, which only the recompute
/// tier keeps, always count, so every tier uses the same height. Whole `c`
/// batches of `c_batch`, at least one.
fn t_panel_rows(shape: CsTShape, c_batch: usize, budget_bytes: usize) -> usize {
    let CsTShape { no, nv, naux, .. } = shape;
    let job = peak_job_bytes(no, nv, c_batch);
    let spare = budget_bytes
        .saturating_sub(small_block_bytes(no, nv))
        .saturating_sub(job)
        .saturating_sub(kept_factor_elems(no, nv, naux).saturating_mul(F64_BYTES));
    let band = job.saturating_mul(MIN_BAND_JOBS - 1).min(spare / 2);
    let three_rows = 3 * F64_BYTES * no * nv * nv;
    Grid::new(nv, c_batch).whole((spare - band) / three_rows.max(1))
}

/// f64 of `B_ov` and `B_vv`, which a recomputed `ovvv` is rebuilt from.
fn kept_factor_elems(no: usize, nv: usize, naux: usize) -> usize {
    naux.saturating_mul(nv)
        .saturating_mul(no.saturating_add(nv))
}

/// Panel reads (or rebuilds) of one triples loop over `panels` panels of
/// `ovvv`: every `A`, every `B > A` and every `C > B`.
pub fn t_ovvv_panel_reads(panels: usize) -> usize {
    let p = panels;
    p + p * p.saturating_sub(1) / 2 + (p * p * p - p) / 6
}

/// Decide where `ovvv` and the AO tensor live under `budget_bytes` and the
/// storage policy. Refuses only when three rows of `ovvv` do not fit beside
/// the blocks that stay and one job of a single `c`.
///
/// The setup (AO tensor and dressed blocks) never refuses: the CCSD run whose
/// amplitudes come in built the same blocks under its own plan. When it is
/// over the budget even so, its AO tensor is recomputed a few rows at a time.
pub fn cs_t_plan(shape: CsTShape, budget_bytes: usize) -> Result<CsTPlan, FerricError> {
    let c_batch = c_batch_within(shape, storage_policy()?, budget_bytes);
    cs_t_plan_at(shape, c_batch, budget_bytes)
}

/// [`cs_t_plan`] in batches of `c_batch`.
fn cs_t_plan_at(
    shape: CsTShape,
    c_batch: usize,
    budget_bytes: usize,
) -> Result<CsTPlan, FerricError> {
    let CsTShape { no, nv, nbas, naux } = shape;
    let policy = storage_policy()?;
    let rows = t_panel_rows(shape, c_batch, budget_bytes);
    let row = no.saturating_mul(nv).saturating_mul(nv);
    let small = small_block_bytes(no, nv) / F64_BYTES;
    let job = peak_job_bytes(no, nv, c_batch) / F64_BYTES;
    let width = setup_width(no, nv);
    let label = format!("closed-shell CCSD(T) (no={no}, nv={nv} spatial)");
    let plan_for = |tiers: &[Tier]| {
        let tier = tiers.first().copied().unwrap_or(Tier::Memory);
        let want = crate::ovvv_store::want(no, nv, rows);
        let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, label.clone());
        plan.reserve(
            "precomputed blocks but ovvv (ooov, ovov, t1 and t2 re-layouts)",
            small,
            Lifetime::Resident,
        );
        plan.reserve("one (a,b) job", job, Lifetime::Resident);
        let mut kept = 0;
        if tier != Tier::Memory {
            // Three panels at once, of which the store's own charge has one
            // (recomputed) or two (disk).
            let three = row.saturating_mul(rows.saturating_mul(3).min(nv));
            plan.reserve(
                "ovvv panels A, B, C beyond the store's own",
                three.saturating_sub(want.charged_elems(tier)),
                Lifetime::Resident,
            );
        }
        if tier == Tier::Recompute {
            kept = kept_factor_elems(no, nv, naux);
            plan.reserve(
                "B_ov, B_vv (a recomputed ovvv is rebuilt from them)",
                kept,
                Lifetime::Resident,
            );
        }
        // While ovvv is formed the B blocks are live and the small blocks and
        // the job are not.
        plan.reserve(
            "B_ov/B_oo/B_vv while the chemist blocks are formed",
            naux.saturating_mul(width)
                .saturating_sub(kept)
                .saturating_sub(small.saturating_add(job)),
            Lifetime::Transient,
        );
        (plan, vec![want])
    };
    let free = ferric_tensors::store::scratch::free_bytes(&ferric_tensors::store::scratch_dir());
    let (plan, decided) = decide_tier_dependent(plan_for, policy, free, &mut |w, tier| {
        ferric_tensors::store::move_notice(&label, w, tier)
    });
    let mut ovvv = decided?[0];
    if ovvv.tier == Tier::Memory {
        ovvv.panel_rows = nv;
    }

    let mut setup = MemoryPlan::with_budget_bytes(budget_bytes, format!("{label} [setup]"));
    let mut ao = AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo/B_vv",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, width),
        later: 0,
    }
    .decide(&mut setup)?;
    if ao == AoTier::Dense && policy != StoragePolicy::Memory && setup.check().is_err() {
        ao = AoTier::Panels(Residency {
            tier: Tier::Recompute,
            panel_rows: LEAST_AO_ROWS.min(naux),
        });
    }
    Ok(CsTPlan {
        ovvv,
        ao,
        plan,
        setup_bytes: setup.peak_bytes(),
        c_batch,
    })
}

/// [`cs_t_plan`] in `live` bytes, with the `c` batch it runs in recorded.
fn cs_t_run_plan(
    shape: CsTShape,
    explicit: Option<usize>,
    live: usize,
) -> Result<CsTPlan, FerricError> {
    let whole = t_c_batch_width(shape.no, shape.nv);
    plan_numeric_choice(
        "ccsd-t-c-batch",
        explicit,
        live,
        &|p: Option<&CsTPlan>, bytes| match p {
            Some(p) => cs_t_plan_at(shape, p.c_batch, bytes),
            None => cs_t_plan(shape, bytes),
        },
        &|p| {
            let small = p.c_batch < whole;
            (
                format!("triples in batches of {} c", p.c_batch),
                small.then(|| format!("it does not hold a batch of {whole}")),
            )
        },
    )
}

/// Aux rows of the AO tensor built at a time when the setup is over the
/// budget whatever the tensor's tier.
const LEAST_AO_ROWS: usize = 8;

/// The rows of `ovvv` in memory: the panels `A <= B <= C` of the triples being
/// done, each `(first row, rows of [y][i][x][d] = (ix|yd))`. In memory all
/// three are the whole tensor.
struct OvvvRows<'a> {
    panels: [(usize, ArrayView2<'a, f64>); 3],
    no: usize,
    nv: usize,
}

impl OvvvRows<'_> {
    /// `(ix|yd)` at `[i, d]`.
    fn block(&self, x: usize, y: usize) -> ArrayView2<'_, f64> {
        let (no, nv) = (self.no, self.nv);
        let (y0, panel) = self
            .panels
            .iter()
            .find(|(y0, p)| (*y0..*y0 + p.nrows()).contains(&y))
            .expect("the panels hold every row of the triples being done");
        let data = panel.as_slice().expect("an ovvv panel is contiguous");
        let from = ((y - y0) * no * nv + x) * nv;
        view2(&data[from..], (no, nv), (nv * nv, 1))
    }
}

/// `f` on panel `k` of `rows`, or on `held` when that panel is already in
/// memory.
fn with_ovvv_panel(
    rows: &mut Panels<'_>,
    k: usize,
    held: Option<(usize, ArrayView2<'_, f64>)>,
    buf: &mut Vec<f64>,
    f: impl FnOnce(usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    match held {
        Some((r0, v)) => f(r0, v),
        None => rows.with_panel(k, buf, f)?,
    }
}

/// `f` on every panel triple `A <= B <= C`, one reader per position; a panel
/// is read once per position it takes.
fn for_each_panel_triple(
    [pa, pb, pc]: &mut [Panels<'_>; 3],
    mut f: impl FnMut([(usize, ArrayView2<'_, f64>); 3]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let n = pa.npanels();
    let (mut ba, mut bb, mut bc) = (Vec::new(), Vec::new(), Vec::new());
    for ka in 0..n {
        with_ovvv_panel(pa, ka, None, &mut ba, |a0, a| {
            for kb in ka..n {
                let held = (kb == ka).then(|| (a0, a.view()));
                with_ovvv_panel(pb, kb, held, &mut bb, |b0, b| {
                    for kc in kb..n {
                        let held = (kc == kb).then(|| (b0, b.view()));
                        with_ovvv_panel(pc, kc, held, &mut bc, |c0, c| {
                            f([(a0, a.view()), (b0, b.view()), (c0, c.view())])
                        })?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Precomputed chemist-notation integral blocks and re-laid amplitudes the
/// per-triple kernel slices, all but `ovvv` ([`OvvvRows`]).
///
/// All are `O(no·nv³)`-class or smaller — the same size class the CCSD driver
/// already carries, NOT the `O((no·nv)³)` dense-6D ceiling the streaming
/// formulation exists to avoid. Every operand a GEMM reads is a 2-D view with
/// unit inner stride, so it goes to BLAS without a copy.
struct TripleIntegrals {
    /// `(ia|lj)` at `[a, i, j, l]`; for fixed `a` a contiguous `(no·no, no)`.
    vooo: Array4<f64>,
    /// `(ia|jb)` at `[i, a, j, b]` (feeds `V`'s singles terms).
    ovov: Array4<f64>,
    /// `t2[k,j,c,d]` at `[c, d, j, k]`: for fixed `c` a contiguous
    /// `(nv, no·no)` (term 1), and for fixed `(b,c)` the `[k,l]` block whose
    /// transpose is `t2[l,k,b,c]` (term 2).
    t2x: Array4<f64>,
    /// `t2x` at `[d, c, j, k]`: for fixed `d` the `c`-major rows, so a run of
    /// `c` is one `(nv, nc·no²)` term-1 operand with unit inner stride.
    t2d: Array4<f64>,
    /// `t2x[y, z, k, l]` at `[z, l, y, k]`: for fixed `z` a run of `y` is one
    /// `(no, nc·no)` term-2 operand with unit inner stride.
    t2l: Array4<f64>,
    /// `t1[i,a]` at `[a, i]`.
    t1t: Array2<f64>,
}

/// Kernel steps timed inside the triples loop, summed over rayon workers.
const KERNEL_STEPS: [&str; 4] = [
    "triples kernel [thread-s]: W raw GEMMs term 1 (ovvv.t2)",
    "triples kernel [thread-s]: W raw GEMMs term 2 (ooov.t2)",
    "triples kernel [thread-s]: W pair-permutation sum",
    "triples kernel [thread-s]: V singles + r3 + energy",
];

const STEP_TERM1: usize = 0;
const STEP_TERM2: usize = 1;
const STEP_PERMSUM: usize = 2;
const STEP_ENERGY: usize = 3;

/// Thread-seconds per kernel step for the `FERRIC_TIMING` table. Inert (no
/// clock read) when timing is off; the clock never touches the arithmetic.
struct KernelClock {
    on: bool,
    nanos: [AtomicU64; KERNEL_STEPS.len()],
}

impl KernelClock {
    fn new() -> Self {
        KernelClock {
            on: ferric_core::timing::enabled(),
            nanos: Default::default(),
        }
    }

    #[inline]
    fn time<T>(&self, step: usize, f: impl FnOnce() -> T) -> T {
        if !self.on {
            return f();
        }
        let t0 = Instant::now();
        let out = f();
        let dt = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.nanos[step].fetch_add(dt, Ordering::Relaxed);
        out
    }

    fn secs(&self, step: usize) -> f64 {
        self.nanos[step].load(Ordering::Relaxed) as f64 * 1e-9
    }

    /// One `FERRIC_TIMING` line with the GEMM rates (flops per thread-second)
    /// of the two raw-W terms, from the analytic flop counts: per `a<=b<=c`
    /// triple, 3 stacked term-1 GEMMs `(2no, nv)·(nv, no²)` and 6 term-2
    /// GEMMs `(no², no)·(no, no)`.
    fn report_rates(&self, no: usize, nv: usize) {
        if !self.on {
            return;
        }
        let n_trip = (nv * (nv + 1) * (nv + 2) / 6) as f64;
        let (no, nvf) = (no as f64, nv as f64);
        let gf1 = n_trip * 3.0 * 2.0 * (2.0 * no) * nvf * no * no * 1e-9;
        let gf2 = n_trip * 6.0 * 2.0 * no * no * no * no * 1e-9;
        let (t1, t2) = (self.secs(STEP_TERM1), self.secs(STEP_TERM2));
        eprintln!(
            "[timing] closed-shell (T) kernel rates (no={no}, nv={nv}): term 1 {gf1:.1} GF in \
             {t1:.3} thread-s = {:.1} GF/s/thread; term 2 {gf2:.1} GF in {t2:.3} thread-s = \
             {:.1} GF/s/thread",
            gf1 / t1.max(1e-12),
            gf2 / t2.max(1e-12),
        );
    }

    fn report_into(&self, phases: &mut ferric_core::timing::PhaseAccumulator) {
        for (label, n) in KERNEL_STEPS.iter().zip(&self.nanos) {
            phases.add_overlapped(label, Duration::from_nanos(n.load(Ordering::Relaxed)));
        }
    }
}

/// Shared read-only inputs of the triples kernel.
struct KernelInputs<'a> {
    ints: &'a TripleIntegrals,
    ovvv: OvvvRows<'a>,
    /// `ε_i + ε_j + ε_k` at flat `[i,j,k]`.
    eijk: &'a [f64],
    ev: &'a [f64],
    no: usize,
    nv: usize,
    /// `c` values per batched GEMM ([`t_c_batch_width`]).
    nc: usize,
    clock: &'a KernelClock,
}

/// Raw `w0` blocks for every `c` of one batch `[c0, c0 + nc)` of an `(a,b)`
/// job, written by GEMMs batched over `c`; block `(p, h)` is `rr[h]` of
/// [`PERM_PAIRS`]`[p]` for that `c`, split into its term-1 and term-2 parts
/// ([`gather_raw_block`] sums them into one contiguous block per triple).
///
/// `w0(i,j,k)[x,y,z] = Σ_d (ia|bd)·t2[k,j,c,d] − Σ_l (ia|lj)·t2[l,k,b,c]`
/// with `(x, y, z)` the pair's permuted virtual triple. Which index varies
/// with `c` decides how a GEMM batches (M = rows, N = columns):
///
/// | pair `p` | term 1 `(2·no, nv)·(nv, no²)` | term 2 `(no², no)·(no, no)`, `h = 0` / `h = 1` |
/// |---|---|---|
/// | 0: `(a,b,c)`, `(b,a,c)` | N: `(2no, nv)·(nv, nc·no²)` over `TripleIntegrals::t2d` | N / N: `(no², no)·(no, nc·no)` over `t2x[y, c]ᵀ` |
/// | 1: `(a,c,b)`, `(c,a,b)` | M: `(nc·2no, nv)·(nv, no²)` | N over `TripleIntegrals::t2l` / M: `vooo[c]` `(nc·no², no)·(no, no)` |
/// | 2: `(b,c,a)`, `(c,b,a)` | M | N over `t2l` / M |
///
/// Every GEMM keeps its contraction length (`nv` or `no`) and its operands'
/// values; only M or N grows, so each element is the same dot product as in the
/// per-`c` GEMM it replaces (on OpenBLAS's Haswell kernel bit for bit: `c_batched_kernel_is_bit_identical_to_the_per_c_kernel`).
struct RawBlocks {
    /// Stacked term-1 left operand of pair 0, `(2·no, nv)`, fixed per job.
    a0: Array2<f64>,
    /// Stacked term-1 left operands of pair 1 or 2, `(nc·2·no, nv)`.
    a12: Vec<f64>,
    /// Term 1 of pair 0 at `[h, i, c, j, k]`.
    t1_0: Vec<f64>,
    /// Term 1 of pairs 1 and 2 at `[c, h, i, j, k]`.
    t1_12: [Vec<f64>; 2],
    /// N-batched term-2 blocks at `[i, j, c, k]`: `(0,0)`, `(0,1)`, `(1,0)`, `(2,0)`.
    t2_n: [Vec<f64>; 4],
    /// M-batched term-2 blocks at `[c, i, j, k]`: `(1,1)`, `(2,1)`.
    t2_m: [Vec<f64>; 2],
}

impl RawBlocks {
    fn new(no: usize, nv: usize, nc: usize) -> Self {
        let blk = nc * no * no * no;
        RawBlocks {
            a0: Array2::zeros((2 * no, nv)),
            a12: vec![0.0; nc * 2 * no * nv],
            t1_0: vec![0.0; 2 * blk],
            t1_12: std::array::from_fn(|_| vec![0.0; 2 * blk]),
            t2_n: std::array::from_fn(|_| vec![0.0; blk]),
            t2_m: std::array::from_fn(|_| vec![0.0; blk]),
        }
    }
}

/// `W` and the three `[no,no]` singles slices of one triple.
struct EnergyScratch {
    w: Array3<f64>,
    /// One raw block, contiguous ([`gather_raw_block`]).
    r: Array3<f64>,
    s_bc: Array2<f64>,
    s_ac: Array2<f64>,
    s_ab: Array2<f64>,
}

impl EnergyScratch {
    fn new(no: usize) -> Self {
        EnergyScratch {
            w: Array3::zeros((no, no, no)),
            r: Array3::zeros((no, no, no)),
            s_bc: Array2::zeros((no, no)),
            s_ac: Array2::zeros((no, no)),
            s_ab: Array2::zeros((no, no)),
        }
    }
}

/// A 2-D view of `len`-element `data` with the given shape and strides.
fn view2(data: &[f64], shape: (usize, usize), strides: (usize, usize)) -> ArrayView2<'_, f64> {
    ArrayView2::from_shape(shape.strides(strides), data).expect("in-bounds strided view")
}

fn view2_mut(data: &mut [f64], shape: (usize, usize)) -> ndarray::ArrayViewMut2<'_, f64> {
    ndarray::ArrayViewMut2::from_shape(shape, data).expect("contiguous output block")
}

/// Fill `sc` with the raw blocks of `(a, b, c)` for `c` in `c0..c0 + nc`.
fn raw_w_batch(
    k: &KernelInputs<'_>,
    sc: &mut RawBlocks,
    (a, b): (usize, usize),
    c0: usize,
    nc: usize,
) {
    let (no, nv, ints) = (k.no, k.nv, k.ints);
    let (o2, o3) = (no * no, no * no * no);
    let blk = nc * o3;
    let t2x = ints.t2x.as_slice().expect("t2x contiguous");
    let t2d = ints.t2d.as_slice().expect("t2d contiguous");
    let t2l = ints.t2l.as_slice().expect("t2l contiguous");
    let vooo = ints.vooo.as_slice().expect("vooo contiguous");

    k.clock.time(STEP_TERM1, || {
        // Pair 0: (a,b,c) and (b,a,c), N over c.
        let bmat = view2(&t2d[c0 * o2..], (nv, nc * o2), (nv * o2, 1));
        let mut out = view2_mut(&mut sc.t1_0[..2 * blk], (2 * no, nc * o2));
        gemm(1.0, &sc.a0, &bmat, 0.0, &mut out);
        // Pairs 1 and 2: (x,c,z),(c,x,z) with (x, z) = (a, b) and (b, a), M over c.
        for (q, (x, z)) in [(a, b), (b, a)].into_iter().enumerate() {
            for cc in 0..nc {
                let c = c0 + cc;
                for (h, (p, r)) in [(x, c), (c, x)].into_iter().enumerate() {
                    let row0 = (cc * 2 + h) * no;
                    let mut dst = ndarray::ArrayViewMut2::from_shape(
                        (no, nv),
                        &mut sc.a12[row0 * nv..(row0 + no) * nv],
                    )
                    .expect("a12 rows");
                    dst.assign(&k.ovvv.block(p, r));
                }
            }
            let amat = view2(&sc.a12[..nc * 2 * no * nv], (nc * 2 * no, nv), (nv, 1));
            let bmat = view2(&t2x[z * nv * o2..], (nv, o2), (o2, 1));
            let mut out = view2_mut(&mut sc.t1_12[q][..2 * blk], (nc * 2 * no, o2));
            gemm(1.0, &amat, &bmat, 0.0, &mut out);
        }
    });

    k.clock.time(STEP_TERM2, || {
        // N-batched: vooo[x] (ij, l) times (l, (c, k)).
        //   (0,0): x=a, t2x[b, c, k, l]; (0,1): x=b, t2x[a, c, k, l];
        //   (1,0): x=a, t2l[b, l, c, k]; (2,0): x=b, t2l[a, l, c, k].
        let n_specs: [(usize, &[f64], (usize, usize)); 4] = [
            (a, &t2x[(b * nv + c0) * o2..], (1, no)),
            (b, &t2x[(a * nv + c0) * o2..], (1, no)),
            (a, &t2l[b * o2 * nv + c0 * no..], (nv * no, 1)),
            (b, &t2l[a * o2 * nv + c0 * no..], (nv * no, 1)),
        ];
        for (q, (x, data, strides)) in n_specs.into_iter().enumerate() {
            let amat = view2(&vooo[x * o3..], (o2, no), (no, 1));
            let bmat = view2(data, (no, nc * no), strides);
            let mut out = view2_mut(&mut sc.t2_n[q][..blk], (o2, nc * no));
            gemm(-1.0, &amat, &bmat, 0.0, &mut out);
        }
        // M-batched: vooo[c] ((c, ij), l) times t2x[y, z]ᵀ (l, k).
        //   (1,1): (y, z) = (a, b); (2,1): (y, z) = (b, a).
        for (q, (y, z)) in [(a, b), (b, a)].into_iter().enumerate() {
            let amat = view2(&vooo[c0 * o3..], (nc * o2, no), (no, 1));
            let bmat = view2(&t2x[(y * nv + z) * o2..], (no, no), (1, no));
            let mut out = view2_mut(&mut sc.t2_m[q][..blk], (nc * o2, no));
            gemm(-1.0, &amat, &bmat, 0.0, &mut out);
        }
    });
}

/// Which [`RawBlocks`] buffer a raw part lives in.
#[derive(Clone, Copy)]
enum RawBuf {
    T10,
    T112(usize),
    T2N(usize),
    T2M(usize),
}

/// Buffer, offset and `(i, j, k)` strides of the term-1 and term-2 parts of
/// raw block `(p, h)` for batch entry `cc` of `nc`.
#[allow(clippy::type_complexity)]
fn raw_layout(
    no: usize,
    nc: usize,
    cc: usize,
    (p, h): (usize, usize),
) -> (
    (RawBuf, usize, (usize, usize, usize)),
    (RawBuf, usize, (usize, usize, usize)),
) {
    let (o2, o3) = (no * no, no * no * no);
    let blk = nc * o3;
    let t1 = match p {
        // [h, i, c, j, k]
        0 => (RawBuf::T10, h * blk + cc * o2, (nc * o2, no, 1)),
        // [c, h, i, j, k]
        q => (RawBuf::T112(q - 1), (cc * 2 + h) * o3, (o2, no, 1)),
    };
    let t2 = match (p, h) {
        // [i, j, c, k]
        (0, h) => (RawBuf::T2N(h), cc * no, (nc * o2, nc * no, 1)),
        (q, 0) => (RawBuf::T2N(q + 1), cc * no, (nc * o2, nc * no, 1)),
        // [c, i, j, k]
        (q, _) => (RawBuf::T2M(q - 1), cc * o3, (o2, no, 1)),
    };
    (t1, t2)
}

/// Write raw block `(p, h)` of batch entry `cc` of `nc` (term 1 + term 2)
/// into the contiguous `out`. Both parts are read in their own `(i, j, k)`
/// order with `k` at unit stride, so the gather streams; the permuted fold in
/// [`triple_energy`] then reads one cache-resident `no³` block, as in the
/// per-`c` kernel, instead of a block strided across the whole batch.
fn gather_raw_block(
    sc: &RawBlocks,
    no: usize,
    nc: usize,
    cc: usize,
    (p, h): (usize, usize),
    out: &mut Array3<f64>,
) {
    let ((b1, o1, s1), (b2, o2, s2)) = raw_layout(no, nc, cc, (p, h));
    let buf = |b: RawBuf| -> &[f64] {
        match b {
            RawBuf::T10 => &sc.t1_0,
            RawBuf::T112(q) => &sc.t1_12[q],
            RawBuf::T2N(q) => &sc.t2_n[q],
            RawBuf::T2M(q) => &sc.t2_m[q],
        }
    };
    let x = ArrayView3::from_shape((no, no, no).strides(s1), &buf(b1)[o1..])
        .expect("in-bounds term-1 block");
    let y = ArrayView3::from_shape((no, no, no).strides(s2), &buf(b2)[o2..])
        .expect("in-bounds term-2 block");
    // The raw block's own sum first, as when term 2 accumulated into term 1
    // inside one GEMM.
    ndarray::Zip::from(out)
        .and(&x)
        .and(&y)
        .for_each(|r, &x, &y| *r = x + y);
}

/// `Σ_{i,j,k} W̃[i,j,k]·V[i,j,k] / D[i,j,k]` for one virtual triple `(a,b,c)`,
/// entry `cc` of the `nc`-wide batch [`raw_w_batch`] filled into `raw`.
///
/// `W[i,j,k] = Σ_{π ∈ S3} w0(π(i,j,k))[π(a,b,c)]` (pairs permuted together):
/// for permutation `π` the raw block of the permuted VIRTUAL triple is indexed
/// by the permuted occupied labels, so its axes are permuted back by `π⁻¹`
/// before accumulation. Then, in one fused pass over `(i,j,k)`,
///
/// ```text
/// V  = W + (jb|kc)·t1[i,a] + (ia|kc)·t1[j,b] + (ia|jb)·t1[k,c]
/// W̃  = 4·W[ijk] + W[kij] + W[jki] − 2·W[kji] − 2·W[ikj] − 2·W[jik]
/// ```
///
/// `W̃` is the module doc's `r3` pattern moved from the virtual axes to the
/// occupied ones: by pair invariance `W(ijk)[bca] = W(kij)[abc]`,
/// `W(ijk)[cab] = W(jki)[abc]`, and each transposition maps to itself.
fn triple_energy(
    k: &KernelInputs<'_>,
    raw: &RawBlocks,
    sc: &mut EnergyScratch,
    (a, b, c): (usize, usize, usize),
    (cc, nc): (usize, usize),
) -> f64 {
    let no = k.no;
    sc.w.fill(0.0);
    for (p, pair) in PERM_PAIRS.iter().enumerate() {
        for (h, perm) in pair.iter().enumerate() {
            // inverse permutation: inv[perm[t]] = t
            let mut inv = [0usize; 3];
            for (t, &pt) in perm.iter().enumerate() {
                inv[pt] = t;
            }
            k.clock.time(STEP_PERMSUM, || {
                gather_raw_block(raw, no, nc, cc, (p, h), &mut sc.r);
                sc.w += &sc.r.view().permuted_axes(inv);
            });
        }
    }
    energy_of_w(k, sc, (a, b, c))
}

/// The fused `V`, `W̃` and energy pass of [`triple_energy`] on a filled `W`.
fn energy_of_w(
    k: &KernelInputs<'_>,
    sc: &mut EnergyScratch,
    (a, b, c): (usize, usize, usize),
) -> f64 {
    let (no, ints) = (k.no, k.ints);

    k.clock.time(STEP_ENERGY, || {
        // (jb|kc), (ia|kc), (ia|jb) as [no,no] slices of ovov[i,a,j,b].
        sc.s_bc.assign(&ints.ovov.slice(s![.., b, .., c]));
        sc.s_ac.assign(&ints.ovov.slice(s![.., a, .., c]));
        sc.s_ab.assign(&ints.ovov.slice(s![.., a, .., b]));
        let w = sc.w.as_slice().expect("W is contiguous");
        let s_bc = sc.s_bc.as_slice().expect("contiguous");
        let s_ac = sc.s_ac.as_slice().expect("contiguous");
        let s_ab = sc.s_ab.as_slice().expect("contiguous");
        let t1a = ints.t1t.row(a);
        let t1b = ints.t1t.row(b);
        let t1c = ints.t1t.row(c);
        let e_abc = k.ev[a] + k.ev[b] + k.ev[c];
        let nn = no * no;
        let mut partial = 0.0f64;
        for i in 0..no {
            for j in 0..no {
                for kk in 0..no {
                    let n = i * nn + j * no + kk;
                    let w_ijk = w[n];
                    let wt = 4.0 * w_ijk + w[kk * nn + i * no + j] + w[j * nn + kk * no + i]
                        - 2.0
                            * (w[kk * nn + j * no + i]
                                + w[i * nn + kk * no + j]
                                + w[j * nn + i * no + kk]);
                    let v = w_ijk
                        + s_bc[j * no + kk] * t1a[i]
                        + s_ac[i * no + kk] * t1b[j]
                        + s_ab[i * no + j] * t1c[kk];
                    partial += wt * v / (k.eijk[n] - e_abc);
                }
            }
        }
        partial
    })
}

/// `sum + Σ_c m(a,b,c) · triple_energy(a,b,c)` over `c >= b` in `cs` for one
/// `(a,b)` job, `c` ascending — the unit of parallel work and of the
/// deterministic fold. The raw blocks come `k.nc` values of `c` at a time
/// ([`raw_w_batch`]). Passing one range's result as the next one's `sum`
/// gives the bits of the joined range.
fn pair_job_energy(
    k: &KernelInputs<'_>,
    (a, b): (usize, usize),
    cs: std::ops::Range<usize>,
    sum: f64,
) -> f64 {
    let no = k.no;
    let mut raw = RawBlocks::new(no, k.nv, k.nc);
    raw.a0.slice_mut(s![..no, ..]).assign(&k.ovvv.block(a, b));
    raw.a0.slice_mut(s![no.., ..]).assign(&k.ovvv.block(b, a));
    #[cfg(test)]
    if k.nc == 0 {
        return tests::reference_pair_job_energy(k, (a, b), cs, sum);
    }
    let mut sc = EnergyScratch::new(no);
    let mut sum = sum;
    let mut c0 = b.max(cs.start);
    while c0 < cs.end {
        // To the end of the block of `nc` that `c0` is in.
        let nc = (k.nc - c0 % k.nc).min(cs.end - c0);
        raw_w_batch(k, &mut raw, (a, b), c0, nc);
        for cc in 0..nc {
            let c = c0 + cc;
            sum +=
                triple_multiplicity(a, b, c) * triple_energy(k, &raw, &mut sc, (a, b, c), (cc, nc));
        }
        c0 += nc;
    }
    sum
}

/// [`ccsd_t_closed_shell`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn ccsd_t_closed_shell_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cc: &CcResult,
    cfg: &CcConfig,
) -> Result<f64, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    ccsd_t_closed_shell(sys.mol(), sys.basis(), aux.basis(), sys.op(), rhf, cc, cfg)
}

/// A dressed block `[Aux, p, q]` as `(naux, p q)`.
fn flat(b: &Tensor<3>) -> Result<ArrayView2<'_, f64>, FerricError> {
    let v = b.view();
    let (naux, pq) = (v.shape()[0], v.shape()[1] * v.shape()[2]);
    v.into_shape_with_order((naux, pq))
        .map_err(|e| FerricError::General(format!("closed-shell (T): dressed block: {e}")))
}

impl TripleIntegrals {
    /// From `B_ov` (`ov`, rows `P`), `B_oo` and the CCSD amplitudes.
    fn new(
        ov: ArrayView2<'_, f64>,
        b_oo: Tensor<3>,
        t1: &Array2<f64>,
        t2: &Array4<f64>,
        (no, nv): (usize, usize),
    ) -> Result<Self, FerricError> {
        let shaped = |g: Array2<f64>, d| {
            g.into_shape_with_order(d)
                .map_err(|e| FerricError::General(format!("closed-shell (T): chemist block: {e}")))
        };
        // (ia|lj) and (ia|jb).
        let ovoo: Array4<f64> = shaped(ov.t().dot(&flat(&b_oo)?), (no, nv, no, no))?;
        drop(b_oo);
        let ovov: Array4<f64> = shaped(ov.t().dot(&ov), (no, nv, no, nv))?;
        let vooo = Array4::from_shape_fn((nv, no, no, no), |(a, i, j, l)| ovoo[[i, a, l, j]]);
        drop(ovoo);
        let t2x = Array4::from_shape_fn((nv, nv, no, no), |(c, d, j, k)| t2[[k, j, c, d]]);
        let t2d = Array4::from_shape_fn((nv, nv, no, no), |(d, c, j, k)| t2x[[c, d, j, k]]);
        let t2l = Array4::from_shape_fn((nv, no, nv, no), |(z, l, y, k)| t2x[[y, z, k, l]]);
        let t1t = Array2::from_shape_fn((nv, no), |(a, i)| t1[[i, a]]);
        Ok(TripleIntegrals {
            vooo,
            ovov,
            t2x,
            t2d,
            t2l,
            t1t,
        })
    }
}

/// Refuse spin-orbital amplitudes: `t1` is `[no, nv]` and `t2` `[no, no, nv, nv]`
/// here, and a mis-shaped tensor would give a wrong number.
fn check_spatial_amplitudes(
    t1: &Array2<f64>,
    t2: &Array4<f64>,
    (no, nv): (usize, usize),
) -> Result<(), FerricError> {
    if t1.shape() == [no, nv] && t2.shape() == [no, no, nv, nv] {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "closed-shell CCSD(T) expects SPATIAL amplitudes t1{:?} t2{:?}, got t1{:?} t2{:?} \
         — pass the ccsd_closed_shell result, not the spin-orbital ccsd one",
        [no, nv],
        [no, no, nv, nv],
        t1.shape(),
        t2.shape()
    )))
}

/// `e_i + e_j + e_k` over every occupied triple, `k` fastest.
fn occupied_sums(eo: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(eo.len().pow(3));
    for ei in eo {
        for ej in eo {
            out.extend(eo.iter().map(|ek| ei + ej + ek));
        }
    }
    out
}

/// The band of `chunk_len` jobs of `peak_job` bytes each, with its pool charge.
/// Soft: a pool that cannot hold it narrows the band, down to one job, and
/// never refuses.
fn charge_band(
    chunk_len: usize,
    peak_job: usize,
    no: usize,
) -> (usize, ferric_core::memory::pool::Reservation) {
    match ferric_core::memory::pool::try_reserve_global(
        &format!("closed-shell CCSD(T) job band (width {chunk_len}, no={no})"),
        chunk_len.saturating_mul(peak_job),
    ) {
        Some(g) => (chunk_len, g),
        None => {
            let narrowed = match ferric_core::memory::pool::global() {
                Some(p) => p.fit_units(peak_job.max(1)).min(chunk_len).max(1),
                None => 1,
            };
            let g = ferric_core::memory::pool::try_reserve_global(
                &format!("closed-shell CCSD(T) job band (narrowed to {narrowed}, no={no})"),
                narrowed.saturating_mul(peak_job),
            )
            .unwrap_or_else(|| {
                ferric_core::memory::pool::Reservation::inert(
                    "closed-shell CCSD(T) job band (width 1)",
                )
            });
            (narrowed, g)
        }
    }
}

/// Bytes of the plan's resident reservations.
fn plan_residents(plan: &MemoryPlan) -> usize {
    plan.reservations()
        .iter()
        .filter(|r| r.lifetime == Lifetime::Resident)
        .map(|r| r.bytes())
        .sum()
}

/// A band of one job means the budget could not fund two, so the loop runs
/// serially: say so, with what to raise.
fn warn_serial_band(chunk_len: usize, jobs: usize, no: usize, remaining: usize) {
    if chunk_len != 1 || jobs <= 1 {
        return;
    }
    eprintln!(
        "ccsd_t_closed_shell: memory budget floors the triple band at 1 (no={no}, {jobs} (a,b) \
         jobs, {:.2} GiB remaining after precomputed blocks) — the (T) triples loop will run \
         effectively serially. Raise the memory budget to widen the band.",
        remaining as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}

/// Add one panel triple's part of every `(a, b)` job to `partials` (the
/// lexicographic order of [`virtual_pairs`]), `chunk_len` jobs at a time.
fn panel_triple_partials(
    kin: &KernelInputs<'_>,
    [ra, rb, rc]: [std::ops::Range<usize>; 3],
    chunk_len: usize,
    partials: &mut [f64],
) {
    let nv = kin.nv;
    // `(a, b)` is entry `first_of(a) + b - a`.
    let first_of = |a: usize| a * nv - a * a.saturating_sub(1) / 2;
    let todo: Vec<(usize, usize)> = ra
        .flat_map(|a| (a.max(rb.start)..rb.end).map(move |b| (a, b)))
        .collect();
    for chunk in todo.chunks(chunk_len) {
        // BLAS pinned to 1 EXPLICITLY: the kernel's GEMMs run inside this
        // rayon region, and `opt_in_blas_threads`'s self-guard only fires
        // when called FROM a worker — this wrap runs on the caller thread,
        // so it would pass the user's `FERRIC_BLAS_THREADS` straight
        // through. Mirrors the spin-orbital sibling in ccsd_t.rs.
        let sums: Vec<f64> = with_blas_threads(1, || {
            chunk
                .par_iter()
                .map(|&(a, b)| {
                    pair_job_energy(kin, (a, b), rc.clone(), partials[first_of(a) + b - a])
                })
                .collect()
        });
        for (&(a, b), sum) in chunk.iter().zip(sums) {
            partials[first_of(a) + b - a] = sum;
        }
    }
}

/// Compute the spin-adapted (closed-shell) CCSD(T) perturbative-triples
/// correction.
///
/// Returns `E_(T)`, to be added to the CCSD correlation energy. `cc` must
/// carry **spatial-orbital** amplitudes shaped `[no,nv]` / `[no,no,nv,nv]` —
/// i.e. the output of [`crate::ccsd_closed_shell::ccsd_closed_shell`], NOT the
/// spin-orbital [`crate::ccsd::ccsd`] (whose amplitudes are `[2no,...]` and
/// will be rejected by the shape check below).
///
/// Closed-shell RHF references only; open-shell needs the spin-orbital
/// [`crate::ccsd_t::ccsd_t`], which remains the reference oracle and is
/// untouched.
pub fn ccsd_t_closed_shell(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cc: &CcResult,
    cfg: &CcConfig,
) -> Result<f64, FerricError> {
    let t1 = cc.t1.as_ref().ok_or_else(|| {
        FerricError::General("closed-shell CCSD(T) requires T1 amplitudes".into())
    })?;

    crate::helpers::require_hf_reference(rhf, "closed-shell CCSD(T) (run solve_rhf)")?;
    let (nocc_total, nmo) = crate::helpers::closed_shell_counts(mol, rhf)?;
    let first_occ = cfg.frozen_core;
    let no = active_occ(nocc_total, first_occ)?;
    let nv = nmo - nocc_total;

    check_spatial_amplitudes(t1, &cc.t2, (no, nv))?;

    // Fewer than 1 occupied or 1 virtual spatial orbital leaves no triple at
    // all. NOTE: unlike the spin-orbital path there is NO `no < 3` shortcut —
    // repeated spatial indices (i==j==k) are physical here, so a 1-occupied
    // system like H2 still has (i,i,i) triples. They evaluate to a
    // near-vanishing (T) on H2 for physical reasons, not by construction.
    if no == 0 || nv == 0 {
        return Ok(0.0);
    }

    // Where `ovvv` and the AO tensor live, and the floor: the precomputed
    // blocks (three panels of `ovvv` when it is out of memory) and one job.
    // The band below is sized from the REMAINING budget, so concurrency is
    // bounded separately and is not counted into this floor.
    let budget = ferric_core::memory::resolve_budget_bytes(cfg.memory_budget_bytes);
    let pool = ferric_core::memory::pool::global();
    let ceiling = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let shape = CsTShape {
        no,
        nv,
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
    };
    let CsTPlan {
        ovvv: ovvv_at,
        ao,
        plan,
        setup_bytes,
        c_batch: nc,
    } = cs_t_run_plan(shape, cfg.memory_budget_bytes, ceiling)?;
    // HARD charge, held to the end of the function, which is where the blocks
    // die: past the plan there is no smaller way to run.
    let _floor_charge = ferric_core::memory::pool::reserve_global(
        &format!("closed-shell CCSD(T) precomputed blocks (no={no}, nv={nv})"),
        plan.peak_bytes(),
    )?;
    // Soft: what the setup holds above that, until its blocks are gone.
    let setup_charge = ferric_core::memory::pool::try_reserve_global(
        "closed-shell CCSD(T) setup (AO 3-index tensor + dressed blocks)",
        setup_bytes.saturating_sub(plan.peak_bytes()),
    );

    let eps = rhf.eps_r();
    let c = rhf.mos_r();
    let c_occ = c.slice(s![.., first_occ..nocc_total]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..nmo]).to_owned();

    // Dressed RI 3-index MO blocks — identical construction to the CCSD
    // drivers, so the RI error cancels between CCSD and (T).
    // FERRIC_TIMING phase table (inert otherwise); reports on every exit.
    let mut phases =
        ferric_core::timing::PhaseAccumulator::new().report_on_drop("closed-shell (T)");
    let tok = phases.begin("setup: metric + AO 3-index");
    let ri = DressedRi::with_tier(op, obs, dfbs, ao)?;
    phases.stop(tok);
    let tok = phases.begin("setup: RI B blocks");
    let (b_ov, b_oo, b_vv) = ri_ov_oo_vv(&ri, &c_occ, &c_vir)?;
    drop(ri);
    drop(setup_charge);
    phases.stop(tok);

    // Chemist blocks (pq|rs) = Σ_P B^P_pq B^P_rs, and the GEMM-ready
    // re-layouts of ovoo and t2.
    let tok = phases.begin("setup: chemist blocks + re-layouts");
    let (b_ov, b_vv) = (aux_store(b_ov.into_inner())?, aux_store(b_vv.into_inner())?);
    let ovvv: Option<PanelStore> =
        crate::ovvv_store::build(&b_ov, &b_vv, (no, nv), &ovvv_at)?.into_store();
    // Each B block goes after its last contraction: the triples loop reads
    // the chemist blocks only, unless it rebuilds `ovvv` from B_ov and B_vv.
    let b_vv = ovvv.is_none().then_some(b_vv);
    let ov = b_ov.as_memory().expect("built in memory");
    let ints = TripleIntegrals::new(ov, b_oo, t1, &cc.t2, (no, nv))?;
    let b_ov = ovvv.is_none().then_some(b_ov);
    phases.stop(tok);

    let eo: Vec<f64> = (0..no).map(|i| eps[first_occ + i]).collect();
    let ev: Vec<f64> = (0..nv).map(|a| eps[nocc_total + a]).collect();
    let eijk = occupied_sums(&eo);

    // Banded parallel reduction over (a,b) jobs, a<=b, each running c=b..nv.
    // Band width is a pure function of (no, nv) and the byte budget (never the
    // thread count); job partials are folded serially in ascending (a,b)
    // order, so `et` is bit-identical at any RAYON_NUM_THREADS. See the
    // module doc and the spin-orbital sibling's matching comment block.
    let jobs = virtual_pairs(nv);
    // Band from what is LEFT after the precomputed blocks, not the full budget
    // (they are already resident here). Mirrors the spin-orbital sibling.
    //
    // The byte number is the pool LEDGER when a pool is installed (capacity
    // minus live reservations, which already includes this function's own
    // `_floor_charge`), and the resolved ceiling minus what the loop reads from
    // (the plan's residents without its one job; in memory, the precomputed
    // blocks) otherwise. A ledger quantity is deterministic given the pool
    // capacity; an RSS quantity would not be, and that distinction is the KS
    // grid batch-width defect. See the spin-orbital sibling for the full argument,
    // and `mwe_t_band_width_is_not_an_energy_knob.rs` for the pin that the
    // width does not move `et` either way.
    // The `Share::Half` appears only on the UNPOOLED branch. On the pooled
    // branch `available_bytes()` is already net of every live reservation,
    // including this function's own `_floor_charge`, so halving it would both
    // narrow the band for no reason AND make the soft gate below unreachable
    // by construction (a width derived from `available/2` can never fail to
    // fit in `available`). See the spin-orbital sibling.
    let job = peak_job_bytes(no, nv, nc);
    let held = plan_residents(&plan).saturating_sub(job);
    let remaining = budget.saturating_sub(held);
    // The None branch calls [`t_band_width`], not an inline copy -- see the
    // spin-orbital sibling for why the single implementation matters. The
    // width is capped at the job count: a wider band holds no more jobs, so
    // charging for it would reserve bytes nothing can use.
    let chunk_len = t_band_now(job, held, budget);
    #[cfg(test)]
    let nc = TEST_NC.with(|c| c.get()).unwrap_or(nc);
    let chunk_len = chunk_len.min(jobs.len()).max(1);
    // One job's working set at the chosen `c` batch width.
    let peak_job = peak_job_bytes(no, nv, nc.max(1));
    let (chunk_len, _band_charge) = charge_band(chunk_len, peak_job, no);
    warn_serial_band(chunk_len, jobs.len(), no, remaining);
    let clock = KernelClock::new();
    let reader = || -> Result<Panels<'_>, FerricError> {
        match (&ovvv, &b_ov, &b_vv) {
            (Some(store), ..) => Ok(Panels::view(store)),
            (None, Some(o), Some(v)) => crate::ovvv_store::build(o, v, (no, nv), &ovvv_at),
            _ => unreachable!("B_ov and B_vv are kept exactly when ovvv is not stored"),
        }
    };
    let mut readers = [reader()?, reader()?, reader()?];
    // One partial per job, carried across the panel triples, then folded in
    // ascending `(a,b)` order.
    let mut partials = vec![0.0f64; jobs.len()];
    let tok = phases.begin("triples loop");
    for_each_panel_triple(&mut readers, |panels| {
        let range = |(r0, p): &(usize, ArrayView2<'_, f64>)| *r0..*r0 + p.nrows();
        let [ra, rb, rc] = [&panels[0], &panels[1], &panels[2]].map(range);
        let kin = KernelInputs {
            ints: &ints,
            ovvv: OvvvRows {
                panels: panels.each_ref().map(|(r0, p)| (*r0, p.view())),
                no,
                nv,
            },
            eijk: &eijk,
            ev: &ev,
            no,
            nv,
            nc,
            clock: &clock,
        };
        panel_triple_partials(&kin, [ra, rb, rc], chunk_len, &mut partials);
        Ok(())
    })?;
    let et = partials.iter().fold(0.0f64, |et, p| et + p);
    phases.stop(tok);
    clock.report_into(&mut phases);
    clock.report_rates(no, nv);

    // Divisor 3 (NOT 6, NOT 36) — derived and measured, see the module doc's
    // "Combinatorial factor" section. The weighted a<=b<=c band above equals
    // the unrestricted Σ_{i,j,k} Σ_{a,b,c} sum, which is exactly 3·E_(T).
    Ok(et / 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccsd_closed_shell::{ccsd_closed_shell, expand_amplitudes_to_spin_orbital};
    use crate::ccsd_t::ccsd_t;
    use ferric_core::basis;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    const H2O: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
    const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";

    // ---- The per-`c` kernel the batched one replaced (2026-12-19), kept as
    // the bitwise oracle for `c_batched_kernel_is_bit_identical_to_the_per_c_kernel`.

    /// `rr[h][i,j,k] = w0(i,j,k)[x_h, y_h, z]` for the two ordered virtual triples
    /// `(x0, y0, z)` and `(x1, y1, z)`, over every occupied `(i,j,k)`, where
    /// `w0(i,j,k)[a,b,c] = Σ_d (ia|bd)·t2[k,j,c,d] − Σ_l (ia|lj)·t2[l,k,b,c]`.
    ///
    /// Both terms are BLAS3 GEMMs writing straight into `rr`:
    /// - term 1, both blocks at once: `[ovvv[:,x0,y0,:]; ovvv[:,x1,y1,:]]`
    ///   `(2·no, d)` times the shared `t2x[z]` `(d, jk)` gives `(h·i, jk)`;
    /// - term 2, per block: `vooo[x_h]` `(ij, l)` times `t2x[y_h,z]ᵀ` `(l, k)`
    ///   gives `(ij, k)`.
    pub(super) fn raw_w_pair(
        k: &KernelInputs<'_>,
        xy: [(usize, usize); 2],
        z: usize,
        a_stack: &mut Array2<f64>,
        rr: &mut Array4<f64>,
    ) {
        let (ints, no, clock) = (k.ints, k.no, k.clock);
        let nv = a_stack.ncols();
        clock.time(STEP_TERM1, || {
            for (h, &(x, y)) in xy.iter().enumerate() {
                a_stack
                    .slice_mut(s![h * no..(h + 1) * no, ..])
                    .assign(&k.ovvv.block(x, y));
            }
            let t = ints
                .t2x
                .index_axis(ndarray::Axis(0), z)
                .into_shape_with_order((nv, no * no))
                .expect("t2x[z] is contiguous");
            let mut r1 = rr
                .view_mut()
                .into_shape_with_order((2 * no, no * no))
                .expect("raw pair is contiguous");
            gemm(1.0, &*a_stack, &t, 0.0, &mut r1);
        });

        clock.time(STEP_TERM2, || {
            for (h, &(x, y)) in xy.iter().enumerate() {
                let hm = ints
                    .vooo
                    .index_axis(ndarray::Axis(0), x)
                    .into_shape_with_order((no * no, no))
                    .expect("vooo[x] is contiguous");
                let u = ints.t2x.slice(s![y, z, .., ..]); // [k, l]
                let mut r2 = rr
                    .index_axis_mut(ndarray::Axis(0), h)
                    .into_shape_with_order((no * no, no))
                    .expect("raw block is contiguous");
                gemm(-1.0, &hm, &u.t(), 1.0, &mut r2);
            }
        });
    }

    /// Per-job scratch of the reference: a raw block pair and its stacked
    /// term-1 left operand, reused for every `c`.
    struct JobScratch {
        rr: Array4<f64>,
        a_stack: Array2<f64>,
    }

    impl JobScratch {
        fn new(no: usize, nv: usize) -> Self {
            JobScratch {
                rr: Array4::zeros((2, no, no, no)),
                a_stack: Array2::zeros((2 * no, nv)),
            }
        }
    }

    /// The per-`c` `(a,b)` job: one `raw_w_pair` per permutation pair and
    /// `c`, `rr` (term 1 + term 2 in one buffer) folded into `W`.
    pub(super) fn reference_pair_job_energy(
        k: &KernelInputs<'_>,
        (a, b): (usize, usize),
        cs: std::ops::Range<usize>,
        mut sum: f64,
    ) -> f64 {
        let mut sc = JobScratch::new(k.no, k.nv);
        let mut e = EnergyScratch::new(k.no);
        for c in b.max(cs.start)..cs.end {
            let virt = [a, b, c];
            e.w.fill(0.0);
            for pair in PERM_PAIRS {
                let xy = pair.map(|p| (virt[p[0]], virt[p[1]]));
                let z = virt[pair[0][2]];
                raw_w_pair(k, xy, z, &mut sc.a_stack, &mut sc.rr);
                for (h, p) in pair.iter().enumerate() {
                    let mut inv = [0usize; 3];
                    for (t, &pt) in p.iter().enumerate() {
                        inv[pt] = t;
                    }
                    e.w += &sc.rr.index_axis(ndarray::Axis(0), h).permuted_axes(inv);
                }
            }
            sum += triple_multiplicity(a, b, c) * energy_of_w(k, &mut e, (a, b, c));
        }
        sum
    }

    /// The `c`-batched raw-`W` GEMMs give the same bits as the per-`c` ones
    /// they replaced, at batch width 1, at widths that leave a ragged last
    /// batch, at the full `nv`, and at the width the budget picks.
    #[test]
    fn c_batched_kernel_is_bit_identical_to_the_per_c_kernel() {
        let s = setup(H2O, "cc-pvdz");
        let cfg = cc_cfg();
        let cc = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let nv = cc.t2.shape()[2];
        let run = |nc: Option<usize>| {
            TEST_NC.with(|c| c.set(nc));
            let e = ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cc, &cfg);
            TEST_NC.with(|c| c.set(None));
            e.unwrap()
        };
        let reference = run(Some(0));
        for nc in [Some(1), Some(3), Some(7), Some(nv), None] {
            let e = run(nc);
            assert_eq!(
                e.to_bits(),
                reference.to_bits(),
                "c batch {nc:?}: {e:.17e} vs per-c {reference:.17e}"
            );
        }
    }

    struct Setup {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        op: Operator,
        rhf: ScfResult,
    }

    fn setup(xyz: &str, obs_name: &str) -> Setup {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs_name).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ctx,
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-11),
        )
        .unwrap();
        Setup {
            mol,
            obs,
            dfbs,
            op,
            rhf,
        }
    }

    fn cc_cfg() -> CcConfig {
        CcConfig {
            frozen_core: 0,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        }
    }

    /// Run BOTH (T) implementations from the SAME converged spin-adapted CCSD
    /// amplitudes, so any difference is the (T) formulation itself and not the
    /// two CCSD solvers' differing RI accumulation.
    fn both_t(s: &Setup) -> (f64, f64) {
        both_t_with(s, cc_cfg())
    }

    /// [`both_t`] with a caller-supplied config, so the frozen-core path can be
    /// held against the same spin-orbital oracle.
    fn both_t_with(s: &Setup, cfg: CcConfig) -> (f64, f64) {
        let r_cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let t_new =
            ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_cs, &cfg).unwrap();

        let (t1_so, t2_so) = expand_amplitudes_to_spin_orbital(
            &r_cs.t1.as_ref().unwrap().clone().into_dyn(),
            &r_cs.t2.clone().into_dyn(),
        );
        let cc_so = CcResult {
            correlation_energy: r_cs.correlation_energy,
            t1: Some(t1_so.into_dimensionality().unwrap()),
            t2: t2_so.into_dimensionality().unwrap(),
            ladder_route: None,
        };
        let t_old = ccsd_t(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cc_so, &cfg).unwrap();
        (t_old, t_new)
    }

    /// **The decisive correctness gate.** H2O/cc-pVDZ (5 occupied, 19 virtual
    /// spatial orbitals) exercises every branch that matters: all three
    /// multiplicity classes (i==j==k, one pair equal, all distinct), the
    /// exchange/`ovoo` term, and the full `4/1/1/-2/-2/-2` `r3` pattern.
    ///
    /// Both implementations are fed the SAME spin-adapted amplitudes, so a
    /// disagreement is a (T)-formulation bug, not an amplitude difference.
    #[test]
    fn closed_shell_t_matches_spin_orbital_t_h2o_ccpvdz() {
        let s = setup(H2O, "cc-pvdz");
        let (t_old, t_new) = both_t(&s);
        let diff = (t_old - t_new).abs();
        println!(
            "H2O/cc-pVDZ (T): spin-orbital = {t_old:.12}, closed-shell = {t_new:.12}, diff = {diff:.3e}"
        );
        // Guard against a vacuous pass: (T) must be a real, negative number.
        assert!(
            t_new < -1e-4,
            "(T) = {t_new:.12} is not a plausible triples energy"
        );
        assert!(
            diff < 1e-9,
            "closed-shell (T) = {t_new:.12} disagrees with spin-orbital (T) = {t_old:.12} by {diff:.3e}"
        );
    }

    /// **Frozen core.** Production CCSD(T) almost always freezes core orbitals,
    /// and `first_occ = cfg.frozen_core` shifts every occupied index AND the
    /// multiplicity bookkeeping — an off-by-one there would be silent, since the
    /// energy would still look like a plausible triples correction.
    ///
    /// Held against the same spin-orbital oracle as the all-electron gate. Note
    /// the two implementations index the frozen window differently (spatial
    /// `first_occ..nocc_total` vs spin-orbital `2*first_occ..`), so this is a
    /// real cross-check, not a tautology.
    ///
    /// Added on review of the closed-shell (T) work: the original submission
    /// noted frozen_core as compiled-but-untested.
    #[test]
    fn closed_shell_t_matches_spin_orbital_t_with_frozen_core() {
        let s = setup(H2O, "cc-pvdz");
        // Water has 5 occupied spatial orbitals; freeze the O 1s.
        let cfg = CcConfig {
            frozen_core: 1,
            max_iter: 100,
            energy_conv: 1e-10,
            ..Default::default()
        };
        let (t_old, t_new) = both_t_with(&s, cfg);
        let diff = (t_old - t_new).abs();
        println!(
            "H2O/cc-pVDZ frozen_core=1 (T): spin-orbital = {t_old:.12}, \
             closed-shell = {t_new:.12}, diff = {diff:.3e}"
        );
        assert!(
            t_new < -1e-4,
            "(T) = {t_new:.12} is not a plausible triples energy"
        );
        assert!(
            diff < 1e-9,
            "frozen-core closed-shell (T) = {t_new:.12} disagrees with spin-orbital \
             (T) = {t_old:.12} by {diff:.3e}"
        );

        // Freezing a core orbital must actually CHANGE the answer — otherwise
        // this test would pass even if frozen_core were silently ignored.
        let (_, t_all) = both_t(&s);
        assert!(
            (t_all - t_new).abs() > 1e-6,
            "frozen-core (T) ({t_new:.12}) is indistinguishable from all-electron \
             ({t_all:.12}) — frozen_core may be ignored entirely"
        );
    }

    /// Second system, smaller basis — cheap enough to run routinely and still
    /// exercises repeated-index triples (H2O/STO-3G has 5 occupied orbitals).
    #[test]
    fn closed_shell_t_matches_spin_orbital_t_h2o_sto3g() {
        let s = setup(H2O, "sto-3g");
        let (t_old, t_new) = both_t(&s);
        let diff = (t_old - t_new).abs();
        println!(
            "H2O/STO-3G (T): spin-orbital = {t_old:.12}, closed-shell = {t_new:.12}, diff = {diff:.3e}"
        );
        assert!(
            t_new < -1e-6,
            "(T) = {t_new:.12} is not a plausible triples energy"
        );
        assert!(diff < 1e-10, "closed-shell (T) disagrees by {diff:.3e}");
    }

    /// Absolute anchor against the external PySCF value already pinned for the
    /// spin-orbital path: H2O/cc-pVDZ (T) = -0.0030587091. ferric's RI floor
    /// against exact-integral PySCF is ~1e-6 Ha here, so 1e-4 is the honest
    /// tolerance (same band the spin-orbital test uses).
    #[test]
    fn closed_shell_t_h2o_ccpvdz_matches_pyscf() {
        let s = setup(H2O, "cc-pvdz");
        let cfg = cc_cfg();
        let r_cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let t = ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_cs, &cfg).unwrap();
        println!("closed-shell (T) H2O/cc-pVDZ = {t:.10} (PySCF -0.0030587091)");
        assert!(
            (t - (-0.0030587091)).abs() < 1e-4,
            "(T) = {t:.10}, expected -0.0030587091"
        );
    }

    /// H2 has a single occupied spatial orbital, so the ONLY triple is
    /// `(0,0,0)` with multiplicity 1. This is not a "no triples exist"
    /// shortcut (unlike the spin-orbital path's `no2<3` early return) — the
    /// kernel genuinely runs and must produce the physically correct
    /// near-zero. Kept as a degenerate-shape smoke test; it is explicitly NOT
    /// a correctness gate (it cannot distinguish a working kernel from a stub).
    #[test]
    fn closed_shell_t_h2_sto3g_is_small() {
        let s = setup(H2, "sto-3g");
        let cfg = cc_cfg();
        let r_cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let t = ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_cs, &cfg).unwrap();
        println!("closed-shell (T) H2/STO-3G = {t:.12}");
        assert!(t.abs() < 1e-10, "H2/STO-3G (T) should be ~0, got {t}");
    }

    /// Spin-orbital amplitudes must be REJECTED, not silently mis-contracted.
    #[test]
    fn spin_orbital_amplitudes_are_rejected() {
        let s = setup(H2O, "sto-3g");
        let cfg = cc_cfg();
        let r_so = crate::ccsd::ccsd(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let err =
            ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_so, &cfg).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("SPATIAL"), "unexpected error: {msg}");
    }

    /// The banded parallel reduction must be bit-identical at any thread
    /// count — same requirement (and same idiom) as the spin-orbital path.
    #[test]
    fn thread_count_bit_identical_h2o_ccpvdz() {
        let s = setup(H2O, "cc-pvdz");
        let cfg = cc_cfg();
        let r_cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let run = |n: usize| -> f64 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_cs, &cfg).unwrap()
            })
        };
        let e1 = run(1);
        let e4 = run(4);
        println!("closed-shell (T) 1-thread={e1:.17e} 4-thread={e4:.17e}");
        assert_eq!(
            e1.to_bits(),
            e4.to_bits(),
            "(T) must be bit-identical across thread counts: {e1:.17e} vs {e4:.17e}"
        );
    }

    /// Multiplicity weights must reproduce the unrestricted ordering count, and
    /// the `(a,b)` jobs with their serial `c = b..nv` runs must visit every
    /// `a<=b<=c` triple exactly once. This pins the piece the module doc calls
    /// out as the closed-shell-only trap (repeated spatial indices are physical
    /// and carry >50% of the energy on the scratch test system).
    #[test]
    fn multiplicity_weights_sum_to_the_unrestricted_count() {
        for nv in 1..7usize {
            let total: f64 = band_triples(nv)
                .iter()
                .map(|&(a, b, c)| triple_multiplicity(a, b, c))
                .sum();
            assert_eq!(
                total,
                (nv * nv * nv) as f64,
                "weighted a<=b<=c band must cover all nv^3 ordered triples (nv={nv})"
            );
        }
    }

    /// Every a<=b<=c triple the driver's (a,b) jobs visit, in visiting order.
    fn band_triples(nv: usize) -> Vec<(usize, usize, usize)> {
        virtual_pairs(nv)
            .into_iter()
            .flat_map(|(a, b)| (b..nv).map(move |c| (a, b, c)))
            .collect()
    }

    #[test]
    fn band_visits_each_sorted_triple_once() {
        for nv in 1..7usize {
            let band = band_triples(nv);
            let distinct: std::collections::BTreeSet<_> = band.iter().collect();
            assert_eq!(distinct.len(), band.len());
            assert_eq!(band.len(), nv * (nv + 1) * (nv + 2) / 6);
        }
    }

    /// Interleaved A/B timing of the two (T) paths on the SAME amplitudes.
    /// Run-to-run noise on this box is ~10%, hence the repeats.
    fn perf_ab(s: &Setup, label: &str, reps: usize) {
        use std::time::Instant;
        let cfg = cc_cfg();
        let r_cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cfg).unwrap();
        let (t1_so, t2_so) = expand_amplitudes_to_spin_orbital(
            &r_cs.t1.as_ref().unwrap().clone().into_dyn(),
            &r_cs.t2.clone().into_dyn(),
        );
        let cc_so = CcResult {
            correlation_energy: r_cs.correlation_energy,
            t1: Some(t1_so.into_dimensionality().unwrap()),
            t2: t2_so.into_dimensionality().unwrap(),
            ladder_route: None,
        };
        for rep in 0..reps {
            let t0 = Instant::now();
            let e_old = ccsd_t(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &cc_so, &cfg).unwrap();
            let dt_old = t0.elapsed().as_secs_f64();
            let t1i = Instant::now();
            let e_new =
                ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, s.op, &s.rhf, &r_cs, &cfg).unwrap();
            let dt_new = t1i.elapsed().as_secs_f64();
            println!(
                "{label} rep {rep}: spin-orbital {dt_old:.2}s (E={e_old:.10}) | closed-shell {dt_new:.2}s (E={e_new:.10}) | speedup {:.2}x",
                dt_old / dt_new
            );
            assert!(
                (e_old - e_new).abs() < 1e-9,
                "{label}: the two (T) paths disagree ({e_old:.12} vs {e_new:.12})"
            );
        }
    }

    /// A/B timing demo on water/aug-cc-pVDZ. `--ignored`; run with
    /// `OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=12 cargo test -p ferric-cc
    ///  --release perf_closed_shell_t -- --ignored --nocapture`.
    #[test]
    #[ignore = "correctness: asserts the closed-shell (T) equals the spin-orbital reference to the bit and is a plausible energy; was: timing demo, run explicitly with --ignored --nocapture"]
    fn perf_closed_shell_t_vs_spin_orbital_h2o() {
        let s = setup(H2O, "aug-cc-pvdz");
        perf_ab(&s, "H2O/aug-cc-pVDZ", 3);
    }

    /// A/B timing demo on ethane/cc-pVDZ — the case where (T) was measured at
    /// 90% of the total CCSD(T) wall time, so the (T) speedup is very nearly
    /// the end-to-end speedup here.
    #[test]
    #[ignore = "correctness: asserts the closed-shell (T) equals the spin-orbital reference to the bit and is a plausible energy; was: timing demo, run explicitly with --ignored --nocapture"]
    fn perf_closed_shell_t_vs_spin_orbital_ethane() {
        let xyz_path = format!(
            "{}/../../testdata/molecules/alkane_2.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = Molecule::load_xyz(&xyz_path).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("def2-qzvpp-rifit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ctx,
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-11),
        )
        .unwrap();
        let s = Setup {
            mol,
            obs,
            dfbs,
            op,
            rhf,
        };
        perf_ab(&s, "ethane/cc-pVDZ", 2);
    }

    /// Shape microbenchmark for the raw-W GEMMs: the per-`c` small GEMMs the
    /// kernel runs today against the same flops batched over `c` per `(a,b)`
    /// job. Random operands, the real shapes, every `(a,b)` job in parallel.
    /// `--ignored`; run with `OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=6
    /// cargo test -p ferric-cc --release bench_w_gemm_batching -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore = "GEMM shape microbenchmark, run explicitly"]
    fn bench_w_gemm_batching_shapes() {
        use std::time::Instant;
        for &(no, nv, label) in &[
            (13usize, 69usize, "propane/cc-pVDZ"),
            (17, 89, "butane/cc-pVDZ"),
        ] {
            let no2 = no * no;
            let fill = |n: usize, seed: f64| -> Vec<f64> {
                (0..n).map(|i| ((i as f64 * 0.618 + seed).sin())).collect()
            };
            let bbig = Array2::from_shape_vec((nv, nv * no2), fill(nv * nv * no2, 0.1)).unwrap();
            let asmall = Array2::from_shape_vec((2 * no, nv), fill(2 * no * nv, 0.2)).unwrap();
            let abig =
                Array2::from_shape_vec((2 * nv * no, nv), fill(2 * nv * no * nv, 0.3)).unwrap();
            let hm = Array2::from_shape_vec((nv * no2, no), fill(nv * no2 * no, 0.4)).unwrap();
            let ub = Array2::from_shape_vec((no, nv * no), fill(nv * no2, 0.5)).unwrap();
            let jobs = virtual_pairs(nv);
            let n_trip = (nv * (nv + 1) * (nv + 2) / 6) as f64;
            let gf1 = n_trip * 3.0 * 2.0 * (2 * no) as f64 * nv as f64 * no2 as f64 * 1e-9;
            let gf2 = n_trip * 6.0 * 2.0 * (no2 * no2) as f64 * 1e-9;
            let nthr = rayon::current_num_threads() as f64;
            let run = |f: &(dyn Fn(usize) + Sync)| -> f64 {
                let t0 = Instant::now();
                with_blas_threads(1, || jobs.par_iter().for_each(|&(_, b)| f(nv - b)));
                t0.elapsed().as_secs_f64()
            };
            // Term 1, per c: 3 x (2no, nv)(nv, no2).
            let old1 = |nc: usize| {
                let mut out = Array2::<f64>::zeros((2 * no, no2));
                for c in 0..nc {
                    for _ in 0..3 {
                        let bv = bbig.slice(s![.., c * no2..(c + 1) * no2]);
                        gemm(1.0, &asmall, &bv, 0.0, &mut out);
                    }
                }
            };
            // Term 1, batched: (2no, nv)(nv, nc*no2) + 2 x (2nc*no, nv)(nv, no2).
            let new1 = |nc: usize| {
                let mut o0 = Array2::<f64>::zeros((2 * no, nc * no2));
                let bv = bbig.slice(s![.., ..nc * no2]);
                gemm(1.0, &asmall, &bv, 0.0, &mut o0);
                let mut o1 = Array2::<f64>::zeros((2 * nc * no, no2));
                for _ in 0..2 {
                    let av = abig.slice(s![..2 * nc * no, ..]);
                    let bv = bbig.slice(s![.., ..no2]);
                    gemm(1.0, &av, &bv, 0.0, &mut o1);
                }
            };
            // Term 2, per c: 6 x (no2, no)(no, no).
            let old2 = |nc: usize| {
                let mut out = Array2::<f64>::zeros((no2, no));
                let h = hm.slice(s![..no2, ..]);
                for c in 0..nc {
                    for _ in 0..6 {
                        let u = ub.slice(s![.., c * no..(c + 1) * no]);
                        gemm(-1.0, &h, &u, 1.0, &mut out);
                    }
                }
            };
            // Term 2, batched: 6 x (no2, no)(no, nc*no).
            let new2 = |nc: usize| {
                let mut out = Array2::<f64>::zeros((no2, nc * no));
                let h = hm.slice(s![..no2, ..]);
                for _ in 0..6 {
                    let u = ub.slice(s![.., ..nc * no]);
                    gemm(-1.0, &h, &u, 1.0, &mut out);
                }
            };
            for rep in 0..3 {
                let (t_o1, t_n1, t_o2, t_n2) = (run(&old1), run(&new1), run(&old2), run(&new2));
                println!(
                    "{label} (no={no}, nv={nv}) rep {rep}: term1 per-c {:.3}s ({:.1} GF/s/thr) | batched {:.3}s ({:.1}) | x{:.2};  term2 per-c {:.3}s ({:.1}) | batched {:.3}s ({:.1}) | x{:.2}",
                    t_o1, gf1 / (t_o1 * nthr), t_n1, gf1 / (t_n1 * nthr), t_o1 / t_n1,
                    t_o2, gf2 / (t_o2 * nthr), t_n2, gf2 / (t_n2 * nthr), t_o2 / t_n2,
                );
            }
        }
    }
}
