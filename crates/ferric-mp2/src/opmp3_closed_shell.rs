//! Closed-shell, spin-adapted RI route of OP-MP3: the matrices `W^(2)`,
//! `W^(3)` (SS and OS channels) and the channel energies, from dressed RI
//! factors and spatial amplitudes only.
//!
//! For a closed-shell reference (RHF, or RKS: the HF Fock matrices of the
//! reference density are then the same for both spins) the spin-blocked
//! amplitudes of [`crate::u_mp3`] are all fixed by the opposite-spin block,
//! `T_ijab = c^αβ_{iJaB}` (`c^αα_ijab = T_ijab − T_ijba`, `c^ββ = c^αα`).
//! With `D_ijab = ε_i + ε_j − ε_a − ε_b` and chemist RI integrals
//! `(pq|rs) = Σ_P B^P_pq B^P_rs`,
//!
//! ```text
//! T1 = (ia|jb) / D
//! R  = Σ_cd (ac|bd) T_ijcd + Σ_kl (ik|jl) T_klab + Z_iajb + Z_jbia
//! Z_iajb = Σ_kc [2(kc|jb) − (kj|bc)] T_ikac − Σ_kc (kc|jb) T_ikca
//!          − Σ_kc (ki|bc) T_kjac
//! T2 = R / D
//! Y^OS_ij = Σ_kab T_ikab (ja|kb),   Y^SS_ij = Σ_kab (T_ikab − T_ikba) (ja|kb)
//! W^OS_σ = ¼ (Y^OS + Y^OSᵀ),        W^SS_σ = ¼ (Y^SS + Y^SSᵀ)   (σ = α, β)
//! ```
//!
//! from `T1` for `W^(2)` and `T2` for `W^(3)`. Derivation:
//! `book/src/10-mp2/11-opmp3.md#opmp3-closed-shell-ri`; proof that every
//! piece equals the spin-orbital one: `scripts/opmp3_closed_shell_sympy.py`.
//!
//! # Contractions
//!
//! * `T1`, and `(ja|kb)` for the W matrices: one `k` at a time,
//!   `K_k[(ja), b] = B_ovᵀ B_ov[:, k, :]` (`naux·o·v²`), never the `o²v²`
//!   integral tensor.
//! * pp ladder: the pair-packed RI panels of [`crate::packed_ladder`]
//!   (closed-shell CCSD's and LinLCCD's), accumulated straight into `R`;
//!   the `a`-panel width is the soft memory knob.
//! * hh ladder: `(ik|jl)` at `[(ij),(kl)]` (`o⁴`), one GEMM into `R`.
//! * rings: one `k` at a time, `g_k = (kc|jb)`, `J_k = (kj|bc)` and
//!   `M_k = 2g_k − J_k` (each `v × ov`); for each `i`,
//!   `X = T1[i,k] M_k − T1[i,k]ᵀ g_k` (the two direct rings) and
//!   `C = T1[k,i] J_k` (the exchange ring), added into `R` as `2X` and
//!   `−2C`; `R ← ½ (R + R^swap)` (`[i,j,a,b] ↔ [j,i,b,a]`) then gives
//!   `Z_iajb + Z_jbia` on top of the pair-symmetric ladders. Three
//!   `v × v × ov` GEMMs per `(i, k)`: `6 o³v³` flops.
//!
//! # Memory
//!
//! Held for the whole stage: the MO coefficients, `B_oo` and `B_ov`, and two
//! tensor stores ([`ferric_tensors::store`]): `B_vv` as `naux` rows `P` of
//! `nv²`, and `T1` as `no²` rows `(i,j)` of `nv²`. On top, stage by stage
//! ([`cs_opmp3_memory_plan`](crate::opmp3_closed_shell::cs_opmp3_memory_plan)):
//! the RI setup (`eri3_ao` and the metric); `W^(2)`'s per-`k` scratch; `R`
//! with the hh ladder, the pp ladder (packed `τ±`, one `W` panel and its
//! `Z±` rows, unpacked straight into `R`) or the ring scratch; `T2` (`R` in
//! place) with `W^(3)`. `R` always stays in memory. `T1` is charged from
//! `W^(2)` on (it does not exist during the RI setup), the `B_vv` build band
//! only when `B_vv` is built in bands, and a recomputed `B_vv` its AO block
//! and band ([`decide_tier_dependent`]).
//!
//! When the plan does not fit, `T1` and then `B_vv` leave memory
//! ([`ferric_tensors::store::decide_all`]) and are read in panels: `T1` is
//! written once and read four times (hh ladder, `τ±` packing, two slab
//! sweeps in the rings), while `B_vv` is read once per pp block and per
//! ring `k` batch, and whole it keeps the `P` sums of the pp-ladder `W` and
//! `J_k` GEMMs whole. `B_vv` goes through [`ferric_tensors::store::Panels`]:
//! on scratch disk, or, when the disk has no room (or `storage =
//! "recompute"`), recomputed per panel from the AO integrals (each read
//! re-runs the integrals and the dressing of its band over every aux row:
//! the last resort). `T1`, an amplitude, is a
//! [`ferric_tensors::store::PanelStore`] in memory or on disk (it is written
//! by `k` columns, not by panels). The `W` panels of the pp ladder and the
//! ring kernels are never stored: they are formed per panel / per `k` on
//! every tier. Panels: `B_vv` in aux panels of `vv_rows` (the pp-ladder `W`
//! rows and the ring `J` are accumulated panel by panel; `B_vv` is built one
//! output band of `vv_rows` at a time), `T1` in pair panels of `t1_rows`
//! (the hh ladder `R += W[:, panel] T1[panel, :]`), and by single `(i,k)`
//! slabs in the rings. Those widths, the pp block and the ring `k` batch
//! ([`cs_opmp3_widths`]) are functions of the shape and the budget only,
//! never of the tier or the thread count, so memory, disk and recompute give
//! the same bits, at any thread count. On a budget where everything fits in
//! memory the panels are the full extents (one panel each). Only a budget
//! that cannot hold width 1 at the cheapest floor (both stores on disk, or
//! `B_vv` recomputed in one panel) is refused. Off memory, `B_vv` is read
//! (disk) or regenerated (recompute) `⌈nv / pp_block⌉ + ⌈no / k_batch⌉`
//! times. Each pp block runs [`crate::packed_ladder::PP_BLOCK_JOBS`] large
//! GEMM jobs, so even width 1 is parallel. The building blocks are
//! [`crate::panel_contract`] and [`crate::packed_ladder`].

use crate::mo_factors::MoPair;
use crate::opmp3::{WChannels, WMatrices};
use crate::packed_ladder::{
    pack_tau_store, packed_tau_elems, ri_ladder_bare_store_into, ri_panel_elems, ri_panel_z_elems,
    ri_store_pack_elems,
};
use crate::panel_contract::{
    aux_panels_tgemm_acc, decide_tier_dependent, dressed_factor_panels, placed,
    row_panels_gemm_acc, with_pair_slab, write_pair_column, AoRows,
};
use crate::rimp2::MO_STREAM_CHUNK;
use crate::u_mp3::{UMp3Channels, UMp3Dims, UMp3SpinReference};
use crate::u_mp3_eri::{gemm_acc, Space, SpinOrbitals};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{
    move_notice, scratch_dir, storage_policy, PanelStore, Panels, Residency, StoragePolicy,
    StoreWant, Tier,
};
use ndarray::{s, Array2, Array3, ArrayD, ArrayView2, ArrayViewMut2, IxDyn, ShapeBuilder};
use rayon::prelude::*;

/// Orbital and basis counts of a closed-shell RI OP-MP3 run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsOpmp3Shape {
    /// Active occupied spatial orbitals.
    pub no: usize,
    /// Virtual spatial orbitals.
    pub nv: usize,
    /// Basis functions.
    pub nbas: usize,
    /// Auxiliary functions.
    pub naux: usize,
}

impl CsOpmp3Shape {
    fn oovv(&self) -> usize {
        self.no
            .saturating_pow(2)
            .saturating_mul(self.nv.saturating_pow(2))
    }

    fn ovv(&self) -> usize {
        self.no.saturating_mul(self.nv.saturating_pow(2))
    }
}

/// The widths of a run. `vv_rows` and `t1_rows` k-block sums, so they set the
/// last bits; `pp_block` and `k_batch` only group whole dot products (never
/// a bit). All four are functions of (shape, budget) only
/// ([`cs_opmp3_widths`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsOpmp3Widths {
    /// pp-ladder `a`-panel width (memory only; never the bits).
    pub pp_block: usize,
    /// Aux rows per `B_vv` panel: the k-block of the pp-ladder `W` and the
    /// ring `J_k` sums over `P`, and the output band of the `B_vv` build.
    pub vv_rows: usize,
    /// `(k,l)` rows per `T1` panel: the k-block of the hh ladder.
    pub t1_rows: usize,
    /// Ring `k` per `B_vv` pass: `J_k` of this many `k` is one GEMM
    /// (`M = k_batch·no`) per `B_vv` panel, so `B_vv` is read `⌈no /
    /// k_batch⌉` times in the rings.
    pub k_batch: usize,
}

impl CsOpmp3Widths {
    /// One panel per store (the historical, all-in-memory arithmetic), all
    /// ring `k` in one `J` GEMM.
    pub fn full(shape: CsOpmp3Shape, pp_block: usize) -> Self {
        CsOpmp3Widths {
            pp_block,
            vv_rows: shape.naux.max(1),
            t1_rows: (shape.no * shape.no).max(1),
            k_batch: shape.no.max(1),
        }
    }

    /// `vv_rows` and `t1_rows` rows per panel (clamped to each store's
    /// extent).
    fn panels(shape: CsOpmp3Shape, pp_block: usize, (vv, t1): (usize, usize)) -> Self {
        let full = Self::full(shape, pp_block);
        CsOpmp3Widths {
            vv_rows: vv.clamp(1, full.vv_rows),
            t1_rows: t1.clamp(1, full.t1_rows),
            ..full
        }
    }

    fn with_pp_block(self, pp_block: usize) -> Self {
        CsOpmp3Widths { pp_block, ..self }
    }

    fn with_k_batch(self, k_batch: usize) -> Self {
        CsOpmp3Widths { k_batch, ..self }
    }
}

/// Past this many rows a disk panel buys no more GEMM efficiency (`K = 256`
/// for the `P` sums, a handful of `R` sweeps for the hh ladder), so the rest
/// of the budget goes to the pp-panel width instead.
const DISK_PANEL_ROWS_MAX: usize = 256;

/// Plan label of the `B_vv` store.
const VV_LABEL: &str = "B_vv (P|ab), rows P";
/// Plan label of the `T1` store.
const T1_LABEL: &str = "T1 (i,j)-slabs [i][j][a][b]";

/// The whole-run plan of the closed-shell RI route at `widths`, WITHOUT its
/// two stores, assuming they end at `tiers` (`[T1, B_vv]`, see below), and
/// the stores as [`StoreWant`]s in the order they leave memory: `T1` first
/// (written once, then read in four passes: hh ladder, `τ±` packing and
/// twice slab by slab in the rings), then `B_vv` (read once per pp block
/// and per ring `k` batch; recomputable). Keeping `B_vv` in memory longest
/// also keeps the `P` sums of the pp-ladder `W` and `J_k` GEMMs whole.
/// [`decide_tier_dependent`] declares them.
///
/// The tier-dependent terms: `T1` does not exist during the RI setup, so
/// the setup is credited `T1`'s charge (it is charged from `W^(2)` on);
/// the `B_vv` build holds one output band beside its panel only when it
/// is built in bands (off memory, or `vv_rows < naux`); a recomputed `B_vv`
/// holds one AO block of `vv_rows` aux rows and one dressed band whenever
/// it is read.
///
/// Excluded: O(n) vectors and the per-chunk scratch of the RI transform.
pub fn cs_opmp3_memory_plan(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
    tiers: [Tier; 2],
) -> (MemoryPlan, [StoreWant; 2]) {
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let block = widths.pp_block.clamp(1, nv.max(1));
    let kb = widths.k_batch.clamp(1, no.max(1));
    let [t1_tier, vv_tier] = tiers;
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI OP-MP3 (no={no}, nv={nv}, nbas={nbas}, naux={naux}; pp ladder \
             panel width {block}, B_vv panel {} of {naux} rows, T1 panel {} of {} rows, \
             ring k batch {kb})",
            widths.vv_rows,
            widths.t1_rows,
            no * no
        ),
    );
    let (oovv, ovv, nvv) = (shape.oovv(), shape.ovv(), nv.saturating_mul(nv));
    let a2 = naux.saturating_pow(2);
    let wants = [
        StoreWant::new(T1_LABEL, no * no, nvv, widths.t1_rows),
        StoreWant::new(VV_LABEL, naux, nvv, widths.vv_rows).recomputable(),
    ];
    plan.reserve(
        "MO coefficients (active occupied + virtual)",
        nbas.saturating_mul(no + nv),
        Lifetime::Resident,
    );
    plan.reserve(
        "dressed RI factors B_oo + B_ov",
        naux.saturating_mul(no * no + no * nv),
        Lifetime::Resident,
    );
    let vv_band = widths.vv_rows.min(naux).saturating_mul(nvv);
    if vv_tier == Tier::Recompute {
        plan.reserve(
            "B_vv recomputed per read: one AO block (P|mn) of vv_rows rows + one dressed band",
            widths
                .vv_rows
                .min(naux)
                .saturating_mul(nbas.saturating_pow(2))
                .saturating_add(vv_band),
            Lifetime::Resident,
        );
    }
    let banded = vv_tier == Tier::Disk || (vv_tier == Tier::Memory && widths.vv_rows < naux);
    plan.reserve(
        "RI setup: metric, its Cholesky factor and L^-1, then L^-1 + V + eri3_ao (P|mn) \
         (+ one B_vv output band when built in bands), less T1 (not yet formed)",
        a2.saturating_mul(3)
            .max(a2.saturating_mul(2) + naux.saturating_mul(nbas.saturating_pow(2)))
            .saturating_add(if banded { vv_band } else { 0 })
            .saturating_sub(wants[0].charged_elems(t1_tier)),
        Lifetime::Transient,
    );
    plan.reserve(
        "W^(2): per-k (ja|kb), its a<->b copy and the T1 column k",
        ovv.saturating_mul(3),
        Lifetime::Transient,
    );
    plan.reserve(
        "R + hh ladder (ik|jl): GEMM image and [(ij),(kl)] copy",
        oovv.saturating_add(no.saturating_pow(4).saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "R + pp ladder: packed tau+-, W panel and its Z+- rows, per-job packing rows",
        oovv.saturating_add(packed_tau_elems(no, nv))
            .saturating_add(ri_panel_elems(nv, block))
            .saturating_add(ri_panel_z_elems(no, nv, block))
            .saturating_add(ri_store_pack_elems(nv, block)),
        Lifetime::Transient,
    );
    plan.reserve(
        "R + rings: J of one k batch, per-k (kc|jb), (kj|bc), 2(kc|jb)-(kj|bc); per-i X, C; \
         two T1 slabs",
        oovv.saturating_add(ovv.saturating_mul(5 + kb))
            .saturating_add(nvv.saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "T2 + W^(3): per-k (ja|kb) and its a<->b copy",
        oovv.saturating_add(ovv.saturating_mul(2)),
        Lifetime::Transient,
    );
    (plan, wants)
}

/// The plan at `widths` with its stores decided under `policy` (silently,
/// [`decide_tier_dependent`]) and the residencies `[B_vv, T1]`, or the
/// refusal. `disk_free`: free scratch bytes (`None`: assumed ample).
fn decided(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
    policy: StoragePolicy,
    disk_free: Option<u64>,
    notice: &mut dyn FnMut(&StoreWant, Tier),
) -> (MemoryPlan, Result<[Residency; 2], FerricError>) {
    let (plan, r) = decide_tier_dependent(
        |t: &[Tier]| {
            let tiers = [
                t.first().copied().unwrap_or(Tier::Memory),
                t.get(1).copied().unwrap_or(Tier::Memory),
            ];
            let (plan, wants) = cs_opmp3_memory_plan(shape, widths, budget_bytes, tiers);
            (plan, wants.to_vec())
        },
        policy,
        disk_free,
        notice,
    );
    (plan, r.map(|r| [r[1], r[0]]))
}

/// The run's decision: the policy in force, the room in the scratch
/// directory, and one notice per store that left memory.
fn decided_noted(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
) -> Result<(MemoryPlan, [Residency; 2]), FerricError> {
    let free = ferric_tensors::store::scratch::free_bytes(&scratch_dir());
    let policy = storage_policy()?;
    let (plan, r) = decided(shape, widths, budget_bytes, policy, free, &mut |w, t| {
        move_notice("closed-shell RI OP-MP3", w, t)
    });
    Ok((plan, r?))
}

/// Whether `w` fits under `policy` with `B_vv` at a tier `vv_ok` accepts.
fn fits_with(
    shape: CsOpmp3Shape,
    w: CsOpmp3Widths,
    budget: usize,
    policy: StoragePolicy,
    vv_ok: impl Fn(Tier) -> bool,
) -> bool {
    decided(shape, w, budget, policy, None, &mut |_, _| {})
        .1
        .is_ok_and(|r| vv_ok(r[0].tier))
}

/// The widths of a run under `budget_bytes`, from the shape and the budget
/// alone (never the storage tier or the scratch room, so every tier computes
/// the same sums). The order buys the widest GEMMs first: the `P` sums
/// (`vv_rows`: the `K` of the pp-ladder `W` GEMMs, `naux·nv⁴`, the dominant
/// cost, and of `J_k`), then the pp block (fewer `B_vv` passes) and the ring
/// `k` batch (`J_k`'s `M`):
///
/// 1. Everything in memory at pp width 1, one `k` per `J` GEMM: one panel
///    per store (the historical route), then the widest pp width, then the
///    widest `k` batch.
/// 2. Otherwise `B_vv` whole in memory and `T1` (cheap to stream: four
///    passes) in disk panels: the widest `T1` panel at width 1, then the pp
///    width and the `k` batch.
/// 3. Otherwise both stores in disk panels of a common row count (capped at
///    [`DISK_PANEL_ROWS_MAX`]) at width 1, then the pp width and the `k`
///    batch. Below the all-disk width-1 plan everything is 1 ([`ferric_tensors::store::decide_all`]
///    may still fit it by recomputing `B_vv` in one panel).
///
/// The pp width and the `k` batch only group whole dot products, so their
/// growth never moves a bit; the panel rows do (k-blocking).
pub fn cs_opmp3_widths(shape: CsOpmp3Shape, budget_bytes: usize) -> CsOpmp3Widths {
    let grow = |base: CsOpmp3Widths, policy: StoragePolicy, vv_ok: &dyn Fn(Tier) -> bool| {
        let fit = |w: CsOpmp3Widths| fits_with(shape, w, budget_bytes, policy, vv_ok);
        let b = widest_fitting(shape.nv, |b| fit(base.with_pp_block(b)));
        let base = base.with_pp_block(b);
        let kb = widest_fitting(shape.no, |k| fit(base.with_k_batch(k)));
        base.with_k_batch(kb)
    };
    let one = |w: CsOpmp3Widths| w.with_pp_block(1).with_k_batch(1);
    let full = one(CsOpmp3Widths::full(shape, 1));
    if fits_with(shape, full, budget_bytes, StoragePolicy::Memory, |_| true) {
        return grow(full, StoragePolicy::Memory, &|_| true);
    }
    let in_mem = |t: Tier| t == Tier::Memory;
    let t1_max = (shape.no * shape.no).min(DISK_PANEL_ROWS_MAX);
    let at_t1 = |r| one(CsOpmp3Widths::panels(shape, 1, (shape.naux, r)));
    if fits_with(shape, at_t1(1), budget_bytes, StoragePolicy::Auto, in_mem) {
        let r = widest_fitting(t1_max, |r| {
            fits_with(shape, at_t1(r), budget_bytes, StoragePolicy::Auto, in_mem)
        });
        return grow(at_t1(r), StoragePolicy::Auto, &in_mem);
    }
    let at = |r| one(CsOpmp3Widths::panels(shape, 1, (r, r)));
    let max_rows = shape.naux.max(shape.no * shape.no).min(DISK_PANEL_ROWS_MAX);
    let rows = widest_fitting(max_rows, |r| {
        fits_with(shape, at(r), budget_bytes, StoragePolicy::Disk, |_| true)
    });
    grow(at(rows), StoragePolicy::Disk, &|_| true)
}

/// A run's widths, its plan with the stores declared, and where the stores
/// live (`[B_vv, T1]`), or `None` when the plan refuses (its `check()` then
/// names the terms).
#[derive(Debug, Clone)]
pub struct CsOpmp3Layout {
    /// [`cs_opmp3_widths`].
    pub widths: CsOpmp3Widths,
    /// The plan, stores included at their tier.
    pub plan: MemoryPlan,
    /// Tiers of `[B_vv, T1]`.
    pub tiers: Option<[Tier; 2]>,
}

/// [`cs_opmp3_widths`] and the store decision under `policy`, with the room
/// left in the scratch directory (a store goes to disk only if it fits there).
pub fn cs_opmp3_layout(
    shape: CsOpmp3Shape,
    budget_bytes: usize,
    policy: StoragePolicy,
) -> CsOpmp3Layout {
    let free = ferric_tensors::store::scratch::free_bytes(&scratch_dir());
    cs_opmp3_layout_with(shape, budget_bytes, policy, free)
}

/// [`cs_opmp3_layout`] with the free scratch bytes given (`None`: ample).
pub fn cs_opmp3_layout_with(
    shape: CsOpmp3Shape,
    budget_bytes: usize,
    policy: StoragePolicy,
    disk_free: Option<u64>,
) -> CsOpmp3Layout {
    let widths = cs_opmp3_widths(shape, budget_bytes);
    let (plan, r) = decided(
        shape,
        widths,
        budget_bytes,
        policy,
        disk_free,
        &mut |_, _| {},
    );
    CsOpmp3Layout {
        widths,
        plan,
        tiers: r.ok().map(|r| [r[0].tier, r[1].tier]),
    }
}

/// The pp-panel width and plan of a run under `budget_bytes` and the storage
/// policy in force ([`cs_opmp3_layout`]); the plan's `check()` refuses only
/// when even every store on disk at width 1 does not fit.
pub fn cs_opmp3_plan(shape: CsOpmp3Shape, budget_bytes: usize) -> (usize, MemoryPlan) {
    let policy = storage_policy().unwrap_or(StoragePolicy::Auto);
    let l = cs_opmp3_layout(shape, budget_bytes, policy);
    (l.widths.pp_block, l.plan)
}

/// What the closed-shell route hands back: the W matrices (both spins
/// equal), the channel energies and the bookkeeping of the run.
#[derive(Debug, Clone)]
pub struct CsOpmp3Amplitudes {
    /// `W^(2)` and `W^(3)` per spin and channel.
    pub w: WMatrices,
    /// Second-order energy by channel (`Tr W^(2)`).
    pub e2: UMp3Channels,
    /// Third-order energy by channel (`Tr W^(3)`).
    pub e3: UMp3Channels,
    /// Orbital counts (`α` and `β` equal).
    pub dims: UMp3Dims,
    /// Bytes the run pre-flighted and charged at its peak.
    pub peak_bytes: usize,
    /// The pp-ladder panel width the budget admitted.
    pub pp_block: usize,
}

/// The dressed RI factors of the run: `B_oo`, `B_ov` `(naux, p, q)` in
/// memory and `B_vv` as `(naux, nv²)` [`Panels`] of aux rows (in memory, on
/// disk, or recomputed from the AO integrals on every read).
struct RiFactors<'a> {
    b_oo: Array3<f64>,
    b_ov: Array3<f64>,
    b_vv: Panels<'a>,
}

impl<'a> RiFactors<'a> {
    /// The factors of `op`, dressed with the inverse Cholesky factor of its
    /// metric (as [`crate::mo_transform::DressedRi`], whose blocks these
    /// are bit for bit when `B_vv` is one panel). `B_vv` is
    /// [`dressed_factor_panels`] at `vv`.
    fn build(
        obs: &'a PreparedBasis,
        aux: &'a PreparedBasis,
        op: Operator,
        orbs: &SpinOrbitals,
        vv: Residency,
    ) -> Result<Self, FerricError> {
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, aux)?;
        let m = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        drop(v2c);
        let eri3 = ferric_integrals::threeindex::eri3_tensor(op, obs, aux)?;
        let (o, v) = (orbs.coeffs(Space::Occ), orbs.coeffs(Space::Vir));
        let naux = m.nrows();
        let [b_ov, b_oo]: [Array2<f64>; 2] = crate::mo_factors::dressed_mo_blocks_dense(
            eri3.view(),
            &m,
            &[MoPair::new(o, v), MoPair::new(o, o)],
            MO_STREAM_CHUNK,
        )
        .try_into()
        .expect("two pairs in, two blocks out");
        let shape3 = |b: Array2<f64>, p: usize, q: usize| {
            b.into_shape_with_order((naux, p, q))
                .expect("(naux, p*q) is contiguous")
        };
        let (no, nv) = (o.ncols(), v.ncols());
        let ao = AoRows::for_tier(eri3, vv.tier, (op, obs, aux), vv.panel_rows);
        let b_vv = dressed_factor_panels(ao, m, (v.clone(), v.clone()), VV_LABEL, vv)?;
        Ok(RiFactors {
            b_ov: shape3(b_ov, no, nv),
            b_oo: shape3(b_oo, no, no),
            b_vv,
        })
    }

    /// `B` of shape `(naux, p, q)` as the `(naux, p·q)` matrix.
    fn flat(b: &Array3<f64>) -> ArrayView2<'_, f64> {
        let (a, p, q) = b.dim();
        b.view()
            .into_shape_with_order((a, p * q))
            .expect("dressed B is standard layout")
    }

    /// `K_k[(j a), b] = (ja|kb)`, `(o·v, v)`.
    fn k_block(&self, k: usize) -> Array2<f64> {
        let (_, no, nv) = self.b_ov.dim();
        let mut out = Array2::zeros((no * nv, nv));
        gemm_acc(
            1.0,
            Self::flat(&self.b_ov).t(),
            self.b_ov.slice(s![.., k, ..]),
            &mut out.view_mut(),
        );
        out
    }
}

/// `D_ijab = ε_i + ε_j − ε_a − ε_b`.
#[inline]
fn den(eo: &[f64], ev: &[f64], i: usize, j: usize, a: usize, b: usize) -> f64 {
    eo[i] + eo[j] - ev[a] - ev[b]
}

/// Running `Y^OS` and `Y^X_ij = Σ_kab T_ikba (ja|kb)` (so `Y^SS = Y^OS − Y^X`).
struct YAccumulator {
    os: Array2<f64>,
    x: Array2<f64>,
}

impl YAccumulator {
    fn new(no: usize) -> Self {
        YAccumulator {
            os: Array2::zeros((no, no)),
            x: Array2::zeros((no, no)),
        }
    }

    /// Add the `k` terms: `tk` is `T[:, k]` as `(no, nv²)` (`[i][a][b]`),
    /// `kk` is `K_k[(ja), b]`.
    fn add(&mut self, tk: ArrayView2<'_, f64>, kk: &Array2<f64>) {
        let (no, nv) = (tk.nrows(), kk.ncols());
        let kj = kk
            .view()
            .into_shape_with_order((no, nv * nv))
            .expect("K_k is standard layout");
        let swapped = kk
            .view()
            .into_shape_with_order((no, nv, nv))
            .expect("K_k is standard layout")
            .permuted_axes([0, 2, 1])
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((no, nv * nv))
            .expect("fresh copy");
        gemm_acc(1.0, tk, kj.t(), &mut self.os.view_mut());
        gemm_acc(1.0, tk, swapped.t(), &mut self.x.view_mut());
    }

    /// The SS and OS channels (equal for both spins). With fewer than two
    /// occupied orbitals there is no same-spin pair: `W^SS = 0` exactly, as
    /// in [`crate::opmp3::w_channels`].
    fn channels(self) -> WChannels {
        let sym = |y: &Array2<f64>| (y + &y.t()) * 0.25;
        let no = self.os.nrows();
        let ss = if no < 2 {
            Array2::zeros((no, no))
        } else {
            sym(&(&self.os - &self.x))
        };
        let os = sym(&self.os);
        WChannels {
            ss: [ss.clone(), ss],
            os: [os.clone(), os],
        }
    }
}

/// `T1[j,k,a,b] = (ja|kb) / D` into a store at `r`, and `W^(2)`, one `k`
/// at a time (column `k` of `T1` is formed whole, then written as the rows
/// `(j, k)`).
fn first_order(
    ri: &RiFactors<'_>,
    eo: &[f64],
    ev: &[f64],
    r: Residency,
) -> Result<(PanelStore, WChannels), FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let mut t1 = PanelStore::new(no * no, nv * nv, T1_LABEL, &placed(no * no, nv * nv, r))?;
    let mut col = Array2::<f64>::zeros((no, nv * nv));
    let mut y = YAccumulator::new(no);
    for k in 0..no {
        let kk = ri.k_block(k);
        for j in 0..no {
            for a in 0..nv {
                for b in 0..nv {
                    col[[j, a * nv + b]] = kk[[j * nv + a, b]] / den(eo, ev, j, k, a, b);
                }
            }
        }
        y.add(col.view(), &kk);
        write_pair_column(&mut t1, no, k, col.view())?;
    }
    t1.finish_writes();
    Ok((t1, y.channels()))
}

/// `W` of the amplitudes `t`, regenerating `(ja|kb)` one `k` at a time.
fn w_of(ri: &RiFactors<'_>, t: &ArrayD<f64>) -> WChannels {
    let (no, nv) = (t.shape()[0], t.shape()[2]);
    let t3 = t
        .view()
        .into_shape_with_order((no, no, nv * nv))
        .expect("amplitudes are standard layout");
    let mut y = YAccumulator::new(no);
    for k in 0..no {
        y.add(t3.slice(s![.., k, ..]), &ri.k_block(k));
    }
    y.channels()
}

/// `(kj|bc)` for `k = k0..k1` as `[(k, j), (b, c)]`: one GEMM `B_oo[:, k0..k1,
/// :]ᵀ B_vv` per `B_vv` aux panel (one `B_vv` pass for the whole batch).
fn j_batch(ri: &mut RiFactors<'_>, (k0, k1): (usize, usize)) -> Result<Array2<f64>, FerricError> {
    let (naux, no, _) = ri.b_oo.dim();
    let nvv = ri.b_vv.cols();
    let flat = ri.b_oo.as_slice().expect("B_oo is standard layout");
    // B_oo[P, k, j] for k in the batch: rows P (stride no²), columns (k, j).
    let lhs = ArrayView2::from_shape(
        (naux, (k1 - k0) * no).strides((no * no, 1)),
        &flat[k0 * no..],
    )
    .map_err(|e| FerricError::General(format!("ring J batch: {e}")))?;
    let mut jraw = Array2::zeros(((k1 - k0) * no, nvv));
    aux_panels_tgemm_acc(lhs, &mut ri.b_vv, &mut jraw.view_mut())?;
    Ok(jraw)
}

/// The ring kernels of one `k`, each `(v, o·v)`: `g_k[c,(jb)] = (kc|jb)`,
/// `J_k[c,(jb)] = (kj|bc)` and `M_k = 2 g_k − J_k`, from `J_k`'s rows
/// `jraw` (`[j, (b, c)]`, [`j_batch`]).
fn ring_kernels(
    ri: &RiFactors<'_>,
    k: usize,
    jraw: ArrayView2<'_, f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let (_, no, nv) = ri.b_ov.dim();
    let mut g = Array2::zeros((nv, no * nv));
    gemm_acc(
        1.0,
        ri.b_ov.slice(s![.., k, ..]).t(),
        RiFactors::flat(&ri.b_ov),
        &mut g.view_mut(),
    );
    let j = jraw
        .into_shape_with_order((no, nv, nv))
        .expect("fresh")
        .permuted_axes([2, 0, 1]) // [c, j, b]
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((nv, no * nv))
        .expect("fresh copy");
    let m = &g * 2.0 - &j;
    (g, j, m)
}

/// Add `f · src[a, (l, b)]` into `R[i, l, a, b]` for every `l` (`row = true`,
/// the `R[i]` slab) or into `R[l, i, a, b]` (`row = false`), parallel over
/// the disjoint `(·,·)` slabs.
fn scatter(r: &mut [f64], no: usize, nv: usize, i: usize, row: bool, f: f64, src: &Array2<f64>) {
    let nvv = nv * nv;
    if nvv == 0 {
        return; // no virtual orbital: R is empty
    }
    let add = |l: usize, slab: &mut [f64]| {
        for a in 0..nv {
            let from = src.slice(s![a, l * nv..(l + 1) * nv]);
            for (x, &y) in slab[a * nv..(a + 1) * nv].iter_mut().zip(from.iter()) {
                *x += f * y;
            }
        }
    };
    if row {
        r[i * no * nvv..(i + 1) * no * nvv]
            .par_chunks_mut(nvv)
            .enumerate()
            .for_each(|(l, slab)| add(l, slab));
    } else {
        r.par_chunks_mut(nvv)
            .enumerate()
            .filter(|(ij, _)| ij % no == i)
            .for_each(|(ij, slab)| add(ij / no, slab));
    }
}

/// The ring terms of the residual, added into `r` as `2X − 2C` (see the
/// module notes); [`symmetrize_pairs`] then makes them `Z_iajb + Z_jbia`.
/// `T1` is read one `(i,k)` slab at a time; `J` is formed `k_batch` `k`
/// at a time ([`j_batch`]).
fn ring_terms(
    ri: &mut RiFactors<'_>,
    t1: &PanelStore,
    r: &mut ArrayD<f64>,
    k_batch: usize,
) -> Result<(), FerricError> {
    let (no, nv) = (r.shape()[0], r.shape()[2]);
    if nv == 0 {
        return Ok(());
    }
    let rs = r.as_slice_mut().expect("R is standard layout");
    let mut buf = Vec::new();
    let nvv = nv * nv;
    // One occupied: a lone k is a one-row J GEMM (a GEMV to the BLAS, its own
    // sum order), so batching would move bits; keep it per k there.
    let kb = if no < 2 { 1 } else { k_batch.clamp(1, no) };
    for k0 in (0..no).step_by(kb) {
        let k1 = (k0 + kb).min(no);
        let jb = j_batch(ri, (k0, k1))?;
        for k in k0..k1 {
            let jraw = jb.slice(s![(k - k0) * no..(k - k0 + 1) * no, ..]);
            debug_assert_eq!(jraw.ncols(), nvv);
            let (g, j, m) = ring_kernels(ri, k, jraw);
            ring_k_terms(rs, t1, (no, nv), (k, &mut buf), (&g, &j, &m))?;
        }
    }
    Ok(())
}

/// The ring terms of one `k` (see [`ring_terms`]).
fn ring_k_terms(
    rs: &mut [f64],
    t1: &PanelStore,
    (no, nv): (usize, usize),
    (k, buf): (usize, &mut Vec<f64>),
    (g, j, m): (&Array2<f64>, &Array2<f64>, &Array2<f64>),
) -> Result<(), FerricError> {
    {
        for i in 0..no {
            with_pair_slab(t1, (no, nv), (i, k), buf, |tik| {
                let mut x = Array2::zeros((nv, no * nv));
                gemm_acc(1.0, tik, m.view(), &mut x.view_mut());
                gemm_acc(-1.0, tik.t(), g.view(), &mut x.view_mut());
                scatter(rs, no, nv, i, true, 2.0, &x);
            })?;
            with_pair_slab(t1, (no, nv), (k, i), buf, |tki| {
                let mut c = Array2::zeros((nv, no * nv));
                gemm_acc(1.0, tki, j.view(), &mut c.view_mut());
                scatter(rs, no, nv, i, false, -2.0, &c);
            })?;
        }
    }
    Ok(())
}

/// `R ← ½ (R + R^swap)`, `R^swap[i,j,a,b] = R[j,i,b,a]`, in place.
fn symmetrize_pairs(r: &mut ArrayD<f64>) {
    let (no, nv) = (r.shape()[0], r.shape()[2]);
    let mut r4 = r
        .view_mut()
        .into_dimensionality::<ndarray::Ix4>()
        .expect("4-index");
    for i in 0..no {
        for j in i..no {
            for a in 0..nv {
                for b in 0..nv {
                    if i == j && b <= a {
                        continue;
                    }
                    let m = 0.5 * (r4[[i, j, a, b]] + r4[[j, i, b, a]]);
                    r4[[i, j, a, b]] = m;
                    r4[[j, i, b, a]] = m;
                }
            }
        }
    }
}

/// The hh ladder `R[(ij),(ab)] += Σ_kl (ik|jl) T[(kl),(ab)]`, one GEMM per
/// `T1` panel of `(k,l)` rows.
fn hole_ladder(
    ri: &RiFactors<'_>,
    t1: &PanelStore,
    r: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let (no, nv) = (r.shape()[0], r.shape()[2]);
    if nv == 0 {
        return Ok(());
    }
    let b = RiFactors::flat(&ri.b_oo);
    let mut img = Array2::zeros((no * no, no * no)); // [(ik), (jl)]
    gemm_acc(1.0, b.t(), b, &mut img.view_mut());
    let w = img
        .into_shape_with_order((no, no, no, no))
        .expect("fresh")
        .permuted_axes([0, 2, 1, 3])
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((no * no, no * no))
        .expect("fresh copy");
    let mut rm: ArrayViewMut2<f64> = r
        .view_mut()
        .into_shape_with_order((no * no, nv * nv))
        .expect("standard layout");
    row_panels_gemm_acc(w.view(), t1, &mut rm)
}

/// `T2 = R / D` from `T1`: the MP3 doubles residual, closed-shell spin-adapted.
fn second_order(
    ri: &mut RiFactors<'_>,
    t1: &PanelStore,
    eo: &[f64],
    ev: &[f64],
    widths: CsOpmp3Widths,
) -> Result<ArrayD<f64>, FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let mut r = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    hole_ladder(ri, t1, &mut r)?;
    {
        let (tp, tm) = pack_tau_store(t1, no, nv)?;
        ri_ladder_bare_store_into(
            &mut ri.b_vv,
            (no, nv),
            (&tp, &tm),
            widths.pp_block,
            r.as_slice_mut().expect("R is standard layout"),
        )?;
    }
    ring_terms(ri, t1, &mut r, widths.k_batch)?;
    symmetrize_pairs(&mut r);
    let mut r4 = r
        .view_mut()
        .into_dimensionality::<ndarray::Ix4>()
        .expect("4-index");
    for i in 0..no {
        for j in 0..no {
            for a in 0..nv {
                for b in 0..nv {
                    r4[[i, j, a, b]] /= den(eo, ev, i, j, a, b);
                }
            }
        }
    }
    Ok(r)
}

/// The channel energies `(Tr W^SS_α, Tr W^SS_β, Tr W^OS_α + Tr W^OS_β)`.
fn channel_traces(w: &WChannels) -> UMp3Channels {
    let tr = |m: &Array2<f64>| m.diag().sum();
    UMp3Channels {
        aa: tr(&w.ss[0]),
        bb: tr(&w.ss[1]),
        ab: tr(&w.os[0]) + tr(&w.os[1]),
    }
}

/// The inputs of a run: bases, operator, the active orbitals and their counts.
struct CsRun<'a> {
    obs: &'a PreparedBasis,
    aux: &'a PreparedBasis,
    op: Operator,
    orbs: SpinOrbitals,
    shape: CsOpmp3Shape,
    frozen_core: usize,
}

impl<'a> CsRun<'a> {
    fn new(
        obs: &'a PreparedBasis,
        aux: &'a PreparedBasis,
        op: Operator,
        spin: UMp3SpinReference<'_>,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        let orbs = crate::u_mp3::spin_orbitals(spin.mos, spin.eps, spin.nocc, frozen_core)?;
        let shape = CsOpmp3Shape {
            no: orbs.n(Space::Occ),
            nv: orbs.n(Space::Vir),
            nbas: obs.nbasis(),
            naux: aux.nbasis(),
        };
        Ok(CsRun {
            obs,
            aux,
            op,
            orbs,
            shape,
            frozen_core,
        })
    }

    /// The amplitude stage at `widths` with `B_vv` and `T1` at `res`.
    fn run(
        &self,
        widths: CsOpmp3Widths,
        res: [Residency; 2],
        peak_bytes: usize,
    ) -> Result<CsOpmp3Amplitudes, FerricError> {
        let shape = self.shape;
        let mut ri = RiFactors::build(self.obs, self.aux, self.op, &self.orbs, res[0])?;
        let (eo, ev) = (&self.orbs.e_occ, &self.orbs.e_vir);
        let (t1, w2) = first_order(&ri, eo, ev, res[1])?;
        let t2 = second_order(&mut ri, &t1, eo, ev, widths)?;
        drop(t1);
        let w3 = w_of(&ri, &t2);
        Ok(CsOpmp3Amplitudes {
            e2: channel_traces(&w2),
            e3: channel_traces(&w3),
            w: WMatrices { w2, w3 },
            dims: UMp3Dims {
                no_a: shape.no,
                no_b: shape.no,
                nv_a: shape.nv,
                nv_b: shape.nv,
                nbas: shape.nbas,
                naux: shape.naux,
                frozen_core: self.frozen_core,
            },
            peak_bytes,
            pp_block: widths.pp_block,
        })
    }
}

/// `W^(2)`, `W^(3)` and the channel energies of a closed-shell reference
/// (one spin's semicanonical orbitals `spin`, used for both), from RI
/// factors of `aux`.
///
/// Pre-flighted against the resolved budget (and the global pool, if one is
/// installed) and the room in the scratch directory, before the first large
/// allocation ([`cs_opmp3_widths`], [`decide_tier_dependent`]): `T1` and
/// then `B_vv` go to scratch disk (`B_vv` recomputed when the disk has no
/// room) when the in-memory plan does not fit, and only a budget below the
/// cheapest width-1 floor is refused.
pub fn cs_opmp3_w(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    op: Operator,
    spin: UMp3SpinReference<'_>,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<CsOpmp3Amplitudes, FerricError> {
    let run = CsRun::new(obs, aux, op, spin, frozen_core)?;
    let shape = run.shape;
    let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    let budget =
        ferric_core::memory::pool::global().map_or(budget, |p| budget.min(p.available_bytes()));
    let widths = cs_opmp3_widths(shape, budget);
    let (plan, res) = decided_noted(shape, widths, budget)?;
    let peak = plan.peak_bytes();
    let _charge = crate::rimp2::charge_mo_side(plan.label(), peak)?;
    if widths.pp_block < shape.nv {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell RI OP-MP3 pp-ladder panel",
            widths.pp_block,
            shape.nv,
            budget,
            "narrower panels rebuild (ac|bd) in more, smaller GEMMs; same energy",
        );
    }
    if widths != CsOpmp3Widths::full(shape, widths.pp_block) {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell RI OP-MP3 B_vv / T1 panel rows",
            widths.vv_rows.min(widths.t1_rows),
            shape.naux.max(shape.no * shape.no),
            budget,
            "the P and (kl) sums are k-blocked by the panels: the last digits follow the \
             budget, never the storage tier",
        );
    }
    run.run(widths, [res[0], res[1]], peak)
}

/// [`cs_opmp3_w`] at fixed `widths` with `B_vv` and `T1` at `tiers`, without
/// a budget, a plan or a pool charge (`peak_bytes` is 0): the hook the
/// memory == disk tests drive. The same widths give the same bits on any
/// tiers.
pub fn cs_opmp3_w_at(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    op: Operator,
    spin: UMp3SpinReference<'_>,
    frozen_core: usize,
    widths: CsOpmp3Widths,
    tiers: [Tier; 2],
) -> Result<CsOpmp3Amplitudes, FerricError> {
    let run = CsRun::new(obs, aux, op, spin, frozen_core)?;
    let res = |tier, panel_rows| Residency { tier, panel_rows };
    run.run(
        widths,
        [res(tiers[0], widths.vv_rows), res(tiers[1], widths.t1_rows)],
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: CsOpmp3Shape = CsOpmp3Shape {
        no: 6,
        nv: 40,
        nbas: 50,
        naux: 120,
    };

    fn layout(
        w: CsOpmp3Widths,
        budget: usize,
        policy: StoragePolicy,
    ) -> (MemoryPlan, Result<[Residency; 2], FerricError>) {
        decided(SHAPE, w, budget, policy, None, &mut |_, _| {})
    }

    fn peak(w: CsOpmp3Widths, policy: StoragePolicy) -> usize {
        layout(w, usize::MAX, policy).0.peak_bytes()
    }

    fn tiers(budget: usize, policy: StoragePolicy) -> CsOpmp3Layout {
        cs_opmp3_layout_with(SHAPE, budget, policy, None)
    }

    fn narrowest(w: CsOpmp3Widths) -> CsOpmp3Widths {
        w.with_pp_block(1).with_k_batch(1)
    }

    /// In memory the pp panel width and the ring `k` batch are the soft
    /// knobs: the widest that fit, with one panel per store (the historical
    /// arithmetic).
    #[test]
    fn in_memory_the_pp_width_shrinks_with_the_budget() {
        let full = peak(CsOpmp3Widths::full(SHAPE, SHAPE.nv), StoragePolicy::Memory);
        let one = peak(
            narrowest(CsOpmp3Widths::full(SHAPE, 1)),
            StoragePolicy::Memory,
        );
        assert!(
            one < full,
            "width 1 ({one}) must need less than width nv ({full})"
        );
        assert_eq!(
            cs_opmp3_widths(SHAPE, full),
            CsOpmp3Widths::full(SHAPE, SHAPE.nv)
        );
        let mid = cs_opmp3_widths(SHAPE, (one + full) / 2);
        assert_eq!(
            (mid.vv_rows, mid.t1_rows),
            (SHAPE.naux, SHAPE.no * SHAPE.no)
        );
        assert!(mid.pp_block > 1 && mid.pp_block < SHAPE.nv, "{mid:?}");
        let l = tiers((one + full) / 2, StoragePolicy::Auto);
        assert_eq!(l.tiers, Some([Tier::Memory, Tier::Memory]));
        assert!(l.plan.check().is_ok());
    }

    /// `T1` is not charged in the RI setup (it does not exist yet), and a
    /// whole `B_vv` in memory is not charged a build band.
    #[test]
    fn setup_charges_neither_t1_nor_a_band_for_a_whole_b_vv() {
        let w = CsOpmp3Widths::full(SHAPE, 1);
        let mm = [Tier::Memory, Tier::Memory];
        let (plan, _) = cs_opmp3_memory_plan(SHAPE, w, usize::MAX, mm);
        let setup = plan
            .reservations()
            .iter()
            .find(|r| r.label.starts_with("RI setup"))
            .expect("setup term")
            .elems;
        let a2 = SHAPE.naux * SHAPE.naux;
        let eri = (3 * a2).max(2 * a2 + SHAPE.naux * SHAPE.nbas * SHAPE.nbas);
        assert_eq!(setup, eri - SHAPE.oovv());
        let banded = CsOpmp3Widths::panels(SHAPE, 1, (7, 7));
        let (plan, _) = cs_opmp3_memory_plan(SHAPE, banded, usize::MAX, mm);
        let setup_banded = plan
            .reservations()
            .iter()
            .find(|r| r.label.starts_with("RI setup"))
            .expect("setup term")
            .elems;
        assert_eq!(setup_banded, eri + 7 * SHAPE.nv * SHAPE.nv - SHAPE.oovv());
    }

    /// Where the pp ladder sets the peak, `T1` leaves memory first and
    /// `B_vv` stays whole (one panel: the `P` sums stay whole GEMMs).
    #[test]
    fn t1_leaves_memory_before_b_vv() {
        let shape = CsOpmp3Shape {
            no: 10,
            nv: 40,
            nbas: 45,
            naux: 100,
        };
        let w = CsOpmp3Widths::full(shape, 1).with_k_batch(1);
        let one = decided(
            shape,
            w,
            usize::MAX,
            StoragePolicy::Memory,
            None,
            &mut |_, _| {},
        )
        .0
        .peak_bytes();
        let l = cs_opmp3_layout_with(shape, one - 1, StoragePolicy::Auto, None);
        assert!(l.plan.check().is_ok(), "{}", l.plan.report());
        assert_eq!(l.tiers, Some([Tier::Memory, Tier::Disk]), "{l:?}");
        assert_eq!(l.widths.vv_rows, shape.naux);
        assert!(l.widths.t1_rows < shape.no * shape.no, "{l:?}");
    }

    /// Below the in-memory minimum the stores leave memory and `B_vv` stays
    /// whole; lower, both go to disk in panels; the refusal comes only below
    /// the all-disk (or recomputed) width-1 plan; the widths never depend on
    /// the policy.
    #[test]
    fn stores_go_to_disk_before_a_refusal() {
        let one = peak(
            narrowest(CsOpmp3Widths::full(SHAPE, 1)),
            StoragePolicy::Memory,
        );
        // Here the RI setup (eri3) sets the peak: T1 leaving memory cannot
        // help it, so B_vv goes to disk panels as well.
        let l = tiers(one - 1, StoragePolicy::Auto);
        assert!(l.plan.check().is_ok(), "{}", l.plan.report());
        assert_eq!(l.tiers, Some([Tier::Disk, Tier::Disk]), "{l:?}");
        assert!(tiers(one - 1, StoragePolicy::Memory).tiers.is_none());

        let floor_w = narrowest(CsOpmp3Widths::panels(SHAPE, 1, (1, 1)));
        let floor = peak(floor_w, StoragePolicy::Disk);
        let l = tiers(floor, StoragePolicy::Auto);
        assert_eq!(l.widths.vv_rows.min(l.widths.t1_rows), 1, "{l:?}");
        assert_eq!(l.tiers, Some([Tier::Disk, Tier::Disk]));
        assert!(l.plan.peak_bytes() <= floor);
        let l = tiers(floor - 1, StoragePolicy::Auto);
        assert!(l.tiers.is_none() && l.plan.check().is_err());
        // Recomputing B_vv holds an AO block and a band on every read.
        let (plan, r) = layout(floor_w, usize::MAX, StoragePolicy::Recompute);
        assert_eq!(
            r.expect("fits").map(|r| r.tier),
            [Tier::Recompute, Tier::Disk]
        );
        assert!(plan
            .reservations()
            .iter()
            .any(|r| r.label.starts_with("B_vv recomputed")));

        for b in [floor, (floor + one) / 2, one - 1, one, usize::MAX] {
            let w = tiers(b, StoragePolicy::Auto).widths;
            assert_eq!(w, tiers(b, StoragePolicy::Disk).widths);
            assert_eq!(w, cs_opmp3_widths(SHAPE, b));
        }
    }
}
