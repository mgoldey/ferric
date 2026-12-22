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
//! * pp ladder: the pair-packed RI panels of [`ferric_tensors::contract::ladder`]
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
//! Held for the whole stage: the MO coefficients, `B_oo` and `B_ov`, and the
//! tensor stores ([`ferric_tensors::store`]): `B_vv` as `naux` rows `P` of
//! `nv²`; `T1` and the residual `R` as `no²` rows `(i,j)` of `nv²`. On top,
//! stage by stage
//! ([`cs_opmp3_memory_plan`](crate::opmp3_closed_shell::cs_opmp3_memory_plan)):
//!
//! 1. RI setup: the metric; the AO rows held at once (`ao_rows`: the dense
//!    `eri3`, or integral-direct blocks), one chunk of MO rows and the `B_vv`
//!    rows dressed per pass over them (`build_rows`).
//! 2. `W^(2)`'s per-`k` scratch, `T1` written column by column.
//! 3. The pp ladder: packed `τ±`, one `W` panel of `pp_rows` packed pairs and
//!    its `Z±` rows. When `R` is formed whole it is unpacked straight into
//!    `R`; otherwise `Z±` becomes a store of its own
//!    ([`ferric_tensors::contract::ladder::PackedLadder`], half of `R`), and neither `R`
//!    nor a panel of it is held here.
//! 4. `R`, a panel of `r_occ` first indices `i` at a time: hh ladder, `Z±`
//!    and rings of those `(i, j)` slabs. Every panel re-reads `T1` twice, `Z±`
//!    once and `B_vv` `⌈no / k_batch⌉` times, and re-forms the ring kernels
//!    (`4 naux·no²·nv²` flops, against `6 no³·nv³` for the rings themselves,
//!    whose work is divided among the panels, not repeated).
//! 5. `W^(3)`: column `k` of `T2 = ½(R + R^swap)/D` is formed from the slabs
//!    `(i,k)` and `(k,i)` of `R`; `T2` is never stored.
//!
//! When the plan does not fit, the stores leave memory
//! ([`ferric_tensors::store::decide_all`]): `T1` first, then `R` and `Z±`
//! (when `R` is formed in panels), last `B_vv`, which is read once per pp
//! block as well. `B_vv` goes through [`ferric_tensors::store::Panels`]: on
//! scratch disk, or, when the disk has no room (or `storage = "recompute"`),
//! recomputed per panel from the AO integrals (each read re-runs the integrals
//! and the dressing of its panel over every aux row: the last resort). The
//! others are [`ferric_tensors::store::PanelStore`]s in memory or on disk. The
//! `W` panels of the pp ladder and the ring kernels are never stored.
//!
//! Every width ([`CsOpmp3Widths`](crate::opmp3_closed_shell::CsOpmp3Widths)) is a
//! function of the shape and the numeric budget only, never of the tier or the
//! thread count, so memory, disk and recompute give the same bits, at any
//! thread count (`placed_widths` records the runs whose free memory does not
//! hold those widths). Sums over aux rows run in blocks of [`GEMM_K_BLOCK`]
//! rows, so panels of whole blocks give the same bits at any width. On a budget where everything fits in memory the panels are the full
//! extents (one panel each). Only a budget below the narrowest plan with every
//! store out of memory is refused; `τ±` (about half of `R`) dominates that
//! floor. The building blocks are [`crate::panel_contract`],
//! [`ferric_tensors::contract::panels`] and [`ferric_tensors::contract::ladder`].

use crate::mo_factors::MoPair;
use crate::opmp3::{WChannels, WMatrices};
use crate::panel_contract::{dressed_blocks_from, dressed_factor_panels_built, AoRows};
use crate::rimp2::MO_STREAM_CHUNK;
use crate::u_mp3::{UMp3Channels, UMp3Dims, UMp3SpinReference};
use crate::u_mp3_eri::{Space, SpinOrbitals};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::contract::ladder::{
    ladder_block_elems, npair, pack_tau_store, packed_tau_elems, ri_ladder_store_rows_into,
    PackedLadder,
};
use ferric_tensors::contract::panels::{
    aux_panels_tgemm_acc, form_rows, gemm_acc, row_panels_gemm_acc, with_pair_slab,
    write_pair_column,
};
use ferric_tensors::einsum::GEMM_K_BLOCK;
use ferric_tensors::store::{
    decide_tier_dependent, move_notice, placed, scratch_dir, storage_policy, PanelStore, Panels,
    Residency, StoragePolicy, StoreWant, Tier,
};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayViewMut2, ShapeBuilder};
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

/// The widths of a run, functions of (shape, budget) only
/// ([`cs_opmp3_widths`]). The sums over the rows of `B_vv` and `T1` are cut in
/// fixed blocks of [`GEMM_K_BLOCK`], and `vv_rows` and `t1_rows` are multiples
/// of it, or all the rows, wherever the budget holds a block: they then move
/// no bits, and a narrower panel cuts the blocks. `pp_rows`, `r_occ` and
/// `k_batch` cut GEMMs by rows or columns, which may round the last bit
/// differently. `ao_rows` and `build_rows` never move one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsOpmp3Widths {
    /// Packed pairs `(a, b ≥ a)` per `W` panel of the pp ladder.
    pub pp_rows: usize,
    /// Aux rows per `B_vv` panel: the rows of the pp-ladder `W` and the ring
    /// `J_k` sums over `P` held at once.
    pub vv_rows: usize,
    /// `(k,l)` rows per `T1` panel: those of the hh-ladder sum held at once.
    pub t1_rows: usize,
    /// Ring `k` per `B_vv` pass: `J_k` of this many `k` is one GEMM
    /// (`M = k_batch·no`) per `B_vv` panel, so `B_vv` is read `⌈no /
    /// k_batch⌉` times in the rings of each residual panel.
    pub k_batch: usize,
    /// First indices `i` of the residual `R[i, j]` formed at once; `no`
    /// forms it whole.
    pub r_occ: usize,
    /// AO aux rows `(P|μν)` held at once in the RI setup; `naux` holds the
    /// dense tensor, fewer are integral-direct blocks.
    pub ao_rows: usize,
    /// `B_vv` aux rows dressed per pass over the AO rows (a stored `B_vv`).
    pub build_rows: usize,
}

/// `rows` of `full` as whole summation blocks: all of them, a multiple of
/// [`GEMM_K_BLOCK`], or (fewer than one block) `rows` themselves.
fn whole_blocks(rows: usize, full: usize) -> usize {
    match rows {
        r if r >= full => full.max(1),
        r if r >= GEMM_K_BLOCK => r - r % GEMM_K_BLOCK,
        r => r.max(1),
    }
}

impl CsOpmp3Widths {
    /// One panel per tensor: the all-in-memory arithmetic.
    pub fn full(shape: CsOpmp3Shape) -> Self {
        let naux = shape.naux.max(1);
        CsOpmp3Widths {
            pp_rows: npair(shape.nv).max(1),
            vv_rows: naux,
            t1_rows: (shape.no * shape.no).max(1),
            k_batch: shape.no.max(1),
            r_occ: shape.no.max(1),
            ao_rows: naux,
            build_rows: naux,
        }
    }

    /// `vv_rows` and `t1_rows` rows per panel (clamped to each store's
    /// extent), the residual in panels of `r_occ`, and every width that only
    /// one stage holds at its minimum ([`narrowest`](Self::narrowest)).
    fn panels(shape: CsOpmp3Shape, (vv, t1): (usize, usize), r_occ: usize) -> Self {
        let full = Self::full(shape);
        CsOpmp3Widths {
            vv_rows: whole_blocks(vv, full.vv_rows),
            t1_rows: whole_blocks(t1, full.t1_rows),
            r_occ: r_occ.clamp(1, full.r_occ),
            ..full
        }
        .narrowest(shape)
    }

    /// These panels with the pp block, the ring `k` batch and the RI setup
    /// at their minimum.
    fn narrowest(self, shape: CsOpmp3Shape) -> Self {
        CsOpmp3Widths {
            k_batch: 1,
            build_rows: self.vv_rows,
            ..self
        }
        .with_pp_rows(shape, 1)
        .with_ao_rows(shape, 1)
    }

    /// `rows` packed pairs per pp block, at least [`PP_ROWS_MIN`] (or `nv`).
    fn with_pp_rows(self, shape: CsOpmp3Shape, rows: usize) -> Self {
        CsOpmp3Widths {
            pp_rows: rows.max(PP_ROWS_MIN.min(shape.nv)).max(1),
            ..self
        }
    }

    /// `rows` AO rows at once, at least [`AO_ROWS_MIN`] (or `naux`).
    fn with_ao_rows(self, shape: CsOpmp3Shape, rows: usize) -> Self {
        CsOpmp3Widths {
            ao_rows: rows.max(AO_ROWS_MIN.min(shape.naux)).max(1),
            ..self
        }
    }

    /// Whether the residual is formed in more than one panel.
    fn r_in_panels(&self, no: usize) -> bool {
        self.r_occ < no
    }
}

/// Past this many rows a disk panel buys no more GEMM efficiency (`K = 256`
/// for the `P` sums, a handful of `R` sweeps for the hh ladder), so the rest
/// of the budget goes to the pp-panel width instead.
const DISK_PANEL_ROWS_MAX: usize = 256;

/// With `B_vv` on disk too, the panel rows taken before the pp block grows:
/// most of the GEMM efficiency of [`DISK_PANEL_ROWS_MAX`], and the memory
/// saved buys fewer passes over `B_vv`. What the pp block leaves over widens
/// them again.
const DISK_PANEL_ROWS_FIRST: usize = 64;

/// The pp block (packed pairs) that must be left for `B_vv` and `T1` panels of
/// a whole summation block: those cost at most `2 (64 + 64)` rows of the pp
/// block's size over panels of [`DISK_PANEL_ROWS_FIRST`], so at most a quarter
/// more passes over `B_vv`.
const PP_ROWS_FOR_WHOLE_BLOCKS: usize = 1024;

/// The narrowest pp block (packed pairs; `nv` when that is fewer). Each block
/// costs a pass over `B_vv`.
const PP_ROWS_MIN: usize = 128;

/// The fewest AO aux rows per integral-direct block of the RI setup: shells
/// cut by a block edge are computed twice.
const AO_ROWS_MIN: usize = 16;

/// Plan label of the `B_vv` store.
const VV_LABEL: &str = "B_vv (P|ab), rows P";
/// Plan label of the `T1` store.
const T1_LABEL: &str = "T1 (i,j)-slabs [i][j][a][b]";
/// Plan label of the residual store.
const R_LABEL: &str = "residual R (i,j)-slabs [i][j][a][b]";
/// Plan label of the packed pp ladder (only when `R` is formed in panels).
const Z_LABEL: &str = "pp ladder Z+- packed, rows (a<=b)";

/// Where the stores of a run live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsOpmp3Tiers {
    /// `B_vv`.
    pub b_vv: Tier,
    /// `T1` (memory or disk).
    pub t1: Tier,
    /// The residual `R` (memory or disk).
    pub r: Tier,
    /// The packed pp ladder `Z±` (memory or disk); unused when `R` is formed
    /// whole.
    pub z: Tier,
}

impl CsOpmp3Tiers {
    /// Every store in memory.
    pub const MEMORY: Self = CsOpmp3Tiers {
        b_vv: Tier::Memory,
        t1: Tier::Memory,
        r: Tier::Memory,
        z: Tier::Memory,
    };

    /// From the tiers of the wants of [`cs_opmp3_memory_plan`], in their
    /// order (missing ones in memory); `Z±` is among them only when `R` is
    /// formed in panels.
    fn of_wants(tiers: &[Tier], z_wanted: bool) -> Self {
        let at = |k: usize| tiers.get(k).copied().unwrap_or(Tier::Memory);
        CsOpmp3Tiers {
            t1: at(0),
            r: at(1),
            z: if z_wanted { at(2) } else { Tier::Memory },
            b_vv: at(if z_wanted { 3 } else { 2 }),
        }
    }
}

/// The stores of a run as built.
#[derive(Debug, Clone, Copy)]
struct Stores {
    b_vv: Residency,
    t1: Residency,
    r: Residency,
    z: Residency,
}

impl Stores {
    fn at(widths: CsOpmp3Widths, tiers: CsOpmp3Tiers) -> Self {
        let res = |tier, panel_rows| Residency { tier, panel_rows };
        Stores {
            b_vv: res(tiers.b_vv, widths.vv_rows),
            t1: res(tiers.t1, widths.t1_rows),
            // R is written by panels of r_occ and read back by single slabs.
            r: res(tiers.r, 1),
            // PackedLadder fixes its own panel.
            z: res(tiers.z, 1),
        }
    }
}

/// Elements of the RI setup beside the metric's own factorization: `m`, the
/// AO rows, and the larger of the `B_ov`/`B_oo` pass and the `B_vv` build.
fn setup_elems(shape: CsOpmp3Shape, widths: CsOpmp3Widths, vv_tier: Tier) -> usize {
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let (nvv, ov) = (nv.saturating_mul(nv), no.saturating_mul(no + nv));
    let chunk = MO_STREAM_CHUNK.min(naux);
    let held = ao_rows_held(shape, widths, vv_tier);
    // MO rows of a chunk, plus those of the block being copied into it.
    let part = held.min(chunk);
    let ov_pass = (chunk + part)
        .saturating_mul(ov)
        .saturating_add(part.saturating_mul(no.saturating_mul(nbas)));
    let vv_build = if vv_tier == Tier::Recompute {
        0 // produced on every read, not here
    } else {
        let whole = vv_tier == Tier::Memory && widths.vv_rows >= naux;
        let band = if whole {
            0
        } else {
            widths.build_rows.min(naux)
        };
        (mo_chunk_rows(naux, held) + band).saturating_mul(nvv)
    };
    naux.saturating_pow(2)
        .saturating_add(held.saturating_mul(nbas.saturating_pow(2)))
        .saturating_add(ov_pass.max(vv_build))
}

/// AO aux rows held at once: the dense tensor, or one integral-direct block.
fn ao_rows_held(shape: CsOpmp3Shape, widths: CsOpmp3Widths, vv_tier: Tier) -> usize {
    if vv_tier != Tier::Recompute && widths.ao_rows >= shape.naux {
        shape.naux
    } else {
        AoRows::direct_rows(widths.ao_rows, shape.naux)
    }
}

/// MO rows alive while one `B_vv` chunk is transformed from `held` AO rows at
/// a time: the chunk, and the block being copied into it when it takes
/// several.
fn mo_chunk_rows(naux: usize, held: usize) -> usize {
    let chunk = MO_STREAM_CHUNK.min(naux);
    chunk + if held < chunk { held } else { 0 }
}

/// The whole-run plan of the closed-shell RI route at `widths`, WITHOUT its
/// stores, assuming they end at `tiers` (parallel to the wants; missing ones
/// in memory), and the stores as [`StoreWant`]s in the order they leave
/// memory: `T1` (written once, read by the hh ladder, the `τ±` packing and
/// slab by slab in the rings), then, when `R` is formed in panels, `R`
/// (written once, read slab by slab for `W^(3)`) and the packed pp ladder
/// (written once, read once per `R` panel), then `B_vv` (read once per pp
/// block and per ring `k` batch; recomputable). An `R` formed whole stays in
/// memory: its one panel is all of it. [`decide_tier_dependent`] declares
/// them.
///
/// The tier-dependent terms: a store is charged for the whole run, so a stage
/// that ends before the store exists is credited its charge (`T1`, `R` and
/// `Z±` in the RI setup and, off memory, `B_vv`'s read panels; `R` and `Z±`
/// in `W^(2)`; `R` in the pp stage that comes before it, where also the read
/// panels of a `T1` on disk are idle). An `R` on disk holds the panel being
/// formed, a recomputed `B_vv` its producer's scratch for the whole run.
///
/// Excluded: O(n) vectors, the per-thread half-transforms of the RI setup and
/// the BLAS's own packing buffers.
pub fn cs_opmp3_memory_plan(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
    tiers: &[Tier],
) -> (MemoryPlan, Vec<StoreWant>) {
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let kb = widths.k_batch.clamp(1, no.max(1));
    let in_panels = widths.r_in_panels(no);
    let at = CsOpmp3Tiers::of_wants(tiers, in_panels);
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI OP-MP3 (no={no}, nv={nv}, nbas={nbas}, naux={naux}; pp ladder \
             panel {} of {} packed pairs, B_vv panel {} of {naux} rows, T1 panel {} of {} \
             rows, residual panel {} of {no}, ring k batch {kb}, AO rows {} of {naux})",
            widths.pp_rows,
            npair(nv),
            widths.vv_rows,
            widths.t1_rows,
            no * no,
            widths.r_occ,
            widths.ao_rows,
        ),
    );
    let (ovv, nvv) = (shape.ovv(), nv.saturating_mul(nv));
    let a2 = naux.saturating_pow(2);

    let t1 = StoreWant::new(T1_LABEL, no * no, nvv, widths.t1_rows);
    let mut r = StoreWant::new(R_LABEL, no * no, nvv, 1);
    r.movable = in_panels;
    let z = in_panels
        .then(|| StoreWant::new(Z_LABEL, npair(nv), no * no, PackedLadder::panel_rows(nv)));
    let vv = StoreWant::new(VV_LABEL, naux, nvv, widths.vv_rows).recomputable();
    let t1_charge = t1.charged_elems(at.t1);
    let r_charge = r.charged_elems(at.r);
    let rz_charge = r_charge.saturating_add(z.as_ref().map_or(0, |z| z.charged_elems(at.z)));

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
    let mut unborn = t1_charge.saturating_add(rz_charge);
    if at.b_vv == Tier::Recompute {
        let held = ao_rows_held(shape, widths, at.b_vv);
        let producer = a2
            .saturating_add(held.saturating_mul(nbas.saturating_pow(2)))
            .saturating_add(
                (mo_chunk_rows(naux, held) + widths.vv_rows.min(naux)).saturating_mul(nvv),
            );
        plan.reserve(
            "B_vv recomputed per read: L^-1, one AO block (P|mn), a chunk of MO rows and one \
             dressed panel",
            producer,
            Lifetime::Resident,
        );
        unborn = unborn.saturating_add(producer);
    }
    if at.b_vv == Tier::Disk {
        unborn = unborn.saturating_add(vv.charged_elems(Tier::Disk));
    }
    plan.reserve(
        "RI setup: metric and its Cholesky factor, then L^-1 + AO rows (P|mn) + a chunk of MO \
         rows (+ the B_vv rows being built, unless they become the store), less the stores not \
         yet formed",
        a2.saturating_mul(3)
            .max(setup_elems(shape, widths, at.b_vv))
            .saturating_sub(unborn),
        Lifetime::Transient,
    );
    plan.reserve(
        "W^(2): per-k (ja|kb), its a<->b copy and the T1 column k, less the stores not yet \
         formed",
        ovv.saturating_mul(3).saturating_sub(rz_charge),
        Lifetime::Transient,
    );
    let r_panel = match at.r {
        Tier::Memory => 0, // formed in place
        _ => ovv.saturating_mul(widths.r_occ.min(no)),
    };
    let t1_idle = match at.t1 {
        Tier::Memory => 0,
        _ => t1_charge,
    };
    plan.reserve(
        "pp ladder: packed tau+-, W panel and its Z+- rows, per-job packing rows (before R \
         when it is formed in panels)",
        packed_tau_elems(no, nv)
            .saturating_add(ladder_block_elems((no, nv), widths.pp_rows).max(t1_idle) - t1_idle)
            .saturating_add(if in_panels { 0 } else { r_panel })
            .saturating_sub(if in_panels { r_charge } else { 0 }),
        Lifetime::Transient,
    );
    plan.reserve(
        "R panel + hh ladder (ik|jl): GEMM image and [(ij),(kl)] copy",
        r_panel.saturating_add(no.saturating_pow(4).saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "R panel + rings: J of one k batch, per-k (kc|jb), (kj|bc), 2(kc|jb)-(kj|bc); per-i X, \
         C; two T1 slabs",
        r_panel
            .saturating_add(ovv.saturating_mul(5 + kb))
            .saturating_add(nvv.saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "W^(3): per-k (ja|kb), its a<->b copy and the T2 column k; two more R slabs",
        ovv.saturating_mul(3).saturating_add(nvv.saturating_mul(2)),
        Lifetime::Transient,
    );
    let mut wants = vec![t1, r];
    wants.extend(z);
    wants.push(vv);
    (plan, wants)
}

/// The plan at `widths` with its stores decided under `policy` (silently,
/// [`decide_tier_dependent`]) and their tiers, or the refusal. `disk_free`:
/// free scratch bytes (`None`: assumed ample).
fn decided(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
    policy: StoragePolicy,
    disk_free: Option<u64>,
    notice: &mut dyn FnMut(&StoreWant, Tier),
) -> (MemoryPlan, Result<CsOpmp3Tiers, FerricError>) {
    let (plan, r) = decide_tier_dependent(
        |t: &[Tier]| cs_opmp3_memory_plan(shape, widths, budget_bytes, t),
        policy,
        disk_free,
        notice,
    );
    let tiers = r.map(|r| {
        let tiers: Vec<Tier> = r.iter().map(|r| r.tier).collect();
        CsOpmp3Tiers::of_wants(&tiers, widths.r_in_panels(shape.no))
    });
    (plan, tiers)
}

/// The run's decision: the policy in force, the room in the scratch
/// directory, and one notice per store that left memory.
fn decided_noted(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
) -> Result<(MemoryPlan, Stores), FerricError> {
    let free = ferric_tensors::store::scratch::free_bytes(&scratch_dir());
    let policy = storage_policy()?;
    let (plan, r) = decided(shape, widths, budget_bytes, policy, free, &mut |w, t| {
        move_notice("closed-shell RI OP-MP3", w, t)
    });
    Ok((plan, Stores::at(widths, r?)))
}

/// The widths of the numeric budget, with their stores placed in `live`
/// bytes. Where they fit on no tier, first the panels of `B_vv` and `T1`
/// shrink to a block or two, which moves no bits (a store whose one panel is
/// all of it gains nothing from disk); only then the widths are those of
/// `live`. Recorded either way ([`ferric_core::memory::choices`]).
fn placed_widths(
    shape: CsOpmp3Shape,
    numeric: ferric_core::memory::BudgetResolution,
    live: usize,
) -> Result<(CsOpmp3Widths, MemoryPlan, Stores), FerricError> {
    use ferric_core::memory::choices;
    const SITE: &str = "opmp3-widths";
    let widths = cs_opmp3_widths(shape, numeric.bytes);
    let block = |full: usize| full.min(GEMM_K_BLOCK);
    let whole = widths.vv_rows >= block(shape.naux) && widths.t1_rows >= block(shape.no * shape.no);
    let text = |w: CsOpmp3Widths| {
        let panels = if whole && w.vv_rows >= block(shape.naux) {
            format!("sums in blocks of {GEMM_K_BLOCK}")
        } else {
            format!("B_vv panels of {}, T1 panels of {}", w.vv_rows, w.t1_rows)
        };
        format!(
            "{panels}, pp blocks of {} pairs, R panels of {}, ring batches of {}",
            w.pp_rows, w.r_occ, w.k_batch
        )
    };
    let shrunk = |blocks: usize| {
        let rows = |r: usize| r.min(blocks * GEMM_K_BLOCK);
        CsOpmp3Widths {
            vv_rows: rows(widths.vv_rows),
            t1_rows: rows(widths.t1_rows),
            build_rows: rows(widths.vv_rows),
            ..widths
        }
        .with_ao_rows(shape, 1)
    };
    for w in [widths, shrunk(2), shrunk(1)] {
        let Ok((plan, stores)) = decided_noted(shape, w, live) else {
            continue;
        };
        if whole {
            choices::record(SITE, text(w), numeric);
        } else {
            let why = format!("panels of a whole {GEMM_K_BLOCK}-row summation block do not fit");
            choices::record_narrowed(SITE, text(w), numeric, why);
        }
        return Ok((w, plan, stores));
    }
    let narrow = cs_opmp3_widths(shape, live);
    let (plan, stores) = decided_noted(shape, narrow, live)?;
    let free = live as f64 / 1e9;
    let why = format!("{free:.3} GB free do not hold {}", text(widths));
    choices::record_changed(SITE, text(narrow), numeric, why);
    Ok((narrow, plan, stores))
}

/// Disk traffic (f64 read and written) of a run at `widths` with every store
/// on disk: what the widths trade against each other when they do not all fit.
fn disk_traffic(shape: CsOpmp3Shape, widths: CsOpmp3Widths) -> usize {
    let CsOpmp3Shape { no, nv, naux, .. } = shape;
    let r_panels = no.div_ceil(widths.r_occ);
    let b_vv = naux.saturating_mul(nv.saturating_mul(nv));
    let b_vv_passes =
        npair(nv).div_ceil(widths.pp_rows) + r_panels * no.div_ceil(widths.k_batch.max(1));
    // T1: written, packed, its (i,k) slabs; per R panel the hh ladder and the
    // (k,i) slabs.
    let t1 = shape.oovv().saturating_mul(3 + 2 * r_panels);
    let r_and_z = if widths.r_in_panels(no) {
        // R: written, read twice. Z: written, read per R panel.
        let z = npair(nv).saturating_mul(no * no);
        shape
            .oovv()
            .saturating_mul(3)
            .saturating_add(z.saturating_mul(1 + r_panels))
    } else {
        0
    };
    b_vv.saturating_mul(b_vv_passes)
        .saturating_add(t1)
        .saturating_add(r_and_z)
}

/// A budget to fill under one storage policy, `B_vv` in memory if asked.
#[derive(Clone, Copy)]
struct Room {
    shape: CsOpmp3Shape,
    budget: usize,
    policy: StoragePolicy,
    b_vv_in_memory: bool,
}

impl Room {
    fn fits(&self, w: CsOpmp3Widths) -> bool {
        decided(
            self.shape,
            w,
            self.budget,
            self.policy,
            None,
            &mut |_, _| {},
        )
        .1
        .is_ok_and(|t| !self.b_vv_in_memory || t.b_vv == Tier::Memory)
    }

    /// Widen every one-stage width of `base` as far as the budget goes: the
    /// pp block (fewer passes over `B_vv`), the residual panel and the ring
    /// `k` batch, then the RI setup. The stages do not coexist, so none of
    /// them takes room from another.
    fn grow(&self, base: CsOpmp3Widths) -> CsOpmp3Widths {
        let shape = self.shape;
        let pp = widest_fitting(npair(shape.nv), |r| self.fits(base.with_pp_rows(shape, r)));
        let mut w = base.with_pp_rows(shape, pp);
        if self.policy == StoragePolicy::Disk {
            // What the pp block could not use widens the disk panels.
            let full = CsOpmp3Widths::full(shape);
            let at = |r: usize| {
                let vv_rows = w.vv_rows.max(whole_blocks(r, full.vv_rows));
                CsOpmp3Widths {
                    vv_rows,
                    t1_rows: w.t1_rows.max(whole_blocks(r, full.t1_rows)),
                    build_rows: vv_rows,
                    ..w
                }
            };
            let max = full.vv_rows.max(full.t1_rows).min(DISK_PANEL_ROWS_MAX);
            w = at(widest_fitting(max, |r| self.fits(at(r))));
        }
        self.grow_setup(self.grow_residual(w))
    }

    fn grow_k_batch(&self, w: CsOpmp3Widths) -> CsOpmp3Widths {
        let at = |k_batch| CsOpmp3Widths { k_batch, ..w };
        at(widest_fitting(self.shape.no, |k| self.fits(at(k))))
    }

    /// The residual panel and `k` batch: a residual formed whole gives the
    /// batch what is left; one in panels splits the room so that the
    /// `B_vv`, `T1` and `Z±` passes read least (the widest panel on a tie).
    fn grow_residual(&self, w: CsOpmp3Widths) -> CsOpmp3Widths {
        if !w.r_in_panels(self.shape.no) {
            return self.grow_k_batch(w);
        }
        (1..self.shape.no)
            .rev()
            .map(|r_occ| CsOpmp3Widths { r_occ, ..w })
            .filter(|&w| self.fits(w))
            .map(|w| self.grow_k_batch(w))
            .min_by_key(|&w| disk_traffic(self.shape, w))
            .unwrap_or(w)
    }

    /// The RI setup: the dense AO tensor and `B_vv` built in one pass, or
    /// else the widest integral-direct block, then the most `B_vv` panels per
    /// pass over the integrals.
    fn grow_setup(&self, w: CsOpmp3Widths) -> CsOpmp3Widths {
        let naux = self.shape.naux.max(1);
        let dense = CsOpmp3Widths {
            ao_rows: naux,
            build_rows: naux,
            ..w
        };
        if self.fits(dense) {
            return dense;
        }
        let ao = widest_fitting(naux.min(MO_STREAM_CHUNK), |r| {
            self.fits(w.with_ao_rows(self.shape, r))
        });
        let w = w.with_ao_rows(self.shape, ao);
        let at = |panels: usize| CsOpmp3Widths {
            build_rows: panels * w.vv_rows,
            ..w
        };
        at(widest_fitting(naux.div_ceil(w.vv_rows), |n| {
            self.fits(at(n))
        }))
    }
}

/// The widths of a run under `budget_bytes`, from the shape and the budget
/// alone (never the storage tier or the scratch room, so every tier computes
/// the same sums). The first of these that fits at its narrowest:
///
/// 1. Everything in memory, one panel per store.
/// 2. `B_vv` whole in memory and `T1` (cheap to stream) in disk panels, the
///    widest that fit; `R` whole.
/// 3. As 2, with `R` formed in panels and kept, like its packed pp ladder, on
///    disk: `B_vv`, which the pp ladder reads once per block, stays in memory
///    as long as anything else can make room for it.
/// 4. `B_vv` in disk panels as well, of a row count common with `T1` (up to
///    `DISK_PANEL_ROWS_FIRST` before anything else grows): `R` whole or in
///    panels, whichever reads less from disk (`disk_traffic`).
///
/// 2 to 4 are first tried with panels of at least one summation block
/// ([`GEMM_K_BLOCK`]), whose bits do not follow the budget; 4 only while that
/// leaves pp blocks of [`PP_ROWS_FOR_WHOLE_BLOCKS`] pairs.
///
/// Then the widths that one stage alone holds take what is left (`Room::grow`).
/// Below all of them, the narrowest plan of 4 ([`ferric_tensors::store::decide_all`]
/// may still fit it by recomputing `B_vv` in one panel).
pub fn cs_opmp3_widths(shape: CsOpmp3Shape, budget_bytes: usize) -> CsOpmp3Widths {
    let room = |policy, b_vv_in_memory| Room {
        shape,
        budget: budget_bytes,
        policy,
        b_vv_in_memory,
    };
    let memory = room(StoragePolicy::Memory, false);
    let full = CsOpmp3Widths::full(shape).narrowest(shape);
    if memory.fits(full) {
        return memory.grow(full);
    }
    let oo = shape.no * shape.no;
    let t1_out = room(StoragePolicy::Auto, true);
    let disk = room(StoragePolicy::Disk, false);
    // `B_vv` in memory and `T1` in disk panels of at least `least` rows.
    let b_vv_held = |least: usize| {
        [shape.no, 1].into_iter().find_map(|r_occ| {
            let at = |r| CsOpmp3Widths::panels(shape, (shape.naux, r), r_occ);
            let t1 = || widest_fitting(oo.min(DISK_PANEL_ROWS_MAX), |r| t1_out.fits(at(r)));
            t1_out.fits(at(least)).then(|| t1_out.grow(at(t1())))
        })
    };
    // Both in disk panels of at least `least` rows, the pp block no narrower
    // than `pp`.
    let on_disk = |least: usize, pp: usize| {
        let first = shape.naux.max(oo).min(DISK_PANEL_ROWS_FIRST.max(least));
        [shape.no, 1]
            .into_iter()
            .filter_map(|r_occ| {
                let at = |r| CsOpmp3Widths::panels(shape, (r, r), r_occ);
                disk.fits(at(least))
                    .then(|| disk.grow(at(widest_fitting(first, |r| disk.fits(at(r))))))
            })
            .filter(|w| w.pp_rows >= pp)
            .min_by_key(|&w| disk_traffic(shape, w))
    };
    let block = GEMM_K_BLOCK;
    let whole = || {
        let pp = PP_ROWS_FOR_WHOLE_BLOCKS.min(npair(shape.nv));
        b_vv_held(block).or_else(|| on_disk(block, pp))
    };
    (shape.naux > block && oo > block)
        .then(whole)
        .flatten()
        .or_else(|| b_vv_held(1))
        .or_else(|| on_disk(1, 1))
        .unwrap_or_else(|| CsOpmp3Widths::panels(shape, (1, 1), 1))
}

/// A run's widths, its plan with the stores declared, and where the stores
/// live, or `None` when the plan refuses (its `check()` then names the terms).
#[derive(Debug, Clone)]
pub struct CsOpmp3Layout {
    /// [`cs_opmp3_widths`].
    pub widths: CsOpmp3Widths,
    /// The plan, stores included at their tier.
    pub plan: MemoryPlan,
    /// Where each store lives.
    pub tiers: Option<CsOpmp3Tiers>,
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
        tiers: r.ok(),
    }
}

/// The pp-panel width (packed pairs) and plan of a run under `budget_bytes`
/// and the storage policy in force ([`cs_opmp3_layout`]); the plan's `check()`
/// refuses only when even every store out of memory at the narrowest widths
/// does not fit.
pub fn cs_opmp3_plan(shape: CsOpmp3Shape, budget_bytes: usize) -> (usize, MemoryPlan) {
    let policy = storage_policy().unwrap_or(StoragePolicy::Auto);
    let l = cs_opmp3_layout(shape, budget_bytes, policy);
    (l.widths.pp_rows, l.plan)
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
    /// The packed pairs per pp-ladder `W` panel the budget admitted.
    pub pp_rows: usize,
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
    /// are bit for bit when `B_vv` is one panel), from the AO rows of
    /// `widths.ao_rows` at a time. `B_vv` is [`dressed_factor_panels_built`]
    /// at `vv`.
    fn build(
        (obs, aux, op): (&'a PreparedBasis, &'a PreparedBasis, Operator),
        orbs: &SpinOrbitals,
        widths: CsOpmp3Widths,
        vv: Residency,
    ) -> Result<Self, FerricError> {
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, aux)?;
        let m = crate::rimp2::cholesky_inverse_sqrt(&v2c)?;
        drop(v2c);
        let ao = AoRows::for_rows((op, obs, aux), widths.ao_rows, vv.tier)?;
        let (o, v) = (orbs.coeffs(Space::Occ), orbs.coeffs(Space::Vir));
        let naux = m.nrows();
        let [b_ov, b_oo]: [Array2<f64>; 2] =
            dressed_blocks_from(&ao, &m, &[MoPair::new(o, v), MoPair::new(o, o)])?
                .try_into()
                .expect("two pairs in, two blocks out");
        let shape3 = |b: Array2<f64>, p: usize, q: usize| {
            b.into_shape_with_order((naux, p, q))
                .expect("(naux, p*q) is contiguous")
        };
        let (no, nv) = (o.ncols(), v.ncols());
        let vir = (v.clone(), v.clone());
        let b_vv = dressed_factor_panels_built(ao, m, vir, VV_LABEL, (vv, widths.build_rows))?;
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

/// The slab `out[a, b] = ½ (R[i,j,a,b] + R[j,i,b,a]) / D_ijab` of `T2`, from
/// the slabs `rij = R[i,j]` and `rji = R[j,i]`. The pair swap completes the
/// rings of [`ring_terms`] (`Z_iajb + Z_jbia`) and leaves the pair-symmetric
/// ladders as they are.
fn symmetrize_pairs(
    (rij, rji): (ArrayView2<'_, f64>, ArrayView2<'_, f64>),
    d: impl Fn(usize, usize) -> f64 + Sync,
    out: &mut [f64],
) {
    out.par_chunks_mut(rij.ncols())
        .enumerate()
        .for_each(|(a, row)| {
            for (b, x) in row.iter_mut().enumerate() {
                *x = 0.5 * (rij[[a, b]] + rji[[b, a]]) / d(a, b);
            }
        });
}

/// Column `k` of `T2`, as `(no, nv²)` into `col` (`[i][a][b]`), from the
/// slabs `(i, k)` and `(k, i)` of `R` ([`symmetrize_pairs`]).
fn second_order_column(
    r: &PanelStore,
    (eo, ev): (&[f64], &[f64]),
    k: usize,
    col: &mut Array2<f64>,
    bufs: &mut [Vec<f64>; 2],
) -> Result<(), FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    if nv == 0 {
        return Ok(());
    }
    let [ik_buf, ki_buf] = bufs;
    for (i, mut out) in col.outer_iter_mut().enumerate() {
        let out = out
            .as_slice_mut()
            .expect("a row of a standard-layout array");
        with_pair_slab(r, (no, nv), (i, k), ik_buf, |rik| {
            with_pair_slab(r, (no, nv), (k, i), ki_buf, |rki| {
                symmetrize_pairs((rik, rki), |a, b| den(eo, ev, i, k, a, b), out);
            })
        })??;
    }
    Ok(())
}

/// `W^(3)`: `W` of `T2`, whose columns come from `R`
/// ([`second_order_column`]), regenerating `(ja|kb)` one `k` at a time.
fn third_order_w(
    ri: &RiFactors<'_>,
    r: &PanelStore,
    eo: &[f64],
    ev: &[f64],
) -> Result<WChannels, FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let mut col = Array2::<f64>::zeros((no, nv * nv));
    let mut bufs = [Vec::new(), Vec::new()];
    let mut y = YAccumulator::new(no);
    for k in 0..no {
        second_order_column(r, (eo, ev), k, &mut col, &mut bufs)?;
        y.add(col.view(), &ri.k_block(k));
    }
    Ok(y.channels())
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

/// The ring kernels of one `k`, each `(v, o·v)`: `g[c,(jb)] = (kc|jb)`,
/// `j[c,(jb)] = (kj|bc)` and `m = 2 g − j`.
struct RingKernels {
    g: Array2<f64>,
    j: Array2<f64>,
    m: Array2<f64>,
}

impl RingKernels {
    /// From `J_k`'s rows `jraw` (`[j, (b, c)]`, [`j_batch`]).
    fn new(ri: &RiFactors<'_>, k: usize, jraw: ArrayView2<'_, f64>) -> Self {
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
        RingKernels { g, j, m }
    }
}

/// A panel of the residual: the slabs `R[i, j]`, every `j`, of the first
/// indices `i0..i1` (`[i − i0][j][a][b]`). The whole of `R` is the panel
/// `0..no`.
struct RPanel<'r> {
    i0: usize,
    i1: usize,
    data: &'r mut [f64],
}

/// Add `f · src[a, (l, b)]` into `r[i, l, a, b]` for every `l` (`row = true`,
/// the `r[i]` slabs) or into `r[l, i, a, b]` (`row = false`), parallel over
/// the disjoint `(·,·)` slabs. `r`'s first index counts from its panel's
/// start.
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

/// The ring terms of a panel of the residual, added as `2X − 2C` (see the
/// module notes); [`symmetrize_pairs`] then makes them
/// `Z_iajb + Z_jbia`. `T1` is read one `(i,k)` slab at a time; `J` is formed
/// `k_batch` `k` at a time ([`j_batch`]).
fn ring_terms(
    ri: &mut RiFactors<'_>,
    t1: &PanelStore,
    r: &mut RPanel<'_>,
    k_batch: usize,
) -> Result<(), FerricError> {
    let (_, no, _) = ri.b_ov.dim();
    let mut buf = Vec::new();
    // One occupied: a lone k is a one-row J GEMM (a GEMV to the BLAS, its own
    // sum order), so batching would move bits; keep it per k there.
    let kb = if no < 2 { 1 } else { k_batch.clamp(1, no) };
    for k0 in (0..no).step_by(kb) {
        let k1 = (k0 + kb).min(no);
        let jb = j_batch(ri, (k0, k1))?;
        for k in k0..k1 {
            let jraw = jb.slice(s![(k - k0) * no..(k - k0 + 1) * no, ..]);
            ring_k_terms(r, t1, (k, &mut buf), &RingKernels::new(ri, k, jraw))?;
        }
    }
    Ok(())
}

/// The ring terms of one `k` (see [`ring_terms`]): `X_i` fills the rows
/// `R[i, ·]`, so only the panel's `i` form it; `C_i` fills the column
/// `R[·, i]`, so every `i` forms the panel's block of it.
fn ring_k_terms(
    r: &mut RPanel<'_>,
    t1: &PanelStore,
    (k, buf): (usize, &mut Vec<f64>),
    kern: &RingKernels,
) -> Result<(), FerricError> {
    let nv = kern.g.nrows();
    let no = kern.g.ncols() / nv;
    let (i0, i1) = (r.i0, r.i1);
    for i in 0..no {
        if (i0..i1).contains(&i) {
            with_pair_slab(t1, (no, nv), (i, k), buf, |tik| {
                let mut x = Array2::zeros((nv, no * nv));
                gemm_acc(1.0, tik, kern.m.view(), &mut x.view_mut());
                gemm_acc(-1.0, tik.t(), kern.g.view(), &mut x.view_mut());
                scatter(r.data, no, nv, i - i0, true, 2.0, &x);
            })?;
        }
        with_pair_slab(t1, (no, nv), (k, i), buf, |tki| {
            let mut c = Array2::zeros((nv, (i1 - i0) * nv));
            let j = kern.j.slice(s![.., i0 * nv..i1 * nv]);
            gemm_acc(1.0, tki, j, &mut c.view_mut());
            scatter(r.data, no, nv, i, false, -2.0, &c);
        })?;
    }
    Ok(())
}

/// The hh ladder `R[(ij),(ab)] += Σ_kl (ik|jl) T[(kl),(ab)]` of a residual
/// panel, one GEMM per `T1` panel of `(k,l)` rows.
fn hole_ladder(ri: &RiFactors<'_>, t1: &PanelStore, r: &mut RPanel<'_>) -> Result<(), FerricError> {
    let (_, no, nv) = ri.b_ov.dim();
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
    let (r0, r1) = (r.i0 * no, r.i1 * no);
    let mut rm = ArrayViewMut2::from_shape((r1 - r0, nv * nv), &mut *r.data)
        .map_err(|e| FerricError::General(format!("hh ladder panel: {e}")))?;
    row_panels_gemm_acc(w.slice(s![r0..r1, ..]), t1, &mut rm)
}

/// The residual `R` of `T1` (see the module notes) with its ring terms not
/// yet symmetrized over the pair swap, as a store at `stores.r`, formed
/// `widths.r_occ` first indices at a time.
fn residual(
    ri: &mut RiFactors<'_>,
    t1: &PanelStore,
    widths: CsOpmp3Widths,
    stores: Stores,
) -> Result<PanelStore, FerricError> {
    let (_, no, nv) = ri.b_ov.dim();
    let nvv = nv * nv;
    let new_r = || PanelStore::new(no * no, nvv, R_LABEL, &placed(no * no, nvv, stores.r));
    if no * nv == 0 {
        return new_r();
    }
    // In panels the pp ladder comes first and stays packed; whole, it is
    // unpacked straight into R below.
    let z = if widths.r_in_panels(no) {
        let (tp, tm) = pack_tau_store(t1, no, nv)?;
        let what = (stores.z.tier, Z_LABEL);
        let z = PackedLadder::build(&mut ri.b_vv, (no, nv), (&tp, &tm), widths.pp_rows, what)?;
        Some(z)
    } else {
        None
    };
    let mut r = new_r()?;
    let mut buf = Vec::new();
    let step = widths.r_occ.clamp(1, no);
    for i0 in (0..no).step_by(step) {
        let i1 = (i0 + step).min(no);
        form_rows(&mut r, (i0 * no, (i1 - i0) * no), &mut buf, |data| {
            let mut panel = RPanel { i0, i1, data };
            hole_ladder(ri, t1, &mut panel)?;
            match &z {
                Some(z) => z.add_into(i0 * no, panel.data)?,
                None => {
                    let (tp, tm) = pack_tau_store(t1, no, nv)?;
                    let taus = (&tp, &tm);
                    let rows = widths.pp_rows;
                    ri_ladder_store_rows_into(&mut ri.b_vv, (no, nv), taus, rows, panel.data)?;
                }
            }
            ring_terms(ri, t1, &mut panel, widths.k_batch)
        })?;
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

    /// The amplitude stage at `widths` with its stores at `stores`.
    fn run(
        &self,
        widths: CsOpmp3Widths,
        stores: Stores,
        peak_bytes: usize,
    ) -> Result<CsOpmp3Amplitudes, FerricError> {
        let shape = self.shape;
        let bases = (self.obs, self.aux, self.op);
        let mut ri = RiFactors::build(bases, &self.orbs, widths, stores.b_vv)?;
        let (eo, ev) = (&self.orbs.e_occ, &self.orbs.e_vir);
        let (t1, w2) = first_order(&ri, eo, ev, stores.t1)?;
        let r = residual(&mut ri, &t1, widths, stores)?;
        drop(t1);
        let w3 = third_order_w(&ri, &r, eo, ev)?;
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
            pp_rows: widths.pp_rows,
        })
    }
}

/// `W^(2)`, `W^(3)` and the channel energies of a closed-shell reference
/// (one spin's semicanonical orbitals `spin`, used for both), from RI
/// factors of `aux`.
///
/// The widths come from the numeric budget
/// ([`ferric_core::memory::numeric_budget`]). Where the stores live, and
/// whether the run is admitted, is decided against the resolved budget (and
/// the global pool, if one is installed) and the room in the scratch
/// directory, before the first large allocation ([`cs_opmp3_widths`],
/// [`decide_tier_dependent`]): `T1`, the
/// residual and its packed pp ladder, and last `B_vv` go to scratch disk
/// (`B_vv` recomputed when the disk has no room) when the in-memory plan does
/// not fit, and only a budget below the narrowest such plan is refused. Free
/// memory that holds the numeric budget's widths on no tier narrows them, and
/// says so ([`ferric_core::memory::choices`]).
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
    let live = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    let live = ferric_core::memory::pool::global().map_or(live, |p| live.min(p.available_bytes()));
    let numeric = ferric_core::memory::resolve_numeric_budget(memory_budget_bytes);
    let budget = numeric.bytes;
    let (widths, plan, stores) = placed_widths(shape, numeric, live)?;
    let peak = plan.peak_bytes();
    let _charge = crate::rimp2::charge_mo_side(plan.label(), peak)?;
    let full = CsOpmp3Widths::full(shape);
    if widths.pp_rows < full.pp_rows {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell RI OP-MP3 pp-ladder panel (packed virtual pairs)",
            widths.pp_rows,
            full.pp_rows,
            budget,
            "narrower panels rebuild (ac|bd) in more, smaller GEMMs; same energy",
        );
    }
    if widths.r_occ < full.r_occ {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell RI OP-MP3 residual panel (first occupied index)",
            widths.r_occ,
            full.r_occ,
            budget,
            "each panel re-reads T1, the packed pp ladder and B_vv",
        );
    }
    run.run(widths, stores, peak)
}

/// [`cs_opmp3_w`] at fixed `widths` with the stores at `tiers`, without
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
    tiers: CsOpmp3Tiers,
) -> Result<CsOpmp3Amplitudes, FerricError> {
    let run = CsRun::new(obs, aux, op, spin, frozen_core)?;
    run.run(widths, Stores::at(widths, tiers), 0)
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

    /// S22 #7 and #15 (adenine-thymine, aug-cc-pVDZ, frozen core 19,
    /// aug-cc-pVDZ-RIFIT).
    const S22_7: CsOpmp3Shape = CsOpmp3Shape {
        no: 49,
        nv: 468,
        nbas: 536,
        naux: 1621,
    };

    fn layout(
        w: CsOpmp3Widths,
        budget: usize,
        policy: StoragePolicy,
    ) -> (MemoryPlan, Result<CsOpmp3Tiers, FerricError>) {
        decided(SHAPE, w, budget, policy, None, &mut |_, _| {})
    }

    fn peak(w: CsOpmp3Widths, policy: StoragePolicy) -> usize {
        layout(w, usize::MAX, policy).0.peak_bytes()
    }

    fn tiers(budget: usize, policy: StoragePolicy) -> CsOpmp3Layout {
        cs_opmp3_layout_with(SHAPE, budget, policy, None)
    }

    /// The plan term whose label starts with `label` (elements).
    fn term(plan: &MemoryPlan, label: &str) -> usize {
        plan.reservations()
            .iter()
            .find(|r| r.label.starts_with(label))
            .unwrap_or_else(|| panic!("no term {label}: {}", plan.report()))
            .elems
    }

    /// In memory the pp block, the ring `k` batch and the RI setup are the
    /// soft knobs: the widest that fit, with one panel per store.
    #[test]
    fn in_memory_the_pp_block_shrinks_with_the_budget() {
        let full = CsOpmp3Widths::full(SHAPE);
        let wide = peak(full, StoragePolicy::Memory);
        let one = peak(full.narrowest(SHAPE), StoragePolicy::Memory);
        assert!(one < wide, "narrowest ({one}) against widest ({wide})");
        assert_eq!(cs_opmp3_widths(SHAPE, wide), full);
        let l = tiers((one + wide) / 2, StoragePolicy::Auto);
        let w = l.widths;
        assert_eq!(
            (w.vv_rows, w.t1_rows, w.r_occ),
            (full.vv_rows, full.t1_rows, full.r_occ)
        );
        assert!(w.pp_rows > SHAPE.nv && w.pp_rows < full.pp_rows, "{w:?}");
        assert_eq!(l.tiers, Some(CsOpmp3Tiers::MEMORY));
        assert!(l.plan.check().is_ok());
    }

    /// The panels of `B_vv` and `T1` are whole summation blocks at every budget
    /// that holds one, so those sums do not follow the budget; two budgets here
    /// give different panels, and the widths of the wider one still run (on
    /// another tier) in less memory than they were chosen for.
    #[test]
    fn panel_rows_are_whole_blocks_and_outlive_the_memory_they_were_chosen_in() {
        assert_eq!(whole_blocks(300, 1000), 256);
        assert_eq!((whole_blocks(100, 1000), whole_blocks(0, 1000)), (100, 1));
        assert_eq!((whole_blocks(1000, 1000), whole_blocks(9, 5)), (1000, 5));
        let whole = |r: usize, full: usize| r == full || (r > 0 && r.is_multiple_of(GEMM_K_BLOCK));
        let (naux, oo) = (S22_7.naux, S22_7.no * S22_7.no);
        let mut seen = std::collections::BTreeSet::new();
        for gb in [5usize, 6, 8, 12, 24, 200] {
            let w = cs_opmp3_widths(S22_7, gb * 1_000_000_000);
            assert!(
                whole(w.vv_rows, naux) && whole(w.t1_rows, oo),
                "{gb}: {w:?}"
            );
            seen.insert((w.vv_rows, w.t1_rows));
        }
        assert!(seen.len() > 1, "vacuous: one panel height at every budget");
        // Below that budget a block does not fit, and the run says so.
        let tight = cs_opmp3_widths(S22_7, 4_000_000_000);
        assert!(!whole(tight.vv_rows, naux), "{tight:?}");
        // Chosen at 24 GB, placed in 24 and in 18: the smaller one moves the
        // stores to disk and keeps every cut that could move a bit.
        let numeric = ferric_core::memory::BudgetResolution {
            bytes: 24_000_000_000,
            source: ferric_core::memory::BudgetSource::Nominal,
        };
        let chosen = cs_opmp3_widths(S22_7, numeric.bytes);
        let full = CsOpmp3Tiers::MEMORY;
        let held = |w, b| decided(S22_7, w, b, StoragePolicy::Auto, None, &mut |_, _| {}).1;
        assert_eq!(held(chosen, numeric.bytes).expect("fits"), full);
        assert!(held(chosen, 18_000_000_000).is_err(), "vacuous: both fit");
        let (w, plan, stores) = placed_widths(S22_7, numeric, 18_000_000_000).expect("runs");
        assert!(plan.peak_bytes() <= 18_000_000_000);
        assert_ne!(stores.t1.tier, Tier::Memory);
        assert!(whole(w.vv_rows, naux) && whole(w.t1_rows, oo), "{w:?}");
        assert_eq!(
            (w.pp_rows, w.r_occ, w.k_batch),
            (chosen.pp_rows, chosen.r_occ, chosen.k_batch)
        );
        // The live widths there are other ones: reading them would show.
        assert_ne!(cs_opmp3_widths(S22_7, 18_000_000_000).pp_rows, w.pp_rows);
    }

    /// The RI setup charges what is alive in it: `L^-1`, the AO rows and a
    /// chunk of MO rows (`naux` here: one chunk), the `B_vv` rows being built
    /// unless they become the store, and no store that does not exist yet.
    #[test]
    fn setup_charges_the_mo_chunk_and_no_store_not_yet_formed() {
        let CsOpmp3Shape { nv, nbas, naux, .. } = SHAPE;
        let (nvv, a2) = (nv * nv, naux * naux);
        let setup = |w: CsOpmp3Widths, t: &[Tier]| {
            let (plan, _) = cs_opmp3_memory_plan(SHAPE, w, usize::MAX, t);
            term(&plan, "RI setup")
        };
        let whole = CsOpmp3Widths::full(SHAPE);
        // T1 and R in memory are charged for the whole run: credited here.
        assert_eq!(
            setup(whole, &[]),
            a2 + naux * nbas * nbas + naux * nvv - 2 * SHAPE.oovv()
        );
        // Off memory: two T1 panels, two R slabs and two B_vv panels credited;
        // integral-direct AO rows come with their own MO rows.
        let banded = CsOpmp3Widths {
            vv_rows: 7,
            t1_rows: 5,
            ao_rows: 20,
            build_rows: 21,
            ..whole
        };
        assert_eq!(
            setup(banded, &[Tier::Disk, Tier::Disk, Tier::Disk]),
            a2 + 20 * nbas * nbas + (naux + 20 + 21) * nvv - (10 + 2 + 14) * nvv
        );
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
        let w = CsOpmp3Widths::full(shape).narrowest(shape);
        let memory = StoragePolicy::Memory;
        let (plan, _) = decided(shape, w, usize::MAX, memory, None, &mut |_, _| {});
        let one = plan.peak_bytes();
        let l = cs_opmp3_layout_with(shape, one - 1, StoragePolicy::Auto, None);
        assert!(l.plan.check().is_ok(), "{}", l.plan.report());
        let t = l.tiers.expect("fits");
        assert_eq!(
            (t.b_vv, t.t1, t.r),
            (Tier::Memory, Tier::Disk, Tier::Memory)
        );
        assert_eq!(l.widths.vv_rows, shape.naux);
        assert!(l.widths.t1_rows < shape.no * shape.no, "{l:?}");
        assert_eq!(l.widths.r_occ, shape.no);
    }

    /// Every budget from the floor up runs, none below it does, every plan
    /// fits its budget, and the widths never depend on the policy.
    #[test]
    fn every_budget_above_the_floor_is_admitted() {
        let (_, plan) = cs_opmp3_plan_auto(SHAPE, 0);
        let floor = plan.peak_bytes();
        let narrow = CsOpmp3Widths::panels(SHAPE, (1, 1), 1);
        assert_eq!(floor, peak(narrow, StoragePolicy::Disk));
        let below = tiers(floor - 1, StoragePolicy::Auto);
        assert!(below.tiers.is_none() && below.plan.check().is_err());
        let whole = CsOpmp3Widths::full(SHAPE).narrowest(SHAPE);
        let one = peak(whole, StoragePolicy::Memory);
        assert!(floor < one);
        assert!(tiers(one - 1, StoragePolicy::Memory).tiers.is_none());
        let mut left_memory = false;
        for k in 0..=40 {
            let b = floor + (one + one / 4 - floor) * k / 40;
            let l = tiers(b, StoragePolicy::Auto);
            assert!(l.tiers.is_some(), "{b}: {}", l.plan.report());
            assert!(l.plan.peak_bytes() <= b, "{b}");
            assert_eq!(l.widths, tiers(b, StoragePolicy::Disk).widths);
            left_memory |= l.tiers != Some(CsOpmp3Tiers::MEMORY);
        }
        assert!(left_memory, "vacuous: every budget ran in memory");
        // Recomputing B_vv holds its producer's scratch for the whole run.
        let (plan, r) = layout(narrow, usize::MAX, StoragePolicy::Recompute);
        let t = r.expect("fits");
        assert_eq!((t.b_vv, t.t1), (Tier::Recompute, Tier::Disk));
        assert!(term(&plan, "B_vv recomputed") > 0);
    }

    fn cs_opmp3_plan_auto(shape: CsOpmp3Shape, budget: usize) -> (CsOpmp3Widths, MemoryPlan) {
        let l = cs_opmp3_layout_with(shape, budget, StoragePolicy::Auto, None);
        (l.widths, l.plan)
    }

    /// S22 #7/#15 at 4 GB (decimal, and the 4 GiB `budget_gb = 4` means):
    /// refused at 7.51 GB while `R` had to be whole in memory, admitted with
    /// it formed in panels on disk. The floor is 2.74 GB. From shapes only.
    #[test]
    fn s22_7_is_admitted_at_4_gb() {
        let floor = cs_opmp3_plan_auto(S22_7, 0).1.peak_bytes();
        assert!((2.73e9..2.75e9).contains(&(floor as f64)), "floor {floor}");
        for budget in [4_000_000_000, 4usize << 30] {
            let l = cs_opmp3_layout_with(S22_7, budget, StoragePolicy::Auto, None);
            eprintln!(
                "{budget}: {:?} {:?}\n{}",
                l.widths,
                l.tiers,
                l.plan.report()
            );
            let t = l.tiers.expect("admitted");
            assert!(l.plan.peak_bytes() <= budget);
            assert_eq!((t.b_vv, t.r), (Tier::Disk, Tier::Disk));
            assert!(l.widths.r_occ < S22_7.no && l.widths.r_occ > 1);
            // Usable widths, not the floor's: GEMM K of 64 or more, and pp
            // blocks of more than one a.
            assert!(l.widths.vv_rows >= DISK_PANEL_ROWS_FIRST);
            assert!(l.widths.pp_rows > S22_7.nv);
        }
        // Ample memory: everything in memory, one panel per store.
        let l = cs_opmp3_layout_with(S22_7, usize::MAX, StoragePolicy::Auto, None);
        assert_eq!(l.widths, CsOpmp3Widths::full(S22_7));
        assert_eq!(l.tiers, Some(CsOpmp3Tiers::MEMORY));
    }
}
