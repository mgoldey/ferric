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
//! thread count ([`decide_run`](crate::third_order::decide_run) records the runs whose free memory does not
//! hold those widths). Sums over aux rows run in blocks of [`GEMM_K_BLOCK`](ferric_tensors::einsum::GEMM_K_BLOCK)
//! rows, so panels of whole blocks give the same bits at any width. On a budget
//! where everything fits in memory the panels are the full extents (one panel
//! each). Only a budget below the narrowest plan with every
//! store out of memory is refused; `τ±` (about half of `R`) dominates that
//! floor.
//!
//! # Energies alone
//!
//! [`cs_mp3_energies`](crate::opmp3_closed_shell::cs_mp3_energies) (MP2 and
//! MP3) stops at the traces: `E3 = Σ R·T1` over the same ladders and rings, with
//! the pp ladder overlapped in packed form and the rest a panel at a time. It
//! forms no `W`, keeps neither `R` nor `Z±`, and drops stage 5 and the
//! amplitude columns' `a ↔ b` copies.
//!
//! The planner is [`crate::third_order`], the integrals are
//! [`crate::u_mp3_eri`]'s, both shared with the spin-blocked route
//! ([`crate::u_mp3`]); the kernels are [`ferric_tensors::contract`]'s.

use crate::opmp3::{WChannels, WMatrices};
use crate::third_order::{
    decide_run, decide_third_order, recompute_elems, ring_batch, setup_elems, third_order_widths,
    Extents, Output, ThirdOrderJob, Widths, PP_ROWS_MIN,
};
use crate::u_mp3::{ring_product, UMp3Channels, UMp3Dims, UMp3SpinReference};
use crate::u_mp3_eri::{Integrals, Space, SpinOrbitals, VV_LABEL};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::contract::ladder::{
    ladder_block_elems, npair, pack_tau_store, packed_tau_elems, ri_ladder_overlap,
    ri_ladder_store_rows_into, PackedLadder,
};
use ferric_tensors::contract::panels::{form_rows, gemm_acc, with_pair_slab, write_pair_column};
use ferric_tensors::contract::rings::{last_first, Fixed, SlabPanel};
use ferric_tensors::contract::spin_ladder::{hole_ladder_panel_into, hole_matrix, SpinPair};
use ferric_tensors::store::{
    placed, scratch_dir, storage_policy, PanelStore, Residency, StoragePolicy, StoreWant, Tier,
};
use ndarray::{s, Array2, Array4, ArrayView2};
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

impl From<CsOpmp3Shape> for Extents {
    fn from(s: CsOpmp3Shape) -> Self {
        Extents {
            pairs: npair(s.nv),
            nv: s.nv,
            naux: s.naux,
            t1_rows: s.no.saturating_mul(s.no),
            occ: s.no,
        }
    }
}

/// The widths of a closed-shell run ([`Widths`]): `pp_rows` counts packed
/// pairs `(a, b ≥ a)`, `t1_rows` the `(k, l)` rows of `T1`.
pub type CsOpmp3Widths = Widths;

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

/// A closed-shell run as the planner sees it.
#[derive(Debug, Clone, Copy)]
struct CsJob {
    shape: CsOpmp3Shape,
    output: Output,
}

impl CsJob {
    fn w(shape: CsOpmp3Shape) -> Self {
        CsJob {
            shape,
            output: Output::W,
        }
    }

    fn name(&self) -> &'static str {
        match self.output {
            Output::Energies => "closed-shell RI MP3",
            Output::W => "closed-shell RI OP-MP3",
        }
    }

    /// Whether the packed pp ladder is a store of its own.
    fn keeps_z(&self, w: Widths) -> bool {
        self.output == Output::W && w.r_in_panels(self.shape.no)
    }

    /// The tiers of this run's stores from those of its plan's wants
    /// (missing ones in memory): `T1`, then `R` and `Z±` where kept, `B_vv`.
    fn tiers(&self, w: Widths, tiers: &[Tier]) -> CsOpmp3Tiers {
        match self.output {
            Output::W => CsOpmp3Tiers::of_wants(tiers, self.keeps_z(w)),
            Output::Energies => {
                let at = |k: usize| tiers.get(k).copied().unwrap_or(Tier::Memory);
                CsOpmp3Tiers {
                    t1: at(0),
                    b_vv: at(1),
                    ..CsOpmp3Tiers::MEMORY
                }
            }
        }
    }
}

/// The whole-run plan of the closed-shell RI route at `widths`, WITHOUT its
/// stores, assuming they end at `tiers` (parallel to the wants; missing ones
/// in memory), and the stores as [`StoreWant`]s in the order they leave
/// memory: `T1` (written once, read by the hh ladder, the `τ±` packing and
/// slab by slab in the rings), then, when `R` is formed in panels, `R`
/// (written once, read slab by slab for `W^(3)`) and the packed pp ladder
/// (written once, read once per `R` panel), then `B_vv` (read once per pp
/// block and per ring `k` batch; recomputable). An `R` formed whole stays in
/// memory: its one panel is all of it. [`decide_third_order`] declares them.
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
    CsJob::w(shape).plan(widths, budget_bytes, tiers)
}

/// The plan of `job` ([`cs_opmp3_memory_plan`]). Energies alone keep neither
/// `R` nor `Z±`: the residual panel is a buffer of its stage at any width, and
/// there is no `W` stage.
fn memory_plan(
    job: &CsJob,
    widths: Widths,
    budget_bytes: usize,
    tiers: &[Tier],
) -> (MemoryPlan, Vec<StoreWant>) {
    let shape = job.shape;
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let kb = ring_batch(no, &widths);
    let keeps_r = job.output == Output::W;
    let in_panels = widths.r_in_panels(no);
    let at = job.tiers(widths, tiers);
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "{} (no={no}, nv={nv}, nbas={nbas}, naux={naux}; pp ladder \
             panel {} of {} packed pairs, B_vv panel {} of {naux} rows, T1 panel {} of {} \
             rows, residual panel {} of {no}, ring k batch {kb}, AO rows {} of {naux})",
            job.name(),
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
    let z = job
        .keeps_z(widths)
        .then(|| StoreWant::new(Z_LABEL, npair(nv), no * no, PackedLadder::panel_rows(nv)));
    let vv = StoreWant::new(VV_LABEL, naux, nvv, widths.vv_rows).recomputable();
    let t1_charge = t1.charged_elems(at.t1);
    let r_charge = if keeps_r { r.charged_elems(at.r) } else { 0 };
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
    let spins = [(no, nv, at.b_vv)];
    if at.b_vv == Tier::Recompute {
        let producer = recompute_elems(&spins, (nbas, naux), widths);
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
            .max(setup_elems(&spins, (nbas, naux), widths))
            .saturating_sub(unborn),
        Lifetime::Transient,
    );
    plan.reserve(
        if keeps_r {
            "W^(2): per-k (ja|kb), its a<->b copy and the T1 column k, less the stores not yet \
             formed"
        } else {
            "T1: per-k (ja|kb) and the T1 column k"
        },
        ovv.saturating_mul(if keeps_r { 3 } else { 2 })
            .saturating_sub(rz_charge),
        Lifetime::Transient,
    );
    let r_panel = if keeps_r && at.r == Tier::Memory {
        0 // formed in place
    } else {
        ovv.saturating_mul(widths.r_occ.min(no))
    };
    // Without a kept R the overlap comes before the residual panel.
    let ladder_first = in_panels || !keeps_r;
    let t1_idle = match at.t1 {
        Tier::Memory => 0,
        _ => t1_charge,
    };
    plan.reserve(
        "pp ladder: packed tau+-, W panel and its Z+- rows, per-job packing rows (before R \
         when it is formed in panels)",
        packed_tau_elems(no, nv)
            .saturating_add(ladder_block_elems((no, nv), widths.pp_rows).max(t1_idle) - t1_idle)
            .saturating_add(if ladder_first { 0 } else { r_panel })
            .saturating_sub(if ladder_first { r_charge } else { 0 }),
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
    let mut wants = vec![t1];
    if keeps_r {
        plan.reserve(
            "W^(3): per-k (ja|kb), its a<->b copy and the T2 column k; two more R slabs",
            ovv.saturating_mul(3).saturating_add(nvv.saturating_mul(2)),
            Lifetime::Transient,
        );
        wants.push(r);
    }
    wants.extend(z);
    wants.push(vv);
    (plan, wants)
}

impl ThirdOrderJob for CsJob {
    fn extents(&self) -> Extents {
        self.shape.into()
    }

    fn plan(&self, w: Widths, budget_bytes: usize, tiers: &[Tier]) -> (MemoryPlan, Vec<StoreWant>) {
        memory_plan(self, w, budget_bytes, tiers)
    }

    fn disk_traffic(&self, w: Widths) -> usize {
        disk_traffic(self, w)
    }
}

/// The OP-MP3 job of `shape`, for the planner's own tests.
#[cfg(test)]
pub(crate) fn w_job(shape: CsOpmp3Shape) -> impl ThirdOrderJob {
    CsJob::w(shape)
}

/// The OP-MP3 plan at `widths` with its stores decided under `policy`
/// (silently, [`decide_third_order`]) and their tiers, or the refusal.
/// `disk_free`: free scratch bytes (`None`: assumed ample).
fn decided(
    shape: CsOpmp3Shape,
    widths: CsOpmp3Widths,
    budget_bytes: usize,
    policy: StoragePolicy,
    disk_free: Option<u64>,
) -> (MemoryPlan, Result<CsOpmp3Tiers, FerricError>) {
    let job = CsJob::w(shape);
    let on = (policy, disk_free);
    let (plan, r) = decide_third_order(&job, widths, budget_bytes, on, &mut |_, _| {});
    (plan, r.map(|t| job.tiers(widths, &t)))
}

/// Disk traffic (f64 read and written) of a run at `widths` with every store
/// on disk: what the widths trade against each other when they do not all fit.
fn disk_traffic(job: &CsJob, widths: Widths) -> usize {
    let shape = job.shape;
    let CsOpmp3Shape { no, nv, naux, .. } = shape;
    let r_panels = no.div_ceil(widths.r_occ);
    let b_vv = naux.saturating_mul(nv.saturating_mul(nv));
    let b_vv_passes =
        npair(nv).div_ceil(widths.pp_rows) + r_panels * no.div_ceil(ring_batch(no, &widths));
    // T1: written, packed, its (i,k) slabs; per R panel the hh ladder and the
    // (k,i) slabs.
    let t1 = shape.oovv().saturating_mul(3 + 2 * r_panels);
    let r_and_z = if job.keeps_z(widths) {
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

/// The widths of an OP-MP3 run under `budget_bytes`, from the shape and the
/// budget alone ([`third_order_widths`]).
pub fn cs_opmp3_widths(shape: CsOpmp3Shape, budget_bytes: usize) -> CsOpmp3Widths {
    third_order_widths(&CsJob::w(shape), budget_bytes)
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
    let (plan, r) = decided(shape, widths, budget_bytes, policy, disk_free);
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

/// `(ab, aa)` channel sums of a pair-symmetric amplitude row against a
/// residual or integral row: `Σ_ab R_ab T_ab` and `½ Σ_ab R_ab (T_ab − T_ba)`.
/// Over all pairs `(i, j)` these are the αβ and the αα (= ββ) energies of the
/// closed shell (`¼ Σ c^αα K^αα` with `c^αα_ijab = T_ijab − T_ijba`).
fn channel_row(nv: usize, t: &[f64], r: &[f64]) -> (f64, f64) {
    let (mut direct, mut swapped) = (0.0, 0.0);
    for a in 0..nv {
        for b in 0..nv {
            let x = r[a * nv + b];
            direct += x * t[a * nv + b];
            swapped += x * t[b * nv + a];
        }
    }
    (direct, 0.5 * (direct - swapped))
}

/// The channels from the sums of [`channel_row`]; a single occupied orbital
/// has no same-spin pair, so those are exact zeros.
fn closed_channels(no: usize, (ab, aa): (f64, f64)) -> UMp3Channels {
    let aa = if no < 2 { 0.0 } else { aa };
    UMp3Channels { aa, bb: aa, ab }
}

/// `T1[j,k,a,b] = (ja|kb) / D` into a store at `r`, one `k` at a time (column
/// `k` of `T1` is formed whole, then written as the rows `(j, k)`).
/// `each(col, K_k)` gets every column with its integrals, both `[j][a][b]`.
fn first_order(
    ints: &Integrals<'_>,
    (eo, ev): (&[f64], &[f64]),
    r: Residency,
    mut each: impl FnMut(ArrayView2<'_, f64>, &Array2<f64>),
) -> Result<PanelStore, FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let mut t1 = PanelStore::new(no * no, nv * nv, T1_LABEL, &placed(no * no, nv * nv, r))?;
    let mut col = Array2::<f64>::zeros((no, nv * nv));
    for k in 0..no {
        let kk = ints.ov_ov_last(k)?;
        for j in 0..no {
            for a in 0..nv {
                for b in 0..nv {
                    col[[j, a * nv + b]] = kk[[j * nv + a, b]] / den(eo, ev, j, k, a, b);
                }
            }
        }
        each(col.view(), &kk);
        write_pair_column(&mut t1, no, k, col.view())?;
    }
    t1.finish_writes()?;
    Ok(t1)
}

/// The second-order energy by channel, column by column in [`first_order`]
/// (each row summed on its own, the rows in order).
fn add_column_energy(sum: &mut (f64, f64), col: ArrayView2<'_, f64>, kk: &Array2<f64>) {
    let nv = kk.ncols();
    let ints = kk.as_slice().expect("K_k is standard layout");
    for (j, t) in col.outer_iter().enumerate() {
        let t = t.to_slice().expect("a standard-layout column");
        let (ab, aa) = channel_row(nv, t, &ints[j * nv * nv..(j + 1) * nv * nv]);
        sum.0 += ab;
        sum.1 += aa;
    }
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
    ints: &Integrals<'_>,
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
        y.add(col.view(), &ints.ov_ov_last(k)?);
    }
    Ok(y.channels())
}

/// The ring kernels of one `k`, each `(v, o·v)`: `g[c,(jb)] = (kc|jb)`,
/// `j[c,(jb)] = (kj|bc)` and `m = 2 g − j`.
struct RingKernels {
    g: Array2<f64>,
    j: Array2<f64>,
    m: Array2<f64>,
}

impl RingKernels {
    /// From `J_k`'s rows `jraw` (`[j, (b, c)]`, [`Integrals::oo_vv`]).
    fn new(ints: &Integrals<'_>, k: usize, jraw: ArrayView2<'_, f64>) -> Result<Self, FerricError> {
        let (no, nv) = ints.dims(0);
        let g = ints.ov_ov((0, k), 0)?;
        let j = last_first(jraw, (no, nv, nv));
        let m = &g * 2.0 - &j;
        Ok(RingKernels { g, j, m })
    }
}

/// The ring terms of a panel of the residual, added as `2X − 2C` (see the
/// module notes); [`symmetrize_pairs`] then makes them
/// `Z_iajb + Z_jbia`. `T1` is read one `(i,k)` slab at a time; `J` is formed
/// [`ring_batch`] `k` at a time ([`Integrals::oo_vv`]).
fn ring_terms(
    ints: &mut Integrals<'_>,
    t1: &PanelStore,
    r: &mut SlabPanel<'_>,
    widths: &Widths,
) -> Result<(), FerricError> {
    let (no, _) = ints.dims(0);
    let mut buf = Vec::new();
    let kb = ring_batch(no, widths);
    for k0 in (0..no).step_by(kb) {
        let k1 = (k0 + kb).min(no);
        let jb = ints.oo_vv((0, (k0, k1)), 0, widths.k_block)?;
        for k in k0..k1 {
            let jraw = jb.slice(s![(k - k0) * no..(k - k0 + 1) * no, ..]);
            ring_k_terms(r, t1, (k, &mut buf), &RingKernels::new(ints, k, jraw)?)?;
        }
    }
    Ok(())
}

/// The ring terms of one `k` (see [`ring_terms`]): `X_i` fills the rows
/// `R[i, ·]`, so only the panel's `i` form it; `C_i` fills the column
/// `R[·, i]`, so every `i` forms the panel's block of it.
fn ring_k_terms(
    r: &mut SlabPanel<'_>,
    t1: &PanelStore,
    (k, buf): (usize, &mut Vec<f64>),
    kern: &RingKernels,
) -> Result<(), FerricError> {
    let nv = kern.g.nrows();
    let no = r.n2;
    for i in 0..no {
        if r.columns_of(Fixed::First(i)).is_some() {
            with_pair_slab(t1, (no, nv), (i, k), buf, |tik| {
                let mut x = Array2::zeros((nv, no * nv));
                gemm_acc(1.0, tik, kern.m.view(), &mut x.view_mut());
                gemm_acc(-1.0, tik.t(), kern.g.view(), &mut x.view_mut());
                r.add(Fixed::First(i), false, 2.0, x.view());
            })?;
        }
        let (l0, l1) = r.range;
        with_pair_slab(t1, (no, nv), (k, i), buf, |tki| {
            let c = ring_product(tki, &kern.j, nv, (l0, l1));
            r.add(Fixed::Second(i), false, -2.0, c.view());
        })?;
    }
    Ok(())
}

/// The hh ladder `R[(ij),(ab)] += Σ_kl (ik|jl) T[(kl),(ab)]` of a residual
/// panel, one GEMM per `T1` panel of `(k,l)` rows.
fn hole_ladder(
    ints: &Integrals<'_>,
    t1: &PanelStore,
    r: &mut SlabPanel<'_>,
) -> Result<(), FerricError> {
    let (no, nv) = ints.dims(0);
    let v = hole_matrix(SpinPair::whole(no, nv), ints.oo_oo(0, 0).view());
    hole_ladder_panel_into(v.view(), t1, r.range.0 * no, r.data)
}

/// The slabs `R[i, j]` of the first indices `range` of an `(no, nv)` closed
/// shell.
fn slabs(range: (usize, usize), (no, nv): (usize, usize), data: &mut [f64]) -> SlabPanel<'_> {
    SlabPanel {
        range,
        n2: no,
        nv: (nv, nv),
        data,
    }
}

/// The third-order energy by channel, `E3 = Σ R·T1` (the 2n+1 form of
/// `Σ c^(2) K`), with neither the residual nor its ladder kept: the packed pp
/// ladder is overlapped with `T1` block by block, then the hh and ring terms a
/// panel of `widths.r_occ` first indices at a time. The rings need no pair
/// swap here, since `T1` is pair symmetric.
fn third_order_energy(
    ints: &mut Integrals<'_>,
    t1: &PanelStore,
    widths: Widths,
) -> Result<UMp3Channels, FerricError> {
    let (no, nv) = ints.dims(0);
    if no * nv == 0 {
        return Ok(closed_channels(no, (0.0, 0.0)));
    }
    let (plus, minus) = {
        let (tp, tm) = pack_tau_store(t1, no, nv)?;
        ri_ladder_overlap(ints.b_vv()?, (no, nv), (&tp, &tm), widths.pp_rows)?
    };
    let mut sum = (plus + minus, minus);
    let step = widths.r_occ.clamp(1, no);
    let nvv = nv * nv;
    let mut data = vec![0.0f64; step * no * nvv];
    let mut buf = Vec::new();
    for i0 in (0..no).step_by(step) {
        let i1 = (i0 + step).min(no);
        let data = &mut data[..(i1 - i0) * no * nvv];
        data.fill(0.0);
        let mut panel = slabs((i0, i1), (no, nv), data);
        hole_ladder(ints, t1, &mut panel)?;
        ring_terms(ints, t1, &mut panel, &widths)?;
        for i in i0..i1 {
            let r = &panel.data[(i - i0) * no * nvv..(i - i0 + 1) * no * nvv];
            let rows = t1.with_rows(i * no, no, &mut buf, |t| {
                let t = t.to_slice().expect("whole rows are contiguous");
                t.par_chunks(nvv)
                    .zip(r.par_chunks(nvv))
                    .map(|(t, r)| channel_row(nv, t, r))
                    .collect::<Vec<_>>()
            })?;
            for (ab, aa) in rows {
                sum.0 += ab;
                sum.1 += aa;
            }
        }
    }
    Ok(closed_channels(no, sum))
}

/// The residual `R` of `T1` (see the module notes) with its ring terms not
/// yet symmetrized over the pair swap, as a store at `stores.r`, formed
/// `widths.r_occ` first indices at a time.
fn residual(
    ints: &mut Integrals<'_>,
    t1: &PanelStore,
    widths: CsOpmp3Widths,
    stores: Stores,
) -> Result<PanelStore, FerricError> {
    let (no, nv) = ints.dims(0);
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
        let z = PackedLadder::build(ints.b_vv()?, (no, nv), (&tp, &tm), widths.pp_rows, what)?;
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
            let mut panel = slabs((i0, i1), (no, nv), data);
            hole_ladder(ints, t1, &mut panel)?;
            match &z {
                Some(z) => z.add_into(i0 * no, panel.data)?,
                None => {
                    let (tp, tm) = pack_tau_store(t1, no, nv)?;
                    let taus = (&tp, &tm);
                    let rows = widths.pp_rows;
                    ri_ladder_store_rows_into(ints.b_vv()?, (no, nv), taus, rows, panel.data)?;
                }
            }
            ring_terms(ints, t1, &mut panel, &widths)
        })?;
    }
    Ok(r)
}

/// The inputs of a run: bases, operator, the active orbitals and their counts.
struct CsRun<'a> {
    obs: &'a PreparedBasis,
    aux: &'a PreparedBasis,
    op: Operator,
    orbs: [SpinOrbitals; 1],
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
            orbs: [orbs],
            shape,
            frozen_core,
        })
    }

    fn job(&self, output: Output) -> CsJob {
        CsJob {
            shape: self.shape,
            output,
        }
    }

    /// The factors and `T1` at `widths`, every column also given to `each`.
    fn first_order(
        &self,
        widths: Widths,
        stores: Stores,
        each: impl FnMut(ArrayView2<'_, f64>, &Array2<f64>),
    ) -> Result<(Integrals<'a>, PanelStore), FerricError> {
        let bases = (self.obs, self.aux, self.op);
        let ints = Integrals::ri(bases, &self.orbs, widths, &[stores.b_vv])?;
        let t1 = first_order(&ints, self.eps(), stores.t1, each)?;
        Ok((ints, t1))
    }

    fn eps(&self) -> (&[f64], &[f64]) {
        (&self.orbs[0].e_occ, &self.orbs[0].e_vir)
    }

    /// The energies alone at `widths` with the stores at `stores`.
    fn energies(&self, widths: Widths, stores: Stores) -> Result<CsMp3Energies, FerricError> {
        let mut e2 = (0.0, 0.0);
        let add = |col: ArrayView2<'_, f64>, kk: &Array2<f64>| add_column_energy(&mut e2, col, kk);
        let (mut ints, t1) = self.first_order(widths, stores, add)?;
        Ok(CsMp3Energies {
            e2: closed_channels(self.shape.no, e2),
            e3: third_order_energy(&mut ints, &t1, widths)?,
            peak_bytes: 0,
        })
    }

    /// The `W` matrices at `widths` with the stores at `stores`.
    fn run(
        &self,
        widths: CsOpmp3Widths,
        stores: Stores,
        peak_bytes: usize,
    ) -> Result<CsOpmp3Amplitudes, FerricError> {
        let shape = self.shape;
        let mut y = YAccumulator::new(shape.no);
        let (mut ints, t1) = self.first_order(widths, stores, |col, kk| y.add(col, kk))?;
        let w2 = y.channels();
        let r = residual(&mut ints, &t1, widths, stores)?;
        drop(t1);
        let (eo, ev) = self.eps();
        let w3 = third_order_w(&ints, &r, eo, ev)?;
        Ok(CsOpmp3Amplitudes {
            e2: w2.energies(),
            e3: w3.energies(),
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

/// The MP2 and MP3 energies of a closed shell ([`cs_mp3_energies`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsMp3Energies {
    /// Second-order energy by channel.
    pub e2: UMp3Channels,
    /// Third-order energy by channel.
    pub e3: UMp3Channels,
    /// Bytes the run pre-flighted and charged at its peak.
    pub peak_bytes: usize,
}

/// The second- and third-order energies of a closed-shell reference, from the
/// same `T1` and residual terms as [`cs_opmp3_w`] but without the `W`
/// matrices, their integrals or a stored residual. Memory, stores and widths
/// are decided the same way.
pub fn cs_mp3_energies(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    op: Operator,
    spin: UMp3SpinReference<'_>,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<CsMp3Energies, FerricError> {
    let run = CsRun::new(obs, aux, op, spin, frozen_core)?;
    let job = run.job(Output::Energies);
    let d = decide_run(&job, job.name(), memory_budget_bytes)?;
    let peak_bytes = d.plan.peak_bytes();
    let _charge = crate::rimp2::charge_mo_side(d.plan.label(), peak_bytes)?;
    let stores = Stores::at(d.widths, job.tiers(d.widths, &d.tiers));
    Ok(CsMp3Energies {
        peak_bytes,
        ..run.energies(d.widths, stores)?
    })
}

/// [`cs_mp3_energies`] at fixed `widths` with `T1` and `B_vv` at `tiers`,
/// without a budget, a plan or a pool charge (`peak_bytes` is 0).
pub fn cs_mp3_energies_at(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    op: Operator,
    spin: UMp3SpinReference<'_>,
    frozen_core: usize,
    widths: CsOpmp3Widths,
    tiers: CsOpmp3Tiers,
) -> Result<CsMp3Energies, FerricError> {
    let run = CsRun::new(obs, aux, op, spin, frozen_core)?;
    run.energies(widths, Stores::at(widths, tiers))
}

/// The plan of a [`cs_mp3_energies`] run at `shape` under `budget_bytes` and
/// `policy`, `disk_free` scratch bytes (`None`: ample), with its widths.
pub fn cs_mp3_plan(
    shape: CsOpmp3Shape,
    budget_bytes: usize,
    policy: StoragePolicy,
    disk_free: Option<u64>,
) -> (CsOpmp3Widths, MemoryPlan) {
    let job = CsJob {
        shape,
        output: Output::Energies,
    };
    let w = third_order_widths(&job, budget_bytes);
    let on = (policy, disk_free);
    let (plan, _) = decide_third_order(&job, w, budget_bytes, on, &mut |_, _| {});
    (w, plan)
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
/// [`decide_third_order`]): `T1`, the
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
    let job = run.job(Output::W);
    let d = decide_run(&job, job.name(), memory_budget_bytes)?;
    let peak = d.plan.peak_bytes();
    let _charge = crate::rimp2::charge_mo_side(d.plan.label(), peak)?;
    let stores = Stores::at(d.widths, job.tiers(d.widths, &d.tiers));
    run.run(d.widths, stores, peak)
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

/// The closed-shell pieces for amplitudes the caller holds dense, `[i,j,a,b]`
/// and pair symmetric, over any orthonormal orbitals (nothing here reads an
/// orbital energy): the local solves on a pattern. Everything is in memory
/// ([`dense_peak_bytes`]).
pub(crate) struct DenseClosedShell<'a> {
    ints: Integrals<'a>,
    widths: Widths,
}

/// The widths of [`DenseClosedShell`]: one panel per store, the pp ladder in
/// blocks of about one `a`.
fn dense_widths(shape: CsOpmp3Shape) -> Widths {
    let full = Widths::full(shape);
    Widths {
        pp_rows: PP_ROWS_MIN.max(shape.nv).min(full.pp_rows),
        ..full
    }
}

impl<'a> DenseClosedShell<'a> {
    pub(crate) fn new(
        bases: (&'a PreparedBasis, &'a PreparedBasis, Operator),
        orbs: &[SpinOrbitals; 1],
    ) -> Result<Self, FerricError> {
        let shape = CsOpmp3Shape {
            no: orbs[0].n(Space::Occ),
            nv: orbs[0].n(Space::Vir),
            nbas: bases.0.nbasis(),
            naux: bases.1.nbasis(),
        };
        let widths = dense_widths(shape);
        let vv = Stores::at(widths, CsOpmp3Tiers::MEMORY).b_vv;
        Ok(DenseClosedShell {
            ints: Integrals::ri(bases, orbs, widths, &[vv])?,
            widths,
        })
    }

    /// `K[i,j,a,b] = (ia|jb)`.
    pub(crate) fn pair_integrals(&self) -> Result<Array4<f64>, FerricError> {
        let (no, nv) = self.ints.dims(0);
        let mut k = Array4::zeros((no, no, nv, nv));
        let len = no * nv * nv;
        let data = k.as_slice_mut().expect("fresh");
        for (i, row) in data.chunks_mut(len.max(1)).enumerate() {
            let g = self.ints.ov_ov((0, i), 0)?; // [a, (j b)]
            slabs((i, i + 1), (no, nv), row).add(Fixed::First(i), false, 1.0, g.view());
        }
        Ok(k)
    }

    /// The residual of `t`, `[i,j,a,b]`, every term included.
    pub(crate) fn residual(&mut self, t: &Array4<f64>) -> Result<Array4<f64>, FerricError> {
        let (no, nv) = self.ints.dims(0);
        let (rows, cols) = (no * no, nv * nv);
        let flat = t.as_standard_layout().iter().copied().collect();
        let t1 = PanelStore::from_vec(rows, cols, rows.max(1), T1_LABEL, flat)?;
        let stores = Stores::at(self.widths, CsOpmp3Tiers::MEMORY);
        let r = residual(&mut self.ints, &t1, self.widths, stores)?;
        drop(t1);
        let mut out = Array4::zeros((no, no, nv, nv));
        let data = out.as_slice_mut().expect("fresh");
        let bufs = &mut [Vec::new(), Vec::new()];
        for (ij, slab) in data.chunks_mut(cols.max(1)).enumerate() {
            let (i, j) = (ij / no, ij % no);
            let [ij_buf, ji_buf] = bufs;
            with_pair_slab(&r, (no, nv), (i, j), ij_buf, |rij| {
                with_pair_slab(&r, (no, nv), (j, i), ji_buf, |rji| {
                    symmetrize_pairs((rij, rji), |_, _| 1.0, slab)
                })
            })??;
        }
        Ok(out)
    }

    /// The channels of `W` of the amplitudes `t`.
    pub(crate) fn w(&self, t: &Array4<f64>) -> Result<WChannels, FerricError> {
        let (no, nv) = self.ints.dims(0);
        let mut y = YAccumulator::new(no);
        for k in 0..no {
            let col = t.slice(s![.., k, .., ..]).as_standard_layout().into_owned();
            let col = col
                .into_shape_with_order((no, nv * nv))
                .expect("fresh copy");
            y.add(col.view(), &self.ints.ov_ov_last(k)?);
        }
        Ok(y.channels())
    }
}

/// `¼ Σ c^αα x^αα + ¼ Σ c^ββ x^ββ + Σ t x` of closed-shell amplitudes `t`
/// against `x` (integrals or a residual), both `[i,j,a,b]`.
pub(crate) fn dense_energy(t: &Array4<f64>, x: &Array4<f64>) -> f64 {
    let (no, _, nv, _) = t.dim();
    let (t, x) = (t.as_standard_layout(), x.as_standard_layout());
    let (t, x) = (t.as_slice().expect("std"), x.as_slice().expect("std"));
    let len = (nv * nv).max(1);
    let sum = t
        .chunks(len)
        .zip(x.chunks(len))
        .fold((0.0, 0.0), |s, (t, x)| {
            let (ab, aa) = channel_row(nv, t, x);
            (s.0 + ab, s.1 + aa)
        });
    closed_channels(no, sum).total()
}

/// Bytes a run over [`DenseClosedShell`] holds at its peak: the factors, the
/// caller's integrals and amplitudes and two more tensors of their size (`T1`
/// and `R` as the residual forms them, then `R` and `T2`), and the widest
/// stage on top.
pub(crate) fn dense_peak_bytes(shape: CsOpmp3Shape) -> usize {
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let w = dense_widths(shape);
    let (ovv, nvv) = (shape.ovv(), nv.saturating_mul(nv));
    let factors = naux.saturating_mul(no * (no + nv) + nvv);
    let build = (naux.saturating_pow(2).saturating_mul(3)).max(setup_elems(
        &[(no, nv, Tier::Memory)],
        (nbas, naux),
        w,
    ));
    let ladder = packed_tau_elems(no, nv).saturating_add(ladder_block_elems((no, nv), w.pp_rows));
    let rings = ovv
        .saturating_mul(5 + no)
        .saturating_add(nvv.saturating_mul(2));
    let stage = ladder
        .max(no.saturating_pow(4).saturating_mul(2))
        .max(rings);
    nbas.saturating_mul(no + nv)
        .saturating_add(factors)
        .saturating_add(build.max(shape.oovv().saturating_mul(4).saturating_add(stage)))
        .saturating_mul(8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::third_order::DISK_PANEL_ROWS_FIRST;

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
        decided(SHAPE, w, budget, policy, None)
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

    /// The RI setup charges what is alive in it: `L^-1`, the AO rows and a
    /// chunk of MO rows (`naux` here: one chunk), the `B_vv` rows being built
    /// unless they become the store, the producer's two copies of the virtual
    /// coefficients with its two row buffers, and no store that does not exist
    /// yet.
    #[test]
    fn setup_charges_the_mo_chunk_and_no_store_not_yet_formed() {
        let CsOpmp3Shape { nv, nbas, naux, .. } = SHAPE;
        let (nvv, a2) = (nv * nv, naux * naux);
        let own = 2 * nbas * nv + nbas * nv + nvv;
        let setup = |w: CsOpmp3Widths, t: &[Tier]| {
            let (plan, _) = cs_opmp3_memory_plan(SHAPE, w, usize::MAX, t);
            term(&plan, "RI setup")
        };
        let whole = CsOpmp3Widths::full(SHAPE);
        // T1 and R in memory are charged for the whole run: credited here.
        assert_eq!(
            setup(whole, &[]),
            a2 + naux * nbas * nbas + naux * nvv + own - 2 * SHAPE.oovv()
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
            a2 + 20 * nbas * nbas + (naux + 20 + 21) * nvv + own - (10 + 2 + 14) * nvv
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
        let (plan, _) = decided(shape, w, usize::MAX, memory, None);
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
    /// it formed in panels on disk. The floor is 2.71 GB: the narrowest pp block
    /// is packed in at most `PP_PACK_JOBS` pieces, each with one `nv²` row of
    /// scratch. From shapes only.
    #[test]
    fn s22_7_is_admitted_at_4_gb() {
        let floor = cs_opmp3_plan_auto(S22_7, 0).1.peak_bytes();
        assert!((2.70e9..2.72e9).contains(&(floor as f64)), "floor {floor}");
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

    /// Set in the child process of the test below, which limits its own files.
    #[cfg(unix)]
    const FILE_LIMIT_ENV: &str = "FERRIC_TEST_T1_FILE_LIMIT";

    /// From here on this process cannot write a file past `bytes`: such a write
    /// is the error `EFBIG`, as one on a full disk is `ENOSPC`.
    #[cfg(unix)]
    fn limit_file_size(bytes: usize) {
        // SAFETY: plain calls on a local struct. SIGXFSZ, which would end the
        // process, is ignored first.
        unsafe {
            libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
            let mut l: libc::rlimit = std::mem::zeroed();
            assert_eq!(libc::getrlimit(libc::RLIMIT_FSIZE, &mut l), 0);
            l.rlim_cur = bytes as libc::rlim_t;
            assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &l), 0);
        }
    }

    /// `T1` on disk where the very last row, and nothing before it, cannot be
    /// written. A helper thread writes it, so the failure is first seen when the
    /// writes are finished: that has to be an error of [`first_order`], not a
    /// panic. The limit holds for a whole process, hence the child.
    #[cfg(unix)]
    #[test]
    fn a_failed_last_write_of_t1_is_an_error() {
        use ferric_tensors::store::stream::STREAM_MIN_BYTES;
        if std::env::var_os(FILE_LIMIT_ENV).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "opmp3_closed_shell::tests::a_failed_last_write_of_t1_is_an_error",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(FILE_LIMIT_ENV, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{text}\n{err}");
            assert!(text.contains("1 passed"), "the child ran no test: {text}");
            return;
        }
        let (no, nv) = (2, 182);
        let row = nv * nv * 8;
        assert!(row >= STREAM_MIN_BYTES, "written by the caller itself");
        let b = Array2::from_shape_fn((3, no * nv), |(p, ia)| ((p + 7 * ia) as f64).sin());
        let ints = Integrals::of_b_ov((no, nv), b).unwrap();
        let (eo, ev) = (vec![-0.5; no], vec![0.5; nv]);
        let disk = Residency {
            tier: Tier::Disk,
            panel_rows: 1,
        };
        let run = |limit: Option<usize>| {
            let mut columns = 0;
            let t1 = first_order(&ints, (&eo, &ev), disk, |_, _| {
                columns += 1;
                // The file has its full size by now; only a write can fail.
                if let Some(bytes) = limit {
                    limit_file_size(bytes);
                }
            });
            (t1.map(|t| t.tier()), columns)
        };
        let (whole, _) = run(None);
        assert_eq!(whole.unwrap(), Tier::Disk);
        let (cut, columns) = run(Some((no * no - 1) * row));
        let err = cut.expect_err("the last row cannot be written").to_string();
        assert_eq!(columns, no, "failed before the last column: {err}");
        assert!(err.contains(T1_LABEL) && err.contains("write"), "{err}");
    }
}
