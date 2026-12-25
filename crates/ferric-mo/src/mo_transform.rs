//! AO-to-MO integral transformation for 3-center integrals.
//!
//! # DELIBERATELY NOT POOL-CHARGED (2026-09-17 memory-pool migration)
//!
//! The `transform_3center_*` functions are infallible (`-> Array3<f64>`, no
//! `Result`) and allocate a full `(naux, nleft, nright)` output while the
//! caller's `(naux, nao, nao)` AO tensor is a live `&` borrow -- two large
//! tensors co-resident, unbudgeted. They were left uncharged on purpose:
//!
//! 1. **Charging them means changing the signatures to `Result`**, because a
//!    hard charge has to be able to refuse.
//! 2. **The callers that matter are already charged at a better place.** The
//!    RI-MP2 energy lane does not come through here at all -- it uses
//!    `crate::mo_stream::stream_dressed_mo_band`, which streams aux-blocks and
//!    never materialises the dense AO tensor, and whose output IS charged.
//!    The dense-AO families (CC, EOM, FNO, LinLCCD, MP3, LCCD) charge the AO
//!    tensor and the dressed blocks in their own memory plans.
//! 3. **A charge here would double-count those.**
//!
//! Since 2026-12-05 those families build their dressed blocks through
//! `DressedRi`, which streams each block out of the AO tensor one aux chunk
//! at a time with the canonical streamer's kernels, so the undressed block and
//! a second full-size dressed copy are never co-resident (the old
//! `transform_3center` + `dress_3index` pair peaked at `2 x naux*d1*d2*8`).
//! `dress_3index` goes through the same `dress_flat`. The Laplace AO/MO
//! dressings and the QQR-screened attenuated MP2 keep their own GEMMs: routing
//! them here was measured (C12/cc-pVDZ Laplace MP2 and SOS-MP2, 2026-12-05) to
//! change nothing outside noise, so they were left alone.
//!
//! When a family's memory plan cannot hold the dense AO tensor,
//! `plan_ao_tensor` moves it to the tensor store: `DressedRi` then reads it
//! as panels of aux rows from scratch disk, or regenerates each panel from the
//! integrals on every pass, with the same bits as the dense tensor.

use crate::mo_rows::{DressRows, MO_STREAM_CHUNK};
use ferric_core::error::FerricError;
use ferric_core::memory::plan::MemoryPlan;
use ferric_tensors::grid::MIN_FREE_EXTENT;
use ferric_tensors::store::{
    decide_all, storage_policy, Panels, Residency, StoragePolicy, StoreWant, Tier,
};
use ndarray::{Array2, Array3, ArrayView2, Axis, CowArray, Ix2};
use rayon::prelude::*;

/// Transform a raw AO 3-center tensor `(P|μν)` to an MO block `(P|pq)` by
/// contracting each aux row P with `c_left^T (P|μν) c_right`.
///
/// The aux index P is embarrassingly parallel: each P owns a disjoint output
/// slab `mo[P,:,:]` and reads only its own `(P|μν)` AO slab, so we fan the
/// per-P GEMM pair across rayon (the old T4). BLAS stays serial inside each
/// closure (OPENBLAS_NUM_THREADS=1) — nested BLAS threads under rayon is the
/// documented dgetrf-crash footgun. The result is bit-identical to a serial
/// loop: each P's two GEMMs are computed independently and written to disjoint
/// rows, so there is no cross-P accumulation whose order could shift.
///
/// Contracts `c_left` (the SMALLER MO index, e.g. nocc for the `ov` transform)
/// first: `tmp = c_left^T · (P|μν)` costs `nao^2 * nleft`, then `tmp · c_right`
/// costs `nao * nleft * nright`. Contracting the larger index (`c_right`)
/// first instead — the old order — pays `nao^2 * nright` on the dominant first
/// GEMM, ~`nright/nleft` times more FLOPs when `nright ≫ nleft` (e.g. ~14x at
/// benzene/aug-cc-pVTZ, nocc=15 vs nvir=393). Matches PySCF's occupied-first
/// `ao2mo` contraction, Psi4's DFMP2 `form_Aia`, NWChem's `XF3cI_Step12b`, and
/// the same occupied-orbital-first pattern already applied to the SCF DF-K
/// exchange build (see `crates/ferric-scf/src/df_k.rs`'s `build_from_occ_impl`).
fn transform_3center(
    eri3_ao: &Array3<f64>,
    c_left: &Array2<f64>,
    c_right: &Array2<f64>,
) -> Array3<f64> {
    let naux = eri3_ao.shape()[0];
    let nleft = c_left.ncols();
    let nright = c_right.ncols();

    let mut mo = Array3::zeros((naux, nleft, nright));
    // par over aux P: disjoint output bands (one lane per aux row), independent
    // read of the matching AO slab. Zip the outer axes so each task gets its
    // own (P|μν) view and (P|pq) output view.
    ndarray::Zip::from(mo.axis_iter_mut(Axis(0)))
        .and(eri3_ao.axis_iter(Axis(0)))
        .into_par_iter()
        .for_each(|(mut mo_p, bp_ao)| {
            // B^P_pq = c_left^T * B^P_AO * c_right, left contraction first.
            let tmp = c_left.t().dot(&bp_ao);
            let bp_mo = tmp.dot(c_right);
            mo_p.assign(&bp_mo);
        });
    mo
}

/// Transform (P|mu nu) -> (P|ia) where i=occupied, a=virtual.
pub fn transform_3center_ov(
    eri3_ao: &Array3<f64>,
    c_occ: &Array2<f64>,
    c_vir: &Array2<f64>,
) -> Array3<f64> {
    transform_3center(eri3_ao, c_occ, c_vir)
}

/// Transform (P|mu nu) -> (P|ij) where i,j=occupied.
pub fn transform_3center_oo(eri3_ao: &Array3<f64>, c_occ: &Array2<f64>) -> Array3<f64> {
    transform_3center(eri3_ao, c_occ, c_occ)
}

/// Transform (P|mu nu) -> (P|ab) where a,b=virtual.
pub fn transform_3center_vv(eri3_ao: &Array3<f64>, c_vir: &Array2<f64>) -> Array3<f64> {
    transform_3center(eri3_ao, c_vir, c_vir)
}

/// Whitened GLOBAL occupied-occupied and (optionally) virtual-virtual RI
/// factors, `B_oo = V^{-1/2} (P|ik)` as `(naux, no²)` (column `i·no + k`) and
/// `B_vv = V^{-1/2} (P|ac)` as `(naux, nv²)` (column `a·nv + c`, only when
/// `c_vir` is given), from the AO 3-index tensor of `op` and the RI metric
/// `v2c`, through [`DressedRi`]: the AO tensor lives where the caller's plan
/// put it (`ao`, [`AoSetup::decide`]), and every block is streamed out of it in
/// one pass without a full-size undressed copy. Unlike the rest of this module it is fallible:
/// the metric inverse square root and the 3-index build can fail.
pub fn whitened_oo_vv(
    op: ferric_integrals::operator::Operator,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    v2c: &Array2<f64>,
    c_occ: &Array2<f64>,
    c_vir: Option<&Array2<f64>>,
    ao: AoTier,
) -> Result<(Array2<f64>, Option<Array2<f64>>), FerricError> {
    let vis = crate::metric::metric_inverse_sqrt(v2c, op)?;
    let ri = DressedRi::with_factor((op, obs, dfbs), ao, vis)?;
    match c_vir {
        Some(c_vir) => {
            let mut b = ri
                .flats(&[
                    crate::mo_factors::MoPair::new(c_occ, c_occ),
                    crate::mo_factors::MoPair::new(c_vir, c_vir),
                ])?
                .into_iter();
            Ok((b.next().expect("oo"), b.next()))
        }
        None => Ok((ri.flat(c_occ, c_occ)?, None)),
    }
}

/// Dress a 3-index MO block with the RI metric: `B^P_pq = (V^{-1/2})_{PQ} (Q|pq)`.
///
/// `eri3_mo` is `(naux, d1, d2)` already MO-transformed; `v_inv_sqrt` is
/// `(naux, naux)`. Goes through [`dress_flat`]. Production callers that still
/// hold the AO tensor use [`DressedRi`], which never forms the undressed block.
pub fn dress_3index(eri3_mo: &Array3<f64>, v_inv_sqrt: &Array2<f64>) -> Array3<f64> {
    let (naux, d1, d2) = eri3_mo.dim();
    let flat = eri3_mo
        .view()
        .into_shape_with_order((naux, d1 * d2))
        .unwrap();
    dress_flat(v_inv_sqrt, flat)
        .into_shape_with_order((naux, d1, d2))
        .unwrap()
}

/// `M · X` for a dressing matrix `M` (`(naux, naux)`, any factor with `MᵀM = V⁻¹`)
/// and `X` supplied one aux-row chunk at a time by `chunk_of(q0, q1)` (rows
/// `[q0, q1)` of `X`, `width` columns).
///
/// This is the dressing half of the canonical MO stream
/// ([`crate::mo_stream::stream_dressed_mo_band`]), on an input that is
/// already in memory: the same [`MO_STREAM_CHUNK`] k-blocking and the same
/// [`DressRows`] product, so for the Cholesky factor `L⁻¹` each chunk skips the
/// output rows above it (half the dense GEMM's flops) and the product runs
/// over the rayon pool with bits that do not depend on the thread count. Its
/// columns have no orbital structure here, so they run in tiles of
/// [`MIN_FREE_EXTENT`]: for the same `X` it returns the streamer's values, and
/// its bits where `X` is narrower than one tile.
fn dress_rows<'a>(
    m: &Array2<f64>,
    rows: &DressRows,
    width: usize,
    mut chunk_of: impl FnMut(usize, usize) -> CowArray<'a, f64, Ix2>,
) -> Array2<f64> {
    let (nout, naux) = m.dim();
    let mut b: Array2<f64> = ferric_core::memory::zeros_huge_paged((nout, width));
    let mut q0 = 0;
    while q0 < naux {
        let q1 = (q0 + MO_STREAM_CHUNK).min(naux);
        let x = chunk_of(q0, q1);
        rows.chunk(
            (m, MIN_FREE_EXTENT),
            (0, nout),
            (q0, q1),
            &x.view(),
            b.view_mut(),
        );
        q0 = q1;
    }
    b
}

/// `M · X` for a dressing matrix `M` and a flattened `(naux, width)` 3-index
/// tensor `X` already in memory (an MO block, or the AO tensor itself). See
/// `dress_rows`: triangle-skipping for the Cholesky factor, rayon-parallel,
/// thread-count independent.
pub fn dress_flat(m: &Array2<f64>, x: ArrayView2<'_, f64>) -> Array2<f64> {
    let rows = DressRows::of(m);
    let width = x.ncols();
    dress_rows(m, &rows, width, |q0, q1| {
        CowArray::from(x.slice_move(ndarray::s![q0..q1, ..]))
    })
}

/// Plan label of the AO 3-index tensor `(P|μν)` a [`DressedRi`] streams from.
/// Every dense-AO family reserves it under this name (a `Transient`), so
/// [`plan_ao_tensor`] can find it and re-charge it at its stored tier.
pub const AO_TENSOR_LABEL: &str = "eri3_ao (P|mn)";

/// Where a [`DressedRi`] keeps its AO tensor: decided by [`plan_ao_tensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AoTier {
    /// The whole `(naux, nao, nao)` tensor in core, charged by the method's
    /// plan only (today's behaviour, and the default).
    Dense,
    /// [`Panels`] of aux rows on scratch disk ([`Tier::Disk`]) or regenerated
    /// from the integrals on each pass ([`Tier::Recompute`]).
    Panels(Residency),
}

/// Decide where the AO tensor of a dense-AO family lives, from that method's
/// `plan` (which reserved it as [`AO_TENSOR_LABEL`], `Transient`).
///
/// The AO tensor is one recomputable [`StoreWant`] of `naux` rows of `nao²`,
/// decided by [`decide_all`] on the plan's SETUP stage: every resident (and
/// per-worker) term of `plan` beside the AO tensor. That is the stage the
/// tensor lives in (it is dropped once the dressed blocks are built), and that
/// stage's peak is never above the whole plan's when the AO tensor is the
/// largest transient, so a plan that fits keeps the tensor dense: default runs
/// keep today's tier, bits and pool charge. When it leaves memory, the plan's
/// AO reservation is re-declared at the panels that tier holds (two on disk,
/// one recomputed), so the caller's `check`/`commit` sees the smaller charge.
/// When even one panel does not fit the setup stage the plan is left as it is
/// and the caller's own check refuses, as before.
///
/// Call it after attaching the pool (`with_pool`) and before `commit`. The
/// panel width only sets the IO / integral granularity: dressing chunks sit at
/// global aux multiples ([`crate::mo_factors`]), so the tier never changes the
/// bits.
pub fn plan_ao_tensor(
    plan: &mut MemoryPlan,
    naux: usize,
    nao: usize,
) -> Result<AoTier, FerricError> {
    let setup = AoSetup {
        label: AO_TENSOR_LABEL,
        naux,
        nao,
        beside: 0,
        later: 0,
    };
    setup.decide(plan)
}

/// The setup stage of a method that builds its dressed blocks from the AO
/// tensor of a [`DressedRi`]: what it holds then, for a plan whose residents
/// are those of the solve that follows.
#[derive(Clone, Copy, Debug)]
pub struct AoSetup<'a> {
    /// The plan's `Transient` for this stage.
    pub label: &'a str,
    /// Auxiliary functions.
    pub naux: usize,
    /// AO functions.
    pub nao: usize,
    /// f64 held beside the AO tensor that no resident of the plan covers: the
    /// blocks being built and their scratch ([`dressed_setup_elems`]).
    pub beside: usize,
    /// f64 of the plan's residents that are allocated only after the setup.
    pub later: usize,
}

impl AoSetup<'_> {
    /// Declare the stage with `ao` f64 of the AO tensor in memory: what it
    /// holds above the residents the solve allocates later.
    pub fn reserve(&self, plan: &mut MemoryPlan, ao: usize) {
        plan.reserve(
            self.label,
            ao.saturating_add(self.beside).saturating_sub(self.later),
            ferric_core::memory::plan::Lifetime::Transient,
        );
    }

    /// [`reserve`](Self::reserve) with the whole AO tensor.
    pub fn reserve_dense(&self, plan: &mut MemoryPlan) {
        self.reserve(plan, self.naux.saturating_mul(self.row()));
    }

    /// [`reserve`](Self::reserve) at the least the storage policy allows: one
    /// recomputed row, or the whole tensor under `storage = "memory"`. For the
    /// decisions a method makes about the solve's tensors before the AO tensor
    /// takes what they leave ([`decide`](Self::decide)).
    pub fn reserve_least(&self, plan: &mut MemoryPlan) -> Result<(), FerricError> {
        match storage_policy()? {
            StoragePolicy::Memory => self.reserve_dense(plan),
            _ => self.reserve(plan, self.row()),
        }
        Ok(())
    }

    fn row(&self) -> usize {
        self.nao.saturating_mul(self.nao)
    }

    /// Put the AO tensor in memory, on disk or recomputed (see
    /// [`plan_ao_tensor`]) and declare the stage in `plan` accordingly.
    pub fn decide(&self, plan: &mut MemoryPlan) -> Result<AoTier, FerricError> {
        use ferric_core::memory::plan::{Lifetime, WidthRule, F64_BYTES};
        self.reserve_dense(plan);
        let mut stage = MemoryPlan::with_budget_bytes(
            plan.budget_bytes(),
            format!("{} [setup: AO 3-index tensor]", plan.label()),
        );
        let held: usize = plan
            .reservations()
            .iter()
            .filter(|r| r.label != self.label && r.lifetime != Lifetime::Transient)
            .fold(0, |n, r| n.saturating_add(r.bytes()));
        stage.reserve(
            "setup: beside the AO tensor",
            (held / F64_BYTES)
                .saturating_add(self.beside)
                .saturating_sub(self.later),
            Lifetime::Resident,
        );
        // Two panels (current + read-ahead) per row of width.
        let panel =
            stage.fit_width_aligned(self.row().saturating_mul(2), WidthRule::up_to(self.naux));
        let want = StoreWant::new(AO_TENSOR_LABEL, self.naux, self.row(), panel).recomputable();
        let Ok(decided) = decide_all(&mut stage, std::slice::from_ref(&want)) else {
            return Ok(AoTier::Dense);
        };
        let r = decided[0];
        if r.tier == Tier::Memory {
            return Ok(AoTier::Dense);
        }
        self.reserve(plan, want.charged_elems(r.tier));
        Ok(AoTier::Panels(r))
    }
}

/// f64 a [`DressedRi`] holds beside its AO tensor while it builds, in one
/// pass, dressed blocks of `width` MO pairs in total: the blocks, one MO chunk
/// of them, and the metric's dressing factor.
pub fn dressed_setup_elems(naux: usize, width: usize) -> usize {
    naux.saturating_add(MO_STREAM_CHUNK.min(naux))
        .saturating_mul(width)
        .saturating_add(naux.saturating_mul(naux))
}

/// The AO tensor behind a [`DressedRi`].
enum AoBacking<'a> {
    Dense(Array3<f64>),
    /// `(naux, nao²)` panels; behind a mutex because reading panels needs
    /// `&mut` and the blocks are requested through `&self`.
    Panels(std::sync::Mutex<Panels<'a>>),
}

/// Dressed RI MO blocks `B^P_pq = Σ_Q M[P,Q] (c_leftᵀ (Q|μν) c_right)[pq]` from
/// one AO 3-index tensor, for every family that holds that tensor
/// (CC, EOM, FNO, LinLCCD, U-CCSD, MP3, LCCD).
///
/// Each block is MO-transformed and dressed one `MO_STREAM_CHUNK`-row aux
/// chunk at a time (the canonical streamer's kernels,
/// `crate::mo_rows::mo_transform_rows` and `DressRows`), so building a block
/// holds the output plus one chunk, never a second full-size copy, and the
/// dressing skips the zero triangle of `L⁻¹`. Ask for every block a method
/// needs in one [`blocks`](Self::blocks) call: one pass over the AO tensor.
/// Drop this value to free the AO tensor.
///
/// # Where the AO tensor lives
///
/// By default ([`new`](Self::new), [`AoTier::Dense`]) the AO tensor is a
/// dense in-core array: the callers' memory plans already charge it as a
/// transient. When the method's plan says it does not fit
/// ([`plan_ao_tensor`]), [`with_tier`](Self::with_tier) builds it as
/// [`Panels`] of aux rows, either on scratch disk or recomputed from the
/// integrals ([`eri3_block`](ferric_integrals::threeindex::eri3_block), the
/// same values as the dense tensor's rows) on every pass. Every tier feeds the
/// same rows to the same global-aux dressing chunks ([`crate::mo_factors`]),
/// so all give the same bits.
pub struct DressedRi<'a> {
    ao: AoBacking<'a>,
    naux: usize,
    nao: usize,
    m: Array2<f64>,
}

impl<'a> DressedRi<'a> {
    /// The Coulomb-fitted (`(P|op|Q)` metric) blocks of `op`, dressed with the
    /// inverse Cholesky factor of the metric, from a dense AO tensor.
    pub fn new(
        op: ferric_integrals::operator::Operator,
        obs: &'a ferric_integrals::basis_bridge::PreparedBasis,
        dfbs: &'a ferric_integrals::basis_bridge::PreparedBasis,
    ) -> Result<Self, FerricError> {
        Self::with_tier(op, obs, dfbs, AoTier::Dense)
    }

    /// [`new`](Self::new) with the AO tensor where [`plan_ao_tensor`] put it.
    pub fn with_tier(
        op: ferric_integrals::operator::Operator,
        obs: &'a ferric_integrals::basis_bridge::PreparedBasis,
        dfbs: &'a ferric_integrals::basis_bridge::PreparedBasis,
        tier: AoTier,
    ) -> Result<Self, FerricError> {
        let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
        let m = crate::metric::cholesky_inverse_sqrt(&v2c)?;
        Self::with_factor((op, obs, dfbs), tier, m)
    }

    /// [`with_tier`](Self::with_tier) with the caller's dressing factor `m`
    /// (`MᵀM = V⁻¹`).
    pub fn with_factor(
        (op, obs, dfbs): (
            ferric_integrals::operator::Operator,
            &'a ferric_integrals::basis_bridge::PreparedBasis,
            &'a ferric_integrals::basis_bridge::PreparedBasis,
        ),
        tier: AoTier,
        m: Array2<f64>,
    ) -> Result<Self, FerricError> {
        Ok(match tier {
            AoTier::Dense => {
                Self::from_parts(ferric_integrals::threeindex::eri3_tensor(op, obs, dfbs)?, m)
            }
            AoTier::Panels(r) => {
                let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
                let panels =
                    Panels::build(naux, nao * nao, AO_TENSOR_LABEL, &r, move |p0, mut out| {
                        let out = out.as_slice_mut().expect("a whole panel is contiguous");
                        ferric_integrals::threeindex::eri3_block_into(
                            (op, obs, dfbs),
                            p0,
                            None,
                            out,
                        )
                    })?;
                Self {
                    naux,
                    nao,
                    ao: AoBacking::Panels(std::sync::Mutex::new(panels)),
                    m,
                }
            }
        })
    }

    /// From a caller-built AO tensor `(naux, nao, nao)` (e.g. a screened one)
    /// and dressing factor `m` (`MᵀM = V⁻¹`).
    pub fn from_parts(eri3_ao: Array3<f64>, m: Array2<f64>) -> Self {
        Self {
            naux: eri3_ao.shape()[0],
            nao: eri3_ao.shape()[1],
            ao: AoBacking::Dense(eri3_ao),
            m,
        }
    }

    /// Number of auxiliary functions.
    pub fn naux(&self) -> usize {
        self.naux
    }

    /// Where the AO tensor lives.
    pub fn tier(&self) -> Tier {
        match &self.ao {
            AoBacking::Dense(_) => Tier::Memory,
            AoBacking::Panels(p) => p.lock().map(|p| p.tier()).unwrap_or(Tier::Disk),
        }
    }

    /// The dressed block flattened to `(naux, nleft·nright)`.
    pub fn flat(
        &self,
        c_left: &Array2<f64>,
        c_right: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        Ok(self
            .flats(&[crate::mo_factors::MoPair::new(c_left, c_right)])?
            .pop()
            .expect("one pair in, one block out"))
    }

    /// Every pair's dressed block, flattened to `(naux, nleft·nright)`, from
    /// one pass over the AO tensor (each the bits of [`flat`](Self::flat)).
    pub fn flats(
        &self,
        pairs: &[crate::mo_factors::MoPair<'_>],
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        match &self.ao {
            AoBacking::Dense(eri3_ao) => Ok(crate::mo_factors::dressed_mo_blocks_dense(
                eri3_ao.view(),
                &self.m,
                pairs,
                MO_STREAM_CHUNK,
            )),
            AoBacking::Panels(panels) => {
                let mut panels = panels
                    .lock()
                    .map_err(|_| FerricError::General("DressedRi: poisoned AO panels".into()))?;
                let mut stream = crate::mo_factors::DressStream::new(
                    &self.m,
                    pairs,
                    (0, self.naux),
                    MO_STREAM_CHUNK,
                );
                let nao = self.nao;
                panels.for_each_panel(|p0, rows| {
                    let ao = rows
                        .into_shape_with_order((rows.nrows(), nao, nao))
                        .map_err(|e| FerricError::General(format!("AO panel shape: {e}")))?;
                    stream.feed(p0, ao)
                })?;
                Ok(stream.finish())
            }
        }
    }

    /// [`flats`](Self::flats) shaped `(naux, nleft, nright)`.
    pub fn blocks(
        &self,
        pairs: &[crate::mo_factors::MoPair<'_>],
    ) -> Result<Vec<Array3<f64>>, FerricError> {
        let naux = self.naux();
        Ok(self
            .flats(pairs)?
            .into_iter()
            .zip(pairs)
            .map(|(f, p)| {
                f.into_shape_with_order((naux, p.left.ncols(), p.right.ncols()))
                    .expect("(naux, nleft*nright) is contiguous")
            })
            .collect())
    }

    /// The dressed block `(naux, nleft, nright)`.
    pub fn block(
        &self,
        c_left: &Array2<f64>,
        c_right: &Array2<f64>,
    ) -> Result<Array3<f64>, FerricError> {
        Ok(self
            .blocks(&[crate::mo_factors::MoPair::new(c_left, c_right)])?
            .pop()
            .expect("one pair in, one block out"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_identity() {
        // With identity MO coefficients, (P|ia) should equal (P|i,a)
        let naux = 2;
        let nbas = 3;
        let nocc = 1;
        let nvir = 2;

        let mut eri3 = Array3::zeros((naux, nbas, nbas));
        eri3[(0, 0, 1)] = 1.0;
        eri3[(0, 1, 0)] = 1.0;
        eri3[(1, 0, 2)] = 2.0;
        eri3[(1, 2, 0)] = 2.0;

        // c_occ picks out column 0
        let mut c_occ = Array2::zeros((nbas, nocc));
        c_occ[(0, 0)] = 1.0;

        // c_vir picks out columns 1,2
        let mut c_vir = Array2::zeros((nbas, nvir));
        c_vir[(1, 0)] = 1.0;
        c_vir[(2, 1)] = 1.0;

        let mo = transform_3center_ov(&eri3, &c_occ, &c_vir);
        assert_eq!(mo.shape(), &[naux, nocc, nvir]);
        // (0|0,1) via identity: eri3[(0,0,1)] = 1.0 -> mo[(0,0,0)] = 1.0
        assert!((mo[(0, 0, 0)] - 1.0).abs() < 1e-12);
        // (1|0,2) via identity: eri3[(1,0,2)] = 2.0 -> mo[(1,0,1)] = 2.0
        assert!((mo[(1, 0, 1)] - 2.0).abs() < 1e-12);
    }

    /// Serial reference for the par-over-aux-P transform: the same per-P loop
    /// (left-operand-first contraction, matching `transform_3center`'s current
    /// order), kept here so the test proves the rayon version is bit-for-bit
    /// identical (f64::to_bits), not merely close.
    fn transform_serial(
        eri3_ao: &Array3<f64>,
        c_left: &Array2<f64>,
        c_right: &Array2<f64>,
    ) -> Array3<f64> {
        let naux = eri3_ao.shape()[0];
        let mut mo = Array3::zeros((naux, c_left.ncols(), c_right.ncols()));
        for p in 0..naux {
            let bp_ao = eri3_ao.slice(ndarray::s![p, .., ..]);
            let tmp = c_left.t().dot(&bp_ao);
            let bp_mo = tmp.dot(c_right);
            mo.slice_mut(ndarray::s![p, .., ..]).assign(&bp_mo);
        }
        mo
    }

    #[test]
    fn par_transform_bit_identical_to_serial() {
        // Deterministic pseudo-random tensors (LCG) so the test is reproducible
        // and every element is nonzero — the par/serial paths must agree to the
        // last bit for ov, oo, and vv transforms.
        let naux = 37;
        let nao = 11;
        let nleft = 4;
        let nright = 6;

        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };

        let mut eri3 = Array3::<f64>::zeros((naux, nao, nao));
        for v in eri3.iter_mut() {
            *v = next();
        }
        let mut c_left = Array2::<f64>::zeros((nao, nleft));
        for v in c_left.iter_mut() {
            *v = next();
        }
        let mut c_right = Array2::<f64>::zeros((nao, nright));
        for v in c_right.iter_mut() {
            *v = next();
        }

        let par = transform_3center(&eri3, &c_left, &c_right);
        let serial = transform_serial(&eri3, &c_left, &c_right);
        assert_eq!(par.shape(), serial.shape());
        for (a, b) in par.iter().zip(serial.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "par transform not bit-identical to serial: {a} vs {b}"
            );
        }

        // Same guarantee for the square (oo / vv) transform.
        let par_sq = transform_3center(&eri3, &c_left, &c_left);
        let serial_sq = transform_serial(&eri3, &c_left, &c_left);
        for (a, b) in par_sq.iter().zip(serial_sq.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "square par transform not bit-identical"
            );
        }
    }

    /// Deterministic values in [-0.5, 0.5).
    fn lcg_fill(n: usize, mut seed: u64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    /// `dress_flat` is `M · X`: equal to the dense GEMM to rounding for a
    /// lower-triangular factor (the skipped triangle) AND a dense one (no
    /// skip), with `naux` spanning two `MO_STREAM_CHUNK` chunks and an
    /// unaligned remainder. Mutation seen to fail (2026-12-05): dropping the
    /// last chunk in `dress_rows` misses by O(1).
    #[test]
    fn dress_flat_is_the_dense_product() {
        let naux = MO_STREAM_CHUNK + 45;
        let width = 23;
        let x = Array2::from_shape_vec((naux, width), lcg_fill(naux * width, 7)).unwrap();
        let dense = Array2::from_shape_vec((naux, naux), lcg_fill(naux * naux, 11)).unwrap();
        let mut lower = dense.clone();
        for p in 0..naux {
            for q in p + 1..naux {
                lower[(p, q)] = 0.0;
            }
        }
        for m in [&lower, &dense] {
            let want = m.dot(&x);
            let got = dress_flat(m, x.view());
            let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let err = (&got - &want).iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(
                err <= 1e-13 * scale,
                "dress_flat vs dot: {err:.2e} (scale {scale:.2e})"
            );
        }
    }

    /// `DressedRi::flat` (chunked transform + dress) returns the bits of
    /// `dress_flat` on the full `transform_3center` output: the per-row MO
    /// transform is the same two GEMMs, and the dressing sees the same chunks.
    #[test]
    fn dressed_ri_flat_matches_transform_then_dress_bit_for_bit() {
        let (naux, nao, nl, nr) = (MO_STREAM_CHUNK + 9, 7, 3, 5);
        let eri3 = Array3::from_shape_vec((naux, nao, nao), lcg_fill(naux * nao * nao, 3)).unwrap();
        let mut m = Array2::from_shape_vec((naux, naux), lcg_fill(naux * naux, 5)).unwrap();
        for p in 0..naux {
            for q in p + 1..naux {
                m[(p, q)] = 0.0;
            }
        }
        let cl = Array2::from_shape_vec((nao, nl), lcg_fill(nao * nl, 13)).unwrap();
        let cr = Array2::from_shape_vec((nao, nr), lcg_fill(nao * nr, 17)).unwrap();
        let reference = dress_flat(
            &m,
            transform_3center(&eri3, &cl, &cr)
                .into_shape_with_order((naux, nl * nr))
                .unwrap()
                .view(),
        );
        let got = DressedRi::from_parts(eri3, m).flat(&cl, &cr).unwrap();
        assert!(got
            .iter()
            .zip(reference.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
