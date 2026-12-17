//! Integral-direct (RI) particle-particle ladder for closed-shell CCSD.
//!
//! # What this replaces
//!
//! The dense spin-adapted CCSD in [`crate::ccsd_closed_shell`] holds the
//! `(ac|bd)` block in core: one `nv⁴` buffer through the iterations and two
//! during setup, which is what its memory plan charges. Its peak RSS therefore
//! scales as `nv⁴`, a *basis-size* ceiling, not an atom-count one.
//!
//! This module computes the same contraction
//!
//! ```text
//!   Z[i,j,a,b] = Σ_cd W_abcd · tau[i,j,c,d]
//!   W_abcd     = (ac|bd) − Σ_k (kd|ac) t1[k,b] − Σ_k (kc|bd) t1[k,a]
//! ```
//!
//! **without holding the `nv⁴` chemist block or `W_abcd`.** Peak virtual-side
//! scratch is one panel of at most `blk · nv³` for a block width `blk ≤ nv`
//! (the dense route holds the packed `(ac|bd)` block, `nv²·nv(nv+1)/2`), and
//! narrower panels when the budget requires, so the memory floor is `nv³` × a
//! constant.
//!
//! # The factorization
//!
//! With the dressed RI 3-index blocks `B^P_pq` (`(pq|rs) = Σ_P B^P_pq B^P_rs`),
//! define the **t1-dressed virtual-virtual block**
//!
//! ```text
//!   Bx[P,b,d] = − Σ_k B_ov[P,k,d] · t1[k,b]        (shape naux × nv × nv)
//! ```
//!
//! Then, term by term:
//!
//! ```text
//!   (ac|bd)              = Σ_P B_vv[P,a,c] · B_vv[P,b,d]
//!   − Σ_k (kc|bd) t1[k,a] = Σ_P Bx[P,a,c]   · B_vv[P,b,d]
//!   − Σ_k (kd|ac) t1[k,b] = Σ_P B_vv[P,a,c] · Bx[P,b,d]
//! ```
//!
//! so, summing,
//!
//! ```text
//!   W_abcd = Σ_P [ (B_vv + Bx)[P,a,c] · B_vv[P,b,d] + B_vv[P,a,c] · Bx[P,b,d] ]
//! ```
//!
//! Note the *absent* `Bx·Bx` term: that would be the `t1²` piece, which the
//! Hirata/PySCF `cc_Wvvvv` intermediate does not contain either (the quadratic
//! t1 contribution enters the T2 equation through `tau`, not through W). Keeping
//! the two cross terms and dropping `Bx·Bx` reproduces the dense `W_abcd`
//! **exactly**, not approximately — this is an algebraic refactor of the same
//! expression, so agreement with the dense path is at RI-*identical* level
//! (both sides use the same `B`), i.e. machine precision, not the RI floor.
//!
//! `Bx` costs `naux · nv²` — the same size class as `B_vv` itself, which the
//! dense path already holds. The only `nv⁴`-class buffer is the panel itself,
//! and only at full block width.
//!
//! # Blocking
//!
//! The contraction is pair-packed (see the notes above `packed_vacbd`):
//! `Z` splits into a part symmetric and a part antisymmetric under the pair
//! swaps, each a GEMM over packed pairs, about a quarter of the unpacked
//! `no²·nv⁴`. Because `W_abcd = W_badc`, only the rows of pairs `(a, b ≥ a)` of
//! `W` are needed: half the panel GEMMs of an unpacked rebuild.
//!
//! We loop over blocks of the first virtual index `a`; each `a` of a block is
//! one rayon job, which
//!
//! 1. forms `W_abcd` for all `b ≥ a` at `[(b,d), c]` as ONE GEMM of shape
//!    `((nv−a)·nv) × naux × nv` with `L = B_vv + Bx` (the `(B_vv+Bx)·B_vv`
//!    half), plus a second accumulated with `L = B_vv`, `R = Bx`, written
//!    straight into its slot of the panel;
//! 2. packs each `[d][c]` block of the slot in place into the `C⁺|C⁻` row of
//!    pair `(a,b)`;
//! 3. writes its rows of `Z⁺ = C⁺τ⁺ᵀ` and `Z⁻ = C⁻τ⁻ᵀ` (one GEMM each, `k` =
//!    the packed `c ≤ d` pairs).
//!
//! Job `a` owns its panel slot and its `Z±` rows, disjoint from every other
//! job's, so there is no reduction, and each job is the same sequence of
//! single-thread GEMMs at any thread count (bit-identical across
//! `RAYON_NUM_THREADS`). The parallel width is the block width, so a budget
//! that forces narrow blocks also narrows the parallelism. **RI is slower than
//! dense per iteration** (measured numbers in `site/src/methods/cc.md`); the
//! win is the ceiling, not speed, which is why `CcsdLadder::Auto` only takes it
//! when the dense plan does not fit.
//!
//! # Memory accounting
//!
//! Per call, virtual-side scratch is:
//!
//! ```text
//!   panel : ≤ blk · nv³ f64      (slot a is (nv−a)·nv²; allocated once per call)
//!   bx, L : naux · nv² f64 each  (loop-invariant, built once per iteration)
//!   τ±, Z±: packed_ladder_scratch_elems(no, nv) f64, plus the no²·nv² result
//! ```
//!
//! Every GEMM writes through `einsum_dyn_into` into preallocated storage
//! (BLAS `beta = 0` then `beta = 1` for the two panel halves). Writing the
//! second half as `panel += &(...).dot(...)` instead would allocate a SECOND
//! panel-sized temporary — that was measured as a real ~1.1 GB of avoidable
//! peak on alkane_5/cc-pVDZ, so this is a load-bearing detail.
//!
//! `ccsd_closed_shell::plan_ladder` picks `blk` as the widest width whose
//! whole-run `MemoryPlan` still fits — the panel is one more reservation on
//! the same plan as everything else, not a separate fraction of the budget —
//! and the choice is *enforced*: a budget too small for even `blk = 1` is a
//! hard error naming this scratch, never a best-effort that walks into an OOM.
//!
//! # Measured: dense vs RI
//!
//! (Before the pair packing of 2026-12-05, which cut both routes' ladder
//! flops and halved the dense route's resident block; kept as the record of
//! why Auto prefers dense.)
//!
//! Alkane/cc-pVDZ, one route per process (`VmHWM` never resets), routes
//! interleaved, `OPENBLAS_NUM_THREADS=1`, `RAYON_NUM_THREADS=4`, load average
//! 3-6 from other jobs, measured 2026-10-26 with
//! `benchmarks/harness/examples/ri_ccsd_memory.rs`. RI ran at full block width
//! (`blk = nv`, the default-budget choice). Per-iteration time: 3 repeats per
//! route for alkane_3, 2 for alkane_4/5; peak RSS: one converged run each.
//!
//! ```text
//!   system    nv   peak RSS dense  RI      per-iteration dense  RI      RI/dense
//!   alkane_3  69   1.50 GB   0.70 GB       1.27 s    1.64 s     1.30
//!   alkane_4  89   3.79 GB   1.67 GB       3.2-3.7 s 5.2-5.3 s  1.50
//!   alkane_5  109  7.90 GB   3.40 GB       8.8-10.8 s 14.5 s    1.48
//! ```
//!
//! Energies are identical to all 10 printed digits. The rebuild costs
//! 1.3-1.5x per iteration, so `CcsdLadder::Auto` takes this route only when
//! the dense plan does not fit the budget.
//!
//! What is NOT removed: `ovvv` (`no·nv³`) is still built in core by
//! [`crate::ccsd_closed_shell`] and is now the largest single virtual-side
//! tensor. It is 0.22 GB at alkane_5 but ~597 GB at drug-fragment scale
//! (`no=170, nv=760`), where `vvvv` would have been ~2669 GB — so this change
//! removes the dominant wall, not the last one.

use ferric_core::FerricError;
use ferric_integrals::blas_threads::with_blas_threads;
use ferric_tensors::einsum_dyn_into;
use ndarray::{s, Array2, ArrayD, ArrayView2, ArrayViewMut2, IxDyn};
use rayon::prelude::*;

// ===================== pair-packed ladder (both routes) =====================
//
// The ladder `Z_ijab = Σ_cd W_abcd τ_ijcd` has two symmetries in closed-shell
// CCSD: `τ_ijcd = τ_jidc` (t2 and t1⊗t1 are symmetric under the pair swap) and
// `W_abcd = W_badc` (`(ac|bd) = (bd|ac)`, and the two t1 dressings map into
// each other). Splitting both factors into parts symmetric and antisymmetric
// under `c↔d`,
//
//   τ±_{ij,cd} = ½(τ_ijcd ± τ_ijdc),   W±_{ab,cd} = ½(W_abcd ± W_abdc),
//
// gives `Z = Z⁺ + Z⁻` with `Z^±_ijab = Σ_cd W^±_abcd τ^±_ijcd` (the cross terms
// vanish: a symmetric times an antisymmetric matrix sums to zero). `Z⁺` is
// symmetric in `(i,j)` and in `(a,b)`, `Z⁻` antisymmetric in both, so each is
// one GEMM over packed pairs `i≤j`, `a≤b`, `c≤d` (`Z⁻`: strict `<`), with the
// off-diagonal `c<d` weight 2 folded into the packed `W` rows:
//
//   C⁺[(a≤b), (c≤d)] = W_abcd + W_abdc  (c<d),  W_abcc  (c=d)
//   C⁻[(a≤b), (c<d)] = W_abcd − W_abdc           (the a=b row is 0)
//   τ⁺[(i≤j), (c≤d)] = ½(τ_ijcd + τ_ijdc)  (c<d),  τ_ijcc  (c=d)
//   τ⁻[(i<j), (c<d)] = ½(τ_ijcd − τ_ijdc)
//   Z⁺ = C⁺ τ⁺ᵀ,  Z⁻ = C⁻ τ⁻ᵀ,
//   Z_ijab = Z⁺[(ab),(ij)] + s_ij s_ab Z⁻[(ab),(ij)]   (s = −1 for a swapped pair;
//                                                     no Z⁻ when i=j or a=b)
//
// That is about a quarter of the `no²·nv⁴` GEMM. Only the `i≤j` half of τ is
// read, so the result is the ladder of the pair-symmetrized τ: identical in
// exact arithmetic, and different from the unpacked ladder at rounding level
// when τ's symmetry holds only to rounding (as it does in the solver).
// Derivation check: scripts/queue/out/perf-2026-12-05/fix-ccladder/
// packed_ladder_check.py (numpy, with the two mutations below shown visible).
//
// The C⁺ and C⁻ rows of one pair `(a,b)` sit side by side in ONE row of
// length `nv²` (`npair(nv) + npair_strict(nv) = nv²`), which is exactly the
// size of the `[d][c]` block of `W_ab··` they are packed from; so the rows of
// all `b ≥ a` for one `a` are packed in place over the GEMM that produced them.

/// Packed index of the pair `(lo, hi)`, `lo ≤ hi < n`: row-major upper
/// triangle including the diagonal.
#[inline]
fn tri(lo: usize, hi: usize, n: usize) -> usize {
    lo * (2 * n - lo + 1) / 2 + (hi - lo)
}

/// Packed index of the pair `(lo, hi)`, `lo < hi < n`: row-major strict upper
/// triangle.
#[inline]
fn tri_strict(lo: usize, hi: usize, n: usize) -> usize {
    lo * (2 * n - lo - 1) / 2 + (hi - lo - 1)
}

/// Pairs `lo ≤ hi < n`.
pub(crate) fn npair(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Pairs `lo < hi < n`.
pub(crate) fn npair_strict(n: usize) -> usize {
    n * n.saturating_sub(1) / 2
}

/// Elements of the packed-ladder scratch one ladder call holds besides its
/// `no²·nv²` result: `τ⁺`, `τ⁻`, `Z⁺` and `Z⁻` (whose rows run over all
/// `a ≤ b`, the `a = b` rows being zero).
pub fn packed_ladder_scratch_elems(no: usize, nv: usize) -> usize {
    let (po, pom) = (npair(no), npair_strict(no));
    let (pv, pvm) = (npair(nv), npair_strict(nv));
    po.saturating_mul(pv)
        .saturating_add(pom.saturating_mul(pvm))
        .saturating_add(pv.saturating_mul(po.saturating_add(pom)))
}

/// Elements of the RI ladder's `W` panel at `a`-block width `blk`: slot `a`
/// holds the `(nv − a)·nv²` rows of pairs `(a, b ≥ a)`, and the panel is
/// sized for the first (widest) block, `a = 0..blk`.
pub fn ri_panel_elems(nv: usize, blk: usize) -> usize {
    let blk = blk.min(nv);
    (0..blk)
        .map(|a| (nv - a).saturating_mul(nv.saturating_mul(nv)))
        .fold(0usize, usize::saturating_add)
}

/// Elements of the packed `W` block: `npair(nv)` rows of `nv²`.
pub fn packed_w_elems(nv: usize) -> usize {
    npair(nv).saturating_mul(nv.saturating_mul(nv))
}

/// `(τ⁺, τ⁻)` from `tau` `(no, no, nv, nv)`; see the module notes above.
fn pack_tau(tau: &ArrayD<f64>, no: usize, nv: usize) -> (Array2<f64>, Array2<f64>) {
    let tau = tau.as_standard_layout();
    let t = tau.as_slice().expect("standard layout");
    let nvv = nv * nv;
    let (pv, pvm) = (npair(nv), npair_strict(nv));
    let mut tp = Array2::<f64>::zeros((npair(no), pv));
    let mut tm = Array2::<f64>::zeros((npair_strict(no), pvm));
    let pairs_le: Vec<(usize, usize)> =
        (0..no).flat_map(|i| (i..no).map(move |j| (i, j))).collect();
    let pairs_lt: Vec<(usize, usize)> = (0..no)
        .flat_map(|i| (i + 1..no).map(move |j| (i, j)))
        .collect();
    if pv > 0 {
        tp.as_slice_mut()
            .expect("fresh")
            .par_chunks_mut(pv)
            .zip(pairs_le.par_iter())
            .for_each(|(row, &(i, j))| {
                let m = &t[(i * no + j) * nvv..(i * no + j + 1) * nvv];
                let mut r = 0;
                for c in 0..nv {
                    row[r] = m[c * nv + c];
                    r += 1;
                    for d in c + 1..nv {
                        row[r] = 0.5 * (m[c * nv + d] + m[d * nv + c]);
                        r += 1;
                    }
                }
            });
    }
    if pvm > 0 {
        tm.as_slice_mut()
            .expect("fresh")
            .par_chunks_mut(pvm)
            .zip(pairs_lt.par_iter())
            .for_each(|(row, &(i, j))| {
                let m = &t[(i * no + j) * nvv..(i * no + j + 1) * nvv];
                let mut r = 0;
                for c in 0..nv {
                    for d in c + 1..nv {
                        row[r] = 0.5 * (m[c * nv + d] - m[d * nv + c]);
                        r += 1;
                    }
                }
            });
    }
    (tp, tm)
}

/// Fill the packed `C⁺ | C⁻` rows of the pairs `(a, b)`, `b = a..nv`, into
/// `out` (`(nv−a)·nv²` elements, row `b−a` holding pair `(a,b)`).
///
/// `W_abcd = Σ_P L[P,(a,c)] R[P,(b,d)] + Σ_P R[P,(a,c)] X[P,(b,d)]` with
/// `R = B_vv`, `L = B_vv + Bx` and `X = Bx` (the t1-dressed RI ladder), or
/// `L = R` and no `X` (the bare `(ac|bd)` of the dense route). One GEMM
/// writes `W_abcd` at `[(b,d), c]` straight into `out`; each `nv²` block of
/// it is then packed in place through `tmp` (`nv²` elements).
///
/// Serial (single-thread GEMMs when called from a rayon job), so its bits do
/// not depend on the thread count.
fn fill_packed_w_rows(
    a: usize,
    nv: usize,
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    out: &mut [f64],
    tmp: &mut [f64],
) -> Result<(), FerricError> {
    let nvv = nv * nv;
    let pv = npair(nv);
    let m = (nv - a) * nv;
    let gemm_err = |e| FerricError::General(format!("packed ladder W rows: {e}"));
    {
        let mut o = ArrayViewMut2::from_shape((m, nv), &mut *out)
            .map_err(|e| FerricError::General(format!("packed ladder W rows: {e}")))?;
        let ac = a * nv..(a + 1) * nv;
        // out[(b,d), c] = Σ_P R[P,(b,d)] L[P,(a,c)]
        einsum_dyn_into(
            "pm,pn->mn",
            r_flat.slice(s![.., a * nv..]).into_dyn(),
            l_flat.slice(s![.., ac.clone()]).into_dyn(),
            o.view_mut().into_dyn(),
            1.0,
            0.0,
        )
        .map_err(gemm_err)?;
        if let Some(x) = x_flat {
            // += Σ_P X[P,(b,d)] R[P,(a,c)]
            einsum_dyn_into(
                "pm,pn->mn",
                x.slice(s![.., a * nv..]).into_dyn(),
                r_flat.slice(s![.., ac]).into_dyn(),
                o.view_mut().into_dyn(),
                1.0,
                1.0,
            )
            .map_err(gemm_err)?;
        }
    }
    for (bl, block) in out.chunks_exact_mut(nvv).enumerate() {
        // tmp[d*nv + c] = W_abcd, so W_abdc = tmp[c*nv + d].
        tmp.copy_from_slice(block);
        let (plus, minus) = block.split_at_mut(pv);
        let mut r = 0;
        for c in 0..nv {
            plus[r] = tmp[c * nv + c];
            r += 1;
            for d in c + 1..nv {
                plus[r] = tmp[d * nv + c] + tmp[c * nv + d];
                r += 1;
            }
        }
        if bl == 0 {
            // a = b: W_aacd = W_aadc, so the antisymmetric row is zero.
            minus.fill(0.0);
        } else {
            let mut r = 0;
            for c in 0..nv {
                for d in c + 1..nv {
                    minus[r] = tmp[d * nv + c] - tmp[c * nv + d];
                    r += 1;
                }
            }
        }
    }
    Ok(())
}

/// `Z⁺ = C⁺ τ⁺ᵀ` and `Z⁻ = C⁻ τ⁻ᵀ` for the packed rows `c` (`rows × nv²`),
/// written into `zp` (`rows × npair(no)`) and `zm` (`rows × npair_strict(no)`).
fn packed_ladder_gemms(
    c: &ArrayView2<f64>,
    tp: &Array2<f64>,
    tm: &Array2<f64>,
    zp: ArrayViewMut2<f64>,
    zm: ArrayViewMut2<f64>,
) -> Result<(), FerricError> {
    let pv = tp.ncols();
    let err = |e| FerricError::General(format!("packed ladder GEMM: {e}"));
    einsum_dyn_into(
        "pr,qr->pq",
        c.slice(s![.., ..pv]).into_dyn(),
        tp.view().into_dyn(),
        zp.into_dyn(),
        1.0,
        0.0,
    )
    .map_err(err)?;
    einsum_dyn_into(
        "pr,qr->pq",
        c.slice(s![.., pv..]).into_dyn(),
        tm.view().into_dyn(),
        zm.into_dyn(),
        1.0,
        0.0,
    )
    .map_err(err)
}

/// Unpack `Z⁺`/`Z⁻` into the `[i,j,a,b]` ladder, minus the optional dense-route
/// t1 term `x1[a,i,j,b] + x1[b,j,i,a]` (see `ccsd_closed_shell::dense_ladder`),
/// in one parallel element-wise pass.
fn unpack_ladder(
    zp: &Array2<f64>,
    zm: &Array2<f64>,
    no: usize,
    nv: usize,
    x1: Option<&ArrayD<f64>>,
) -> ArrayD<f64> {
    let mut out = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    let nvv = nv * nv;
    if nvv == 0 {
        return out;
    }
    let zp = zp.as_slice().expect("fresh Z+");
    let zm = zm.as_slice().expect("fresh Z-");
    let (po, pom) = (npair(no), npair_strict(no));
    let x1 = x1.map(|x| x.as_slice().expect("x1 is standard layout"));
    // x1[a,i,j,b] at ((a*no + i)*no + j)*nv + b.
    let xi = |a: usize, i: usize, j: usize, b: usize| ((a * no + i) * no + j) * nv + b;
    out.as_slice_mut()
        .expect("fresh")
        .par_chunks_mut(nvv)
        .enumerate()
        .for_each(|(ij, slab)| {
            let (i, j) = (ij / no, ij % no);
            let q = tri(i.min(j), i.max(j), no);
            let qm = (i != j).then(|| tri_strict(i.min(j), i.max(j), no));
            let s_ij = if i <= j { 1.0 } else { -1.0 };
            for a in 0..nv {
                for b in 0..nv {
                    let p = tri(a.min(b), a.max(b), nv);
                    let mut v = zp[p * po + q];
                    if let (Some(qm), true) = (qm, a != b) {
                        let s = if a < b { s_ij } else { -s_ij };
                        v += s * zm[p * pom + qm];
                    }
                    if let Some(x) = x1 {
                        v = (v - x[xi(a, i, j, b)]) - x[xi(b, j, i, a)];
                    }
                    slab[a * nv + b] = v;
                }
            }
        });
    out
}

/// The dense route's resident ladder operand: the packed `C⁺ | C⁻` rows of
/// the bare `W_abcd = (ac|bd)`, built from `b_vv` `(naux, nv, nv)` one `a` at
/// a time (no `nv⁴` buffer is ever formed). Shape `(npair(nv), nv²)`.
pub fn packed_vacbd(b_vv: &ArrayD<f64>) -> Result<Array2<f64>, FerricError> {
    let (naux, nv) = (b_vv.shape()[0], b_vv.shape()[1]);
    let b_std = b_vv.as_standard_layout();
    let b_flat = b_std
        .view()
        .into_shape_with_order((naux, nv * nv))
        .map_err(|e| FerricError::General(format!("packed (ac|bd): b_vv reshape: {e}")))?;
    let mut c = Array2::<f64>::zeros((npair(nv), nv * nv));
    let slots = split_a_rows(c.as_slice_mut().expect("fresh"), 0, nv, nv, nv * nv);
    with_blas_threads(1, || {
        slots
            .into_par_iter()
            .map(|(a, slot)| {
                let mut tmp = vec![0.0; nv * nv];
                fill_packed_w_rows(a, nv, &b_flat, &b_flat, None, slot, &mut tmp)
            })
            .collect::<Result<Vec<()>, FerricError>>()
    })?;
    Ok(c)
}

/// Split `buf` into the consecutive per-`a` row groups `a = a0..a1` of a
/// packed-pair matrix whose rows are `width` long (group `a` has `nv − a`
/// rows: the pairs `(a, b ≥ a)`).
fn split_a_rows(
    mut buf: &mut [f64],
    a0: usize,
    a1: usize,
    nv: usize,
    width: usize,
) -> Vec<(usize, &mut [f64])> {
    let mut out = Vec::with_capacity(a1 - a0);
    for a in a0..a1 {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut((nv - a) * width);
        out.push((a, head));
        buf = tail;
    }
    out
}

/// The dense route's packed ladder over the resident [`packed_vacbd`] block:
/// `Z_ijab = Σ_cd (ac|bd) τ_ijcd − x1[a,i,j,b] − x1[b,j,i,a]`, the `x1` term
/// being the t1 dressing (`ccsd_closed_shell::dense_ladder`). With `x1 =
/// None` it is the bare ladder `Σ_cd (ac|bd) τ_ijcd` (closed-shell LinLCCD,
/// `crate::linlccd_closed_shell`).
pub(crate) fn packed_dense_ladder(
    c: &Array2<f64>,
    tau: &ArrayD<f64>,
    x1: Option<&ArrayD<f64>>,
) -> Result<ArrayD<f64>, FerricError> {
    let (no, nv) = (tau.shape()[0], tau.shape()[2]);
    let (tp, tm) = pack_tau(tau, no, nv);
    let mut zp = Array2::<f64>::zeros((npair(nv), npair(no)));
    let mut zm = Array2::<f64>::zeros((npair(nv), npair_strict(no)));
    packed_ladder_gemms(&c.view(), &tp, &tm, zp.view_mut(), zm.view_mut())?;
    drop((tp, tm));
    Ok(unpack_ladder(&zp, &zm, no, nv, x1))
}

/// One RI particle-particle ladder contraction, integral-direct.
///
/// Computes `Z[i,j,a,b] = Σ_cd W_abcd · tau[i,j,c,d]` with
/// `W_abcd = (ac|bd) − Σ_k (kd|ac) t1[k,b] − Σ_k (kc|bd) t1[k,a]`, forming
/// `W` only in pair-packed panels of at most `blk × nv × nv × nv`.
///
/// # Arguments
/// * `b_vv` — dressed `B^P_ab`, shape `(naux, nv, nv)`.
/// * `b_ov` — dressed `B^P_ia`, shape `(naux, no, nv)`.
/// * `t1`   — `(no, nv)`.
/// * `tau`  — `t2 + t1⊗t1`, shape `(no, no, nv, nv)`, with the pair symmetry
///   `tau_ijcd = tau_jidc` (only the `i ≤ j` half is read; see [`packed_vacbd`]).
/// * `blk`  — `a`-block width, chosen by `ccsd_closed_shell::plan_ladder`.
///
/// Returns `Z` with shape `(no, no, nv, nv)`.
pub fn ri_ladder_contract(
    b_vv: &ArrayD<f64>,
    b_ov: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
    blk: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let naux = b_vv.shape()[0];
    let nv = b_vv.shape()[1];
    let no = b_ov.shape()[1];
    if b_vv.shape() != [naux, nv, nv] {
        return Err(FerricError::General(format!(
            "RI-CCSD ladder: b_vv shape {:?} is not (naux, nv, nv)",
            b_vv.shape()
        )));
    }
    if b_ov.shape() != [naux, no, nv] {
        return Err(FerricError::General(format!(
            "RI-CCSD ladder: b_ov shape {:?} is not (naux, no, nv) with nv={nv}",
            b_ov.shape()
        )));
    }
    if tau.shape() != [no, no, nv, nv] {
        return Err(FerricError::General(format!(
            "RI-CCSD ladder: tau shape {:?} is not (no, no, nv, nv) = ({no}, {no}, {nv}, {nv})",
            tau.shape()
        )));
    }
    if t1.shape() != [no, nv] {
        return Err(FerricError::General(format!(
            "RI-CCSD ladder: t1 shape {:?} is not (no, nv)",
            t1.shape()
        )));
    }
    if blk == 0 {
        return Err(FerricError::General("RI-CCSD ladder: block width 0".into()));
    }

    // --- loop-invariant: Bx[P,b,d] = − Σ_k B_ov[P,k,d] t1[k,b] ------------
    // Per P this is a (nv × no) · (no × nv) GEMM: (−t1)ᵀ_{b,k} · B_ov[P]_{k,d}.
    let bx = build_bx(b_ov, t1, naux, no, nv)?;

    // Flat (naux, nv*nv) views for the wide GEMMs. `as_standard_layout` is a
    // no-op for already-contiguous input but guarantees the reshape is valid.
    let b_vv_std = b_vv.as_standard_layout();
    let b_vv_flat = flat_vv(b_vv_std.view(), naux, nv)?;
    let bx_flat = flat_vv(bx.view(), naux, nv)?;

    // L = B_vv + Bx, the left factor of the first half.
    let l_flat: Array2<f64> = &b_vv_flat + &bx_flat;
    ri_ladder_panels(&b_vv_flat, &l_flat.view(), Some(&bx_flat), tau, blk)
}

/// The bare RI particle-particle ladder `Z_ijab = Σ_cd (ac|bd) τ_ijcd`,
/// integral-direct: [`ri_ladder_contract`] at `t1 = 0` without building the
/// zero `Bx` or its GEMM half (`L = R = B_vv`, no `X`), so one GEMM per
/// panel row group and no `2·naux·nv²` dressing scratch. The closed-shell
/// LinLCCD pp ladder (`crate::linlccd_closed_shell`).
///
/// `tau` must have the pair symmetry `τ_ijcd = τ_jidc` (only `i ≤ j` is
/// read); `blk` is the `a`-block width.
pub fn ri_ladder_contract_bare(
    b_vv: &ArrayD<f64>,
    tau: &ArrayD<f64>,
    blk: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let (naux, nv) = (b_vv.shape()[0], b_vv.shape()[1]);
    let no = tau.shape()[0];
    if b_vv.shape() != [naux, nv, nv] || tau.shape() != [no, no, nv, nv] {
        return Err(FerricError::General(format!(
            "RI ladder: b_vv {:?} / tau {:?} are not (naux, nv, nv) / (no, no, nv, nv)",
            b_vv.shape(),
            tau.shape()
        )));
    }
    if blk == 0 {
        return Err(FerricError::General("RI ladder: block width 0".into()));
    }
    let b_vv_std = b_vv.as_standard_layout();
    let b_vv_flat = flat_vv(b_vv_std.view(), naux, nv)?;
    ri_ladder_panels(&b_vv_flat, &b_vv_flat, None, tau, blk)
}

/// `(naux, nv, nv)` as the `(naux, nv²)` matrix the panel GEMMs read.
fn flat_vv(
    x: ndarray::ArrayViewD<'_, f64>,
    naux: usize,
    nv: usize,
) -> Result<ArrayView2<'_, f64>, FerricError> {
    x.into_shape_with_order((naux, nv * nv))
        .map_err(|e| FerricError::General(format!("RI ladder: (naux, nv, nv) reshape: {e}")))
}

/// The panel loop both RI ladders share: `W_abcd = Σ_P L[P,(a,c)] R[P,(b,d)]
/// (+ Σ_P R[P,(a,c)] X[P,(b,d)])` formed in pair-packed `a` panels of width
/// `blk` and contracted with the packed `τ±` (see [`fill_packed_w_rows`]).
fn ri_ladder_panels(
    r_flat: &ArrayView2<f64>,
    l_flat: &ArrayView2<f64>,
    x_flat: Option<&ArrayView2<f64>>,
    tau: &ArrayD<f64>,
    blk: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let (no, nv) = (tau.shape()[0], tau.shape()[2]);
    // The packed τ⁺/τ⁻ and the packed outputs Z⁺/Z⁻ (rows: all pairs a ≤ b).
    let (tp, tm) = pack_tau(tau, no, nv);
    let (po, pom) = (npair(no), npair_strict(no));
    let mut zp = Array2::<f64>::zeros((npair(nv), po));
    let mut zm = Array2::<f64>::zeros((npair(nv), pom));
    let nvv = nv * nv;
    // One `a` block at a time, every `a` of the block a rayon job. Job `a`
    // packs the `C⁺|C⁻` rows of its pairs (a, b ≥ a) (`W_abcd = W_badc`, so
    // the b < a rows are never needed) into its own slot of the panel, then
    // writes the matching rows of Z⁺ and Z⁻. Slots and Z rows are disjoint,
    // so there is no reduction, and each job is the same sequence of serial
    // GEMMs at any thread count.
    //
    // The panel holds at most `blk·nv³` elements (slot `a` is `(nv−a)·nv²`),
    // allocated once and reused by every block.
    let panel_len = ri_panel_elems(nv, blk);
    let mut g_panel = vec![0.0f64; panel_len];
    let mut zp_rows = split_a_rows(zp.as_slice_mut().expect("fresh"), 0, nv, nv, po).into_iter();
    let mut zm_rows = split_a_rows(zm.as_slice_mut().expect("fresh"), 0, nv, nv, pom).into_iter();
    let mut a0 = 0usize;
    while a0 < nv {
        // RAGGED FINAL BLOCK: the last block is `nv - a0` wide whenever `blk`
        // does not divide `nv`; everything is driven by `alen`.
        let alen = blk.min(nv - a0);
        let slots = split_a_rows(&mut g_panel, a0, a0 + alen, nv, nvv);
        let jobs: Vec<_> = slots
            .into_iter()
            .zip(zp_rows.by_ref().take(alen))
            .zip(zm_rows.by_ref().take(alen))
            .map(|(((a, slot), (_, zpr)), (_, zmr))| (a, slot, zpr, zmr))
            .collect();
        with_blas_threads(1, || {
            jobs.into_par_iter()
                .map(|(a, slot, zpr, zmr)| {
                    let rows = nv - a;
                    let mut tmp = vec![0.0; nvv];
                    fill_packed_w_rows(a, nv, r_flat, l_flat, x_flat, slot, &mut tmp)?;
                    let c = ArrayView2::from_shape((rows, nvv), &*slot)
                        .map_err(|e| FerricError::General(format!("RI-CCSD ladder: {e}")))?;
                    let zp_a = ArrayViewMut2::from_shape((rows, po), zpr)
                        .map_err(|e| FerricError::General(format!("RI-CCSD ladder: {e}")))?;
                    let zm_a = ArrayViewMut2::from_shape((rows, pom), zmr)
                        .map_err(|e| FerricError::General(format!("RI-CCSD ladder: {e}")))?;
                    packed_ladder_gemms(&c, &tp, &tm, zp_a, zm_a)
                })
                .collect::<Result<Vec<()>, FerricError>>()
        })?;
        a0 += alen;
    }
    drop((zp_rows, zm_rows, g_panel, tp, tm));
    Ok(unpack_ladder(&zp, &zm, no, nv, None))
}

/// `Bx[P,b,d] = − Σ_k B_ov[P,k,d] · t1[k,b]`, shape `(naux, nv, nv)`.
///
/// Split out so a test can pin it against the defining sum independently of the
/// ladder that consumes it.
pub fn build_bx(
    b_ov: &ArrayD<f64>,
    t1: &ArrayD<f64>,
    naux: usize,
    no: usize,
    nv: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let b_ov_std = b_ov.as_standard_layout();
    let b_ov_flat: ArrayView2<f64> = b_ov_std
        .view()
        .into_shape_with_order((naux, no * nv))
        .map_err(|e| FerricError::General(format!("RI-CCSD ladder: b_ov reshape: {e}")))?;
    // t1n[b,k] = −t1[k,b]
    let mut t1n = Array2::<f64>::zeros((nv, no));
    for k in 0..no {
        for b in 0..nv {
            t1n[[b, k]] = -t1[[k, b]];
        }
    }
    let mut bx = ArrayD::<f64>::zeros(IxDyn(&[naux, nv, nv]));
    if nv == 0 {
        return Ok(bx);
    }
    // One (nv,no)·(no,nv) product per P, each writing its own contiguous
    // `[b, d]` slab: parallel over P with no reduction, so the bits do not
    // depend on the thread count.
    with_blas_threads(1, || {
        bx.as_slice_mut()
            .expect("fresh")
            .par_chunks_mut(nv * nv)
            .enumerate()
            .try_for_each(|(p, slab)| -> Result<(), FerricError> {
                let bp = b_ov_flat
                    .slice(ndarray::s![p, ..])
                    .into_shape_with_order((no, nv))
                    .map_err(|e| {
                        FerricError::General(format!("RI-CCSD ladder: b_ov[P] reshape: {e}"))
                    })?;
                let prod = t1n.dot(&bp); // (nv, nv) = (nv,no)·(no,nv)
                for ((b, d), v) in prod.indexed_iter() {
                    slab[b * nv + d] = *v;
                }
                Ok(())
            })
    })?;
    Ok(bx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random filler (no rand dependency).
    fn filler(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    /// Build `W_abcd` and `Z` the DENSE way, straight from the definition, with
    /// explicit index loops — no einsum, no permutes, nothing shared with the
    /// implementation under test. This is the oracle.
    fn dense_reference(
        b_vv: &ArrayD<f64>,
        b_ov: &ArrayD<f64>,
        t1: &ArrayD<f64>,
        tau: &ArrayD<f64>,
    ) -> ArrayD<f64> {
        let naux = b_vv.shape()[0];
        let nv = b_vv.shape()[1];
        let no = b_ov.shape()[1];
        // W[a,b,c,d]
        let mut w = ArrayD::<f64>::zeros(IxDyn(&[nv, nv, nv, nv]));
        for a in 0..nv {
            for b in 0..nv {
                for c in 0..nv {
                    for d in 0..nv {
                        // (ac|bd)
                        let mut v = 0.0;
                        for p in 0..naux {
                            v += b_vv[[p, a, c]] * b_vv[[p, b, d]];
                        }
                        // − Σ_k (kd|ac) t1[k,b]
                        for k in 0..no {
                            let mut kdac = 0.0;
                            for p in 0..naux {
                                kdac += b_ov[[p, k, d]] * b_vv[[p, a, c]];
                            }
                            v -= kdac * t1[[k, b]];
                        }
                        // − Σ_k (kc|bd) t1[k,a]
                        for k in 0..no {
                            let mut kcbd = 0.0;
                            for p in 0..naux {
                                kcbd += b_ov[[p, k, c]] * b_vv[[p, b, d]];
                            }
                            v -= kcbd * t1[[k, a]];
                        }
                        w[[a, b, c, d]] = v;
                    }
                }
            }
        }
        let mut z = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        let mut acc = 0.0;
                        for c in 0..nv {
                            for d in 0..nv {
                                acc += w[[a, b, c, d]] * tau[[i, j, c, d]];
                            }
                        }
                        z[[i, j, a, b]] = acc;
                    }
                }
            }
        }
        z
    }

    fn random_inputs(
        naux: usize,
        no: usize,
        nv: usize,
    ) -> (ArrayD<f64>, ArrayD<f64>, ArrayD<f64>, ArrayD<f64>) {
        let mut r = filler(0x9e37_79b9_7f4a_7c15);
        let b_vv = ArrayD::from_shape_fn(IxDyn(&[naux, nv, nv]), |_| r());
        let b_ov = ArrayD::from_shape_fn(IxDyn(&[naux, no, nv]), |_| r());
        let t1 = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |_| r());
        // tau has the solver's pair symmetry tau_ijcd = tau_jidc (the packed
        // contraction reads only the i <= j half and relies on it), and nothing
        // else: it is NOT symmetric in (c,d) alone or (i,j) alone, so an
        // implementation that transposed a B slice or swapped only c/d is
        // still detectable.
        let x = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| r());
        let tau = &x + &x.view().permuted_axes(IxDyn(&[1, 0, 3, 2]));
        (b_vv, b_ov, t1, tau)
    }

    fn max_abs_diff(a: &ArrayD<f64>, b: &ArrayD<f64>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    }

    /// The RI factorization must reproduce the explicit dense `W`-then-contract
    /// reference to machine precision — this is an algebraic identity over the
    /// SAME `B`, not an approximation, so the tolerance is tight.
    #[test]
    fn ri_ladder_matches_dense_reference() {
        let (naux, no, nv) = (11, 3, 5);
        let (b_vv, b_ov, t1, tau) = random_inputs(naux, no, nv);
        let want = dense_reference(&b_vv, &b_ov, &t1, &tau);
        let got = ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, nv).unwrap();
        let d = max_abs_diff(&want, &got);
        let scale = want.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        println!("RI ladder vs dense: max|Δ| = {d:.3e} (scale {scale:.3e})");
        assert!(
            scale > 1e-3,
            "reference is ~zero ({scale:.3e}) — the check is vacuous"
        );
        assert!(
            d < 1e-11 * scale.max(1.0),
            "RI ladder deviates from dense by {d:.3e}"
        );
    }

    /// EVERY block width must give the same answer, including widths that do NOT
    /// divide `nv` (the ragged-final-block case) and the degenerate `blk = 1`.
    ///
    /// A silent truncation of the last partial block is the classic failure mode
    /// here: with `nv = 7` and `blk = 3` the final block is 1 wide, and dropping
    /// it would leave `Z[:,:,6,:]` zero while every other element stayed right.
    #[test]
    fn ri_ladder_is_invariant_to_block_width_including_ragged() {
        let (naux, no, nv) = (9, 2, 7); // nv=7 is prime: blk∈{2,3,4,5,6} are ALL ragged
        let (b_vv, b_ov, t1, tau) = random_inputs(naux, no, nv);
        let want = dense_reference(&b_vv, &b_ov, &t1, &tau);
        let scale = want.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(scale > 1e-3, "reference is ~zero — the check is vacuous");
        for blk in 1..=nv {
            let got = ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, blk).unwrap();
            let d = max_abs_diff(&want, &got);
            assert!(
                d < 1e-11 * scale.max(1.0),
                "block width {blk} (nv={nv}, ragged tail {}) deviates by {d:.3e}",
                nv % blk
            );
            // Explicitly: the LAST `a` slice must carry signal, not zeros. A
            // dropped final block passes a mean-error check but fails this.
            let last: f64 = (0..no)
                .flat_map(|i| (0..no).flat_map(move |j| (0..nv).map(move |b| (i, j, b))))
                .map(|(i, j, b)| got[[i, j, nv - 1, b]].abs())
                .fold(0.0f64, f64::max);
            assert!(last > 1e-6, "blk={blk}: last a-slice is ~zero ({last:.3e})");
        }
    }

    /// Block width changes the answer only in the last bits — and this test
    /// pins HOW MUCH, because the honest answer is "not bitwise identical".
    ///
    /// `blk` sets the `M` dimension of the wide GEMM
    /// `(alen·nv, naux) · (naux, nv·nv)`. ndarray's `blas` feature is on, so
    /// these GEMMs run on OpenBLAS, whose kernel choice and blocking depend on
    /// the matrix shape (including `M`) and on the CPU kernel selected at run
    /// time. The order of the sum over `P` is therefore not guaranteed to be
    /// the same for different block widths, and bit-identity across widths is
    /// not promised.
    ///
    /// What we can and do guarantee is that the difference stays at rounding
    /// level (`<1e-14` relative), i.e. block width is a performance knob and
    /// never a physics knob. If a future change makes this drift materially,
    /// that is a real regression in the blocking, and this test catches it.
    /// The per-`a` jobs own disjoint panel rows and `Z` slices, and each runs
    /// single-thread GEMMs in a fixed order, so the contraction must be
    /// bit-identical at any pool size, full-width and ragged. A reduction
    /// across jobs, or any split that reads the thread count, shows up here as
    /// a last-bit difference that a tolerance would hide.
    #[test]
    fn ri_ladder_is_bit_identical_across_thread_counts() {
        let (naux, no, nv) = (13, 3, 9);
        let (b_vv, b_ov, t1, tau) = random_inputs(naux, no, nv);
        let run = |n: usize, blk: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, blk).unwrap())
        };
        for blk in [nv, 4] {
            let one = run(1, blk);
            assert!(
                one.iter().any(|v| v.abs() > 1e-3),
                "blk={blk}: result is ~zero, the comparison is vacuous"
            );
            for n in [2, 4, 7] {
                let many = run(n, blk);
                let differing = one
                    .iter()
                    .zip(many.iter())
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                assert_eq!(
                    differing, 0,
                    "blk={blk}: {differing} elements differ between 1 and {n} threads"
                );
            }
        }
    }

    #[test]
    fn ri_ladder_block_width_differs_only_at_rounding_level() {
        let (naux, no, nv) = (9, 2, 7);
        let (b_vv, b_ov, t1, tau) = random_inputs(naux, no, nv);
        let base = ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, nv).unwrap();
        let scale = base.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(scale > 1e-3, "reference is ~zero — vacuous");
        let mut worst = 0.0f64;
        for blk in 1..=nv {
            let got = ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, blk).unwrap();
            worst = worst.max(max_abs_diff(&base, &got));
        }
        println!("block-width reassociation: worst max|Δ| = {worst:.3e} (scale {scale:.3e})");
        assert!(
            worst < 1e-14 * scale,
            "block width perturbs the result by {worst:.3e} — far above rounding \
             ({:.3e}); the blocking is not just reassociating, it is changing the math",
            1e-14 * scale
        );
    }

    /// `Bx` must equal its defining sum element-by-element.
    #[test]
    fn build_bx_matches_definition() {
        let (naux, no, nv) = (7, 3, 4);
        let (_, b_ov, t1, _) = random_inputs(naux, no, nv);
        let bx = build_bx(&b_ov, &t1, naux, no, nv).unwrap();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for p in 0..naux {
            for b in 0..nv {
                for d in 0..nv {
                    let mut want = 0.0;
                    for k in 0..no {
                        want -= b_ov[[p, k, d]] * t1[[k, b]];
                    }
                    scale = scale.max(want.abs());
                    worst = worst.max((bx[[p, b, d]] - want).abs());
                }
            }
        }
        assert!(scale > 1e-3, "Bx reference is ~zero — vacuous");
        assert!(
            worst < 1e-13,
            "Bx deviates from its definition by {worst:.3e}"
        );
    }

    /// With `t1 = 0` the ladder must reduce to the bare `(ac|bd)·tau` contraction.
    /// This isolates the `Bx` cross terms: if either were mis-signed or dropped,
    /// the t1=0 case would still pass while the general case failed — so this is
    /// a *decomposition* check, not a duplicate of the main test.
    #[test]
    fn ri_ladder_with_zero_t1_is_the_bare_ppl() {
        let (naux, no, nv) = (8, 2, 4);
        let (b_vv, b_ov, _, tau) = random_inputs(naux, no, nv);
        let t1 = ArrayD::<f64>::zeros(IxDyn(&[no, nv]));
        let got = ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, 3).unwrap();
        let mut want = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
        let mut scale = 0.0f64;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        let mut acc = 0.0;
                        for c in 0..nv {
                            for d in 0..nv {
                                let mut acbd = 0.0;
                                for p in 0..naux {
                                    acbd += b_vv[[p, a, c]] * b_vv[[p, b, d]];
                                }
                                acc += acbd * tau[[i, j, c, d]];
                            }
                        }
                        want[[i, j, a, b]] = acc;
                        scale = scale.max(acc.abs());
                    }
                }
            }
        }
        assert!(scale > 1e-3, "vacuous");
        let d = max_abs_diff(&want, &got);
        assert!(
            d < 1e-11 * scale,
            "t1=0 ladder deviates from bare (ac|bd)·tau by {d:.3e}"
        );
    }

    /// Shape mismatches must be typed errors, not panics — these are reachable
    /// from user-facing config (a wrong frozen_core, a mismatched aux basis).
    #[test]
    fn shape_mismatches_are_typed_errors() {
        let (naux, no, nv) = (5, 2, 3);
        let (b_vv, b_ov, t1, tau) = random_inputs(naux, no, nv);
        let bad_tau = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv + 1]));
        assert!(ri_ladder_contract(&b_vv, &b_ov, &t1, &bad_tau, 2).is_err());
        let bad_t1 = ArrayD::<f64>::zeros(IxDyn(&[no + 1, nv]));
        assert!(ri_ladder_contract(&b_vv, &b_ov, &bad_t1, &tau, 2).is_err());
        assert!(ri_ladder_contract(&b_vv, &b_ov, &t1, &tau, 0).is_err());
    }
}
