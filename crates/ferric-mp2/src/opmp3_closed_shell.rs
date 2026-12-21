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
//! Held for the whole stage: the MO coefficients and `B_oo`, `B_ov`, `B_vv`.
//! On top, stage by stage ([`cs_opmp3_memory_plan`](crate::opmp3_closed_shell::cs_opmp3_memory_plan)): the RI setup (`eri3_ao`
//! and the metric); `T1` with `W^(2)`; `T1` + `R` with the hh ladder, the pp
//! ladder (its packed scratch and one panel) or the ring scratch; `T2` with
//! `W^(3)`. Two `o²v²` tensors at most, against the nine of the spin-blocked
//! route (`K`, `c^(1)`, `c^(2)` in three spin blocks each) plus its residual
//! and ring copies. The pp panel width is the widest that fits the budget
//! ([`cs_opmp3_plan`](crate::opmp3_closed_shell::cs_opmp3_plan)); only a budget that cannot hold width 1 is refused.

use crate::mo_transform::DressedRi;
use crate::opmp3::{WChannels, WMatrices};
use crate::packed_ladder::{packed_ladder_scratch_elems, ri_ladder_bare_into, ri_panel_elems};
use crate::u_mp3::{UMp3Channels, UMp3Dims, UMp3SpinReference};
use crate::u_mp3_eri::{gemm_acc, Space, SpinOrbitals};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::{s, Array2, Array3, ArrayD, ArrayView2, ArrayViewMut2, IxDyn};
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

/// The whole-run plan of the closed-shell RI route at pp-panel width `block`
/// (see the module notes; each transient is one stage's co-resident set on
/// top of the resident coefficients and RI factors).
///
/// Excluded: O(n) vectors, the per-chunk scratch of the RI transform, and the
/// per-`a` `nv²` packing row of the pp panel loop beyond `block` of them.
pub fn cs_opmp3_memory_plan(shape: CsOpmp3Shape, block: usize, budget_bytes: usize) -> MemoryPlan {
    let CsOpmp3Shape { no, nv, nbas, naux } = shape;
    let block = block.clamp(1, nv.max(1));
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI OP-MP3 (no={no}, nv={nv}, nbas={nbas}, naux={naux}; pp ladder \
             panel width {block})"
        ),
    );
    let (oovv, ovv) = (shape.oovv(), shape.ovv());
    let a2 = naux.saturating_pow(2);
    plan.reserve(
        "MO coefficients (active occupied + virtual)",
        nbas.saturating_mul(no + nv),
        Lifetime::Resident,
    );
    plan.reserve(
        "dressed RI factors B_oo + B_ov + B_vv",
        naux.saturating_mul(no * no + no * nv + nv * nv),
        Lifetime::Resident,
    );
    plan.reserve(
        "RI setup: metric, its Cholesky factor and L^-1, then L^-1 + V + eri3_ao (P|mn)",
        a2.saturating_mul(3)
            .max(a2.saturating_mul(2) + naux.saturating_mul(nbas.saturating_pow(2))),
        Lifetime::Transient,
    );
    plan.reserve(
        "T1 + W^(2): per-k (ja|kb) and its a<->b copy",
        oovv.saturating_add(ovv.saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "T1 + R + hh ladder (ik|jl): GEMM image and [(ij),(kl)] copy",
        oovv.saturating_mul(2)
            .saturating_add(no.saturating_pow(4).saturating_mul(2)),
        Lifetime::Transient,
    );
    plan.reserve(
        "T1 + R + pp ladder: packed tau+-/Z+-, W panel, per-a packing rows",
        oovv.saturating_mul(2)
            .saturating_add(packed_ladder_scratch_elems(no, nv))
            .saturating_add(ri_panel_elems(nv, block))
            .saturating_add(block.saturating_mul(nv * nv)),
        Lifetime::Transient,
    );
    plan.reserve(
        "T1 + R + rings: per-k (kc|jb), (kj|bc) and its copy, 2(kc|jb)-(kj|bc); per-i X, C",
        oovv.saturating_mul(2).saturating_add(ovv.saturating_mul(6)),
        Lifetime::Transient,
    );
    plan.reserve(
        "T2 + W^(3): per-k (ja|kb) and its a<->b copy",
        oovv.saturating_add(ovv.saturating_mul(2)),
        Lifetime::Transient,
    );
    plan
}

/// The pp-panel width and plan of a run under `budget_bytes`: the widest
/// width (up to `nv`) whose plan fits, or the width-1 plan, whose `check()`
/// then refuses naming the terms.
pub fn cs_opmp3_plan(shape: CsOpmp3Shape, budget_bytes: usize) -> (usize, MemoryPlan) {
    let fits = |b: usize| cs_opmp3_memory_plan(shape, b, budget_bytes).check().is_ok();
    let (mut lo, mut hi) = (1usize, shape.nv.max(1));
    if !fits(lo) || fits(hi) {
        let b = if fits(hi) { hi } else { lo };
        return (b, cs_opmp3_memory_plan(shape, b, budget_bytes));
    }
    // fits(lo) and !fits(hi): the peak grows with the width.
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, cs_opmp3_memory_plan(shape, lo, budget_bytes))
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

/// The dressed RI factors of the run, `(naux, p, q)`.
struct RiFactors {
    b_oo: Array3<f64>,
    b_ov: Array3<f64>,
    b_vv: ArrayD<f64>,
}

impl RiFactors {
    fn build(
        obs: &PreparedBasis,
        aux: &PreparedBasis,
        op: Operator,
        orbs: &SpinOrbitals,
    ) -> Result<Self, FerricError> {
        let ri = DressedRi::new(op, obs, aux)?;
        let (o, v) = (orbs.coeffs(Space::Occ), orbs.coeffs(Space::Vir));
        Ok(RiFactors {
            b_ov: ri.block(o, v),
            b_oo: ri.block(o, o),
            b_vv: ri.block(v, v).into_dyn(),
        })
    }

    fn naux(&self) -> usize {
        self.b_ov.dim().0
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

    /// Add the `k` terms: `t` is `[i,j,a,b]`, `kk` is `K_k[(ja), b]`.
    fn add(&mut self, t: &ArrayD<f64>, k: usize, kk: &Array2<f64>) {
        let (no, nv) = (t.shape()[0], t.shape()[2]);
        let t3 = t
            .view()
            .into_shape_with_order((no, no, nv * nv))
            .expect("amplitudes are standard layout");
        let tk = t3.slice(s![.., k, ..]);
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

/// `T1[j,k,a,b] = (ja|kb) / D` and `W^(2)`, one `k` at a time.
fn first_order(ri: &RiFactors, eo: &[f64], ev: &[f64]) -> (ArrayD<f64>, WChannels) {
    let (no, nv) = (eo.len(), ev.len());
    let mut t1 = ArrayD::<f64>::zeros(IxDyn(&[no, no, nv, nv]));
    let mut y = YAccumulator::new(no);
    for k in 0..no {
        let kk = ri.k_block(k);
        {
            let mut t4 = t1
                .view_mut()
                .into_dimensionality::<ndarray::Ix4>()
                .expect("4-index");
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        t4[[j, k, a, b]] = kk[[j * nv + a, b]] / den(eo, ev, j, k, a, b);
                    }
                }
            }
        }
        y.add(&t1, k, &kk);
    }
    (t1, y.channels())
}

/// `W` of the amplitudes `t`, regenerating `(ja|kb)` one `k` at a time.
fn w_of(ri: &RiFactors, t: &ArrayD<f64>) -> WChannels {
    let no = t.shape()[0];
    let mut y = YAccumulator::new(no);
    for k in 0..no {
        y.add(t, k, &ri.k_block(k));
    }
    y.channels()
}

/// `T[i,j]` as the `(nv, nv)` slab `[a, b]`.
fn pair_slab(t: &[f64], no: usize, nv: usize, i: usize, j: usize) -> ArrayView2<'_, f64> {
    let nvv = nv * nv;
    let o = (i * no + j) * nvv;
    ArrayView2::from_shape((nv, nv), &t[o..o + nvv]).expect("slab")
}

/// The ring kernels of one `k`, each `(v, o·v)`: `g_k[c,(jb)] = (kc|jb)`,
/// `J_k[c,(jb)] = (kj|bc)` and `M_k = 2 g_k − J_k`.
fn ring_kernels(ri: &RiFactors, k: usize) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let (_, no, nv) = ri.b_ov.dim();
    let mut g = Array2::zeros((nv, no * nv));
    gemm_acc(
        1.0,
        ri.b_ov.slice(s![.., k, ..]).t(),
        RiFactors::flat(&ri.b_ov),
        &mut g.view_mut(),
    );
    let naux = ri.naux();
    let b_vv = ri
        .b_vv
        .view()
        .into_shape_with_order((naux, nv * nv))
        .expect("B_vv is standard layout");
    let mut jraw = Array2::zeros((no, nv * nv)); // [j, (b, c)]
    gemm_acc(
        1.0,
        ri.b_oo.slice(s![.., k, ..]).t(),
        b_vv,
        &mut jraw.view_mut(),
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
fn ring_terms(ri: &RiFactors, t: &ArrayD<f64>, r: &mut ArrayD<f64>) {
    let (no, nv) = (t.shape()[0], t.shape()[2]);
    let ts = t.as_slice().expect("T1 is standard layout");
    let rs = r.as_slice_mut().expect("R is standard layout");
    for k in 0..no {
        let (g, j, m) = ring_kernels(ri, k);
        for i in 0..no {
            let tik = pair_slab(ts, no, nv, i, k);
            let mut x = Array2::zeros((nv, no * nv));
            gemm_acc(1.0, tik, m.view(), &mut x.view_mut());
            gemm_acc(-1.0, tik.t(), g.view(), &mut x.view_mut());
            scatter(rs, no, nv, i, true, 2.0, &x);
            let mut c = Array2::zeros((nv, no * nv));
            gemm_acc(
                1.0,
                pair_slab(ts, no, nv, k, i),
                j.view(),
                &mut c.view_mut(),
            );
            scatter(rs, no, nv, i, false, -2.0, &c);
        }
    }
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

/// The hh ladder `R[(ij),(ab)] += Σ_kl (ik|jl) T[(kl),(ab)]`.
fn hole_ladder(ri: &RiFactors, t: &ArrayD<f64>, r: &mut ArrayD<f64>) {
    let (no, nv) = (t.shape()[0], t.shape()[2]);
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
    let tm = t
        .view()
        .into_shape_with_order((no * no, nv * nv))
        .expect("standard layout");
    let mut rm: ArrayViewMut2<f64> = r
        .view_mut()
        .into_shape_with_order((no * no, nv * nv))
        .expect("standard layout");
    gemm_acc(1.0, w.view(), tm, &mut rm);
}

/// `T2 = R / D` from `T1`: the MP3 doubles residual, closed-shell spin-adapted.
fn second_order(
    ri: &RiFactors,
    t1: &ArrayD<f64>,
    eo: &[f64],
    ev: &[f64],
    pp_block: usize,
) -> Result<ArrayD<f64>, FerricError> {
    let mut r = ArrayD::<f64>::zeros(t1.raw_dim());
    hole_ladder(ri, t1, &mut r);
    ri_ladder_bare_into(&ri.b_vv, t1, pp_block, &mut r)?;
    ring_terms(ri, t1, &mut r);
    symmetrize_pairs(&mut r);
    let (no, nv) = (eo.len(), ev.len());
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

/// `W^(2)`, `W^(3)` and the channel energies of a closed-shell reference
/// (one spin's semicanonical orbitals `spin`, used for both), from RI
/// factors of `aux`.
///
/// Pre-flighted against the resolved budget (and the global pool, if one is
/// installed) before the first large allocation ([`cs_opmp3_plan`]); the
/// pp-ladder panel width is the widest that fits, and only a budget below
/// the width-1 plan is refused.
pub fn cs_opmp3_w(
    obs: &PreparedBasis,
    aux: &PreparedBasis,
    op: Operator,
    spin: UMp3SpinReference<'_>,
    frozen_core: usize,
    memory_budget_bytes: Option<usize>,
) -> Result<CsOpmp3Amplitudes, FerricError> {
    let orbs = crate::u_mp3::spin_orbitals(spin.mos, spin.eps, spin.nocc, frozen_core)?;
    let shape = CsOpmp3Shape {
        no: orbs.n(Space::Occ),
        nv: orbs.n(Space::Vir),
        nbas: obs.nbasis(),
        naux: aux.nbasis(),
    };
    let budget = ferric_core::memory::resolve_budget_bytes(memory_budget_bytes);
    let budget =
        ferric_core::memory::pool::global().map_or(budget, |p| budget.min(p.available_bytes()));
    let (pp_block, plan) = cs_opmp3_plan(shape, budget);
    plan.check()?;
    let peak = plan.peak_bytes();
    let _charge = crate::rimp2::charge_mo_side(plan.label(), peak)?;
    if pp_block < shape.nv {
        ferric_core::memory::warn_width_collapsed(
            "closed-shell RI OP-MP3 pp-ladder panel",
            pp_block,
            shape.nv,
            budget,
            "narrower panels rebuild (ac|bd) in more, smaller GEMMs; same energy",
        );
    }

    let ri = RiFactors::build(obs, aux, op, &orbs)?;
    let (eo, ev) = (&orbs.e_occ, &orbs.e_vir);
    let (t1, w2) = first_order(&ri, eo, ev);
    let t2 = second_order(&ri, &t1, eo, ev, pp_block)?;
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
            frozen_core,
        },
        peak_bytes: peak,
        pp_block,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The panel width is the soft knob: the widest that fits, monotone in
    /// the budget, and width 1 is the floor below which the plan refuses.
    #[test]
    fn panel_width_shrinks_with_the_budget_and_refuses_only_below_width_one() {
        let shape = CsOpmp3Shape {
            no: 6,
            nv: 40,
            nbas: 50,
            naux: 120,
        };
        let full = cs_opmp3_memory_plan(shape, shape.nv, usize::MAX).peak_bytes();
        let one = cs_opmp3_memory_plan(shape, 1, usize::MAX).peak_bytes();
        assert!(
            one < full,
            "width 1 ({one}) must need less than width nv ({full})"
        );
        assert_eq!(cs_opmp3_plan(shape, full).0, shape.nv);
        let (mid, plan) = cs_opmp3_plan(shape, (one + full) / 2);
        assert!(mid > 1 && mid < shape.nv, "{mid}");
        assert!(plan.check().is_ok());
        assert!(cs_opmp3_memory_plan(shape, mid + 1, (one + full) / 2)
            .check()
            .is_err());
        let (w, plan) = cs_opmp3_plan(shape, one - 1);
        assert_eq!(w, 1);
        assert!(plan.check().is_err());
    }
}
