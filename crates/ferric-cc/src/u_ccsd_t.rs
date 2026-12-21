//! Spin-blocked (T) correction for UCCSD on a UHF reference.
//!
//! The spin-orbital (T) of [`crate::ccsd_t`] is
//!
//! ```text
//! X(p,q,r; s,t,u) = sum_e t2[q,r,s,e] <tu||ep> - sum_m t2[p,m,t,u] <ms||qr>
//! Y(p,q,r; s,t,u) = t1[p,s] <tu||qr>
//! W = P(i/jk) P(a/bc) X,   V = P(i/jk) P(a/bc) Y,   D = e_i+e_j+e_k-e_a-e_b-e_c
//! E_(T) = 1/36 sum_{ijkabc} (W + V) W / D
//! ```
//!
//! This module evaluates exactly that formula, but only on the spin-allowed
//! blocks. `f = (W + V) W / D` is invariant under any permutation of the
//! occupied indices and under any permutation of the virtual indices, so the
//! ordered sum folds onto one canonical spin layout per class:
//!
//! ```text
//! class  occupied             virtual              weight
//! aaa    i<j<k   (a,a,a)      a,b,c all  (a,a,a)    1/6
//! aab    i<j a, k b           a,b all a, c b        1/2
//! abb    i a, j<k b           a a, b,c all b        1/2
//! bbb    i<j<k   (b,b,b)      all  (b,b,b)          1/6
//! ```
//!
//! The weight is (number of ordered spin-orbital triples in the class) / 36
//! divided by the number the canonical loop visits: for `aab`, 3! occupied
//! orderings times 3 positions of the beta virtual, over 36, is 1/2 (the
//! canonical loop visits each unordered alpha pair once and all alpha virtual
//! orderings). Derivation and the counting proof:
//! `book/src/16-coupled-cluster/08-uccsd.md#uccsd-equations` and
//! `scripts/cc_uccsd_spin_blocks_sympy.py`.
//!
//! `X` and `Y` for a fixed occupied triple are built block by block from the
//! UCCSD amplitude blocks and per-spin chemist integrals; a term whose spin
//! labels cannot match is skipped. The loop streams over the canonical
//! occupied triples of all four classes, in parallel with a serial fold in a
//! fixed order, so the result does not depend on the thread count.
//!
//! # Memory
//!
//! The integrals that set the size are `(te|up)`, `n_occ n_vir^3` per pair of
//! spins, stored by the occupied index `p`. In memory they are read in place.
//! When they do not fit ([`u_ccsd_t_plan`](crate::u_ccsd_t::u_ccsd_t_plan))
//! they go to scratch disk, or are rebuilt from the RI factors, and the
//! canonical triples run in tiles of occupied spin orbitals: at most three
//! tiles of integrals are in memory at once. Each triple's partial is stored
//! by its position in the canonical list and the four class sums are taken in
//! list order, so the energy has the same bits for every tile width, band
//! width and tier.

use crate::ccsd_closed_shell::{aux_store, ladder_budget_bytes};
use crate::u_ccsd::{chem, UAmplitudes, UCcsdResult, UCcsdShape, URiBlocks};
use crate::CcConfig;
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::blas_threads::with_blas_threads;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::{plan_ao_tensor, AoTier, AO_TENSOR_LABEL};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tensors::contract::pair_rows::factor_rows_into;
use ferric_tensors::store::{
    decide_all, storage_policy, PanelStore, Panels, Residency, StoragePolicy, StoreWant, Tier,
};
use ndarray::{s, Array2, Array3, Array4, ArrayView2};
use rayon::prelude::*;

const A: usize = 0;
const B: usize = 1;

/// The (T) energy and its four occupied spin classes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UTriples {
    /// `E_(T) = aaa + aab + abb + bbb` (Hartree).
    pub e_t: f64,
    /// Three alpha occupied spin orbitals.
    pub aaa: f64,
    /// Two alpha, one beta.
    pub aab: f64,
    /// One alpha, two beta.
    pub abb: f64,
    /// Three beta.
    pub bbb: f64,
}

/// A spin orbital: `(spin, index within its spin block)`.
type So = (usize, usize);

/// Plan labels of the `(te|up)` stores, by spin of `(t, e)` and of `(u, p)`.
const G1_LABELS: [[&str; 2]; 2] = [
    ["(T) (te|up) aa [p][e][t][u]", "(T) (te|up) ab [p][e][t][u]"],
    ["(T) (te|up) ba [p][e][t][u]", "(T) (te|up) bb [p][e][t][u]"],
];

/// The chemist blocks without a `n_vir^3`, laid out so that a fixed occupied
/// pair gives a contiguous matrix.
struct SmallInts {
    /// `g2[sm][ss][q, r, m, s] = (mq|sr)`; `m,q` of spin `sm`, `s,r` of `ss`.
    g2: [[Array4<f64>; 2]; 2],
    /// `g3[st][su][q, r, t, u] = (tq|ur)`; `t,q` of spin `st`, `u,r` of `su`.
    g3: [[Array4<f64>; 2]; 2],
}

fn permute4(x: ndarray::ArrayD<f64>, axes: [usize; 4]) -> Array4<f64> {
    x.into_dimensionality::<ndarray::Ix4>()
        .expect("4-D")
        .permuted_axes(axes)
        .as_standard_layout()
        .into_owned()
}

impl SmallInts {
    fn build(r: &URiBlocks) -> Self {
        let vo = [r.b_vo(A), r.b_vo(B)];
        let g2 = |sm: usize, ss: usize| {
            // chem(oo[sm], vo[ss]) = [m,q,s,r] -> [q,r,m,s]
            permute4(chem(&r.b_oo[sm], &vo[ss]), [1, 3, 0, 2])
        };
        let g3 = |st: usize, su: usize| {
            // chem(vo[st], vo[su]) = [t,q,u,r] -> [q,r,t,u]
            permute4(chem(&vo[st], &vo[su]), [1, 3, 0, 2])
        };
        Self {
            g2: [[g2(A, A), g2(A, B)], [g2(B, A), g2(B, B)]],
            g3: [[g3(A, A), g3(A, B)], [g3(B, A), g3(B, B)]],
        }
    }

    fn elems(no: [usize; 2], nv: [usize; 2]) -> usize {
        let mut n = 0usize;
        for x in 0..2 {
            for y in 0..2 {
                n = n
                    .saturating_add(no[x] * no[y] * no[x] * nv[y])
                    .saturating_add(no[x] * no[y] * nv[x] * nv[y]);
            }
        }
        n
    }
}

/// f64 of `(te|up)` for one occupied `p` of spin `su`, `t, e` of spin `st`.
fn g1_row_elems(nv: [usize; 2], st: usize, su: usize) -> usize {
    nv[st].saturating_mul(nv[st]).saturating_mul(nv[su])
}

/// f64 of the integrals one occupied spin orbital of spin `su` brings.
fn slab_elems(nv: [usize; 2], su: usize) -> usize {
    g1_row_elems(nv, A, su).saturating_add(g1_row_elems(nv, B, su))
}

/// The four `(te|up)` tensors, `g1[st][su]` with rows `p`.
type G1<'b> = [[Panels<'b>; 2]; 2];

/// Both spins' blocks as in-memory stores, moved out of `b`.
fn take_stores(b: &mut [Array3<f64>; 2]) -> Result<[PanelStore; 2], FerricError> {
    let mut take =
        |s: usize| aux_store(std::mem::replace(&mut b[s], Array3::zeros((0, 0, 0))).into_dyn());
    Ok([take(A)?, take(B)?])
}

fn build_g1<'b>(
    b_vv: &'b [PanelStore; 2],
    b_ov: &'b [PanelStore; 2],
    no: [usize; 2],
    nv: [usize; 2],
    at: &[[Residency; 2]; 2],
) -> Result<G1<'b>, FerricError> {
    let one = |st: usize, su: usize| {
        // Row p: (et|pu) at [(e,t)][u].
        Panels::build(
            no[su],
            g1_row_elems(nv, st, su),
            G1_LABELS[st][su],
            &at[st][su],
            move |p0, out| factor_rows_into(&b_vv[st], &b_ov[su], nv[su], p0, out),
        )
    };
    Ok([[one(A, A)?, one(A, B)?], [one(B, A)?, one(B, B)?]])
}

/// `g1` without its borrow of the factors; every block must be stored.
fn owned_g1(g1: G1<'_>) -> Result<G1<'static>, FerricError> {
    let own = |g: Panels<'_>| {
        g.into_store()
            .map(Panels::stored)
            .ok_or_else(|| FerricError::General("UCCSD(T): integrals are recomputed".into()))
    };
    let [[aa, ab], [ba, bb]] = g1;
    Ok([[own(aa)?, own(ab)?], [own(ba)?, own(bb)?]])
}

/// The integrals of the occupied spin orbitals `[start, end)`, counted alpha
/// first, copied out of the stores.
struct Tile {
    start: usize,
    /// `slabs[k][st]` is `(te|up)` at `[e, t, u]` of spin orbital `start + k`.
    slabs: Vec<[Vec<f64>; 2]>,
}

fn load_tile(
    g1: &mut G1<'_>,
    no: [usize; 2],
    start: usize,
    end: usize,
) -> Result<Tile, FerricError> {
    let mut slabs = Vec::with_capacity(end - start);
    for x in start..end {
        let (su, p) = if x < no[A] { (A, x) } else { (B, x - no[A]) };
        let mut slab = [Vec::new(), Vec::new()];
        for (st, out) in slab.iter_mut().enumerate() {
            let store = &mut g1[st][su];
            if store.cols() == 0 {
                continue;
            }
            // One row per panel, so the row is the whole panel.
            let mut buf = Vec::new();
            let copied = store.with_panel(p, &mut buf, |_, v| v.as_slice().map(<[f64]>::to_vec))?;
            *out = copied.ok_or_else(|| {
                FerricError::General("UCCSD(T): integral row not contiguous".into())
            })?;
        }
        slabs.push(slab);
    }
    Ok(Tile { start, slabs })
}

/// Where the kernel finds `(te|up)`.
enum G1View<'a> {
    /// All of it, in memory.
    Whole([[ArrayView2<'a, f64>; 2]; 2]),
    /// The tiles of one tile triple (repeats allowed).
    Tiles { noa: usize, tiles: [&'a Tile; 3] },
}

impl G1View<'_> {
    /// `(te|up)` at `[e, (t, u)]` for the occupied spin orbital `(su, p)`.
    fn row(&self, st: usize, (su, p): So, ne: usize) -> ArrayView2<'_, f64> {
        let flat: &[f64] = match self {
            Self::Whole(g) => {
                let g = &g[st][su];
                let n = g.ncols();
                &g.as_slice().expect("in-memory store is contiguous")[p * n..(p + 1) * n]
            }
            Self::Tiles { noa, tiles } => {
                let x = if su == A { p } else { noa + p };
                let t = tiles
                    .iter()
                    .find(|t| x >= t.start && x < t.start + t.slabs.len())
                    .expect("the tile triple covers its jobs");
                &t.slabs[x - t.start][st]
            }
        };
        ArrayView2::from_shape((ne, flat.len() / ne.max(1)), flat).expect("integral row shape")
    }
}

/// The amplitude blocks as spin-orbital slices.
struct T2View<'a> {
    t1: [&'a Array2<f64>; 2],
    t2aa: &'a Array4<f64>,
    t2ab: &'a Array4<f64>,
    t2bb: &'a Array4<f64>,
}

impl<'a> T2View<'a> {
    fn new(t: &'a UAmplitudes) -> Self {
        Self {
            t1: [&t.t1a, &t.t1b],
            t2aa: &t.t2aa,
            t2ab: &t.t2ab,
            t2bb: &t.t2bb,
        }
    }

    /// `t2[q, r, s, e]` over `(s, e)` with spins `(ss, se)`; `None` if the
    /// spins cannot match.
    fn pair(&self, q: So, r: So, ss: usize, se: usize) -> Option<Array2<f64>> {
        let ((sq, iq), (sr, ir)) = (q, r);
        let o = |x: ArrayView2<f64>| x.to_owned();
        match (sq, sr, ss, se) {
            (A, A, A, A) => Some(o(self.t2aa.slice(s![iq, ir, .., ..]))),
            (B, B, B, B) => Some(o(self.t2bb.slice(s![iq, ir, .., ..]))),
            (A, B, A, B) => Some(o(self.t2ab.slice(s![iq, ir, .., ..]))),
            (A, B, B, A) => Some(-o(self.t2ab.slice(s![iq, ir, .., ..]).t())),
            (B, A, A, B) => Some(-o(self.t2ab.slice(s![ir, iq, .., ..]))),
            (B, A, B, A) => Some(o(self.t2ab.slice(s![ir, iq, .., ..]).t())),
            _ => None,
        }
    }

    /// `t2[p, m, t, u]` over `(m, t*u)` with spins `(sm, st, su)`, as a
    /// matrix; `None` if the spins cannot match.
    fn row(&self, p: So, sm: usize, st: usize, su: usize) -> Option<Array2<f64>> {
        let (sp, ip) = p;
        let flat = |x: Array3<f64>| {
            let (m, t, u) = x.dim();
            x.into_shape_with_order((m, t * u))
                .expect("standard layout")
        };
        let own = |x: ndarray::ArrayView3<f64>| x.as_standard_layout().into_owned();
        let own_tr = |x: ndarray::ArrayView3<f64>| {
            x.permuted_axes([0, 2, 1]).as_standard_layout().into_owned()
        };
        match (sp, sm, st, su) {
            (A, A, A, A) => Some(flat(own(self.t2aa.slice(s![ip, .., .., ..])))),
            (B, B, B, B) => Some(flat(own(self.t2bb.slice(s![ip, .., .., ..])))),
            (A, B, A, B) => Some(flat(own(self.t2ab.slice(s![ip, .., .., ..])))),
            (A, B, B, A) => Some(-flat(own_tr(self.t2ab.slice(s![ip, .., .., ..])))),
            (B, A, A, B) => Some(-flat(own(self.t2ab.slice(s![.., ip, .., ..])))),
            (B, A, B, A) => Some(flat(own_tr(self.t2ab.slice(s![.., ip, .., ..])))),
            _ => None,
        }
    }
}

/// Swap two axes of a 3-index block, owned standard layout.
fn swap(x: &Array3<f64>, axes: [usize; 3]) -> Array3<f64> {
    x.view()
        .permuted_axes(axes)
        .as_standard_layout()
        .into_owned()
}

/// What the kernel reads beside `(te|up)`.
struct Fixed<'a> {
    ints: &'a SmallInts,
    t: T2View<'a>,
    eo: [&'a [f64]; 2],
    ev: [&'a [f64]; 2],
    nv: [usize; 2],
}

struct Kernel<'a> {
    g1: G1View<'a>,
    fixed: &'a Fixed<'a>,
}

impl Kernel<'_> {
    /// `X(p,q,r; s,t,u)` over the virtual spins `(ss, st, su)`.
    fn x_block(&self, p: So, q: So, r: So, ss: usize, st: usize, su: usize) -> Array3<f64> {
        let (nvs, nvt, nvu) = (self.fixed.nv[ss], self.fixed.nv[st], self.fixed.nv[su]);
        let mut out = Array2::<f64>::zeros((nvs, nvt * nvu));
        let ((sp, ip), (sq, iq), (sr, ir)) = (p, q, r);
        // term 1: sum_e t2[q,r,s,e] <tu||ep>
        for se in [A, B] {
            let Some(t2qr) = self.fixed.t.pair(q, r, ss, se) else {
                continue;
            };
            if st == se && su == sp {
                // (te|up) at g1[st][su] row p = [e, t, u]
                out += &t2qr.dot(&self.g1.row(st, p, nvt));
            }
            if st == sp && su == se {
                // -(tp|ue) = -(ue|tp) at g1[su][st] row p = [e, u, t]
                let x = t2qr
                    .dot(&self.g1.row(su, p, nvu))
                    .into_shape_with_order((nvs, nvu, nvt))
                    .expect("shape");
                let x = swap(&x, [0, 2, 1])
                    .into_shape_with_order((nvs, nvt * nvu))
                    .expect("shape");
                out -= &x;
            }
        }
        // term 2: - sum_m t2[p,m,t,u] <ms||qr>
        for sm in [A, B] {
            let Some(t2p) = self.fixed.t.row(p, sm, st, su) else {
                continue;
            };
            if sm == sq && ss == sr {
                // (mq|sr) at g2[sm][ss][q, r] = [m, s]
                let g = self.fixed.ints.g2[sm][ss].slice(s![iq, ir, .., ..]);
                out -= &g.t().dot(&t2p);
            }
            if sm == sr && ss == sq {
                // -(mr|sq) at g2[sm][ss][r, q] = [m, s]
                let g = self.fixed.ints.g2[sm][ss].slice(s![ir, iq, .., ..]);
                out += &g.t().dot(&t2p);
            }
        }
        out.into_shape_with_order((nvs, nvt, nvu)).expect("shape")
    }

    /// `Y(p,q,r; s,t,u) = t1[p,s] <tu||qr>` over the virtual spins.
    fn y_block(&self, p: So, q: So, r: So, ss: usize, st: usize, su: usize) -> Array3<f64> {
        let (nvs, nvt, nvu) = (self.fixed.nv[ss], self.fixed.nv[st], self.fixed.nv[su]);
        let mut out = Array3::<f64>::zeros((nvs, nvt, nvu));
        let ((sp, ip), (sq, iq), (sr, ir)) = (p, q, r);
        if sp != ss {
            return out;
        }
        let mut g = Array2::<f64>::zeros((nvt, nvu));
        if st == sq && su == sr {
            g += &self.fixed.ints.g3[st][su].slice(s![iq, ir, .., ..]);
        }
        if st == sr && su == sq {
            g -= &self.fixed.ints.g3[st][su].slice(s![ir, iq, .., ..]);
        }
        let t1p = self.fixed.t.t1[ss].row(ip);
        for (a, mut slab) in out.outer_iter_mut().enumerate() {
            slab.scaled_add(t1p[a], &g);
        }
        out
    }

    /// `P(i/jk) P(a/bc)` of `X` or `Y` on the canonical virtual layout `sv`.
    fn antisym(
        &self,
        i: So,
        j: So,
        k: So,
        sv: [usize; 3],
        f: impl Fn(&Self, So, So, So, usize, usize, usize) -> Array3<f64>,
    ) -> Array3<f64> {
        let [sa, sb, sc] = sv;
        let mut out =
            Array3::<f64>::zeros((self.fixed.nv[sa], self.fixed.nv[sb], self.fixed.nv[sc]));
        for ((p, q, r), sgn) in [((i, j, k), 1.0), ((j, i, k), -1.0), ((k, j, i), -1.0)] {
            out.scaled_add(sgn, &f(self, p, q, r, sa, sb, sc));
            out.scaled_add(-sgn, &swap(&f(self, p, q, r, sb, sa, sc), [1, 0, 2]));
            out.scaled_add(-sgn, &swap(&f(self, p, q, r, sc, sb, sa), [2, 1, 0]));
        }
        out
    }

    /// `sum_abc (W + V) W / D` for one occupied triple on layout `sv`.
    fn triple(&self, i: So, j: So, k: So, sv: [usize; 3]) -> f64 {
        let w = self.antisym(i, j, k, sv, Self::x_block);
        let v = self.antisym(i, j, k, sv, Self::y_block);
        let e_occ = self.fixed.eo[i.0][i.1] + self.fixed.eo[j.0][j.1] + self.fixed.eo[k.0][k.1];
        let [sa, sb, sc] = sv;
        let mut acc = 0.0f64;
        for (a, &ea) in self.fixed.ev[sa].iter().enumerate() {
            for (b, &eb) in self.fixed.ev[sb].iter().enumerate() {
                for (c, &ec) in self.fixed.ev[sc].iter().enumerate() {
                    let d = e_occ - ea - eb - ec;
                    let wv = w[[a, b, c]];
                    acc += (wv + v[[a, b, c]]) * wv / d;
                }
            }
        }
        acc
    }
}

/// One canonical occupied triple: class index (number of beta occupied
/// spin orbitals), the three spin orbitals, and the virtual layout.
type Job = (usize, So, So, So, [usize; 3]);

/// Every canonical occupied triple of the four classes, in a fixed order.
fn jobs(no: [usize; 2]) -> Vec<Job> {
    let mut out = Vec::new();
    let [na, nb] = no;
    for i in 0..na {
        for j in i + 1..na {
            for k in j + 1..na {
                out.push((0, (A, i), (A, j), (A, k), [A, A, A]));
            }
        }
    }
    for i in 0..na {
        for j in i + 1..na {
            for k in 0..nb {
                out.push((1, (A, i), (A, j), (B, k), [A, A, B]));
            }
        }
    }
    for i in 0..na {
        for j in 0..nb {
            for k in j + 1..nb {
                out.push((2, (A, i), (B, j), (B, k), [A, B, B]));
            }
        }
    }
    for i in 0..nb {
        for j in i + 1..nb {
            for k in j + 1..nb {
                out.push((3, (B, i), (B, j), (B, k), [B, B, B]));
            }
        }
    }
    out
}

/// Weight of a class: see the module docs.
pub(crate) const CLASS_WEIGHTS: [f64; 4] = [1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0];

/// f64 one triple holds: the `W` and `V` blocks plus three `X`/`Y`
/// temporaries and a transposed copy, each at most `nv_max^3`.
fn per_triple_elems(nv: [usize; 2]) -> usize {
    nv[0].max(nv[1]).saturating_pow(3).saturating_mul(6)
}

/// The plan of one UCCSD(T) run.
#[derive(Debug, Clone)]
pub struct UTriplesPlan {
    /// The plan, with every store charged where it lives. It fits.
    pub plan: MemoryPlan,
    /// Where the AO 3-index tensor of the setup lives.
    pub ao: AoTier,
    /// Where `(te|up)` lives, by spin of `(t, e)` and of `(u, p)`.
    pub g1: [[Residency; 2]; 2],
    /// Occupied spin orbitals per tile; `None` when every `(te|up)` is in
    /// memory and is read in place.
    pub tile: Option<usize>,
    /// Triples per parallel band.
    pub band: usize,
}

const TILES_LABEL: &str = "(te|up) tiles (3)";
const BAND_LABEL: &str = "triples band (6 n_vir^3 per triple)";

/// The setup stage alone: the per-spin RI blocks and the AO tensor they come
/// from. Returns its peak and the AO tier.
fn setup_stage(shape: &UCcsdShape, budget_bytes: usize) -> Result<(usize, AoTier), FerricError> {
    let mut p = MemoryPlan::with_budget_bytes(budget_bytes, "UCCSD(T) [setup]");
    p.reserve(
        AO_TENSOR_LABEL,
        shape
            .naux
            .saturating_mul(shape.nbas)
            .saturating_mul(shape.nbas),
        Lifetime::Transient,
    );
    p.reserve("per-spin RI blocks", shape.ri_elems(), Lifetime::Resident);
    let ao = plan_ao_tensor(&mut p, shape.naux, shape.nbas)?;
    Ok((p.peak_bytes(), ao))
}

/// Decide where the `(te|up)` integrals of (T) live and how wide its tiles and
/// bands are, from the shape and the budget. The caller's amplitudes are not
/// charged: they are the CCSD result the caller already holds.
///
/// # Errors
///
/// The plan's breakdown when one triple with its three integral slabs does not
/// fit (or, under `storage = "memory"`, when all integrals do not).
pub fn u_ccsd_t_plan(shape: UCcsdShape, budget_bytes: usize) -> Result<UTriplesPlan, FerricError> {
    let UCcsdShape { no, nv, naux, .. } = shape;
    let policy = storage_policy()?;
    let (setup_bytes, ao) = setup_stage(&shape, budget_bytes)?;
    let (ri, small) = (shape.ri_elems(), SmallInts::elems(no, nv));
    // B_ov and B_vv, which a recomputed row is formed from.
    let factors = naux.saturating_mul((0..2).fold(0usize, |n, s| {
        n.saturating_add((no[s] + nv[s]).saturating_mul(nv[s]))
    }));
    let label = format!("UCCSD(T) (no={no:?}, nv={nv:?})");
    let base = |keep_factors: bool| {
        let mut p = MemoryPlan::with_budget_bytes(budget_bytes, label.clone());
        p.reserve("(mq|sr), (tq|ur) blocks", small, Lifetime::Resident);
        // The setup: the RI blocks, and before the integrals the AO tensor;
        // the small blocks are built beside one unpermuted copy of theirs.
        let setup = (setup_bytes / F64_BYTES)
            .saturating_sub(small)
            .max(ri.saturating_add(small));
        let kept = if keep_factors { factors } else { 0 };
        p.reserve("B_ov/B_vv for recomputed (te|up)", kept, Lifetime::Resident);
        p.reserve(
            "per-spin RI blocks (setup, with the AO tensor)",
            setup.saturating_sub(kept),
            Lifetime::Transient,
        );
        p.reserve(BAND_LABEL, per_triple_elems(nv), Lifetime::Transient);
        p
    };
    let cases = [(A, A), (A, B), (B, A), (B, B)];
    let wants = cases.map(|(st, su)| {
        StoreWant::new(G1_LABELS[st][su], no[su], g1_row_elems(nv, st, su), 1).recomputable()
    });
    // The band takes what the residents leave, and is charged at its width.
    let njobs = jobs(no).len().max(1);
    let widen_band = |p: &mut MemoryPlan| {
        let residents: usize = p
            .reservations()
            .iter()
            .filter(|r| r.lifetime == Lifetime::Resident)
            .map(|r| r.bytes())
            .sum();
        let per = per_triple_elems(nv);
        let free = p.budget_bytes().saturating_sub(residents);
        let band = widest_fitting(njobs, |w| {
            per.saturating_mul(w).saturating_mul(F64_BYTES) <= free
        });
        p.reserve(BAND_LABEL, per.saturating_mul(band), Lifetime::Transient);
        band
    };
    // Everything in memory, as long as it fits.
    if matches!(policy, StoragePolicy::Auto | StoragePolicy::Memory) {
        let mut p = base(false);
        for w in &wants {
            p.reserve(&w.label, w.charged_elems(Tier::Memory), Lifetime::Resident);
        }
        let fits = p.check();
        if fits.is_ok() || policy == StoragePolicy::Memory {
            fits?;
            let at = |su: usize| Residency::memory(no[su]);
            return Ok(UTriplesPlan {
                band: widen_band(&mut p),
                plan: p,
                ao,
                g1: [[at(A), at(B)]; 2],
                tile: None,
            });
        }
    }
    // Three tiles of slabs; a row at a time is read or rebuilt into them.
    let slab = slab_elems(nv, A).max(slab_elems(nv, B));
    let tiled = |w: usize| slab.saturating_mul(3).saturating_mul(w);
    let decide = |keep_factors: bool| {
        let mut p = base(keep_factors);
        p.reserve(TILES_LABEL, tiled(1), Lifetime::Resident);
        decide_all(&mut p, &wants).map(|at| (p, at))
    };
    // The factors are kept only when some block is rebuilt from them.
    let (mut plan, at) = match decide(false) {
        Ok((p, at)) if at.iter().all(|r| r.tier != Tier::Recompute) => (p, at),
        _ => decide(true)?,
    };
    // Half of what is left widens the tiles, the rest the band.
    let left = plan.remaining();
    let tile = widest_fitting((no[A] + no[B]).max(1), |w| {
        tiled(w - 1).saturating_mul(F64_BYTES) <= left / 2
    });
    plan.reserve(TILES_LABEL, tiled(tile), Lifetime::Resident);
    Ok(UTriplesPlan {
        band: widen_band(&mut plan),
        plan,
        ao,
        g1: [[at[0], at[1]], [at[2], at[3]]],
        tile: Some(tile),
    })
}

/// The partial of every job, in job order: `band` triples at a time.
fn run_jobs(kernel: &Kernel<'_>, jobs: &[Job], band: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(jobs.len());
    for chunk in jobs.chunks(band.max(1)) {
        out.extend(with_blas_threads(1, || {
            chunk
                .par_iter()
                .map(|&(_, i, j, k, sv)| kernel.triple(i, j, k, sv))
                .collect::<Vec<f64>>()
        }));
    }
    out
}

/// [`run_jobs`] in tiles of `width` occupied spin orbitals (alpha first), with
/// at most three tiles of integrals in memory.
fn run_tiled(
    g1: &mut G1<'_>,
    fixed: &Fixed<'_>,
    jobs: &[Job],
    no: [usize; 2],
    (width, band): (usize, usize),
) -> Result<Vec<f64>, FerricError> {
    let n = no[A] + no[B];
    let tile_of = |(s, p): So| (if s == A { p } else { no[A] + p }) / width;
    // Jobs by tile triple; the canonical order makes i < j < k in the
    // alpha-first count.
    let mut by_tiles = std::collections::BTreeMap::<[usize; 3], Vec<usize>>::new();
    for (x, &(_, i, j, k, _)) in jobs.iter().enumerate() {
        by_tiles
            .entry([tile_of(i), tile_of(j), tile_of(k)])
            .or_default()
            .push(x);
    }
    let mut held: Vec<(usize, Tile)> = Vec::new();
    let mut out = vec![0.0; jobs.len()];
    for (tiles, idx) in &by_tiles {
        held.retain(|(t, _)| tiles.contains(t));
        for t in tiles {
            if !held.iter().any(|(h, _)| h == t) {
                let end = ((t + 1) * width).min(n);
                held.push((*t, load_tile(g1, no, t * width, end)?));
            }
        }
        let get = |t: usize| &held.iter().find(|(h, _)| *h == t).expect("loaded above").1;
        let k = Kernel {
            g1: G1View::Tiles {
                noa: no[A],
                tiles: tiles.map(get),
            },
            fixed,
        };
        let mine: Vec<Job> = idx.iter().map(|&x| jobs[x]).collect();
        for (&x, e) in idx.iter().zip(run_jobs(&k, &mine, band)) {
            out[x] = e;
        }
    }
    Ok(out)
}

/// [`u_ccsd_t`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `scf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
pub fn u_ccsd_t_on(
    aux: &PreparedAux<'_>,
    scf: &ScfResult,
    cc: &UCcsdResult,
    cfg: &CcConfig,
) -> Result<UTriples, FerricError> {
    let sys = aux.system();
    aux.check_reference(scf)?;
    u_ccsd_t(sys.mol(), sys.basis(), aux.basis(), sys.op(), scf, cc, cfg)
}

/// Spin-blocked (T) correction for converged UCCSD amplitudes `cc`.
///
/// `cfg.frozen_core` must be the value the amplitudes were solved with (it
/// sets the occupied blocks); a shape mismatch is an error.
///
/// # Errors
///
/// A non-UHF reference, amplitudes that do not match the reference's
/// active spaces, or integral blocks over the memory budget.
pub fn u_ccsd_t(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    cc: &UCcsdResult,
    cfg: &CcConfig,
) -> Result<UTriples, FerricError> {
    let (nocc, nmo) = crate::u_ccsd::uhf_counts(mol, scf)?;
    let no = [
        ferric_mp2::rimp2::active_occ(nocc[0], cfg.frozen_core)?,
        ferric_mp2::rimp2::active_occ(nocc[1], cfg.frozen_core)?,
    ];
    let nv = [nmo[0] - nocc[0], nmo[1] - nocc[1]];
    let t = &cc.amplitudes;
    if t.t1a.dim() != (no[0], nv[0])
        || t.t1b.dim() != (no[1], nv[1])
        || t.t2ab.dim() != (no[0], no[1], nv[0], nv[1])
    {
        return Err(FerricError::General(format!(
            "u_ccsd_t: amplitudes {:?}/{:?} do not match the reference's active spaces \
             (no={no:?}, nv={nv:?}); pass the frozen_core the UCCSD run used",
            t.t1a.dim(),
            t.t1b.dim()
        )));
    }
    let pool = ferric_core::memory::pool::global();
    let budget = ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut p = u_ccsd_t_plan(
        UCcsdShape {
            no,
            nv,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            diis_subspace: 0,
        },
        budget,
    )?;
    if let Some(pool) = &pool {
        p.plan = p.plan.with_pool(pool);
    }
    let _charge = p.plan.commit()?;

    let mut ri = URiBlocks::build_with(mol, obs, dfbs, op, scf, cfg.frozen_core, p.ao)?;
    let ints = SmallInts::build(&ri);
    ri.b_oo = std::array::from_fn(|_| Array3::zeros((0, 0, 0)));
    let (b_vv, b_ov) = (take_stores(&mut ri.b_vv)?, take_stores(&mut ri.b_ov)?);
    let mut g1 = build_g1(&b_vv, &b_ov, no, nv, &p.g1)?;
    let fixed = Fixed {
        ints: &ints,
        t: T2View::new(t),
        eo: [&ri.eo[A], &ri.eo[B]],
        ev: [&ri.ev[A], &ri.ev[B]],
        nv,
    };
    let jobs = jobs(no);
    let recomputed = g1.iter().flatten().any(|g| g.tier() == Tier::Recompute);
    let partials = if recomputed {
        let widths = (p.tile.unwrap_or(1), p.band);
        run_tiled(&mut g1, &fixed, &jobs, no, widths)?
    } else {
        // Stored: the factors are done with.
        let mut g1 = owned_g1(g1)?;
        drop((b_vv, b_ov));
        match p.tile {
            Some(tile) => run_tiled(&mut g1, &fixed, &jobs, no, (tile, p.band))?,
            None => {
                let whole = |g: &'_ Panels<'_>| g.store().and_then(PanelStore::as_memory);
                let gone = || FerricError::General("UCCSD(T): integrals not in memory".into());
                let [[aa, ab], [ba, bb]] = &g1;
                let g = [
                    [whole(aa).ok_or_else(gone)?, whole(ab).ok_or_else(gone)?],
                    [whole(ba).ok_or_else(gone)?, whole(bb).ok_or_else(gone)?],
                ];
                let k = Kernel {
                    g1: G1View::Whole(g),
                    fixed: &fixed,
                };
                run_jobs(&k, &jobs, p.band)
            }
        }
    };
    // Summed in the canonical order whatever order the tiles ran in.
    let mut classes = [0.0f64; 4];
    for (&(cls, ..), e) in jobs.iter().zip(partials) {
        classes[cls] += e;
    }
    let [aaa, aab, abb, bbb] = [0, 1, 2, 3].map(|c| CLASS_WEIGHTS[c] * classes[c]);
    Ok(UTriples {
        e_t: aaa + aab + abb + bbb,
        aaa,
        aab,
        abb,
        bbb,
    })
}
