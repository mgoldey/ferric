//! Shared machinery of the four-centre derivative-integral contractions: the
//! nuclear gradient's `Σ Γ ∂(μν|λσ)/∂R`, and the analytic Hessian's skeleton
//! `Σ Γ ∂²(μν|λσ)` and first-order Fock matrices.
//!
//! * [`Gamma`]: a two-particle density given as a sum of density products
//!   (`c · A_μν B_λσ`, Coulomb pairing, or `c · A_μλ B_νσ`, exchange pairing),
//!   which is what every Γ of the SCF gradients and Hessians is. Knowing the
//!   products, [`Gamma::perm_summed`] builds `Σ_perms Γ` for a whole shell
//!   quartet from small density tiles gathered once per quartet, instead of
//!   eight closure calls of four bounds-checked reads per AO quartet; and a
//!   [`Gamma`] can be carried to the contraction-rotated basis
//!   ([`Gamma::rotated`]).
//! * [`QuartetWalk`]: the screened canonical shell quartets, enumerated per
//!   bra pair inside fixed groups of bra pairs (a pure function of the
//!   bounds, the density bound and the threshold, never of the thread count)
//!   instead of one serial `O(nsh⁴)` list, with a pairwise density bound in
//!   place of a single `max|D|`.

use super::QuartetBlock;
use crate::screening::SchwarzBounds;
use ferric_core::memory::pool::{self, Reservation};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::shell_pairs::{PairCut, PairOrder, ShellPairSet, Ties, Triangle};
use ndarray::{Array2, CowArray, Ix2};

// Memory planes of a derivative walk. Every buffer of a walk that grows with
// the system is charged to the shared pool under `"{plane} <part>"`, `plane`
// naming the contraction ("HF/KS gradient", "SCF Hessian 2e skeleton", "SCF
// Hessian first-order Fock"):
//
// * `density copies` — operands the walk owns (rotated to the contracted
//   basis, or re-laid-out from a non-standard layout): `nbf²` each
//   ([`charge_density_copies`]);
// * `shell-block density bound` — the `nsh²` screening tables of [`Weight`];
// * `shell-pair work list` — the bra pairs of [`QuartetWalk`], `≤ nsh²/2`;
// * `group partials` — one band of per-group partial results
//   ([`charge_group_band`]).
//
// Charged after the build, as an accounting of a resident buffer: none of
// them steers which quartets are computed, and the band width they set
// changes no bit (partials are folded in group order). Per-worker scratch
// (density tiles, the integral buffers) is bounded by the largest shell
// quartet, not the system, and is not charged.

/// Bytes of the `f64` matrices among `mats` that are owned copies (borrowed
/// operands cost the walk nothing).
pub(crate) fn owned_bytes<'r, 'm: 'r>(
    mats: impl IntoIterator<Item = &'r CowArray<'m, f64, Ix2>>,
) -> usize {
    mats.into_iter()
        .filter(|m| m.is_owned())
        .map(|m| m.len() * std::mem::size_of::<f64>())
        .sum()
}

/// Charge `bytes` of density copies a walk holds (see [`owned_bytes`]).
///
/// The charge is this rank's own (its pool's free bytes): under MPI the
/// walk's caller agrees the outcome before its next collective. The first
/// charge of every walk, so it is also the walks' fault-injection site
/// ([`crate::rank_agree::stage::WALK_PLANE`]).
pub(crate) fn charge_density_copies(plane: &str, bytes: usize) -> Result<Reservation, FerricError> {
    crate::rank_agree::fault_point(crate::rank_agree::stage::WALK_PLANE)?;
    pool::reserve_global(&format!("{plane} density copies"), bytes)
}

/// Width of the band of group partials a walk keeps live, and its charge.
///
/// `full` is the budget-derived width (never read from the thread count);
/// the width is narrowed to what the pool has free, down to one partial,
/// which is reserved outright: a pool that cannot hold one partial refuses
/// by name. A width collapsed to one of `full > 1` is reported through
/// [`ferric_core::memory::warn_width_collapsed`]. The width changes only how
/// many partials are formed at once, never the fold order or a bit.
pub(crate) fn charge_group_band(
    plane: &'static str,
    full: usize,
    partial_bytes: usize,
) -> Result<(usize, Reservation), FerricError> {
    let label = format!("{plane} group partials");
    let full = full.max(1);
    let free = pool::global_available_bytes();
    let want = free.map_or(full, |a| full.min(a / partial_bytes.max(1)).max(1));
    let (width, charge) = match pool::try_reserve_global(&label, want.saturating_mul(partial_bytes))
    {
        Some(r) => (want, r),
        None => (1, pool::reserve_global(&label, partial_bytes)?),
    };
    if width == 1 && full > 1 {
        ferric_core::memory::warn_width_collapsed(
            plane,
            1,
            full,
            free.unwrap_or(0),
            "its group partials are formed and folded one at a time (same result, less parallel)",
        );
    }
    Ok((width, charge))
}

/// Index pairing of one product term of a [`Gamma`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pairing {
    /// `A_μν B_λσ`.
    Coulomb,
    /// `A_μλ B_νσ`.
    Exchange,
}

/// One term `coef · A · B` of a [`Gamma`]; `a`, `b` index [`Gamma::mats`].
#[derive(Clone, Copy, Debug)]
struct Term {
    coef: f64,
    a: usize,
    b: usize,
    pairing: Pairing,
}

/// A two-particle density `Γ_μνλσ = Σ_t c_t · A_t[p] · B_t[q]`, `(p, q)` =
/// `(μν, λσ)` for a Coulomb term and `(μλ, νσ)` for an exchange term.
///
/// The operands are held in standard layout (borrowed when they already
/// are); terms with a zero coefficient are dropped at construction.
pub(crate) struct Gamma<'a> {
    mats: Vec<CowArray<'a, f64, Ix2>>,
    /// Address of each borrowed operand, to share one copy between terms.
    keys: Vec<*const Array2<f64>>,
    terms: Vec<Term>,
}

// SAFETY: `keys` are only compared, never dereferenced; everything else is
// plain data.
unsafe impl Send for Gamma<'_> {}
// SAFETY: as above, `Gamma` has no interior mutability.
unsafe impl Sync for Gamma<'_> {}

/// Per-thread scratch of [`Gamma::perm_summed`].
#[derive(Default)]
pub(crate) struct GammaScratch {
    p: Vec<f64>,
    r: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    x: Vec<[f64; 4]>,
    y: Vec<[f64; 4]>,
    z: Vec<[f64; 4]>,
    w: Vec<[f64; 4]>,
}

#[inline(always)]
fn flag(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn dot4(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

impl<'a> Gamma<'a> {
    /// An empty Γ (identically zero until terms are added).
    pub(crate) fn new() -> Self {
        Gamma {
            mats: Vec::new(),
            keys: Vec::new(),
            terms: Vec::new(),
        }
    }

    /// The RHF density `½ D_μν D_λσ − ¼ D_μλ D_νσ`.
    pub(crate) fn rhf(d: &'a Array2<f64>) -> Self {
        Self::new().coulomb(0.5, d, d).exchange(-0.25, d, d)
    }

    /// The UHF density `½ D_μν D_λσ − ½ (D^α_μλ D^α_νσ + D^β_μλ D^β_νσ)`,
    /// `D = D^α + D^β`.
    pub(crate) fn uhf(d: &'a Array2<f64>, da: &'a Array2<f64>, db: &'a Array2<f64>) -> Self {
        Self::new()
            .coulomb(0.5, d, d)
            .exchange(-0.5, da, da)
            .exchange(-0.5, db, db)
    }

    /// Add `coef · A_μν B_λσ`.
    pub(crate) fn coulomb(self, coef: f64, a: &'a Array2<f64>, b: &'a Array2<f64>) -> Self {
        self.term(coef, a, b, Pairing::Coulomb)
    }

    /// Add `coef · A_μλ B_νσ`.
    pub(crate) fn exchange(self, coef: f64, a: &'a Array2<f64>, b: &'a Array2<f64>) -> Self {
        self.term(coef, a, b, Pairing::Exchange)
    }

    fn term(mut self, coef: f64, a: &'a Array2<f64>, b: &'a Array2<f64>, pairing: Pairing) -> Self {
        assert!(
            a.is_square() && a.dim() == b.dim(),
            "two-particle density operands must be square and of one size: {:?} vs {:?}",
            a.dim(),
            b.dim()
        );
        if let Some(m) = self.mats.first() {
            assert_eq!(
                m.dim(),
                a.dim(),
                "two-particle density operands of different sizes"
            );
        }
        if coef == 0.0 {
            return self;
        }
        let a = self.operand(a);
        let b = self.operand(b);
        self.terms.push(Term {
            coef,
            a,
            b,
            pairing,
        });
        self
    }

    fn operand(&mut self, m: &'a Array2<f64>) -> usize {
        let key = m as *const Array2<f64>;
        if let Some(i) = self.keys.iter().position(|&k| k == key) {
            return i;
        }
        self.keys.push(key);
        self.mats.push(m.as_standard_layout());
        self.mats.len() - 1
    }

    /// True when every term was dropped (Γ ≡ 0).
    pub(crate) fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Bytes of the operands this Γ holds as copies ([`owned_bytes`]).
    pub(crate) fn owned_bytes(&self) -> usize {
        owned_bytes(&self.mats)
    }

    /// The same Γ on the contraction-rotated basis of `r`: each operand `M`
    /// becomes `Tᵀ M T` (`crate::gradient::gradient_rotation`).
    pub(crate) fn rotated(&self, r: &crate::direct_jk::gc_rotation::RotatedJk) -> Gamma<'static> {
        Gamma {
            mats: self
                .mats
                .iter()
                .map(|m| CowArray::from(r.forward(&m.to_owned())))
                .collect(),
            keys: vec![std::ptr::null(); self.mats.len()],
            terms: self.terms.clone(),
        }
    }

    /// `Γ_μνλσ` of one AO quartet, term by term (the test oracle of
    /// [`Gamma::perm_summed`]).
    #[cfg(test)]
    pub(crate) fn eval(&self, mu: usize, nu: usize, la: usize, sg: usize) -> f64 {
        self.terms
            .iter()
            .map(|t| {
                let (a, b) = (&self.mats[t.a], &self.mats[t.b]);
                t.coef
                    * match t.pairing {
                        Pairing::Coulomb => a[(mu, nu)] * b[(la, sg)],
                        Pairing::Exchange => a[(mu, la)] * b[(nu, sg)],
                    }
            })
            .sum()
    }

    /// Shell-block maximum of the operands, `T[(i, j)] = max_m max_{μ∈i, ν∈j}
    /// |M_μν|` over every operand `M`, symmetrized (`T = max(T, Tᵀ)`): an
    /// elementwise bound on every density read of a quartet, whatever
    /// permutation reads it.
    fn shell_table(&self, prep: &PreparedBasis) -> Array2<f64> {
        let nsh = prep.nshells();
        let mut t = Array2::<f64>::zeros((nsh, nsh));
        for m in &self.mats {
            shell_block_max_into(prep, &m.view(), 1.0, &mut t);
        }
        symmetrize_max(&mut t);
        t
    }

    /// The screening weight of `Γ` ([`Weight::Product`]).
    pub(crate) fn weight(&self, prep: &PreparedBasis) -> Weight {
        Weight::Product {
            t: self.shell_table(prep),
            coulomb: self.terms.iter().any(|t| t.pairing == Pairing::Coulomb),
            exchange: self.terms.iter().any(|t| t.pairing == Pairing::Exchange),
        }
    }

    /// `out[idx] = Σ_perms Γ` for every AO quartet of `blk`, in the
    /// row-major `[n1][n2][n3][n4]` order of libint2's blocks, over the index
    /// permutations of `(μν|λσ)` the canonical quartet stands for (the set
    /// `crate::gradient::sum_equivalent_perms` sums, factored per term).
    pub(crate) fn perm_summed(&self, blk: &QuartetBlock, out: &mut Vec<f64>, s: &mut GammaScratch) {
        out.clear();
        out.resize(blk.block_sz, 0.0);
        for t in &self.terms {
            let a = self.mats[t.a].as_slice().expect("standard layout");
            let b = self.mats[t.b].as_slice().expect("standard layout");
            let nbf = self.mats[t.a].nrows();
            match t.pairing {
                Pairing::Coulomb => coulomb_term(t.coef, a, b, nbf, blk, out, s),
                Pairing::Exchange => exchange_term(t.coef, a, b, nbf, blk, out, s),
            }
        }
    }
}

/// Add `coef · Σ_perms A[p] B[q]` of a Coulomb term:
/// `(A_μν + s12 A_νμ)(B_λσ + s34 B_σλ) + s1234 (A_λσ + s34 A_σλ)(B_μν + s12 B_νμ)`.
#[inline]
fn coulomb_term(
    coef: f64,
    a: &[f64],
    b: &[f64],
    nbf: usize,
    blk: &QuartetBlock,
    out: &mut [f64],
    s: &mut GammaScratch,
) {
    let [n1, n2, n3, n4] = blk.n;
    let (n12, n34) = (n1 * n2, n3 * n4);
    let [o1, o2, o3, o4] = blk.o;
    let pair = |m: &[f64],
                oi: usize,
                ni: usize,
                oj: usize,
                nj: usize,
                both: bool,
                c: f64,
                v: &mut Vec<f64>| {
        v.clear();
        for i in 0..ni {
            for j in 0..nj {
                let (p, q) = (oi + i, oj + j);
                let x = if both {
                    m[p * nbf + q] + m[q * nbf + p]
                } else {
                    m[p * nbf + q]
                };
                v.push(c * x);
            }
        }
    };
    pair(a, o1, n1, o2, n2, blk.sym12, coef, &mut s.p);
    pair(b, o3, n3, o4, n4, blk.sym34, 1.0, &mut s.r);
    if blk.sym1234 {
        pair(a, o3, n3, o4, n4, blk.sym34, 1.0, &mut s.u);
        pair(b, o1, n1, o2, n2, blk.sym12, coef, &mut s.v);
        for (ij, row) in out.chunks_exact_mut(n34).enumerate().take(n12) {
            let (pi, vi) = (s.p[ij], s.v[ij]);
            for ((o, rk), uk) in row.iter_mut().zip(&s.r).zip(&s.u) {
                *o += pi * rk + vi * uk;
            }
        }
    } else {
        for (ij, row) in out.chunks_exact_mut(n34).enumerate().take(n12) {
            let pi = s.p[ij];
            for (o, rk) in row.iter_mut().zip(&s.r) {
                *o += pi * rk;
            }
        }
    }
}

/// Add `coef · Σ_perms A_pr B_qs` of an exchange term, as two families of
/// four products sharing index pairs: `(μλ)(νσ)` from permutations 1, 4, 5,
/// 8 and `(νλ)(μσ)` from 2, 3, 6, 7 (in `sum_equivalent_perms`' order).
fn exchange_term(
    coef: f64,
    a: &[f64],
    b: &[f64],
    nbf: usize,
    blk: &QuartetBlock,
    out: &mut [f64],
    s: &mut GammaScratch,
) {
    let [n1, n2, n3, n4] = blk.n;
    let [o1, o2, o3, o4] = blk.o;
    let (f12, f34, f1234) = (flag(blk.sym12), flag(blk.sym34), flag(blk.sym1234));
    let at = |m: &[f64], p: usize, q: usize| m[p * nbf + q];
    // X[a,c] · Y[b,d]: perms 1 (A_μλ B_νσ), 4 (A_νσ B_μλ), 5 (A_λμ B_σν),
    // 8 (A_σν B_λμ).
    s.x.clear();
    for i in 0..n1 {
        let mu = o1 + i;
        for k in 0..n3 {
            let la = o3 + k;
            s.x.push([
                coef * at(a, mu, la),
                coef * f12 * f34 * at(b, mu, la),
                coef * f1234 * at(a, la, mu),
                coef * f1234 * f12 * f34 * at(b, la, mu),
            ]);
        }
    }
    s.y.clear();
    for j in 0..n2 {
        let nu = o2 + j;
        for l in 0..n4 {
            let sg = o4 + l;
            s.y.push([at(b, nu, sg), at(a, nu, sg), at(b, sg, nu), at(a, sg, nu)]);
        }
    }
    // Z[b,c] · W[a,d]: perms 2 (A_νλ B_μσ), 3 (A_μσ B_νλ), 6 (A_λν B_σμ),
    // 7 (A_σμ B_λν).
    s.z.clear();
    for j in 0..n2 {
        let nu = o2 + j;
        for k in 0..n3 {
            let la = o3 + k;
            s.z.push([
                coef * f12 * at(a, nu, la),
                coef * f34 * at(b, nu, la),
                coef * f1234 * f12 * at(a, la, nu),
                coef * f1234 * f34 * at(b, la, nu),
            ]);
        }
    }
    s.w.clear();
    for i in 0..n1 {
        let mu = o1 + i;
        for l in 0..n4 {
            let sg = o4 + l;
            s.w.push([at(b, mu, sg), at(a, mu, sg), at(b, sg, mu), at(a, sg, mu)]);
        }
    }
    let n34 = n3 * n4;
    for i in 0..n1 {
        let xrow = &s.x[i * n3..(i + 1) * n3];
        let wrow = &s.w[i * n4..(i + 1) * n4];
        for j in 0..n2 {
            let yrow = &s.y[j * n4..(j + 1) * n4];
            let zrow = &s.z[j * n3..(j + 1) * n3];
            let base = (i * n2 + j) * n34;
            let cd = &mut out[base..base + n34];
            for ((oc, xc), zc) in cd.chunks_exact_mut(n4).zip(xrow).zip(zrow) {
                for ((o, yd), wd) in oc.iter_mut().zip(yrow).zip(wrow) {
                    *o += dot4(xc, yd) + dot4(zc, wd);
                }
            }
        }
    }
}

/// `t[(i, j)] = max(t[(i, j)], scale · max_{μ∈i, ν∈j} |m_μν|)`.
pub(crate) fn shell_block_max_into(
    prep: &PreparedBasis,
    m: &ndarray::ArrayView2<'_, f64>,
    scale: f64,
    t: &mut Array2<f64>,
) {
    let (dims, offs) = (prep.shell_dims(), prep.shell_offsets());
    let nsh = prep.nshells();
    for si in 0..nsh {
        for sj in 0..nsh {
            let mut mx = 0.0f64;
            for a in 0..dims[si] {
                for b in 0..dims[sj] {
                    mx = mx.max(m[(offs[si] + a, offs[sj] + b)].abs());
                }
            }
            let v = scale.abs() * mx;
            if v > t[(si, sj)] {
                t[(si, sj)] = v;
            }
        }
    }
}

/// `t = max(t, tᵀ)` elementwise.
pub(crate) fn symmetrize_max(t: &mut Array2<f64>) {
    let n = t.nrows();
    for i in 0..n {
        for j in 0..i {
            let m = t[(i, j)].max(t[(j, i)]);
            t[(i, j)] = m;
            t[(j, i)] = m;
        }
    }
}

/// The density factor of a quartet's screening estimate `Q12·Q34·w`.
pub(crate) enum Weight {
    /// A two-particle density (second order in the densities, the gradient
    /// and the Hessian skeleton): `w = max(T12·T34, T13·T24, T14·T23)` over
    /// the pairings present (Coulomb reads blocks 12 and 34, exchange 13·24
    /// and 14·23), `T` the symmetric shell-block bound of
    /// [`Gamma::weight`].
    Product {
        t: Array2<f64>,
        coulomb: bool,
        exchange: bool,
    },
    /// A first-order Fock contraction (the Hessian's `G^x`):
    /// `w = max(TJ12, TJ34, TK13, TK14, TK23, TK24)`, `TJ` bounding the
    /// Coulomb densities and `TK` the scaled exchange densities.
    Linear { tj: Array2<f64>, tk: Array2<f64> },
}

impl Weight {
    /// Bytes of the shell-block tables.
    fn bytes(&self) -> usize {
        let n = match self {
            Weight::Product { t, .. } => t.len(),
            Weight::Linear { tj, tk } => tj.len() + tk.len(),
        };
        n * std::mem::size_of::<f64>()
    }

    /// The largest `w` of any quartet.
    fn max(&self) -> f64 {
        let mx = |t: &Array2<f64>| t.iter().cloned().fold(0.0f64, f64::max);
        match self {
            Weight::Product {
                t,
                coulomb,
                exchange,
            } => {
                if *coulomb || *exchange {
                    mx(t) * mx(t)
                } else {
                    0.0
                }
            }
            Weight::Linear { tj, tk } => mx(tj).max(mx(tk)),
        }
    }

    #[inline(always)]
    fn at(&self, s1: usize, s2: usize, s3: usize, s4: usize) -> f64 {
        match self {
            Weight::Product {
                t,
                coulomb,
                exchange,
            } => {
                let mut w = 0.0f64;
                if *coulomb {
                    w = t[(s1, s2)] * t[(s3, s4)];
                }
                if *exchange {
                    w = w
                        .max(t[(s1, s3)] * t[(s2, s4)])
                        .max(t[(s1, s4)] * t[(s2, s3)]);
                }
                w
            }
            Weight::Linear { tj, tk } => tj[(s1, s2)]
                .max(tj[(s3, s4)])
                .max(tk[(s1, s3)])
                .max(tk[(s1, s4)])
                .max(tk[(s2, s3)])
                .max(tk[(s2, s4)]),
        }
    }
}

/// The screened canonical shell quartets `(s1 s2|s3 s4)`, `s1 ≥ s2`,
/// `s3 ≥ s4`, `(s3, s4) ≤ (s1, s2)`, of one derivative contraction: a
/// quartet is kept unless `Q12·Q34·w < cut` ([`Weight`]).
///
/// The work list is the canonical shell pairs that can be in a kept quartet
/// (`Q·max Q·max w ≥ cut`), in canonical order; a bra pair's kets are the
/// list's prefix up to it, so the quartets come in the order of the
/// canonical four-fold loop. The bra pairs are split into contiguous groups
/// of about equal candidate count; the groups are a pure function of the
/// list, so a caller that folds per-group partials in group order gets the
/// same bits at any thread count.
pub(crate) struct QuartetWalk<'b> {
    q: &'b Array2<f64>,
    weight: Weight,
    wmax: f64,
    cut: f64,
    pairs: ShellPairSet,
    groups: Vec<std::ops::Range<usize>>,
    /// The `shell-block density bound` and `shell-pair work list` planes,
    /// held for the walk's lifetime.
    _charges: [Reservation; 2],
}

impl<'b> QuartetWalk<'b> {
    /// The walk of `bounds` under `weight`, keeping `Q12·Q34·w ≥ cut`, in at
    /// most `target_groups` groups; its tables are charged under `plane`
    /// (refused by name when the pool cannot hold them).
    pub(crate) fn new(
        bounds: &'b SchwarzBounds,
        weight: Weight,
        cut: f64,
        target_groups: usize,
        plane: &str,
    ) -> Result<Self, FerricError> {
        let bound_charge = pool::reserve_global(
            &format!("{plane} shell-block density bound"),
            weight.bytes(),
        )?;
        let q = &bounds.q;
        let wmax = weight.max();
        let qmax = q.iter().cloned().fold(0.0f64, f64::max);
        // `Q·max Q·max w ≥ cut`, ties kept; nothing when the weight is zero.
        let pairs = if wmax > 0.0 {
            ShellPairSet::build(
                q.view(),
                &PairCut::above(cut, &[qmax, wmax]).with_ties(Ties::Keep),
                Triangle::Lower,
                PairOrder::RowMajor,
            )
        } else {
            ShellPairSet::all(0, Triangle::Lower)
        };
        let list_charge =
            pool::reserve_global(&format!("{plane} shell-pair work list"), pairs.heap_bytes())?;
        let groups = balanced_groups(pairs.len(), target_groups);
        Ok(QuartetWalk {
            q,
            weight,
            wmax,
            cut,
            pairs,
            groups,
            _charges: [bound_charge, list_charge],
        })
    }

    /// Number of work groups.
    pub(crate) fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// Number of shell pairs on the work list.
    pub(crate) fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    /// Call `f(s1, s2, s3, s4)` for every kept quartet of group `g`, in walk
    /// order.
    #[inline]
    pub(crate) fn for_each_in_group(
        &self,
        g: usize,
        mut f: impl FnMut(usize, usize, usize, usize),
    ) {
        for i in self.groups[g].clone() {
            let (s1, s2) = self.pairs.get(i);
            let q12 = self.q[(s1, s2)];
            for (s3, s4) in (0..=i).map(|k| self.pairs.get(k)) {
                let qq = q12 * self.q[(s3, s4)];
                if qq * self.wmax < self.cut || qq * self.weight.at(s1, s2, s3, s4) < self.cut {
                    continue;
                }
                f(s1, s2, s3, s4);
            }
        }
    }
}

/// Contiguous ranges of `0..n` with about equal `Σ (i + 1)` (bra `i` has
/// `i + 1` candidate kets), at most `target` of them; a pure function of
/// `(n, target)`.
fn balanced_groups(n: usize, target: usize) -> Vec<std::ops::Range<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let g = target.clamp(1, n) as u128;
    let total = (n as u128) * (n as u128 + 1) / 2;
    let mut out = Vec::with_capacity(g as usize);
    let (mut start, mut acc, mut k) = (0usize, 0u128, 1u128);
    for i in 0..n {
        acc += i as u128 + 1;
        if acc * g >= k * total {
            out.push(start..i + 1);
            start = i + 1;
            while acc * g >= k * total {
                k += 1;
            }
        }
    }
    if start < n {
        out.push(start..n);
    }
    out
}

/// `a · b` with four partial sums (fixed association, so the same bits on
/// every call).
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    let mut tail = 0.0;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// `grad[(atom(k), xyz(k))] += Σ g · ∂_k (quartet)` over the 12 centre
/// coordinates of a first-derivative quartet (`dq`: 12 blocks of
/// `blk.block_sz`, `[dx1, dy1, dz1, …, dz4]`).
#[inline]
pub(crate) fn add_gradient(grad: &mut Array2<f64>, g: &[f64], dq: &[f64], blk: &QuartetBlock) {
    let bs = blk.block_sz;
    for (k, block) in dq.chunks_exact(bs).take(12).enumerate() {
        grad[(blk.atoms[k / 3], k % 3)] += dot(g, block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_groups_cover_the_list_in_order() {
        for n in [0usize, 1, 2, 7, 100, 1000] {
            for target in [1usize, 3, 96, 1024] {
                let g = balanced_groups(n, target);
                assert!(g.len() <= target.max(1));
                let mut next = 0;
                for r in &g {
                    assert_eq!(r.start, next);
                    assert!(r.end > r.start);
                    next = r.end;
                }
                assert_eq!(next, n);
            }
        }
    }
}
