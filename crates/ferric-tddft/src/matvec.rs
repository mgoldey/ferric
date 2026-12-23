//! Matrix-free products of the singlet or triplet response matrices on a
//! block of vectors, for the Davidson solvers.
//!
//! With `J(x)_ia = Σ_jb (ia|jb) x_jb`, `K_A(x)_ia = Σ_jb (ij|ab) x_jb`,
//! `K_B(x)_ia = Σ_jb (ib|aj) x_jb` (RI, Coulomb metric), their erf(ωr)/r
//! counterparts `K^ω_A`, `K^ω_B` (RI, erf metric; range-separated hybrids
//! only), and the f_xc block `F` of the run's spin
//! ([`ferric_dft::lr_kernel::SingletOvFxc`]):
//!
//! ```text
//!   A x     = Δ x + c_J J(x) − c_sr K_A(x) − Δc K^ω_A(x) + F x
//!   (A+B) x = Δ x + 2 c_J J(x) − c_sr (K_A + K_B)(x) − Δc (K^ω_A + K^ω_B)(x) + 2 F x
//!   (A−B) x = Δ x − c_sr (K_A − K_B)(x) − Δc (K^ω_A − K^ω_B)(x)
//! ```
//!
//! with `Δ_ia = ε_a − ε_i`, `c_J = 2` (singlet) or `0` (triplet) and
//! `Δc = c_lr − c_sr` (`book/src/19-tddft/04-rsh.md#rsh-split`,
//! `book/src/19-tddft/05-triplets.md#triplets-spin-blocks`) — term for
//! term the dense `A` and `B` of [`crate::tddft`]. `A − B` needs neither J
//! nor F.
//!
//! # The exchange contractions
//!
//! With X in `[j][n][b]` order (`(nocc, nvec·nvir)`), over a group of `X'`
//! consecutive auxiliary functions at once (each contraction one large GEMM,
//! [`ferric_core::linalg::par_gemm`], fixed column blocks):
//!
//! * `K_A`: `T = X_{(jn),b} [B^P_ab]ᵀ_{b,(Pa)}` (K = `nvir`; the group's `B_vv`
//!   rows read in place), reordered to `[(Pj)][(na)]`, then
//!   `out += [B^P_ij]_{i,(Pj)} T` (K = `X'·nocc`).
//! * `K_B`: `M = X_{(nb),j} [B^P_ja]_{j,(Pa)}` (K = `nocc`), reordered to
//!   `[(Pb)][(na)]`, then `out += [B^P_ib]_{i,(Pb)} M` (K = `X'·nvir`).
//!
//! The group size `X'` is fixed ([`exchange_groups`]), the groups are contiguous
//! P ranges and their partials are summed in group order, a budget-sized band
//! at a time ([`fold_exchange_groups`]), so a product depends on neither the
//! rayon thread count, the pool's state, nor any budget that holds one group.
//! Against the former per-P products
//! (`K = nvir` then `nocc`, 32 groups) this regroups the sum over P: the
//! last bits move (`exchange_groups_match_a_compensated_reference`).
//!
//! `B_vv` is read in panels of `a` ([`crate::vv_store`]; one in memory):
//! `K_A` runs the products above once per panel, on that panel's `a`.

use crate::vv_store::{vv_blocks, VvFactor};
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::memory::plan::{SumBlocks, PAIR_SUM_BLOCK};
use ferric_core::memory::{transient_share, Share};
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_dft::lr_kernel::SingletOvFxc;
use ndarray::{Array1, Array2, ArrayView2};

/// The groups of auxiliary functions of the exchange products, and the bytes
/// one group works in (`2·nvec·nocc·nvir + 2·nvec·nvir² + 2·nocc·nvir + nocc²`
/// doubles per function, two of them for `K_A` and `K_B`).
///
/// [`PAIR_SUM_BLOCK`] functions each: it sets where the ordered sum over P is
/// cut, so it is a constant, narrowed (and reported) only when a group does
/// not fit a sixteenth of the numeric budget `budget`.
pub(crate) fn exchange_groups(
    naux: usize,
    (nocc, nvir): (usize, usize),
    nvec: usize,
    budget: Option<usize>,
) -> (usize, usize) {
    let per_p = 2usize
        .saturating_mul(nvec)
        .saturating_mul(nocc * nvir)
        .saturating_add(2usize.saturating_mul(nvec).saturating_mul(nvir * nvir))
        .saturating_add(2 * nocc * nvir + nocc * nocc)
        .saturating_mul(8);
    let cut = SumBlocks::for_site(
        "tddft-exchange-groups",
        naux,
        PAIR_SUM_BLOCK,
        (budget, 16),
        per_p.max(1),
    );
    (cut.block, cut.block.saturating_mul(per_p))
}

/// Form the `ngroups` partials `group(g)` of an exchange product, each working
/// in `group_bytes`, and hand them to `fold` in ascending `g`.
///
/// Whole rounds of the pool run as tiles, each group's GEMMs on its own thread.
/// The groups left over, or all of them when a quarter of `budget` does not
/// hold one per thread, run one at a time with their GEMMs in tiles
/// ([`Exec::full_rounds`]). A group's bits are the same either way: its GEMMs
/// have fixed column blocks ([`ferric_core::linalg::par_gemm`]).
fn fold_exchange_groups(
    ngroups: usize,
    group_bytes: usize,
    budget: Option<usize>,
    group: impl Fn(usize) -> Array2<f64> + Sync + Send,
    mut fold: impl FnMut(Array2<f64>),
) {
    const WHAT: &str = "TDDFT exchange product: group intermediates and partials";
    let exec = Exec::driver();
    let free = WorkerWidth::beside_live(group_bytes, 0, budget);
    let width = free.within(transient_share(free.budget_bytes, Share::Quarter));
    let tiled = exec.full_rounds(ngroups, &width);
    let _charge = width.charge_held(WHAT, tiled.max(1));
    exec.tiles(WHAT, tiled, width, &group, |_, part| fold(part));
    for g in tiled..ngroups {
        fold(group(g));
    }
}

/// The `ov`, `oo` and `vv` RI blocks of one operator, `(naux, n·m)` each, the
/// last on the tensor store ([`crate::vv_store`]).
#[derive(Clone, Copy)]
pub(crate) struct ExchangeTensors<'a> {
    pub(crate) b_ov: &'a Array2<f64>,
    pub(crate) b_oo: &'a Array2<f64>,
    /// `None` when the run reads no exchange over this operator.
    pub(crate) b_vv: Option<&'a VvFactor>,
}

impl<'a> ExchangeTensors<'a> {
    /// `B(P|ab)`, which every exchange `(ij|ab)` reads.
    pub(crate) fn vv(&self) -> Result<&'a VvFactor, FerricError> {
        self.b_vv
            .ok_or_else(|| FerricError::General("TDDFT exchange: B(P|ab) was not built".into()))
    }
}

/// The response operator of one closed-shell reference.
pub(crate) struct ResponseOperator<'a> {
    /// `ε_a − ε_i`, `ia = i·nvir + a`.
    pub(crate) diag: Array1<f64>,
    /// Coulomb-metric tensors (J and the full-range exchange).
    pub(crate) coul: ExchangeTensors<'a>,
    pub(crate) nocc: usize,
    pub(crate) nvir: usize,
    /// Coefficient of `J`: 2 for singlets, 0 for triplets.
    pub(crate) c_j: f64,
    /// Full-range exact-exchange fraction (`c_sr`, or `c_HF` of a global
    /// hybrid).
    pub(crate) c_hf: f64,
    /// Erf-metric tensors and `Δc = c_lr − c_sr` of a range-separated hybrid.
    pub(crate) long_range: Option<(ExchangeTensors<'a>, f64)>,
    /// `None` for an HF reference.
    pub(crate) fxc: Option<SingletOvFxc>,
    /// The PCM response term, scaled by `c_j` like `J` (`None`: vacuum).
    pub(crate) pcm: Option<&'a crate::pcm::PcmKernel>,
    /// The caller's memory budget (`None`: the run's, see
    /// `ferric_core::memory::numeric_budget`).
    pub(crate) budget: Option<usize>,
}

/// Which exchange contractions to form.
#[derive(Clone, Copy)]
struct Want {
    a: bool,
    b: bool,
}

/// `K_A` partial of the auxiliary functions `p0..p1` on one panel of `a`
/// (module docs): `b_vv` is `(naux, na·nvir)`, the result `(nocc, nvec·na)`.
/// The products run on [`vv_blocks`] of `a`, so they do not follow the panel.
fn exchange_a_group(
    (b_oo, b_vv): (&Array2<f64>, ArrayView2<'_, f64>),
    (p0, p1): (usize, usize),
    xj: &Array2<f64>,
    nvec: usize,
) -> Array2<f64> {
    use ferric_core::linalg::par_gemm;
    let (o, v, k) = (xj.nrows(), xj.ncols() / nvec, p1 - p0);
    let na_panel = b_vv.ncols() / v;
    let xr = xj
        .view()
        .into_shape_with_order((o * nvec, v))
        .expect("standard layout");
    let mut boo = Array2::<f64>::zeros((o, k * o)); // [i][(P j)]
    for dp in 0..k {
        let row = b_oo.row(p0 + dp);
        for i in 0..o {
            for j in 0..o {
                boo[(i, dp * o + j)] = row[i * o + j];
            }
        }
    }
    let mut out = Array2::<f64>::zeros((o, nvec * na_panel));
    for (a0, a1) in vv_blocks(na_panel) {
        let na = a1 - a0;
        // The block's B_vv rows as [(P a)][b].
        let bvv = Array2::from_shape_vec(
            (k * na, v),
            b_vv.slice(ndarray::s![p0..p1, a0 * v..a1 * v])
                .iter()
                .copied()
                .collect(),
        )
        .expect("k rows of na·v");
        let mut tt = Array2::<f64>::zeros((o * nvec, k * na)); // [(j n)][(P a)]
        par_gemm(1.0, &xr, &bvv.t(), 0.0, &mut tt);
        drop(bvv);
        let mut tr = Array2::<f64>::zeros((k * o, nvec * na)); // [(P j)][(n a)]
        for dp in 0..k {
            for j in 0..o {
                for nn in 0..nvec {
                    tr.slice_mut(ndarray::s![dp * o + j, nn * na..(nn + 1) * na])
                        .assign(&tt.slice(ndarray::s![j * nvec + nn, dp * na..(dp + 1) * na]));
                }
            }
        }
        drop(tt);
        let mut part = Array2::<f64>::zeros((o, nvec * na));
        par_gemm(1.0, &boo.view(), &tr.view(), 0.0, &mut part);
        for nn in 0..nvec {
            out.slice_mut(ndarray::s![.., nn * na_panel + a0..nn * na_panel + a1])
                .assign(&part.slice(ndarray::s![.., nn * na..(nn + 1) * na]));
        }
    }
    out
}

/// `K_B` partial of the auxiliary functions `p0..p1` (module docs).
fn exchange_b_group(
    b_ov: &Array2<f64>,
    (p0, p1): (usize, usize),
    xj: &Array2<f64>,
    nvec: usize,
) -> Array2<f64> {
    use ferric_core::linalg::par_gemm;
    let (o, v, k) = (xj.nrows(), xj.ncols() / nvec, p1 - p0);
    // [j][(P a)] and [i][(P b)]: the same reorder of the group's B_ov rows.
    let mut bja = Array2::<f64>::zeros((o, k * v));
    for dp in 0..k {
        let row = b_ov.row(p0 + dp);
        for j in 0..o {
            bja.slice_mut(ndarray::s![j, dp * v..(dp + 1) * v])
                .assign(&row.slice(ndarray::s![j * v..(j + 1) * v]));
        }
    }
    // M[(n b)][(P a)] = Σ_j X_n[j, b] B^P[j, a].
    let mut m = Array2::<f64>::zeros((nvec * v, k * v));
    par_gemm(1.0, &xj.t(), &bja.view(), 0.0, &mut m);
    let mut mr = Array2::<f64>::zeros((k * v, nvec * v)); // [(P b)][(n a)]
    for dp in 0..k {
        for b in 0..v {
            for nn in 0..nvec {
                mr.slice_mut(ndarray::s![dp * v + b, nn * v..(nn + 1) * v])
                    .assign(&m.slice(ndarray::s![nn * v + b, dp * v..(dp + 1) * v]));
            }
        }
    }
    drop(m);
    let mut out = Array2::<f64>::zeros((o, nvec * v));
    par_gemm(1.0, &bja.view(), &mr.view(), 0.0, &mut out);
    out
}

impl ResponseOperator<'_> {
    fn delta(&self, x: &Array2<f64>) -> Array2<f64> {
        let mut y = x.clone();
        for (mut row, &d) in y.rows_mut().into_iter().zip(&self.diag) {
            row *= d;
        }
        y
    }

    fn coulomb(&self, x: &Array2<f64>) -> Array2<f64> {
        let w = self.coul.b_ov.dot(x);
        self.coul.b_ov.t().dot(&w)
    }

    /// `(K_A x, K_B x)` over the operator of `t`; a contraction not wanted
    /// comes back as zeros.
    fn exchange(
        &self,
        t: ExchangeTensors<'_>,
        x: &Array2<f64>,
        want: Want,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let nvec = x.ncols();
        let naux = t.b_ov.nrows();
        let width = nvec * nvir;
        let xj = Array2::from_shape_fn((nocc, width), |(j, nb)| {
            x[(j * nvir + nb % nvir, nb / nvir)]
        });
        let (rows, group_bytes) = exchange_groups(naux, (nocc, nvir), nvec, self.budget);
        let ngroups = naux.div_ceil(rows).max(1);
        let group = |g: usize| (g * rows, ((g + 1) * rows).min(naux));
        let (b_ov, b_oo) = (t.b_ov, t.b_oo);
        let mut ka = Array2::<f64>::zeros((nocc, width));
        if want.a {
            t.vv()?.for_each_panel(|a0, b_vv| {
                let na = b_vv.ncols() / nvir;
                let mut part = Array2::<f64>::zeros((nocc, nvec * na));
                fold_exchange_groups(
                    ngroups,
                    group_bytes,
                    self.budget,
                    |g| exchange_a_group((b_oo, b_vv), group(g), &xj, nvec),
                    |o| part += &o,
                );
                for nn in 0..nvec {
                    ka.slice_mut(ndarray::s![.., nn * nvir + a0..nn * nvir + a0 + na])
                        .assign(&part.slice(ndarray::s![.., nn * na..(nn + 1) * na]));
                }
                Ok(())
            })?;
        }
        let mut kb = Array2::<f64>::zeros((nocc, width));
        if want.b {
            fold_exchange_groups(
                ngroups,
                group_bytes,
                self.budget,
                |g| exchange_b_group(b_ov, group(g), &xj, nvec),
                |o| kb += &o,
            );
        }
        Ok((self.unpack_inb(&ka, nvec), self.unpack_inb(&kb, nvec)))
    }

    /// `[i][n][a]` (`(nocc, nvec·nvir)`) to `(nocc·nvir, nvec)`.
    fn unpack_inb(&self, m: &Array2<f64>, nvec: usize) -> Array2<f64> {
        let nvir = self.nvir;
        Array2::from_shape_fn((self.nocc * nvir, nvec), |(ia, n)| {
            m[(ia / nvir, n * nvir + ia % nvir)]
        })
    }

    /// The former per-P products, P in order: the reference the grouped
    /// products are checked against.
    #[cfg(test)]
    fn exchange_reference(
        &self,
        t: ExchangeTensors<'_>,
        x: &Array2<f64>,
    ) -> (Array2<f64>, Array2<f64>) {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let nvec = x.ncols();
        let width = nvec * nvir;
        let xj = Array2::from_shape_fn((nocc, width), |(j, nb)| {
            x[(j * nvir + nb % nvir, nb / nvir)]
        });
        let mut ka = Array2::<f64>::zeros((nocc, width));
        let mut kb = Array2::<f64>::zeros((nocc, width));
        let b_vv = t.vv().unwrap().to_dense();
        for p in 0..t.b_ov.nrows() {
            let xr = xj
                .view()
                .into_shape_with_order((nocc * nvec, nvir))
                .unwrap();
            let bvv = b_vv.row(p).into_shape_with_order((nvir, nvir)).unwrap();
            let boo = t.b_oo.row(p).into_shape_with_order((nocc, nocc)).unwrap();
            let tt = xr
                .dot(&bvv.t())
                .into_shape_with_order((nocc, nvec * nvir))
                .unwrap();
            ndarray::linalg::general_mat_mul(1.0, &boo, &tt, 1.0, &mut ka);
            let bp = t.b_ov.row(p).into_shape_with_order((nocc, nvir)).unwrap();
            let m = xj.t().dot(&bp);
            let mp = Array2::from_shape_fn((nvir, nvec * nvir), |(b, na)| {
                m[((na / nvir) * nvir + b, na % nvir)]
            });
            ndarray::linalg::general_mat_mul(1.0, &bp, &mp, 1.0, &mut kb);
        }
        (self.unpack_inb(&ka, nvec), self.unpack_inb(&kb, nvec))
    }

    fn fxc(&self, x: &Array2<f64>) -> Option<Array2<f64>> {
        self.fxc.as_ref().map(|f| f.apply(x))
    }

    /// `A x`.
    pub(crate) fn apply_a(
        &self,
        x: &Array2<f64>,
        acc: &mut PhaseAccumulator,
    ) -> Result<Array2<f64>, FerricError> {
        let mut y = self.delta(x);
        if self.c_j != 0.0 {
            y.scaled_add(
                self.c_j,
                &acc.time("product: RI Coulomb", || self.coulomb(x)),
            );
            if let Some(p) = self.pcm {
                y.scaled_add(self.c_j, &acc.time("product: PCM", || p.apply(x)));
            }
        }
        let want = Want { a: true, b: false };
        if self.c_hf != 0.0 {
            let (ka, _) = acc.time("product: RI exchange", || self.exchange(self.coul, x, want))?;
            y.scaled_add(-self.c_hf, &ka);
        }
        if let Some((t, dc)) = self.long_range {
            let (ka, _) = acc.time("product: RI erf exchange", || self.exchange(t, x, want))?;
            y.scaled_add(-dc, &ka);
        }
        if let Some(f) = acc.time("product: f_xc", || self.fxc(x)) {
            y += &f;
        }
        Ok(y)
    }

    /// `((A+B) x, (A−B) x)`.
    pub(crate) fn apply_pm(
        &self,
        x: &Array2<f64>,
        acc: &mut PhaseAccumulator,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        let d = self.delta(x);
        let mut p = d.clone();
        let mut m = d;
        if self.c_j != 0.0 {
            p.scaled_add(
                2.0 * self.c_j,
                &acc.time("product: RI Coulomb", || self.coulomb(x)),
            );
            if let Some(pk) = self.pcm {
                p.scaled_add(2.0 * self.c_j, &acc.time("product: PCM", || pk.apply(x)));
            }
        }
        let want = Want { a: true, b: true };
        if self.c_hf != 0.0 {
            let (ka, kb) =
                acc.time("product: RI exchange", || self.exchange(self.coul, x, want))?;
            p.scaled_add(-self.c_hf, &(&ka + &kb));
            m.scaled_add(-self.c_hf, &(&ka - &kb));
        }
        if let Some((t, dc)) = self.long_range {
            let (ka, kb) = acc.time("product: RI erf exchange", || self.exchange(t, x, want))?;
            p.scaled_add(-dc, &(&ka + &kb));
            m.scaled_add(-dc, &(&ka - &kb));
        }
        if let Some(f) = acc.time("product: f_xc", || self.fxc(x)) {
            p.scaled_add(2.0, &f);
        }
        Ok((p, m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An operator with the exchange terms alone.
    fn bare_exchange<'a>(
        b_ov: &'a Array2<f64>,
        b_oo: &'a Array2<f64>,
        b_vv: &'a VvFactor,
        (nocc, nvir): (usize, usize),
    ) -> ResponseOperator<'a> {
        ResponseOperator {
            diag: Array1::zeros(nocc * nvir),
            coul: ExchangeTensors {
                b_ov,
                b_oo,
                b_vv: Some(b_vv),
            },
            nocc,
            nvir,
            c_j: 2.0,
            c_hf: 1.0,
            long_range: None,
            fxc: None,
            pcm: None,
            budget: None,
        }
    }

    /// The groups of an exchange product run as tiles in whole rounds of the
    /// pool and one at a time after them, are folded in order, and give the
    /// same bits on 1, 2 and 6 threads: 14 groups are 14 + 0, 14 + 0 and
    /// 12 + 2. FAILS if a group's bits depend on where its GEMMs run, or if the
    /// left-over groups are dropped or folded first.
    #[test]
    fn exchange_groups_fill_the_pool_and_keep_order_and_bits() {
        use ferric_core::exec::{in_pool, on_driver};
        let (ngroups, nocc, nvir, nvec) = (14, 5, 13, 3);
        let naux = ngroups * PAIR_SUM_BLOCK;
        let f = |r: usize, c: usize| ((r * 31 + c * 17 + 3) as f64).sin();
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |(r, c)| f(r, c));
        let b_oo = Array2::from_shape_fn((naux, nocc * nocc), |(r, c)| f(r, c + 5));
        let b_vv = Array2::from_shape_fn((naux, nvir * nvir), |(r, c)| f(r, c + 9));
        let x = Array2::from_shape_fn((nocc * nvir, nvec), |(r, c)| f(c, r));
        let mut first: Option<Vec<u64>> = None;
        for (threads, tiled) in [(1, 14), (2, 14), (6, 12)] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (seen, (ka, kb)) = in_pool(&pool, || {
                let mut seen = Vec::new();
                fold_exchange_groups(
                    ngroups,
                    64,
                    None,
                    |g| Array2::from_elem((1, 1), (2 * g + usize::from(on_driver())) as f64),
                    |p| seen.push(p[(0, 0)] as usize),
                );
                let vv = VvFactor::whole(b_vv.clone(), nvir, "test vv").unwrap();
                let op = bare_exchange(&b_ov, &b_oo, &vv, (nocc, nvir));
                let want = Want { a: true, b: true };
                (seen, op.exchange(op.coul, &x, want).unwrap())
            });
            let want: Vec<usize> = (0..ngroups)
                .map(|g| 2 * g + usize::from(g >= tiled))
                .collect();
            assert_eq!(seen, want, "{threads} threads");
            let bits: Vec<u64> = ka.iter().chain(&kb).map(|v| v.to_bits()).collect();
            assert!(ka.iter().any(|v| v.abs() > 1e-3));
            assert_eq!(
                first.get_or_insert_with(|| bits.clone()),
                &bits,
                "{threads} threads"
            );
        }
    }

    /// Catches: a group width that follows the budget (it was every function
    /// that fitted a sixteenth of it, read again at each product and never the
    /// caller's), so that two budgets sum over P in different groups; and a
    /// caller's budget that does not reach the width.
    #[test]
    fn exchange_products_have_the_same_bits_at_every_budget_that_holds_a_group() {
        let (naux, nocc, nvir, nvec) = (150, 5, 13, 3);
        let wave = |a: usize, b: usize| ((a * 7919 + b * 104_729) as f64 * 0.37).sin();
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |(p, q)| wave(p, q));
        let b_oo = Array2::from_shape_fn((naux, nocc * nocc), |(p, q)| wave(p + 1, q));
        let b_vv = Array2::from_shape_fn((naux, nvir * nvir), |(p, q)| wave(p + 2, q));
        let x = Array2::from_shape_fn((nocc * nvir, nvec), |(p, q)| wave(q, p));
        let (_, bytes) = exchange_groups(naux, (nocc, nvir), nvec, Some(1 << 40));
        let per_p = bytes / PAIR_SUM_BLOCK;
        // Budgets at which the old width was 40, 90 and every function.
        let budget = |p: usize| Some(16 * per_p * p);
        let budgets = [budget(40), budget(90), budget(naux)];
        let vv = VvFactor::whole(b_vv, nvir, "test vv").unwrap();
        let mut op = bare_exchange(&b_ov, &b_oo, &vv, (nocc, nvir));
        let want = Want { a: true, b: true };
        let mut run = |b: Option<usize>| {
            op.budget = b;
            let (ka, kb) = op.exchange(op.coul, &x, want).unwrap();
            (exchange_groups(naux, (nocc, nvir), nvec, b).0, ka, kb)
        };
        let first = run(budgets[0]);
        assert_eq!(first.0, PAIR_SUM_BLOCK);
        assert!(naux.div_ceil(first.0) >= 2, "vacuous: one group");
        for b in &budgets[1..] {
            assert_eq!(run(*b), first, "{b:?}");
        }
        // The grouping does move bits, and the caller's budget is seen: too
        // small for one group, it narrows.
        let narrow = run(budget(7));
        assert_eq!(narrow.0, 7);
        assert_ne!((&narrow.1, &narrow.2), (&first.1, &first.2), "vacuous sums");
    }

    /// `K_A` of the matrix-free product and `(ij|ab)` of the dense A have the
    /// same bits whether `B(P|ab)` is read whole or in panels of one or two
    /// blocks of virtuals. The counts leave a short last block, and GEMM edges
    /// where a product over a whole panel would have none.
    #[test]
    fn exchange_has_the_same_bits_in_panels_of_any_number_of_blocks() {
        let (naux, nocc, nvir, nvec) = (70, 3, 37, 2);
        let wave = |a: usize, b: usize| ((a * 7919 + b * 104_729) as f64 * 0.37).sin();
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |(p, q)| wave(p, q));
        let b_oo = Array2::from_shape_fn((naux, nocc * nocc), |(p, q)| wave(p + 1, q));
        let b_vv = Array2::from_shape_fn((naux, nvir * nvir), |(p, q)| wave(p + 2, q));
        let x = Array2::from_shape_fn((nocc * nvir, nvec), |(p, q)| wave(q, p));
        let run = |rows: usize| {
            let vv = VvFactor::cut(&b_vv, nvir, rows);
            let op = bare_exchange(&b_ov, &b_oo, &vv, (nocc, nvir));
            let (ka, _) = op
                .exchange(op.coul, &x, Want { a: true, b: false })
                .unwrap();
            let mut a = Array2::zeros((nocc * nvir, nocc * nvir));
            crate::tddft::subtract_exchange_a(&mut a, op.coul, nocc, nvir, 0.3).unwrap();
            let bits = |m: &Array2<f64>| m.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (bits(&ka), bits(&a))
        };
        let whole = run(nvir);
        for blocks in [1, 2] {
            let rows = blocks * ferric_mp2::mo_factors::ROW_GRID;
            assert!(run(rows) == whole, "panels of {rows}");
        }
    }

    /// The grouped exchange products (one GEMM per contraction per group of
    /// auxiliary functions) are within the a-priori rounding bound of a
    /// compensated reference sum, element by element (as are the former
    /// per-P products, for comparison), and the same bits at 1 and 4 threads.
    #[test]
    fn exchange_groups_match_a_compensated_reference() {
        use ferric_core::linalg::{compensated_sum_with_abs, contraction_tolerance};
        let (naux, nocc, nvir, nvec) = (37, 5, 13, 3);
        let mut s = 9u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |_| next());
        let b_oo = Array2::from_shape_fn((naux, nocc * nocc), |_| next());
        let b_vv = Array2::from_shape_fn((naux, nvir * nvir), |_| next());
        let x = Array2::from_shape_fn((nocc * nvir, nvec), |_| next());
        let want = Want { a: true, b: true };
        // `B_vv` in memory whole (`None`), or cut into panels of `rows`
        // virtuals. Built inside the pool: it is not `Sync`.
        let factor = |rows: Option<usize>| match rows {
            Some(rows) => VvFactor::cut(&b_vv, nvir, rows),
            None => VvFactor::whole(b_vv.clone(), nvir, "test vv").unwrap(),
        };
        let run = |rows: Option<usize>, threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            ferric_core::exec::in_pool(&pool, || {
                let vv = factor(rows);
                let op = bare_exchange(&b_ov, &b_oo, &vv, (nocc, nvir));
                op.exchange(op.coul, &x, want).unwrap()
            })
        };
        let ((ka1, kb1), (ka4, kb4)) = (run(None, 1), run(None, 4));
        let ((kac, kbc), (kac4, _)) = (run(Some(5), 1), run(Some(5), 4));
        let bits = |a: &Array2<f64>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&ka1), bits(&ka4));
        assert_eq!(bits(&kb1), bits(&kb4));
        assert_eq!(bits(&kac), bits(&kac4));
        assert_eq!(bits(&kb1), bits(&kbc));
        let vv = factor(None);
        let op = bare_exchange(&b_ov, &b_oo, &vv, (nocc, nvir));
        let (ra, rb) = op.exchange_reference(op.coul, &x);
        let (o, v) = (nocc, nvir);
        let n_terms = naux * o * v;
        let mut worst = 0.0_f64;
        for k in 0..nvec {
            for i in 0..o {
                for a in 0..v {
                    let ia = i * v + a;
                    // K_A[i,a] = Σ_P Σ_jb B_oo[P,i,j] B_vv[P,a,b] X[jb].
                    let ka_ref = compensated_sum_with_abs((0..naux).flat_map(|p| {
                        let (b_oo, b_vv, x) = (&b_oo, &b_vv, &x);
                        (0..o * v).map(move |jb| {
                            let (j, b) = (jb / v, jb % v);
                            b_oo[(p, i * o + j)] * b_vv[(p, a * v + b)] * x[(jb, k)]
                        })
                    }));
                    // K_B[i,a] = Σ_P Σ_jb B_ov[P,i,b] B_ov[P,j,a] X[jb].
                    let kb_ref = compensated_sum_with_abs((0..naux).flat_map(|p| {
                        let (b_ov, x) = (&b_ov, &x);
                        (0..o * v).map(move |jb| {
                            let (j, b) = (jb / v, jb % v);
                            b_ov[(p, i * v + b)] * b_ov[(p, j * v + a)] * x[(jb, k)]
                        })
                    }));
                    for (got, old, (exact, abs), what) in [
                        (ka1[(ia, k)], ra[(ia, k)], ka_ref, "K_A"),
                        (kac[(ia, k)], ra[(ia, k)], ka_ref, "K_A in panels"),
                        (kb1[(ia, k)], rb[(ia, k)], kb_ref, "K_B"),
                    ] {
                        let tol = contraction_tolerance(n_terms, 3, abs);
                        let err = (got - exact).abs();
                        assert!(err <= tol, "{what} ({ia},{k}): {err:e} > {tol:e}");
                        assert!((old - exact).abs() <= tol, "{what} per-P ({ia},{k})");
                        worst = worst.max(err / tol);
                    }
                }
            }
        }
        assert!(worst > 0.0, "vacuous: every element exact");
    }
}
