//! The RI factors of the matrix-free BSE kernel and their products with a block
//! of `(ia)` vectors.
//!
//! The factors are the dressed tensor `b_full` itself, one `(p, q)` square per
//! row, read a chunk at a time where it lives: in memory, or in a
//! [`PanelStore`] on scratch disk when it does not fit beside the Davidson
//! subspace ([`factor_tier`]). Every chunk is copied into the same contiguous
//! blocks on both tiers, so the tier moves no bit.

use ferric_core::memory::pool::try_reserve_global;
use ferric_core::FerricError;
use ferric_tensors::store::{
    decide_all, storage_policy, stream_panels, PanelStore, Residency, StoreWant, Tier,
};
use ndarray::{s, Array1, Array2, Array3, ArrayView2, Axis};

const WHAT: &str = "the BSE factors b_full [q][p][p']";

/// Where the factors are.
pub(crate) enum FactorSource<'a> {
    /// The bare factors and, unless they are rotated to the modes, the modes.
    Memory {
        /// `(naux, n_act, n_act)`.
        b: &'a Array3<f64>,
        /// `(m_modes, n_act, n_act)`.
        m: Option<&'a Array3<f64>>,
    },
    /// The same rows, bare factors first, from [`spill`].
    Disk(&'a PanelStore),
}

/// The store's declaration.
fn want((nq, nmo): (usize, usize), panel: usize) -> StoreWant {
    StoreWant::new(WHAT, nq, nmo.saturating_mul(nmo), panel)
}

/// Fewest bytes `nq` factors of `nmo × nmo` hold in memory: two rows of a disk
/// tensor (one in use, one read ahead).
pub(crate) fn least_factor_bytes(nq: usize, nmo: usize) -> usize {
    want((nq, nmo), 1).charged_elems(Tier::Disk) * 8
}

/// Bytes a solve holds beside the factors.
#[derive(Clone, Copy)]
pub(crate) struct Beside {
    /// The Davidson subspace.
    pub(crate) space: usize,
    /// The work arrays of one product.
    pub(crate) work: usize,
}

/// Where `nq` factors of `nmo × nmo`, `held` bytes of them charged to the pool
/// already, live beside `beside` in `budget`, read `panel` at a time:
/// `[memory] storage` decides as everywhere ([`decide_all`]). When they fit
/// only without the work arrays, they fit; counted bytes
/// ([`ferric_core::memory::pool::MemoryPool::count`]) keep them out of memory,
/// not off the disk; when nothing fits they stay in
/// memory, and the subspace's own charge refuses the run or lets it go.
///
/// # Errors
///
/// A malformed storage policy in the environment.
pub(crate) fn factor_tier(
    label: &str,
    (shape, panel): ((usize, usize), usize),
    held: usize,
    beside: Beside,
    budget: Option<usize>,
) -> Result<Tier, FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan};
    use ferric_core::memory::pool::{global_available_bytes, global_reservable_bytes};
    storage_policy()?;
    let budget = ferric_core::memory::resolve_budget_bytes(budget);
    let room =
        |free: Option<usize>| budget.min(free.map_or(usize::MAX, |a| a.saturating_add(held)));
    let decide = |room: usize, work: usize| {
        let mut plan = MemoryPlan::with_budget_bytes(room, label);
        plan.reserve("Davidson subspace", beside.space / 8, Lifetime::Resident);
        plan.reserve("one product", work / 8, Lifetime::Transient);
        decide_all(&mut plan, &[want(shape, panel)]).map(|r| r[0].tier)
    };
    let free = room(global_available_bytes());
    Ok(decide(free, beside.work)
        .or_else(|_| decide(free, 0))
        .or_else(|_| decide(room(global_reservable_bytes()), 0))
        .unwrap_or(Tier::Memory))
}

/// `b` and then `m` on scratch disk, to be read `panel` rows at a time.
///
/// # Errors
///
/// The write to the scratch disk failed.
pub(crate) fn spill(
    b: &Array3<f64>,
    m: Option<&Array3<f64>>,
    panel: usize,
) -> Result<PanelStore, FerricError> {
    let nmo = b.shape()[1];
    let nq = b.shape()[0] + m.map_or(0, |m| m.shape()[0]);
    let r = Residency {
        tier: Tier::Disk,
        panel_rows: panel,
    };
    let mut store = PanelStore::new(nq, nmo * nmo, WHAT, &r)?;
    let mut at = 0;
    for t in std::iter::once(b).chain(m) {
        let rows = t.as_slice().expect("a dressed tensor is contiguous");
        for part in rows.chunks((panel.max(1) * nmo * nmo).max(1)) {
            store.write_rows(at, part)?;
            at += part.len() / (nmo * nmo);
        }
    }
    store.finish_writes()?;
    Ok(store)
}

/// One chunk of factors.
#[derive(Clone, Copy)]
enum Chunk<'c> {
    /// All of the factors: the bare ones and the modes.
    Memory(&'c Array3<f64>, Option<&'c Array3<f64>>),
    /// The first factor, the MO count, and the rows read.
    Read(usize, usize, &'c [f64]),
}

impl<'c> Chunk<'c> {
    /// Factor `q` over the active MOs.
    fn factor(self, q: usize) -> ArrayView2<'c, f64> {
        match self {
            Chunk::Memory(b, m) => match (q.checked_sub(b.shape()[0]), m) {
                (Some(k), Some(m)) => m.index_axis(Axis(0), k),
                _ => b.index_axis(Axis(0), q),
            },
            Chunk::Read(q0, n, rows) => {
                let k = q - q0;
                ArrayView2::from_shape((n, n), &rows[k * n * n..(k + 1) * n * n])
                    .expect("a factor is n*n contiguous f64")
            }
        }
    }
}

/// The RI factors of the BSE kernel. Row `Q` is one factor over the active MOs,
/// occupied first: the first `naux` are the bare Coulomb RI factors (weight 1,
/// the `v` of `W = v + Σ_α w_α M^α M^α`), the rest the PDEP modes (weight
/// `w_α = 1/λ_α(0) − 1`). At full rank the bare factors are rotated to the modes
/// ([`crate::mo_b::MoB::rotate_to`]) and the two sums are one: `naux` factors of
/// weight `1 + w_α` in the screened exchange.
pub(crate) struct BseFactors<'a> {
    pub(crate) nocc: usize,
    pub(crate) nvir: usize,
    /// Number of bare RI factors (the Coulomb term uses only these).
    pub(crate) naux: usize,
    src: FactorSource<'a>,
    /// Weight of each factor in the screened exchange (`1` for the bare ones).
    pub(crate) w: Vec<f64>,
    /// The caller's memory budget (`None`: the run's, see
    /// `ferric_core::memory::numeric_budget`).
    pub(crate) budget: Option<usize>,
}

impl<'a> BseFactors<'a> {
    /// From `naux` bare factors and as many modes as `src` holds beside them;
    /// none when the factors are rotated to the modes of weights `w_red`.
    pub(crate) fn new(
        src: FactorSource<'a>,
        (naux, nocc, nvir): (usize, usize, usize),
        w_red: &[f64],
        budget: Option<usize>,
    ) -> Self {
        let nq = match &src {
            FactorSource::Memory { b, m } => b.shape()[0] + m.map_or(0, |m| m.shape()[0]),
            FactorSource::Disk(store) => store.rows(),
        };
        let w = if nq > naux {
            [vec![1.0; naux], w_red.to_vec()].concat()
        } else {
            w_red.iter().map(|w| 1.0 + w).collect()
        };
        assert_eq!(w.len(), nq, "BSE factors: one weight per factor");
        Self {
            nocc,
            nvir,
            naux,
            src,
            w,
            budget,
        }
    }

    /// `f(q0, q1, chunk)` for the factors in chunks of `qc`, in order;
    /// the chunk holds the `(p, p')` square of each `q` in `q0..q1`.
    fn for_chunks(
        &self,
        qc: usize,
        mut f: impl FnMut(usize, usize, Chunk<'_>),
    ) -> Result<(), FerricError> {
        let nq = self.w.len();
        let chunks: Vec<(usize, usize)> = (0..nq)
            .step_by(qc.max(1))
            .map(|q0| (q0, (q0 + qc.max(1)).min(nq)))
            .collect();
        match &self.src {
            FactorSource::Memory { b, m } => {
                for &(q0, q1) in &chunks {
                    f(q0, q1, Chunk::Memory(b, *m));
                }
                Ok(())
            }
            FactorSource::Disk(store) => {
                stream_panels(vec![store.read_lane(&chunks)?], true, |k, rows, _| {
                    let (q0, q1) = chunks[k];
                    f(q0, q1, Chunk::Read(q0, self.nocc + self.nvir, rows[0]));
                    Ok(())
                })
            }
        }
    }

    /// `A`'s diagonal: `Δ_ia + 2 Σ_P (L^P_ia)² − Σ_Q w_Q L^Q_ii L^Q_aa`.
    pub(crate) fn diagonal(&self, delta: &Array1<f64>) -> Result<Array1<f64>, FerricError> {
        let (o, v) = (self.nocc, self.nvir);
        let mut d = delta.clone();
        self.for_chunks(self.factor_chunk(1), |q0, q1, chunk| {
            for q in q0..q1 {
                let l = chunk.factor(q);
                for i in 0..o {
                    for a in 0..v {
                        let mut t = -self.w[q] * l[(i, i)] * l[(o + a, o + a)];
                        if q < self.naux {
                            t += 2.0 * l[(i, o + a)] * l[(i, o + a)];
                        }
                        d[i * v + a] += t;
                    }
                }
            }
        })?;
        Ok(d)
    }

    /// `(C X, S_A X, S_B X)` for a block of `(ia)` vectors `x` `(n, nvec)`:
    /// the Coulomb term `C x = Σ_P L^P_ia (L^P·x)`, and the screened
    /// exchanges `S_A = Σ_Q w_Q L^Q_oo X L^Q_vv` (the `(ab|W|ij)` of `A`) and
    /// `S_B = Σ_Q w_Q L^Q_ov Xᵀ L^Q_ov` (the `(ib|W|aj)` of `B`, `None`
    /// unless `with_b`). Each is `(n, nvec)`.
    ///
    /// Batched over the factors and the whole block of vectors, so every
    /// contraction is a large GEMM ([`ferric_core::linalg::par_gemm`]: fixed
    /// column blocks, so the bits do not depend on the thread count). Per chunk
    /// of `qc` factors:
    ///
    /// * Coulomb: `G = L_ov X` `(qc, nvec)`, `C += L_ovᵀ G`.
    /// * `S_A`: `Y = X_(n,i),a · [L^q_ab]_a,(q,b)`
    ///   (K = `v`), then `S_A += [w_q L^q_ij]_i,(q,j) · Y_(q,j),(n,b)` (K = `qc·o`).
    /// * `S_B`: `T = [L^q_ia]_(q,i),a · Xᵀ_a,(n,j)` (K = `v`), then
    ///   `S_B += [w_q T]_(n,i),(q,j) · [L^q_jb]_(q,j),b` (K = `qc·o`).
    ///
    /// The factors are read once, in fixed chunks in order
    /// ([`Self::factor_chunk`]), the same at every budget that holds one chunk
    /// and on every tier. Cost: the same FLOPs as the per-factor products,
    /// `≈ 2·nq·nvec·o·v·(o + v)` for `S_A` and `4·nq·nvec·o²·v` for `S_B`; memory
    /// [`Self::work_bytes`], charged to the pool while it is held when the pool
    /// has room.
    ///
    /// # Errors
    ///
    /// The read from scratch disk failed.
    pub(crate) fn products_block(
        &self,
        x: &Array2<f64>,
        with_b: bool,
    ) -> Result<Products, FerricError> {
        use ferric_core::linalg::{par_gemm, par_gemm_into};
        let (o, v) = (self.nocc, self.nvir);
        let (n, nvec) = x.dim();
        assert_eq!(n, o * v, "BSE products: x is (nocc*nvir, nvec)");
        let _work = try_reserve_global("BSE products of one block", self.work_bytes(nvec));
        let mut c = Array2::<f64>::zeros((n, nvec));
        // The block as X_(n,i),a and Xᵀ_a,(n,j).
        let mut xs = Array2::<f64>::zeros((nvec * o, v));
        let mut xt = Array2::<f64>::zeros((v, nvec * o));
        for k in 0..nvec {
            for i in 0..o {
                for a in 0..v {
                    let val = x[(i * v + a, k)];
                    xs[(k * o + i, a)] = val;
                    xt[(a, k * o + i)] = val;
                }
            }
        }
        let mut sa = Array2::<f64>::zeros((o, nvec * v)); // [i, (n,b)]
        let mut sb = Array2::<f64>::zeros((nvec * o, v)); // [(n,i), b]
        self.for_chunks(self.factor_chunk(nvec), |q0, q1, chunk| {
            let k = q1 - q0;
            let mut lov = Array2::<f64>::zeros((k * o, v)); // [(q,i), a]
            let mut lvv = Array2::<f64>::zeros((v, k * v)); // [a, (q,b)]
            let mut loo = Array2::<f64>::zeros((o, k * o)); // [i, (q,j)], weighted
            for (dq, q) in (q0..q1).enumerate() {
                let l = chunk.factor(q);
                lov.slice_mut(s![dq * o..(dq + 1) * o, ..])
                    .assign(&l.slice(s![..o, o..]));
                lvv.slice_mut(s![.., dq * v..(dq + 1) * v])
                    .assign(&l.slice(s![o.., o..]));
                loo.slice_mut(s![.., dq * o..(dq + 1) * o])
                    .assign(&(&l.slice(s![..o, ..o]) * self.w[q]));
            }
            // Coulomb: the bare factors of the chunk.
            let bare = self.naux.min(q1).saturating_sub(q0);
            if bare > 0 {
                let l = lov.slice(s![..bare * o, ..]);
                let l = l
                    .into_shape_with_order((bare, n))
                    .expect("the ov block is contiguous");
                let mut g = Array2::<f64>::zeros((bare, nvec));
                par_gemm(1.0, &l, &x.view(), 0.0, &mut g);
                par_gemm_into(1.0, &l.t(), &g.view(), 1.0, c.view_mut());
            }
            // S_A.
            let mut y = Array2::<f64>::zeros((nvec * o, k * v)); // [(n,j), (q,b)]
            par_gemm(1.0, &xs.view(), &lvv.view(), 0.0, &mut y);
            drop(lvv);
            let mut z = Array2::<f64>::zeros((k * o, nvec * v)); // [(q,j), (n,b)]
            for nn in 0..nvec {
                for j in 0..o {
                    for dq in 0..k {
                        z.slice_mut(s![dq * o + j, nn * v..(nn + 1) * v])
                            .assign(&y.slice(s![nn * o + j, dq * v..(dq + 1) * v]));
                    }
                }
            }
            drop(y);
            par_gemm(1.0, &loo.view(), &z.view(), 1.0, &mut sa);
            drop(z);
            // S_B.
            if with_b {
                let mut t = Array2::<f64>::zeros((k * o, nvec * o)); // [(q,i), (n,j)]
                par_gemm(1.0, &lov.view(), &xt.view(), 0.0, &mut t);
                let mut aw = Array2::<f64>::zeros((nvec * o, k * o)); // [(n,i), (q,j)]
                for dq in 0..k {
                    let wq = self.w[q0 + dq];
                    for i in 0..o {
                        for nn in 0..nvec {
                            for j in 0..o {
                                aw[(nn * o + i, dq * o + j)] = wq * t[(dq * o + i, nn * o + j)];
                            }
                        }
                    }
                }
                drop(t);
                par_gemm(1.0, &aw.view(), &lov.view(), 1.0, &mut sb);
            }
        })?;
        // Back to (n, nvec) columns.
        let mut sa_out = Array2::<f64>::zeros((n, nvec));
        let mut sb_out = with_b.then(|| Array2::<f64>::zeros((n, nvec)));
        for nn in 0..nvec {
            for i in 0..o {
                for b in 0..v {
                    sa_out[(i * v + b, nn)] = sa[(i, nn * v + b)];
                    if let Some(sbo) = sb_out.as_mut() {
                        sbo[(i * v + b, nn)] = sb[(nn * o + i, b)];
                    }
                }
            }
        }
        Ok((c, sa_out, sb_out))
    }

    /// Bytes [`Self::products_block`] allocates for `nvec` vectors: the chunk's
    /// blocks and products, the two copies of the vectors and the products, and
    /// on disk the two chunks being read.
    pub(crate) fn work_bytes(&self, nvec: usize) -> usize {
        let read = match self.src {
            FactorSource::Memory { .. } => 0,
            FactorSource::Disk(_) => 2,
        };
        work_bytes(
            (self.nocc, self.nvir),
            (self.factor_chunk(nvec), nvec),
            read,
        )
    }

    /// [`factor_chunk`] of these factors.
    pub(crate) fn factor_chunk(&self, nvec: usize) -> usize {
        factor_chunk(self.w.len(), (self.nocc, self.nvir), nvec, self.budget)
    }

    /// The factors' `(ov, oo, vv)` blocks, `(nq, ·, ·)` each.
    #[cfg(test)]
    pub(crate) fn sliced(&self) -> [Array3<f64>; 3] {
        let (o, v, nq) = (self.nocc, self.nvir, self.w.len());
        let mut out = [(o, v), (o, o), (v, v)].map(|(r, c)| Array3::zeros((nq, r, c)));
        self.for_chunks(3, |q0, q1, chunk| {
            for q in q0..q1 {
                let l = chunk.factor(q);
                let parts = [s![..o, o..], s![..o, ..o], s![o.., o..]];
                for (t, part) in out.iter_mut().zip(parts) {
                    t.index_axis_mut(Axis(0), q).assign(&l.slice(part));
                }
            }
        })
        .unwrap();
        out
    }

    /// The per-factor products of one vector, factor by factor in order: the
    /// reference [`Self::products_block`] is checked against.
    #[cfg(test)]
    pub(crate) fn products_reference(
        &self,
        x: &Array1<f64>,
    ) -> (Array1<f64>, Array2<f64>, Array2<f64>) {
        let (nocc, nvir) = (self.nocc, self.nvir);
        let [ov, oo, vv] = self.sliced();
        let xm = x
            .view()
            .into_shape_with_order((nocc, nvir))
            .expect("x is (nocc*nvir)")
            .to_owned();
        let xt = xm.t().to_owned();
        let mut acc = (
            Array1::<f64>::zeros(nocc * nvir),
            Array2::<f64>::zeros((nocc, nvir)),
            Array2::<f64>::zeros((nocc, nvir)),
        );
        for q in 0..self.w.len() {
            let lov = ov.index_axis(Axis(0), q);
            if q < self.naux {
                let g: f64 = lov.iter().zip(xm.iter()).map(|(l, v)| l * v).sum();
                acc.0
                    .iter_mut()
                    .zip(lov.iter())
                    .for_each(|(c, l)| *c += g * l);
            }
            let w = self.w[q];
            let loo = oo.index_axis(Axis(0), q);
            let lvv = vv.index_axis(Axis(0), q);
            acc.1.scaled_add(w, &loo.dot(&xm.dot(&lvv)));
            acc.2.scaled_add(w, &lov.dot(&xt.dot(&lov)));
        }
        acc
    }
}

/// `(C X, S_A X, S_B X)` of [`BseFactors::products_block`].
type Products = (Array2<f64>, Array2<f64>, Option<Array2<f64>>);

/// Doubles one factor adds to a chunk of [`BseFactors::products_block`]: `Y`,
/// `Z`, `T`, the weighted copy and the sliced `oo` and `vv` blocks.
fn chunk_words((o, v): (usize, usize), nvec: usize) -> usize {
    3usize
        .saturating_mul(nvec)
        .saturating_mul(o * v)
        .saturating_add(v * v)
        .saturating_add(2usize.saturating_mul(nvec).saturating_mul(o * o))
        .saturating_add(o * o)
}

/// Factors per chunk: [`PAIR_SUM_BLOCK`], a constant because it sets where the
/// ordered factor sum is cut into GEMMs. Narrowed (and reported) only when the
/// chunk intermediates ([`chunk_words`]) do not fit an eighth of the numeric
/// budget. Read from the shape and the budget, never from the storage tier.
///
/// [`PAIR_SUM_BLOCK`]: ferric_core::memory::plan::PAIR_SUM_BLOCK
pub(crate) fn factor_chunk(
    nq: usize,
    ov: (usize, usize),
    nvec: usize,
    budget: Option<usize>,
) -> usize {
    use ferric_core::memory::plan::{SumBlocks, PAIR_SUM_BLOCK};
    let per_q = chunk_words(ov, nvec).saturating_mul(8).max(1);
    SumBlocks::for_site("bse-factor-chunks", nq, PAIR_SUM_BLOCK, (budget, 8), per_q).block
}

/// Bytes of one product of `nvec` vectors in chunks of `qc` factors, with
/// `read` chunks of whole factors in read buffers.
pub(crate) fn work_bytes((o, v): (usize, usize), (qc, nvec): (usize, usize), read: usize) -> usize {
    let whole = read.saturating_mul((o + v) * (o + v));
    let per_q = chunk_words((o, v), nvec) + o * v + whole;
    // `xs`, `xt`, `C`, and `S_A` and `S_B` in both layouts.
    let vectors = 7usize.saturating_mul(o * v).saturating_mul(nvec);
    qc.saturating_mul(per_q)
        .saturating_add(vectors)
        .saturating_mul(8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(a: usize, b: usize, c: usize) -> f64 {
        ((a * 7919 + b * 104_729 + c * 1_299_709) as f64 * 0.37).sin()
    }

    /// The factors read from scratch disk give the bits of the factors in
    /// memory, where a chunk holds bare factors and modes too. Reading a chunk's
    /// rows from its second row on, or writing the modes from row 0, fails it.
    #[test]
    fn factors_on_disk_give_the_bits_of_the_factors_in_memory() {
        let (naux, nm, nocc, nvir) = (41, 17, 3, 7);
        let nmo = nocc + nvir;
        let b = Array3::from_shape_fn((naux, nmo, nmo), |(q, r, s)| wave(q, r, s));
        let m = Array3::from_shape_fn((nm, nmo, nmo), |(q, r, s)| wave(s, q, r));
        let x = Array2::from_shape_fn((nocc * nvir, 4), |(p, q)| wave(q, p, 1));
        let delta = Array1::from_shape_fn(nocc * nvir, |p| wave(p, 2, 3));
        let ones = vec![0.4; naux];
        for (m, w_red) in [(Some(&m), &ones[..nm]), (None, &ones[..])] {
            let shape = (naux, nocc, nvir);
            // A budget too small for a whole chunk cuts it at 7 factors.
            let narrow = 8 * 7 * chunk_words((nocc, nvir), 4) * 8;
            for budget in [Some(1 << 30), Some(narrow)] {
                let kept = BseFactors::new(FactorSource::Memory { b: &b, m }, shape, w_red, budget);
                let panel = kept.factor_chunk(4);
                assert_eq!(panel, if budget == Some(narrow) { 7 } else { 32 });
                let store = spill(&b, m, panel).unwrap();
                let read = BseFactors::new(FactorSource::Disk(&store), shape, w_red, budget);
                let (want, got) = (
                    kept.products_block(&x, true).unwrap(),
                    read.products_block(&x, true).unwrap(),
                );
                assert_eq!(want, got);
                assert!(want.0.iter().any(|v| v.abs() > 0.1), "vacuous");
                assert_eq!(
                    kept.diagonal(&delta).unwrap(),
                    read.diagonal(&delta).unwrap()
                );
                assert_eq!(kept.sliced(), read.sliced());
            }
        }
    }

    /// The factors stay in memory when they, the subspace and one product fit,
    /// and go to disk one f64 below. Leaving the factors out of the plan (the
    /// check that passed at 754 MB for a run of 1.41 GB) fails it.
    #[test]
    fn factors_leave_memory_when_the_subspace_does_not_fit_beside_them() {
        let (nq, nmo, panel) = (400, 30, 32);
        let held = nq * nmo * nmo * 8;
        let beside = Beside {
            space: 80_000,
            work: 40_000,
        };
        let at = |budget: usize| {
            factor_tier("test", ((nq, nmo), panel), held, beside, Some(budget)).unwrap()
        };
        assert_eq!(at(held + 120_000), Tier::Memory);
        assert_eq!(at(held + 120_000 - 8), Tier::Disk);
        // One product more than fits on disk: the run goes on, on disk.
        assert_eq!(at(2 * panel * nmo * nmo * 8 + 80_000), Tier::Disk);
        assert_eq!(least_factor_bytes(nq, nmo), 2 * nmo * nmo * 8);
    }
}
