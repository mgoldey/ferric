//! LinK (Linear-scaling K) exchange matrix builder.
//!
//! Uses significant pair lists (geometry-based) and density pair lists
//! (density-dependent) to restrict the shell quartet loop, achieving
//! linear scaling for large systems with sparse density matrices.
//!
//! Reference: Ochsenfeld, White, Head-Gordon, JCP 109, 1663 (1998).
//!
//! # Two screens, doing different jobs
//!
//! LinK applies density information in two places, and conflating them is what
//! made the post-#50 kernel slower than the builder it replaces:
//!
//! * the **pair lists** decide which `(ish, jsh, ksh)` are visited at all —
//!   they bound the LOOP, and are rebuilt once per SCF iteration;
//! * the **per-quartet screen** decides whether a visited quartet is worth an
//!   integral — it bounds the WORK, and runs per quartet.
//!
//! Post-#50 the second was a single global `max|D|` scalar, i.e. a system-wide
//! constant carrying no information about which shells a quartet couples. With
//! correct pair lists that made LinK evaluate 8% (alkane_8) / 13% (alkane_16)
//! MORE quartets than the default `build_jk`, while producing an identical K —
//! correct, and slower than the thing it is an alternative to. The per-quartet
//! screen now uses the same shell-blocked pairwise table the direct builders
//! use, restricted to the four exchange pairings
//! (`DensityScreen::FourPairK`), which is strictly tighter than the six-pairing
//! key `build_jk` must use because it also builds J from the same integral.
//!
//! Counts are pinned by `tests/link_screen_reachability.rs`; the K value those
//! counts must not change is pinned by `tests/link_scf_anchor.rs` and
//! `tests/screening_exactness.rs`.

use crate::fock::KBuilder;
use crate::pairs::{DensityPairs, SignificantPairs};

use crate::screening::Bound;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

/// LinK exchange matrix builder.
///
/// Computes K using pair-list-driven loops instead of the canonical O(N^4) shell
/// quartet iteration. For each (ish, jsh) significant pair, the ket shells are
/// the UNION of the density-significant partners of ish and of jsh (the quartet
/// feeds K through the density blocks `D[i,k]`, `D[i,l]`, `D[j,k]` and
/// `D[j,l]`), with the ket pair's own geometry significance enforced by the
/// pair list. This dramatically reduces
/// the number of computed quartets for spatially extended systems.
pub struct LinkK<'a, B: Bound> {
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bound: &'a B,
    sp: SignificantPairs,
    dp: Option<DensityPairs>,
    op: Operator,
    thresh: f64,
    /// Fully-resolved unified memory budget (TOML > env > auto), passed in by
    /// the solver — caps the reduction band scratch via `resolve_band_bytes`.
    mem_budget: usize,
    // Lazily built on first build() and reused for the builder's lifetime:
    // libint2 engine construction is serialized behind a global ctor mutex,
    // so constructing engines per fold-chunk (or per iteration) storms it.
    pool: Option<crate::engine_pool::EnginePool>,
    /// The contraction rotation of generally contracted shells
    /// ([`crate::direct_jk::gc_rotation`]), resolved at the first build from
    /// the screening bounds' recorded request (`Bound::gc_bounds`; `None`
    /// for a bound that carries no rotation slot: unrotated).
    gc: crate::direct_jk::gc_rotation::BuilderGc,
    /// The rotated-shell state: significant pairs on the rotated bounds and
    /// their engines, built at the first rotated build.
    rot: Option<RotatedLink>,
    /// Whether the CSB ket-row prefilter ([`CsbRows`]) runs when the bound
    /// carries a CSB table (default on; it never changes K).
    csb_rows: bool,
    /// Ket rows the CSB prefilter skipped in the last build.
    csb_rows_skipped: std::sync::atomic::AtomicUsize,
}

/// LinK's geometry-only state on the rotated shells.
struct RotatedLink {
    sp: SignificantPairs,
    pool: crate::engine_pool::EnginePool,
}

impl<'a, B: Bound> std::fmt::Debug for LinkK<'a, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinkK")
            .field("op", &self.op)
            .field("thresh", &self.thresh)
            .field("mem_budget", &self.mem_budget)
            .finish_non_exhaustive()
    }
}

/// `FERRIC_LINK_DEBUG` descriptor: per-build LinK pair-list counts, plus a
/// per-iteration `max|K_LinK - K_direct|` cross-check in the RHF loop (env-only
/// debug toggle; the cross-check costs a full direct K build per iteration).
static LINK_DEBUG: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_LINK_DEBUG",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// Whether the LinK debug trace is on (`FERRIC_LINK_DEBUG=1/true/on/yes`).
pub(crate) fn link_debug() -> bool {
    LINK_DEBUG.toggle()
}

impl<'a, B: Bound> LinkK<'a, B> {
    /// Create a new LinK exchange builder.
    ///
    /// Requires a `ParallelContext`, `PreparedBasis`, and a `Bound`. The significant pairs
    /// are built from the bounds at construction time. Density pairs are built lazily on
    /// first `build()` call or via `update_density()`.
    pub fn new(
        ctx: &'a ParallelContext,
        prep: &'a PreparedBasis,
        bound: &'a B,
        op: Operator,
        thresh: f64,
        mem_budget: usize,
    ) -> Self {
        let nsh = prep.nshells();
        let sp = SignificantPairs::build(bound, nsh, thresh);
        LinkK {
            ctx,
            prep,
            bound,
            sp,
            dp: None,
            op,
            thresh,
            mem_budget,
            pool: None,
            gc: Default::default(),
            rot: None,
            csb_rows: true,
            csb_rows_skipped: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Turn the CSB ket-row prefilter ([`CsbRows`]) on or off. It is on by
    /// default and only engages when the bound carries a CSB table; it skips
    /// only quartets the per-quartet screen would skip, so K is the same
    /// either way and this exists to measure and test that.
    pub fn with_csb_rows(mut self, on: bool) -> Self {
        self.csb_rows = on;
        self
    }

    /// Ket rows the CSB prefilter skipped in the last build (0 without a CSB
    /// table or with the prefilter off).
    pub fn csb_rows_skipped(&self) -> usize {
        self.csb_rows_skipped
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The rotation this builder runs (`None`: unrotated, also for a bound
    /// without a rotation slot).
    fn rotation(
        &mut self,
    ) -> Result<Option<std::sync::Arc<crate::direct_jk::gc_rotation::RotatedJk>>, FerricError> {
        match self.bound.gc_bounds() {
            Some(sb) => self.gc.resolve(self.prep, sb),
            None => Ok(None),
        }
    }

    /// The build on the rotated shells: `D' = Tᵀ D T`, the LinK walk on the
    /// rotated basis (its own significant-pair list, a density-pair list
    /// from `D'`), then `k = T K' Tᵀ`.
    ///
    /// `prior` is the caller's rank-local steps, settled in the rotated
    /// build's first vote (its charge); the rotated engine pool, built
    /// after it, is settled in the walk's K reduction.
    fn build_rotated(
        &mut self,
        r: std::sync::Arc<crate::direct_jk::gc_rotation::RotatedJk>,
        prior: Result<(), FerricError>,
        d: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        let _charge = r.charge_collective(self.ctx, prior, 2)?;
        let rprep = &r.basis.prep;
        if self.rot.is_none() {
            let pool = crate::engine_pool::EnginePool::new(
                self.op,
                rprep,
                ferric_integrals::engine_pool::eri_precision(),
            )
            .map_err(|e| {
                crate::reduce::fail_reduction(
                    self.ctx,
                    e,
                    (rprep.nbasis(), rprep.nbasis()),
                    crate::rank_agree::stage::LINK_K,
                )
            })?;
            self.rot = Some(RotatedLink {
                sp: SignificantPairs::build(
                    &crate::screening::LinkBound::SchwarzRef(&r.bounds),
                    rprep.nshells(),
                    self.thresh,
                ),
                pool,
            });
        }
        let rot = self.rot.as_ref().expect("rotated state built above");
        // The rotated bounds carry the same refinement table (CSB / CSAM) as
        // the parent's; `SchwarzRef` applies it, as for the parent walk.
        let rbound = crate::screening::LinkBound::SchwarzRef(&r.bounds);
        let dr = r.forward(d);
        let dp = DensityPairs::build(&dr, &rbound, rprep, self.thresh);
        let n = dr.nrows();
        let mut kr = Array2::<f64>::zeros((n, n));
        let walk = LinkWalk {
            ctx: self.ctx,
            prep: rprep,
            bound: &rbound,
            sp: &rot.sp,
            dp: &dp,
            thresh: self.thresh,
            mem_budget: self.mem_budget,
            pool: &rot.pool,
            csb_rows: self.csb_rows,
            rows_skipped_out: &self.csb_rows_skipped,
        };
        let count = walk.run(&dr, &mut kr)?;
        k.fill(0.0);
        r.back_add(&kr, k)?;
        Ok(count)
    }
}

/// Ascending, duplicate-free union of two ascending index lists, without
/// allocating: the ket-shell walk over `dp(ish) ∪ dp(jsh)`.
struct SortedUnion<'s> {
    a: &'s [usize],
    b: &'s [usize],
}

impl<'s> SortedUnion<'s> {
    fn new(a: &'s [usize], b: &'s [usize]) -> Self {
        Self { a, b }
    }
}

impl Iterator for SortedUnion<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let (x, y) = (self.a.first().copied(), self.b.first().copied());
        let take_a = match (x, y) {
            (None, None) => return None,
            (Some(x), Some(y)) => x <= y,
            (Some(_), None) => true,
            (None, Some(_)) => false,
        };
        let v = if take_a { x } else { y }?;
        if take_a {
            self.a = &self.a[1..];
        }
        if y == Some(v) {
            self.b = &self.b[1..];
        }
        Some(v)
    }
}

/// CSB ket-ROW prefilter for one LinK walk.
///
/// LinK visits, per bra pair `(i, j)`, every ket shell `k` in `dp(i) ∪ dp(j)`
/// and then every `l` in `sp(k)`, applying the quartet bound to each. With a
/// CSB table attached (Thompson & Ochsenfeld 2017, Eq. 8) the quartet bound
/// is `min(Q_ij Q_kl, M_ik M_jl, M_il M_jk) · max(D_ik, D_il, D_jk, D_jl)`,
/// and for the attenuated operators most of those rows are negligible as a
/// WHOLE: the `M` factors fall with the bra-ket distance. This bounds the
/// row before its `l` loop, so such a row costs one test instead of
/// `|sp(k)|`:
///
/// ```text
///   max over l ∈ sp(k) of the quartet bound
///     ≤ min(Q_ij · Q̂_k, M_ik · M̂[k, j], M̂[k, i] · M_jk)
///       · max(D_ik, D_jk, D̂[k, i], D̂[k, j])
/// ```
///
/// with `Q̂_k = max_{l∈sp(k)} Q_kl`, `M̂[k, x] = max_{l∈sp(k)} M_xl` and
/// `D̂[k, x] = max_{l∈sp(k)} D_xl`: each factor of every term is replaced by
/// its maximum over the `l` the row visits, so the row bound is never below
/// any quartet bound in it and a skipped row skips only quartets the quartet
/// screen would have skipped. K is therefore unchanged bit for bit; only the
/// candidate walk shrinks.
///
/// Built only when the walk's bound carries a CSB table (`gc_bounds()` with
/// `csb_m`, i.e. `LinkBound::SchwarzRef` over `compute_for_screening(.., Csb)`
/// bounds), whose `estimate` is exactly the Eq. (8) `min` above.
struct CsbRows<'r> {
    q: &'r Array2<f64>,
    m: &'r Array2<f64>,
    d: &'r Array2<f64>,
    q_hat: Vec<f64>,
    /// `M̂`, row `k`, column `x`.
    m_hat: Array2<f64>,
    /// `D̂`, row `k`, column `x`.
    d_hat: Array2<f64>,
}

impl<'r> CsbRows<'r> {
    fn new(
        q: &'r Array2<f64>,
        m: &'r Array2<f64>,
        d: &'r Array2<f64>,
        sp: &SignificantPairs,
    ) -> Self {
        use rayon::prelude::*;
        let nsh = q.nrows();
        let rows: Vec<(f64, Vec<f64>, Vec<f64>)> = (0..nsh)
            .into_par_iter()
            .map(|k| {
                let ls = sp.partners(k);
                let qh = ls.iter().map(|&l| q[(k, l)]).fold(0.0f64, f64::max);
                let mut mh = vec![0.0f64; nsh];
                let mut dh = vec![0.0f64; nsh];
                for x in 0..nsh {
                    let (mrow, drow) = (m.row(x), d.row(x));
                    for &l in ls {
                        mh[x] = mh[x].max(mrow[l]);
                        dh[x] = dh[x].max(drow[l]);
                    }
                }
                (qh, mh, dh)
            })
            .collect();
        let mut q_hat = Vec::with_capacity(nsh);
        let mut m_hat = Array2::<f64>::zeros((nsh, nsh));
        let mut d_hat = Array2::<f64>::zeros((nsh, nsh));
        for (k, (qh, mh, dh)) in rows.into_iter().enumerate() {
            q_hat.push(qh);
            m_hat.row_mut(k).assign(&ndarray::ArrayView1::from(&mh));
            d_hat.row_mut(k).assign(&ndarray::ArrayView1::from(&dh));
        }
        CsbRows {
            q,
            m,
            d,
            q_hat,
            m_hat,
            d_hat,
        }
    }

    /// The bound on every quartet `(i j|k l)`, `l ∈ sp(k)`, of the row.
    #[inline]
    fn row_bound(&self, i: usize, j: usize, k: usize) -> f64 {
        let integral = (self.q[(i, j)] * self.q_hat[k])
            .min(self.m[(i, k)] * self.m_hat[(k, j)])
            .min(self.m_hat[(k, i)] * self.m[(j, k)]);
        let dens = self.d[(i, k)]
            .max(self.d[(j, k)])
            .max(self.d_hat[(k, i)])
            .max(self.d_hat[(k, j)]);
        integral * dens
    }
}

/// One LinK walk: everything [`KBuilder::build`] reads, on one shell basis
/// (the parent's, or the rotated one of [`LinkK::build_rotated`]).
struct LinkWalk<'w, Bw: Bound> {
    ctx: &'w ParallelContext,
    prep: &'w PreparedBasis,
    bound: &'w Bw,
    sp: &'w SignificantPairs,
    dp: &'w DensityPairs,
    thresh: f64,
    mem_budget: usize,
    pool: &'w crate::engine_pool::EnginePool,
    /// [`LinkK::with_csb_rows`].
    csb_rows: bool,
    /// Where the walk reports its skipped CSB ket rows.
    rows_skipped_out: &'w std::sync::atomic::AtomicUsize,
}

impl<'a, B: Bound + Sync> KBuilder for LinkK<'a, B> {
    fn build(&mut self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError> {
        let nbf = self.prep.nbasis();
        let shapes = crate::quartet_scatter::check_nbf_shapes(
            "LinkK::build",
            nbf,
            &[("d", d.dim()), ("k", k.dim())],
        );
        // The rotation is a config decision, the same on every rank, so it is
        // resolved whatever the rank-local steps above gave: a rank that
        // failed them still meets the build its peers run, the rotated
        // build's first vote (its charge) or the unrotated walk's K
        // reduction. A failed resolution is cast in the first vote, as the
        // other direct builders' is (`fail_first_vote`).
        let pre = shapes.and_then(|()| self.ctx.check_interrupted());
        let pre = match self.rotation() {
            Err(e) => {
                let e = pre.err().unwrap_or(e);
                return Err(crate::direct_jk::gc_rotation::fail_first_vote(self.ctx, e));
            }
            Ok(Some(r)) => return self.build_rotated(r, pre, d, k),
            Ok(None) => pre,
        };
        // One engine per rayon thread (see engine_pool) — the fold init below
        // runs once per work-chunk, so constructing an engine there storms the
        // global libint2 ctor mutex. These rank-local steps come before the
        // build's only collective (the K reduction), which a rank that failed
        // them still enters, carrying the failure.
        let pre = pre.and_then(|()| match self.pool {
            Some(_) => Ok(()),
            None => crate::engine_pool::EnginePool::new(
                self.op,
                self.prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
            .map(|p| self.pool = Some(p)),
        });
        if let Err(e) = pre {
            return Err(crate::reduce::fail_reduction(
                self.ctx,
                e,
                (nbf, nbf),
                crate::rank_agree::stage::LINK_K,
            ));
        }
        let pool = self.pool.as_ref().expect("pool initialized above");

        // Ensure density pairs are built.
        if self.dp.is_none() {
            self.dp = Some(DensityPairs::build(d, self.bound, self.prep, self.thresh));
        }
        let dp = self.dp.as_ref().unwrap();

        if link_debug() {
            eprintln!(
                "[link-debug] LinK::build sp_pairs={} dp_pairs={} (nsh={}, full square={})",
                self.sp.total_pairs(),
                dp.total_pairs(),
                self.prep.nshells(),
                self.prep.nshells() * self.prep.nshells()
            );
        }
        LinkWalk {
            ctx: self.ctx,
            prep: self.prep,
            bound: self.bound,
            sp: &self.sp,
            dp,
            thresh: self.thresh,
            mem_budget: self.mem_budget,
            pool,
            csb_rows: self.csb_rows,
            rows_skipped_out: &self.csb_rows_skipped,
        }
        .run(d, k)
    }

    fn update_density(&mut self, d: &Array2<f64>) {
        // A rotated builder screens on `D'` inside `build_rotated`.
        if self.rot.is_none() {
            self.dp = Some(DensityPairs::build(d, self.bound, self.prep, self.thresh));
        }
    }

    fn reset(&mut self) {
        self.dp = None;
    }

    /// Both screens bound the dropped `K(ΔD)` contributions at
    /// `integral_thresh`, as they bound `K(D)`'s.
    fn incremental_exact(&self) -> bool {
        true
    }
}

impl<Bw: Bound> LinkWalk<'_, Bw> {
    /// The pair-list-driven quartet walk; OVERWRITES `k`.
    fn run(&self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError> {
        let dp = self.dp;
        let pool = self.pool;
        let nbf = self.prep.nbasis();
        let nsh = self.prep.nshells();
        let dims = self.prep.shell_dims();
        let offs = self.prep.shell_offsets();
        let thresh = self.thresh;

        // Per-quartet density key: the shell-blocked PAIRWISE table, screened
        // on the four EXCHANGE pairings only (see
        // `DensityScreen::FourPairK`). This replaces a single global `max|D|`
        // scalar.
        //
        // Why the scalar was the wrong key. `max|D|` over the whole matrix is
        // realized by a core-diagonal block and is therefore a system-wide
        // constant: it carries no information about WHICH shells this quartet
        // couples, so the screen reduced to the density-free Schwarz product
        // scaled by a constant. Measured consequence (thresh 1e-12, def2-SVP,
        // converged density — scripts/queue/out/link_fixed_counts.md): LinK
        // evaluated 8,775,277 quartets on alkane_8 and 48,642,325 on alkane_16
        // versus `build_jk`'s 8,107,064 / 42,916,434 — i.e. 8% / 13% MORE work
        // than the default builder, while producing an identical K. The pair
        // lists could not make up the difference because they gate which
        // (ish,jsh,ksh) are visited, not how tightly each quartet is judged.
        //
        // The table is the SAME `build_d_max_shell` the direct builders use;
        // only the pairing set differs (four, not six), which is what lets a
        // K-only builder screen strictly tighter than the J+K sweep.
        let d_max_shell = crate::quartet_scatter::build_d_max_shell(self.prep, d);
        let screen = crate::quartet_scatter::DensityScreen::FourPairK(&d_max_shell);
        // CSB ket-row prefilter (see `CsbRows`): only with a CSB table, whose
        // quartet estimate it bounds.
        let csb_rows = self
            .bound
            .gc_bounds()
            .filter(|_| self.csb_rows)
            .and_then(|b| b.csb_m.as_ref().map(|m| (&b.q, m)))
            .map(|(q, m)| CsbRows::new(q, m, &d_max_shell, self.sp));
        let rows_skipped_acc = std::sync::atomic::AtomicUsize::new(0);

        // Enumerate all significant (ish, jsh) pairs as parallel work units.
        // This gives O(N) tasks with roughly equal work each (each handles ksh/lsh loops),
        // vs O(1) tasks per ish where work grows as O(N²) causing severe imbalance.
        // Only ish >= jsh: the canonical-ownership test below rejects every
        // quartet reached from a jsh > ish pair, so those units were pure dead
        // iteration.
        // MPI rank striping (see `ParallelContext::stripe` doc).
        let all_pairs: Vec<(usize, usize)> = (0..nsh)
            .flat_map(|ish| {
                self.sp
                    .partners(ish)
                    .iter()
                    .filter(move |&&jsh| jsh <= ish)
                    .map(move |&jsh| (ish, jsh))
            })
            .collect();
        let ij_pairs: Vec<(usize, usize)> = self.ctx.stripe(all_pairs);

        // Deterministic, memory-bounded reduction (see direct_k / reduce.rs):
        // the bra-pair list is partitioned into groups as a pure function of
        // the list (never the thread count), each group digests its quartets
        // serially into one accumulator, and the accumulators are summed in
        // strict group order, so K is bit-identical across RAYON_NUM_THREADS.
        //
        // The digest is the shared K-only pair digest
        // (`quartet_scatter::PairSpec::k_only`, the one `DirectK` runs): per
        // bra pair `begin`, one blocked digest per computed quartet, `end`;
        // half partials summed in group order and finished as `Kb + Kbᵀ`
        // (or `Kb + Ktᵀ` for a density that is not symmetric to roundoff).
        let n_pairs = ij_pairs.len();
        let group_size = crate::reduce::deterministic_group_size(n_pairs);
        let n_groups = n_pairs.div_ceil(group_size);
        let count_acc = std::sync::atomic::AtomicUsize::new(0);
        let visited_acc = std::sync::atomic::AtomicUsize::new(0);
        let t_walk = std::time::Instant::now();

        let run = |g: usize, mode: &mut crate::quartet_scatter::JkMode<'_>| {
            let acc = mode.pair_mut();
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            // Bitvec dedup for (cs3, cs4) — size nsh² bits; ish and jsh are
            // fixed per pair, so the scratch is reset per pair below.
            let mut seen: Vec<u64> = vec![0u64; (nsh * nsh).div_ceil(64)];
            let mut dirty: Vec<usize> = Vec::new();
            let mut count = 0usize;
            let mut visited = 0usize;
            let mut rows_skipped = 0usize;
            for &(ish, jsh) in &ij_pairs[lo..hi] {
                for &w in &dirty {
                    seen[w] = 0;
                }
                dirty.clear();
                acc.begin(dims, offs, ish, jsh);

                pool.with(|engine| {
                    // Ket shells driven by the density: the quartet (ij|kl)
                    // feeds K through the four blocks D[i,k], D[i,l], D[j,k],
                    // D[j,l], so a ket shell ksh is needed whenever D[ish,ksh]
                    // OR D[jsh,ksh] is significant — the sorted-merge UNION
                    // dp(ish) ∪ dp(jsh), no Vec allocation. The ket PAIR's own
                    // significance is enforced by lsh ∈ sp(ksh). Both ket
                    // orderings are visited (ksh may land as cs3 or cs4), which
                    // covers all four blocks. The former `sp(ish) ∩ dp(jsh)`
                    // only ever checked the D[jsh,·] blocks and additionally
                    // demanded a Schwarz-significant BRA-KET pair (ish,ksh),
                    // which the integral does not require: on butane/def2-SVP
                    // it lost 8% of K at the SAD guess and drove the SCF
                    // non-variational (tests/link_scf_anchor.rs).
                    //
                    // Canonical ownership: only the bra pair (ish, jsh) with
                    // (ish, jsh) >= (cs3, cs4) computes a quartet, i.e.
                    // cs3 = max(ksh, lsh) < ish, or cs3 == ish and
                    // cs4 = min(ksh, lsh) <= jsh. Both partner lists are
                    // sorted ascending, so a ksh or lsh above ish ends its
                    // loop: those kets are never owned by this pair.
                    let dp_ish = dp.partners(ish);
                    let dp_jsh = dp.partners(jsh);
                    for ksh in SortedUnion::new(dp_ish, dp_jsh) {
                        if ksh > ish {
                            break;
                        }
                        if let Some(r) = &csb_rows {
                            if r.row_bound(ish, jsh, ksh) < thresh {
                                rows_skipped += 1;
                                continue;
                            }
                        }

                        for &lsh in self.sp.partners(ksh) {
                            if lsh > ish {
                                break;
                            }
                            let (cs3, cs4) = if ksh >= lsh { (ksh, lsh) } else { (lsh, ksh) };
                            if cs3 == ish && cs4 > jsh {
                                continue;
                            }
                            visited += 1;

                            // Bitvec dedup over (cs3, cs4) — ish and jsh are fixed.
                            let bit = cs3 * nsh + cs4;
                            let word = bit / 64;
                            let mask = 1u64 << (bit % 64);
                            if seen[word] & mask != 0 {
                                continue;
                            }
                            if seen[word] == 0 {
                                dirty.push(word);
                            }
                            seen[word] |= mask;

                            if self.bound.estimate(ish, jsh, cs3, cs4)
                                * screen.dmax(ish, jsh, cs3, cs4)
                                < thresh
                            {
                                continue;
                            }

                            if let Some(q) = engine.compute_quartet(self.prep, ish, jsh, cs3, cs4) {
                                count += 1;
                                acc.quartet(q, dims, offs, cs3, cs4);
                            }
                        }
                    }
                });
                acc.end();
            }
            count_acc.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            visited_acc.fetch_add(visited, std::sync::atomic::Ordering::Relaxed);
            rows_skipped_acc.fetch_add(rows_skipped, std::sync::atomic::Ordering::Relaxed);
        };
        let band_bytes = crate::reduce::resolve_band_bytes(self.mem_budget);
        // The digest's charge vote is this walk's first collective; its fold
        // is rank-local, so its outcome is settled in the K reduction below.
        let out = crate::quartet_scatter::PairSpec::k_only(nbf, dims, d)
            .sum_groups(self.ctx, n_groups, band_bytes, None, run);
        let kernel = out
            .as_ref()
            .map_or_else(|_| "none".to_string(), |o| o.kernel.to_string());
        let built = out.map(|o| {
            o.k.into_iter()
                .next()
                .expect("the K-only pair digest builds K")
        });
        if ferric_core::timing::enabled() {
            eprintln!(
                "[timing] link-k build: nbf {nbf} nsh {nsh} bra pairs {n_pairs} groups {n_groups} \
                 digest pair (K kernel {kernel}); wall {:.3} s; ket candidates {} computed {}; \
                 csb rows skipped {}",
                t_walk.elapsed().as_secs_f64(),
                visited_acc.load(std::sync::atomic::Ordering::Relaxed),
                count_acc.load(std::sync::atomic::Ordering::Relaxed),
                rows_skipped_acc.load(std::sync::atomic::Ordering::Relaxed),
            );
        }

        // `k_out` is a freshly zeroed rank-LOCAL accumulator and `k` is OVERWRITTEN
        // (`assign`, not `+=`), so LinK was never exposed to the carry-over bug
        // that hit the accumulate-onto `DirectJK`/`DirectJ`/`DirectK` builders: any
        // pre-existing caller contents are discarded here rather than folded into
        // the Allreduce. Reducing `k_out` before the assign keeps that immunity a
        // stated invariant instead of a coincidence of statement order.
        //
        // This reordering is a PROVABLE no-op, not merely an untested one: after
        // `assign`, `k` and `k_out` hold bit-identical contents, so reducing
        // either is the same operation on the same values. Mutation-testing
        // agrees — moving the reduce back after the assign leaves the MPI suite
        // green. That is a stronger statement than the `direct_j`/`direct_k`
        // hardening, where the ordering genuinely matters but no caller exercises
        // it.
        let k_out = crate::reduce::reduce_partial_across_ranks(
            self.ctx,
            built,
            (nbf, nbf),
            crate::rank_agree::stage::LINK_K,
        )?;
        k.assign(&k_out);

        self.rows_skipped_out.store(
            rows_skipped_acc.load(std::sync::atomic::Ordering::Relaxed),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(count_acc.load(std::sync::atomic::Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sorted_union_merges_without_duplicates() {
        let u: Vec<usize> = SortedUnion::new(&[0, 2, 5, 7], &[1, 2, 7, 9]).collect();
        assert_eq!(u, vec![0, 1, 2, 5, 7, 9]);
        assert_eq!(SortedUnion::new(&[], &[3]).collect::<Vec<_>>(), vec![3]);
        assert_eq!(SortedUnion::new(&[4], &[]).collect::<Vec<_>>(), vec![4]);
        assert_eq!(SortedUnion::new(&[], &[]).count(), 0);
    }
    use crate::fock::KBuilder;
    use crate::qqr::QqrBounds;
    use crate::rhf::{build_jk, solve_rhf, RhfConfig};
    use crate::screening::SchwarzBounds;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    /// Run RHF to convergence and return the density and molecule.
    fn converged_density(xyz: &str, basis_name: &str) -> (Array2<f64>, Molecule) {
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let config = RhfConfig {
            energy_conv: 1e-12,
            density_conv: 1e-10,
            integral_thresh: 1e-14,
            ..Default::default()
        };
        let result = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &prep,
            op,
            &bounds,
            &config,
        )
        .unwrap();
        assert!(result.converged, "RHF did not converge");
        (result.density_total, mol)
    }

    /// Build K using the direct (canonical) method from rhf.rs.
    fn direct_k(mol: &Molecule, basis_name: &str, d: &Array2<f64>) -> Array2<f64> {
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let n = prep.nbasis();
        let mut j = Array2::zeros((n, n));
        let mut k = Array2::zeros((n, n));
        build_jk(
            &ferric_core::parallel::ParallelContext::default(),
            &prep,
            &bounds,
            1e-14,
            d,
            &mut j,
            &mut k,
        )
        .unwrap();
        k
    }

    /// Build K using LinK with the given ParallelContext.
    fn link_k_with_ctx(
        mol: &Molecule,
        basis_name: &str,
        d: &Array2<f64>,
        ctx: &ferric_core::parallel::ParallelContext,
    ) -> Array2<f64> {
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(mol, &bs).unwrap();
        let op = Operator::coulomb();
        let schwarz = SchwarzBounds::compute(op, &prep).unwrap();
        let qqr = QqrBounds::new(schwarz, mol, &bs, &prep, op);
        let n = prep.nbasis();
        let thresh = 1e-14;
        let mut link = LinkK::new(ctx, &prep, &qqr, op, thresh, usize::MAX);
        link.update_density(d);
        let mut k = Array2::zeros((n, n));
        link.build(d, &mut k).unwrap();
        k
    }

    /// Build K using LinK.
    fn link_k(mol: &Molecule, basis_name: &str, d: &Array2<f64>) -> Array2<f64> {
        link_k_with_ctx(
            mol,
            basis_name,
            d,
            &ferric_core::parallel::ParallelContext::default(),
        )
    }

    /// Simulate MPI sharding: build K using rank r of size n, return raw (un-reduced) partial K.
    fn link_k_rank(
        mol: &Molecule,
        basis_name: &str,
        d: &Array2<f64>,
        rank: usize,
        size: usize,
    ) -> Array2<f64> {
        let ctx = ferric_core::parallel::ParallelContext::for_rank(rank, size);
        link_k_with_ctx(mol, basis_name, d, &ctx)
    }

    /// Contraction rotation of LinK (`LinkK::build_rotated`): exact, so the
    /// rotated K equals the unrotated one to round-off at a converged
    /// water/cc-pVDZ density (cc-pVDZ is generally contracted, so the
    /// rotation is live: asserted). Seen to fail at O(1) when `back_add`
    /// is replaced by a plain copy of the rotated K.
    #[test]
    fn test_link_k_rotated_matches_unrotated() {
        use crate::direct_jk::GcRotate;
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "cc-pvdz");
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let n = prep.nbasis();
        let build = |mode: GcRotate| {
            let sb = SchwarzBounds::compute(op, &prep).unwrap();
            sb.gc.set_request(Some(mode));
            let mut link = LinkK::new(&ctx, &prep, &sb, op, 1e-12, usize::MAX);
            let mut k = Array2::zeros((n, n));
            link.update_density(&d);
            link.build(&d, &mut k).unwrap();
            (k, link.rot.is_some())
        };
        let (k_off, rot_off) = build(GcRotate::Off);
        let (k_rot, rot_on) = build(GcRotate::Rot1);
        assert!(
            !rot_off && rot_on,
            "rotation liveness: off={rot_off} on={rot_on}"
        );
        let diff = (&k_rot - &k_off)
            .mapv(f64::abs)
            .fold(0.0f64, |a, &b| a.max(b));
        eprintln!("LinK rotated vs unrotated: max|dK| = {diff:.3e}");
        assert!(diff < 1e-10, "rotated LinK K off by {diff:.3e}");
    }

    #[test]
    fn test_link_k_rank_sharding_sums_to_full() {
        // Verify that LinK with rank-based sharding produces partial K matrices
        // that sum to the full K matrix (simulating what MPI all-reduce would do).
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "sto-3g");

        let k_full = link_k(&mol, "sto-3g", &d);

        let k0 = link_k_rank(&mol, "sto-3g", &d, 0, 2);
        let k1 = link_k_rank(&mol, "sto-3g", &d, 1, 2);
        let k_sum = &k0 + &k1;

        let n = k_full.nrows();
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                max_diff = max_diff.max((k_full[(i, j)] - k_sum[(i, j)]).abs());
            }
        }
        assert!(
            max_diff < 1e-10,
            "LinK rank0+rank1 sum vs full K max diff = {max_diff:.2e} (water/STO-3G)"
        );
    }

    /// The CSB ket-row prefilter skips rows only where every quartet would
    /// fail the quartet screen: with it on, short-range (erfc) K is bit for
    /// bit the K with it off, the same quartets are computed, rows ARE
    /// skipped (non-vacuity), and K matches a tight direct build.
    #[test]
    fn test_link_k_csb_rows_skip_rows_and_keep_k() {
        use crate::screening::{LinkBound, ScreeningKind};
        // A chain, where D decays slowly enough that LinK's density lists keep
        // ket shells the short-range kernel has already killed.
        let xyz = std::fs::read_to_string("../../testdata/molecules/alkane_8.xyz").unwrap();
        let (d, mol) = converged_density(&xyz, "6-31g");
        let bs = basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::erfc(1.0);
        let csb = SchwarzBounds::compute_for_screening(op, &prep, ScreeningKind::Csb).unwrap();
        let bound = LinkBound::SchwarzRef(&csb);
        let ctx = ferric_core::parallel::ParallelContext::default();
        let n = prep.nbasis();
        let thresh = 1e-10;
        let run = |on: bool| {
            let mut link =
                LinkK::new(&ctx, &prep, &bound, op, thresh, usize::MAX).with_csb_rows(on);
            link.update_density(&d);
            let mut k = Array2::zeros((n, n));
            let count = link.build(&d, &mut k).unwrap();
            (k, count, link.csb_rows_skipped())
        };
        let (k_on, count_on, skipped_on) = run(true);
        let (k_off, count_off, skipped_off) = run(false);
        assert!(
            skipped_on > 0,
            "the prefilter skipped no row: the test is vacuous"
        );
        assert_eq!(skipped_off, 0);
        assert_eq!(
            count_on, count_off,
            "the prefilter changed which quartets are computed"
        );
        assert_eq!(k_on, k_off, "the prefilter changed K");

        let schwarz = SchwarzBounds::compute(op, &prep).unwrap();
        let mut j_ref = Array2::zeros((n, n));
        let mut k_ref = Array2::zeros((n, n));
        build_jk(&ctx, &prep, &schwarz, 1e-14, &d, &mut j_ref, &mut k_ref).unwrap();
        let diff = (&k_on - &k_ref)
            .mapv(f64::abs)
            .fold(0.0f64, |a, &b| a.max(b));
        assert!(
            diff < 1e-8,
            "LinK+CSB erfc K vs direct K max diff = {diff:.2e}"
        );
    }

    #[test]
    fn test_link_k_matches_direct_k() {
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "sto-3g");

        let k_direct = direct_k(&mol, "sto-3g", &d);
        let k_link = link_k(&mol, "sto-3g", &d);

        let n = k_direct.nrows();
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let diff = (k_direct[(i, j)] - k_link[(i, j)]).abs();
                max_diff = max_diff.max(diff);
            }
        }
        assert!(
            max_diff < 1e-10,
            "LinK K vs direct K max diff = {max_diff:.2e} (water/STO-3G)"
        );
    }

    #[test]
    fn test_link_k_matches_direct_k_ccpvdz() {
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "cc-pvdz");

        let k_direct = direct_k(&mol, "cc-pvdz", &d);
        let k_link = link_k(&mol, "cc-pvdz", &d);

        let n = k_direct.nrows();
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let diff = (k_direct[(i, j)] - k_link[(i, j)]).abs();
                max_diff = max_diff.max(diff);
            }
        }
        assert!(
            max_diff < 1e-10,
            "LinK K vs direct K max diff = {max_diff:.2e} (water/cc-pVDZ)"
        );
    }

    #[test]
    fn test_link_k_matches_direct_k_ch4_ccpvdz() {
        // Second genuinely different molecule (the two existing tests above
        // are both water, just at different bases): CH4/cc-pVDZ, Td symmetry.
        let ch4_xyz = "5\nmethane Td\nC 0.000000 0.000000 0.000000\n\
                       H 0.629118 0.629118 0.629118\nH -0.629118 -0.629118 0.629118\n\
                       H -0.629118 0.629118 -0.629118\nH 0.629118 -0.629118 -0.629118\n";
        let (d, mol) = converged_density(ch4_xyz, "cc-pvdz");

        let k_direct = direct_k(&mol, "cc-pvdz", &d);
        let k_link = link_k(&mol, "cc-pvdz", &d);

        let n = k_direct.nrows();
        let mut max_diff = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let diff = (k_direct[(i, j)] - k_link[(i, j)]).abs();
                max_diff = max_diff.max(diff);
            }
        }
        assert!(
            max_diff < 1e-10,
            "LinK K vs direct K max diff = {max_diff:.2e} (CH4/cc-pVDZ)"
        );
    }

    /// LinK's K is bitwise identical at 1, 2 and 5 worker threads, unrotated
    /// (benzene/def2-SVP) and rotated (water/cc-pVDZ), for a full build and
    /// a small `ΔD` build: the group partition and the ordered group sum of
    /// the shared pair digest are pure functions of the bra-pair list.
    #[test]
    fn test_link_k_bitwise_across_thread_counts() {
        use crate::direct_jk::GcRotate;
        let cases = [
            ("benzene", "def2-svp", GcRotate::Off),
            ("water", "cc-pvdz", GcRotate::Auto),
        ];
        for (stem, basis_name, rot) in cases {
            let text =
                std::fs::read_to_string(format!("../../testdata/molecules/{stem}.xyz")).unwrap();
            let mol = Molecule::parse_xyz(&text, 0, 1).unwrap();
            let bs = basis::bundled(basis_name).unwrap();
            let prep = PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let s = ferric_integrals::oneelectron::overlap(&prep);
            let h = ferric_integrals::oneelectron::hcore(&prep);
            let nocc = usize::try_from(mol.nelec()).unwrap() / 2;
            let d = crate::guess::hcore_guess(&s, &h, nocc).unwrap();
            let dd = &d * 1e-4;
            let n = prep.nbasis();
            let build = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let ctx = ferric_core::parallel::ParallelContext::default();
                    let sb = SchwarzBounds::compute(op, &prep).unwrap();
                    sb.gc.set_request(Some(rot));
                    let mut link = LinkK::new(&ctx, &prep, &sb, op, 1e-12, usize::MAX);
                    let mut out = Vec::new();
                    for x in [&d, &dd] {
                        let mut k = Array2::zeros((n, n));
                        link.update_density(x);
                        link.build(x, &mut k).unwrap();
                        out.push(k.iter().map(|v| v.to_bits()).collect::<Vec<u64>>());
                    }
                    (out, link.rot.is_some())
                })
            };
            let (k1, rotated) = build(1);
            assert_eq!(rotated, rot != GcRotate::Off, "{stem}: rotation liveness");
            for t in [2, 5] {
                assert!(
                    build(t).0 == k1,
                    "{stem}/{basis_name}: K bits differ at {t} threads"
                );
            }
        }
    }

    #[test]
    fn test_link_k_parallel_consistency() {
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "sto-3g");

        let k1 = link_k(&mol, "sto-3g", &d);
        let k2 = link_k(&mol, "sto-3g", &d);

        let n = k1.nrows();
        for i in 0..n {
            for j in 0..n {
                assert!((k1[(i, j)] - k2[(i, j)]).abs() < 1e-15);
            }
        }
    }
}
