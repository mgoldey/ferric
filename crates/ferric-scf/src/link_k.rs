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

/// Test probe: the LinK builds this thread started, K-only walks and fused
/// J/K walks, counted at the builder's entry, which runs on the SCF's own
/// thread (the walk's rayon workers never touch it). Not part of the API.
#[doc(hidden)]
pub mod link_probe {
    use std::cell::Cell;

    thread_local! {
        static BUILDS: Cell<[usize; 2]> = const { Cell::new([0, 0]) };
    }

    pub(crate) fn note(fused: bool) {
        BUILDS.with(|b| {
            let mut v = b.get();
            v[usize::from(fused)] += 1;
            b.set(v);
        });
    }

    /// `(K-only builds, fused J/K builds)` started on this thread so far.
    pub fn counts() -> (usize, usize) {
        let v = BUILDS.with(Cell::get);
        (v[0], v[1])
    }
}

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
        }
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
        };
        let count = walk.run(&dr, &mut kr)?;
        k.fill(0.0);
        r.back_add(&kr, k)?;
        Ok(count)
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
}

impl<'a, B: Bound + Sync> KBuilder for LinkK<'a, B> {
    fn build(&mut self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError> {
        link_probe::note(false);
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

    /// The fused J+K walk (`FusedWalk`) needs the Coulomb operator. An
    /// attenuated one (the short-range exchange of a range-separated hybrid)
    /// shares no integrals with J, so it keeps the K-only walk.
    fn fuses_coulomb(&mut self) -> bool {
        self.op == Operator::coulomb()
    }

    fn build_jk(
        &mut self,
        d: &Array2<f64>,
        j: &mut Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<usize, FerricError> {
        self.build_fused(&[d], &mut [j, k])
    }

    fn build_jk_open(
        &mut self,
        (d_a, d_b): (&Array2<f64>, &Array2<f64>),
        j: &mut Array2<f64>,
        (k_a, k_b): (&mut Array2<f64>, &mut Array2<f64>),
    ) -> Result<usize, FerricError> {
        self.build_fused(&[d_a, d_b], &mut [j, k_a, k_b])
    }
}

impl<B: Bound + Sync> LinkK<'_, B> {
    /// The fused walk of [`KBuilder::build_jk`] (one density: `outs = [J, K]`)
    /// or [`KBuilder::build_jk_open`] (`ds = [D_α, D_β]`: `outs = [J[D_α +
    /// D_β], K_α, K_β]`), OVERWRITING `outs`. On a contraction-rotated basis
    /// the walk runs on the rotated shells (`D' = Tᵀ D T`) and each matrix
    /// comes back as `T X' Tᵀ`, as in [`LinkK::build_rotated`]. Every
    /// rank-local step before the walk (shapes, interrupt, rotation, engine
    /// pool) is settled in the build's first vote, tagged
    /// `rank_agree::stage::JK_DIGEST` on every path (the rotation's failed
    /// vote, the rotated charge, or the unrotated walk's own vote); then the
    /// walk's collectives follow.
    fn build_fused(
        &mut self,
        ds: &[&Array2<f64>],
        outs: &mut [&mut Array2<f64>],
    ) -> Result<usize, FerricError> {
        link_probe::note(true);
        let nbf = self.prep.nbasis();
        let mut shapes: Vec<(&str, (usize, usize))> = ds.iter().map(|d| ("d", d.dim())).collect();
        shapes.extend(outs.iter().map(|o| ("out", o.dim())));
        let pre = crate::quartet_scatter::check_nbf_shapes("LinkK::build_jk", nbf, &shapes)
            .and_then(|()| self.ctx.check_interrupted());
        let pre = match self.rotation() {
            Err(e) => {
                let e = pre.err().unwrap_or(e);
                return Err(crate::direct_jk::gc_rotation::fail_first_vote(self.ctx, e));
            }
            Ok(Some(r)) => {
                let rprep = &r.basis.prep;
                // The rotated engines are rank-local and fallible: build them
                // before the charge vote, the first one every rank enters on
                // this path, so a failure here is settled in it.
                let pre = pre.and_then(|()| {
                    if self.rot.is_none() {
                        let pool = crate::engine_pool::EnginePool::new(
                            self.op,
                            rprep,
                            ferric_integrals::engine_pool::eri_precision(),
                        )?;
                        self.rot = Some(RotatedLink {
                            sp: SignificantPairs::build(
                                &crate::screening::LinkBound::SchwarzRef(&r.bounds),
                                rprep.nshells(),
                                self.thresh,
                            ),
                            pool,
                        });
                    }
                    Ok(())
                });
                let _charge = r.charge_collective(self.ctx, pre, ds.len() + outs.len())?;
                let kernel = self.rotated_kernel(&r, ds.len() + outs.len())?;
                let rot = self.rot.as_ref().expect("rotated state built above");
                let rbound = crate::screening::LinkBound::SchwarzRef(&r.bounds);
                let drs: Vec<Array2<f64>> = ds.iter().map(|d| r.forward(d)).collect();
                let dr_refs: Vec<&Array2<f64>> = drs.iter().collect();
                let n = rprep.nbasis();
                let mut xr: Vec<Array2<f64>> =
                    (0..outs.len()).map(|_| Array2::zeros((n, n))).collect();
                let count = {
                    let mut xr_refs: Vec<&mut Array2<f64>> = xr.iter_mut().collect();
                    FusedWalk {
                        ctx: self.ctx,
                        prep: rprep,
                        bound: &rbound,
                        thresh: self.thresh,
                        mem_budget: self.mem_budget,
                        pool: &rot.pool,
                        kernel: kernel.as_deref(),
                        probe_kernel: true,
                    }
                    .run(&dr_refs, &mut xr_refs)?
                };
                for (o, x) in outs.iter_mut().zip(&xr) {
                    o.fill(0.0);
                    r.back_add(x, o)?;
                }
                return Ok(count);
            }
            Ok(None) => pre,
        };
        let pre = pre.and_then(|()| match self.pool {
            Some(_) => Ok(()),
            None => crate::engine_pool::EnginePool::new(
                self.op,
                self.prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
            .map(|p| self.pool = Some(p)),
        });
        // The unrotated walk's first vote, under the tag the rotation's failed
        // vote and the rotated charge use (`stage::JK_DIGEST`), so a rank that
        // failed before it (shapes, interrupt, engine pool, rotation) and the
        // healthy ranks meet in one collective and return one verdict.
        crate::rank_agree::agree_ok(self.ctx, pre, crate::rank_agree::stage::JK_DIGEST)?;
        let pool = self.pool.as_ref().expect("pool initialized above");
        // The fused walk screens every quartet on the density tables
        // themselves, so it reads no density-pair list.
        FusedWalk {
            ctx: self.ctx,
            prep: self.prep,
            bound: self.bound,
            thresh: self.thresh,
            mem_budget: self.mem_budget,
            pool,
            kernel: None,
            probe_kernel: false,
        }
        .run(ds, outs)
    }
}

impl<B: Bound + Sync> LinkK<'_, B> {
    /// The shared-primitive kernel for the fused walk on rotated shells, on
    /// the terms of the direct builder's (`DirectJK`): the `[scf] gc_kernel`
    /// setting agreed across ranks, the Coulomb operator, and kernel data
    /// that every rank could reserve (else every rank runs libint).
    /// `matrices` is how many `n × n` buffers the build holds beside it.
    fn rotated_kernel(
        &self,
        r: &crate::direct_jk::gc_rotation::RotatedJk,
        matrices: usize,
    ) -> Result<Option<std::sync::Arc<ferric_integrals::gc_kernel::GcKernelBasis>>, FerricError>
    {
        let Some(sb) = self.bound.gc_bounds() else {
            return Ok(None);
        };
        let mode = sb.gc_kernel.mode_collective(self.ctx)?;
        if mode == crate::direct_jk::gc_kernel::GcKernel::Off || self.op != Operator::coulomb() {
            return Ok(None);
        }
        let n = r.basis.prep.nbasis();
        let beside = matrices * n * n * std::mem::size_of::<f64>();
        let kb = r.kernel_basis(ferric_integrals::engine_pool::eri_precision(), beside);
        if !self.ctx.all_true(kb.is_ok(), "gc kernel: the kernel data") {
            return Ok(None);
        }
        kb.map(Some)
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
            for &(ish, jsh) in &ij_pairs[lo..hi] {
                if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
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
                    let mut ai = 0;
                    let mut bi = 0;
                    while ai < dp_ish.len() || bi < dp_jsh.len() {
                        let ksh = match (dp_ish.get(ai), dp_jsh.get(bi)) {
                            (Some(&a), Some(&b)) if a == b => {
                                ai += 1;
                                bi += 1;
                                a
                            }
                            (Some(&a), Some(&b)) if a < b => {
                                ai += 1;
                                a
                            }
                            (Some(_), Some(&b)) => {
                                bi += 1;
                                b
                            }
                            (Some(&a), None) => {
                                ai += 1;
                                a
                            }
                            (None, Some(&b)) => {
                                bi += 1;
                                b
                            }
                            (None, None) => unreachable!("loop guard"),
                        };
                        if ksh > ish {
                            break;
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
        };
        let band_bytes = crate::reduce::resolve_band_bytes(self.mem_budget);
        // The digest's charge vote is this walk's first collective; its fold
        // is rank-local, so its outcome is settled in the K reduction below.
        let out = crate::quartet_scatter::PairSpec::k_only(nbf, dims, d)
            .sum_groups(self.ctx, n_groups, band_bytes, None, run);
        let kernel = out
            .as_ref()
            .map_or_else(|_| "none".to_string(), |o| o.kernel.to_string());
        // A walk cut short by an interrupt skipped bra pairs: its partial is
        // incomplete, so the interrupt travels into the K reduction as this
        // rank's failure and every rank returns an error.
        let built = out
            .map(|o| {
                o.k.into_iter()
                    .next()
                    .expect("the K-only pair digest builds K")
            })
            .and_then(|k| self.ctx.check_interrupted().map(|()| k));
        if ferric_core::timing::enabled() {
            eprintln!(
                "[timing] link-k build: nbf {nbf} nsh {nsh} bra pairs {n_pairs} groups {n_groups} \
                 digest pair (K kernel {kernel}); wall {:.3} s; ket candidates {} computed {}",
                t_walk.elapsed().as_secs_f64(),
                visited_acc.load(std::sync::atomic::Ordering::Relaxed),
                count_acc.load(std::sync::atomic::Ordering::Relaxed),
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

        Ok(count_acc.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// LinK's fused J+K walk ([`KBuilder::build_jk`]): one integral pass that
/// builds the four-centre Coulomb matrix and the exchange matrix together,
/// screening each with its own density key.
///
/// # Why LinK needs this to beat the default builder
///
/// With exact J, the K-only walk ran beside a separate direct-J pass. J is
/// long-range: a bra pair at one end of a water chain still couples to a ket
/// pair at the other end through `D[λσ]`, so J keeps `O(N²)` quartets while
/// LinK's exchange keeps `O(N)`. The default `DirectJK` gets K from the same
/// integrals it computes for J, so a separate J pass plus a separate K pass
/// computed every exchange quartet twice: measured on PBE0/def2-SVP water
/// chains, the K-only LinK route was 23% slower than `direct` at 16 waters and
/// level at 32, and never ahead.
///
/// The fused walk computes each quartet once, as `DirectJK` does, and keeps
/// LinK's two advantages over it:
///
/// * **Kets from the significant-pair list.** `DirectJK` walks every
///   canonical `(s3, s4)` with `s3 <= s1` and tests each; this walk visits
///   only ket pairs whose Schwarz factor can pass with the largest density
///   block, and skips a whole `s3` row when its best pair cannot.
/// * **Exchange screened on its own key.** A quartet is computed when either
///   key passes, `Q·max(D12, D34) ≥ τ` (J, `DensityScreen::JPair`) or
///   `Q·max(D13, D14, D23, D24) ≥ τ` (K, `DensityScreen::FourPairK`) —
///   exactly `DirectJK`'s six-pairing test, so the same quartets are
///   computed. But the exchange part of the digest, four times the Coulomb
///   part's work, runs only where the exchange key passes. On a long chain
///   most computed quartets are far-field Coulomb ones whose exchange is
///   below `τ` (`D13`, `D14`, `D23`, `D24` couple shells many ångström
///   apart), and the default builder digests their exchange anyway.
///
/// Every dropped contribution is bounded by `integral_thresh`, as in
/// `DirectJK`, so J and K agree with it to that threshold and the walk is
/// exact for `ΔD` as well ([`KBuilder::incremental_exact`]).
struct FusedWalk<'w, Bw: Bound> {
    ctx: &'w ParallelContext,
    prep: &'w PreparedBasis,
    bound: &'w Bw,
    thresh: f64,
    mem_budget: usize,
    pool: &'w crate::engine_pool::EnginePool,
    /// The shared-primitive kernel of the rotated shells (`[scf]
    /// gc_kernel`), which serves the `l1 + l2 + l3 + l4 <= 1` quartets it
    /// covers in place of libint, as in the direct builder; `None` unrotated.
    kernel: Option<&'w ferric_integrals::gc_kernel::GcKernelBasis>,
    /// A rotated build: record its kernel counts for the test probe
    /// (`gc_kernel::kernel_probe`), all zero with the kernel off.
    probe_kernel: bool,
}

impl<Bw: Bound> FusedWalk<'_, Bw> {
    /// The fused walk; OVERWRITES `outs`. One density: `outs = [J, K]`. Two
    /// spin densities `[D_α, D_β]`: `outs = [J[D_α + D_β], K_α, K_β]`, with
    /// the exchange key the larger of the two spins' blocks, so a quartet's
    /// exchange is digested for both spins when either needs it.
    fn run(
        &self,
        ds: &[&Array2<f64>],
        outs: &mut [&mut Array2<f64>],
    ) -> Result<usize, FerricError> {
        use crate::quartet_scatter::{build_d_max_shell, DensityScreen, PairSpec, SymScale};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let t_walk = std::time::Instant::now();
        let nbf = self.prep.nbasis();
        let nsh = self.prep.nshells();
        let dims = self.prep.shell_dims();
        let offs = self.prep.shell_offsets();
        let thresh = self.thresh;
        let pool = self.pool;

        // Densities and their shell-block tables: J reads the total density,
        // K each spin's.
        let d_total;
        let (j_density, j_table, k_table) = match ds {
            [d] => {
                let t = build_d_max_shell(self.prep, d);
                (*d, t.clone(), t)
            }
            [d_a, d_b] => {
                d_total = *d_a + *d_b;
                let ta = build_d_max_shell(self.prep, d_a);
                let tb = build_d_max_shell(self.prep, d_b);
                let tk = ndarray::Zip::from(&ta)
                    .and(&tb)
                    .map_collect(|a, b| a.max(*b));
                let tj = build_d_max_shell(self.prep, &d_total);
                (&d_total, tj, tk)
            }
            _ => unreachable!("the fused walk takes one density or two spin densities"),
        };
        let jscreen = DensityScreen::JPair(&j_table);
        let kscreen = DensityScreen::FourPairK(&k_table);
        // Every density key is a max over blocks of these tables, so no
        // quartet's key exceeds their largest entry.
        let d_top = j_table
            .iter()
            .chain(k_table.iter())
            .fold(0.0f64, |a, &b| a.max(b));

        // Schwarz factors of the shell pairs (the diagonal estimate is exact
        // for every bound: Cauchy-Schwarz is an equality there).
        let q = Array2::from_shape_fn((nsh, nsh), |(a, b)| {
            self.bound.estimate(a, b, a, b).max(0.0).sqrt()
        });
        let q_top = q.iter().fold(0.0f64, |a, &b| a.max(b));
        // Canonical pairs (s3 >= s4) that can pass any quartet test: the
        // estimate is at most Q12·Q34 and the key at most `d_top`, so a pair
        // with Q34·q_top·d_top < τ is in no computed quartet as bra or ket.
        let rows: Vec<Vec<usize>> = (0..nsh)
            .map(|a| {
                (0..=a)
                    .filter(|&b| q[(a, b)] * q_top * d_top >= thresh)
                    .collect()
            })
            .collect();
        let row_top: Vec<f64> = rows
            .iter()
            .enumerate()
            .map(|(a, r)| r.iter().fold(0.0f64, |m, &b| m.max(q[(a, b)])))
            .collect();

        // Bra pairs in canonical order, rank-striped (see `ParallelContext::stripe`).
        let all_pairs: Vec<(usize, usize)> = (0..nsh)
            .flat_map(|a| rows[a].iter().map(move |&b| (a, b)))
            .collect();
        let ij_pairs: Vec<(usize, usize)> = self.ctx.stripe(all_pairs);

        // Deterministic reduction, as in the K-only walk: the group partition
        // is a pure function of the bra-pair list.
        let n_pairs = ij_pairs.len();
        let group_size = crate::reduce::deterministic_group_size(n_pairs);
        let n_groups = n_pairs.div_ceil(group_size);
        let count_acc = AtomicUsize::new(0);
        let k_acc = AtomicUsize::new(0);
        let visited_acc = AtomicUsize::new(0);

        let run = |g: usize, mode: &mut crate::quartet_scatter::JkMode<'_>| {
            let acc = mode.pair_mut();
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let (mut count, mut with_k, mut visited) = (0usize, 0usize, 0usize);
            for &(ish, jsh) in &ij_pairs[lo..hi] {
                // An interrupt skips the rest of the walk on this rank; the
                // build then fails in its J/K reduction on every rank.
                if ferric_core::INTERRUPT.load(Ordering::Relaxed) {
                    continue;
                }
                let b12 = q[(ish, jsh)];
                acc.begin(dims, offs, ish, jsh);
                let kbra = acc.kernel_begin(ish, jsh);
                pool.with(|engine| {
                    for ksh in 0..=ish {
                        if ferric_core::INTERRUPT.load(Ordering::Relaxed) {
                            break;
                        }
                        // No ket pair in this row can pass either key.
                        if b12 * row_top[ksh] * d_top < thresh {
                            continue;
                        }
                        // Canonical ownership: (ksh, lsh) <= (ish, jsh).
                        let lmax = if ksh == ish { jsh } else { ksh };
                        for &lsh in &rows[ksh] {
                            if lsh > lmax {
                                break;
                            }
                            visited += 1;
                            let est = self.bound.estimate(ish, jsh, ksh, lsh);
                            let k_pass = est * kscreen.dmax(ish, jsh, ksh, lsh) >= thresh;
                            if !k_pass && est * jscreen.dmax(ish, jsh, ksh, lsh) < thresh {
                                continue;
                            }
                            if let Some(kb) = kbra {
                                let s4 = [ish, jsh, ksh, lsh];
                                if acc.kernel_quartet_masked(kb, s4, dims, offs, k_pass) {
                                    count += 1;
                                    with_k += usize::from(k_pass);
                                    continue;
                                }
                            }
                            if let Some(blk) = engine.compute_quartet(self.prep, ish, jsh, ksh, lsh)
                            {
                                count += 1;
                                if k_pass {
                                    with_k += 1;
                                    acc.quartet(blk, dims, offs, ksh, lsh);
                                } else {
                                    acc.quartet_j_only(blk, dims, offs, ksh, lsh);
                                }
                            }
                        }
                    }
                });
                acc.end();
            }
            count_acc.fetch_add(count, Ordering::Relaxed);
            k_acc.fetch_add(with_k, Ordering::Relaxed);
            visited_acc.fetch_add(visited, Ordering::Relaxed);
        };
        let band_bytes = crate::reduce::resolve_band_bytes(self.mem_budget);
        let spec = match ds {
            [d] => PairSpec::both(nbf, dims, d, SymScale::Own),
            [d_a, d_b] => PairSpec::uhf(nbf, dims, j_density, d_a, d_b, SymScale::Own),
            _ => unreachable!("checked above"),
        };
        let mut spec = spec.with_gc_kernel(self.kernel);
        let out = spec.sum_groups(self.ctx, n_groups, band_bytes, None, run);
        let kernel = out
            .as_ref()
            .map_or_else(|_| "none".to_string(), |o| o.kernel.to_string());
        // A rotated build records its kernel counts for the test probe, as
        // the direct builder's rotated pair-digest builds do.
        if self.probe_kernel && out.is_ok() {
            crate::direct_jk::gc_kernel::kernel_probe::record(spec.kernel_counts());
        }
        if ferric_core::timing::enabled() {
            eprintln!(
                "[timing] link-jk build: nbf {nbf} nsh {nsh} spins {} bra pairs {n_pairs} groups \
                 {n_groups} digest pair (K kernel {kernel}); wall {:.3} s; ket candidates {} \
                 computed {} with exchange {}",
                ds.len(),
                t_walk.elapsed().as_secs_f64(),
                visited_acc.load(Ordering::Relaxed),
                count_acc.load(Ordering::Relaxed),
                k_acc.load(Ordering::Relaxed),
            );
        }
        // Reduce the rank-local partials, then overwrite (see the K-only walk).
        let stage = crate::rank_agree::stage::LINK_JK;
        // An interrupt skipped bra pairs (see the K-only walk): settled in the
        // J/K reduction as this rank's failure.
        let built = out
            .map(|mut o| {
                let j = o.j.take().expect("the fused pair digest builds J");
                let mut v = vec![j];
                v.append(&mut o.k);
                v
            })
            .and_then(|v| self.ctx.check_interrupted().map(|()| v));
        let reduced: Vec<Array2<f64>> = match outs.len() {
            2 => {
                let b = built.map(|v| <[Array2<f64>; 2]>::try_from(v).expect("J and one K"));
                crate::reduce::reduce_partials_across_ranks(self.ctx, b, (nbf, nbf), stage)?.into()
            }
            3 => {
                let b = built.map(|v| <[Array2<f64>; 3]>::try_from(v).expect("J and two K"));
                crate::reduce::reduce_partials_across_ranks(self.ctx, b, (nbf, nbf), stage)?.into()
            }
            n => unreachable!("the fused walk builds 2 or 3 matrices, not {n}"),
        };
        for (o, m) in outs.iter_mut().zip(&reduced) {
            o.assign(m);
        }
        Ok(count_acc.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    /// The fused J+K walk (`KBuilder::build_jk`) against the default direct
    /// J/K builder: the same J and K to 1e-10 at a full guess density and at
    /// a small ΔD, on benzene/def2-SVP and a four-water chain/def2-SVP (long
    /// enough that some computed quartets carry J but no exchange, so the
    /// J-only digest runs), and bitwise identical at 1 and 4 threads.
    #[test]
    fn test_link_fused_jk_matches_direct_jk() {
        let mut chain = String::from("12\nwater chain\n");
        for i in 0..4 {
            let x = 2.85 * f64::from(i);
            chain.push_str(&format!(
                "O {x:.6} 0 0\nH {:.6} 0 0\nH {:.6} 0.926627 0\n",
                x + 0.9572,
                x - 0.239987
            ));
        }
        let benzene = std::fs::read_to_string("../../testdata/molecules/benzene.xyz").unwrap();
        for (name, text) in [("benzene", benzene.as_str()), ("(H2O)4", chain.as_str())] {
            let mol = Molecule::parse_xyz(text, 0, 1).unwrap();
            let bs = basis::bundled("def2-svp").unwrap();
            let prep = PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let s = ferric_integrals::oneelectron::overlap(&prep);
            let h = ferric_integrals::oneelectron::hcore(&prep);
            let nocc = usize::try_from(mol.nelec()).unwrap() / 2;
            let d = crate::guess::hcore_guess(&s, &h, nocc).unwrap();
            let dd = &d * 1e-4;
            let n = prep.nbasis();
            let thresh = 1e-12;
            let bounds = SchwarzBounds::compute(op, &prep).unwrap();
            for x in [&d, &dd] {
                let ctx = ferric_core::parallel::ParallelContext::default();
                let (mut jd, mut kd) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
                build_jk(&ctx, &prep, &bounds, thresh, x, &mut jd, &mut kd).unwrap();
                let fused = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    pool.install(|| {
                        let ctx = ferric_core::parallel::ParallelContext::default();
                        let sb = SchwarzBounds::compute(op, &prep).unwrap();
                        let mut link = LinkK::new(&ctx, &prep, &sb, op, thresh, usize::MAX);
                        assert!(link.fuses_coulomb(), "{name}: LinK should fuse J");
                        // Overwrites: start from garbage.
                        let (mut j, mut k) = (
                            Array2::from_elem((n, n), 7.0),
                            Array2::from_elem((n, n), 7.0),
                        );
                        let q = link.build_jk(x, &mut j, &mut k).unwrap();
                        assert!(q > 0);
                        (j, k)
                    })
                };
                let (j1, k1) = fused(1);
                let dj = max_abs_diff(&j1, &jd);
                let dk = max_abs_diff(&k1, &kd);
                eprintln!("{name}: fused LinK vs direct max|dJ| = {dj:.2e}, max|dK| = {dk:.2e}");
                assert!(dj < 1e-10 && dk < 1e-10, "{name}: dJ {dj:.2e} dK {dk:.2e}");
                let (j4, k4) = fused(4);
                assert!(
                    j4.iter().zip(&j1).all(|(a, b)| a.to_bits() == b.to_bits())
                        && k4.iter().zip(&k1).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: fused J/K bits differ between 1 and 4 threads"
                );
            }
        }
    }

    /// `(H2O)_n` chain on the x axis, O–O 2.85 Å (the benchmark geometry).
    fn water_chain_xyz(n: u32) -> String {
        let mut s = format!("{}\nwater chain\n", 3 * n);
        for i in 0..n {
            let x = 2.85 * f64::from(i);
            s.push_str(&format!(
                "O {x:.6} 0 0\nH {:.6} 0 0\nH {:.6} 0.926627 0\n",
                x + 0.9572,
                x - 0.239987
            ));
        }
        s
    }

    /// `max|a - b|`, after asserting both are finite (`f64::max` drops a
    /// NaN, so a NaN difference would otherwise read as zero).
    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        assert!(
            a.iter().chain(b.iter()).all(|v| v.is_finite()),
            "a non-finite matrix element"
        );
        (a - b).mapv(f64::abs).fold(0.0f64, |m, &v| m.max(v))
    }

    /// The open-shell fused walk (`KBuilder::build_jk_open`) against the
    /// combined direct builder (`DirectJK::build_uhf`): J[D_α + D_β], K_α
    /// and K_β to 1e-10 on a doublet water cation and a cationic water
    /// trimer chain at def2-SVP, at full spin densities and a small ΔD, and
    /// bitwise identical at 1 and 4 threads.
    #[test]
    fn test_link_fused_jk_open_shell_matches_direct_jk() {
        use crate::direct_jk::DirectJK;
        for (name, text) in [
            ("H2O+", water_chain_xyz(1)),
            ("(H2O)3+", water_chain_xyz(3)),
        ] {
            let mol = Molecule::parse_xyz(&text, 1, 2).unwrap();
            let bs = basis::bundled("def2-svp").unwrap();
            let prep = PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let s = ferric_integrals::oneelectron::overlap(&prep);
            let h = ferric_integrals::oneelectron::hcore(&prep);
            let nelec = usize::try_from(mol.nelec()).unwrap();
            let (na, nb) = (nelec.div_ceil(2), nelec / 2);
            // `hcore_guess` returns the closed-shell 2·C Cᵀ; halve it per spin.
            let da = crate::guess::hcore_guess(&s, &h, na).unwrap() * 0.5;
            let db = crate::guess::hcore_guess(&s, &h, nb).unwrap() * 0.5;
            let n = prep.nbasis();
            let thresh = 1e-12;
            let bounds = SchwarzBounds::compute(op, &prep).unwrap();
            for scale in [1.0, 1e-4] {
                let (xa, xb) = (&da * scale, &db * scale);
                let ctx = ferric_core::parallel::ParallelContext::default();
                let z = || Array2::<f64>::zeros((n, n));
                let (mut jd, mut kad, mut kbd) = (z(), z(), z());
                DirectJK::new(&ctx, &prep, &bounds, thresh, usize::MAX)
                    .build_uhf(&(&xa + &xb), &xa, &xb, &mut jd, &mut kad, &mut kbd)
                    .unwrap();
                let fused = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    pool.install(|| {
                        let ctx = ferric_core::parallel::ParallelContext::default();
                        let sb = SchwarzBounds::compute(op, &prep).unwrap();
                        let mut link = LinkK::new(&ctx, &prep, &sb, op, thresh, usize::MAX);
                        assert!(link.fuses_coulomb());
                        let g = || Array2::from_elem((n, n), 7.0);
                        let (mut j, mut ka, mut kb) = (g(), g(), g());
                        link.build_jk_open((&xa, &xb), &mut j, (&mut ka, &mut kb))
                            .unwrap();
                        (j, ka, kb)
                    })
                };
                let (j1, ka1, kb1) = fused(1);
                let (dj, dka, dkb) = (
                    max_abs_diff(&j1, &jd),
                    max_abs_diff(&ka1, &kad),
                    max_abs_diff(&kb1, &kbd),
                );
                eprintln!(
                    "{name} x{scale}: fused LinK vs DirectJK max|dJ| {dj:.2e} |dKa| {dka:.2e} \
                     |dKb| {dkb:.2e}"
                );
                assert!(dj < 1e-10 && dka < 1e-10 && dkb < 1e-10, "{name}");
                let (j4, ka4, kb4) = fused(4);
                let bits = |a: &Array2<f64>, b: &Array2<f64>| {
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                };
                assert!(
                    bits(&j4, &j1) && bits(&ka4, &ka1) && bits(&kb4, &kb1),
                    "{name}: open-shell fused bits differ between 1 and 4 threads"
                );
            }
        }
    }

    /// The fused walk on contraction-rotated shells (cc-pVDZ, `Rot1`)
    /// against the unrotated direct builder: J and K to 1e-10, closed and
    /// open shell, with the rotation live.
    #[test]
    fn test_link_fused_jk_rotated_matches_unrotated_direct() {
        use crate::direct_jk::{DirectJK, GcRotate};
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let (d, mol) = converged_density(water_xyz, "cc-pvdz");
        let bs = basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let n = prep.nbasis();
        let thresh = 1e-12;
        let ctx = ferric_core::parallel::ParallelContext::default();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let z = || Array2::<f64>::zeros((n, n));
        let sb = SchwarzBounds::compute(op, &prep).unwrap();
        sb.gc.set_request(Some(GcRotate::Rot1));
        let mut link = LinkK::new(&ctx, &prep, &sb, op, thresh, usize::MAX);
        assert!(link.fuses_coulomb());

        // Closed shell.
        let (mut jd, mut kd) = (z(), z());
        build_jk(&ctx, &prep, &bounds, thresh, &d, &mut jd, &mut kd).unwrap();
        let (mut j, mut k) = (z(), z());
        link.build_jk(&d, &mut j, &mut k).unwrap();
        assert!(link.rot.is_some(), "the rotation should be live on cc-pVDZ");
        let (dj, dk) = (max_abs_diff(&j, &jd), max_abs_diff(&k, &kd));
        eprintln!("rotated fused LinK vs direct: max|dJ| {dj:.2e} max|dK| {dk:.2e}");
        assert!(dj < 1e-10 && dk < 1e-10);

        // Open shell, unequal spins (the closed-shell density split 0.6 / 0.4).
        let (da, db) = (&d * 0.3, &d * 0.2);
        let (mut jd, mut kad, mut kbd) = (z(), z(), z());
        DirectJK::new(&ctx, &prep, &bounds, thresh, usize::MAX)
            .with_gc_rotation(GcRotate::Off)
            .build_uhf(&(&da + &db), &da, &db, &mut jd, &mut kad, &mut kbd)
            .unwrap();
        let (mut j, mut ka, mut kb) = (z(), z(), z());
        link.build_jk_open((&da, &db), &mut j, (&mut ka, &mut kb))
            .unwrap();
        let worst = max_abs_diff(&j, &jd)
            .max(max_abs_diff(&ka, &kad))
            .max(max_abs_diff(&kb, &kbd));
        eprintln!("rotated open-shell fused LinK vs direct: worst element {worst:.2e}");
        assert!(worst < 1e-10);
    }

    /// Rank striping of the fused walk: the per-rank J and K partials (no
    /// MPI here, so each rank keeps its own) sum to the one-rank build.
    #[test]
    fn test_link_fused_jk_rank_sharding_sums_to_full() {
        let benzene = std::fs::read_to_string("../../testdata/molecules/benzene.xyz").unwrap();
        let mol = Molecule::parse_xyz(&benzene, 0, 1).unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let s = ferric_integrals::oneelectron::overlap(&prep);
        let h = ferric_integrals::oneelectron::hcore(&prep);
        let nocc = usize::try_from(mol.nelec()).unwrap() / 2;
        let d = crate::guess::hcore_guess(&s, &h, nocc).unwrap();
        let n = prep.nbasis();
        let sb = SchwarzBounds::compute(op, &prep).unwrap();
        let fused = |ctx: ferric_core::parallel::ParallelContext| {
            let mut link = LinkK::new(&ctx, &prep, &sb, op, 1e-12, usize::MAX);
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            link.build_jk(&d, &mut j, &mut k).unwrap();
            (j, k)
        };
        let (j, k) = fused(ferric_core::parallel::ParallelContext::default());
        let (j0, k0) = fused(ferric_core::parallel::ParallelContext::for_rank(0, 3));
        let (j1, k1) = fused(ferric_core::parallel::ParallelContext::for_rank(1, 3));
        let (j2, k2) = fused(ferric_core::parallel::ParallelContext::for_rank(2, 3));
        let dj = max_abs_diff(&(&(&j0 + &j1) + &j2), &j);
        let dk = max_abs_diff(&(&(&k0 + &k1) + &k2), &k);
        assert!(
            dj < 1e-10 && dk < 1e-10,
            "rank partials: dJ {dj:.2e} dK {dk:.2e}"
        );
    }

    /// An attenuated operator (the short-range exchange of a range-separated
    /// hybrid) never fuses J: its Coulomb matrix is not wanted.
    #[test]
    fn test_link_erfc_does_not_fuse_coulomb() {
        let water_xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(water_xyz, 0, 1).unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::erfc(0.3);
        let sb = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let mut link = LinkK::new(&ctx, &prep, &sb, op, 1e-12, usize::MAX);
        assert!(!link.fuses_coulomb());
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
