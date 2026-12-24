//! Direct integral-driven exchange (K) matrix construction.

use crate::fock::KBuilder;
use crate::screening::SchwarzBounds;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::Array2;

/// Direct exchange (K) matrix builder using O(N^4) shell quartets.
pub struct DirectK<'a> {
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    thresh: f64,
    /// Fully-resolved unified memory budget (TOML > env > auto), passed in by
    /// the solver — caps the reduction band scratch via `resolve_band_bytes`.
    mem_budget: usize,
    // Lazily built on first build() and reused for the builder's lifetime:
    // libint2 engine construction is serialized behind a global ctor mutex,
    // so hoist the builder out of the SCF loop to pay it once, not per iteration.
    pool: Option<crate::engine_pool::EnginePool>,
    /// The contraction rotation of generally contracted shells
    /// ([`crate::direct_jk::gc_rotation`]), resolved at the first build.
    gc: crate::direct_jk::gc_rotation::BuilderGc,
    /// Engines on the rotated shells, owned like `pool`.
    rot_pool: Option<crate::engine_pool::EnginePool>,
}

/// What a [`DirectK`] keeps between builds (its engines and the resolved
/// contraction rotation), for an owner that makes a new builder on the same
/// basis and bounds for each build.
#[derive(Default)]
pub(crate) struct DirectKState {
    pool: Option<crate::engine_pool::EnginePool>,
    gc: crate::direct_jk::gc_rotation::BuilderGc,
    rot_pool: Option<crate::engine_pool::EnginePool>,
}

impl std::fmt::Debug for DirectKState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectKState").finish_non_exhaustive()
    }
}

impl<'a> std::fmt::Debug for DirectK<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectK")
            .field("thresh", &self.thresh)
            .field("mem_budget", &self.mem_budget)
            .finish_non_exhaustive()
    }
}

impl<'a> DirectK<'a> {
    /// Create a screened direct exchange (K) builder.
    pub fn new(
        ctx: &'a ParallelContext,
        prep: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
        thresh: f64,
        mem_budget: usize,
    ) -> Self {
        DirectK {
            ctx,
            prep,
            bounds,
            thresh,
            mem_budget,
            pool: None,
            gc: Default::default(),
            rot_pool: None,
        }
    }

    /// Screen the builds from here on at `thresh` (the engines stay).
    pub(crate) fn set_thresh(&mut self, thresh: f64) {
        self.thresh = thresh;
    }

    /// This builder with the engines and rotation of `state`, taken from a
    /// builder on the same basis and bounds ([`Self::into_state`]).
    pub(crate) fn with_state(mut self, state: DirectKState) -> Self {
        self.pool = state.pool;
        self.gc = state.gc;
        self.rot_pool = state.rot_pool;
        self
    }

    /// The engines and rotation, for the next builder ([`Self::with_state`]).
    pub(crate) fn into_state(self) -> DirectKState {
        DirectKState {
            pool: self.pool,
            gc: self.gc,
            rot_pool: self.rot_pool,
        }
    }

    /// The build on the rotated shells of `bounds.gc` when the basis has
    /// generally contracted shells and the rotation is on
    /// ([`crate::direct_jk::gc_rotation`]): `D' = Tᵀ D T`, this builder's
    /// walk on the rotated basis, then `x += T X' Tᵀ`. `None`: unrotated.
    ///
    /// `shapes` is the caller's shape check: it and the rotation's
    /// resolution are rank-local steps before the build's first vote, so a
    /// failure among them is cast in that vote
    /// ([`crate::direct_jk::gc_rotation::fail_first_vote`]) before it is
    /// returned.
    fn build_rotated(
        &mut self,
        shapes: Result<(), FerricError>,
        d: &Array2<f64>,
        x: &mut Array2<f64>,
    ) -> Result<Option<usize>, FerricError> {
        let rot = shapes
            .and_then(|()| self.gc.resolve(self.prep, self.bounds))
            .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(self.ctx, e))?;
        let Some(r) = rot else {
            return Ok(None);
        };
        let _charge = r.charge_collective(self.ctx, Ok(()), 2)?;
        let dr = r.forward(d);
        let n = dr.nrows();
        let mut xr = Array2::<f64>::zeros((n, n));
        let mut inner = DirectK::new(
            self.ctx,
            &r.basis.prep,
            &r.bounds,
            self.thresh,
            self.mem_budget,
        );
        inner.pool = self.rot_pool.take();
        let computed = <DirectK as KBuilder>::build(&mut inner, &dr, &mut xr);
        self.rot_pool = inner.pool.take();
        let computed = computed?;
        r.back_add(&xr, x)?;
        Ok(Some(computed))
    }
}

impl<'a> KBuilder for DirectK<'a> {
    fn build(&mut self, d: &Array2<f64>, k: &mut Array2<f64>) -> Result<usize, FerricError> {
        let shapes = crate::quartet_scatter::check_nbf_shapes(
            "DirectK::build",
            self.prep.nbasis(),
            &[("d", d.dim()), ("k", k.dim())],
        );
        if let Some(computed) = self.build_rotated(shapes, d, k)? {
            return Ok(computed);
        }
        use crate::quartet_scatter::{
            build_d_max_shell_symmetrized, scatter_bra_pair, screened_canonical_bra_pairs,
            CsbScreen, DensityScreen, JkDigest, JkMode, PairSpec,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dims = self.prep.shell_dims();
        let offs = self.prep.shell_offsets();
        let computed_quartets = AtomicUsize::new(0);

        // The exchange-only shell-pair screen (`DensityScreen::FourPairK`,
        // valid here: this builder accumulates K only) on the symmetrized
        // table (the digest reads the transposed exchange blocks too), and
        // the combined builder's bra-pair prefilter.
        let d_max_shell = build_d_max_shell_symmetrized(self.prep, d);
        let max_d = d_max_shell.iter().cloned().fold(0.0f64, f64::max);
        let shell_pairs = screened_canonical_bra_pairs(&self.bounds.q, max_d, self.thresh);

        // MPI rank striping (see `ParallelContext::stripe` doc).
        let pairs_for_this_rank: Vec<_> = self.ctx.stripe(shell_pairs);

        // One engine per rayon thread (see engine_pool) — avoids the per-chunk
        // libint2-ctor-mutex storm that made heavy-element bases 10×+ slower.
        // Rank-local and fallible: settled in the build's first vote (the
        // digest's) below.
        let pool_built = match self.pool {
            Some(_) => Ok(()),
            None => crate::engine_pool::EnginePool::new(
                self.bounds.op,
                self.prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
            .map(|p| self.pool = Some(p)),
        };
        let digest = self.bounds.digest.mode_collective(self.ctx, pool_built)?;
        let pool = self.pool.as_ref().expect("pool initialized above");

        // Deterministic, memory-bounded reduction. The old rayon
        // `fold(..).reduce(..)` tree combined one nbf² partial per work-chunk in
        // a worker-count-dependent order (both non-deterministic across thread
        // counts AND unbounded: ~10.8 GB at 50-atom/aug-cc-pVTZ, 32 threads).
        // Instead, partition the bra-pair list into fixed-size GROUPS, fold each
        // group's quartets serially into one partial (parallel across groups),
        // and sum the group partials in strict group order via
        // `grouped_deterministic_sum`. Group order is thread-count-independent,
        // so K is bit-identical across RAYON_NUM_THREADS; the live set is one
        // byte-budgeted band of partials, not one-per-chunk.
        let pairs = &pairs_for_this_rank;
        let n_pairs = pairs.len();
        // Group partition is a pure function of the pair list (never the thread
        // count): group boundaries set the floating-point association of the
        // per-group folds, so a thread-dependent partition would break
        // bit-identity across RAYON_NUM_THREADS. Memory is bounded separately by
        // the reduce helper's band width, not by the group count.
        let group_size = crate::reduce::deterministic_group_size(n_pairs);
        let n_groups = n_pairs.div_ceil(group_size);
        let nbf = self.prep.nbasis();

        let band_bytes = crate::reduce::resolve_band_bytes(self.mem_budget);
        let screen = DensityScreen::FourPairK(&d_max_shell);
        // CSB screen (with its ket lists) when `[scf] screening = "csb"`
        // selected it; `None` (the default) is plain Schwarz, byte-identical.
        let csb = self
            .bounds
            .csb_m
            .as_ref()
            .map(|m| CsbScreen::new(&self.bounds.q, m, &screen, self.thresh));
        let csb = csb.as_ref();
        // Rank-LOCAL partial, reduced below before it reaches `k`. `k` is an
        // ACCUMULATE-onto buffer, so Allreducing `k` itself would multiply any
        // pre-existing caller contents by the world size — the bug that WAS live
        // in `DirectJK`. See `reduce::reduce_partial_across_ranks`.
        //
        // HONESTY NOTE: defensive and UNTESTED, exactly as in `direct_j.rs`.
        // Every in-tree caller zeroes `k` first, so the carry-over is zero;
        // mutation-testing confirmed that reverting this ordering leaves the MPI
        // suite GREEN at -np 2. Correct-by-construction only — no test covers it.
        // One group's bra pairs scattered into `mode`.
        let run = |g: usize, mode: &mut JkMode<'_>| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut local_count = 0usize;
            for &(s1, s2) in &pairs[lo..hi] {
                if ferric_core::INTERRUPT.load(Ordering::Relaxed) {
                    continue;
                }
                pool.with(|engine| {
                    local_count += scatter_bra_pair(
                        engine,
                        self.prep,
                        dims,
                        offs,
                        &self.bounds.q,
                        csb,
                        self.bounds.csam_x.as_ref(),
                        &screen,
                        self.thresh,
                        d,
                        s1,
                        s2,
                        mode,
                        true,
                    );
                });
            }
            computed_quartets.fetch_add(local_count, Ordering::Relaxed);
        };
        let total_k = match digest {
            JkDigest::Legacy => {
                let mut total_k = Array2::<f64>::zeros((nbf, nbf));
                crate::reduce::grouped_deterministic_sum(
                    &mut total_k,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_k(nbf);
                        run(g, &mut mode);
                        match mode {
                            JkMode::KOnly(k) => Ok(k),
                            _ => unreachable!("DirectK::build's legacy walk uses JkMode::KOnly"),
                        }
                    },
                )
                .map(|()| total_k)
            }
            JkDigest::Pair => PairSpec::k_only(nbf, dims, d)
                .sum_groups(self.ctx, n_groups, band_bytes, None, run)
                .map(|mut o| o.k.pop().expect("the K-only pair digest builds K")),
        };

        // The build's outcome since the digest vote is settled here.
        let total_k = crate::reduce::reduce_partial_across_ranks(
            self.ctx,
            total_k,
            (nbf, nbf),
            crate::rank_agree::stage::DIRECT_K,
        )?;
        *k += &total_k;

        Ok(computed_quartets.load(Ordering::SeqCst))
    }

    fn update_density(&mut self, _d: &Array2<f64>) {}
    fn reset(&mut self) {}
}
