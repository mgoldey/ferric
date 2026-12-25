//! Direct integral-driven Coulomb (J) matrix construction.

use crate::fock::JBuilder;
use crate::screening::SchwarzBounds;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::Array2;

/// Screened Coulomb (J) matrix builder.
///
/// Parallelizes with Rayon over the screened bra-pair (s1,s2) work list
/// (O(nsh²) memory), running the ket loop + screens inside the group workers —
/// see the work-list comment in `build` and the matching DirectJK structure.
pub struct DirectJ<'a> {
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
    /// Screen with the Coulomb-only density key `max(d12, d34)`
    /// ([`crate::quartet_scatter::DensityScreen::JPair`]) instead of the
    /// six-pairing key the fused J+K walk uses. Off by default so the SCF's
    /// J build is unchanged.
    j_pair_screen: bool,
}

impl<'a> std::fmt::Debug for DirectJ<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectJ")
            .field("thresh", &self.thresh)
            .field("mem_budget", &self.mem_budget)
            .finish_non_exhaustive()
    }
}

impl<'a> DirectJ<'a> {
    /// Create a screened direct Coulomb (J) builder.
    pub fn new(
        ctx: &'a ParallelContext,
        prep: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
        thresh: f64,
        mem_budget: usize,
    ) -> Self {
        DirectJ {
            ctx,
            prep,
            bounds,
            thresh,
            mem_budget,
            pool: None,
            gc: Default::default(),
            rot_pool: None,
            j_pair_screen: false,
        }
    }

    /// Screen the builds from here on at `thresh` (the engines stay).
    pub(crate) fn set_thresh(&mut self, thresh: f64) {
        self.thresh = thresh;
    }

    /// Screen each quartet by `bound * max(|D12|, |D34|)`, the density blocks
    /// the Coulomb contraction reads, rather than the six-pairing max of the
    /// fused J+K sweep (whose four exchange blocks J never touches). A tighter
    /// screen with the same threshold. It bounds each dropped quartet's
    /// ERI-times-density product below `thresh` (rigorous for the Schwarz and
    /// CSB bounds, an estimate for CSAM); a `J` element's accumulated error
    /// is the sum of such products over the dropped quartets that touch it,
    /// times the shell-block size and the symmetry multiplicity of the
    /// scatter, so it is not itself bounded by `thresh`.
    pub fn with_j_pair_screen(mut self) -> Self {
        self.j_pair_screen = true;
        self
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
        let mut inner = DirectJ::new(
            self.ctx,
            &r.basis.prep,
            &r.bounds,
            self.thresh,
            self.mem_budget,
        );
        inner.j_pair_screen = self.j_pair_screen;
        inner.pool = self.rot_pool.take();
        let computed = <DirectJ as JBuilder>::build(&mut inner, &dr, &mut xr);
        self.rot_pool = inner.pool.take();
        let computed = computed?;
        r.back_add(&xr, x)?;
        Ok(Some(computed))
    }
}

impl<'a> JBuilder for DirectJ<'a> {
    fn build(&mut self, d: &Array2<f64>, j: &mut Array2<f64>) -> Result<usize, FerricError> {
        let shapes = crate::quartet_scatter::check_nbf_shapes(
            "DirectJ::build",
            self.prep.nbasis(),
            &[("d", d.dim()), ("j", j.dim())],
        );
        if let Some(computed) = self.build_rotated(shapes, d, j)? {
            return Ok(computed);
        }
        use crate::quartet_scatter::{
            build_d_max_shell_symmetrized, scatter_bra_pair, screened_canonical_bra_pairs,
            CsbScreen, DensityScreen, JkDigest, JkMode, PairSpec,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dims = self.prep.shell_dims();
        let offs = self.prep.shell_offsets();
        let thresh = self.thresh;
        let computed_quartets = AtomicUsize::new(0);

        // The shell-pair Häser-Ahlrichs screen of the combined builder
        // (`DensityScreen::SixPair`, a valid key for J: it includes the
        // `d12`/`d34` pairings J reads) on the symmetrized table, and the
        // same bra-pair prefilter (`screened_canonical_bra_pairs`, which
        // includes `max_d`; the former `thresh / max Q` omitted it and so
        // dropped bra pairs the per-quartet screen keeps whenever
        // `max|D| > 1`).
        let d_max_shell = build_d_max_shell_symmetrized(self.prep, d);
        let max_d = d_max_shell.iter().cloned().fold(0.0f64, f64::max);
        let q_table = &self.bounds.q;
        // CSAM `X` table when `[scf] screening = "csam"` selected it. Mutually
        // exclusive with the CSB `M` table by construction (one `ScreeningKind` match
        // in `compute_for_screening` attaches at most one); `None` for both is
        // the byte-identical plain-Schwarz default.
        let x_table = self.bounds.csam_x.as_ref();
        let op = self.bounds.op;
        let prep = self.prep;

        // Work list = screened canonical bra pairs (s1,s2), O(nsh²) memory; the
        // ket (s3,s4) loop + Schwarz/density screen run inside the parallel
        // group workers below. The former flat quartet pre-enumeration was a
        // serial O(nsh⁴) loop (with per-bra nested Vec collects) rebuilt every
        // SCF iteration, holding the unbounded surviving-quartet list in
        // memory; grouping ~n_pairs/1024 pairs per task amortizes ket-loop
        // load imbalance across rayon's dynamic scheduling (same structure as
        // `rhf::build_jk` / DirectJK).
        let shell_pairs = screened_canonical_bra_pairs(q_table, max_d, thresh);
        // MPI rank striping (see `ParallelContext::stripe` doc; size == 1 is a no-op).
        let shell_pairs: Vec<(usize, usize)> = self.ctx.stripe(shell_pairs);

        // One engine per rayon thread (see engine_pool) — avoids the per-chunk
        // libint2-ctor-mutex storm that made heavy-element bases 10×+ slower.
        // Rank-local and fallible: settled in the build's first vote (the
        // digest's) below.
        let pool_built = match self.pool {
            Some(_) => Ok(()),
            None => crate::engine_pool::EnginePool::new(
                op,
                prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
            .map(|p| self.pool = Some(p)),
        };
        let digest = self.bounds.digest.mode_collective(self.ctx, pool_built)?;
        let pool = self.pool.as_ref().expect("pool initialized above");

        // Deterministic, memory-bounded reduction (see reduce.rs). The old rayon
        // `fold(..).reduce(..)` tree held one nbf² J partial per work-chunk and
        // combined them in a worker-count-dependent order (thread-count-dependent
        // rounding + unbounded partial memory). Group the quartet list, fold each
        // group serially into one partial (parallel across groups), and sum group
        // partials in strict group order — bit-identical across RAYON_NUM_THREADS,
        // live set bounded to one byte-budgeted band of partials.
        // Group partition is a pure function of the quartet list (never the
        // thread count): group boundaries set the floating-point association of
        // the per-group folds, so a thread-dependent partition would break
        // bit-identity across RAYON_NUM_THREADS.
        let n_pairs = shell_pairs.len();
        let group_size = crate::reduce::deterministic_group_size(n_pairs);
        let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);
        let nbf = prep.nbasis();

        let band_bytes = crate::reduce::resolve_band_bytes(self.mem_budget);
        let screen = if self.j_pair_screen {
            DensityScreen::JPair(&d_max_shell)
        } else {
            DensityScreen::SixPair(&d_max_shell)
        };
        // CSB screen (with its ket lists) when `[scf] screening = "csb"`
        // selected it; `None` (the default) leaves the hot loop on plain
        // Schwarz, byte-identical.
        let csb = self
            .bounds
            .csb_m
            .as_ref()
            .map(|m| CsbScreen::new(q_table, m, &screen, thresh));
        let csb = csb.as_ref();
        // Accumulate into a rank-LOCAL partial rather than straight onto `j`, so
        // the MPI reduction below acts only on this rank's contribution. `j` is
        // an ACCUMULATE-onto buffer (`grouped_deterministic_sum` adds to prior
        // contents), so Allreducing `j` itself would multiply anything the caller
        // already had in it by the world size — the bug that WAS live in the
        // sibling `DirectJK` path. See `reduce::reduce_partial_across_ranks`.
        //
        // HONESTY NOTE: this change is DEFENSIVE, and it is UNTESTED. `DirectJ`
        // is reached only when DF-J/LinK routing selects it, and every such
        // caller in `rhf.rs`/`uhf.rs`/`rohf.rs` zeroes `j` first, so the
        // carry-over term is zero and `N*0 == 0`. Mutation-tested: reverting this
        // to the old accumulate-then-reduce order leaves the whole MPI suite
        // GREEN at -np 2. So there is no regression test standing behind this
        // ordering here — it is correct-by-construction only. Do not "simplify"
        // it back on the grounds that the tests still pass; they cannot see it.
        // One group's bra pairs scattered into `mode`.
        let run = |g: usize, mode: &mut JkMode<'_>| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut local_count = 0usize;
            for &(s1, s2) in &shell_pairs[lo..hi] {
                if ferric_core::INTERRUPT.load(Ordering::Relaxed) {
                    continue;
                }
                pool.with(|engine| {
                    local_count += scatter_bra_pair(
                        engine, prep, dims, offs, q_table, csb, x_table, &screen, thresh, d, s1,
                        s2, mode, true,
                    );
                });
            }
            computed_quartets.fetch_add(local_count, Ordering::Relaxed);
        };
        let total_j = match digest {
            JkDigest::Legacy => {
                let mut total_j = Array2::<f64>::zeros((nbf, nbf));
                crate::reduce::grouped_deterministic_sum(
                    &mut total_j,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_j(nbf);
                        run(g, &mut mode);
                        match mode {
                            JkMode::JOnly(j) => Ok(j),
                            _ => unreachable!("DirectJ::build's legacy walk uses JkMode::JOnly"),
                        }
                    },
                )
                .map(|()| total_j)
            }
            JkDigest::Pair => PairSpec::j_only(nbf, dims, d)
                .sum_groups(self.ctx, n_groups, band_bytes, None, run)
                .map(|o| o.j.expect("the J-only pair digest builds J")),
        };

        // The build's outcome since the digest vote is settled here.
        let total_j = crate::reduce::reduce_partial_across_ranks(
            self.ctx,
            total_j,
            (nbf, nbf),
            crate::rank_agree::stage::DIRECT_J,
        )?;
        *j += &total_j;

        Ok(computed_quartets.load(Ordering::SeqCst))
    }

    fn reset(&mut self) {}
}
