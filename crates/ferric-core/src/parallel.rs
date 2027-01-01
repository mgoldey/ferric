//! Global parallelization context (Rayon + MPI).

// The mpi crate's concrete world communicator is `SimpleCommunicator`:
// `SimpleCommunicator::world()`
// yields MPI_COMM_WORLD, and `rank`/`size`/`all_reduce_into` come from the
// `Communicator` / `CommunicatorCollectives` traits.
#[cfg(feature = "mpi")]
use mpi::topology::SimpleCommunicator;
#[cfg(feature = "mpi")]
use mpi::traits::Communicator;

// MPI is initialized exactly once per process (at MPI_THREAD_SERIALIZED, see
// `init_world`). rsmpi's initializer returns a
// `Universe` RAII guard that finalizes MPI on drop; we must keep it alive for
// the whole process. Crucially, `SimpleCommunicator`/`Universe` embed a raw
// `*mut ompi_communicator_t`, so they are `!Send + !Sync`. `ParallelContext` is
// threaded into rayon closures (which require `Send`/`Sync`), so it MUST NOT
// hold any MPI object. We therefore park the `Universe` in a process-global and
// keep only `rank`/`size`/`mpi_active` (all plain `Copy`) in the context, and
// reconstruct the world communicator on demand via `world()` inside the
// (serial, non-rayon) reduction points. This is what keeps `ParallelContext`
// `Send + Sync` while still driving real MPI collectives.
#[cfg(feature = "mpi")]
static MPI_UNIVERSE: std::sync::OnceLock<std::sync::Mutex<Option<MpiUniverseHolder>>> =
    std::sync::OnceLock::new();

/// Set by [`finalize_mpi`]; MPI cannot be initialized again afterwards.
#[cfg(feature = "mpi")]
static MPI_FINALIZED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// SAFETY: MPI_COMM_WORLD is a process-global handle valid on every thread once
// `MPI_Init(_thread)` has run. rsmpi conservatively marks the universe `!Send`
// because a *user-created* communicator's lifetime is thread-sensitive, but the
// world universe lives for the whole process and we only ever read it. Parking
// it behind this wrapper lets us stash it in a `OnceLock` (which requires the
// contents be `Send + Sync`) without ever moving it across a thread in a way
// that touches MPI state. The held `Universe` is dropped (MPI_Finalize) only by
// `finalize_mpi`, on the thread recorded here (the one that initialized MPI);
// a process that never calls it exits without finalizing.
#[cfg(feature = "mpi")]
struct MpiUniverseHolder {
    #[allow(dead_code)]
    universe: mpi::environment::Universe,
    init_thread: std::thread::ThreadId,
}
#[cfg(feature = "mpi")]
unsafe impl Send for MpiUniverseHolder {}
#[cfg(feature = "mpi")]
unsafe impl Sync for MpiUniverseHolder {}

/// Whether this build of `ferric-core` has the `mpi` feature compiled in.
///
/// Exported so DOWNSTREAM crates can statically assert that their own `mpi`
/// feature was enabled alongside core's. Enabling `ferric-core/mpi` *bare* is a
/// silent-wrong-answer configuration: [`ParallelContext`] then reports a real
/// multi-rank world (so e.g. `ferric_scf::df_j::DfJ` stripes the aux band), but
/// the matching `#[cfg(feature = "mpi")]` Allreduce lives in the DOWNSTREAM
/// crate and never compiles in — each rank converges "successfully" to a
/// different wrong energy built from only its own band. See the comment on
/// `ferric-mp2`'s `mpi` feature for the empirical trace of that failure.
///
/// Every crate's own `mpi` feature already chains `ferric-scf/mpi`, so this
/// only fires for a hand-rolled `--features ferric-core/mpi`.
pub const MPI_ENABLED: bool = cfg!(feature = "mpi");

/// Finalize MPI (`MPI_Finalize`) if this process initialized it; a no-op
/// otherwise, and on a second call.
///
/// Call it on EVERY rank, once, after the last MPI collective, typically as
/// the last statement of `main`. Without it `mpirun` reports the job as an
/// abnormal termination and exits non-zero even when every rank succeeded.
/// Every [`ParallelContext`] is dead afterwards: a reduction through one is
/// invalid MPI use, and a later [`ParallelContext::new`] panics. A rank that
/// fails mid-run should exit without calling it, so `mpirun` tears the job
/// down instead of hanging in the finalize of the ranks that did not fail.
///
/// MPI requires `MPI_Finalize` on the thread that initialized MPI (the one
/// whose first [`ParallelContext::new`] ran `MPI_Init`). From any other
/// thread this panics and leaves MPI initialized.
pub fn finalize_mpi() {
    #[cfg(feature = "mpi")]
    if let Some(cell) = MPI_UNIVERSE.get() {
        let mut held = cell.lock().unwrap_or_else(|e| e.into_inner());
        let here = std::thread::current().id();
        if let Some(h) = held.as_ref() {
            assert!(
                h.init_thread == here,
                "finalize_mpi on {here:?}, but MPI was initialized on {:?}: \
                 MPI_Finalize must run on the initializing thread",
                h.init_thread
            );
        }
        let universe = held.take();
        drop(held);
        if universe.is_some() {
            MPI_FINALIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        // Dropping the rsmpi `Universe` calls MPI_Finalize.
        drop(universe);
    }
}

/// `(rank, size)` of MPI_COMM_WORLD, recorded when this process initialized
/// MPI; unset when it never did (feature off, or no [`ParallelContext::new`]
/// yet).
static WORLD: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();

/// `(rank, size)` of the MPI world this process initialized, `None` when MPI
/// was never initialized here (a build without the `mpi` feature, or before
/// the first [`ParallelContext::new`]). A plain run of an `mpi` build is
/// `Some((0, 1))`.
pub fn mpi_world() -> Option<(usize, usize)> {
    WORLD.get().copied()
}

/// Whether the process at `world` (as [`mpi_world`] gives it) is the one that
/// writes a run's artifacts: rank 0 of an MPI world, and every process outside
/// one.
pub fn is_writer(world: Option<(usize, usize)>) -> bool {
    world.is_none_or(|(rank, _)| rank == 0)
}

/// Whether THIS process writes the run's artifacts (the JSON run log, MD
/// trajectories, saved references): [`is_writer`] of [`mpi_world`]. Under
/// `mpirun -np N` only rank 0 does; every rank computes the same result, so
/// one copy is the whole record and N writers would race on one path.
pub fn writes_artifacts() -> bool {
    is_writer(mpi_world())
}

/// End the job now: `MPI_Abort` on MPI_COMM_WORLD with `code` when this
/// process initialized MPI and has not finalized it, so every rank stops,
/// including one blocked in a collective that the failing rank will never
/// join; otherwise `std::process::exit(code)`.
///
/// The error path of an MPI run: a rank that fails while its peers wait in a
/// collective cannot finalize (MPI_Finalize is collective too), and exiting
/// without it leaves the teardown to the launcher. Open MPI then reports the
/// job as aborted with `code`.
pub fn abort_mpi(code: i32) -> ! {
    #[cfg(feature = "mpi")]
    if mpi_world().is_some() && !MPI_FINALIZED.load(std::sync::atomic::Ordering::SeqCst) {
        SimpleCommunicator::world().abort(code);
    }
    std::process::exit(code)
}

/// Initialize MPI once per process (parking the `Universe` until
/// [`finalize_mpi`]) and return this rank's `(rank, size)`, or `None` when MPI
/// did not initialize here. Panics after [`finalize_mpi`].
#[cfg(feature = "mpi")]
fn init_world() -> Option<(usize, usize)> {
    assert!(
        !MPI_FINALIZED.load(std::sync::atomic::Ordering::SeqCst),
        "ParallelContext::new after finalize_mpi: MPI cannot be initialized twice"
    );
    let cell = MPI_UNIVERSE.get_or_init(|| {
        let init_thread = std::thread::current().id();
        // Serialized, not rsmpi's default Single: the MPI entry points run
        // their body, collectives included, in the rank's rayon pool
        // (`with_rank_pool`), i.e. on a worker thread rather than the one
        // that called MPI_Init. One thread at a time, but not always the
        // main one, is exactly MPI_THREAD_SERIALIZED.
        std::sync::Mutex::new(
            mpi::initialize_with_threading(mpi::Threading::Serialized).map(|(universe, got)| {
                assert!(
                    matches!(got, mpi::Threading::Serialized | mpi::Threading::Multiple),
                    "the MPI library provides thread level {got:?}; ferric issues its \
                     collectives from a rayon worker and needs MPI_THREAD_SERIALIZED"
                );
                MpiUniverseHolder {
                    universe,
                    init_thread,
                }
            }),
        )
    });
    let initialized = cell.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    initialized.then(|| {
        *WORLD.get_or_init(|| {
            let w = SimpleCommunicator::world();
            (w.rank() as usize, w.size() as usize)
        })
    })
}

/// A context representing the parallel execution environment.
///
/// Handles both single-node (Rayon) and multi-node (MPI) parallelization.
/// Deliberately holds NO MPI object (only `rank`/`size`/`mpi_active`) so it is
/// `Send + Sync` and can be borrowed into rayon parallel regions. Obtain the
/// world communicator for a collective via `ParallelContext::world`. `Copy`,
/// so a config struct can carry the context it should stripe over.
#[derive(Debug, Clone, Copy)]
pub struct ParallelContext {
    /// Whether a real, multi-rank MPI world is active (feature on, initialized,
    /// size > 1). When false, [`world`](Self::world) returns `None` and every
    /// reduction path is a no-op — byte-identical to the serial engine.
    #[cfg(feature = "mpi")]
    mpi_active: bool,
    /// This process's MPI rank (0 without MPI).
    pub rank: usize,
    /// Number of MPI ranks (1 without MPI).
    pub size: usize,
}

impl ParallelContext {
    /// Create a new context. If the `mpi` feature is on, initializes MPI once
    /// per process and records this rank's rank/size.
    pub fn new() -> Self {
        #[cfg(feature = "mpi")]
        if let Some((rank, size)) = init_world() {
            return Self {
                mpi_active: size > 1,
                rank,
                size,
            };
        }

        Self {
            rank: 0,
            size: 1,
            #[cfg(feature = "mpi")]
            mpi_active: false,
        }
    }

    /// The world communicator (MPI_COMM_WORLD) for a collective, or `None` when
    /// there is no active multi-rank MPI world (single rank, or feature off).
    /// Reconstructed on demand — cheap, just wraps the global handle — and must
    /// only be called from a serial reduction point (NOT inside a rayon closure;
    /// the returned communicator is `!Send`, which is exactly why the context
    /// itself does not carry it).
    #[cfg(feature = "mpi")]
    pub fn world(&self) -> Option<SimpleCommunicator> {
        if self.mpi_active {
            Some(SimpleCommunicator::world())
        } else {
            None
        }
    }

    /// Construct a context for a SPECIFIC (rank, size) WITHOUT an active MPI
    /// world — the reduction paths are no-ops (`world()` is `None`). Used by
    /// tests to simulate rank sharding (build the per-rank partial and sum the
    /// partials by hand) without launching real MPI. Since the private
    /// `mpi_active` field can't be set via a struct literal from another crate,
    /// this is the supported way to make a rank/size-pinned context.
    pub fn for_rank(rank: usize, size: usize) -> Self {
        Self {
            rank,
            size,
            #[cfg(feature = "mpi")]
            mpi_active: false,
        }
    }

    /// Returns `true` if this is rank 0 (the root process).
    pub fn is_root(&self) -> bool {
        self.rank == 0
    }

    /// Contiguous aux-band `[p0, p1)` this rank owns when `n` items (aux
    /// functions) are striped across `size` ranks in balanced contiguous bands.
    ///
    /// The first `n % size` ranks get `⌈n/size⌉` items; the rest get `⌊n/size⌋`.
    /// Bands are DISJOINT and their union is exactly `[0, n)`, so summing each
    /// rank's band-restricted partial reproduces the full sum. With `size == 1`
    /// (or the `mpi` feature off) this is the full range `[0, n)`, so non-MPI /
    /// single-rank behavior is unchanged.
    ///
    /// Contiguous (not round-robin `i % size`) bands are used deliberately: the
    /// DF-JK B tensor is aux-major, so a contiguous aux band is a contiguous
    /// slice each rank can build and hold on its own — that is what makes the
    /// resident memory (not just the FLOPs) scale with rank count.
    pub fn aux_band(&self, n: usize) -> (usize, usize) {
        aux_band_for(n, self.rank, self.size)
    }

    /// Round-robin MPI rank striping of a flat work list: keep only the items
    /// whose index is congruent to this rank mod world size.
    ///
    /// This is a DISJOINT, COVERING partition of `items` — every index `i`
    /// lands on exactly one rank (`i % size == rank` for exactly one `rank` in
    /// `0..size`), and concatenating every rank's kept items (in original
    /// index order, which this preserves since `Vec::into_iter` is order-
    /// preserving) reproduces `items` exactly. Summing each rank's
    /// stripe-restricted partial therefore reproduces the full sum — the same
    /// property `aux_band` provides for contiguous bands, just round-robin
    /// instead of contiguous.
    ///
    /// Round-robin (not contiguous) striping is used here because the callers
    /// (direct J/K/JK Fock builders, LinK) stripe a canonical shell-*pair*
    /// list whose per-pair cost is wildly uneven (a pair's ket loop scales
    /// with its own screened partner count) — round-robin spreads that
    /// unevenness across ranks, where a contiguous band could hand one rank
    /// an unlucky run of expensive pairs.
    ///
    /// With `size == 1` (feature off, or a single rank), `idx % 1 == 0` is
    /// trivially true for every idx, so this is a no-op and the returned list
    /// is byte-identical to `items` — preserving single-rank/non-MPI
    /// behavior, and the thread-count/rank-count bit-identity invariant the
    /// direct builders rely on (see their `*_bit_identical_across_thread_counts`
    /// tests).
    pub fn stripe<T>(&self, items: Vec<T>) -> Vec<T> {
        let (rank, size) = (self.rank, self.size);
        items
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| idx % size == rank)
            .map(|(_, item)| item)
            .collect()
    }

    /// How many rayon worker threads THIS rank should use, given how many
    /// sibling ranks share its node.
    ///
    /// See [`threads_per_rank`] for the policy and [`local_ranks_per_node`] for
    /// how the local rank count is detected. This is the method form: it reads
    /// the launcher's environment and this machine's physical core count.
    ///
    /// This is a RECOMMENDATION, not an enforcement — nothing here touches the
    /// global rayon pool. The caller decides what to do with it (build a
    /// bounded pool, pass it to `ThreadPoolBuilder::num_threads`, …). Keeping
    /// it a pure query is what makes it testable without an MPI launcher and
    /// what keeps a single-rank run byte-identical: at 1 local rank the answer
    /// is simply "every physical core", which is what an unbounded rayon pool
    /// would already have used on a 1-socket box.
    pub fn rayon_threads(&self) -> usize {
        threads_per_rank(local_ranks_per_node(), physical_cores())
    }

    /// Run `f` inside a rayon pool sized for this rank (see
    /// [`Self::rayon_threads`]), propagating a pool-build failure as
    /// [`crate::FerricError::Libint`]. MPI entry points run their whole body in it so
    /// `np` ranks on one node do not each spawn a full-width pool.
    pub fn with_rank_pool<F, R>(&self, f: F) -> Result<R, crate::FerricError>
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.rayon_threads())
            .build()
            .map_err(|e| {
                crate::FerricError::Libint(format!("rank-aware rayon pool build failed: {e}"))
            })?;
        Ok(crate::exec::in_pool(&pool, f))
    }

    /// All-reduce-sum `data` in place across the active MPI world. No-op when
    /// there is no multi-rank world (or the `mpi` feature is off).
    ///
    /// The feature gate lives here, next to `world()`, so a downstream
    /// crate cannot compile the reduction out by leaving its own `mpi` feature
    /// off. Every rank must pass the same length in the same element order;
    /// an `ndarray` goes through [`Self::all_reduce_sum_array`], which takes
    /// care of the layout. Call it from a serial reduction point only (see
    /// `world()`).
    ///
    /// The reduction is IN PLACE (`MPI_IN_PLACE`): MPI reads and writes `data`
    /// itself, so no second buffer of `data.len()` is allocated or copied
    /// back. The sum is MPI's own `MPI_SUM` over the same communicator as a
    /// two-buffer `MPI_Allreduce`, and gives the same bits (pinned by the
    /// `mpi_reduce_in_place` test). Lengths above `i32::MAX` (MPI's count
    /// type) go in consecutive chunks; see [`Self::all_reduce_sum_in_chunks`].
    pub fn all_reduce_sum(&self, data: &mut [f64]) {
        self.all_reduce_sum_in_chunks(data, i32::MAX as usize);
    }

    /// [`Self::all_reduce_sum`] in consecutive chunks of at most `max_count`
    /// elements (clamped to `1..=i32::MAX`), one in-place `MPI_Allreduce`
    /// each. Every rank must pass the same length and `max_count`. Public
    /// so the chunk edges are testable at small sizes; callers want
    /// [`Self::all_reduce_sum`].
    #[doc(hidden)]
    pub fn all_reduce_sum_in_chunks(&self, data: &mut [f64], max_count: usize) {
        #[cfg(feature = "mpi")]
        if let Some(world) = self.world() {
            use mpi::collective::SystemOperation;
            use mpi::datatype::Equivalence;
            use mpi::raw::AsRaw;

            unsafe extern "C" {
                /// `MPI_IN_PLACE` from the linked library's own `mpi.h`
                /// (`src/mpi_in_place.c`); rsmpi 0.8 does not expose it.
                fn ferric_mpi_in_place() -> *mut std::ffi::c_void;
            }

            let max_count = max_count.clamp(1, i32::MAX as usize);
            for chunk in data.chunks_mut(max_count) {
                let count = std::ffi::c_int::try_from(chunk.len())
                    .expect("chunk length is clamped to i32::MAX");
                // SAFETY: MPI_Allreduce with sendbuf = MPI_IN_PLACE reads its
                // input from and writes its result to recvbuf. `chunk` is an
                // exclusively borrowed, initialized run of `count` f64 for the
                // whole (blocking) call, matched by the MPI_DOUBLE datatype
                // (`f64::equivalent_datatype`); nothing else aliases it. The
                // communicator is MPI_COMM_WORLD, valid while the parked
                // Universe lives, and we are at a serial reduction point (see
                // `world()`), as MPI_THREAD_SERIALIZED requires. Its error
                // handler is MPI_ERRORS_ARE_FATAL, so a failure aborts rather
                // than returning; the code is checked anyway.
                let rc = unsafe {
                    mpi::ffi::MPI_Allreduce(
                        ferric_mpi_in_place(),
                        chunk.as_mut_ptr().cast(),
                        count,
                        f64::equivalent_datatype().as_raw(),
                        SystemOperation::sum().as_raw(),
                        world.as_raw(),
                    )
                };
                assert_eq!(rc, 0, "in-place MPI_Allreduce returned error code {rc}");
            }
        }
        #[cfg(not(feature = "mpi"))]
        let _ = (data, max_count);
    }

    /// `(max, min)` of `value` over the ranks. With nothing to reduce
    /// ([`Self::reduces`] false) both are `value`. Same call-site rule as
    /// [`Self::all_reduce_sum`].
    pub fn all_reduce_extremes(&self, value: f64) -> (f64, f64) {
        #[cfg_attr(not(feature = "mpi"), allow(unused_mut))]
        let (mut hi, mut lo) = (value, value);
        #[cfg(feature = "mpi")]
        if let Some(world) = self.world() {
            use mpi::collective::SystemOperation;
            use mpi::traits::CommunicatorCollectives;
            world.all_reduce_into(
                std::slice::from_ref(&value),
                std::slice::from_mut(&mut hi),
                SystemOperation::max(),
            );
            world.all_reduce_into(
                std::slice::from_ref(&value),
                std::slice::from_mut(&mut lo),
                SystemOperation::min(),
            );
        }
        (hi, lo)
    }

    /// Whether [`Self::all_reduce_sum`] reduces anything: true only with the
    /// `mpi` feature and a multi-rank world behind this context.
    pub fn reduces(&self) -> bool {
        #[cfg(feature = "mpi")]
        {
            self.world().is_some()
        }
        #[cfg(not(feature = "mpi"))]
        {
            false
        }
    }

    /// [`Self::all_reduce_sum`] over an array in LOGICAL (row-major) element
    /// order, whatever its memory layout: a standard-layout array is reduced
    /// in place, any other through a standard-layout copy. With nothing to
    /// reduce ([`Self::reduces`] false) the array is not touched, so no
    /// layout can make this fail.
    ///
    /// The copy is kept on purpose for every non-standard layout, a
    /// contiguous column-major one included: reducing such an array in its
    /// MEMORY order would be right only if every rank's array had the same
    /// strides, which nothing here can check without another collective.
    /// The SCF's reduced matrices (J, K, `d_P`, the RI-MP2 `g_i`) are built
    /// standard-layout, so they take the in-place branch and copy nothing.
    pub fn all_reduce_sum_array<S, D>(&self, a: &mut ndarray::ArrayBase<S, D>)
    where
        S: ndarray::DataMut<Elem = f64>,
        D: ndarray::Dimension,
    {
        if !self.reduces() {
            return;
        }
        if let Some(data) = a.as_slice_mut() {
            self.all_reduce_sum(data);
            return;
        }
        let mut flat: Vec<f64> = a.iter().copied().collect();
        self.all_reduce_sum(&mut flat);
        for (v, x) in a.iter_mut().zip(flat) {
            *v = x;
        }
    }
}

/// Threads each rank should take when `local_ranks` ranks share a node with
/// `physical_cores` physical cores.
///
/// ## Why this exists
///
/// Nothing previously derived the rayon pool width from the local rank count,
/// so `mpirun -np 4` spawned FOUR full-width rayon pools on the SAME cores —
/// 4× oversubscription. That is the same hazard class [`crate::blas_threads`]
/// documents for rayon × OpenBLAS (a *product* of threads, 3–5× slowdown),
/// just with MPI ranks as the outer factor instead of BLAS. A hybrid
/// rank×thread decomposition only pays off if the product is bounded, so the
/// pool width has to come from the local rank count.
///
/// ## Policy (stated, not an accident of integer division)
///
/// `threads = max(1, floor(physical_cores / local_ranks))`.
///
/// * **Floor, not round or ceil.** `ranks × threads <= physical_cores` is the
///   invariant worth keeping; rounding up breaks it. On 6 cores with 4 ranks
///   the answer is `floor(6/4) = 1`, so 4 ranks × 1 thread = 4 cores used and
///   2 left IDLE. Deliberately: 4 ranks × 2 threads would be 8 threads on 6
///   cores, and reintroducing oversubscription to chase 2 idle cores trades a
///   bounded loss (33% idle) for an unbounded one (contention). A caller who
///   wants the remainder must hand out uneven widths itself; this function
///   returns ONE number that is correct for EVERY rank, which is what makes it
///   safe to call independently on each rank with no collective agreement.
/// * **Floored at 1.** More local ranks than cores (`local_ranks > cores`) is
///   already oversubscribed at the RANK level — the launcher did that, not us —
///   and returning 0 would build an empty/defaulted rayon pool, which rayon
///   interprets as "use all cores" and would make the oversubscription
///   dramatically worse. 1 is the least-bad answer.
/// * **PHYSICAL cores, not logical.** See [`physical_cores`]. Sizing to
///   SMT siblings hands each rank threads that share an execution unit, which
///   for the GEMM-bound work in RI-MP2 is contention, not parallelism.
/// * **`local_ranks == 0` is treated as 1** (defensive; a launcher reporting 0
///   is nonsense, and the single-rank answer is the safe interpretation).
///
/// ## Single-rank invariant
///
/// `threads_per_rank(1, c) == c` for every `c >= 1`. A non-MPI run, a
/// `-np 1` run, and a feature-off build therefore all get the full core count
/// — exactly the unbounded-pool width they had before this function existed.
/// Pinned by `threads_per_rank_single_rank_is_all_cores`.
pub fn threads_per_rank(local_ranks: usize, physical_cores: usize) -> usize {
    let local_ranks = local_ranks.max(1);
    let physical_cores = physical_cores.max(1);
    (physical_cores / local_ranks).max(1)
}

/// Number of MPI ranks sharing THIS node ("local size"), or 1 when not under a
/// recognized launcher.
///
/// **Local, not world.** World size is the wrong number: 8 ranks spread over 4
/// nodes is 2 ranks per node, and sizing the pool to 8 would leave 3/4 of each
/// node idle. Only the ranks that actually contend for THIS node's cores
/// matter. (On this project's single-node box the two happen to coincide, which
/// is exactly why it would be easy to get wrong and never notice.)
///
/// Launcher variables, in precedence order:
///
/// * `OMPI_COMM_WORLD_LOCAL_SIZE` — Open MPI (what ferric uses; 4.1.6 here).
/// * `MV2_COMM_WORLD_LOCAL_SIZE` — MVAPICH2.
/// * `MPI_LOCALNRANKS` — MPICH / Hydra.
/// * `SLURM_NTASKS_PER_NODE` — Slurm's `srun` when it launches ranks directly
///   (no `mpirun` in between), so none of the above are set.
///
/// **Fallback is 1, deliberately.** An unrecognized launcher yields the
/// single-rank answer, i.e. the full-width pool ferric used before — the
/// pre-existing behavior, which is at worst as oversubscribed as today and
/// never worse. The alternative (guessing from world size, or from the number
/// of sibling processes) would silently NARROW the pool on a machine where the
/// guess is wrong, turning a missing env var into a performance regression on
/// runs that have nothing to do with MPI.
pub fn local_ranks_per_node() -> usize {
    local_ranks_per_node_with(|k| std::env::var(k).ok())
}

/// [`local_ranks_per_node`] with an injected env lookup — the testable core.
///
/// Same injection rationale as [`crate::blas_threads::opt_in_blas_threads_with`]:
/// the process environment is global and the test harness is multi-threaded, so
/// a `set_var`-based test races every other test in the binary.
#[doc(hidden)]
pub fn local_ranks_per_node_with(get: impl Fn(&str) -> Option<String>) -> usize {
    local_ranks_hint_with(get).unwrap_or(1)
}

/// The node-local rank count the first launcher variable that parses as a
/// positive count gives, `None` when none does (unset, or garbage such as
/// Slurm's heterogeneous `"4,2"`). [`local_ranks_per_node_with`] falls back
/// to 1 on `None`; a caller that must tell "no hint" from a parsed 1 reads
/// this instead.
#[doc(hidden)]
pub fn local_ranks_hint_with(get: impl Fn(&str) -> Option<String>) -> Option<usize> {
    const LOCAL_SIZE_VARS: [&str; 4] = [
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MV2_COMM_WORLD_LOCAL_SIZE",
        "MPI_LOCALNRANKS",
        "SLURM_NTASKS_PER_NODE",
    ];
    for key in LOCAL_SIZE_VARS {
        if let Some(v) = get(key) {
            // Garbage parses to nothing and we fall through to the next var /
            // the default. A thread count is a performance knob, not a
            // result-affecting one, so a malformed value must degrade rather
            // than abort a converged run (the same exception class
            // `blas_threads::BLAS_THREADS` documents). Note SLURM_NTASKS_PER_NODE
            // can carry a comma list ("4,2") on heterogeneous allocations; the
            // parse fails on that and we fall back to 1 rather than guess.
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    return Some(n);
                }
            }
        }
    }
    None
}

/// Whether this process prints what is said once a node: the first of the ranks
/// that share it, by the launcher's node-local rank, or every process no
/// launcher numbers.
pub fn speaks_for_node() -> bool {
    speaks_for_node_with(|k| std::env::var(k).ok())
}

/// [`speaks_for_node`] with an injected env lookup.
#[doc(hidden)]
pub fn speaks_for_node_with(get: impl Fn(&str) -> Option<String>) -> bool {
    const LOCAL_RANK_VARS: [&str; 4] = [
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "SLURM_LOCALID",
    ];
    LOCAL_RANK_VARS
        .iter()
        .find_map(|k| get(k)?.trim().parse::<usize>().ok())
        .is_none_or(|rank| rank == 0)
}

/// Physical core count of this machine (SMT siblings collapsed), falling back
/// to the logical count when topology is unreadable.
///
/// **Why physical.** On the 6-core / 12-thread box this was written for,
/// `std::thread::available_parallelism()` reports 12. Sizing a rank×thread grid
/// to 12 makes `2 ranks × 6 threads` look like "all cores" when it is really 2
/// ranks × 6 HYPERTHREADS on 6 physical cores — the two threads in a pair share
/// one set of execution units, so for the BLAS3-bound GEMMs in RI-MP2 the
/// second thread mostly adds contention. Worse, it makes an SMT effect
/// indistinguishable from a hybrid-decomposition effect in any measurement.
///
/// Derived from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`:
/// each online CPU reports the set of logical CPUs sharing its physical core,
/// so the number of DISTINCT sibling sets is the physical core count. This is
/// the same information `lscpu` computes "Core(s) per socket × Socket(s)" from.
///
/// Fallbacks, in order: sysfs topology → `available_parallelism()` (logical) →
/// 1. The logical fallback is intentionally NOT halved: on a machine without
/// SMT that would waste half the box, and we cannot tell the two cases apart
/// without the topology we just failed to read.
pub fn physical_cores() -> usize {
    if let Some(n) = physical_cores_from_sysfs("/sys/devices/system/cpu") {
        return n;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// [`physical_cores`] with an injected sysfs root — the testable core. Returns
/// `None` when the topology is unreadable (non-Linux, container without sysfs,
/// or a kernel that does not export `thread_siblings_list`), so the caller can
/// apply its documented fallback chain.
#[doc(hidden)]
pub fn physical_cores_from_sysfs(cpu_root: &str) -> Option<usize> {
    let entries = std::fs::read_dir(cpu_root).ok()?;
    let mut sibling_sets: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Only cpuN directories; skip cpuidle/cpufreq/etc.
        if !name.starts_with("cpu")
            || !name[3..].chars().all(|c| c.is_ascii_digit())
            || name.len() == 3
        {
            continue;
        }
        let path = entry.path().join("topology/thread_siblings_list");
        // An OFFLINE cpu has no topology/ dir — read failure just skips it,
        // which is correct: an offline SMT sibling is not a core we can use.
        if let Ok(list) = std::fs::read_to_string(&path) {
            // e.g. "0,6" (SMT pair) or "3" (no SMT). The string is canonical
            // per core — every sibling reports the SAME list — so counting
            // distinct strings counts distinct physical cores.
            sibling_sets.insert(list.trim().to_string());
        }
    }
    if sibling_sets.is_empty() {
        None
    } else {
        Some(sibling_sets.len())
    }
}

/// The MPI world size the launcher announces in the environment, before
/// `MPI_Init`: `OMPI_COMM_WORLD_SIZE` (Open MPI), `MV2_COMM_WORLD_SIZE`
/// (MVAPICH2), `PMI_SIZE` (MPICH / Hydra, Slurm PMI), in that order; `None`
/// when none parses as a positive count.
#[doc(hidden)]
pub fn world_ranks_hint_with(get: impl Fn(&str) -> Option<String>) -> Option<usize> {
    ["OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE", "PMI_SIZE"]
        .into_iter()
        .filter_map(|k| get(k)?.trim().parse::<usize>().ok())
        .find(|&n| n >= 1)
}

/// What sizes this rank's threads (see [`plan_rank_threads`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankThreadInputs {
    /// MPI world size (1 outside a multi-rank launch).
    pub world_ranks: usize,
    /// Ranks sharing this node ([`local_ranks_per_node`]).
    pub local_ranks: usize,
    /// Physical cores of the node ([`physical_cores`]).
    pub physical_cores: usize,
    /// Physical cores in this process's CPU affinity mask, `None` when it
    /// cannot be read ([`affinity_physical_cores`]).
    pub affinity_cores: Option<usize>,
    /// `RAYON_NUM_THREADS` when the user set it: `Some(0)` is rayon's "the
    /// default", a value that does not parse is `Some(0)` too.
    pub explicit_threads: Option<usize>,
    /// `FERRIC_BLAS_THREADS` when the user set it to a positive count
    /// ([`crate::blas_threads::env_serial_blas_threads_with`]).
    pub explicit_blas_threads: Option<usize>,
}

/// The CLI's decision for this rank's threads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RankThreadPlan {
    /// The pool width to install, `None` to leave rayon's own default (or the
    /// user's `RAYON_NUM_THREADS`) alone.
    pub threads: Option<usize>,
    /// The rank's serial-section BLAS width (`None`: rayon's own default
    /// width, unknown here), which its `FERRIC_BLAS_THREADS` warning is about.
    /// Not applied from here: the serial sections resolve the same figure from
    /// the same sources
    /// ([`crate::blas_threads::opt_in_blas_threads`]: `FERRIC_BLAS_THREADS`,
    /// else the rayon pool's width, which is `threads`).
    pub serial_blas_threads: Option<usize>,
    /// Warnings for rank 0 to print: the CPU affinity the launcher gave this
    /// rank is narrower than the threads it would run; the ranks' explicit
    /// serial-section widths add up to more than the node's physical cores.
    pub warnings: Vec<String>,
}

/// Threads for one rank of a multi-rank MPI launch, and whether the
/// launcher's core binding or the user's BLAS width is in the way. A pure
/// function of its inputs.
///
/// * One rank (`world_ranks <= 1`, a plain run or `mpirun -np 1`): nothing
///   changes, the plan is empty.
/// * An explicit `RAYON_NUM_THREADS` always wins (`threads` stays `None`).
///   When it exceeds the physical cores in this rank's affinity mask the
///   threads share those cores, and the plan warns.
/// * Otherwise `threads = threads_per_rank(local_ranks, physical_cores)`,
///   capped to the physical cores in the affinity mask, with a warning when
///   the cap bites. Open MPI binds each rank to one core by default at 2
///   ranks (`--bind-to core`), so without `--bind-to none` the planned width
///   would put every thread of a rank on one core.
/// * `serial_blas_threads` is the rank's rayon width (the planned `threads`,
///   or a positive `RAYON_NUM_THREADS`), so serial sections stay within the
///   rank's threads. An explicit `FERRIC_BLAS_THREADS` wins, with a warning
///   when `local_ranks` times it exceeds the node's physical cores. `None`
///   (OpenBLAS's pool left alone) only for `RAYON_NUM_THREADS=0` without
///   `FERRIC_BLAS_THREADS`: rayon's own default width is not known here.
pub fn plan_rank_threads(i: RankThreadInputs) -> RankThreadPlan {
    if i.world_ranks <= 1 {
        return RankThreadPlan::default();
    }
    let fix = |t: usize| {
        format!(
            "launch with `mpirun --bind-to none` (or `--map-by slot:PE={t}`) so each rank's \
             threads get cores of their own"
        )
    };
    let share = threads_per_rank(i.local_ranks, i.physical_cores);
    let mut warnings = Vec::new();
    // (the pool width to install, the rank's rayon width when known)
    let (threads, rayon_width) = if let Some(n) = i.explicit_threads {
        if let Some(a) = i.affinity_cores.filter(|&a| n > a) {
            warnings.push(format!(
                "[ferric] warning: RAYON_NUM_THREADS={n}, but the launcher bound this rank to \
                 {a} physical core(s), so its {n} threads share them; {}",
                fix(n)
            ));
        }
        (None, (n > 0).then_some(n))
    } else {
        let t = match i.affinity_cores {
            Some(a) if a.max(1) < share => {
                let a = a.max(1);
                warnings.push(format!(
                    "[ferric] warning: the launcher bound this rank to {a} physical core(s); \
                     running {a} rayon thread(s) per rank instead of {share} ({} ranks on \
                     {} physical cores); {}",
                    i.local_ranks,
                    i.physical_cores,
                    fix(share)
                ));
                a
            }
            _ => share,
        };
        (Some(t), Some(t))
    };
    let serial_blas_threads = match i.explicit_blas_threads {
        Some(n) => {
            let ranks = i.local_ranks.max(1);
            if ranks * n > i.physical_cores {
                warnings.push(format!(
                    "[ferric] warning: FERRIC_BLAS_THREADS={n}, so the {ranks} ranks on this \
                     node run up to {} BLAS threads at once in serial sections on {} physical \
                     cores; unset it (each rank then uses its rayon width) or set it to at \
                     most {share}",
                    ranks * n,
                    i.physical_cores
                ));
            }
            Some(n)
        }
        None => rayon_width,
    };
    RankThreadPlan {
        threads,
        serial_blas_threads,
        warnings,
    }
}

/// [`plan_rank_threads`] for this process: the launcher's environment, the
/// node's physical cores, this process's affinity mask, `RAYON_NUM_THREADS`
/// and `FERRIC_BLAS_THREADS`. Reads the environment only, not MPI, so it can
/// run before `MPI_Init` and before any thread starts (the global rayon pool
/// is sized from it). A build without the `mpi` feature always gets the empty
/// plan: its ranks, if launched by `mpirun`, are independent processes.
pub fn rank_thread_plan() -> RankThreadPlan {
    if !MPI_ENABLED {
        return RankThreadPlan::default();
    }
    let get = |k: &str| std::env::var(k).ok();
    let world_ranks = world_ranks_hint_with(get).unwrap_or(1);
    if world_ranks <= 1 {
        return RankThreadPlan::default();
    }
    plan_rank_threads(RankThreadInputs {
        world_ranks,
        local_ranks: local_ranks_per_node(),
        physical_cores: physical_cores(),
        affinity_cores: affinity_physical_cores(),
        explicit_threads: std::env::var("RAYON_NUM_THREADS")
            .ok()
            .map(|v| v.trim().parse::<usize>().unwrap_or(0)),
        explicit_blas_threads: crate::blas_threads::env_serial_blas_threads_with(get),
    })
}

/// Physical cores in this process's CPU affinity mask (`sched_getaffinity`,
/// SMT siblings collapsed through sysfs as in [`physical_cores`]); `None` off
/// Linux or when the mask cannot be read. An SMT pair counts once: a rank
/// bound to one core sees two logical CPUs and gets one thread's worth.
pub fn affinity_physical_cores() -> Option<usize> {
    let cpus = affinity_cpus()?;
    physical_cores_in("/sys/devices/system/cpu", &cpus).or(Some(cpus.len()))
}

/// The logical CPUs in this process's affinity mask (Linux).
#[cfg(target_os = "linux")]
fn affinity_cpus() -> Option<Vec<usize>> {
    // SAFETY: `cpu_set_t` is a plain bitmask, valid all-zero.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: the call fills `set`, whose size is passed with it.
    let rc =
        unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    if rc != 0 {
        return None;
    }
    let cpus: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
        // SAFETY: `cpu` is below CPU_SETSIZE, the size of `set`.
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
        .collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// No affinity mask is read off Linux.
#[cfg(not(target_os = "linux"))]
fn affinity_cpus() -> Option<Vec<usize>> {
    None
}

/// Distinct physical cores among the logical CPUs `cpus`, from
/// `<cpu_root>/cpuN/topology/thread_siblings_list`; `None` when none of them
/// has a readable topology. The testable core of
/// [`affinity_physical_cores`].
#[doc(hidden)]
pub fn physical_cores_in(cpu_root: &str, cpus: &[usize]) -> Option<usize> {
    let sets: std::collections::BTreeSet<String> = cpus
        .iter()
        .filter_map(|cpu| {
            std::fs::read_to_string(format!("{cpu_root}/cpu{cpu}/topology/thread_siblings_list"))
                .ok()
                .map(|s| s.trim().to_string())
        })
        .collect();
    (!sets.is_empty()).then_some(sets.len())
}

/// Pure balanced contiguous partition: item range `[p0, p1)` for `rank` of
/// `size` over `n` items. First `n % size` ranks get one extra item. Extracted
/// as a free function so it is unit-testable without an MPI context.
pub fn aux_band_for(n: usize, rank: usize, size: usize) -> (usize, usize) {
    let size = size.max(1);
    let base = n / size;
    let rem = n % size;
    // Ranks [0, rem) get base+1; ranks [rem, size) get base.
    let p0 = rank * base + rank.min(rem);
    let count = base + if rank < rem { 1 } else { 0 };
    (p0, p0 + count)
}

impl ParallelContext {
    /// Run a task only on the root process.
    pub fn root_only<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        if self.is_root() {
            Some(f())
        } else {
            None
        }
    }

    /// Check if a global interrupt (SIGINT) has been requested.
    pub fn check_interrupted(&self) -> Result<(), crate::FerricError> {
        if crate::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
            Err(crate::FerricError::Libint("Interrupted by user".into()))
        } else {
            Ok(())
        }
    }
}

/// Typed collectives beyond the all-reduce: a root broadcast and a ragged
/// all-to-all. Same call-site rule as [`ParallelContext::all_reduce_sum`]:
/// serial points only, same order on every rank, never inside a rayon worker.
impl ParallelContext {
    /// Overwrite `data` on every rank with rank 0's values. No-op without a
    /// multi-rank world. Every rank must pass the same length.
    ///
    /// The tool for state every rank must hold BIT-IDENTICALLY (a reference
    /// SCF's orbitals, a factored metric): an all-reduce can round
    /// differently per rank, and a recomputed factor can take a different
    /// LAPACK path, while a broadcast copies bytes.
    pub fn broadcast_from_root(&self, data: &mut [f64]) {
        #[cfg(feature = "mpi")]
        if let Some(world) = self.world() {
            use mpi::traits::{Communicator, Root};
            world.process_at_rank(0).broadcast_into(data);
        }
        #[cfg(not(feature = "mpi"))]
        let _ = data;
    }

    /// Ragged all-to-all: `send` is the concatenation of this rank's messages
    /// to ranks `0..size` (`send_counts[s]` values for rank `s`, in order).
    /// Returns `(recv, offsets)`: the message from rank `r` is
    /// `recv[offsets[r]..offsets[r + 1]]`. Receive sizes travel first (one
    /// fixed-size all-to-all), so a receiver needs no prior knowledge of them.
    /// Without a multi-rank world only the message to this rank itself is
    /// delivered (for `size == 1`: `send` back unchanged); the others are
    /// dropped, which is what a pinned [`Self::for_rank`] context simulates.
    ///
    /// Errors on EVERY rank, before any data moves, when any rank's counts are
    /// not one per rank summing to its send length, or when a count or
    /// displacement does not fit MPI's `int` (nothing here splits a message):
    /// the ranks vote on each check ([`Self::all_true`]) so none enters an
    /// exchange the others left. A pinned context has no world to vote with:
    /// its checks are its own.
    pub fn all_to_all_v(
        &self,
        send: &[f64],
        send_counts: &[usize],
    ) -> Result<(Vec<f64>, Vec<usize>), crate::FerricError> {
        const OP: &str = "all_to_all_v";
        let size = self.size.max(1);
        self.agree(OP, check_counts(send.len(), send_counts, size))?;
        #[cfg(feature = "mpi")]
        if let Some(world) = self.world() {
            let recv_counts = exchange_counts(&world, send_counts);
            let ints = self.agree(OP, mpi_counts(send_counts, &recv_counts, count_limit()))?;
            let mut recv = vec![0.0_f64; ints.recv_total];
            alltoallv(
                &world,
                (send, &ints.send.0[..], &ints.send.1[..]),
                (&mut recv[..], &ints.recv.0[..], &ints.recv.1[..]),
            );
            let mut offsets: Vec<usize> = ints.recv.1.iter().map(|&d| d as usize).collect();
            offsets.push(ints.recv_total);
            return Ok((recv, offsets));
        }
        let me = self.rank.min(size - 1);
        let start: usize = send_counts[..me].iter().sum();
        let own = send[start..start + send_counts[me]].to_vec();
        let mut offsets = vec![0usize; size + 1];
        for o in offsets.iter_mut().skip(me + 1) {
            *o = own.len();
        }
        Ok((own, offsets))
    }
}

impl Default for ParallelContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Collectives the distributed pair-major RI-JK tensor needs (`ferric_scf::df_pair`):
/// agreeing on a route, replicating rank 0's metric factor and the set-up exchange.
impl ParallelContext {
    /// Whether `local` holds on EVERY rank (a logical AND); `local` itself
    /// with nothing to reduce. The way ranks agree on a route each decided
    /// alone, so none enters a collective the others skip. One stage-tagged
    /// vote ([`crate::rank_agree::tagged_counts`]): a rank voting at another
    /// `stage` (a mis-paired collective) panics on every rank. Same call-site
    /// rule as [`Self::all_reduce_sum`].
    pub fn all_true(&self, local: bool, stage: &str) -> bool {
        crate::rank_agree::tagged_counts(self, [!local, false], stage)[0] == 0
    }

    /// [`Self::all_true`] with a mis-paired vote returned as an error (the
    /// same error on every rank, which stay in lockstep) instead of a panic:
    /// for a caller that hands the mis-pairing to a user, as the Python
    /// `MpiWorld.barrier` / `MpiWorld.all_true` do.
    pub fn try_all_true(&self, local: bool, stage: &str) -> Result<bool, crate::FerricError> {
        crate::rank_agree::try_tagged_counts(self, [!local, false], stage).map(|c| c[0] == 0)
    }

    /// One `MPI_Alltoallv`: `send` holds, back to back in rank order, the
    /// `send_counts[r]` values for each rank `r`; the result holds, back to
    /// back in rank order, the `recv_counts[s]` values each rank `s` sent
    /// here. With nothing to reduce the context is its own only peer, so the
    /// result is `send` itself (the counts must then be one entry each and
    /// equal). Every count and running total must fit an MPI `int`; a larger
    /// exchange is refused before any rank sends. Same call-site rule as
    /// [`Self::all_reduce_sum`].
    ///
    /// In a multi-rank world both count vectors must hold one entry per rank,
    /// the send counts must sum to `send.len()`, and each `recv_counts[s]`
    /// must equal what rank `s` sends here (checked with one small all-to-all
    /// of the counts); the ranks vote on every check ([`Self::all_true`])
    /// before any receive buffer exists, so one rank's bad input is an error
    /// on every rank, never a rank left alone in the exchange or a mismatched
    /// pair inside it.
    pub fn all_to_all_varcount(
        &self,
        send: Vec<f64>,
        send_counts: &[usize],
        recv_counts: &[usize],
    ) -> Result<Vec<f64>, crate::FerricError> {
        const OP: &str = "all_to_all_varcount";
        #[cfg(feature = "mpi")]
        if let Some(world) = self.world() {
            let shape = check_counts(send.len(), send_counts, self.size).and_then(|()| {
                if recv_counts.len() == self.size {
                    Ok(())
                } else {
                    Err(format!(
                        "{} receive counts for {} ranks",
                        recv_counts.len(),
                        self.size
                    ))
                }
            });
            self.agree(OP, shape)?;
            let peer_sends = exchange_counts(&world, send_counts);
            let local = check_pairing(recv_counts, &peer_sends)
                .and_then(|()| mpi_counts(send_counts, recv_counts, count_limit()));
            let ints = self.agree(OP, local)?;
            let mut recv = crate::memory::vec_zeros_huge_paged(ints.recv_total);
            alltoallv(
                &world,
                (&send[..], &ints.send.0[..], &ints.send.1[..]),
                (&mut recv[..], &ints.recv.0[..], &ints.recv.1[..]),
            );
            return Ok(recv);
        }
        // No world to vote with: the local checks, as documented. One rank
        // is its own only peer: one count per side.
        let one_rank_shape = self.size > 1 || send_counts.len() == 1;
        if !one_rank_shape
            || send_counts.len() != recv_counts.len()
            || checked_total(send_counts) != Some(send.len())
        {
            return Err(crate::FerricError::General(format!(
                "{OP}: {} send counts summing to {} for {} values, {} receive counts",
                send_counts.len(),
                shown_total(send_counts),
                send.len(),
                recv_counts.len()
            )));
        }
        if send_counts != recv_counts {
            return Err(crate::FerricError::General(format!(
                "{OP}: one rank must send what it receives"
            )));
        }
        Ok(send)
    }

    /// Agree on a check each rank made alone (one [`Self::all_true`]), so a
    /// rank whose own input is bad does not return while its peers go on into
    /// an exchange: `Ok` on every rank iff `local` is `Ok` on every rank.
    /// Otherwise every rank errs: with its own reason, or, where its own input
    /// was fine, saying a peer refused. Without a world (one rank, the `mpi`
    /// feature off, or a pinned [`Self::for_rank`] context) there is no one to
    /// vote with and the verdict is `local`'s. Same call-site rule as
    /// [`Self::all_reduce_sum`]: every rank must reach it.
    fn agree<T>(&self, op: &str, local: Result<T, String>) -> Result<T, crate::FerricError> {
        let everywhere = self.all_true(local.is_ok(), op);
        match local {
            Err(why) => Err(crate::FerricError::General(format!("{op}: {why}"))),
            Ok(_) if !everywhere => Err(crate::FerricError::General(format!(
                "{op}: refused on every rank: another rank's arguments are invalid"
            ))),
            Ok(v) => Ok(v),
        }
    }
}

/// `counts`' sum, `None` past `usize::MAX`.
fn checked_total(counts: &[usize]) -> Option<usize> {
    counts.iter().try_fold(0usize, |a, &c| a.checked_add(c))
}

/// [`checked_total`] for an error message.
fn shown_total(counts: &[usize]) -> String {
    checked_total(counts).map_or_else(|| "more than usize::MAX".into(), |t| t.to_string())
}

/// Each `recv_counts[s]` equals `peer_sends[s]`, what rank `s` sends here:
/// `MPI_Alltoallv` needs every pair of ranks to agree on the amount, and a
/// mismatch truncates, hangs or leaves stale values depending on the MPI.
#[cfg(any(test, feature = "mpi"))]
fn check_pairing(recv_counts: &[usize], peer_sends: &[usize]) -> Result<(), String> {
    match recv_counts
        .iter()
        .zip(peer_sends)
        .enumerate()
        .find(|(_, (r, p))| r != p)
    {
        None => Ok(()),
        Some((s, (r, p))) => Err(format!(
            "this rank expects {r} values from rank {s}, which sends {p}"
        )),
    }
}

/// What every rank sends here, given what this rank sends each (one
/// fixed-size all-to-all of the counts). `send_counts` must hold one entry
/// per rank on every rank: vote on that first.
#[cfg(feature = "mpi")]
fn exchange_counts(world: &mpi::topology::SimpleCommunicator, send_counts: &[usize]) -> Vec<usize> {
    use mpi::traits::CommunicatorCollectives;
    let s: Vec<u64> = send_counts.iter().map(|&c| c as u64).collect();
    let mut r = vec![0u64; s.len()];
    world.all_to_all_into(&s[..], &mut r[..]);
    r.into_iter().map(|v| v as usize).collect()
}

/// One count per rank, summing (without overflow) to the `len` values sent.
fn check_counts(len: usize, counts: &[usize], ranks: usize) -> Result<(), String> {
    if counts.len() == ranks && checked_total(counts) == Some(len) {
        return Ok(());
    }
    Err(format!(
        "{} counts summing to {} for {ranks} ranks and {len} values",
        counts.len(),
        shown_total(counts)
    ))
}

/// Both sides of one `MPI_Alltoallv` as MPI `int`s: `(counts, displacements)`
/// per side, and the receive total.
#[cfg(any(test, feature = "mpi"))]
#[derive(Debug, PartialEq)]
struct MpiCounts {
    send: (Vec<i32>, Vec<i32>),
    recv: (Vec<i32>, Vec<i32>),
    recv_total: usize,
}

/// `counts` and their running displacements as MPI `int`s, and their total,
/// if every count, displacement and the total are at most `limit` (itself at
/// most `i32::MAX`).
#[cfg(any(test, feature = "mpi"))]
fn mpi_ints(counts: &[usize], limit: usize) -> Option<(Vec<i32>, Vec<i32>, usize)> {
    let limit = limit.min(i32::MAX as usize);
    let (mut c, mut d) = (
        Vec::with_capacity(counts.len()),
        Vec::with_capacity(counts.len()),
    );
    let mut at = 0usize;
    for &x in counts {
        if x > limit || at > limit {
            return None;
        }
        c.push(x as i32);
        d.push(at as i32);
        at = at.checked_add(x)?;
    }
    (at <= limit).then_some((c, d, at))
}

/// [`MpiCounts`] for this rank's exchange, or why it does not fit an MPI `int`.
#[cfg(any(test, feature = "mpi"))]
fn mpi_counts(send: &[usize], recv: &[usize], limit: usize) -> Result<MpiCounts, String> {
    let refuse = || {
        format!(
            "a count, displacement or total beyond MPI's int ({}) on this rank",
            limit.min(i32::MAX as usize)
        )
    };
    let (sc, sd, _) = mpi_ints(send, limit).ok_or_else(refuse)?;
    let (rc, rd, recv_total) = mpi_ints(recv, limit).ok_or_else(refuse)?;
    Ok(MpiCounts {
        send: (sc, sd),
        recv: (rc, rd),
        recv_total,
    })
}

/// The most a ragged exchange hands MPI as one count or displacement: its
/// `int`, unless a test lowered it ([`set_exchange_count_limit_for_tests`]).
#[cfg(feature = "mpi")]
static MPI_COUNT_LIMIT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(i32::MAX as usize);

#[cfg(feature = "mpi")]
fn count_limit() -> usize {
    MPI_COUNT_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// TEST HOOK, not API: lower (or, with `usize::MAX`, restore) the count limit
/// the ragged exchanges enforce on THIS process only, so a multi-rank test can
/// give one rank an over-`int` exchange without a 16 GB message. Clamped to
/// `i32::MAX`.
#[doc(hidden)]
#[cfg(feature = "mpi")]
pub fn set_exchange_count_limit_for_tests(limit: usize) {
    MPI_COUNT_LIMIT.store(
        limit.min(i32::MAX as usize),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The one `MPI_Alltoallv` both ragged exchanges issue: `(buffer, counts,
/// displacements)` for the send and the receive side, already as MPI `int`s.
#[cfg(feature = "mpi")]
fn alltoallv(
    world: &mpi::topology::SimpleCommunicator,
    (send, send_counts, send_displs): (&[f64], &[i32], &[i32]),
    (recv, recv_counts, recv_displs): (&mut [f64], &[i32], &[i32]),
) {
    use mpi::datatype::{Partition, PartitionMut};
    use mpi::traits::CommunicatorCollectives;
    let sp = Partition::new(send, send_counts, send_displs);
    let mut rp = PartitionMut::new(recv, recv_counts, recv_displs);
    world.all_to_all_varcount_into(&sp, &mut rp);
}

/// Ranks of a `world`-rank job that share this node, given the launcher's
/// node-local rank count (`None`: no recognised launcher variable, see
/// [`local_ranks_hint_with`]). An unrecognised launcher counts every rank as
/// local: that over-divides a per-node budget on a multi-node run (smaller
/// per-rank shares) rather than over-committing the node. 1 for `world <= 1`.
///
/// Used to split a node's memory budget among its ranks: the LMP2 direct
/// slab cap and the distributed KS-DFT grid's AO storage.
pub fn ranks_sharing_node(world: usize, launcher_local: Option<usize>) -> usize {
    if world <= 1 {
        return 1;
    }
    launcher_local.map_or(world, |l| l.clamp(1, world))
}

#[cfg(test)]
mod tests {
    use super::aux_band_for;
    use super::{
        local_ranks_hint_with, local_ranks_per_node_with, physical_cores,
        physical_cores_from_sysfs, threads_per_rank,
    };

    /// With nothing to reduce, the array reduction leaves any layout alone:
    /// a column-major matrix and a strided view come back bit for bit.
    #[test]
    fn an_inactive_array_reduction_touches_no_layout() {
        use super::ParallelContext;
        let ctx = ParallelContext::for_rank(0, 1);
        assert!(!ctx.reduces());
        let mut col_major =
            ndarray::Array2::from_shape_fn((3, 2), |(r, c)| 1.0 + (2 * r + c) as f64)
                .reversed_axes();
        assert!(!col_major.is_standard_layout());
        let want = col_major.clone();
        ctx.all_reduce_sum_array(&mut col_major);
        assert_eq!(col_major, want);
        let mut base = ndarray::Array1::from_iter((0..8).map(f64::from));
        let want = base.clone();
        ctx.all_reduce_sum_array(&mut base.slice_mut(ndarray::s![..;2]));
        assert_eq!(base, want);
    }

    #[test]
    fn aux_band_single_rank_is_full_range() {
        assert_eq!(aux_band_for(113, 0, 1), (0, 113));
        // size 0 is treated as 1 (defensive).
        assert_eq!(aux_band_for(113, 0, 0), (0, 113));
    }

    #[test]
    fn aux_bands_partition_disjointly_and_cover() {
        // naux not divisible by size: 113 over 4 → 29,28,28,28.
        let n = 113;
        let size = 4;
        let bands: Vec<_> = (0..size).map(|r| aux_band_for(n, r, size)).collect();
        assert_eq!(bands, vec![(0, 29), (29, 57), (57, 85), (85, 113)]);
        // Disjoint + covering: concatenation is exactly [0, n).
        let mut cursor = 0;
        let mut total = 0;
        for &(p0, p1) in &bands {
            assert_eq!(p0, cursor, "bands must be contiguous with no gap/overlap");
            assert!(p1 >= p0);
            total += p1 - p0;
            cursor = p1;
        }
        assert_eq!(cursor, n);
        assert_eq!(total, n);
    }

    #[test]
    fn aux_bands_balanced_within_one() {
        // Every band width is either ⌊n/size⌋ or ⌈n/size⌉.
        let n = 450;
        let size = 7;
        let lo = n / size;
        let hi = lo + if n % size == 0 { 0 } else { 1 };
        for r in 0..size {
            let (p0, p1) = aux_band_for(n, r, size);
            let w = p1 - p0;
            assert!(w == lo || w == hi, "band width {w} not in {{{lo},{hi}}}");
        }
    }

    #[test]
    fn aux_bands_more_ranks_than_items() {
        // 3 items over 8 ranks: first 3 ranks get 1 each; ranks 3..8 own nothing
        // (empty bands). With base=0, rem=3, every empty rank's p0 = rank*0 +
        // min(rank,3) = 3, so their bands are the empty range (3,3). An empty
        // band is fine: it contributes no aux rows to the reduction.
        let bands: Vec<_> = (0..8).map(|r| aux_band_for(3, r, 8)).collect();
        assert_eq!(
            bands,
            vec![
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 3),
                (3, 3),
                (3, 3),
                (3, 3),
                (3, 3)
            ]
        );
        // Every rank width is 0 or 1, and the non-empty bands still tile [0,3).
        for (r, &(p0, p1)) in bands.iter().enumerate() {
            assert!(p1 - p0 <= 1, "rank {r} band too wide");
        }
    }

    // ---- rank-aware thread-pool sizing -------------------------------------

    /// THE regression guard: a single-rank (or non-MPI, or feature-off) run
    /// must get the FULL core count — byte-identical pool width to before
    /// rank-aware sizing existed. A binding bug that narrows the single-rank
    /// pool is the one failure mode that would silently slow every ordinary
    /// serial run in the project.
    #[test]
    fn threads_per_rank_single_rank_is_all_cores() {
        for cores in 1..=64 {
            assert_eq!(
                threads_per_rank(1, cores),
                cores,
                "1 local rank must own every physical core (cores={cores})"
            );
        }
        // 0 local ranks (nonsense launcher value) is treated as 1.
        assert_eq!(threads_per_rank(0, 6), 6);
    }

    /// The invariant that makes hybrid worth doing at all: ranks × threads
    /// never exceeds the physical core count. This is what FAILS if the
    /// binding logic is broken to hand every rank the full core count (the
    /// mutation this test is designed to catch).
    #[test]
    fn ranks_times_threads_never_oversubscribes_physical_cores() {
        for cores in 1..=32 {
            for ranks in 1..=cores {
                let t = threads_per_rank(ranks, cores);
                assert!(t >= 1, "must never hand out a zero-width pool");
                assert!(
                    ranks * t <= cores,
                    "ranks({ranks}) x threads({t}) = {} exceeds physical cores ({cores})",
                    ranks * t
                );
            }
        }
    }

    /// The documented 6-core grid, spelled out. 1x6, 2x3, 3x2, 6x1 tile the box
    /// exactly; 4 ranks is the non-divisible case where the floor policy
    /// deliberately leaves 2 cores idle rather than oversubscribing to 8.
    #[test]
    fn threads_per_rank_six_core_grid() {
        assert_eq!(threads_per_rank(1, 6), 6);
        assert_eq!(threads_per_rank(2, 6), 3);
        assert_eq!(threads_per_rank(3, 6), 2);
        assert_eq!(threads_per_rank(6, 6), 1);
        // Non-divisible: floor(6/4) = 1, so 4 ranks use 4 of 6 cores. NOT 2
        // (which would be 8 threads on 6 cores).
        assert_eq!(threads_per_rank(4, 6), 1);
        assert_eq!(threads_per_rank(5, 6), 1);
        // 12 cores, 5 ranks: floor(12/5) = 2 -> 10 of 12 used, 2 idle.
        assert_eq!(threads_per_rank(5, 12), 2);
    }

    /// More local ranks than cores: already oversubscribed at the rank level by
    /// the launcher; we return 1 rather than 0 (a 0-width rayon pool means
    /// "all cores", which would make it far worse).
    #[test]
    fn threads_per_rank_floors_at_one_when_more_ranks_than_cores() {
        assert_eq!(threads_per_rank(12, 6), 1);
        assert_eq!(threads_per_rank(1000, 6), 1);
        assert_eq!(threads_per_rank(2, 1), 1);
    }

    /// One voice a node: the launcher's local rank 0, or an unnumbered process.
    #[test]
    fn one_rank_speaks_for_a_node() {
        use super::speaks_for_node_with;
        assert!(speaks_for_node_with(|_| None));
        for (rank, speaks) in [("0", true), ("1", false), ("3", false)] {
            for var in ["OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID"] {
                let get = |k: &str| (k == var).then(|| rank.to_string());
                assert_eq!(speaks_for_node_with(get), speaks, "{var}={rank}");
            }
        }
    }

    /// Local size comes from the launcher env, in the documented precedence
    /// order, with a fallback of 1 (== today's full-width behavior) when
    /// nothing is set or the value is unparseable.
    #[test]
    fn local_ranks_detection_precedence_and_fallback() {
        // Nothing set -> 1 (unrecognized launcher / plain `cargo run`).
        assert_eq!(local_ranks_per_node_with(|_| None), 1);

        // Open MPI wins over every other var.
        let get = |k: &str| match k {
            "OMPI_COMM_WORLD_LOCAL_SIZE" => Some("3".to_string()),
            "MPI_LOCALNRANKS" => Some("7".to_string()),
            "SLURM_NTASKS_PER_NODE" => Some("9".to_string()),
            _ => None,
        };
        assert_eq!(local_ranks_per_node_with(get), 3);

        // MVAPICH2, then MPICH/Hydra, then Slurm, each when the ones above are
        // absent.
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "MV2_COMM_WORLD_LOCAL_SIZE").then(|| "4".into())),
            4
        );
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "MPI_LOCALNRANKS").then(|| "5".into())),
            5
        );
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "SLURM_NTASKS_PER_NODE").then(|| "2".into())),
            2
        );

        // Garbage / zero degrade to the single-rank default rather than
        // aborting a run over a performance knob. A comma list (heterogeneous
        // Slurm allocation) is exactly this case.
        assert_eq!(
            local_ranks_per_node_with(
                |k| (k == "OMPI_COMM_WORLD_LOCAL_SIZE").then(|| "nope".into())
            ),
            1
        );
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "OMPI_COMM_WORLD_LOCAL_SIZE").then(|| "0".into())),
            1
        );
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "SLURM_NTASKS_PER_NODE").then(|| "4,2".into())),
            1
        );
        // The hint keeps "nothing parsed" apart from a parsed 1 (PR #716
        // review: a "4,2"-only Slurm run must not read as one rank per node).
        let slurm =
            |v: &'static str| move |k: &str| (k == "SLURM_NTASKS_PER_NODE").then(|| v.into());
        assert_eq!(local_ranks_hint_with(slurm("4,2")), None);
        assert_eq!(local_ranks_hint_with(slurm("0")), None);
        assert_eq!(local_ranks_hint_with(|_| None), None);
        assert_eq!(local_ranks_hint_with(slurm("1")), Some(1));

        // Unset OMPI + set MPICH: the loop must not stop at the first MISSING
        // var (a `for` that returned on the first key regardless would).
        assert_eq!(
            local_ranks_per_node_with(|k| (k == "MPI_LOCALNRANKS").then(|| "6".into())),
            6
        );
    }

    // ---- the CLI's per-rank global pool (`plan_rank_threads`) -----------

    fn inputs(world: usize, local: usize, cores: usize) -> super::RankThreadInputs {
        super::RankThreadInputs {
            world_ranks: world,
            local_ranks: local,
            physical_cores: cores,
            affinity_cores: Some(cores),
            explicit_threads: None,
            explicit_blas_threads: None,
        }
    }

    /// The one warning of a plan that must have exactly one.
    fn only_warning(plan: &super::RankThreadPlan) -> &str {
        match &plan.warnings[..] {
            [w] => w,
            other => panic!("expected one warning, got {other:?}"),
        }
    }

    /// One rank (a plain run, `mpirun -np 1`) changes nothing, whatever the
    /// affinity or the env says: no rayon width, no BLAS pool hold, no
    /// warning.
    #[test]
    fn a_single_rank_plan_changes_nothing() {
        use super::{plan_rank_threads, RankThreadInputs, RankThreadPlan};
        for affinity_cores in [None, Some(1), Some(6)] {
            for explicit_threads in [None, Some(12)] {
                for explicit_blas_threads in [None, Some(12)] {
                    let plan = plan_rank_threads(RankThreadInputs {
                        affinity_cores,
                        explicit_threads,
                        explicit_blas_threads,
                        ..inputs(1, 1, 6)
                    });
                    assert_eq!(plan, RankThreadPlan::default());
                }
            }
        }
    }

    /// Unbound ranks get `threads_per_rank`, silently: 2x3, 3x2, 6x1 on 6;
    /// the serial-section BLAS width is that same figure.
    #[test]
    fn unbound_ranks_split_the_node() {
        use super::plan_rank_threads;
        for (np, want) in [(2, 3), (3, 2), (4, 1), (6, 1)] {
            let plan = plan_rank_threads(inputs(np, np, 6));
            assert_eq!(plan.threads, Some(want), "np {np}");
            assert_eq!(plan.serial_blas_threads, Some(want), "np {np}");
            assert!(plan.warnings.is_empty(), "np {np}: {:?}", plan.warnings);
        }
        // Unreadable affinity: the rule alone, no warning.
        let plan = plan_rank_threads(super::RankThreadInputs {
            affinity_cores: None,
            ..inputs(2, 2, 6)
        });
        assert_eq!(
            (plan.threads, plan.serial_blas_threads, plan.warnings),
            (Some(3), Some(3), vec![])
        );
        // Ranks spread over nodes: the node-local count splits the node.
        let plan = plan_rank_threads(inputs(8, 2, 6));
        assert_eq!((plan.threads, plan.serial_blas_threads), (Some(3), Some(3)));
    }

    /// The serial-section BLAS width follows the rank's rayon width, so the
    /// per-rank arithmetic exists once: the planned width, the affinity cap,
    /// or the user's `RAYON_NUM_THREADS`. Rayon's own default
    /// (`RAYON_NUM_THREADS=0`) is not known to the plan: OpenBLAS's pool is
    /// then left alone.
    #[test]
    fn the_serial_blas_width_is_the_rank_rayon_width() {
        use super::{plan_rank_threads, RankThreadInputs};
        let capped = plan_rank_threads(RankThreadInputs {
            affinity_cores: Some(1),
            ..inputs(2, 2, 6)
        });
        assert_eq!(
            (capped.threads, capped.serial_blas_threads),
            (Some(1), Some(1))
        );
        let user = plan_rank_threads(RankThreadInputs {
            explicit_threads: Some(4),
            ..inputs(3, 3, 6)
        });
        assert_eq!((user.threads, user.serial_blas_threads), (None, Some(4)));
        let rayon_default = plan_rank_threads(RankThreadInputs {
            explicit_threads: Some(0),
            ..inputs(3, 3, 6)
        });
        assert_eq!(rayon_default.serial_blas_threads, None);
    }

    /// An explicit `FERRIC_BLAS_THREADS` is the serial width, whatever the
    /// rayon width; rank 0 warns once when the node's ranks then run more
    /// serial BLAS threads than it has physical cores, and not when they fit.
    #[test]
    fn an_explicit_ferric_blas_threads_wins_and_warns_past_the_node() {
        use super::{plan_rank_threads, RankThreadInputs};
        // 3 ranks x 2 = 6 = the node: no warning.
        let fits = plan_rank_threads(RankThreadInputs {
            explicit_blas_threads: Some(2),
            ..inputs(3, 3, 6)
        });
        assert_eq!(
            (fits.threads, fits.serial_blas_threads, fits.warnings),
            (Some(2), Some(2), vec![])
        );
        // 3 ranks x 4 = 12 > 6: honoured, warned.
        let over = plan_rank_threads(RankThreadInputs {
            explicit_blas_threads: Some(4),
            ..inputs(3, 3, 6)
        });
        assert_eq!((over.threads, over.serial_blas_threads), (Some(2), Some(4)));
        let w = only_warning(&over);
        assert!(
            w.starts_with("[ferric] warning: FERRIC_BLAS_THREADS=4")
                && w.contains("3 ranks")
                && w.contains("up to 12 BLAS threads")
                && w.contains("6 physical cores")
                && w.contains("at most 2"),
            "{w}"
        );
        // It wins over an explicit RAYON_NUM_THREADS too, and its warning
        // comes after the affinity one when both apply.
        let both = plan_rank_threads(RankThreadInputs {
            explicit_threads: Some(3),
            explicit_blas_threads: Some(6),
            affinity_cores: Some(1),
            ..inputs(2, 2, 6)
        });
        assert_eq!((both.threads, both.serial_blas_threads), (None, Some(6)));
        assert_eq!(both.warnings.len(), 2, "{:?}", both.warnings);
        assert!(both.warnings[0].contains("RAYON_NUM_THREADS=3"));
        assert!(both.warnings[1].contains("FERRIC_BLAS_THREADS=6"));
    }

    /// Open MPI's default `--bind-to core` at np 2 leaves one core per rank:
    /// the width is capped to it and the warning names the fix.
    #[test]
    fn a_core_bound_rank_is_capped_and_warned() {
        use super::plan_rank_threads;
        let plan = plan_rank_threads(super::RankThreadInputs {
            affinity_cores: Some(1),
            ..inputs(2, 2, 6)
        });
        assert_eq!(plan.threads, Some(1));
        let w = only_warning(&plan);
        assert!(
            w.contains("--bind-to none") && w.contains("slot:PE=3"),
            "{w}"
        );
        // A zero count (nothing readable) is treated as one core, never 0.
        let plan = plan_rank_threads(super::RankThreadInputs {
            affinity_cores: Some(0),
            ..inputs(2, 2, 6)
        });
        assert_eq!(plan.threads, Some(1));
    }

    /// An explicit `RAYON_NUM_THREADS` always wins; it is only warned about
    /// when it exceeds the affinity mask.
    #[test]
    fn an_explicit_rayon_num_threads_wins() {
        use super::plan_rank_threads;
        let fits = plan_rank_threads(super::RankThreadInputs {
            explicit_threads: Some(3),
            ..inputs(2, 2, 6)
        });
        assert_eq!((fits.threads, fits.warnings), (None, vec![]));
        let bound = plan_rank_threads(super::RankThreadInputs {
            explicit_threads: Some(3),
            affinity_cores: Some(1),
            ..inputs(2, 2, 6)
        });
        assert_eq!(bound.threads, None, "never overrides the user");
        assert!(only_warning(&bound).contains("RAYON_NUM_THREADS=3"));
        // `RAYON_NUM_THREADS=0` (rayon's default) is still the user's choice.
        let zero = plan_rank_threads(super::RankThreadInputs {
            explicit_threads: Some(0),
            affinity_cores: Some(1),
            ..inputs(2, 2, 6)
        });
        assert_eq!((zero.threads, zero.warnings), (None, vec![]));
    }

    /// World size from the launcher env, in precedence order, garbage skipped.
    #[test]
    fn world_ranks_hint_reads_the_launcher_env() {
        use super::world_ranks_hint_with;
        assert_eq!(world_ranks_hint_with(|_| None), None);
        let get = |k: &str| match k {
            "OMPI_COMM_WORLD_SIZE" => Some("3".to_string()),
            "PMI_SIZE" => Some("8".to_string()),
            _ => None,
        };
        assert_eq!(world_ranks_hint_with(get), Some(3));
        assert_eq!(
            world_ranks_hint_with(|k| (k == "PMI_SIZE").then(|| "4".into())),
            Some(4)
        );
        let garbage = |k: &str| match k {
            "OMPI_COMM_WORLD_SIZE" => Some("x".to_string()),
            "MV2_COMM_WORLD_SIZE" => Some("0".to_string()),
            "PMI_SIZE" => Some("2".to_string()),
            _ => None,
        };
        assert_eq!(world_ranks_hint_with(garbage), Some(2));
    }

    /// The affinity count collapses SMT siblings: a mask holding one core's
    /// two hyperthreads is one physical core.
    #[test]
    fn affinity_cores_collapse_smt_siblings() {
        let root = std::env::temp_dir().join(format!(
            "ferric-affinity-topo-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        for (cpu, siblings) in [(0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")] {
            let d = root.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("thread_siblings_list"), format!("{siblings}\n")).unwrap();
        }
        let r = root.to_str().unwrap();
        assert_eq!(super::physical_cores_in(r, &[0, 2]), Some(1));
        assert_eq!(super::physical_cores_in(r, &[0, 1, 2, 3]), Some(2));
        assert_eq!(super::physical_cores_in(r, &[7]), None);
        let _ = std::fs::remove_dir_all(&root);
        // The live mask, where readable, is within the node.
        if let Some(a) = super::affinity_physical_cores() {
            assert!(a >= 1);
            assert!(a <= std::thread::available_parallelism().map_or(a, |n| n.get()));
        }
    }

    /// The writer is rank 0 of a world, and any process outside one.
    #[test]
    fn the_writer_is_rank_zero_or_a_process_without_mpi() {
        use super::is_writer;
        assert!(is_writer(None));
        assert!(is_writer(Some((0, 1))));
        assert!(is_writer(Some((0, 4))));
        assert!(!is_writer(Some((1, 4))));
        assert!(!is_writer(Some((3, 4))));
    }

    /// A build without MPI has no world, writes its artifacts, and gets the
    /// empty thread plan.
    #[cfg(not(feature = "mpi"))]
    #[test]
    fn a_build_without_mpi_writes_and_keeps_its_pool() {
        let _ = super::ParallelContext::new();
        assert_eq!(super::mpi_world(), None);
        assert!(super::writes_artifacts());
        assert_eq!(super::rank_thread_plan(), super::RankThreadPlan::default());
    }

    /// Physical-core detection must (a) return something usable and (b) never
    /// exceed the logical count. On an SMT box it should be strictly less; on a
    /// non-SMT box equal — this asserts the bound that holds either way.
    #[test]
    fn physical_cores_is_sane_and_at_most_logical() {
        let phys = physical_cores();
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        assert!(phys >= 1, "physical core count must be at least 1");
        assert!(
            phys <= logical,
            "physical cores ({phys}) cannot exceed logical cores ({logical})"
        );
    }

    /// The pool width a SINGLE-rank run installs must equal the physical core
    /// count — i.e. the width an unbounded rayon pool would have used on this
    /// single-socket box. This is the end-to-end form of the single-rank
    /// invariant: it goes through the SAME `ParallelContext::rayon_threads`
    /// call `run_mpi_ri_mp2` uses, rather than re-deriving it, so a future
    /// refactor that changes the method (not just `threads_per_rank`) is still
    /// caught.
    ///
    /// `ParallelContext::default()` is rank 0 of size 1 in a non-MPI test
    /// binary, and no launcher env var is set, so `local_ranks_per_node()`
    /// returns 1 — the exact configuration every ordinary serial ferric run
    /// has.
    #[test]
    fn single_rank_context_installs_full_width_pool() {
        let ctx = super::ParallelContext::default();
        assert_eq!(
            ctx.size, 1,
            "a non-MPI test binary must report a single rank"
        );
        assert_eq!(
            ctx.rayon_threads(),
            physical_cores(),
            "a single-rank run must get the FULL physical core count — narrowing it \
             would silently slow every ordinary serial run"
        );
    }

    /// The sysfs parser counts DISTINCT sibling sets, so an SMT pair collapses
    /// to one core. Driven off a synthetic tree so it is deterministic on any
    /// machine (the real-hardware read is covered by the test above).
    #[test]
    fn physical_cores_from_sysfs_collapses_smt_siblings() {
        let root = std::env::temp_dir().join(format!(
            "ferric-cpu-topo-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        // 4 logical CPUs, 2 physical cores: (0,2) and (1,3).
        for (cpu, siblings) in [(0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")] {
            let d = root.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("thread_siblings_list"), format!("{siblings}\n")).unwrap();
        }
        // Decoys that must be ignored: a non-cpuN dir, and the bare `cpu` dir.
        std::fs::create_dir_all(root.join("cpuidle")).unwrap();
        std::fs::create_dir_all(root.join("cpufreq")).unwrap();

        assert_eq!(
            physical_cores_from_sysfs(root.to_str().unwrap()),
            Some(2),
            "an SMT pair must count as ONE physical core"
        );

        // Unreadable root -> None, so the caller falls back to the logical count.
        assert_eq!(
            physical_cores_from_sysfs("/definitely/not/a/sysfs/root"),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// The local checks both ragged exchanges vote on: one count per rank,
    /// a sum equal to the send length, and a sum that does not overflow.
    #[test]
    fn exchange_counts_check_length_sum_and_overflow() {
        use super::check_counts;
        assert_eq!(check_counts(6, &[1, 2, 3], 3), Ok(()));
        assert_eq!(check_counts(0, &[0, 0], 2), Ok(()));
        let short = check_counts(3, &[1, 2], 3).unwrap_err();
        assert!(
            short.contains("2 counts summing to 3 for 3 ranks"),
            "{short}"
        );
        let sum = check_counts(5, &[1, 2, 3], 3).unwrap_err();
        assert!(
            sum.contains("summing to 6 for 3 ranks and 5 values"),
            "{sum}"
        );
        let wrap = check_counts(1, &[usize::MAX, 2], 2).unwrap_err();
        assert!(wrap.contains("more than usize::MAX"), "{wrap}");
    }

    /// Counts, displacements and the total must each fit the limit (MPI's
    /// `int`, or a lower test limit); nothing wraps.
    #[test]
    fn mpi_counts_fit_the_int_limit_or_are_refused() {
        use super::{mpi_counts, mpi_ints, MpiCounts};
        assert_eq!(
            mpi_ints(&[3, 4, 3], 10),
            Some((vec![3, 4, 3], vec![0, 3, 7], 10))
        );
        assert_eq!(mpi_ints(&[], 0), Some((vec![], vec![], 0)));
        assert_eq!(mpi_ints(&[3, 4, 4], 10), None, "total over the limit");
        assert_eq!(mpi_ints(&[11], 10), None, "count over the limit");
        assert_eq!(
            mpi_ints(&[5, 6, 0], 10),
            None,
            "displacement over the limit"
        );
        assert_eq!(mpi_ints(&[usize::MAX, 1], usize::MAX), None);
        let top = i32::MAX as usize;
        assert_eq!(
            mpi_ints(&[top], usize::MAX),
            Some((vec![i32::MAX], vec![0], top))
        );
        assert_eq!(mpi_ints(&[top, 1], usize::MAX), None, "past i32::MAX");
        assert_eq!(
            mpi_counts(&[1, 2], &[2, 3], 10),
            Ok(MpiCounts {
                send: (vec![1, 2], vec![0, 1]),
                recv: (vec![2, 3], vec![0, 2]),
                recv_total: 5,
            })
        );
        assert!(
            mpi_counts(&[1, 2], &[9, 3], 10).is_err(),
            "receive side too"
        );
        assert!(mpi_counts(&[11], &[1], 10).is_err(), "send side too");
    }

    /// No world: the vote is the local verdict, with the operation named.
    #[test]
    fn agree_without_a_world_is_the_local_verdict() {
        let ctx = super::ParallelContext::for_rank(1, 3);
        assert_eq!(ctx.agree("op", Ok::<_, String>(7)).unwrap(), 7);
        let e = ctx.agree::<()>("op", Err("bad".into())).unwrap_err();
        assert!(e.to_string().contains("op: bad"), "{e}");
    }

    /// Without a world the ragged exchanges keep their documented local
    /// behaviour: one rank, or a pinned context, gets its own message back,
    /// and bad counts are refused locally.
    #[test]
    fn ragged_exchanges_without_a_world_are_local() {
        use super::ParallelContext;
        let one = ParallelContext::for_rank(0, 1);
        let (r, o) = one.all_to_all_v(&[1.0, 2.0], &[2]).unwrap();
        assert_eq!((r, o), (vec![1.0, 2.0], vec![0, 2]));
        assert!(one.all_to_all_v(&[1.0], &[2]).is_err());
        assert!(one.all_to_all_v(&[1.0], &[1, 0]).is_err());
        assert!(one.all_to_all_v(&[1.0], &[usize::MAX]).is_err());

        let pinned = ParallelContext::for_rank(1, 3);
        let send = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let (r, o) = pinned.all_to_all_v(&send, &[1, 2, 3]).unwrap();
        assert_eq!((r, o), (vec![1.0, 2.0], vec![0, 0, 2, 2]));
        assert!(pinned.all_to_all_v(&send, &[3, 3]).is_err());

        assert_eq!(
            one.all_to_all_varcount(vec![1.0, 2.0], &[2], &[2]).unwrap(),
            vec![1.0, 2.0]
        );
        assert!(one.all_to_all_varcount(vec![1.0, 2.0], &[2], &[1]).is_err());
        assert!(one.all_to_all_varcount(vec![1.0], &[2], &[2]).is_err());
        assert!(one
            .all_to_all_varcount(vec![1.0], &[usize::MAX, 2], &[usize::MAX, 2])
            .is_err());
        assert_eq!(
            pinned
                .all_to_all_varcount(send.to_vec(), &[1, 2, 3], &[1, 2, 3])
                .unwrap(),
            send.to_vec()
        );
    }

    /// A one-rank exchange takes one count per side (`[0]` for an empty
    /// message); a pinned multi-rank context keeps its documented local
    /// behaviour.
    #[test]
    fn one_rank_varcount_takes_one_count_per_side() {
        use super::ParallelContext;
        let one = ParallelContext::for_rank(0, 1);
        assert!(one.all_to_all_varcount(Vec::new(), &[], &[]).is_err());
        assert!(one
            .all_to_all_varcount(Vec::new(), &[0, 0], &[0, 0])
            .is_err());
        assert_eq!(
            one.all_to_all_varcount(Vec::new(), &[0], &[0]).unwrap(),
            Vec::<f64>::new()
        );
        let pinned = ParallelContext::for_rank(1, 3);
        assert!(pinned.all_to_all_varcount(Vec::new(), &[], &[]).is_ok());
    }

    /// Each receive count must be what that peer sends here.
    #[test]
    fn receive_counts_must_match_what_each_peer_sends() {
        use super::check_pairing;
        assert_eq!(check_pairing(&[1, 0, 3], &[1, 0, 3]), Ok(()));
        let e = check_pairing(&[1, 0], &[0, 2]).unwrap_err();
        assert!(
            e.contains("expects 1 values from rank 0, which sends 0"),
            "{e}"
        );
        assert!(check_pairing(&[0, 2], &[0, 3]).is_err());
    }
}
