//! `ferric.parallel`'s extension half: the MPI world of this process as a
//! small Python object, for scripts that run SPMD under
//! `mpirun -np N python script.py` (the SPMD model and what stays
//! unsupported: `site/src/using/python.md`, "Distributed memory (MPI)").
//!
//! Everything here is a thin face on `ferric_core::parallel::ParallelContext`;
//! no collective is written twice. Without the `mpi` cargo feature (the
//! default wheel) the context is rank 0 of size 1 and every method is a
//! no-op, so a serial run is byte-identical.
//!
//! Collectives are called by EVERY rank, in the same order. They release the
//! GIL while they wait.

use ferric_core::parallel::ParallelContext;
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

/// Serializes entry into MPI from this extension. ferric initializes MPI at
/// `MPI_THREAD_SERIALIZED` (`ferric_core::parallel`), which allows any thread
/// to call MPI but never two at once; Python threads each release the GIL
/// around a collective, so without this lock two of them could be inside MPI
/// together. The lock is taken AFTER the GIL is released, so a thread waiting
/// for it does not stop the others from running Python.
static MPI_ENTRY: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run `f` (which may call MPI) without the GIL and as the only thread of this
/// extension inside MPI.
pub(crate) fn in_mpi<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
    py.detach(|| {
        let _entry = MPI_ENTRY.lock().unwrap_or_else(|e| e.into_inner());
        f()
    })
}

/// The stage tag of `MpiWorld.barrier` (`ferric_core::rank_agree`).
///
/// `barrier` and `all_true` are both stage-tagged votes, with DISTINCT tags:
/// ranks whose scripts reach different ones (one rank in `barrier`, another
/// in `all_true`) have left lockstep, and every rank raises a
/// `ComputationError` naming a mis-paired collective, instead of each
/// reading the other's vote as its own. The all-reduce under both completes
/// on every rank, so the ranks are still in step after the exception and
/// the next matching collective works. A Python vote paired with a vote
/// inside a ferric call fails on every rank too (the ferric side panics,
/// raised as `PanicException`). `allreduce_sum` and `bcast` are untagged
/// data collectives: pairing one with a vote is not detected this way.
const BARRIER_STAGE: &str = "python: MpiWorld.barrier";
/// The stage tag of `MpiWorld.all_true` (see [`BARRIER_STAGE`]).
const ALL_TRUE_STAGE: &str = "python: MpiWorld.all_true";

/// The MPI world of this process: `rank`, `size`, `is_root`, and the
/// collectives a method script needs. Get it with `ferric.parallel.world()`.
#[pyclass(name = "MpiWorld", module = "ferric", from_py_object)]
#[derive(Clone, Copy)]
pub(crate) struct PyWorld {
    ctx: ParallelContext,
}

#[pymethods]
impl PyWorld {
    /// This process's rank, 0 .. size-1 (always 0 without MPI).
    #[getter]
    fn rank(&self) -> usize {
        self.ctx.rank
    }
    /// Number of ranks (always 1 without MPI).
    #[getter]
    fn size(&self) -> usize {
        self.ctx.size
    }
    /// Whether this is rank 0: the only rank that should print or write files.
    #[getter]
    fn is_root(&self) -> bool {
        self.ctx.is_root()
    }
    /// Whether this build has MPI compiled in (the `ferric-mpi` wheel).
    #[getter]
    fn mpi_enabled(&self) -> bool {
        ferric_core::parallel::MPI_ENABLED
    }
    /// Sum `a` over the ranks, IN PLACE, on every rank. `a` must be a
    /// C-contiguous float64 array of the same shape on every rank; the
    /// reduction runs on its buffer with no copy. A no-op at size 1.
    ///
    /// An all-reduce may round differently on different ranks (the sum order
    /// is the library's). With `identical=True` rank 0's result is then
    /// broadcast, so every rank holds the SAME BITS: use it for state that
    /// steers control flow (a convergence test, an iterative solver's
    /// subspace), where ranks that disagree by one ulp can leave a collective
    /// the others are still in.
    #[pyo3(signature = (a, identical=false))]
    fn allreduce_sum(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyArrayDyn<f64>>,
        identical: bool,
    ) -> PyResult<()> {
        let mut rw = a.try_readwrite().map_err(crate::errors::input_err)?;
        let data = rw.as_slice_mut().map_err(|_| {
            crate::errors::input_err(
                "allreduce_sum needs a C-contiguous float64 array (use np.ascontiguousarray)",
            )
        })?;
        let ctx = self.ctx;
        in_mpi(py, || {
            ctx.all_reduce_sum(data);
            if identical {
                ctx.broadcast_from_root(data);
            }
        });
        Ok(())
    }
    /// Overwrite `a` on every rank with rank 0's values, in place. Same array
    /// rules as `allreduce_sum`. A no-op at size 1.
    fn bcast(&self, py: Python<'_>, a: &Bound<'_, PyArrayDyn<f64>>) -> PyResult<()> {
        let mut rw = a.try_readwrite().map_err(crate::errors::input_err)?;
        let data = rw.as_slice_mut().map_err(|_| {
            crate::errors::input_err(
                "bcast needs a C-contiguous float64 array (use np.ascontiguousarray)",
            )
        })?;
        let ctx = self.ctx;
        in_mpi(py, || ctx.broadcast_from_root(data));
        Ok(())
    }
    /// Block until every rank has arrived. A no-op at size 1.
    ///
    /// A stage-tagged vote ([`BARRIER_STAGE`]): a rank in `barrier` while
    /// another is in `all_true` (or in a vote inside a ferric call) is a
    /// mis-paired collective, raised as a `ComputationError` on every rank.
    fn barrier(&self, py: Python<'_>) -> PyResult<()> {
        let ctx = self.ctx;
        // One all-reduce is a barrier: it cannot return before every rank
        // has contributed.
        in_mpi(py, || ctx.try_all_true(true, BARRIER_STAGE))
            .map(|_| ())
            .map_err(|e| crate::errors::from_core(&e))
    }
    /// `True` when `local` is true on every rank (the ranks agree on a route
    /// before entering a collective the others might skip). A stage-tagged
    /// vote ([`ALL_TRUE_STAGE`]), mis-paired as [`Self::barrier`] says.
    fn all_true(&self, py: Python<'_>, local: bool) -> PyResult<bool> {
        let ctx = self.ctx;
        in_mpi(py, || ctx.try_all_true(local, ALL_TRUE_STAGE))
            .map_err(|e| crate::errors::from_core(&e))
    }
    /// The contiguous band `(p0, p1)` of `naux` items this rank owns: the
    /// first `naux % size` ranks take one extra; bands are disjoint and cover
    /// `0..naux`. `(0, naux)` at size 1.
    fn aux_band(&self, naux: usize) -> (usize, usize) {
        self.ctx.aux_band(naux)
    }
    fn __repr__(&self) -> String {
        format!(
            "MpiWorld(rank={}, size={}, mpi={})",
            self.ctx.rank,
            self.ctx.size,
            ferric_core::parallel::MPI_ENABLED
        )
    }
}

/// The MPI world of this process. With the `mpi` feature this initializes MPI
/// once (MPI_THREAD_SERIALIZED); import `ferric.parallel` BEFORE `mpi4py`
/// (module docs of `ferric.parallel`). MPI must be finalized on the thread
/// that initialized it, and that is the main thread (the interpreter's exit
/// handlers run there), so the first call must be made from it: from another
/// thread this raises instead of initializing.
#[pyfunction]
fn _parallel_world(py: Python<'_>) -> PyResult<PyWorld> {
    if ferric_core::parallel::MPI_ENABLED && ferric_core::parallel::mpi_world().is_none() {
        let threading = py.import("threading")?;
        let here = threading.call_method0("current_thread")?;
        let main = threading.call_method0("main_thread")?;
        if !here.is(&main) {
            return Err(crate::errors::computation(
                "ferric.parallel.world() must first be called from the main thread: MPI is \
                 finalized at interpreter exit, on the thread that initialized it. Call \
                 world() at the top of the script, before starting threads",
            ));
        }
    }
    Ok(PyWorld {
        ctx: ParallelContext::new(),
    })
}

/// Finalize MPI if this process initialized it (once, on the main thread, at
/// interpreter exit); a no-op otherwise. `ferric.parallel` registers it with
/// `atexit`, so a script does not call it.
#[pyfunction]
fn _parallel_finalize() {
    ferric_core::parallel::finalize_mpi();
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyWorld>()?;
    m.add_function(wrap_pyfunction!(_parallel_world, m)?)?;
    m.add_function(wrap_pyfunction!(_parallel_finalize, m)?)?;
    Ok(())
}
