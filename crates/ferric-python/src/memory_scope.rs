//! The process memory pool for Python entry points.
//!
//! The CLI installs one debited ledger (`ferric_core::memory::pool`) per run,
//! so two large allocations alive at once (a DF three-index tensor and the
//! DFT grid's AO cache, say) cannot each claim the whole budget. A Python
//! process is not one run, so every heavy entry point opens a
//! [`PoolScope`] for its duration instead: [`enter`] resolves the caller's
//! `memory_budget_gb` (or `FERRIC_MEM_BUDGET_GB` / the auto-detected budget
//! when unset) exactly as the CLI resolves `[memory] budget_gb`, installs that
//! pool, and the guard removes it again on return, error or panic.
//!
//! Nesting and threads (see [`PoolScope`] for the rule): a call made while a
//! pool is installed joins it rather than installing its own, so a driver
//! that calls another driver, a `fock_hook` that calls back into ferric, and
//! concurrent calls from several Python threads share ONE ledger whose
//! capacity is the budget of the call that opened it. Each call's own
//! `memory_budget_gb` still bounds what its method config sizes from it.

use super::*;
use ferric_core::memory::pool::{PoolScope, Reservation};

/// Open the pool scope for an entry point with `memory_budget_gb` (GiB;
/// `None` or non-positive = the env / auto-detected budget). Bind the result
/// to a named variable (`let _pool = ...`) so it lives to the end of the call.
pub(crate) fn enter(memory_budget_gb: Option<f64>) -> PoolScope {
    PoolScope::enter(budget_bytes_from_gb(memory_budget_gb))
}

/// [`enter`] for a periodic driver, which also warns when
/// `ferric.set_storage` or its env variables ask for something a periodic run
/// does not do.
pub(crate) fn enter_periodic(py: Python<'_>, memory_budget_gb: Option<f64>) -> PoolScope {
    if let Some(w) =
        ferric_pbc::budget::storage_ignored_warning(&ferric_tensors::store::named_settings())
    {
        crate::scf::emit_runtime_warning(py, w);
    }
    enter(memory_budget_gb)
}

/// Charge `bytes` for `label` against the caller's own budget (`budget`,
/// resolved like every other gate) and debit them from the process pool.
/// Hold the returned reservation for as long as the allocation lives.
///
/// Both checks, because a call that joined an outer scope's pool would
/// otherwise be held only to the outer budget.
pub(crate) fn charge(
    label: &str,
    bytes: usize,
    budget: Option<usize>,
) -> Result<Reservation, ferric_core::FerricError> {
    ferric_core::memory::check_alloc(
        label,
        bytes,
        ferric_core::memory::resolve_budget_bytes(budget),
    )
    .map_err(|e| match e {
        ferric_core::FerricError::General(msg) => ferric_core::FerricError::MemoryExhausted(msg),
        other => other,
    })?;
    ferric_core::memory::pool::reserve_global(label, bytes)
}

/// Test hook: the state of the process pool, as a dict with `installed`,
/// `capacity_bytes`, `outstanding_bytes`, `peak_bytes`, `occupancy` (`None` when no pool
/// is installed) and `live_scopes`.
#[pyfunction]
pub(crate) fn _memory_pool_state(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let d = pyo3::types::PyDict::new(py);
    let pool = ferric_core::memory::pool::global();
    d.set_item("installed", pool.is_some())?;
    d.set_item("capacity_bytes", pool.as_ref().map(|p| p.capacity_bytes()))?;
    d.set_item(
        "outstanding_bytes",
        pool.as_ref().map(|p| p.outstanding_bytes()),
    )?;
    d.set_item("peak_bytes", pool.as_ref().map(|p| p.peak_bytes()))?;
    d.set_item("occupancy", pool.as_ref().map(|p| p.occupancy_report()))?;
    d.set_item("live_scopes", ferric_core::memory::pool::live_scopes())?;
    Ok(d.into_any().unbind())
}

/// Register the test hook as `ferric.ferric._memory_pool_state` (kept out of
/// `__all__`, so not in the `ferric` namespace).
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_memory_pool_state, m)?)?;
    m.index()?.call_method1("remove", ("_memory_pool_state",))?;
    Ok(())
}
