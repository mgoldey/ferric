//! `ferric.on_progress`: the Python face of `ferric_core::progress`.
//!
//! A context manager that installs a Python callable as this thread's progress
//! observer for the duration of a `with` block, so a caller running a solve
//! in-process (a workflow engine's heartbeat, a notebook) sees each SCF
//! iteration while the call is still running:
//!
//! ```python
//! with ferric.on_progress(lambda ev: print(ev["iter"], ev["energy"])):
//!     result = ferric.run_dft(mol, basis, functional="PBE0")
//! ```
//!
//! It covers every entry point at once (`run_rhf`, `run_dft`, `run_optimize`,
//! QM/MM, ...) without a keyword on each, because the observer lives on the
//! calling OS thread and the bindings run the solve on that same thread with
//! the GIL released. The callback re-acquires the GIL once per iteration.
//!
//! A callback that raises does not stop the solve: the first exception is
//! reported once as a `RuntimeWarning` and the rest are dropped, the same rule
//! the run log follows (a monitoring failure never fails a calculation).

use ferric_core::progress::{ProgressEvent, ProgressScope};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{raise, Kind};

/// The event as a plain dict, so a callback needs no ferric types to read it.
fn event_dict<'py>(py: Python<'py>, event: &ProgressEvent<'_>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match event {
        ProgressEvent::ScfIteration(it) => {
            d.set_item("event", "scf_iteration")?;
            d.set_item("method", it.method)?;
            d.set_item("rung", it.rung)?;
            d.set_item("guess", it.guess)?;
            d.set_item("iter", it.iter)?;
            d.set_item("energy", it.energy)?;
            d.set_item("de", it.de)?;
            d.set_item("dp_rms", it.dp_rms)?;
            d.set_item("dp_max", it.dp_max)?;
            d.set_item("err_max", it.err_max)?;
            d.set_item("grad_rms", it.grad_rms)?;
        }
        // `ProgressEvent` is non-exhaustive: a kind added later reaches an
        // older binding as a bare `{"event": "unknown"}` rather than not at all.
        _ => d.set_item("event", "unknown")?,
    }
    Ok(d)
}

/// The observer a scope installs: call `callback(event_dict)` under the GIL,
/// warning once if it raises.
fn observer(callback: Py<PyAny>) -> impl FnMut(&ProgressEvent<'_>) + 'static {
    let mut warned = false;
    move |event| {
        Python::with_gil(|py| {
            let outcome = event_dict(py, event).and_then(|d| callback.call1(py, (d,)));
            if let Err(e) = outcome {
                if !warned {
                    warned = true;
                    crate::scf::emit_runtime_warning(
                        py,
                        format!(
                            "ferric.on_progress callback raised {e}; the calculation \
                             continues and further callback errors are ignored"
                        ),
                    );
                }
            }
        });
    }
}

/// A `with` block during which a callable receives this thread's solver
/// progress events. Made by `ferric.on_progress(callback)`; reusable, not
/// re-entrant, and it must be exited on the thread that entered it.
#[pyclass(name = "ProgressScope", module = "ferric", unsendable)]
pub(crate) struct PyProgressScope {
    callback: Py<PyAny>,
    scope: Option<ProgressScope>,
}

#[pymethods]
impl PyProgressScope {
    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        if slf.scope.is_some() {
            return Err(raise(
                Kind::Input,
                "this ferric.on_progress scope is already active; make a new one \
                 with ferric.on_progress(callback) to nest"
                    .to_string(),
            ));
        }
        let callback = slf.callback.clone_ref(slf.py());
        slf.scope = Some(ProgressScope::enter(observer(callback)));
        Ok(slf)
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.scope = None;
        false
    }

    /// Whether the scope is installed (inside its `with` block).
    #[getter]
    fn active(&self) -> bool {
        self.scope.is_some()
    }
}

/// Report solver progress to `callback` for the duration of a `with` block.
///
/// ``callback(event)`` is called on the solving thread after every SCF
/// iteration (RHF/UHF/ROHF and their KS counterparts, every convergence-ladder
/// rung, and the free-atom SCFs of the initial guess, flagged ``guess=True``)
/// with a dict: ``event`` (``"scf_iteration"``), ``method``, ``rung``,
/// ``guess``, ``iter``, ``energy``, ``de``, ``dp_rms``, ``dp_max``,
/// ``err_max`` and ``grad_rms`` (``None`` where the solver forms none). These
/// are the values the CLI's JSON run log records as ``scf_iter``.
///
/// The observer is per thread: it sees solves run on the thread that entered
/// the block, not solves on other threads. Keep the callback cheap; it runs
/// between iterations. If it raises, the calculation continues and the first
/// error is reported as a ``RuntimeWarning``. Observing never changes a result.
#[pyfunction]
pub(crate) fn on_progress(callback: &Bound<'_, PyAny>) -> PyResult<PyProgressScope> {
    if !callback.is_callable() {
        return Err(PyTypeError::new_err(
            "ferric.on_progress needs a callable taking one dict",
        ));
    }
    Ok(PyProgressScope {
        callback: callback.clone().unbind(),
        scope: None,
    })
}
