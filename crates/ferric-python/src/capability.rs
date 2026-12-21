//! `ferric.check_route` / `ferric.route_capabilities`: the route capability
//! table of `ferric_core::capability` (the one the CLI's config checks read),
//! so a Python driver can refuse a combination before it builds anything.

use pyo3::prelude::*;
use pyo3::types::PyDict;

use ferric_core::capability::{self, Route, Task};

/// Raise `UnsupportedError` (also a `NotImplementedError`) when the CLI
/// `method.kind` `kind` does not run the requested combination, naming the
/// refused axis and every kind that would run it; return `None` otherwise.
/// An unknown `kind` is refused the same way, with every kind listed.
///
/// `task` is `"energy"`, a gradient task (`"gradient"`, `"optimize"`) or
/// `"frequencies"` (a gradient task with no IEF-PCM); `multiplicity > 1` asks for an open-shell reference;
/// `solvent=True` for IEF-PCM; `relativistic=True` for X2C-1e. Nothing is
/// computed: this is a table lookup, the same one `ferric run` applies to a
/// config before it loads the basis.
#[pyfunction]
#[pyo3(signature = (kind, task="energy", multiplicity=1, solvent=false, relativistic=false))]
pub(crate) fn check_route(
    kind: &str,
    task: &str,
    multiplicity: usize,
    solvent: bool,
    relativistic: bool,
) -> PyResult<()> {
    let task = match task {
        "energy" => Task::Energy,
        "gradient" | "optimize" => Task::Gradient,
        "frequencies" => Task::Frequencies,
        other => {
            return Err(crate::errors::input_err(format!(
                "check_route: unknown task {other:?}; expected \"energy\", \"gradient\", \
                 \"optimize\" or \"frequencies\""
            )))
        }
    };
    if multiplicity == 0 {
        return Err(crate::errors::input_err(
            "check_route: multiplicity must be at least 1",
        ));
    }
    capability::check(&Route {
        kind,
        task,
        open_shell: multiplicity > 1,
        solvent,
        relativistic,
    })
    .map_err(|e| crate::errors::from_core(&e))
}

/// The route capability table, one dict per CLI `method.kind` in the order
/// `ferric run` lists them: `kind`, `gradient`, `open_shell_energy`,
/// `open_shell_gradient`, `solvent_energy`, `solvent_gradient`,
/// `relativistic_energy` (all `bool`).
#[pyfunction]
pub(crate) fn route_capabilities(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    capability::table()
        .into_iter()
        .map(|c| {
            let d = PyDict::new(py);
            d.set_item("kind", c.kind)?;
            d.set_item("gradient", c.gradient)?;
            d.set_item("open_shell_energy", c.open_shell_energy)?;
            d.set_item("open_shell_gradient", c.open_shell_gradient)?;
            d.set_item("solvent_energy", c.solvent_energy)?;
            d.set_item("solvent_gradient", c.solvent_gradient)?;
            d.set_item("relativistic_energy", c.relativistic_energy)?;
            Ok(d)
        })
        .collect()
}
