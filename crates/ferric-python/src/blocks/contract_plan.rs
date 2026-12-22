//! `plan_contraction`: the contraction planner
//! (`ferric_tensors::contract::plan`), for sizing the slices of a prototype's
//! contraction. It runs nothing.

use super::memory_plan::PyMemoryPlan;
use super::store::parse_tier;
use crate::errors::input_err;
use ferric_tensors::contract::plan::{plan, Placement, Placements};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// A placement as Python writes it.
#[derive(FromPyObject)]
enum Place {
    /// The earlier operand this one is the same tensor as.
    SameAs(usize),
    /// `(index, rows, tier)`.
    Panels((char, usize, String)),
    /// `"memory"`.
    Dense(String),
}

impl Place {
    fn placement(self) -> PyResult<Placement> {
        match self {
            Place::SameAs(k) => Ok(Placement::SameAs(k)),
            Place::Panels((_, 0, _)) => Err(input_err("a panel needs at least one row")),
            Place::Panels((index, rows, tier)) => Ok(Placement::Panels {
                index,
                rows,
                tier: parse_tier(&tier)?,
            }),
            Place::Dense(s) if s == "memory" => Ok(Placement::Memory),
            Place::Dense(s) => Err(input_err(format!(
                "placement {s:?}: expected \"memory\", an operand number or (index, rows, tier)"
            ))),
        }
    }
}

/// How a contraction would run within `budget_bytes`
/// (`ferric_tensors::contract::plan::plan`): which one index to split, how
/// wide, what is read and what is held. Runs nothing. See the stub for the
/// arguments and the keys of the result.
#[pyfunction]
#[pyo3(signature = (spec, shapes, budget_bytes, placements=None, output=None))]
fn plan_contraction<'py>(
    py: Python<'py>,
    spec: &str,
    shapes: Vec<Vec<usize>>,
    budget_bytes: usize,
    placements: Option<Vec<Place>>,
    output: Option<Place>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut places = Placements::memory(shapes.len());
    if let Some(p) = placements {
        places.operands = p
            .into_iter()
            .map(Place::placement)
            .collect::<PyResult<_>>()?;
    }
    if let Some(o) = output {
        places.output = o.placement()?;
    }
    let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let p = plan(spec, &shapes, &places, budget_bytes).map_err(input_err)?;

    let d = PyDict::new(py);
    match &p.split {
        None => d.set_item("split", py.None())?,
        Some(s) => {
            let split = PyDict::new(py);
            split.set_item("index", s.index)?;
            split.set_item("class", s.class.to_string())?;
            split.set_item("extent", s.extent)?;
            split.set_item("width", s.width)?;
            split.set_item("slices", s.slices)?;
            d.set_item("split", split)?;
        }
    }
    let steps = PyList::empty(py);
    for s in &p.steps {
        let step = PyDict::new(py);
        let classes: Vec<(char, String)> =
            s.classes.iter().map(|x| (x.0, x.1.to_string())).collect();
        step.set_item("spec", &s.spec)?;
        step.set_item("swapped", s.swapped)?;
        step.set_item("classes", classes)?;
        step.set_item("per_slice", s.per_slice)?;
        step.set_item("stream", s.stream)?;
        step.set_item("flops", s.flops)?;
        step.set_item("transient_elems", s.transient_elems)?;
        steps.append(step)?;
    }
    d.set_item("steps", steps)?;
    d.set_item("resident", p.resident.clone())?;
    d.set_item("flops", p.flops)?;
    d.set_item("bytes_read", p.bytes_read)?;
    d.set_item("bytes_recomputed", p.bytes_recomputed)?;
    d.set_item("bytes_written", p.bytes_written)?;
    d.set_item("peak_bytes", p.peak_bytes())?;
    d.set_item("fits", p.fits)?;
    let inner = p.memory_plan();
    d.set_item("memory_plan", Py::new(py, PyMemoryPlan { inner })?)?;
    d.set_item("text", p.to_string())?;
    Ok(d)
}

/// Register `plan_contraction`.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_contraction, m)?)
}
