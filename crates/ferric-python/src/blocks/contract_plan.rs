//! `plan_contraction` and `execute_contraction`: the contraction planner
//! (`ferric_tensors::contract::plan`), which runs nothing, and what runs a plan
//! over arrays, stores and producers (`ferric_tensors::contract::execute`), to
//! prototype a method out of core.

use super::memory_plan::PyMemoryPlan;
use super::store::{parse_tier, py_producer, ErrSlot, PyPanelStore, PyPanels};
use super::{make_err, out_array};
use crate::errors::input_err;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::reserve_global;
use ferric_core::FerricError;
use ferric_tensors::contract::execute::{contract, Dest, Source};
use ferric_tensors::contract::plan::{plan, ContractPlan, Placement, Placements, PlanStep, Split};
use ferric_tensors::store::{Panels, Residency, Tier};
use ferric_tensors::TensorError;
use ndarray::{ArrayD, IxDyn};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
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

/// The plan made from the arguments `d` records.
fn plan_of(d: &Bound<'_, PyDict>) -> PyResult<ContractPlan> {
    let get = |key: &str| {
        d.get_item(key)?
            .ok_or_else(|| input_err(format!("a plan of plan_contraction has the key {key:?}")))
    };
    let spec: String = get("spec")?.extract()?;
    let shapes: Vec<Vec<usize>> = get("shapes")?.extract()?;
    let places: Vec<Place> = get("placements")?.extract()?;
    let places = Placements {
        operands: (places.into_iter())
            .map(Place::placement)
            .collect::<PyResult<_>>()?,
        output: get("output")?.extract::<Place>()?.placement()?,
    };
    let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    plan(&spec, &shapes, &places, get("budget_bytes")?.extract()?).map_err(input_err)
}

/// The index a plan splits, for `split` of [`plan_contraction`].
fn split_dict<'py>(py: Python<'py>, s: &Split) -> PyResult<Bound<'py, PyDict>> {
    let split = PyDict::new(py);
    split.set_item("index", s.index)?;
    split.set_item("class", s.class.to_string())?;
    split.set_item("extent", s.extent)?;
    split.set_item("width", s.width)?;
    split.set_item("slices", s.slices)?;
    Ok(split)
}

/// One pairwise product of a plan, for `steps` of [`plan_contraction`].
fn step_dict<'py>(py: Python<'py>, s: &PlanStep) -> PyResult<Bound<'py, PyDict>> {
    let step = PyDict::new(py);
    let classes: Vec<(char, String)> = s.classes.iter().map(|x| (x.0, x.1.to_string())).collect();
    step.set_item("spec", &s.spec)?;
    step.set_item("swapped", s.swapped)?;
    step.set_item("classes", classes)?;
    step.set_item("per_slice", s.per_slice)?;
    step.set_item("stream", s.stream)?;
    step.set_item("flops", s.flops)?;
    step.set_item("transient_elems", s.transient_elems)?;
    Ok(step)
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
    placements: Option<Vec<Bound<'py, PyAny>>>,
    output: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    // What the plan was made from: `execute_contraction` makes it again.
    let d = PyDict::new(py);
    d.set_item("spec", spec)?;
    let dense = vec!["memory"; shapes.len()];
    d.set_item("shapes", shapes)?;
    d.set_item("budget_bytes", budget_bytes)?;
    match placements {
        Some(p) => d.set_item("placements", p)?,
        None => d.set_item("placements", dense)?,
    }
    match output {
        Some(o) => d.set_item("output", o)?,
        None => d.set_item("output", "memory")?,
    }
    let p = plan_of(&d)?;

    match &p.split {
        None => d.set_item("split", py.None())?,
        Some(s) => d.set_item("split", split_dict(py, s)?)?,
    }
    let steps = PyList::empty(py);
    for s in &p.steps {
        steps.append(step_dict(py, s)?)?;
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

/// An operand as Python gives it, borrowed for the run.
enum Given<'py> {
    Array(PyReadonlyArrayDyn<'py, f64>),
    /// A copy of an array that is not C-contiguous.
    Copied(ArrayD<f64>),
    Same(usize),
    Store(PyRef<'py, PyPanelStore>),
    Panels(PyRefMut<'py, PyPanels>),
    /// Panels a Python producer recomputes.
    Made(Panels<'static>),
}

impl<'py> Given<'py> {
    fn new(
        p: &ContractPlan,
        k: usize,
        obj: &Bound<'py, PyAny>,
        errors: &mut Vec<ErrSlot>,
    ) -> PyResult<Self> {
        let busy = |e: &dyn std::fmt::Display| {
            input_err(format!(
                "operand {k}: {e}; give the number of the earlier operand to use a tensor twice"
            ))
        };
        if let Ok(x) = obj.downcast::<PyPanels>() {
            let x = x.try_borrow_mut().map_err(|e| busy(&e))?;
            errors.push(x.err.clone());
            return Ok(Given::Panels(x));
        }
        if let Ok(x) = obj.downcast::<PyPanelStore>() {
            return Ok(Given::Store(x.try_borrow().map_err(|e| busy(&e))?));
        }
        if let Ok(x) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
            return Ok(if x.is_c_contiguous() {
                Given::Array(x)
            } else {
                Given::Copied(x.as_array().as_standard_layout().into_owned())
            });
        }
        if let Ok(b) = obj.extract::<usize>() {
            return Ok(Given::Same(b));
        }
        if !obj.is_callable() {
            return Err(input_err(format!(
                "operand {k}: expected a float64 array, a PanelStore, Panels, a producer \
                 f(r0, panel) or the number of an earlier operand"
            )));
        }
        let term = p.spec.split([',', '-']).nth(k).unwrap_or("");
        let placed = p.placements.operands.get(k);
        let Some(Placement::Panels { index, rows, .. }) = placed else {
            return Err(input_err(format!(
                "operand {k} is a producer but was not planned as panels"
            )));
        };
        let axis = term.chars().position(|c| c == *index);
        let axis = axis.ok_or_else(|| input_err(format!("operand {k} has no index {index}")))?;
        let mut others = p.shapes[k].clone();
        let n = others.remove(axis);
        let cols = others.iter().product();
        let at = Residency {
            tier: Tier::Recompute,
            panel_rows: *rows,
        };
        let slot = ErrSlot::default();
        errors.push(slot.clone());
        let produce = py_producer(obj.clone().unbind(), cols, slot);
        let made = Panels::build(n, cols, "operand", &at, produce).map_err(make_err)?;
        Ok(Given::Made(made))
    }

    fn source(&mut self) -> Source<'_, 'static> {
        match self {
            Given::Array(x) => Source::Memory(x.as_array()),
            Given::Copied(x) => Source::Memory(x.view()),
            Given::Same(b) => Source::SameAs(*b),
            Given::Store(x) => Source::Store(&x.inner),
            Given::Panels(x) => Source::Panels(&mut x.inner),
            Given::Made(x) => Source::Panels(x),
        }
    }
}

/// What a run of `p` on `operands` holds: the plan's terms and the copies of
/// the arrays that are not C-contiguous.
fn run_memory(p: &ContractPlan, operands: &[Bound<'_, PyAny>]) -> PyResult<MemoryPlan> {
    let mut m = p.memory_plan();
    for (k, x) in operands.iter().enumerate() {
        let Ok(x) = x.downcast::<PyArrayDyn<f64>>() else {
            continue;
        };
        if !x.is_c_contiguous() {
            // Before the copy is made, not after.
            let planned = p.shapes.get(k).map(Vec::as_slice).unwrap_or_default();
            if x.shape() != planned {
                return Err(input_err(format!(
                    "operand {k} has shape {:?}, planned {planned:?}",
                    x.shape()
                )));
            }
            let label = format!("copy of operand {k}, which is not C-contiguous");
            m.reserve(&label, x.len(), Lifetime::Resident);
        }
    }
    Ok(m)
}

/// `out = scale * contraction + beta * out` as `plan` (of `plan_contraction`)
/// lists it (`ferric_tensors::contract::execute::contract`); `(out, moved)`
/// with the bytes read, recomputed and written. See the stub.
#[pyfunction]
#[pyo3(signature = (plan, operands, out=None, scale=1.0, beta=0.0, over_budget=false))]
fn execute_contraction<'py>(
    py: Python<'py>,
    plan: &Bound<'py, PyDict>,
    operands: Vec<Bound<'py, PyAny>>,
    out: Option<Bound<'py, PyAny>>,
    scale: f64,
    beta: f64,
    over_budget: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let p = plan_of(plan)?;
    let text = plan.get_item("text")?.map(|t| t.extract::<String>());
    if text.transpose()? != Some(p.to_string()) {
        return Err(input_err(
            "the plan was changed after plan_contraction returned it",
        ));
    }
    if out.is_none() && beta != 0.0 {
        return Err(input_err("beta needs out= (it scales the old contents)"));
    }
    let memory = run_memory(&p, &operands)?;
    if !over_budget {
        memory.check().map_err(|e| {
            make_err(FerricError::MemoryExhausted(format!(
                "execute_contraction: over the plan's budget_bytes; plan with a larger one, or \
                 pass over_budget=True to run it anyway\n{e}"
            )))
        })?;
    }
    // Also with over_budget: the memory must be there.
    let _pool = crate::memory_scope::enter(None);
    let _charge = reserve_global(memory.label(), memory.peak_bytes()).map_err(make_err)?;
    let mut errors = Vec::new();
    let mut given = (operands.iter().enumerate())
        .map(|(k, x)| Given::new(&p, k, x, &mut errors))
        .collect::<PyResult<Vec<_>>>()?;
    let sources = given.iter_mut().map(Given::source).collect();
    let out = out.unwrap_or_else(|| {
        PyArrayDyn::<f64>::zeros(py, IxDyn(&p.output_shape()), false).into_any()
    });
    let done = if let Ok(store) = out.downcast::<PyPanelStore>() {
        let mut store = (store.try_borrow_mut())
            .map_err(|e| input_err(format!("out is also an operand ({e})")))?;
        contract(&p, sources, Dest::Store(&mut store.inner), scale, beta)
    } else {
        let mut array = out_array("execute_contraction", &out)?;
        contract(&p, sources, Dest::Memory(array.as_array_mut()), scale, beta)
    };
    let moved = done.map_err(|e| {
        // The exception of a Python producer, if that is what stopped the run.
        let raised = errors.iter().find_map(|slot| slot.borrow_mut().take());
        raised.unwrap_or_else(|| match e {
            TensorError::Store(e) => make_err(e),
            e => input_err(e),
        })
    })?;
    let d = PyDict::new(py);
    d.set_item("bytes_read", moved.read)?;
    d.set_item("bytes_recomputed", moved.recomputed)?;
    d.set_item("bytes_written", moved.written)?;
    Ok((out, d))
}

/// Register the two functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_contraction, m)?)?;
    m.add_function(wrap_pyfunction!(execute_contraction, m)?)
}
