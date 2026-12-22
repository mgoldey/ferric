//! Which MPI rank owns which panel, and what a change of ownership sends
//! (`ferric_tensors::dist`), as pure functions for prototyping a distributed
//! method without a launcher:
//!
//! * `distribute_by_cost(costs, ranks)`: contiguous runs of near-equal cost.
//! * `exchange_plan(held, wanted, max_elems=None)`: the rounds of an exchange
//!   and the bytes each rank sends and buffers.

use crate::errors::{from_core, input_err};
use ferric_tensors::dist::{Distribution, ExchangePlan, Section, MAX_MESSAGE_ELEMS};
use pyo3::prelude::*;

/// Contiguous runs of panels, one per rank, of near-equal summed cost.
#[pyfunction]
fn distribute_by_cost(costs: Vec<f64>, ranks: usize) -> PyResult<Vec<(usize, usize)>> {
    if ranks == 0 {
        return Err(input_err("distribute_by_cost: ranks must be at least 1"));
    }
    if costs.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(input_err(
            "distribute_by_cost: costs must be finite and not negative",
        ));
    }
    Ok(Distribution::by_cost(&costs, ranks).ranges())
}

/// A rectangle from Python: `(row0, row1, col0, col1)`.
type Rect = (usize, usize, usize, usize);

/// `(rounds, bytes_sent, buffer_bytes)` of moving a matrix from the sections
/// `held` to the sections `wanted`, one `(row0, row1, col0, col1)` per rank.
#[pyfunction]
#[pyo3(signature = (held, wanted, max_elems = None))]
fn exchange_plan(
    held: Vec<Rect>,
    wanted: Vec<Rect>,
    max_elems: Option<usize>,
) -> PyResult<(usize, Vec<u64>, Vec<usize>)> {
    let sections = |rects: Vec<Rect>| -> Vec<Section> {
        rects
            .into_iter()
            .map(|(r0, r1, c0, c1)| Section::new((r0, r1), (c0, c1)))
            .collect()
    };
    if held.is_empty() || held.len() != wanted.len() {
        return Err(input_err(
            "exchange_plan: held and wanted need one section per rank",
        ));
    }
    let limit = max_elems.unwrap_or(MAX_MESSAGE_ELEMS);
    let plan =
        ExchangePlan::new(sections(held), sections(wanted), limit).map_err(|e| from_core(&e))?;
    let ranks = 0..plan.ranks();
    Ok((
        plan.rounds(),
        ranks.clone().map(|r| plan.bytes_sent(r)).collect(),
        ranks.map(|r| plan.buffer_bytes(r)).collect(),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(distribute_by_cost, m)?)?;
    m.add_function(wrap_pyfunction!(exchange_plan, m)?)
}
