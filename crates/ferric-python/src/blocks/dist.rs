//! Which MPI rank owns which panel, and what a change of ownership sends
//! (`ferric_tensors::dist`), as pure functions for prototyping a distributed
//! method without a launcher:
//!
//! * `distribute_by_cost(costs, ranks)`: contiguous runs of near-equal cost.
//! * `exchange_plan(held, wanted, max_elems=None)`: the rounds of an exchange
//!   and the bytes each rank sends and buffers.
//! * `drpa_ring_plan(naux, nov, n_freq, ranks, ...)`: widths, traffic and
//!   memory of the distributed dRPA (`ferric_rpa::ring_response`).
//! * `ring_log_det_summands(b_ov, scales, ranks, ...)`: its response ring and
//!   log-determinants on simulated ranks (threads of this process).

use crate::errors::{from_core, input_err};
use ferric_rpa::dist_rpa::drpa_ring_shape;
use ferric_rpa::ring_response::{
    ring_log_det_summands as core_summands, Finish, LocalRows, RingChannel, RingPlan, RingShape,
    RingWidths,
};
use ferric_tensors::dist::fake::run_ranks;
use ferric_tensors::dist::{Distribution, Driver, ExchangePlan, Section, MAX_MESSAGE_ELEMS};
use ferric_tensors::store::{Residency, Tier};
use ndarray::{s, Array1, ArrayViewMut2};
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

/// How the distributed dRPA energy would run: a dict with the widths, and per
/// rank the auxiliary rows, the bytes sent and the planned peak bytes with
/// those rows at each storage tier.
#[pyfunction]
#[pyo3(signature = (naux, nov, n_freq, ranks, memory_budget_gb = None, signed = false))]
fn drpa_ring_plan<'py>(
    py: Python<'py>,
    naux: usize,
    nov: usize,
    n_freq: usize,
    ranks: usize,
    memory_budget_gb: Option<f64>,
    signed: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if naux == 0 || nov == 0 || n_freq == 0 || ranks == 0 {
        return Err(input_err(
            "drpa_ring_plan: naux, nov, n_freq and ranks must be at least 1",
        ));
    }
    let budget =
        ferric_core::memory::resolve_budget_bytes(crate::budget_bytes_from_gb(memory_budget_gb));
    let shape = drpa_ring_shape(naux, nov, n_freq, 1 + usize::from(signed));
    let plan = RingPlan::decide(&shape, ranks, budget).map_err(|e| from_core(&e))?;
    let w = plan.widths();
    let peaks = PyDict::new(py);
    for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
        let bytes: Vec<usize> = (0..ranks).map(|r| plan.peak_bytes(r, tier)).collect();
        peaks.set_item(super::store::tier_name(tier), bytes)?;
    }
    let d = PyDict::new(py);
    d.set_item("panel_rows", w.panel_rows)?;
    d.set_item("freq_batch", w.freq_batch)?;
    d.set_item("planes", w.planes)?;
    d.set_item(
        "aux_rows",
        (0..ranks).map(|r| plan.rows(r)).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "bytes_sent",
        (0..ranks).map(|r| plan.bytes_sent(r)).collect::<Vec<_>>(),
    )?;
    d.set_item("peak_bytes", peaks)?;
    Ok(d)
}

/// `(summands, bytes_sent)`: `ln det eps(iw_k) - tr Pi(iw_k)` for each row
/// `s_k` of `scales`, with `Pi = (B * s_k)(B * s_k)^T` built by the ring of
/// the distributed dRPA over `ranks` simulated ranks, and the bytes each sent.
#[pyfunction]
#[pyo3(signature = (b_ov, scales, ranks, widths = None, n_pos = None))]
fn ring_log_det_summands(
    py: Python<'_>,
    b_ov: PyReadonlyArray2<'_, f64>,
    scales: PyReadonlyArray2<'_, f64>,
    ranks: usize,
    widths: Option<(usize, usize, usize)>,
    n_pos: Option<usize>,
) -> PyResult<(Vec<f64>, Vec<u64>)> {
    let (b, scales) = (b_ov.as_array(), scales.as_array());
    let (rows, nov) = b.dim();
    if ranks == 0 || rows == 0 || nov == 0 || scales.nrows() == 0 {
        return Err(input_err(
            "ring_log_det_summands: b_ov, scales and ranks must not be empty",
        ));
    }
    if scales.ncols() != nov || n_pos.is_some_and(|n| n > rows) {
        return Err(input_err(format!(
            "ring_log_det_summands: scales {:?} and n_pos {n_pos:?} for b_ov {:?}",
            scales.dim(),
            b.dim()
        )));
    }
    let shape = RingShape {
        rows,
        novs: vec![nov],
        n_freq: scales.nrows(),
        resident: 0,
        producer: 0,
    };
    let (panel_rows, freq_batch, planes) = widths.unwrap_or((rows, shape.n_freq, 1));
    let widths = RingWidths {
        panel_rows,
        freq_batch,
        planes,
    };
    let plan = RingPlan::with_widths(&shape, ranks, widths, usize::MAX);
    let finish = n_pos.map_or(Finish::Dielectric, |n_pos| Finish::Signed { n_pos });
    let scales: Vec<Array1<f64>> = scales.outer_iter().map(|r| r.to_owned()).collect();
    let out = py.allow_threads(|| {
        run_ranks(ranks, |comm| {
            let driver = Driver::enter(comm)?;
            let fill = |p0: usize, mut out: ArrayViewMut2<'_, f64>| {
                let rows = out.nrows();
                out.assign(&b.slice(s![p0..p0 + rows, ..]));
                Ok(())
            };
            let residency = Residency::memory(plan.widths().panel_rows);
            let rows = LocalRows::build(plan.layout(nov), driver.rank(), residency, &fill);
            // The values are in memory already: this fails on no rank or on all.
            let channels = [RingChannel {
                rows: rows?,
                scales: scales.clone(),
            }];
            let summands = core_summands(&driver, &plan, &channels, finish)?;
            Ok::<_, ferric_core::FerricError>((summands, driver.bytes_sent()))
        })
    });
    let mut summands = Vec::new();
    let mut sent = Vec::with_capacity(ranks);
    for (rank, _) in out {
        let (values, bytes) = rank.map_err(|e| from_core(&e))?;
        summands = values;
        sent.push(bytes);
    }
    Ok((summands, sent))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(distribute_by_cost, m)?)?;
    m.add_function(wrap_pyfunction!(exchange_plan, m)?)?;
    m.add_function(wrap_pyfunction!(drpa_ring_plan, m)?)?;
    m.add_function(wrap_pyfunction!(ring_log_det_summands, m)?)
}
