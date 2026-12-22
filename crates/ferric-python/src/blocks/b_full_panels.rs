//! The RI-MP2 gradient's `b_full` as MO-row panels and what reads it:
//! `ri_imat_panels(x_ov, b_full, ...)`, the Lagrangian matrix `Imat` from
//! `b_full` panels at any panel height and storage tier
//! ([`ferric_mp2::zvector::build_imat_ri_panels`]), and
//! `rows_residency(...)`, where a row-panelled tensor lives and its panel
//! height ([`ferric_mp2::mo_factors::rows_residency`]), and
//! `split_ao_source(...)`, how a budget divides between an AO source and the
//! tensor streamed out of it ([`ferric_mp2::mo_factors::split_ao_source`]),
//! for prototyping RI gradients and budget decisions in numpy.

use super::make_err;
use ferric_core::orbitals::OrbitalSpace;
use ferric_tensors::store::{Panels, Residency, Tier};
use numpy::{PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

/// `Imat` (`(nmo, nmo)`) from `x_ov` (`(naux, nocc·nvir)`) and `b_full`
/// (`(naux, nmo, nmo)`, `V^{-1/2}`-dressed):
/// `Imat[q, i] = −2 Σ_{P,a} x_ov[P,ia] b_full[P,q,a]`,
/// `Imat[q, a] = −2 Σ_{P,i} x_ov[P,ia] b_full[P,q,i]` (active occupied from
/// `first_occ`, virtuals from `nocc_total`; other columns zero). `b_full` is
/// held as MO-row panels of `panel_rows` rows (default all; else a multiple
/// of 8, the GEMM row block), `storage` "memory", "disk" or "recompute":
/// neither changes a bit.
#[pyfunction]
#[pyo3(signature = (
    x_ov, b_full, nocc, nocc_total, first_occ=0, panel_rows=None, storage="memory"
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn ri_imat_panels<'py>(
    py: Python<'py>,
    x_ov: PyReadonlyArray2<'py, f64>,
    b_full: PyReadonlyArray3<'py, f64>,
    nocc: usize,
    nocc_total: usize,
    first_occ: usize,
    panel_rows: Option<usize>,
    storage: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let tier = super::store::parse_tier(storage)?;
    let x = x_ov.as_array().as_standard_layout().to_owned();
    let b = b_full.as_array().as_standard_layout().to_owned();
    let (naux, nmo, nmo2) = b.dim();
    if nmo != nmo2 || x.nrows() != naux || nocc == 0 || !x.ncols().is_multiple_of(nocc) {
        return Err(crate::errors::input_err(format!(
            "b_full is {:?} and x_ov {:?}: need (naux, nmo, nmo) and (naux, nocc*nvir) \
             with nocc={nocc}",
            b.dim(),
            x.dim()
        )));
    }
    let nvir = x.ncols() / nocc;
    if first_occ + nocc > nocc_total || nocc_total + nvir != nmo {
        return Err(crate::errors::input_err(format!(
            "nocc={nocc} from {first_occ}, nocc_total={nocc_total}, nvir={nvir}: not a \
             split of the {nmo} MOs"
        )));
    }
    let orb = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
    let res = Residency {
        tier,
        panel_rows: panel_rows.unwrap_or(nmo).clamp(1, nmo.max(1)),
    };
    let imat = py
        .allow_threads(|| {
            let bs = b.as_slice().expect("standard layout");
            // Panel of rows [q0, q0 + n): the aux-major block b[:, q0..q0+n, :].
            let mut panels = Panels::build(nmo, naux * nmo, "python b_full", &res, |q0, mut v| {
                let n = v.nrows();
                let out = v.as_slice_mut().expect("a whole panel is contiguous");
                for p in 0..naux {
                    let src = (p * nmo + q0) * nmo;
                    out[p * n * nmo..(p + 1) * n * nmo].copy_from_slice(&bs[src..src + n * nmo]);
                }
                Ok(())
            })?;
            ferric_mp2::zvector::build_imat_ri_panels(
                &x,
                &mut panels,
                &orb,
                ferric_core::worker_width::WorkerWidth::UNBOUNDED,
            )
        })
        .map_err(make_err)?;
    Ok(PyArray2::from_owned_array(py, imat))
}

/// How `budget_bytes` divides between the AO `(P|μν)` source `(naux, nao²)`
/// and a tensor streamed out of it, beside `resident_bytes`, as
/// `(source_budget, beside)`: the budget to build the source at, and the
/// `resident_bytes` to pass `rows_residency` for the tensor. `whole_bytes` is
/// the tensor, `chunk_bytes` the MO chunk its one pass holds, `floor_bytes`
/// its narrowest live panels.
#[pyfunction]
#[pyo3(signature = (
    naux, nao, whole_bytes, resident_bytes, budget_bytes, chunk_bytes=0, floor_bytes=0
))]
pub(super) fn split_ao_source(
    naux: usize,
    nao: usize,
    whole_bytes: usize,
    resident_bytes: usize,
    budget_bytes: usize,
    chunk_bytes: usize,
    floor_bytes: usize,
) -> (usize, usize) {
    let s = ferric_mp2::mo_factors::split_ao_source(
        (naux, nao),
        ferric_mp2::mo_factors::StreamedBytes {
            whole: whole_bytes,
            chunk: chunk_bytes,
            floor: floor_bytes,
        },
        resident_bytes,
        budget_bytes,
    );
    (s.source_budget, s.beside)
}

/// Where a tensor of `rows × cols` f64 lives beside `resident_bytes` under
/// `budget_bytes`, as `(storage, panel_rows)`: every row in one panel when
/// it fits, else the widest multiple of `align` whose `live` panels fit;
/// then "memory", "disk" or (when `recomputable`) "recompute" under the
/// process storage policy. Refuses only when nothing fits.
#[pyfunction]
#[pyo3(signature = (rows, cols, resident_bytes, budget_bytes, align=1, live=2, recomputable=true))]
pub(super) fn rows_residency(
    rows: usize,
    cols: usize,
    resident_bytes: usize,
    budget_bytes: usize,
    align: usize,
    live: usize,
    recomputable: bool,
) -> PyResult<(&'static str, usize)> {
    let r = ferric_mp2::mo_factors::rows_residency(
        "python rows_residency",
        ferric_mp2::mo_factors::RowPanelShape {
            rows,
            cols,
            align,
            live,
            recomputable,
        },
        resident_bytes,
        budget_bytes,
    )
    .map_err(make_err)?;
    let storage = match r.tier {
        Tier::Memory => "memory",
        Tier::Disk => "disk",
        Tier::Recompute => "recompute",
    };
    Ok((storage, r.panel_rows))
}
