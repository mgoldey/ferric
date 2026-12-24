//! The shared third-order pieces, for prototyping a doubles residual of a
//! closed-shell or spin-blocked reference
//! (`ferric_tensors::contract::{spin_ladder, rings}`,
//! `ferric_mp2::third_order`).
//!
//! A same-spin block is stored as its strict pairs `(i<j)` x `(a<b)`, a
//! mixed-spin one as `(i,J)` x `(a,B)`, one occupied pair per `PanelStore`
//! row. `no` and `nv` are one count for a same-spin block and a pair of counts
//! `(first spin, second spin)` for a mixed one.

use super::exact_mo::PyVvBlocks;
use super::ladder::{packed_taus, tau_dims};
use super::make_err;
use super::memory_plan::PyMemoryPlan;
use super::store::{lift, PyPanelStore, PyPanels};
use crate::errors::input_err;
use ferric_core::FerricError;
use ferric_mp2::opmp3_closed_shell::{cs_mp3_plan, cs_opmp3_layout_with, CsOpmp3Shape};
use ferric_mp2::third_order::Output;
use ferric_mp2::u_mp3::{u_mp3_plan, UMp3Dims, UMp3EriKind};
use ferric_tensors::contract::ladder::{ri_ladder_overlap as packed_overlap, VvSource};
use ferric_tensors::contract::rings::{self, Fixed, SlabPanel, StrictPanel};
use ferric_tensors::contract::spin_ladder::{self as sl, LadderOut, SpinPair};
use ferric_tensors::store::StoragePolicy;
use ndarray::Array2;
use numpy::{
    PyArray2, PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// One count, or one per spin.
#[derive(FromPyObject, Clone, Copy)]
enum PerSpin {
    One(usize),
    Two([usize; 2]),
}

/// The spin block of `no` occupied and `nv` virtual orbitals.
fn spin_pair(no: PerSpin, nv: PerSpin) -> PyResult<SpinPair> {
    match (no, nv) {
        (PerSpin::One(no), PerSpin::One(nv)) => Ok(SpinPair::Same { no, nv }),
        (PerSpin::Two(no), PerSpin::Two(nv)) => Ok(SpinPair::Mixed { no, nv }),
        _ => Err(input_err(
            "no and nv must both be one count (same spin) or both a pair (mixed spin)",
        )),
    }
}

/// The first source of a ladder: factors, or the integrals themselves.
#[derive(FromPyObject)]
enum LadderSource<'py> {
    Factors(PyRefMut<'py, PyPanels>),
    Blocks(PyRefMut<'py, PyVvBlocks>),
}

/// `f` on the ladder source of `pair`: one `Panels` (same spin) or two
/// (mixed), or one `VvBlocks`, an exception of a Python producer behind any
/// re-raised.
fn with_source(
    pair: SpinPair,
    source: LadderSource<'_>,
    second: Option<PyRefMut<'_, PyPanels>>,
    f: impl FnOnce(VvSource<'_, 'static>) -> Result<(), FerricError>,
) -> PyResult<()> {
    match (source, second) {
        (LadderSource::Factors(b_vv), second) => with_factors(pair, b_vv, second, f),
        (LadderSource::Blocks(v), None) => with_blocks(pair, v, f),
        (LadderSource::Blocks(_), Some(_)) => Err(input_err("VvBlocks takes no b_vv_second")),
    }
}

/// [`with_source`] of the integrals themselves.
fn with_blocks(
    pair: SpinPair,
    mut v: PyRefMut<'_, PyVvBlocks>,
    f: impl FnOnce(VvSource<'_, 'static>) -> Result<(), FerricError>,
) -> PyResult<()> {
    let nv = match pair {
        SpinPair::Same { nv, .. } => (nv, nv),
        SpinPair::Mixed { nv, .. } => (nv[0], nv[1]),
    };
    if v.dims != nv {
        return Err(input_err(format!(
            "VvBlocks over {:?} virtual orbitals for a block of {nv:?}",
            v.dims
        )));
    }
    let v = &mut *v;
    f(VvSource::Blocks(&mut v.inner)).map_err(|e| lift(&v.err, e))
}

/// [`with_source`] of factors.
fn with_factors(
    pair: SpinPair,
    mut b_vv: PyRefMut<'_, PyPanels>,
    second: Option<PyRefMut<'_, PyPanels>>,
    f: impl FnOnce(VvSource<'_, 'static>) -> Result<(), FerricError>,
) -> PyResult<()> {
    let b_vv = &mut *b_vv;
    match (pair, second) {
        (SpinPair::Same { .. }, None) => {
            f(VvSource::Same(&mut b_vv.inner)).map_err(|e| lift(&b_vv.err, e))
        }
        (SpinPair::Mixed { .. }, Some(mut second)) => {
            let second = &mut *second;
            let vv = VvSource::Mixed {
                outer: &mut second.inner,
                inner: &mut b_vv.inner,
            };
            f(vv).map_err(|e| {
                let from_second = second.err.borrow().is_some();
                lift(if from_second { &second.err } else { &b_vv.err }, e)
            })
        }
        _ => Err(input_err(
            "a mixed-spin block takes b_vv_second, a same-spin one does not",
        )),
    }
}

/// The particle-particle ladder `Z_ijab = sum_cd (ac|bd) T_ijcd` of one spin
/// block, over the stored pairs and in the layout of `t`
/// (`ferric_tensors::contract::spin_ladder::spin_ladder_into`). `b_vv` is
/// `Panels` `(naux, nv*nv)`; a mixed block takes the first spin's there and
/// the second spin's as `b_vv_second`, with the same rows per panel. Either
/// takes one `VvBlocks` of the integrals as `b_vv` instead. `rows` virtual
/// pairs are formed at once (default: all).
#[pyfunction]
#[pyo3(signature = (b_vv, t, no, nv, b_vv_second=None, rows=None))]
fn spin_ladder<'py>(
    py: Python<'py>,
    b_vv: LadderSource<'py>,
    t: PyRef<'py, PyPanelStore>,
    no: PerSpin,
    nv: PerSpin,
    b_vv_second: Option<PyRefMut<'py, PyPanels>>,
    rows: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pair = spin_pair(no, nv)?;
    let rows = rows.unwrap_or(usize::MAX).max(1);
    let mut z = Array2::<f64>::zeros((pair.rows(), pair.cols()));
    let out = z.as_slice_mut().expect("fresh");
    with_source(pair, b_vv, b_vv_second, |vv| {
        sl::spin_ladder_into(vv, pair, &t.inner, rows, out)
    })?;
    Ok(PyArray2::from_owned_array(py, z))
}

/// `sum Z T` of `spin_ladder` over the stored pairs, with no ladder kept
/// (`ferric_tensors::contract::spin_ladder::spin_ladder`): the ladder's part
/// of a third-order energy.
#[pyfunction]
#[pyo3(signature = (b_vv, t, no, nv, b_vv_second=None, rows=None))]
fn spin_ladder_overlap<'py>(
    b_vv: LadderSource<'py>,
    t: PyRef<'py, PyPanelStore>,
    no: PerSpin,
    nv: PerSpin,
    b_vv_second: Option<PyRefMut<'py, PyPanels>>,
    rows: Option<usize>,
) -> PyResult<f64> {
    let pair = spin_pair(no, nv)?;
    let rows = rows.unwrap_or(usize::MAX).max(1);
    let mut e = 0.0;
    with_source(pair, b_vv, b_vv_second, |vv| {
        sl::spin_ladder(vv, pair, &t.inner, rows, LadderOut::Overlap(&mut e))
    })?;
    Ok(e)
}

/// f64 of scratch one block of `rows` virtual pairs of `spin_ladder` holds
/// (`ferric_tensors::contract::spin_ladder::spin_ladder_block_elems`).
#[pyfunction]
fn spin_ladder_block_elems(no: PerSpin, nv: PerSpin, rows: usize) -> PyResult<usize> {
    Ok(sl::spin_ladder_block_elems(spin_pair(no, nv)?, rows))
}

/// The overlap of the closed-shell ladder with the pair-symmetric `tau`
/// `(no, no, nv, nv)` it is formed from, as `(plus, minus)`: `sum Z_ijab
/// tau_ijab` is their sum and `sum Z_ijab tau_ijba` their difference
/// (`ferric_tensors::contract::ladder::ri_ladder_overlap`). `rows` packed
/// pairs `(a, b >= a)` are formed at once (default: all).
#[pyfunction]
#[pyo3(signature = (b_vv, tau, rows=None))]
fn ri_ladder_overlap(
    mut b_vv: PyRefMut<'_, PyPanels>,
    tau: PyReadonlyArray4<'_, f64>,
    rows: Option<usize>,
) -> PyResult<(f64, f64)> {
    let dims = tau_dims(tau.shape())?;
    let (tp, tm) = packed_taus(&tau, dims)?;
    let p = &mut *b_vv;
    let rows = rows.unwrap_or(usize::MAX).max(1);
    packed_overlap(&mut p.inner, dims, (&tp, &tm), rows).map_err(|e| lift(&p.err, e))
}

/// The hole-hole matrix of a doubles residual from `img[(i k), (j l)] =
/// (ik|jl)`: `V[(i j), (k l)] = (ik|jl)` with `no` orbitals of the first and
/// `no_second` of the second electron (default: the same), or with `strict`
/// `V[(i<j), (k<l)] = (ik|jl) - (il|jk)`
/// (`ferric_tensors::contract::spin_ladder::hole_matrix`).
#[pyfunction]
#[pyo3(signature = (img, no, no_second=None, strict=false))]
fn hole_matrix<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, f64>,
    no: usize,
    no_second: Option<usize>,
    strict: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let other = no_second.unwrap_or(no);
    if strict && other != no {
        return Err(input_err("strict pairs need the same orbitals twice"));
    }
    if img.shape() != [no * no, other * other] {
        return Err(input_err(format!(
            "img has shape {:?}, expected ({}, {})",
            img.shape(),
            no * no,
            other * other
        )));
    }
    let img = img.as_array().as_standard_layout().into_owned();
    let pair = if strict {
        SpinPair::Same { no, nv: 0 }
    } else {
        SpinPair::Mixed {
            no: [no, other],
            nv: [0; 2],
        }
    };
    let v = sl::hole_matrix(pair, img.view());
    Ok(PyArray2::from_owned_array(py, v))
}

/// Shape check of a ring product: `rows` rows, whole `ny`-blocks of the free
/// occupied indices `l0..l1`.
fn check_src(shape: &[usize], rows: usize, (l0, l1): (usize, usize), ny: usize) -> PyResult<()> {
    let want = [rows, (l1 - l0) * ny];
    if shape == want {
        return Ok(());
    }
    Err(input_err(format!(
        "src has shape {shape:?}, expected {want:?} (free occupied indices {l0}..{l1})"
    )))
}

/// Add `f * src`, a ring product formed at one fixed occupied index, into the
/// slabs `panel[i - i0, l, a, b]` of the first indices from `i0` on, in place
/// (`ferric_tensors::contract::rings::SlabPanel`). `fixed` is the first index
/// `i` (`src` `(na, n2*nb)`, every `l`), or with `second` the second one (`src`
/// `(na, n1*nb)`, the panel's `i`). `swapped`: `src`'s rows are the virtuals
/// `b` and its columns `(l, a)`. A first index outside the panel adds nothing.
#[pyfunction]
#[pyo3(signature = (panel, fixed, src, i0=0, second=false, swapped=false, f=1.0))]
fn ring_slab_add(
    panel: Bound<'_, PyArray4<f64>>,
    fixed: usize,
    src: PyReadonlyArray2<'_, f64>,
    i0: usize,
    second: bool,
    swapped: bool,
    f: f64,
) -> PyResult<()> {
    let not_contiguous = || input_err("panel must be C-contiguous");
    if !panel.is_c_contiguous() {
        return Err(not_contiguous());
    }
    let [n1, n2, na, nb] = *panel.shape() else {
        return Err(input_err("panel must have four axes"));
    };
    if second && fixed >= n2 {
        return Err(input_err(format!("fixed = {fixed}: the panel has {n2}")));
    }
    let at = if second {
        Fixed::Second(fixed)
    } else {
        Fixed::First(fixed)
    };
    let mut rw = panel.readwrite();
    let mut p = SlabPanel {
        range: (i0, i0 + n1),
        n2,
        nv: (na, nb),
        data: rw.as_slice_mut().map_err(|_| not_contiguous())?,
    };
    let Some(l) = p.columns_of(at) else {
        return Ok(());
    };
    let (rows, ny) = if swapped { (nb, na) } else { (na, nb) };
    check_src(src.shape(), rows, l, ny)?;
    p.add(at, swapped, f, src.as_array());
    Ok(())
}

/// Antisymmetrize the ring product `src[a, (l, b)] = X_iajb` of one `i` into
/// the strict pairs of `dims = (no, nv)` whose first index is in `first =
/// (i0, i1)`, in place: `R_ijab += X_iajb - X_jaib - X_ibja + X_jbia`, the terms
/// with this `i` (`ferric_tensors::contract::rings::StrictPanel`). `panel` is
/// `(pairs, nv*(nv-1)/2)`; `src` covers the free indices from
/// `ring_strict_columns`.
#[pyfunction]
fn ring_strict_add(
    panel: Bound<'_, PyArray2<f64>>,
    dims: (usize, usize),
    first: (usize, usize),
    i: usize,
    src: PyReadonlyArray2<'_, f64>,
) -> PyResult<()> {
    let ((no, nv), (i0, i1)) = (dims, first);
    let bad = || {
        input_err(format!(
            "panel must be the C-contiguous strict pairs {i0}..{i1} of no = {no}, nv = {nv}, \
             not {:?}",
            panel.shape()
        ))
    };
    if i0 > i1 || i1 > no || i >= no || !panel.is_c_contiguous() {
        return Err(bad());
    }
    let pair = SpinPair::Same { no, nv };
    if panel.shape() != [pair.row_start(i1) - pair.row_start(i0), pair.cols()] {
        return Err(bad());
    }
    let mut rw = panel.readwrite();
    let mut p = StrictPanel {
        range: (i0, i1),
        no,
        nv,
        data: rw.as_slice_mut().map_err(|_| bad())?,
    };
    if let Some(l) = p.columns_of(i) {
        check_src(src.shape(), nv, l, nv)?;
        p.add(i, l.0, src.as_array());
    }
    Ok(())
}

/// The free occupied indices `(l0, l1)` a ring product at fixed `i` must cover
/// for the strict pairs with first index in `first = (i0, i1)`, or `None` when no pair
/// of them holds `i`.
#[pyfunction]
fn ring_strict_columns(no: usize, first: (usize, usize), i: usize) -> Option<(usize, usize)> {
    let p = StrictPanel {
        range: first,
        no,
        nv: 0,
        data: &mut [],
    };
    p.columns_of(i)
}

/// The full antisymmetric slab `T[i, k]` `(nv, nv)` of a `PanelStore` of
/// strict pairs; zero for `i == k`
/// (`ferric_tensors::contract::rings::strict_slab`).
#[pyfunction]
fn strict_slab<'py>(
    py: Python<'py>,
    t: PyRef<'py, PyPanelStore>,
    no: usize,
    nv: usize,
    i: usize,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pair = SpinPair::Same { no, nv };
    if (t.inner.rows(), t.inner.cols()) != (pair.rows(), pair.cols()) || i >= no || k >= no {
        return Err(input_err(format!(
            "slab ({i}, {k}) of a {}x{} store is not one of no = {no}, nv = {nv}",
            t.inner.rows(),
            t.inner.cols()
        )));
    }
    let mut out = Array2::zeros((nv, nv));
    rings::strict_slab(&t.inner, (no, nv), (i, k), &mut Vec::new(), &mut out).map_err(make_err)?;
    Ok(PyArray2::from_owned_array(py, out))
}

/// `(no, nv, nbas, naux)` of a third-order run.
type PlanShape = (PerSpin, PerSpin, usize, Option<usize>);

/// The `(widths, plan)` a third-order run would take under `budget_bytes`,
/// from its shape `(no, nv, nbas, naux)` alone (`ferric_mp2::third_order`):
/// `widths` is a dict of `pp_rows`, `vv_rows`, `t1_rows`, `k_batch`, `k_block`,
/// `r_occ`, `ao_rows` and `build_rows`, `plan` a `MemoryPlan` whose `check()` refuses
/// below the narrowest plan. `no` and `nv` are one count for a closed shell, a
/// pair for an unrestricted reference; `naux = None` means exact integrals
/// (unrestricted only). `output` is `"energies"` (MP2 and MP3) or `"w"` (the
/// matrices of the OP-MP3 family). `disk_free`: free scratch bytes (`None`:
/// ample).
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, output="energies", policy="auto", disk_free=None))]
fn third_order_plan<'py>(
    py: Python<'py>,
    shape: PlanShape,
    budget_bytes: usize,
    output: &str,
    policy: &str,
    disk_free: Option<u64>,
) -> PyResult<(Bound<'py, PyDict>, PyMemoryPlan)> {
    let output = match output {
        "energies" => Output::Energies,
        "w" => Output::W,
        other => {
            return Err(input_err(format!(
                "output {other:?}: expected \"energies\" or \"w\""
            )))
        }
    };
    let policy: StoragePolicy = policy.parse().map_err(input_err)?;
    let (no, nv, nbas, naux) = shape;
    let (w, plan) = match (spin_pair(no, nv)?, naux) {
        (SpinPair::Same { no, nv }, Some(naux)) => {
            let shape = CsOpmp3Shape { no, nv, nbas, naux };
            match output {
                Output::Energies => cs_mp3_plan(shape, budget_bytes, policy, disk_free),
                Output::W => {
                    let l = cs_opmp3_layout_with(shape, budget_bytes, policy, disk_free);
                    (l.widths, l.plan)
                }
            }
        }
        (SpinPair::Same { .. }, None) => {
            return Err(input_err("the closed-shell route needs an auxiliary basis"))
        }
        (SpinPair::Mixed { no, nv }, naux) => {
            let dims = UMp3Dims {
                no_a: no[0],
                no_b: no[1],
                nv_a: nv[0],
                nv_b: nv[1],
                nbas,
                naux: naux.unwrap_or(0),
                frozen_core: 0,
            };
            let kind = naux.map_or(UMp3EriKind::Exact, |_| UMp3EriKind::Ri);
            u_mp3_plan(dims, kind, output, budget_bytes, (policy, disk_free))
        }
    };
    let d = PyDict::new(py);
    for (name, rows) in [
        ("pp_rows", w.pp_rows),
        ("vv_rows", w.vv_rows),
        ("t1_rows", w.t1_rows),
        ("k_batch", w.k_batch),
        ("k_block", w.k_block),
        ("r_occ", w.r_occ),
        ("ao_rows", w.ao_rows),
        ("build_rows", w.build_rows),
    ] {
        d.set_item(name, rows)?;
    }
    Ok((d, PyMemoryPlan { inner: plan }))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spin_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(spin_ladder_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(spin_ladder_block_elems, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ladder_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(hole_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(ring_slab_add, m)?)?;
    m.add_function(wrap_pyfunction!(ring_strict_add, m)?)?;
    m.add_function(wrap_pyfunction!(ring_strict_columns, m)?)?;
    m.add_function(wrap_pyfunction!(strict_slab, m)?)?;
    m.add_function(wrap_pyfunction!(third_order_plan, m)?)
}
