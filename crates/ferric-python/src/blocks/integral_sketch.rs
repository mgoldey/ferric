//! `sketch_pair_integrals` and `sketch_gaussians`: which rows and columns of the pair
//! integrals of local fits are worth making (`ferric_mp2::robust_fit::sketch`), for
//! prototyping local correlation in Python.

use crate::errors::input_err;
use ferric_mp2::robust_fit::sketch::{gaussians, PairSketch, SketchCut, SKETCH};
use ferric_mp2::robust_fit::{DenseInputs, FitDomain, FitFrame, FitStore, FitTiles};
use ferric_tensors::store::Tier;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// `(k, j, rows, cols)`.
type Kept = (usize, usize, Vec<usize>, Vec<usize>);

/// The rows of the Gaussian matrix for some virtuals.
#[pyfunction]
fn sketch_gaussians(py: Python<'_>, virtuals: Vec<usize>) -> PyResult<Bound<'_, PyArray2<f64>>> {
    // the numbers of a row are counted from 2 SKETCH times its index
    if let Some(a) = virtuals.iter().find(|&&a| a >= usize::MAX / (2 * SKETCH)) {
        return Err(input_err(format!(
            "sketch_gaussians: index {a} is too large"
        )));
    }
    Ok(gaussians(&virtuals).into_pyarray(py))
}

/// `Err` unless the shapes fit and every domain lists shells once, ascending.
fn check(
    (b, v): ((usize, usize), (usize, usize)),
    dims: &[usize],
    domains: &[Vec<usize>],
) -> PyResult<()> {
    let naux = dims.iter().try_fold(0usize, |n, &d| n.checked_add(d));
    let naux =
        naux.ok_or_else(|| input_err("sketch_pair_integrals: the shells have too many functions"))?;
    if v != (naux, naux) || b.0 != naux {
        return Err(input_err(format!(
            "sketch_pair_integrals: the shells have {naux} functions, the metric is {v:?} and \
             b has {} rows",
            b.0
        )));
    }
    if domains.is_empty() || b.1 == 0 || b.1 % domains.len() != 0 {
        return Err(input_err(format!(
            "sketch_pair_integrals: {} columns of b for {} occupieds",
            b.1,
            domains.len()
        )));
    }
    let good = |d: &Vec<usize>| {
        let last = d.last().is_some_and(|&p| p < dims.len());
        last && d.windows(2).all(|w| w[0] < w[1])
    };
    match domains.iter().position(|d| !good(d)) {
        None => Ok(()),
        Some(k) => Err(input_err(format!(
            "sketch_pair_integrals: domain {k} is not an ascending list of shells"
        ))),
    }
}

/// The kept rows and columns of every pair `k <= j` whose integrals are worth making.
#[pyfunction]
#[pyo3(signature = (b, metric, shell_dims, domains, row_cut, pair_cut))]
fn sketch_pair_integrals(
    py: Python<'_>,
    b: PyReadonlyArray2<'_, f64>,
    metric: PyReadonlyArray2<'_, f64>,
    shell_dims: Vec<usize>,
    domains: Vec<Vec<usize>>,
    row_cut: f64,
    pair_cut: f64,
) -> PyResult<Vec<Kept>> {
    let (b, v) = (b.as_array(), metric.as_array());
    check((b.dim(), v.dim()), &shell_dims, &domains)?;
    let (no, first) = (domains.len(), |n: &mut usize, d: &usize| {
        *n += d;
        Some(*n - d)
    });
    let offsets: Vec<usize> = shell_dims.iter().scan(0, first).collect();
    let nv = b.ncols() / no;
    let inputs = DenseInputs {
        dims: &shell_dims,
        offsets: &offsets,
        v,
        b,
        nv,
    };
    let cut = SketchCut {
        row: row_cut,
        pair: pair_cut,
    };
    let kept = py.detach(|| {
        let frame = |(k, shells): (usize, Vec<usize>)| {
            let rest = (0..shell_dims.len()).filter(|p| !shells.contains(p));
            let rest = rest.collect();
            let u = vec![0.0; shells.len()];
            FitFrame::new(&inputs, k, FitDomain { shells, u }, (0..nv).collect(), rest)
        };
        let frames = domains.into_iter().enumerate().map(frame);
        let frames = frames.collect::<Result<Vec<_>, _>>()?;
        let sketch = PairSketch {
            tiles: &FitTiles {
                inputs: &inputs,
                fits: &FitStore::new(inputs, frames, Tier::Memory, usize::MAX)?,
                scale: 1.0,
            },
            later: &(0..no).map(|k| (k..no).collect()).collect::<Vec<_>>(),
            near: &|_, _| true,
            cut,
            at_once: no,
            room: usize::MAX,
        };
        sketch.kept().map(|(kept, _)| kept)
    });
    let kept = kept.map_err(input_err)?.into_iter().enumerate();
    Ok(kept
        .flat_map(|(k, row)| row.into_iter().map(move |p| (k, p.j, p.rows, p.cols)))
        .collect())
}

/// Register the functions of this file on the `ferric` module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sketch_gaussians, m)?)?;
    m.add_function(wrap_pyfunction!(sketch_pair_integrals, m)?)
}
