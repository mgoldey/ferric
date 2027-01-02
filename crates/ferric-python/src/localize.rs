//! Orbital localization ([`ferric_mo::localize`]).

use crate::errors::input_err;
use crate::make_err;
use crate::system::ecp_molecule;
use crate::{PyBasisSet, PyMolecule};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_mo::localize::{self as loc, Population, Power, Scheme, Settings, System};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Result of `localize`: localized coefficients, the rotation, centroids.
#[pyclass(frozen, name = "LocalizedOrbitals")]
pub(crate) struct PyLocalizedOrbitals {
    res: loc::Localized,
    method: String,
}

#[pymethods]
impl PyLocalizedOrbitals {
    /// Localized MO coefficients (nao, n), a rotation of the input orbitals.
    fn c_loc<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.res.c_loc)
    }
    /// The orthogonal matrix U (n, n) with `c_loc = c_orbs @ U`.
    fn u<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.res.u)
    }
    /// Orbital centroids <i|r|i> (n, 3) in Bohr.
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.res.centers)
    }
    /// Orbital spreads <r^2> - <r>^2 (n,) in Bohr^2: smaller is more local.
    fn spreads<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        numpy::PyArray1::from_slice(py, &self.res.spreads)
    }
    /// The method name.
    #[getter]
    fn method(&self) -> &str {
        &self.method
    }
    /// Jacobi sweeps run (0 for Cholesky).
    #[getter]
    fn sweeps(&self) -> usize {
        self.res.sweeps
    }
    /// Newton iterations after the sweeps (Foster-Boys only).
    #[getter]
    fn newton_iters(&self) -> usize {
        self.res.newton_iters
    }
    /// Why a converged Foster-Boys result could not be confirmed as a maximum,
    /// or None when that did not come up.
    #[getter]
    fn maximum_unconfirmed(&self) -> Option<&str> {
        self.res.maximum_unconfirmed.as_deref()
    }
    /// The maximized functional at the start and end, or None (Cholesky).
    #[getter]
    fn objective(&self) -> Option<(f64, f64)> {
        self.res.objective
    }
    fn __repr__(&self) -> String {
        format!(
            "LocalizedOrbitals(method='{}', n={}, sweeps={})",
            self.method,
            self.res.c_loc.ncols(),
            self.res.sweeps
        )
    }
}

fn power(p: u8) -> PyResult<Power> {
    match p {
        2 => Ok(Power::Two),
        4 => Ok(Power::Four),
        other => Err(input_err(format!("power must be 2 or 4, got {other}"))),
    }
}

fn settings(max_sweeps: usize, angle_tol: f64) -> PyResult<Settings> {
    if !(angle_tol.is_finite() && angle_tol > 0.0) {
        return Err(input_err(format!(
            "angle_tol must be finite and > 0 (got {angle_tol})"
        )));
    }
    Ok(Settings {
        max_sweeps,
        angle_tol,
        ..Settings::default()
    })
}

/// A function's `**options`: every keyword must be named in `known`, and an
/// absent one reads the same as `None`.
pub(crate) struct Keywords<'a, 'py>(Option<&'a Bound<'py, PyDict>>);

impl<'a, 'py> Keywords<'a, 'py> {
    /// A keyword outside `known` is a `TypeError`.
    pub(crate) fn new(
        function: &str,
        kwargs: Option<&'a Bound<'py, PyDict>>,
        known: &[&str],
    ) -> PyResult<Self> {
        for key in kwargs.iter().flat_map(|k| k.keys()) {
            let key: String = key.extract()?;
            if !known.contains(&key.as_str()) {
                return Err(PyTypeError::new_err(format!(
                    "{function}() got an unexpected keyword argument '{key}'"
                )));
            }
        }
        Ok(Self(kwargs))
    }

    pub(crate) fn get<T>(&self, name: &str) -> PyResult<Option<T>>
    where
        T: for<'b> FromPyObject<'b, 'py>,
    {
        match self.0.map(|k| k.get_item(name)).transpose()?.flatten() {
            Some(value) if !value.is_none() => value
                .extract()
                .map(Some)
                .map_err(|e: <T as FromPyObject<'_, 'py>>::Error| e.into()),
            _ => Ok(None),
        }
    }
}

/// Localize the orthonormal orbitals in the columns of `c_orbs`.
///
/// `method`: "boys" (Foster-Boys), "pipek-mezey", "ibo" (intrinsic bond
/// orbitals), "edmiston-ruedenberg" or "cholesky".
///
/// Keyword options:
///
/// * `population` (Pipek-Mezey): "mulliken" (default) or "lowdin".
/// * `power` (IBO): 2 or 4, default 4.
/// * `aux_basis` (Edmiston-Ruedenberg, required): a JK or RI fitting basis.
/// * `reference_occ` (IBO): the whole occupied block the intrinsic atomic
///   orbitals are built from, when `c_orbs` is only part of it.
/// * `blocks`: list of (start, stop) column ranges rotated separately, for
///   example [(0, n_core), (n_core, n_occ)].
/// * `max_sweeps` (default 500), `angle_tol` (default 1e-8).
/// * `memory_budget_gb` bounds the Edmiston-Ruedenberg factors.
///
/// Newton iterations go on when `max_sweeps` runs out. Raises if they do not
/// converge either.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, c_orbs, method="boys", **options))]
pub(crate) fn localize(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    c_orbs: PyReadonlyArray2<f64>,
    method: &str,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyLocalizedOrbitals> {
    let options = Keywords::new(
        "localize",
        options,
        &[
            "population",
            "power",
            "aux_basis",
            "reference_occ",
            "blocks",
            "max_sweeps",
            "angle_tol",
            "memory_budget_gb",
        ],
    )?;
    let population: Option<String> = options.get("population")?;
    let power: Option<u8> = options.get("power")?;
    let aux_basis: Option<Bound<'_, PyBasisSet>> = options.get("aux_basis")?;
    let reference_occ: Option<PyReadonlyArray2<f64>> = options.get("reference_occ")?;
    let blocks: Option<Vec<(usize, usize)>> = options.get("blocks")?;
    let max_sweeps: Option<usize> = options.get("max_sweeps")?;
    let angle_tol: Option<f64> = options.get("angle_tol")?;
    let memory_budget_gb: Option<f64> = options.get("memory_budget_gb")?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let aux_basis = aux_basis.as_ref().map(|a| a.borrow());
    let emol = ecp_molecule(mol, basis_set);
    let obs = PreparedBasis::new(&emol, &basis_set.inner).map_err(make_err)?;
    let c = c_orbs.as_array().to_owned();
    let reference = reference_occ.map(|r| r.as_array().to_owned());
    let aux = aux_basis
        .as_ref()
        .map(|a| PreparedBasis::new(&emol, &a.inner))
        .transpose()
        .map_err(make_err)?;
    let population = match population.as_deref().unwrap_or("mulliken") {
        "mulliken" => Population::Mulliken,
        "lowdin" => Population::Lowdin,
        other => {
            return Err(input_err(format!(
                "population must be 'mulliken' or 'lowdin', got '{other}'"
            )))
        }
    };
    let ibo_power = power.map_or(Ok(loc::IBO_DEFAULT_POWER), self::power)?;
    let scheme = match method {
        "boys" => Scheme::FosterBoys,
        "pipek-mezey" => Scheme::PipekMezey(population),
        "ibo" => Scheme::Ibo(ibo_power),
        "edmiston-ruedenberg" => Scheme::EdmistonRuedenberg {
            aux: aux.as_ref().ok_or_else(|| {
                input_err("edmiston-ruedenberg needs aux_basis (a JK or RI fitting basis)")
            })?,
        },
        "cholesky" => Scheme::Cholesky,
        other => {
            return Err(input_err(format!(
                "unknown method '{other}': boys, pipek-mezey, ibo, edmiston-ruedenberg, cholesky"
            )))
        }
    };
    let defaults = Settings::default();
    let mut settings = settings(
        max_sweeps.unwrap_or(defaults.max_sweeps),
        angle_tol.unwrap_or(defaults.angle_tol),
    )?;
    settings.memory_budget_bytes =
        ferric_core::memory::resolve_budget_bytes(crate::budget_bytes_from_gb(memory_budget_gb));
    let sys = System {
        mol: &emol,
        obs: &obs,
        obs_bs: &basis_set.inner,
    };
    let res = py
        .detach(|| match &blocks {
            Some(b) => {
                let ranges: Vec<_> = b.iter().map(|&(a, z)| a..z).collect();
                loc::localize_blocks(&sys, scheme, &c, &ranges, reference.as_ref(), &settings)
            }
            None => loc::localize(&sys, scheme, &c, reference.as_ref(), &settings),
        })
        .map_err(make_err)?;
    Ok(PyLocalizedOrbitals {
        res,
        method: method.to_string(),
    })
}

/// The Jacobi kernel on its own, for new functionals: maximize
/// sum_k w_k sum_i (Q^k_ii)^power over rotations U of the orbital basis, for
/// symmetric `operators` of shape (k, n, n). Returns (U, sweeps, (start,
/// end)); the localized coefficients are `c @ U`.
#[pyfunction]
#[pyo3(signature = (operators, weights=None, power=2, max_sweeps=500, angle_tol=1e-8))]
pub(crate) fn jacobi_localize<'py>(
    py: Python<'py>,
    operators: PyReadonlyArray3<f64>,
    weights: Option<Vec<f64>>,
    power: u8,
    max_sweeps: usize,
    angle_tol: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, usize, (f64, f64))> {
    let ops: Vec<Array2<f64>> = operators
        .as_array()
        .outer_iter()
        .map(|m| m.to_owned())
        .collect();
    let Some(n) = ops.first().map(|m| m.nrows()) else {
        return Err(input_err(
            "operators is empty: give at least one (n, n) matrix",
        ));
    };
    let weights = weights.unwrap_or_else(|| vec![1.0; ops.len()]);
    let power = self::power(power)?;
    let settings = settings(max_sweeps, angle_tol)?;
    let run = py
        .detach(|| loc::maximize(ops, &weights, &Array2::eye(n), power, &settings))
        .map_err(make_err)?;
    Ok((run.c_loc.into_pyarray(py), run.sweeps, run.objective))
}

/// Intrinsic atomic orbitals of the occupied orbitals `c_occ`: (nao, n_min)
/// orthonormal coefficients and the atom index of each.
#[pyfunction]
pub(crate) fn intrinsic_atomic_orbitals<'py>(
    py: Python<'py>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    c_occ: PyReadonlyArray2<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Vec<usize>)> {
    let emol = ecp_molecule(mol, basis_set);
    let obs = PreparedBasis::new(&emol, &basis_set.inner).map_err(make_err)?;
    let c = c_occ.as_array().to_owned();
    if c.nrows() != obs.nbasis() {
        return Err(input_err(format!(
            "c_occ rows must equal n_bf={} (got {})",
            obs.nbasis(),
            c.nrows()
        )));
    }
    let (iao, atoms) = loc::operators::intrinsic_atomic_orbitals(&emol, &obs, &basis_set.inner, &c)
        .map_err(make_err)?;
    Ok((iao.into_pyarray(py), atoms))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLocalizedOrbitals>()?;
    m.add_function(wrap_pyfunction!(localize, m)?)?;
    m.add_function(wrap_pyfunction!(jacobi_localize, m)?)?;
    m.add_function(wrap_pyfunction!(intrinsic_atomic_orbitals, m)?)
}
