//! The unit of a driver's range-separation or attenuation `omega`.
//!
//! The drivers that take an `omega` read it in Å⁻¹, except `run_double_hybrid`,
//! which reads Bohr⁻¹: a factor of 1.89 that no result shows. `omega_ang` and
//! `omega_bohr` state the unit in the name and work on all of them. The bare
//! `omega` keeps its old meaning and warns, naming the unit it was read in.
//!
//! The integral building blocks (`AoIntegrals`, `compute_eri3_mo`, ...) are one
//! layer in atomic units and keep a plain `omega` in Bohr⁻¹.

use ferric_core::units::BOHR_INV_PER_ANG_INV;
use pyo3::prelude::*;

/// Unit of an `omega` value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OmegaUnit {
    AngstromInverse,
    BohrInverse,
}

impl OmegaUnit {
    /// The keyword that states this unit, and the unit in words.
    fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::AngstromInverse => ("omega_ang", "1/Angstrom"),
            Self::BohrInverse => ("omega_bohr", "1/Bohr"),
        }
    }

    /// Factor that takes a value in this unit to `to`.
    pub(crate) fn factor_to(self, to: Self) -> f64 {
        match (self, to) {
            (Self::AngstromInverse, Self::BohrInverse) => BOHR_INV_PER_ANG_INV,
            (Self::BohrInverse, Self::AngstromInverse) => 1.0 / BOHR_INV_PER_ANG_INV,
            _ => 1.0,
        }
    }
}

/// The one `omega` the caller gave and its unit. `omega` is read in
/// `driver_unit` with a `FutureWarning` (shown by default); more than one of
/// the three is a `ValueError`.
pub(crate) fn pick<T>(
    py: Python<'_>,
    driver: &str,
    driver_unit: OmegaUnit,
    omega: Option<T>,
    omega_ang: Option<T>,
    omega_bohr: Option<T>,
) -> PyResult<Option<(T, OmegaUnit)>> {
    match (omega, omega_ang, omega_bohr) {
        (None, None, None) => Ok(None),
        (None, Some(w), None) => Ok(Some((w, OmegaUnit::AngstromInverse))),
        (None, None, Some(w)) => Ok(Some((w, OmegaUnit::BohrInverse))),
        (Some(w), None, None) => {
            let (key, unit) = driver_unit.names();
            let msg = std::ffi::CString::new(format!(
                "{driver}: `omega` does not name its unit and was read in {unit}; pass \
                 `{key}` (the same number) or the other of `omega_ang` (1/Angstrom) and \
                 `omega_bohr` (1/Bohr)"
            ))
            .expect("no NUL in a formatted name");
            // Not swallowed: under `-W error` it must raise.
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyFutureWarning>(),
                &msg,
                1,
            )?;
            Ok(Some((w, driver_unit)))
        }
        _ => Err(crate::errors::input_err(format!(
            "{driver}: `omega`, `omega_ang` and `omega_bohr` are one setting; pass only one"
        ))),
    }
}

/// [`pick`] for a plain number, converted to `driver_unit`.
pub(crate) fn resolve(
    py: Python<'_>,
    driver: &str,
    driver_unit: OmegaUnit,
    omega: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<Option<f64>> {
    let picked = pick(py, driver, driver_unit, omega, omega_ang, omega_bohr)?;
    Ok(picked.map(|(w, unit)| w * unit.factor_to(driver_unit)))
}
