//! `mp2_t2_densities(b_ov, eps, nocc, nocc_total, ...)`: the closed-shell
//! MP2 amplitudes as occupied slabs at any panel height and storage tier
//! ([`ferric_mp2::oo_rimp2::t2_panels`]), and what the RI-MP2 gradient reads
//! from them: the unrelaxed densities `(P_oo, P_vv)`
//! ([`ferric_mp2::oo_rimp2::build_mp2_density_panels`]) and the RI amplitude
//! object `x_ov` ([`ferric_mp2::zvector::build_x_ov_weighted_panels`]), for
//! prototyping MP2-type gradients and densities in numpy.

use super::make_err;
use ferric_core::orbitals::OrbitalSpace;
use ferric_mp2::rimp2::SpinScaling;
use ferric_tensors::store::{Residency, Tier};
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

type Densities<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);

/// `(P_oo, P_vv, x_ov)` from the dressed `b_ov` (`(naux, nocc·nvir)`, as
/// `AoIntegrals.df_mo`) and the orbital energies `eps` (all MOs):
/// `t_ij^ab = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)` with `i` from `first_occ`
/// and `a` from `nocc_total`, `P_ij = −Σ t_ik^ab T̃_jk^ab`,
/// `P_ab = Σ t_ij^ac T̃_ij^bc` (MP2 weights) and
/// `x_ov[P, ia] = Σ_jb T̃_ij^ab B^P_jb` with `T̃ = (c_os + c_ss) t − c_ss t̄`.
/// `panel_rows` occupied orbitals per slab panel (default all: the flat
/// routines' bits), `storage` "memory", "disk" or "recompute" (the tier
/// changes no bit).
#[pyfunction]
#[pyo3(signature = (
    b_ov, eps, nocc, nocc_total, first_occ=0, panel_rows=None, storage="memory",
    c_os=1.0, c_ss=1.0
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn mp2_t2_densities<'py>(
    py: Python<'py>,
    b_ov: PyReadonlyArray2<'py, f64>,
    eps: PyReadonlyArray1<'py, f64>,
    nocc: usize,
    nocc_total: usize,
    first_occ: usize,
    panel_rows: Option<usize>,
    storage: &str,
    c_os: f64,
    c_ss: f64,
) -> PyResult<Densities<'py>> {
    let tier = match storage {
        "memory" => Tier::Memory,
        "disk" => Tier::Disk,
        "recompute" => Tier::Recompute,
        other => {
            return Err(crate::errors::input_err(format!(
                "storage must be \"memory\", \"disk\" or \"recompute\", not {other:?}"
            )))
        }
    };
    let b = b_ov.as_array().to_owned();
    let eps = eps.as_array().to_vec();
    let (naux, nov) = b.dim();
    if nocc == 0 || nov % nocc != 0 || first_occ + nocc > nocc_total {
        return Err(crate::errors::input_err(format!(
            "b_ov has {nov} columns: not nocc x nvir with nocc={nocc} active occupied \
             from {first_occ} (nocc_total={nocc_total})"
        )));
    }
    let nvir = nov / nocc;
    if eps.len() < nocc_total + nvir {
        return Err(crate::errors::input_err(format!(
            "eps has {} entries, need nocc_total + nvir = {}",
            eps.len(),
            nocc_total + nvir
        )));
    }
    let space = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
    let scaling = SpinScaling { c_os, c_ss };
    let (p_oo, p_vv, x_ov) = py
        .allow_threads(|| {
            let res = Residency {
                tier,
                panel_rows: panel_rows.unwrap_or(nocc).max(1),
            };
            let mut t2 = ferric_mp2::oo_rimp2::t2_panels(&b, &eps, space, &res)?;
            let (p_oo, p_vv) = ferric_mp2::oo_rimp2::build_mp2_density_panels(&mut t2, nocc, nvir)?;
            let x_ov = ferric_mp2::zvector::build_x_ov_weighted_panels(
                &mut t2,
                &b,
                (nocc, nvir),
                naux,
                scaling,
                ferric_core::worker_width::WorkerWidth::UNBOUNDED,
            )?;
            Ok::<_, ferric_core::FerricError>((p_oo, p_vv, x_ov))
        })
        .map_err(make_err)?;
    Ok((
        PyArray2::from_owned_array(py, p_oo),
        PyArray2::from_owned_array(py, p_vv),
        PyArray2::from_owned_array(py, x_ov),
    ))
}
