//! `ri_ov_pair_blocks(b_left, nvir_left, ...)`: the RI pair blocks
//! `g_i[a, (j − j₀(i))·nvir_r + b] = Σ_P B_i[P,a] B_j[P,b]` through the
//! production occupied-panel pair loop ([`ferric_mp2::mo_factors::ov_pair_loop`])
//! at any panel height and storage tier, for prototyping RI pair methods
//! (MP2 flavors, pair energies, SOS/SCS variants) in numpy on the same loop
//! the drivers run.

use super::make_err;
use ferric_tensors::store::{Panels, Residency, Tier};
use ndarray::{s, Array2};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Occupied panels of the aux-major `b` (`(naux, nocc·nvir)`).
fn occupied_panels<'a>(
    b: &'a Array2<f64>,
    nvir: usize,
    residency: &Residency,
) -> Result<Panels<'a>, ferric_core::FerricError> {
    let (naux, w) = b.dim();
    let nocc = w / nvir;
    Panels::build(
        nocc,
        naux * nvir,
        "python B(P|ia) occupied panels",
        residency,
        move |i0, mut v| {
            let n = v.nrows();
            let blk = b.slice(s![.., i0 * nvir..(i0 + n) * nvir]);
            let flat = blk.as_standard_layout();
            v.as_slice_mut()
                .expect("a whole panel is contiguous")
                .copy_from_slice(flat.as_slice().expect("standard layout"));
            Ok(())
        },
    )
}

fn checked(b: &Array2<f64>, nvir: usize, name: &str) -> PyResult<()> {
    if nvir == 0 || !b.ncols().is_multiple_of(nvir) || b.ncols() == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: {} columns are not nocc x nvir with nvir={nvir}",
            b.ncols()
        )));
    }
    Ok(())
}

/// The pair blocks `g_i` of the RI pair loop, one per occupied `i` of
/// `b_left`: `g_i[a, (j − j₀)·nvir_right + b] = Σ_P B_left[P, i·nvir_left + a]
/// · B_right[P, j·nvir_right + b]` for `j ≥ j₀` (`j₀ = i` when `triangular`,
/// else 0). `b_left`/`b_right` are aux-major `(naux, nocc·nvir)` (as
/// `AoIntegrals.df_mo`); `b_right=None` pairs `b_left` with itself.
/// `panel_rows` occupied orbitals per panel (default: all of them, the
/// in-memory GEMM shapes), `storage` "memory", "disk" or "recompute", `wave`
/// orbitals formed at once. The tier and the wave change no bit; the panel
/// height sets the GEMM shapes.
#[pyfunction]
#[pyo3(signature = (
    b_left, nvir_left, b_right=None, nvir_right=None, triangular=true,
    panel_rows=None, storage="memory", wave=1
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn ri_ov_pair_blocks<'py>(
    py: Python<'py>,
    b_left: PyReadonlyArray2<'py, f64>,
    nvir_left: usize,
    b_right: Option<PyReadonlyArray2<'py, f64>>,
    nvir_right: Option<usize>,
    triangular: bool,
    panel_rows: Option<usize>,
    storage: &str,
    wave: usize,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let tier = match storage {
        "memory" => Tier::Memory,
        "disk" => Tier::Disk,
        "recompute" => Tier::Recompute,
        other => {
            return Err(PyValueError::new_err(format!(
                "storage must be \"memory\", \"disk\" or \"recompute\", not {other:?}"
            )))
        }
    };
    let bl = b_left.as_array().to_owned();
    checked(&bl, nvir_left, "b_left")?;
    let right = match b_right {
        Some(r) => {
            let nv = nvir_right.unwrap_or(nvir_left);
            let br = r.as_array().to_owned();
            checked(&br, nv, "b_right")?;
            if br.nrows() != bl.nrows() {
                return Err(PyValueError::new_err(format!(
                    "b_right has {} aux rows, b_left {}",
                    br.nrows(),
                    bl.nrows()
                )));
            }
            Some((br, nv))
        }
        None => None,
    };
    let nvr = right.as_ref().map_or(nvir_left, |r| r.1);
    let blocks = py
        .allow_threads(|| {
            let nocc_l = bl.ncols() / nvir_left;
            let nocc_r = right.as_ref().map_or(nocc_l, |r| r.0.ncols() / r.1);
            let res = |n: usize| Residency {
                tier,
                panel_rows: panel_rows.unwrap_or(n).max(1),
            };
            let mut left = occupied_panels(&bl, nvir_left, &res(nocc_l))?;
            let mut rp = match &right {
                Some((br, nv)) => Some(occupied_panels(br, *nv, &res(nocc_r))?),
                None => None,
            };
            let mut out = Vec::with_capacity(nocc_l);
            ferric_mp2::mo_factors::ov_pair_loop(
                &mut left,
                rp.as_mut(),
                (nvir_left, nvr),
                triangular,
                wave,
                |_, g| g.to_owned(),
                |_, g| out.push(g),
            )?;
            Ok::<_, ferric_core::FerricError>(out)
        })
        .map_err(make_err)?;
    Ok(blocks
        .into_iter()
        .map(|g| PyArray2::from_owned_array(py, g))
        .collect())
}
