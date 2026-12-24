//! `ri_ov_pair_blocks(b_left, nvir_left, ...)`: the RI pair blocks
//! `g_i[a, (j − j₀(i))·nvir_r + b] = Σ_P B_i[P,a] B_j[P,b]` through the
//! production occupied-panel pair loop ([`ferric_mp2::mo_factors::ov_pair_loop`])
//! at any panel height and storage tier, for prototyping RI pair methods
//! (MP2 flavors, pair energies, SOS/SCS variants) in numpy on the same loop
//! the drivers run. `minus_left` / `minus_right` subtract a second factor's
//! blocks ([`ferric_mp2::mo_factors::ov_pair_loop_signed`]).
//!
//! `u_rpa_trace_log_summands(b, energies, freqs, ...)`: the per-frequency
//! summands of the open-shell dRPA over the same occupied panels, and
//! `u_b_ov_store_plan(shape, budget_bytes, ...)`: where both spins' factors
//! would live (`ferric_rpa::u_b_ov_store`).

use super::make_err;
use super::store::parse_tier;
use ferric_mp2::mo_factors::{ov_pair_loop_signed, PairFactors};
use ferric_mp2::u_rimp2::SpinPanels;
use ferric_rpa::u_b_ov_store as ubov;
use ferric_tensors::store::{Panels, Residency};
use ndarray::{s, Array2};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

/// Occupied panels of the aux-major `b` (`(naux, nocc·nvir)`).
pub(super) fn occupied_panels<'a>(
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

/// The subtracted factor of a signed interaction: the columns of `like`.
fn minus_factor(
    b: Option<PyReadonlyArray2<'_, f64>>,
    like: &Array2<f64>,
    name: &str,
) -> PyResult<Option<Array2<f64>>> {
    let Some(b) = b else { return Ok(None) };
    let b = b.as_array().to_owned();
    if b.ncols() != like.ncols() {
        return Err(crate::errors::input_err(format!(
            "{name} has {} columns, its + factor {}",
            b.ncols(),
            like.ncols()
        )));
    }
    Ok(Some(b))
}

pub(super) fn checked(b: &Array2<f64>, nvir: usize, name: &str) -> PyResult<()> {
    if nvir == 0 || !b.ncols().is_multiple_of(nvir) || b.ncols() == 0 {
        return Err(crate::errors::input_err(format!(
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
/// height sets the GEMM shapes. `minus_left` (with `minus_right` when
/// `b_right` is given) is a second factor whose blocks are subtracted, over
/// the same orbitals and any aux dimension: the blocks of a signed
/// interaction.
#[pyfunction]
#[pyo3(signature = (
    b_left, nvir_left, b_right=None, nvir_right=None, triangular=true,
    panel_rows=None, storage="memory", wave=1, minus_left=None, minus_right=None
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
    minus_left: Option<PyReadonlyArray2<'py, f64>>,
    minus_right: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let tier = parse_tier(storage)?;
    let bl = b_left.as_array().to_owned();
    checked(&bl, nvir_left, "b_left")?;
    let right = match b_right {
        Some(r) => {
            let nv = nvir_right.unwrap_or(nvir_left);
            let br = r.as_array().to_owned();
            checked(&br, nv, "b_right")?;
            if br.nrows() != bl.nrows() {
                return Err(crate::errors::input_err(format!(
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
    let neg_l = minus_factor(minus_left, &bl, "minus_left")?;
    let neg_r = match &right {
        Some((br, _)) => minus_factor(minus_right, br, "minus_right")?,
        None if minus_right.is_some() => {
            return Err(crate::errors::input_err("minus_right needs b_right"))
        }
        None => None,
    };
    if right.is_some() && neg_l.is_some() != neg_r.is_some() {
        return Err(crate::errors::input_err(
            "minus_left and minus_right go together when b_right is given",
        ));
    }
    let blocks = py
        .detach(|| {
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
            let mut nl = match &neg_l {
                Some(b) => Some(occupied_panels(b, nvir_left, &res(nocc_l))?),
                None => None,
            };
            let mut nr = match &neg_r {
                Some(b) => Some(occupied_panels(b, nvr, &res(nocc_r))?),
                None => None,
            };
            let neg = nl.as_mut().map(|left| PairFactors {
                left,
                right: nr.as_mut(),
            });
            let mut out = Vec::with_capacity(nocc_l);
            ov_pair_loop_signed(
                PairFactors {
                    left: &mut left,
                    right: rp.as_mut(),
                },
                neg,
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

/// The tiles `(i, j0, j1)` of the RI-MP2 and U-RI-MP2 pair-energy loops
/// ([`ferric_mp2::mo_factors::pair_tiles`]) for `nocc` occupied orbitals
/// against `nocc_right` (default `nocc`): the pairs `(i, j)`, `j0 <= j < j1`,
/// are one block of the pair grid (one GEMM `B_i^T B[:, j0*nvir_right :
/// j1*nvir_right]`) and one job of the pair arithmetic, in the order the loops
/// fold them. `triangular` keeps `j >= i`. The blocks depend on `nvir_right`
/// (default `nvir`) only: never on the core count, the memory or the tier.
#[pyfunction]
#[pyo3(signature = (nocc, nvir, nocc_right=None, nvir_right=None, triangular=true))]
pub(super) fn ri_pair_tiles(
    nocc: usize,
    nvir: usize,
    nocc_right: Option<usize>,
    nvir_right: Option<usize>,
    triangular: bool,
) -> Vec<(usize, usize, usize)> {
    ferric_mp2::mo_factors::pair_tiles(
        0..nocc,
        nocc_right.unwrap_or(nocc),
        nvir_right.unwrap_or(nvir),
        triangular,
    )
    .into_iter()
    .map(|t| (t.i, t.j0, t.j1))
    .collect()
}

/// `ln det eps_k - tr(eps_k - I)` per frequency of the spin-summed dRPA,
/// `eps(iw) = I + sum_s B_s S_s(w)^2 B_s^T`, `S^2 = 2 e_ia/(w^2 + e_ia^2)`,
/// over occupied panels (`ferric_rpa::u_b_ov_store::u_trace_log_summands`).
///
/// `b = (b_alpha, b_beta)` aux-major `(naux, nocc*nvir)`; `energies =
/// ((eps_occ, eps_vir), (eps_occ, eps_vir))`, alpha first; `minus` the
/// subtracted factors of a signed interaction. `panels = (tier, rows)`:
/// occupied orbitals per panel (`None`: all) and where they live. `loops =
/// (width, batch)`: columns per frequency-loop panel (`None`: whole panels)
/// and frequencies per sweep (`None`: all). The tier and the batch change no
/// bit.
#[pyfunction]
#[pyo3(signature = (
    b, energies, freqs, minus=None, panels=("memory".to_string(), None), loops=(None, None)
))]
#[allow(clippy::type_complexity)]
pub(super) fn u_rpa_trace_log_summands<'py>(
    py: Python<'py>,
    b: (PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>),
    energies: ((Vec<f64>, Vec<f64>), (Vec<f64>, Vec<f64>)),
    freqs: Vec<f64>,
    minus: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>)>,
    panels: (String, Option<usize>),
    loops: (Option<usize>, Option<usize>),
) -> PyResult<Vec<f64>> {
    let tier = parse_tier(&panels.0)?;
    let pos = [b.0.as_array().to_owned(), b.1.as_array().to_owned()];
    let (ma, mb) = minus.map_or((None, None), |m| (Some(m.0), Some(m.1)));
    let neg = [
        minus_factor(ma, &pos[0], "minus alpha")?,
        minus_factor(mb, &pos[1], "minus beta")?,
    ];
    let e = [&energies.0, &energies.1];
    for (b, (eo, ev)) in pos.iter().zip(e) {
        if b.ncols() != eo.len() * ev.len() || ev.is_empty() {
            return Err(crate::errors::input_err(format!(
                "{} columns for {} occupied and {} virtual energies",
                b.ncols(),
                eo.len(),
                ev.len()
            )));
        }
    }
    if pos[0].nrows() != pos[1].nrows() {
        return Err(crate::errors::input_err(
            "the two spins have different aux dimensions",
        ));
    }
    let eps = e.map(|(eo, ev)| (eo.as_slice(), ev.as_slice()));
    py.detach(|| {
        let res = eps.map(|(eo, _)| Residency {
            tier,
            panel_rows: panels.1.unwrap_or(eo.len()).max(1),
        });
        let nv = eps.map(|(_, ev)| ev.len());
        let mut pa = occupied_panels(&pos[0], nv[0], &res[0])?;
        let mut pb = occupied_panels(&pos[1], nv[1], &res[1])?;
        let mut na = match &neg[0] {
            Some(b) => Some(occupied_panels(b, nv[0], &res[0])?),
            None => None,
        };
        let mut nb = match &neg[1] {
            Some(b) => Some(occupied_panels(b, nv[1], &res[1])?),
            None => None,
        };
        let mut factors = [
            SpinPanels {
                pos: &mut pa,
                neg: na.as_mut(),
            },
            SpinPanels {
                pos: &mut pb,
                neg: nb.as_mut(),
            },
        ];
        let loops = (
            loops.0.unwrap_or(usize::MAX),
            loops.1.unwrap_or(freqs.len()),
        );
        ubov::u_trace_log_summands(&mut factors, eps, &freqs, loops)
    })
    .map_err(make_err)
}

/// Where both spins' `B(P|ia)` of an open-shell dRPA or SR-MP2 + LR-RPA run
/// would live under `budget_bytes` (`ferric_rpa::u_b_ov_store::UStorePlan`).
///
/// `shape = (naux, nao, (nocc, nvir) alpha, (nocc, nvir) beta, n_freq)`;
/// `pairs`: the MP2 pair loops run on the factors; `held`: a Coulomb pair
/// stays beside the current one; `signed_ring`: the dRPA of `[B+; B-]` runs.
/// Returns a dict: `residency` and `held` (`Residency` per spin), `width`,
/// `batch`, `ao_budget`, `peak_bytes`, `resident_bytes`, `fill_bytes`,
/// `pair_bytes`, `ring_bytes`. MemoryBudgetError when nothing the storage policy
/// allows fits.
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, pairs=false, held=false, signed_ring=false))]
#[allow(clippy::type_complexity)]
pub(super) fn u_b_ov_store_plan<'py>(
    py: Python<'py>,
    shape: (usize, usize, (usize, usize), (usize, usize), usize),
    budget_bytes: usize,
    pairs: bool,
    held: bool,
    signed_ring: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use super::store::PyResidency;
    let (naux, nao, a, b, n_freq) = shape;
    let shape = ubov::UStoreShape {
        naux,
        nao,
        spins: [a, b],
        n_freq,
    };
    let load = ubov::UStoreLoad {
        pairs,
        held,
        signed_ring,
    };
    let p = ubov::UStorePlan::decide("python U-RPA", shape, load, budget_bytes)
        .map_err(|e| crate::errors::from_core(&e))?;
    let d = pyo3::types::PyDict::new(py);
    for (name, r) in [("residency", p.residency), ("held", p.held)] {
        let r = r
            .into_iter()
            .map(|inner| Py::new(py, PyResidency { inner }))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item(name, r)?;
    }
    for (name, v) in [
        ("width", p.width),
        ("batch", p.batch),
        ("ao_budget", p.ao_budget),
        ("peak_bytes", p.peak_bytes),
        ("resident_bytes", p.resident_bytes),
        ("fill_bytes", p.fill_bytes),
        ("pair_bytes", p.pair_bytes),
        ("ring_bytes", p.ring_bytes),
    ] {
        d.set_item(name, v)?;
    }
    Ok(d)
}
