//! `jk(D, hermi=)` for any real density, and stacks of densities, on
//! `AoIntegrals.jk` and `DfJk.j` / `k` / `jk`.
//!
//! `hermi` is PySCF's convention: 1 symmetric (checked, the default and the
//! only behaviour before), 0 general, 2 antisymmetric (checked). With
//! `D = S + A`, `S = ½(D + Dᵀ)`, `A = ½(D − Dᵀ)`:
//!
//! * `J[D] = J[S]`: `(μν|λσ) = (μν|σλ)`, so J never sees `A`. hermi=2 returns
//!   zeros without touching the integrals' J channel.
//! * `K[D] = K[S] + K[A]`, with `K[Dᵀ] = K[D]ᵀ` (`(μλ|νσ) = (νσ|μλ)`), so
//!   `K[S]` is symmetric and `K[A]` antisymmetric.
//!
//! # Four-centre (`AoIntegrals.jk`)
//!
//! A single symmetric density keeps the original build
//! (`ferric_scf::rhf::build_jk`) bit for bit. Every other call (hermi 0 or 2,
//! or a `(k, nao, nao)` stack) goes through `ferric_scf::rhf::build_multi_jk`:
//! the block-CPHF multi-density pass, which computes each screened quartet
//! ONCE for all `k` densities and scatters it into every density's J and K.
//! Its scatter applies the eight images `(ab|cd)` of an integral literally
//! (`K[a,c] += D[b,d]·v`), never pairing two images through `D = Dᵀ`, so the
//! K it returns is the general `Σ (μλ|νσ) D_λσ`, not that of `S`. The
//! Schwarz screen is the six-pairing density screen on `max(|D|, |Dᵀ|)` of
//! every density, which bounds every density element the scatter reads
//! (both parts, both orientations). That build is homogeneous: `thresh`
//! screens each density scaled into `max|D| ∈ (½, 1]`, so `jk(s·D) =
//! s·jk(D)` for a power of two `s` and a small trial vector is not
//! under-resolved, whereas the original single-density build screens on
//! the absolute density. The two agree to the screening error.
//!
//! hermi=0 builds `J[S]` and `K[D]`; hermi=2 builds `K[A]` only and returns
//! `½(K − Kᵀ)`, removing the rounding of a symmetric part.
//!
//! # Density fitted (`DfJk`)
//!
//! RI-K is `K = Σ_P B_P D B_Pᵀ` with each `B_P = (P|··)` dressed by the
//! metric and symmetric in its AO pair, which is the general K for any `D`
//! as it stands; RI-J gets `S`. The fitters take one density per pass, so a
//! stack is a loop over its densities (one pass over the 3-index tensor per
//! density).

use super::{asymmetry, make_err, DENSITY_SYMMETRY_TOL};
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::{Array2, Array3, Axis, Ix2, Ix3};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::prelude::*;

/// PySCF's `hermi`: what the caller asserts about each density.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hermi {
    /// 0: any real density.
    General,
    /// 1: symmetric, checked to [`DENSITY_SYMMETRY_TOL`].
    Symmetric,
    /// 2: antisymmetric, `max |D + Dᵀ|` checked to [`DENSITY_SYMMETRY_TOL`].
    Antisymmetric,
}

impl Hermi {
    pub(super) fn parse(h: i64) -> PyResult<Self> {
        match h {
            0 => Ok(Hermi::General),
            1 => Ok(Hermi::Symmetric),
            2 => Ok(Hermi::Antisymmetric),
            _ => Err(crate::errors::input_err(format!(
                "hermi must be 0 (general), 1 (symmetric) or 2 (antisymmetric), got {h}"
            ))),
        }
    }
}

/// Checked densities: one `(n, n)` matrix (`stacked == false`) or the
/// matrices of a `(k, n, n)` stack.
pub(super) struct Densities {
    pub(super) mats: Vec<Array2<f64>>,
    pub(super) stacked: bool,
}

/// Copy a `(n, n)` or `(k, n, n)` density argument, check it is finite and
/// what `hermi` asserts. The hermi=1 refusal is the message `jk()` always
/// gave.
pub(super) fn checked_densities(
    density: PyReadonlyArrayDyn<'_, f64>,
    n: usize,
    hermi: Hermi,
) -> PyResult<Densities> {
    let a = density.as_array();
    let shape = a.shape().to_vec();
    // Trailing dims first: a (0, n, m) stack has no matrix for the loop
    // below to check, and must not pass as (0, n, n).
    if matches!(a.ndim(), 2 | 3) && shape[shape.len() - 2..] != [n, n] {
        return Err(crate::errors::input_err(format!(
            "density has shape {shape:?}, expected ({n}, {n}) or (k, {n}, {n})"
        )));
    }
    let (mats, stacked) = match a.ndim() {
        2 => {
            let m = a.into_dimensionality::<Ix2>().expect("ndim 2").to_owned();
            (vec![m], false)
        }
        3 => {
            let m = a.into_dimensionality::<Ix3>().expect("ndim 3");
            (m.outer_iter().map(|x| x.to_owned()).collect(), true)
        }
        d => {
            return Err(crate::errors::input_err(format!(
                "density must be (nao, nao) or (k, nao, nao), got {d} dimensions"
            )))
        }
    };
    for (i, d) in mats.iter().enumerate() {
        let what = if stacked {
            format!("density[{i}]")
        } else {
            "density".to_string()
        };
        if d.dim() != (n, n) {
            return Err(crate::errors::input_err(format!(
                "density has shape {shape:?}, expected ({n}, {n}) or (k, {n}, {n})"
            )));
        }
        let asym = asymmetry(d, &what)?;
        match hermi {
            Hermi::General => {}
            Hermi::Symmetric if asym > DENSITY_SYMMETRY_TOL => {
                return Err(crate::errors::input_err(format!(
                    "{what} is not symmetric (max |D - D^T| = {asym:.3e}); the J/K builds fold \
                     ERI permutational symmetry and need a symmetric density (pass hermi=0 \
                     for a general one)"
                )));
            }
            Hermi::Symmetric => {}
            Hermi::Antisymmetric => {
                let sym = d
                    .iter()
                    .zip(d.t().iter())
                    .fold(0.0f64, |m, (x, y)| m.max((x + y).abs()));
                if sym > DENSITY_SYMMETRY_TOL {
                    return Err(crate::errors::input_err(format!(
                        "{what} is not antisymmetric (max |D + D^T| = {sym:.3e}) but hermi=2 \
                         (pass hermi=0 for a general density)"
                    )));
                }
            }
        }
    }
    Ok(Densities { mats, stacked })
}

/// `½(D + Dᵀ)`.
pub(super) fn sym_part(d: &Array2<f64>) -> Array2<f64> {
    // Halve before adding: D + Dᵀ overflows near 1e308.
    0.5 * d + 0.5 * &d.t()
}

/// `½(D − Dᵀ)`.
fn antisym_part(d: &Array2<f64>) -> Array2<f64> {
    0.5 * (d - &d.t())
}

/// Four-centre `(J, K)` of every density in one integral pass
/// ([`ferric_scf::rhf::build_multi_jk`]); see the module doc for what each
/// `hermi` builds.
pub(super) fn ao_jk_multi(
    op: Operator,
    prep: &PreparedBasis,
    thresh: f64,
    ds: &[Array2<f64>],
    hermi: Hermi,
) -> PyResult<(Vec<Array2<f64>>, Vec<Array2<f64>>)> {
    let n = prep.nbasis();
    if ds.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let ctx = ParallelContext::default();
    // The Schwarz bounds are computed inside the build's first vote, so a
    // rank where they fail never leaves the others waiting in it.
    let build = |jd: &[Array2<f64>], kd: &[Array2<f64>]| {
        let jr: Vec<&Array2<f64>> = jd.iter().collect();
        let kr: Vec<&Array2<f64>> = kd.iter().collect();
        ferric_scf::rhf::build_multi_jk_screened(&ctx, prep, op, thresh, &jr, &kr).map_err(make_err)
    };
    match hermi {
        Hermi::Symmetric => build(ds, ds),
        Hermi::General => {
            let s: Vec<Array2<f64>> = ds.iter().map(sym_part).collect();
            build(&s, ds)
        }
        Hermi::Antisymmetric => {
            let a: Vec<Array2<f64>> = ds.iter().map(antisym_part).collect();
            let (_, ks) = build(&[], &a)?;
            let zeros = vec![Array2::<f64>::zeros((n, n)); ds.len()];
            Ok((zeros, ks.iter().map(antisym_part).collect()))
        }
    }
}

/// The matrices of one result, shaped as the density argument was.
pub(super) fn shaped<'py>(
    py: Python<'py>,
    mats: Vec<Array2<f64>>,
    n: usize,
    stacked: bool,
) -> Bound<'py, PyArrayDyn<f64>> {
    if stacked {
        let mut out = Array3::<f64>::zeros((mats.len(), n, n));
        for (mut dst, src) in out.axis_iter_mut(Axis(0)).zip(&mats) {
            dst.assign(src);
        }
        PyArrayDyn::from_owned_array(py, out.into_dyn())
    } else {
        let m = mats.into_iter().next().expect("one density");
        PyArrayDyn::from_owned_array(py, m.into_dyn())
    }
}
