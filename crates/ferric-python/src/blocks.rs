//! Building blocks: ferric's AO integrals and J/K builds as numpy arrays.
//!
//! The `run_*` drivers return finished results. `AoIntegrals` instead hands a
//! Python author the pieces a new method is assembled from (one-electron
//! matrices, 4-, 3- and 2-index ERIs under any supported operator, and the
//! production direct J/K build), so a method can be prototyped in numpy on
//! top of the same engine the drivers use.
//!
//! `AoIntegrals.df_jk(aux)` returns a `DfJk`: the production RI-J/RI-K
//! fitters, built once and reused for every density.
//!
//! MO transforms: `ao2mo(c1, c2, c3, c4)` ((pq|rs) from the dense AO tensor
//! when that is small, else integral-direct, never holding nao⁴) and
//! `df_mo(aux, c1, c2)` (fitted B^P_pq); `df_mo_batches(aux, c1, c2)` streams
//! the same B^P_pq in batches of p under a memory budget (`df_batches.rs`).
//!
//! `AoIntegrals.xc_functional(name)` returns an `XcFunctional`: E_xc and V_xc
//! (closed or spin-polarized) and the XC gradient on the SCF's own grid;
//! `hess(D)` / `vxc_deriv(D)` are the closed-shell XC Hessian pieces and
//! `hess_polarized(D_a, D_b)` / `vxc_deriv_polarized(D_a, D_b)` the
//! spin-polarized ones (moving grid, as
//! `run_frequencies(hessian="analytic-moving-grid")`).
//!
//! Response: `XcFunctional.response(D, D1)` (the f_xc kernel), and
//! `AoIntegrals.cphf(...)` / `ucphf(...)`, the orbital-Hessian product and
//! CPHF/CPKS solve a Z-vector or a static property needs.
//!
//! Gradient pieces, each `(natoms, 3)` at fixed densities:
//! `grad_nuclear_repulsion()`, `grad_hcore(D)`, `grad_overlap(W)` and
//! `grad_jk(D, aux=None)` (exact, or density-fitted with `aux`); an SCF
//! gradient is assembled from them in numpy.
//!
//! `einsum(spec, *operands)` exposes the contraction engine ferric's own
//! correlation codes use (`einsum!`), with the same spec rules.
//!
//! `PyFockHook` adapts a Python callable `hook(D) -> (E, V)` to
//! `ferric_scf::rhf::RhfFockHook`, for `run_rhf(fock_hook=)` and
//! `run_dft(fock_hook=)`, and `hook(D_a, D_b) -> (E, V_a, V_b)` to
//! `ferric_scf::fock::SpinFockHook`, for `run_uhf` / `run_rohf(fock_hook=)`.
//!
//! `AoIntegrals.provenance()` is the record of what one object computed and
//! `certificate_from_blocks(name, records)` the (ungraded) certificate a
//! script composes from such records (`provenance.rs`).
//!
//! Conventions match the drivers: Bohr, Hartree, AOs in ferric's shell order
//! (`shell_offsets()`), and `jk()` takes the TOTAL density, so the closed-shell
//! Fock matrix is `hcore() + J - 0.5 * K`.

mod b_full_panels;
mod contract_plan;
mod cosx_builder;
mod df_batches;
mod dist;
mod eigensolvers;
mod exact_mo;
mod gemm_batches;
mod grid_lr;
mod jk_general;
mod ladder;
mod laplace_os;
mod layout;
mod linear_solvers;
mod local_pairs;
mod memory_plan;
mod mo_factors;
mod orbital_spaces;
mod ov_pair;
mod pair_domains;
mod pair_rows;
mod provenance;
mod ragged_store;
mod rpa_panels;
mod shell_pairs;
mod singles;
mod sorted_basis;
mod store;
mod store_plans;
mod stored_solvers;
mod subspace_union;
mod t2_slabs;
mod third_order;
mod tile_map;

use super::{make_err, PyBasisSet, PyMolecule};
use b_full_panels::{ri_imat_panels, rows_residency, split_ao_source};
use cosx_builder::PyCosxK;
use df_batches::PyDfMoBatches;
use ferric_core::basis::BasisSet;
use ferric_core::certificate::BlockUse;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::{eri_precision, for_each_with_engine, EnginePool};
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::{ShellPairSet, Triangle};
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_tensor};
use ferric_scf::df_j::{DfJ, RiJPrecision};
use ferric_scf::df_k::DfK;
use ferric_scf::fock::{JBuilder, KBuilder};
use ferric_scf::screening::{SchwarzBounds, ScreeningKind};
use ferric_scf::PreparedSystem;
use ferric_solve::space::{divide_blocks, max_abs_blocks, Blocks};
use ferric_solve::{pcg, Halt, LinearOutcome, Residual, Rules};
use grid_lr::PyGridLrCoulomb;
use jk_general::{ao_jk_multi, checked_densities, shaped, sym_part, Hermi};
use ndarray::{Array2, Array3, Array4, Axis};
use numpy::{PyArray2, PyArray3, PyArray4, PyArrayDyn, PyReadonlyArray2, PyReadonlyArrayDyn};
use ov_pair::{ri_ov_pair_blocks, u_b_ov_store_plan, u_rpa_trace_log_summands};
use provenance::certificate_from_blocks;
use pyo3::prelude::*;
use rayon::prelude::*;
use sorted_basis::PySortedBasis;
pub(crate) use store::tier_name;
use t2_slabs::mp2_t2_densities;

/// `AoIntegrals.eri3_block`'s result: the block and its aux / left / right
/// function indices.
type Eri3Block<'py> = (
    Bound<'py, PyArray3<f64>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<i64>>,
);

/// Default cap on the dense `eri()` tensor, in GiB.
const DEFAULT_ERI_MAX_GB: f64 = 2.0;

/// Largest `max |D - D^T|` `jk()` accepts. The J/K build folds the
/// permutational symmetry of the ERIs, which is only valid for a symmetric
/// density; an asymmetric one would give a silently wrong K.
const DENSITY_SYMMETRY_TOL: f64 = 1e-10;

/// The `screening=` of `AoIntegrals.jk`: the `[scf] screening` kind, which
/// only the single symmetric-density build takes (the multi-density build
/// screens with Schwarz).
fn jk_screening(
    screening: &str,
    stacked: bool,
    hermi: Hermi,
) -> PyResult<ferric_scf::screening::ScreeningKind> {
    use ferric_scf::screening::ScreeningKind;
    let kind = ScreeningKind::parse_config_str(screening).map_err(crate::errors::input_err)?;
    if kind != ScreeningKind::Schwarz && (stacked || hermi != Hermi::Symmetric) {
        return Err(crate::errors::input_err(format!(
            "screening={screening:?} is supported only for a single symmetric density \
             (hermi=1, shape (nao, nao)); the multi-density build screens with Schwarz"
        )));
    }
    Ok(kind)
}

/// The provenance name of a screening kind ("Schwarz" for the default, as
/// every `jk` record before the `screening=` keyword said).
fn screening_label(kind: ferric_scf::screening::ScreeningKind) -> &'static str {
    use ferric_scf::screening::ScreeningKind;
    match kind {
        ScreeningKind::Schwarz => "Schwarz",
        ScreeningKind::Csb => "CSB",
        ScreeningKind::Csam => "CSAM",
    }
}

/// Parse the `operator=` / `omega=` pair strictly: `"coulomb"` takes no omega,
/// `"erf"` and `"erfc"` require a positive one (Bohr⁻¹). Anything else is a
/// `ValueError`, never a silent default.
fn parse_operator(operator: &str, omega: Option<f64>) -> PyResult<Operator> {
    match (operator, omega) {
        ("coulomb", None) => Ok(Operator::coulomb()),
        ("coulomb", Some(_)) => Err(crate::errors::input_err(
            "operator='coulomb' takes no omega; use operator='erf' or 'erfc'",
        )),
        ("erf" | "erfc", Some(w)) if w.is_finite() && w > 0.0 => Ok(if operator == "erf" {
            Operator::erf(w)
        } else {
            Operator::erfc(w)
        }),
        ("erf" | "erfc", _) => Err(crate::errors::input_err(format!(
            "operator='{operator}' requires a positive finite omega (Bohr^-1), got {omega:?}"
        ))),
        _ => Err(crate::errors::input_err(format!(
            "unknown operator '{operator}'; expected 'coulomb', 'erf' or 'erfc'"
        ))),
    }
}

/// Max `|A - Aᵀ|` of a finite square matrix; `NaN`/`inf` entries are an
/// error first, because `f64::max` drops NaN and would hide them.
fn asymmetry(a: &Array2<f64>, what: &str) -> PyResult<f64> {
    if !a.iter().all(|v| v.is_finite()) {
        return Err(crate::errors::input_err(format!(
            "{what} contains NaN or inf"
        )));
    }
    Ok(a.iter()
        .zip(a.t().iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs())))
}

/// Stack `m.len()` (n, n) matrices into an (m.len(), n, n) array.
fn stack(m: Vec<Array2<f64>>, n: usize) -> Array3<f64> {
    let mut out = Array3::<f64>::zeros((m.len(), n, n));
    for (mut dst, src) in out.outer_iter_mut().zip(m) {
        dst.assign(&src);
    }
    out
}

/// Copy a matrix and check it is `(n, n)` and finite.
fn checked_square(m: PyReadonlyArray2<'_, f64>, n: usize, what: &str) -> PyResult<Array2<f64>> {
    let m = m.as_array().to_owned();
    if m.dim() != (n, n) {
        return Err(crate::errors::input_err(format!(
            "{what} has shape {:?}, expected ({n}, {n})",
            m.dim()
        )));
    }
    asymmetry(&m, what)?;
    Ok(m)
}

/// Copy a density and check it is `(n, n)`, finite and symmetric: the J/K
/// builds (and the gradient contractions) fold ERI permutational symmetry,
/// so an asymmetric D would give a silently wrong result.
fn checked_density(density: PyReadonlyArray2<'_, f64>, n: usize) -> PyResult<Array2<f64>> {
    let d = checked_square(density, n, "density")?;
    let asym = asymmetry(&d, "density")?;
    if asym > DENSITY_SYMMETRY_TOL {
        return Err(crate::errors::input_err(format!(
            "density is not symmetric (max |D - D^T| = {asym:.3e}); the J/K builds fold ERI \
             permutational symmetry and need a symmetric density"
        )));
    }
    Ok(d)
}

/// Copy MO coefficients and check they are `(nao, k)` and finite.
fn checked_coeffs(c: PyReadonlyArray2<'_, f64>, nao: usize, what: &str) -> PyResult<Array2<f64>> {
    let c = c.as_array().to_owned();
    if c.nrows() != nao {
        return Err(crate::errors::input_err(format!(
            "{what} has shape {:?}, expected ({nao}, k)",
            c.dim()
        )));
    }
    if !c.iter().all(|v| v.is_finite()) {
        return Err(crate::errors::input_err(format!(
            "{what} contains NaN or inf"
        )));
    }
    Ok(c)
}

/// At or below this many f64 words (32 MiB) of in-core peak, `ao2mo` takes
/// the in-core path whatever the direct path would hold: a nao⁴ AO tensor
/// this small is not a memory question, and computing each unique quartet
/// once beats twice.
const AO2MO_INCORE_FLOOR_WORDS: usize = (32 << 20) / 8;

/// Peak words of a pipeline in which stage `i` is built from stage `i - 1`,
/// which is then freed: the largest pair of adjacent stages.
fn pipeline_peak(stages: &[usize]) -> usize {
    match stages {
        [only] => *only,
        _ => stages.windows(2).map(|w| w[0] + w[1]).max().unwrap_or(0),
    }
}

/// `ao2mo`'s two algorithms, with the stage sizes (f64 words) each holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ao2moPath {
    /// The 8-fold dense (μν|λσ), then four GEMMs.
    InCore,
    /// Bra shell pairs, each against every ket: never holds nao⁴.
    Direct,
}

/// Stage sizes of `path` for `nao` AOs and orbital widths `k`; `pair_rows`
/// is Σ over bra shell pairs s1 ≥ s2 of n1·n2 (the direct path's collected
/// blocks). Per-worker scratch (one shell pair's (n1·n2, nao, nao) block per
/// rayon thread) is not counted.
fn ao2mo_stages(path: Ao2moPath, nao: usize, k: [usize; 4], pair_rows: usize) -> Vec<usize> {
    let ket = k[2] * k[3];
    let tail = [nao * nao * ket, k[0] * nao * ket, k[0] * k[1] * ket];
    let head = match path {
        // dense AO, then (nao², λ, r) and its transpose (nao², r, λ).
        Ao2moPath::InCore => vec![nao.pow(4), nao.pow(3) * k[2], nao.pow(3) * k[2]],
        Ao2moPath::Direct => vec![pair_rows * ket],
    };
    head.into_iter().chain(tail).collect()
}

/// The path `ao2mo` takes and its peak words: in-core when that peak is
/// under the 32 MiB floor or strictly below the direct one. Equal peaks (all
/// four widths = nao: both are 2·nao⁴) go direct, which measured faster
/// there from nao ~41 up (water/cc-pVTZ, nao 58: 540 vs 626 ms on one
/// thread); in-core was ~2x faster at nao 24.
fn ao2mo_plan(nao: usize, k: [usize; 4], pair_rows: usize) -> (Ao2moPath, usize) {
    let incore = pipeline_peak(&ao2mo_stages(Ao2moPath::InCore, nao, k, pair_rows));
    let direct = pipeline_peak(&ao2mo_stages(Ao2moPath::Direct, nao, k, pair_rows));
    if incore <= AO2MO_INCORE_FLOOR_WORDS || incore < direct {
        (Ao2moPath::InCore, incore)
    } else {
        (Ao2moPath::Direct, direct)
    }
}

/// t[R, a, b] = Σ_λσ ca_λa cb_σb g[R, λ, σ], with `g` viewed as
/// (R, nao, nao) and SYMMETRIC in (λ, σ): both callers fill both ket
/// triangles. The symmetry lets the first GEMM contract σ with `ca`
/// (x[R, λ, a] = Σ_σ g[R, σ, λ] ca_σa); `x` is transposed to (R, a, λ) and
/// a second GEMM contracts λ with `cb`. Two GEMMs, no per-R loop.
fn ket_transform(g: Array2<f64>, ca: &Array2<f64>, cb: &Array2<f64>) -> Array2<f64> {
    let (rows, n) = (g.nrows(), ca.nrows());
    let (ma, mb) = (ca.ncols(), cb.ncols());
    let x = g
        .into_shape_with_order((rows * n, n))
        .expect("contiguous")
        .dot(ca)
        .into_shape_with_order((rows, n, ma))
        .expect("contiguous");
    let xt = x.permuted_axes([0, 2, 1]).as_standard_layout().into_owned();
    xt.into_shape_with_order((rows * ma, n))
        .expect("contiguous")
        .dot(cb)
        .into_shape_with_order((rows, ma * mb))
        .expect("contiguous")
}

/// out[p, q, c] = Σ_μν c1_μp c2_νq half[μ, ν, c], with `half` viewed as
/// (nao, nao, cols): C1ᵀ over μ in one GEMM, then C2ᵀ over ν per p (each a
/// (k2, nao)·(nao, cols) GEMM, large whenever cols is).
fn bra_transform(half: Array2<f64>, c1: &Array2<f64>, c2: &Array2<f64>) -> Array3<f64> {
    let n = c1.nrows();
    let cols = half.ncols();
    let (m1, m2) = (c1.ncols(), c2.ncols());
    let t1 = c1
        .t()
        .dot(
            &half
                .into_shape_with_order((n, n * cols))
                .expect("contiguous"),
        )
        .into_shape_with_order((m1, n, cols))
        .expect("contiguous");
    let mut out = Array3::<f64>::zeros((m1, m2, cols));
    for (p, slab) in t1.axis_iter(Axis(0)).enumerate() {
        out.index_axis_mut(Axis(0), p).assign(&c2.t().dot(&slab));
    }
    out
}

/// One shell quartet, or the engine's refusal as an error.
fn quartet<'e>(
    eng: &'e mut Engine,
    prep: &PreparedBasis,
    [s1, s2, s3, s4]: [usize; 4],
) -> Result<Option<&'e [f64]>, FerricError> {
    eng.compute_quartet_checked(prep, s1, s2, s3, s4)
        .map_err(|status| {
            FerricError::Libint(format!(
                "ERI engine refused shell quartet ({s1},{s2}|{s3},{s4}): status {status}"
            ))
        })
}

/// (μν|rs) for every AO pair μν of the bra shell pair (s1, s2) and the ket
/// MO pair rs: all kets (s3 ≥ s4) are computed, scattered into
/// `(n1·n2, nao, nao)` (both triangles), and ket-transformed with `c3`/`c4`.
/// Returns `(n1·n2, k3·k4)` rows in (a, b) order within the shell pair.
fn half_transformed_pair(
    eng: &mut Engine,
    prep: &PreparedBasis,
    (s1, s2): (usize, usize),
    c3: &Array2<f64>,
    c4: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let n = prep.nbasis();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let (n1, n2) = (dims[s1], dims[s2]);
    let mut g = Array3::<f64>::zeros((n1 * n2, n, n));
    for s3 in 0..prep.nshells() {
        for s4 in 0..=s3 {
            let Some(block) = quartet(eng, prep, [s1, s2, s3, s4])? else {
                continue;
            };
            let (n3, n4) = (dims[s3], dims[s4]);
            for ab in 0..n1 * n2 {
                for c in 0..n3 {
                    for d in 0..n4 {
                        let v = block[(ab * n3 + c) * n4 + d];
                        let (k, l) = (offs[s3] + c, offs[s4] + d);
                        g[[ab, k, l]] = v;
                        g[[ab, l, k]] = v;
                    }
                }
            }
        }
    }
    let g = g
        .into_shape_with_order((n1 * n2, n * n))
        .expect("contiguous");
    Ok(ket_transform(g, c3, c4))
}

/// Bra shell pairs s1 ≥ s2, in order.
fn bra_pairs(nsh: usize) -> Vec<(usize, usize)> {
    ShellPairSet::all(nsh, Triangle::Lower).to_vec()
}

/// Σ over bra shell pairs s1 ≥ s2 of n1·n2: the rows the direct path holds.
fn bra_pair_rows(prep: &PreparedBasis) -> usize {
    let dims = prep.shell_dims();
    bra_pairs(prep.nshells())
        .iter()
        .map(|&(s1, s2)| dims[s1] * dims[s2])
        .sum()
}

/// (pq|rs) = Σ C1_μp C2_νq C3_λr C4_σs (μν|λσ), shape (k1, k2, k3, k4), by
/// the path `ao2mo_plan` picked. Both paths build the half-transformed
/// (μν|rs) as `(nao², k3·k4)` and finish with the same `bra_transform`.
fn ao2mo_transform(
    op: Operator,
    prep: &PreparedBasis,
    path: Ao2moPath,
    c: [&Array2<f64>; 4],
) -> Result<Array4<f64>, FerricError> {
    let n = prep.nbasis();
    let half = match path {
        Ao2moPath::InCore => {
            let eri = dense_eri(op, prep)?
                .into_shape_with_order((n * n, n * n))
                .expect("contiguous");
            ket_transform(eri, c[2], c[3])
        }
        Ao2moPath::Direct => half_transformed_direct(op, prep, c[2], c[3])?,
    };
    let k = [c[0].ncols(), c[1].ncols(), c[2].ncols(), c[3].ncols()];
    Ok(bra_transform(half, c[0], c[1])
        .into_shape_with_order(k)
        .expect("contiguous"))
}

/// Integral-direct half transform (μν|rs) as `(nao², k3·k4)`: one parallel
/// pass over bra shell pairs with pooled engines (2-fold bra, 2-fold ket symmetry; each unique
/// quartet is computed twice, once from each side of the bra–ket swap).
fn half_transformed_direct(
    op: Operator,
    prep: &PreparedBasis,
    c3: &Array2<f64>,
    c4: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let n = prep.nbasis();
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let pool = EnginePool::new(op, prep, eri_precision())?;
    let blocks = bra_pairs(prep.nshells())
        .par_iter()
        .map(|&pair| -> Result<_, FerricError> {
            let blk = pool.with(|eng| half_transformed_pair(eng, prep, pair, c3, c4))?;
            Ok((pair, blk))
        })
        .collect::<Result<Vec<_>, FerricError>>()?;
    let mut half = Array2::<f64>::zeros((n * n, c3.ncols() * c4.ncols()));
    for ((s1, s2), blk) in blocks {
        for a in 0..dims[s1] {
            for b in 0..dims[s2] {
                let row = blk.row(a * dims[s2] + b);
                let (mu, nu) = (offs[s1] + a, offs[s2] + b);
                half.row_mut(mu * n + nu).assign(&row);
                half.row_mut(nu * n + mu).assign(&row);
            }
        }
    }
    Ok(half)
}

/// Unique shell quartets below which `dense_eri` runs serially. Measured
/// 2026-11-19 on a loaded box (load ~13 on 6 cores): water/cc-pVDZ (3k
/// quartets) took 22 ms serial vs 56 ms at 6 rayon threads; water/cc-pVTZ
/// (32k) 221 ms serial vs 130 ms.
const PAR_DENSE_ERI_QUARTET_THRESHOLD: usize = 10_000;

/// Dense (μν|λσ) over every unique shell quartet, scattered by 8-fold
/// symmetry. Parallel over bra shell pairs above
/// [`PAR_DENSE_ERI_QUARTET_THRESHOLD`] with one pooled engine per worker
/// (`for_each_with_engine`), serial below it. Deterministic: every element
/// is the image of exactly one unique quartet, so each is written by one
/// task with one value whatever the thread count or schedule.
fn dense_eri(op: Operator, prep: &PreparedBasis) -> Result<Array4<f64>, FerricError> {
    let n = prep.nbasis();
    let mut eri = Array4::<f64>::zeros((n, n, n, n));
    let base = eri.as_mut_ptr() as usize;
    let pairs = bra_pairs(prep.nshells());
    let parallel = pairs.len() * (pairs.len() + 1) / 2 >= PAR_DENSE_ERI_QUARTET_THRESHOLD;
    for_each_with_engine(
        parallel,
        pairs.len(),
        || Engine::new_2e(op, prep, eri_precision()),
        |eng, p12| scatter_bra_pair(eng, prep, &pairs, p12, base),
    )?;
    Ok(eri)
}

/// Every unique quartet (s1 s2|s3 s4) with bra pair `pairs[p12]` and ket
/// pair at or below it, written with its 8 images into the (nao,)*4 tensor
/// at `base`.
fn scatter_bra_pair(
    eng: &mut Engine,
    prep: &PreparedBasis,
    pairs: &[(usize, usize)],
    p12: usize,
    base: usize,
) -> Result<(), FerricError> {
    let n = prep.nbasis();
    let (dims, offs) = (prep.shell_dims(), prep.shell_offsets());
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let (s1, s2) = pairs[p12];
    for &(s3, s4) in &pairs[..=p12] {
        let Some(block) = quartet(eng, prep, [s1, s2, s3, s4])? else {
            continue;
        };
        let (n1, n2, n3, n4) = (dims[s1], dims[s2], dims[s3], dims[s4]);
        for a in 0..n1 {
            for b in 0..n2 {
                for c in 0..n3 {
                    for d in 0..n4 {
                        let v = block[((a * n2 + b) * n3 + c) * n4 + d];
                        let (i, j) = (offs[s1] + a, offs[s2] + b);
                        let (k, l) = (offs[s3] + c, offs[s4] + d);
                        for (p, q) in [(i, j), (j, i)] {
                            for (r, s) in [(k, l), (l, k)] {
                                // SAFETY: (p,q,r,s) and (r,s,p,q) are images
                                // of the unique quartet (s1 s2|s3 s4), which
                                // only this task computes; indices are < n.
                                unsafe {
                                    let e = base as *mut f64;
                                    *e.add(at(p, q, r, s)) = v;
                                    *e.add(at(r, s, p, q)) = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The COSX builder configuration `cosx_k` and `cosx_builder` share, and its
/// provenance label: no final pass, the SCF's default screens.
fn cosx_config(
    grid: Option<&Bound<'_, PyAny>>,
    overlap_fit: Option<bool>,
    operator: &str,
    omega: Option<f64>,
) -> PyResult<(ferric_scf::cosx_k::CosxConfig, String)> {
    let op = parse_operator(operator, omega)?;
    let mut cfg = ferric_scf::cosx_k::CosxConfig::default();
    cfg.final_grid = None;
    if let Some(g) = grid {
        cfg.grid = crate::parse_cosx_grid("grid", g)?;
    }
    if let Some(f) = overlap_fit {
        cfg.overlap_fit = f;
    }
    cfg.operator = op;
    let label = format!(
        "({}, {}, {:?}), overlap_fit={}, operator={operator}{}",
        cfg.grid.n_radial,
        cfg.grid.n_angular,
        cfg.grid.prune,
        cfg.overlap_fit,
        omega.map_or(String::new(), |w| format!(", omega={w}"))
    );
    Ok((cfg, label))
}

/// AO integrals and J/K builds for one molecule in one basis.
///
/// Construct once per geometry; every method reuses the prepared basis. ECPs
/// carried by the basis are applied exactly as `run_rhf` applies them
/// (`hcore()` includes V_ECP; `nelec` counts valence electrons).
#[pyclass(frozen)]
#[pyo3(name = "AoIntegrals")]
struct PyAoIntegrals {
    mol: Molecule,
    bs: BasisSet,
    prep: PreparedBasis,
    /// `veff`'s J / exchange-mix K maps, built on first use per
    /// (exchange mix, aux basis name).
    veff_maps: std::sync::Mutex<VeffMaps>,
    /// What this object computed (`provenance()`).
    log: provenance::Log,
}

/// `(c_sr, c_lr, omega)` as bits, and the aux basis name (`None` = exact).
type VeffKey = ([u64; 3], Option<String>);

type VeffMaps = Vec<(VeffKey, std::sync::Arc<FockResponse>)>;

fn lock_maps(m: &std::sync::Mutex<VeffMaps>) -> std::sync::MutexGuard<'_, VeffMaps> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl PyAoIntegrals {
    /// Count one call of `block` with no operator or aux.
    fn note(&self, block: &str) {
        self.log.note(BlockUse::new(block));
    }
    /// `value`, after counting one call of `block` (no operator or aux).
    fn noted<T>(&self, block: &str, value: T) -> T {
        self.note(block);
        value
    }
    /// T + V (+ V_ECP).
    fn hcore_ecp(&self) -> Array2<f64> {
        oneelectron::hcore_ecp(&self.prep, &self.mol, &self.bs)
    }
    /// `m` as a numpy array, after counting one call of `block`.
    fn array2<'py>(
        &self,
        py: Python<'py>,
        block: &str,
        m: Array2<f64>,
    ) -> Bound<'py, PyArray2<f64>> {
        self.note(block);
        PyArray2::from_owned_array(py, m)
    }
    /// A use of `block` under `operator`/`omega`, with `aux` when fitted.
    fn op_use(
        &self,
        block: &str,
        operator: &str,
        omega: Option<f64>,
        aux: Option<&PyBasisSet>,
    ) -> BlockUse {
        let u = BlockUse::new(block).with_operator(provenance::op_text(operator, omega));
        match aux {
            Some(a) => u.with_aux(self.log.aux(&a.inner)),
            None => u,
        }
    }
    /// A use of `block` with the XC functional `xc` (if any) and `aux`.
    fn xc_use(
        &self,
        block: &str,
        xc: Option<&PyXcFunctional>,
        aux: Option<&PyBasisSet>,
    ) -> BlockUse {
        let mut u = BlockUse::new(block);
        if let Some(x) = xc {
            u = u.with_xc(provenance::xc_text(&x.name, &x.grids));
        }
        if let Some(a) = aux {
            u = u.with_aux(self.log.aux(&a.inner));
        }
        u
    }
    fn aux_prep(&self, aux: &PyBasisSet) -> PyResult<PreparedBasis> {
        PreparedBasis::new(&self.mol, &aux.inner).map_err(make_err)
    }
    /// The fitted MO tensor of `df_mo` / `df_mo_domain` against the prepared
    /// aux basis `dfbs`, recording the use `u`.
    fn df_mo_with<'py>(
        &self,
        py: Python<'py>,
        (c1, c2): (PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, f64>),
        (operator, omega): (&str, Option<f64>),
        dfbs: PreparedBasis,
        aux_range: Option<(usize, usize)>,
        u: BlockUse,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let op = parse_operator(operator, omega)?;
        let n = self.prep.nbasis();
        let (c1, c2) = (checked_coeffs(c1, n, "c1")?, checked_coeffs(c2, n, "c2")?);
        let obs = &self.prep;
        let band = df_batches::check_aux_range(aux_range, dfbs.nbasis(), "df_mo")?;
        let b = py
            .allow_threads(|| -> Result<Array3<f64>, FerricError> {
                if aux_range.is_some() {
                    return df_batches::df_mo_band(op, obs, &dfbs, &c1, &c2, band);
                }
                let raw = eri3_tensor(op, obs, &dfbs)?;
                let mo = ferric_mp2::mo_transform::transform_3center_ov(&raw, &c1, &c2);
                let v = coulomb_metric_2c(op, &dfbs)?;
                let v_is = ferric_mp2::rimp2::metric_inverse_sqrt(&v, op)?;
                Ok(ferric_mp2::mo_transform::dress_3index(&mo, &v_is))
            })
            .map_err(make_err)?;
        self.log.note(u);
        Ok(PyArray3::from_owned_array(py, b))
    }
    /// `aux` placed only on the atoms `atoms` (ascending, distinct, in range):
    /// the fitting basis of a local fitting domain. Centres and order are
    /// those of the full molecule's aux functions on those atoms.
    fn aux_prep_on(&self, aux: &PyBasisSet, atoms: &[usize]) -> PyResult<PreparedBasis> {
        let n = self.mol.atoms.len();
        if atoms.is_empty() {
            return Err(make_err("aux_atoms is empty"));
        }
        if atoms.windows(2).any(|w| w[0] >= w[1]) {
            return Err(make_err(
                "aux_atoms must be strictly increasing (no repeats)",
            ));
        }
        if let Some(&bad) = atoms.iter().find(|&&a| a >= n) {
            return Err(make_err(format!(
                "aux_atoms: atom {bad} out of range (molecule has {n})"
            )));
        }
        let sub = Molecule {
            atoms: atoms.iter().map(|&a| self.mol.atoms[a].clone()).collect(),
            charge: 0,
            multiplicity: 1,
        };
        PreparedBasis::new(&sub, &aux.inner).map_err(make_err)
    }
    /// Refuse an `XcFunctional` built for another molecule or basis.
    fn same_system(&self, xc: &PyXcFunctional) -> PyResult<()> {
        let same_atoms = xc.mol.atoms.len() == self.mol.atoms.len()
            && xc
                .mol
                .atoms
                .iter()
                .zip(&self.mol.atoms)
                .all(|(a, b)| a.z == b.z && [a.x, a.y, a.zpos] == [b.x, b.y, b.zpos]);
        if !same_atoms || xc.bs.name != self.bs.name || xc.prep.nbasis() != self.prep.nbasis() {
            return Err(crate::errors::input_err(
                "xc was built by another AoIntegrals (different molecule or basis)",
            ));
        }
        Ok(())
    }

    /// The cached J / exchange-mix K map for `(mix, aux)`.
    fn veff_map(
        &self,
        py: Python<'_>,
        mix: (f64, f64, f64),
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<std::sync::Arc<FockResponse>> {
        let key: VeffKey = (
            [mix.0.to_bits(), mix.1.to_bits(), mix.2.to_bits()],
            aux.map(|a| a.inner.name.clone()),
        );
        if let Some((_, m)) = lock_maps(&self.veff_maps).iter().find(|(k, _)| *k == key) {
            return Ok(m.clone());
        }
        let aux = response_aux(aux, memory_budget_gb);
        let spec = XcSpec {
            name: String::new(),
            grid: Default::default(),
            nlc: Default::default(),
            mix,
        };
        let zero = Array2::<f64>::zeros((self.prep.nbasis(), self.prep.nbasis()));
        let (mol, bs) = (&self.mol, &self.bs);
        let map = py
            .allow_threads(|| {
                FockResponse::new(mol, bs, Some(&spec), (&zero, &zero), aux_ref(&aux), false)
            })
            .map_err(make_err)?;
        let map = std::sync::Arc::new(map);
        lock_maps(&self.veff_maps).push((key, map.clone()));
        Ok(map)
    }

    /// The RI-J / RI-K Hessian pieces of the `aux` fits at `d`.
    fn df_hessian(
        &self,
        py: Python<'_>,
        d: &Array2<f64>,
        op: Operator,
        aux: &PyBasisSet,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<ferric_scf::hessian::blocks::DfJkHessian> {
        let budget = ferric_scf::rhf::resolve_three_index_budget(
            super::budget_bytes_from_gb(memory_budget_gb).unwrap_or(0),
        );
        let (mol, prep, abs) = (&self.mol, &self.prep, &aux.inner);
        py.allow_threads(|| {
            ferric_scf::hessian::blocks::df_jk_hessian(mol, prep, abs, op, budget, d)
        })
        .map_err(make_err)
    }

    /// dV_nn/dR: `oneelectron_gradient` at D = W = 0 is exactly its
    /// nuclear-repulsion term (every other term is linear in D or W).
    fn nuclear_gradient(&self) -> Result<Array2<f64>, FerricError> {
        let zero = Array2::<f64>::zeros((self.prep.nbasis(), self.prep.nbasis()));
        ferric_scf::gradient::oneelectron_gradient(&self.mol, &self.prep, &zero, &zero, None)
    }
}

#[pymethods]
impl PyAoIntegrals {
    #[new]
    fn new(mol: &PyMolecule, basis_set: &PyBasisSet) -> PyResult<Self> {
        let emol = crate::system::ecp_molecule(mol, basis_set);
        let prep = PreparedBasis::new(&emol, &basis_set.inner).map_err(make_err)?;
        let log = provenance::Log::new(&emol, &basis_set.inner);
        Ok(PyAoIntegrals {
            mol: emol,
            bs: basis_set.inner.clone(),
            prep,
            veff_maps: std::sync::Mutex::new(Vec::new()),
            log,
        })
    }
    /// Number of AO basis functions.
    #[getter]
    fn nao(&self) -> usize {
        self.prep.nbasis()
    }
    /// Number of auxiliary functions `aux` places on this molecule: the first
    /// axis of `df_mo`, and what `aux_range` bands (builds no integrals).
    fn n_aux(&self, aux: &PyBasisSet) -> PyResult<usize> {
        Ok(self.aux_prep(aux)?.nbasis())
    }
    /// Electron count after ECP core removal (what the SCF occupies).
    #[getter]
    fn nelec(&self) -> i32 {
        self.mol.nelec()
    }
    /// Nuclear repulsion energy (Hartree), with ECP-effective charges.
    fn nuclear_repulsion(&self) -> f64 {
        self.noted("nuclear_repulsion", self.mol.nuclear_repulsion())
    }
    /// AO offset of each shell plus a trailing `nao` (length nshells + 1,
    /// like PySCF's `ao_loc`): shell `i` is AOs `offs[i]..offs[i + 1]`.
    fn shell_offsets(&self) -> Vec<usize> {
        self.prep.shell_offsets().to_vec()
    }
    /// Atom index of each shell.
    fn shell_atoms(&self) -> Vec<usize> {
        self.prep.shell_to_atom().to_vec()
    }
    /// Atom index of each AO.
    fn ao_atoms(&self) -> Vec<usize> {
        self.prep.ao_to_atom()
    }
    /// Overlap S (nao × nao).
    fn overlap<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.array2(py, "overlap", oneelectron::overlap(&self.prep))
    }
    /// Cross overlap ⟨μ | κ⟩ (nao × n_other) between this basis and `other`
    /// placed on the same molecule, columns in `other`'s AO order (what
    /// `AoIntegrals(mol, other)` uses). Dual-basis projections, minimal-basis
    /// projected atomic orbitals and IAOs start from it.
    fn overlap_with<'py>(
        &self,
        py: Python<'py>,
        other: &PyBasisSet,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        // The merged OBS+other basis would supply a missing element from
        // `self.bs`, and the provenance mask would then drop its columns
        // silently: require `other` to cover the molecule on its own, as
        // `AoIntegrals(mol, other)` does.
        let n_other = self.aux_prep(other)?.nbasis();
        let (mol, bs, other_bs) = (&self.mol, &self.bs, &other.inner);
        let cx = py
            .allow_threads(|| ferric_integrals::cabs::cross_overlap(mol, bs, other_bs))
            .map_err(make_err)?;
        if cx.nobs != self.prep.nbasis() || cx.nri != n_other {
            return Err(make_err(FerricError::Basis(format!(
                "overlap_with: cross overlap is {} x {}, expected {} x {}",
                cx.nobs,
                cx.nri,
                self.prep.nbasis(),
                n_other
            ))));
        }
        // The second basis is not an RI basis, so it is recorded beside the
        // block rather than as `aux`.
        let rec = self.log.aux(other_bs);
        let sources: Vec<String> = rec
            .elements
            .iter()
            .map(|e| format!("Z={}: {}", e.z, e.source))
            .collect();
        self.log
            .note(BlockUse::new("overlap_with").with_approximation(
                "second_basis",
                format!("{} ({})", rec.name, sources.join("; ")),
            ));
        Ok(PyArray2::from_owned_array(py, cx.s_or))
    }
    /// Seminumerical (COSX) exchange `K_μν = Σ_λσ (μλ|g|νσ) D_λσ` of a
    /// symmetric AO density (nao × nao), the builder `run_rhf(k_builder=
    /// "cosx")` uses, with no RI-K tensor, so memory stays at the grid
    /// batches. `operator` / `omega` select the kernel `g` as for `link_k`:
    /// `"coulomb"` (default, no omega), `"erf"` or `"erfc"` with `omega > 0`
    /// in Bohr⁻¹ — only the point-charge potential integrals change (the
    /// screen and the overlap fit are operator-independent). `grid` is
    /// `(radial, angular)` or `(radial, angular, prune)` as `run_rhf`'s
    /// `cosx_grid` (default: the pruned sgx (35, 194) SCF grid, no final
    /// pass); `overlap_fit` as `cosx_overlap_fit` (default True).
    ///
    /// `unit_scale` (default False) builds `s * K(D / s)` with `s = max|D|`,
    /// so the screens act on a unit-scale density whatever `D` is: `K(c D) =
    /// c K(D)` to rounding, and a DIFFERENCE density (`D - D_ref`, max
    /// 1e-4) is screened on its own scale instead of being screened away.
    /// `False` (the default, unchanged from before `unit_scale` existed)
    /// screens at the density's absolute scale, as the SCF's
    /// `k_builder="cosx"` does (not homogeneous in `D`). The grid is rebuilt
    /// on every call; `cosx_builder` builds it once for many densities.
    #[pyo3(signature = (density, *, grid=None, overlap_fit=None, operator="coulomb", omega=None, unit_scale=false))]
    fn cosx_k<'py>(
        &self,
        density: PyReadonlyArray2<'py, f64>,
        grid: Option<&Bound<'py, PyAny>>,
        overlap_fit: Option<bool>,
        operator: &str,
        omega: Option<f64>,
        unit_scale: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let py = density.py();
        let (cfg, label) = cosx_config(grid, overlap_fit, operator, omega)?;
        let n = self.prep.nbasis();
        let d = density.as_array().as_standard_layout().into_owned();
        if d.dim() != (n, n) {
            return Err(crate::errors::input_err(format!(
                "density is {:?}; this AoIntegrals has nao = {n}",
                d.dim()
            )));
        }
        if d.iter().any(|x| !x.is_finite()) {
            return Err(crate::errors::input_err("density has a non-finite entry"));
        }
        cosx_builder::check_symmetric(&d)?;
        let (mol, prep) = (&self.mol, &self.prep);
        let k = py
            .allow_threads(|| -> Result<Array2<f64>, FerricError> {
                let ctx = ParallelContext::default();
                let mut ck = ferric_scf::cosx_k::CosxK::new(&ctx, mol, prep, cfg, 0)?;
                cosx_builder::build_one(&mut ck, &d, unit_scale)
            })
            .map_err(make_err)?;
        self.log.note(
            BlockUse::new("cosx_k")
                .with_approximation("cosx_grid", format!("{label}, unit_scale={unit_scale}")),
        );
        Ok(PyArray2::from_owned_array(py, k))
    }
    /// A reusable COSX exchange builder: `CosxK` holds the grid, the pair
    /// bounds, the overlap fit's factor and (up to `cache_gb`) the AO values
    /// on the grid, built ONCE, so each `.k(D)` pays only the density-
    /// dependent work. Same `grid` / `overlap_fit` / `operator` / `omega` as
    /// `cosx_k`, and `.k(D)` equals `cosx_k(D, ...)` bit for bit (the cache
    /// holds values `cosx_k` recomputes; it never changes a result).
    ///
    /// `cache_gb` (default 1.0) caps the kept AO values on the grid in GB; 0
    /// keeps none (the grid, bounds and fit are still reused). The object
    /// keeps this `AoIntegrals` alive and is NOT thread-safe to build on from
    /// several Python threads at once (calls serialize).
    #[pyo3(signature = (*, grid=None, overlap_fit=None, operator="coulomb", omega=None, cache_gb=1.0))]
    fn cosx_builder<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        grid: Option<&Bound<'py, PyAny>>,
        overlap_fit: Option<bool>,
        operator: &str,
        omega: Option<f64>,
        cache_gb: f64,
    ) -> PyResult<PyCosxK> {
        if !(cache_gb >= 0.0 && cache_gb.is_finite()) {
            return Err(crate::errors::input_err(format!(
                "cache_gb must be finite and >= 0, got {cache_gb}"
            )));
        }
        let (cfg, label) = cosx_config(grid, overlap_fit, operator, omega)?;
        let this = slf.get();
        let cache_bytes = (cache_gb * 1e9) as usize;
        let built = PyCosxK::build(
            py,
            slf.clone().unbind(),
            this,
            cfg,
            cache_bytes,
            label.clone(),
        )?;
        this.log
            .note(BlockUse::new("cosx_builder").with_approximation(
                "cosx_grid",
                format!("{label}, unit_scale chosen per k() call (default False)"),
            ));
        Ok(built)
    }
    /// Kinetic energy T (nao × nao).
    fn kinetic<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.array2(py, "kinetic", oneelectron::kinetic(&self.prep))
    }
    /// Nuclear attraction V (nao × nao), ECP-effective charges, no V_ECP.
    fn nuclear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.array2(py, "nuclear", oneelectron::nuclear(&self.prep))
    }
    /// The ECP projector V_ECP (nao × nao), or `None` without an ECP basis.
    fn ecp<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        oneelectron::ecp_potential(&self.mol, &self.bs).map(|v| self.array2(py, "ecp", v))
    }
    /// Core Hamiltonian T + V (+ V_ECP), the matrix `run_rhf` starts from.
    fn hcore<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.array2(py, "hcore", self.hcore_ecp())
    }
    /// Dipole integrals ⟨μ|(r - origin)|ν⟩, shape (3, nao, nao); `origin` in
    /// Bohr. The electronic dipole is `-einsum('xij,ij->x', d, D)`.
    #[pyo3(signature = (origin=(0.0, 0.0, 0.0)))]
    fn dipole<'py>(
        &self,
        py: Python<'py>,
        origin: (f64, f64, f64),
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let [x, y, z] =
            oneelectron::dipole(&self.prep, [origin.0, origin.1, origin.2]).map_err(make_err)?;
        let n = self.prep.nbasis();
        let mut out = Array3::<f64>::zeros((3, n, n));
        for (axis, m) in [x, y, z].iter().enumerate() {
            out.index_axis_mut(ndarray::Axis(0), axis).assign(m);
        }
        self.note("dipole");
        Ok(PyArray3::from_owned_array(py, out))
    }
    /// Dense 4-index ERIs (μν|λσ) in chemists' notation, shape (nao,)*4.
    ///
    /// nao⁴ memory: raises `ValueError` above `max_gb` GiB (default 2) rather
    /// than exhausting RAM. For anything but small systems use `jk()`, or
    /// `eri3()` + `eri2()` for density fitting.
    #[pyo3(signature = (operator="coulomb", omega=None, max_gb=DEFAULT_ERI_MAX_GB))]
    fn eri<'py>(
        &self,
        py: Python<'py>,
        operator: &str,
        omega: Option<f64>,
        max_gb: f64,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let op = parse_operator(operator, omega)?;
        let n = self.prep.nbasis() as f64;
        let gb = n.powi(4) * 8.0 / f64::from(1u32 << 30);
        if gb > max_gb {
            return Err(crate::errors::input_err(format!(
                "dense ERI tensor needs {gb:.2} GiB > max_gb={max_gb}; use jk() or eri3()/eri2(), \
                 or raise max_gb"
            )));
        }
        let prep = &self.prep;
        let eri = py.allow_threads(|| dense_eri(op, prep)).map_err(make_err)?;
        self.log.note(self.op_use("eri", operator, omega, None));
        Ok(PyArray4::from_owned_array(py, eri))
    }
    /// The rows `row_start..row_stop` of `eri()` over its first index, shape
    /// (row_stop - row_start, nao, nao, nao): the producer behind the AO
    /// tensor CASSCF and SC-NEVPT2 keep in memory, on disk or recomputed
    /// (`ferric_integrals::dense_eri::AoEriRows`). Only the shell quartets that touch
    /// the rows are computed, and a row has the same bits in every range.
    /// With `Panels` it makes the tensor a stored or recomputed one.
    #[pyo3(signature = (row_start, row_stop, operator="coulomb", omega=None))]
    fn eri_rows<'py>(
        &self,
        py: Python<'py>,
        row_start: usize,
        row_stop: usize,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let op = parse_operator(operator, omega)?;
        let n = self.prep.nbasis();
        if row_start >= row_stop || row_stop > n {
            return Err(crate::errors::input_err(format!(
                "rows {row_start}..{row_stop} are not a range within the {n} basis functions"
            )));
        }
        let (prep, w) = (&self.prep, row_stop - row_start);
        let rows = py
            .allow_threads(|| -> Result<Array4<f64>, FerricError> {
                let mut out = Array2::<f64>::zeros((w, n.pow(3)));
                ferric_integrals::dense_eri::AoEriRows::new(prep, op)?
                    .fill(row_start, out.view_mut())?;
                out.into_shape_with_order((w, n, n, n))
                    .map_err(|e| FerricError::General(format!("AO integral rows: {e}")))
            })
            .map_err(make_err)?;
        self.log
            .note(self.op_use("eri_rows", operator, omega, None));
        Ok(PyArray4::from_owned_array(py, rows))
    }
    /// 3-index ERIs (P|μν) against the auxiliary basis `aux`, shape
    /// (naux, nao, nao). Raw integrals: no metric is applied.
    #[pyo3(signature = (aux, operator="coulomb", omega=None, memory_budget_gb=None))]
    fn eri3<'py>(
        &self,
        py: Python<'py>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let op = parse_operator(operator, omega)?;
        let dfbs = self.aux_prep(aux)?;
        let obs = &self.prep;
        let t = py
            .allow_threads(|| crate::integrals::eri3_checked(op, obs, &dfbs, memory_budget_gb))
            .map_err(make_err)?;
        self.log
            .note(self.op_use("eri3", operator, omega, Some(aux)));
        Ok(PyArray3::from_owned_array(py, t))
    }
    /// A block of `eri3`: the raw (P|μν) for P on the atoms `aux_atoms`, μ on
    /// the atoms `ao_atoms_left` and ν on `ao_atoms_right` (default: the
    /// left atoms). Each atom list is ascending and distinct, like
    /// `df_mo_domain`'s `aux_atoms`.
    ///
    /// Returns `(eri, aux_index, left_index, right_index)`: `eri` of shape
    /// (len(aux_index), len(left_index), len(right_index)), and the indices
    /// of those functions in the full aux basis (`eri3`'s first axis) and in
    /// this basis, so `eri == eri3(aux)[np.ix_(aux_index, left_index,
    /// right_index)]` (to the last bit or so: the aux basis is placed on the
    /// sub-molecule). Only the block's shell triples are computed, so the
    /// cost is proportional to the block; nothing of size nao² is formed.
    #[pyo3(signature = (aux, aux_atoms, ao_atoms_left, ao_atoms_right=None, operator="coulomb", omega=None))]
    fn eri3_block<'py>(
        slf: &Bound<'py, Self>,
        aux: &PyBasisSet,
        aux_atoms: Vec<usize>,
        ao_atoms_left: Vec<usize>,
        ao_atoms_right: Option<Vec<usize>>,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Eri3Block<'py>> {
        let (this, py) = (slf.get(), slf.py());
        let op = parse_operator(operator, omega)?;
        let dfbs = this.aux_prep_on(aux, &aux_atoms)?;
        let right_atoms = ao_atoms_right.unwrap_or_else(|| ao_atoms_left.clone());
        let natoms = this.mol.atoms.len();
        for (name, atoms) in [
            ("ao_atoms_left", &ao_atoms_left),
            ("ao_atoms_right", &right_atoms),
        ] {
            if atoms.windows(2).any(|w| w[0] >= w[1]) {
                return Err(make_err(format!(
                    "{name} must be strictly increasing (no repeats)"
                )));
            }
            if let Some(&bad) = atoms.iter().find(|&&a| a >= natoms) {
                return Err(make_err(format!(
                    "{name}: atom {bad} out of range (molecule has {natoms})"
                )));
            }
        }
        // Shells (and their functions) of this basis on a set of atoms.
        let on_atoms = |pb: &PreparedBasis, atoms: &[usize]| -> (Vec<usize>, Vec<i64>) {
            let mut shells = Vec::new();
            let mut index = Vec::new();
            for (s, (&a, (&d, &o))) in pb
                .shell_to_atom()
                .iter()
                .zip(pb.shell_dims().iter().zip(pb.shell_offsets()))
                .enumerate()
            {
                if atoms.binary_search(&a).is_ok() {
                    shells.push(s);
                    index.extend((o..o + d).map(|i| i as i64));
                }
            }
            (shells, index)
        };
        let (left, left_index) = on_atoms(&this.prep, &ao_atoms_left);
        let (right, right_index) = on_atoms(&this.prep, &right_atoms);
        let (_, aux_index) = on_atoms(&this.aux_prep(aux)?, &aux_atoms);
        debug_assert_eq!(aux_index.len(), dfbs.nbasis());
        let bytes = dfbs
            .nbasis()
            .saturating_mul(left_index.len())
            .saturating_mul(right_index.len())
            .saturating_mul(8);
        let obs = &this.prep;
        let t = py
            .allow_threads(|| -> Result<Array3<f64>, FerricError> {
                let _charge = crate::memory_scope::charge(
                    &format!(
                        "3-index (P|mn) block ({}, {}, {})",
                        dfbs.nbasis(),
                        left_index.len(),
                        right_index.len()
                    ),
                    bytes,
                    None,
                )?;
                ferric_integrals::threeindex::eri3_shell_block(op, obs, &dfbs, &left, &right)
            })
            .map_err(make_err)?;
        this.log.note(
            this.op_use("eri3_block", operator, omega, Some(aux))
                .with_approximation(
                    "block",
                    format!(
                        "aux on {} / AO on {} x {} of {natoms} atoms",
                        aux_atoms.len(),
                        ao_atoms_left.len(),
                        right_atoms.len()
                    ),
                ),
        );
        Ok((
            PyArray3::from_owned_array(py, t),
            numpy::PyArray1::from_vec(py, aux_index),
            numpy::PyArray1::from_vec(py, left_index),
            numpy::PyArray1::from_vec(py, right_index),
        ))
    }
    /// 2-index ERIs (P|Q) of the auxiliary basis `aux` (the fitting metric
    /// when `operator` is the fitted kernel), shape (naux, naux).
    #[pyo3(signature = (aux, operator="coulomb", omega=None))]
    fn eri2<'py>(
        &self,
        py: Python<'py>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let op = parse_operator(operator, omega)?;
        let dfbs = self.aux_prep(aux)?;
        let m = py
            .allow_threads(|| coulomb_metric_2c(op, &dfbs))
            .map_err(make_err)?;
        self.log
            .note(self.op_use("eri2", operator, omega, Some(aux)));
        Ok(PyArray2::from_owned_array(py, m))
    }
    /// Shell-pair Schwarz factors `Q[i, j] = sqrt(max |(μν|μν)|)` over
    /// μ ∈ shell i, ν ∈ shell j, shape (nshell, nshell), symmetric. Shell `i`
    /// is AOs `shell_offsets()[i]..shell_offsets()[i + 1]`.
    ///
    /// A rigorous bound (Cauchy-Schwarz): `Q[i, j] * Q[k, l]` bounds every
    /// |(μν|λσ)| in the quartet (ij|kl), and `Q[i, j] * sqrt((P|P))`, with
    /// `(P|P)` from `eri2`'s diagonal, bounds every 3-index |(μν|P)|. This is
    /// the table the direct J/K builders screen with.
    #[pyo3(signature = (operator="coulomb", omega=None))]
    fn schwarz<'py>(
        &self,
        py: Python<'py>,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let op = parse_operator(operator, omega)?;
        let prep = &self.prep;
        let q = py
            .allow_threads(|| ferric_integrals::schwarz::schwarz(op, prep))
            .map_err(make_err)?;
        self.log.note(self.op_use("schwarz", operator, omega, None));
        Ok(PyArray2::from_owned_array(py, q))
    }
    /// CSAM table, shape (nshell, nshell), symmetric, exact `1.0` diagonal:
    /// `X[i, j] = min(1, max |(μμ|νν)| / min (n_μ n_ν))` for i ≠ j, with both
    /// the max and the min taken over μ ∈ shell i, ν ∈ shell j, and
    /// `n_μ = sqrt(|(μμ|μμ)|)`. This is the largest numerator over the
    /// smallest norm product, not the largest per-pair ratio. The two agree
    /// only when every function in each shell has the same norm; they can
    /// differ whenever a shell's functions have unequal norms (Cartesian d, for
    /// example, and spherical f and higher can too).
    ///
    /// NOT a bound. CSAM ESTIMATES the quartet (ij|kl) as
    /// `Q[i,j] * Q[k,l] * sqrt(max(X[i,k] * X[j,l], X[i,l] * X[j,k]))`
    /// (Thompson & Ochsenfeld), with `Q` from `schwarz()` called with the SAME
    /// `operator` and `omega` as this table (an erf estimate needs erf `Q`, not
    /// the default Coulomb one). The estimate can fall below the true integral. It is the table `[scf] screening = "csam"`
    /// uses. `"erfc"` is refused (the error names the rigorous `"csb"`
    /// alternative).
    #[pyo3(signature = (operator="coulomb", omega=None))]
    fn csam_x<'py>(
        &self,
        py: Python<'py>,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let op = parse_operator(operator, omega)?;
        let prep = &self.prep;
        let x = py
            .allow_threads(|| ferric_integrals::csam::csam_x_table(op, prep))
            .map_err(make_err)?;
        self.log.note(self.op_use("csam_x", operator, omega, None));
        Ok(PyArray2::from_owned_array(py, x))
    }
    /// CSB table `M[i, j] = sqrt(max |(μμ|νν)|)` over μ ∈ shell i, ν ∈ shell
    /// j, shape (nshell, nshell), symmetric — the table `[scf] screening =
    /// "csb"` uses.
    ///
    /// A rigorous, distance-including bound (Thompson & Ochsenfeld, J. Chem.
    /// Phys. 147, 144101 (2017), Eq. 8): every |(μν|λσ)| in the quartet
    /// (ij|kl) is at most `min(Q[i,j] Q[k,l], M[i,k] M[j,l], M[i,l] M[j,k])`,
    /// with `Q` from `schwarz()` called with the SAME `operator` and `omega`.
    /// Unlike `csam_x`, valid for `"erfc"`, the regime it is for.
    #[pyo3(signature = (operator="coulomb", omega=None))]
    fn csb_m<'py>(
        &self,
        py: Python<'py>,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let op = parse_operator(operator, omega)?;
        let prep = &self.prep;
        let m = py
            .allow_threads(|| ferric_integrals::csb::csb_m_table(op, prep))
            .map_err(make_err)?;
        self.log.note(self.op_use("csb_m", operator, omega, None));
        Ok(PyArray2::from_owned_array(py, m))
    }
    /// Coulomb and exchange matrices `(J, K)` of an AO density, built by the
    /// same Schwarz-screened direct J/K the SCF uses.
    ///
    /// `J_μν = Σ (μν|λσ) D_λσ`, `K_μν = Σ (μλ|νσ) D_λσ`; pass the TOTAL
    /// density and the closed-shell Fock matrix is `hcore() + J - 0.5 * K`.
    /// `thresh` is the Schwarz screening threshold (the SCF's
    /// `integral_thresh`, default 1e-12).
    ///
    /// `hermi` (PySCF's convention): 1 (default) a symmetric density,
    /// checked; 0 any real density (`J[D] = J[(D + Dᵀ)/2]`, K general, e.g.
    /// a transition density `C_v X C_oᵀ`); 2 an antisymmetric density,
    /// checked (`J = 0`, K antisymmetric). `density` may be `(nao, nao)` or
    /// a stack `(k, nao, nao)`; J and K come back in the same shape, the
    /// whole stack built in ONE pass over the integrals. A single symmetric
    /// density takes the original build; every other call takes the
    /// multi-density build, which screens each density scaled to
    /// `max|D| ~ 1` (so `jk(s·D) = s·jk(D)`) — the two agree to the
    /// screening error (`blocks/jk_general.rs`).
    ///
    /// `screening` is the `[scf] screening` knob of the SCF: `"schwarz"`
    /// (default, Q·Q), `"csb"` (Thompson & Ochsenfeld's rigorous,
    /// distance-including `min(Q Q, M M, M M)`, see `csb_m()`; valid for erfc)
    /// or `"csam"` (an estimate, refused for erfc). Only the single symmetric
    /// density build takes a non-default value.
    #[pyo3(signature = (density, operator="coulomb", omega=None, thresh=1e-12, *, hermi=1, screening="schwarz"))]
    fn jk<'py>(
        &self,
        density: PyReadonlyArrayDyn<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        thresh: f64,
        hermi: i64,
        screening: &str,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
        let py = density.py();
        let op = parse_operator(operator, omega)?;
        let hermi = Hermi::parse(hermi)?;
        let n = self.prep.nbasis();
        let ds = checked_densities(density, n, hermi)?;
        let prep = &self.prep;
        let stacked = ds.stacked;
        let kind = jk_screening(screening, stacked, hermi)?;
        let mats = ds.mats;
        let (js, ks) = py.allow_threads(|| -> PyResult<(Vec<Array2<f64>>, Vec<Array2<f64>>)> {
            if !stacked && hermi == Hermi::Symmetric {
                let bounds =
                    SchwarzBounds::compute_for_screening(op, prep, kind).map_err(make_err)?;
                let mut j = Array2::<f64>::zeros((n, n));
                let mut k = Array2::<f64>::zeros((n, n));
                ferric_scf::rhf::build_jk(
                    &ParallelContext::default(),
                    prep,
                    &bounds,
                    thresh,
                    &mats[0],
                    &mut j,
                    &mut k,
                )
                .map_err(make_err)?;
                return Ok((vec![j], vec![k]));
            }
            ao_jk_multi(op, prep, thresh, &mats, hermi)
        })?;
        self.log
            .note(self.op_use("jk", operator, omega, None).with_approximation(
                "screening",
                format!("{} threshold {thresh:e} (jk)", screening_label(kind)),
            ));
        Ok((shaped(py, js, n, stacked), shaped(py, ks, n, stacked)))
    }
    /// Coulomb matrix `J` alone of an AO density: the J-only integral-direct
    /// build, no exchange work at all. `j(D)` equals `jk(D)[0]` to the
    /// screening error and costs a fraction of `jk(D)` (the J-only direct
    /// build). For a caller that has frozen exchange (an
    /// ACE-compressed short-range K) and only needs J rebuilt.
    ///
    /// `J_μν = Σ (μν|λσ) D_λσ` for `operator` `"coulomb"`, `"erf"` or
    /// `"erfc"` (the last two need `omega`). `density` is `(nao, nao)` or a
    /// stack `(k, nao, nao)` (`J` comes back in the same shape; a stack is
    /// `k` passes over the integrals, with one set of screening tables
    /// reused). `hermi` is `jk`'s: 1 (default) a symmetric density, checked;
    /// 0 any real density (`J[D] = J[(D + Dᵀ)/2]`); 2 an antisymmetric one
    /// (`J = 0`, no integrals computed).
    ///
    /// `thresh` bounds the screening: a shell quartet `(μν|λσ)` is skipped
    /// when `B · max(‖D_μν‖∞, ‖D_λσ‖∞) < thresh`, where `B` is the quartet's
    /// bound (`screening="schwarz"`: `Q_μν Q_λσ`; `"csb"`: the smallest of
    /// that and Thompson & Ochsenfeld's distance-aware `M_μλ M_νσ`,
    /// `M_μσ M_νλ`, valid for every operator, see `csb_m()`) and the density
    /// factor is the max over the two density blocks the Coulomb contraction
    /// reads (`jk` also includes the four exchange blocks, which J never
    /// touches). The screen bounds each skipped quartet's ERI times density
    /// product (rigorous for `"schwarz"` and `"csb"`), not a `J` element's
    /// accumulated error: that sums such products over the skipped quartets
    /// touching the element, times the shell-block size and the symmetry
    /// multiplicity of the scatter, a worst case that grows with system size
    /// while the measured error stays far below it (the tests pin
    /// `|J - jk(D)[0]| <= 1e-10` at `thresh=1e-12`). `"csam"` is a non-rigorous estimate, refused for `erfc`.
    ///
    /// The 8-fold symmetry of the integrals is exploited as in `jk`: each
    /// unique shell quartet is computed once.
    #[pyo3(signature = (density, operator="coulomb", omega=None, thresh=1e-12, *, hermi=1, screening="schwarz"))]
    fn j<'py>(
        &self,
        density: PyReadonlyArrayDyn<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        thresh: f64,
        hermi: i64,
        screening: &str,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        use ferric_scf::direct_j::DirectJ;
        let py = density.py();
        let op = parse_operator(operator, omega)?;
        let hermi = Hermi::parse(hermi)?;
        let n = self.prep.nbasis();
        let ds = checked_densities(density, n, hermi)?;
        let prep = &self.prep;
        let stacked = ds.stacked;
        let kind = ScreeningKind::parse_config_str(screening).map_err(crate::errors::input_err)?;
        let mats = ds.mats;
        let js = py.allow_threads(|| -> PyResult<Vec<Array2<f64>>> {
            let zero = || Array2::<f64>::zeros((n, n));
            if kind == ScreeningKind::Csam && operator == "erfc" {
                // Refused by the table itself (naming "csb"), before the
                // zero shortcuts below could skip it.
                ferric_integrals::csam::csam_x_table(op, prep).map_err(make_err)?;
            }
            if mats.is_empty() || hermi == Hermi::Antisymmetric {
                return Ok(mats.iter().map(|_| zero()).collect());
            }
            let ctx = ParallelContext::default();
            // A SIGINT leaves DirectJ's walk partial but `Ok`: raise instead
            // of returning (and recording) a truncated J.
            ctx.check_interrupted().map_err(make_err)?;
            let bounds = SchwarzBounds::compute_for_screening(op, prep, kind).map_err(make_err)?;
            let mut dj = DirectJ::new(&ctx, prep, &bounds, thresh, usize::MAX).with_j_pair_screen();
            mats.iter()
                .map(|d| {
                    let d = if hermi == Hermi::General {
                        sym_part(d)
                    } else {
                        d.clone()
                    };
                    let mut j = zero();
                    dj.build(&d, &mut j).map_err(make_err)?;
                    ctx.check_interrupted().map_err(make_err)?;
                    Ok(j)
                })
                .collect()
        })?;
        self.log
            .note(self.op_use("j", operator, omega, None).with_approximation(
                "screening",
                format!("{} threshold {thresh:e} (J only)", screening_label(kind)),
            ));
        Ok(shaped(py, js, n, stacked))
    }
    /// Exchange matrix `K` of a symmetric AO density from the LinK builder
    /// (the SCF's `k_builder = "link"`), plus its work counter.
    ///
    /// `screening="schwarz"` judges each quartet by `Q_ij Q_kl`;
    /// `screening="csb"` by the combined Schwarz bound (`csb_m()`), which
    /// includes the bra-ket distance and is rigorous for `coulomb`, `erf`
    /// and `erfc`; `screening="csam"` by the combined Schwarz approximation
    /// (`csam_x()`), a NON-rigorous estimate that can fall below a true
    /// integral, for `coulomb` and `erf` only (`erfc` is refused and names
    /// `"csb"`).
    ///
    /// LinK's significant-pair list is judged without the density, which is
    /// a necessary condition only for `max|D| <= 1`. So a density is built as
    /// `s * LinK(D / s)` with `thresh / s`, `s = max(1, max|D|)` (the
    /// convention of `jk`'s multi-density build): a unit-scale density is
    /// built exactly as given.
    ///
    /// Returns `(K, stats)`, `stats` a dict with `quartets` (shell quartets
    /// computed).
    #[pyo3(signature = (density, operator="coulomb", omega=None, thresh=1e-12, *, screening="schwarz"))]
    fn link_k<'py>(
        &self,
        density: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        thresh: f64,
        screening: &str,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, pyo3::types::PyDict>)> {
        use ferric_scf::screening::{LinkBound, ScreeningKind};
        let py = density.py();
        let op = parse_operator(operator, omega)?;
        let kind = ScreeningKind::parse_config_str(screening).map_err(crate::errors::input_err)?;
        if kind == ScreeningKind::Csam && operator == "erfc" {
            // CSAM's estimate is not defined for short-range kernels
            // (Thompson & Ochsenfeld recommend CSB there).
            return Err(crate::errors::input_err(
                "screening=\"csam\" does not support operator=\"erfc\"; use screening=\"csb\"",
            ));
        }
        let n = self.prep.nbasis();
        let d = density.as_array().as_standard_layout().into_owned();
        if d.dim() != (n, n) || d.iter().any(|x| !x.is_finite()) {
            return Err(crate::errors::input_err(format!(
                "density must be a finite ({n}, {n}) array, got {:?}",
                d.dim()
            )));
        }
        let scale = d.iter().fold(0.0_f64, |m, x| m.max(x.abs())).max(1.0);
        if (&d - &d.t()).iter().any(|x| x.abs() > 1e-10 * scale) {
            return Err(crate::errors::input_err("density must be symmetric"));
        }
        let prep = &self.prep;
        let (k, quartets) = py
            .allow_threads(|| -> Result<(Array2<f64>, usize), FerricError> {
                let ctx = ParallelContext::default();
                let sb = SchwarzBounds::compute_for_screening(op, prep, kind)?;
                let bound = LinkBound::SchwarzRef(&sb);
                let mut link = ferric_scf::link_k::LinkK::new(
                    &ctx,
                    prep,
                    &bound,
                    op,
                    thresh / scale,
                    usize::MAX,
                );
                let mut k = Array2::<f64>::zeros((n, n));
                let quartets = link.build(&(&d / scale), &mut k)?;
                k *= scale;
                Ok((k, quartets))
            })
            .map_err(make_err)?;
        let label = screening_label(kind);
        self.log.note(
            self.op_use("link_k", operator, omega, None)
                .with_approximation("screening", format!("{label} threshold {thresh:e} (LinK)")),
        );
        let stats = pyo3::types::PyDict::new(py);
        stats.set_item("quartets", quartets)?;
        Ok((PyArray2::from_owned_array(py, k), stats))
    }
    /// MO-basis ERIs (pq|rs) = Σ C1_μp C2_νq C3_λr C4_σs (μν|λσ), shape
    /// (k1, k2, k3, k4), chemists' notation.
    ///
    /// Two algorithms, picked by peak memory (f64 words, K = k3·k4):
    ///
    /// * in-core: the 8-fold dense AO tensor (each unique quartet computed
    ///   once), then four GEMMs. Peak max(nao⁴ + nao³·k3, 2·nao³·k3,
    ///   nao³·k3 + nao²·K, nao²·K + k1·nao·K, k1·nao·K + k1·k2·K).
    /// * integral-direct: never holds nao⁴; each unique quartet is computed
    ///   twice. Peak max(P·K + nao²·K, nao²·K + k1·nao·K, k1·nao·K +
    ///   k1·k2·K), P = Σ_{s1≥s2} n1·n2 ≈ nao²/2.
    ///
    /// In-core runs when its peak is at most 32 MiB or strictly below the
    /// direct one. Above `max_gb` GiB for the chosen path it raises
    /// `ValueError`.
    /// Put the smaller orbital sets in `c3`/`c4`.
    #[pyo3(signature = (c1, c2, c3, c4, operator="coulomb", omega=None, max_gb=DEFAULT_ERI_MAX_GB))]
    #[allow(clippy::too_many_arguments)]
    fn ao2mo<'py>(
        &self,
        py: Python<'py>,
        c1: PyReadonlyArray2<'py, f64>,
        c2: PyReadonlyArray2<'py, f64>,
        c3: PyReadonlyArray2<'py, f64>,
        c4: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        max_gb: f64,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let op = parse_operator(operator, omega)?;
        let n = self.prep.nbasis();
        let c = [
            checked_coeffs(c1, n, "c1")?,
            checked_coeffs(c2, n, "c2")?,
            checked_coeffs(c3, n, "c3")?,
            checked_coeffs(c4, n, "c4")?,
        ];
        let k = [c[0].ncols(), c[1].ncols(), c[2].ncols(), c[3].ncols()];
        let (path, words) = ao2mo_plan(n, k, bra_pair_rows(&self.prep));
        let gb = words as f64 * 8.0 / f64::from(1u32 << 30);
        if gb > max_gb {
            return Err(crate::errors::input_err(format!(
                "ao2mo needs {gb:.2} GiB > max_gb={max_gb} (peak of its {path:?} path); use \
                 df_mo(), or raise max_gb"
            )));
        }
        let prep = &self.prep;
        let out = py
            .allow_threads(|| ao2mo_transform(op, prep, path, [&c[0], &c[1], &c[2], &c[3]]))
            .map_err(make_err)?;
        self.log.note(self.op_use("ao2mo", operator, omega, None));
        Ok(PyArray4::from_owned_array(py, out))
    }
    /// Fitted 3-index MO tensor B^P_pq = Σ_Q (V^-1/2)_PQ (Q|μν) C1_μp C2_νq,
    /// shape (naux, k1, k2), so that (pq|rs) ≈ Σ_P B^P_pq B^P_rs. V is the
    /// (P|Q) metric under the same operator (RI-MP2's `metric_inverse_sqrt`:
    /// Cholesky, or a regularized eigh for erf).
    ///
    /// `aux_range=(p0, p1)` returns only rows `[p0, p1)` of that tensor,
    /// shape (p1 - p0, k1, k2), equal to `df_mo(...)[p0:p1]`. The fit mixes
    /// every auxiliary function, so the raw (Q|pq) still runs over all Q (in
    /// blocks, never held whole): per call the memory is the metric factor
    /// (naux^2) plus the band, not (naux, k1, k2). This is what a rank of an
    /// MPI job asks for (`ferric.parallel.world().aux_band(naux)`).
    #[pyo3(signature = (aux, c1, c2, operator="coulomb", omega=None, aux_range=None))]
    fn df_mo<'py>(
        slf: &Bound<'py, Self>,
        aux: &PyBasisSet,
        c1: PyReadonlyArray2<'py, f64>,
        c2: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        aux_range: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let this = slf.get();
        let dfbs = this.aux_prep(aux)?;
        let u = this.op_use("df_mo", operator, omega, Some(aux));
        this.df_mo_with(slf.py(), (c1, c2), (operator, omega), dfbs, aux_range, u)
    }
    /// `df_mo(aux, c1, c2)` fitted with only the auxiliary functions on the
    /// atoms `aux_atoms` (ascending, distinct), metric included: a local
    /// fitting domain. The first axis is those functions, in the full set's
    /// order; `c1`, `c2` still span every AO. The domain fit is a Coulomb
    /// projection of the full one, so a Gram matrix built from it is bounded
    /// by the full fit's.
    #[pyo3(signature = (aux, c1, c2, aux_atoms, operator="coulomb", omega=None))]
    fn df_mo_domain<'py>(
        slf: &Bound<'py, Self>,
        aux: &PyBasisSet,
        c1: PyReadonlyArray2<'py, f64>,
        c2: PyReadonlyArray2<'py, f64>,
        aux_atoms: Vec<usize>,
        operator: &str,
        omega: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let this = slf.get();
        let dfbs = this.aux_prep_on(aux, &aux_atoms)?;
        let u = this
            .op_use("df_mo_domain", operator, omega, Some(aux))
            .with_approximation(
                "fitting_domain",
                format!(
                    "aux on {} of {} atoms",
                    aux_atoms.len(),
                    this.mol.atoms.len()
                ),
            );
        this.df_mo_with(slf.py(), (c1, c2), (operator, omega), dfbs, None, u)
    }
    /// `df_mo(aux, c1, c2)` streamed in batches of the first MO index:
    /// returns a `DfMoBatches` iterator yielding `(i0, i1, B)` with
    /// B = `df_mo(aux, c1, c2)[:, i0:i1, :]`, shape (naux, i1 - i0, k2),
    /// `max_gb` bounds the batch and raw aux block sizes: the full
    /// (naux, k1, k2) and AO (P|μν) tensors are never held unless they fit.
    ///
    /// Two paths, planned by peak memory (f64 words; A = naux, n = nao,
    /// b = batch rows, a = raw aux rows per block, T = A·b·k2,
    /// C = n·(k1 + k2) for the iterator's copies of C1 and C2, M = 2 for
    /// coulomb/erfc and 4 for erf's regularized-eigh metric factor):
    ///
    /// * half-transformed: (P|μq) = Σ_ν (P|μν) C2_νq built once (by aux
    ///   blocks) and kept; each batch is two GEMMs. Peak
    ///   max(M·A² + C, A² + C + A·n·k2 + T + max(a·n², 2·T)).
    /// * recompute: each batch recomputes the raw (P|μν) blocks. Peak
    ///   max(M·A² + C, A² + C + 2·T + max(a·n², T)).
    ///
    /// One T is the previous batch, still held by the caller's loop.
    ///
    /// Half-transformed runs whenever it fits; `batch_size` (default: the
    /// largest that fits) is clamped to k1 and must fit with one raw aux
    /// row. `max_gb` defaults to 2 GiB, like `eri()`/`ao2mo()`; when the
    /// batch (one row if unset) does not fit it raises `ValueError`, before
    /// C1 and C2 are copied.
    /// The iterator's `path` says which path runs.
    #[pyo3(signature = (aux, c1, c2, *, batch_size=None, max_gb=None, operator="coulomb", omega=None, aux_range=None))]
    #[allow(clippy::too_many_arguments)]
    fn df_mo_batches(
        slf: &Bound<'_, Self>,
        aux: &PyBasisSet,
        c1: PyReadonlyArray2<'_, f64>,
        c2: PyReadonlyArray2<'_, f64>,
        batch_size: Option<usize>,
        max_gb: Option<f64>,
        operator: &str,
        omega: Option<f64>,
        aux_range: Option<(usize, usize)>,
    ) -> PyResult<PyDfMoBatches> {
        let opts = df_batches::DfMoBatchesOptions {
            batch_size,
            max_gb,
            operator,
            omega,
            aux_range,
        };
        df_batches::df_mo_batches(slf, aux, c1, c2, opts)
    }
    /// Nuclear-repulsion gradient dV_nn/dR, shape (natoms, 3), Hartree/Bohr.
    fn grad_nuclear_repulsion<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let g = py
            .allow_threads(|| self.nuclear_gradient())
            .map_err(make_err)?;
        self.note("grad_nuclear_repulsion");
        Ok(PyArray2::from_owned_array(py, g))
    }
    /// Σ D_μν ∂h_μν/∂R at fixed D, shape (natoms, 3): kinetic, nuclear
    /// attraction (basis-centre and operator derivatives) and V_ECP. `D` is
    /// the TOTAL density. The overlap (Pulay) term is `grad_overlap(W)`.
    fn grad_hcore<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = checked_density(density, self.prep.nbasis())?;
        let g = py
            .allow_threads(|| -> Result<Array2<f64>, FerricError> {
                let zero = Array2::<f64>::zeros(d.dim());
                let (mol, prep) = (&self.mol, &self.prep);
                let mut g = ferric_scf::gradient::oneelectron_gradient(mol, prep, &d, &zero, None)?;
                g -= &self.nuclear_gradient()?;
                g += &ferric_scf::gradient::ecp_gradient(mol, prep, &d)?;
                Ok(g)
            })
            .map_err(make_err)?;
        self.note("grad_hcore");
        Ok(PyArray2::from_owned_array(py, g))
    }
    /// Σ W_μν ∂S_μν/∂R, shape (natoms, 3), for any (n, n) `W`, used as given
    /// (no symmetrization, no sign). For an SCF, W is the energy-weighted
    /// density and the term enters the gradient with a minus sign.
    fn grad_overlap<'py>(
        &self,
        py: Python<'py>,
        w: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let w = checked_square(w, self.prep.nbasis(), "W")?;
        let prep = &self.prep;
        let g = py
            .allow_threads(|| ferric_scf::gradient::overlap_deriv_contract(prep, &w))
            .map_err(make_err)?;
        self.note("grad_overlap");
        Ok(PyArray2::from_owned_array(py, g))
    }
    /// Two-electron integral-derivative terms at fixed D, each (natoms, 3):
    /// `(gJ, gK)` with gJ = ∂/∂R ½Tr[D J(D)] and gK = ∂/∂R ½Tr[D K(D)].
    ///
    /// Closed-shell HF: gJ - 0.5 gK (D total). UHF: gJ(D_a + D_b) - gK(D_a)
    /// - gK(D_b). `D` may be any symmetric matrix, so a bilinear term
    /// follows by polarization, E(D1, D2) = [E(D1 + D2) - E(D1 - D2)] / 4
    /// (response / Z-vector densities are indefinite).
    ///
    /// `aux` differentiates the fits `df_jk(aux, operator, omega)` builds
    /// instead (the energy of an SCF with `df_j_aux=df_k_aux=aux`): the
    /// 3-index integrals, the auxiliary-basis centres and the metric (RI-J:
    /// Cholesky inverse; RI-K: the metric (pseudo-)inverse DfK fits, its
    /// Cholesky L^-1 or truncated V^-1/2, see ferric_scf::df_gradient).
    #[pyo3(signature = (density, operator="coulomb", omega=None, aux=None, memory_budget_gb=None))]
    fn grad_jk<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let op = parse_operator(operator, omega)?;
        let d = checked_density(density, self.prep.nbasis())?;
        let prep = &self.prep;
        let (gj, gk) = match aux {
            None => py.allow_threads(|| -> Result<_, FerricError> {
                let bounds = SchwarzBounds::compute(op, prep)?;
                let gj = ferric_scf::gradient::twoelectron_j_gradient(prep, op, &bounds, &d)?;
                // twoelectron_gradient = gJ - ½gK (Γ = ½DD - ¼DD exchange).
                let g2 = ferric_scf::gradient::twoelectron_gradient(prep, op, &bounds, &d)?;
                let gk = 2.0 * (&gj - &g2);
                Ok((gj, gk))
            }),
            Some(aux) => {
                let budget = ferric_scf::rhf::resolve_three_index_budget(
                    super::budget_bytes_from_gb(memory_budget_gb).unwrap_or(0),
                );
                let dfbs = self.aux_prep(aux)?;
                let natoms = self.mol.atoms.len();
                py.allow_threads(|| -> Result<_, FerricError> {
                    use ferric_scf::df_gradient::{df_jk_gradient, df_k_gradient_any};
                    let gj = df_jk_gradient(natoms, prep, &dfbs, op, Some(&d), &[], budget)?;
                    let gk = df_k_gradient_any(natoms, prep, &dfbs, op, &d, budget)?;
                    Ok((gj, gk))
                })
            }
        }
        .map_err(make_err)?;
        self.log.note(self.op_use("grad_jk", operator, omega, aux));
        Ok((
            PyArray2::from_owned_array(py, gj),
            PyArray2::from_owned_array(py, gk),
        ))
    }
    /// Nuclear-repulsion Hessian ∂²V_nn/∂x∂y, shape (3N, 3N), Hartree/Bohr²,
    /// index `3·atom + xyz` (as every `hess_*` / `*_deriv` block).
    fn hess_nuclear_repulsion<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let h = ferric_scf::hessian::hess_nuclear_repulsion(&self.mol);
        self.note("hess_nuclear_repulsion");
        PyArray2::from_owned_array(py, h)
    }
    /// Σ D_μν ∂²h_μν/∂x∂y at fixed D, (3N, 3N): kinetic, nuclear attraction
    /// and V_ECP. `D` is the TOTAL density.
    fn hess_hcore<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = checked_density(density, self.prep.nbasis())?;
        let (mol, prep) = (&self.mol, &self.prep);
        let h = py
            .allow_threads(|| ferric_scf::hessian::blocks::hess_hcore(mol, prep, &d))
            .map_err(make_err)?;
        self.note("hess_hcore");
        Ok(PyArray2::from_owned_array(py, h))
    }
    /// Σ W_μν ∂²S_μν/∂x∂y, (3N, 3N), for any (n, n) `W`, used as given (no
    /// sign: an SCF Hessian subtracts it at the energy-weighted density).
    fn hess_overlap<'py>(
        &self,
        py: Python<'py>,
        w: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let w = checked_square(w, self.prep.nbasis(), "W")?;
        let (natoms, prep) = (self.mol.atoms.len(), &self.prep);
        let h = py
            .allow_threads(|| ferric_scf::hessian::blocks::hess_overlap(prep, natoms, &w))
            .map_err(make_err)?;
        self.note("hess_overlap");
        Ok(PyArray2::from_owned_array(py, h))
    }
    /// `(hJ, hK)`, each (3N, 3N): the second integral derivatives of
    /// ½Tr[D J(D)] and ½Tr[D K(D)] at fixed D, the Hessian twins of
    /// `grad_jk` (closed-shell HF: hJ - 0.5 hK; UHF: hJ(D_a + D_b) - hK(D_a)
    /// - hK(D_b)). `D` may be any symmetric matrix.
    ///
    /// `aux` differentiates the fits `df_jk(aux, operator, omega)` builds
    /// instead (the Hessian of an SCF with `df_j_aux=df_k_aux=aux`, as
    /// `grad_jk(aux=)`): 3-index integrals, aux centres and metric.
    #[pyo3(signature = (density, operator="coulomb", omega=None, aux=None, memory_budget_gb=None))]
    fn hess_jk<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let op = parse_operator(operator, omega)?;
        let d = checked_density(density, self.prep.nbasis())?;
        let (natoms, prep) = (self.mol.atoms.len(), &self.prep);
        let (hj, hk) = match aux {
            None => py
                .allow_threads(|| -> Result<_, FerricError> {
                    let bounds = SchwarzBounds::compute(op, prep)?;
                    ferric_scf::hessian::blocks::hess_jk(prep, op, &bounds, natoms, &d)
                })
                .map_err(make_err)?,
            Some(aux) => {
                let t = self.df_hessian(py, &d, op, aux, memory_budget_gb)?;
                (t.hj, t.hk)
            }
        };
        self.log.note(self.op_use("hess_jk", operator, omega, aux));
        Ok((
            PyArray2::from_owned_array(py, hj),
            PyArray2::from_owned_array(py, hk),
        ))
    }
    /// ∂h/∂x for every nuclear coordinate, shape (3N, n, n): kinetic,
    /// nuclear attraction (including the nuclear-centre derivative) and
    /// V_ECP. With `overlap_deriv` and `jk_deriv`, the first-order Fock
    /// matrix of a CPHF right-hand side.
    fn hcore_deriv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let (mol, prep) = (&self.mol, &self.prep);
        let m = py
            .allow_threads(|| ferric_scf::hessian::blocks::hcore_deriv(mol, prep))
            .map_err(make_err)?;
        self.note("hcore_deriv");
        Ok(PyArray3::from_owned_array(py, stack(m, prep.nbasis())))
    }
    /// ∂S/∂x for every nuclear coordinate, shape (3N, n, n).
    fn overlap_deriv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let (natoms, prep) = (self.mol.atoms.len(), &self.prep);
        let m = py
            .allow_threads(|| ferric_scf::hessian::blocks::overlap_deriv(prep, natoms))
            .map_err(make_err)?;
        self.note("overlap_deriv");
        Ok(PyArray3::from_owned_array(py, stack(m, prep.nbasis())))
    }
    /// `(Jx, Kx)`, each (3N, n, n): `Jx[x] = Σ ∂(μν|λσ)/∂x D_λσ` and
    /// `Kx[x] = Σ ∂(μλ|νσ)/∂x D_λσ`, the integral-derivative part of the
    /// first-order Fock matrix at fixed D (closed-shell HF: Jx - 0.5 Kx).
    /// `aux`: the derivatives of the `df_jk(aux)` fits' J_DF[D] / K_DF[D]
    /// (it runs the RI Hessian code, skeleton included, so it costs about
    /// as much as `hess_jk(aux=)`).
    #[pyo3(signature = (density, operator="coulomb", omega=None, aux=None, memory_budget_gb=None))]
    fn jk_deriv<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
        operator: &str,
        omega: Option<f64>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let op = parse_operator(operator, omega)?;
        let d = checked_density(density, self.prep.nbasis())?;
        let (natoms, prep) = (self.mol.atoms.len(), &self.prep);
        let (j, k) = match aux {
            None => py
                .allow_threads(|| -> Result<_, FerricError> {
                    let bounds = SchwarzBounds::compute(op, prep)?;
                    ferric_scf::hessian::blocks::jk_deriv(prep, op, &bounds, natoms, &d)
                })
                .map_err(make_err)?,
            Some(aux) => {
                let t = self.df_hessian(py, &d, op, aux, memory_budget_gb)?;
                (t.jx, t.kx)
            }
        };
        self.log.note(self.op_use("jk_deriv", operator, omega, aux));
        let n = prep.nbasis();
        Ok((
            PyArray3::from_owned_array(py, stack(j, n)),
            PyArray3::from_owned_array(py, stack(k, n)),
        ))
    }
    /// The exchange-correlation functional `functional` on the grid
    /// `run_dft` uses (same `grid_radial` / `grid_angular` / `grid_prune` /
    /// `grid_weight_cut` / `grid_partition` kwargs and defaults), built once and reused per
    /// density.
    #[pyo3(signature = (
        functional, grid_radial=None, grid_angular=None, grid_prune=None, grid_weight_cut=None,
        grid_partition=None,
    ))]
    fn xc_functional(
        &self,
        functional: &str,
        grid_radial: Option<usize>,
        grid_angular: Option<usize>,
        grid_prune: Option<&str>,
        grid_weight_cut: Option<f64>,
        grid_partition: Option<&str>,
    ) -> PyResult<PyXcFunctional> {
        use ferric_dft::xc_trait::XcContribution;
        let main = super::resolve_dft_grid_with_cut(
            grid_radial,
            grid_angular,
            grid_prune,
            grid_weight_cut,
            grid_partition,
        )?
        .unwrap_or_else(ferric_dft::grid::AtomicGridConfig::production);
        let grids = ferric_scf::ks_gradient::KsGradGrids {
            main,
            nlc: ferric_dft::grid::AtomicGridConfig::default_nlc(),
        };
        let (mol, bs) = (&self.mol, &self.bs);
        // `py` comes from with_gil (the GIL is already held here), which keeps
        // this method at seven arguments.
        let build = || ferric_dft::ks::KsXc::new(mol, bs, functional, &grids.main, &grids.nlc);
        let closed = Python::with_gil(|py| py.allow_threads(build))
            .map_err(|e| crate::errors::input_err(format!("functional '{functional}': {e}")))?;
        let k = closed.k_mix();
        let x = PyXcFunctional {
            name: functional.to_string(),
            mol: self.mol.clone(),
            bs: self.bs.clone(),
            prep: PreparedBasis::new(&self.mol, &self.bs).map_err(make_err)?,
            grids,
            closed,
            open: None,
            exchange_mix: (k.sr, k.lr, k.omega),
        };
        self.log.note(self.xc_use("xc_functional", Some(&x), None));
        Ok(x)
    }
    /// The two-electron (+ XC) potential for a symmetric TOTAL density:
    /// `(E, V)` with `V = J - 0.5 * K` (Hartree-Fock, `xc=None`) or
    /// `V = J - 0.5 * (c_sr K_erfc + c_lr K_erf) + V_xc` (an `XcFunctional`
    /// of this molecule), and `E = 0.5 Tr[D (J - 0.5 mix K)] (+ E_xc)`, so
    /// the Fock matrix is `hcore() + V` and the electronic energy
    /// `Tr[D hcore()] + E` (PySCF's `get_veff`).
    ///
    /// `aux` fits J and K as an SCF with `df_j_aux=df_k_aux=aux` does
    /// (range-separated exchange under erfc and erf); `None` is exact. The
    /// J/K builders are kept per (exchange mix, aux).
    #[pyo3(signature = (density, xc=None, aux=None, memory_budget_gb=None))]
    fn veff<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
        xc: Option<PyRef<'py, PyXcFunctional>>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        if let Some(x) = &xc {
            self.same_system(x)?;
        }
        let d = checked_density(density, self.prep.nbasis())?;
        let mix = xc.as_ref().map_or((1.0, 1.0, 0.0), |x| x.exchange_mix);
        let map = self.veff_map(py, mix, aux, memory_budget_gb)?;
        let half = 0.5 * &d;
        let [g, _] = py
            .allow_threads(|| map.fock([&half, &half], true))
            .map_err(make_err)?;
        let mut e = 0.5 * (&d * &g).sum();
        let mut v = g;
        if let Some(x) = &xc {
            let x: &PyXcFunctional = x;
            let (e_xc, v_xc) = py.allow_threads(|| x.xc_closed(&d));
            e += e_xc;
            v += &v_xc;
        }
        self.log.note(self.xc_use("veff", xc.as_deref(), aux));
        Ok((e, PyArray2::from_owned_array(py, v)))
    }
    /// Spin-polarized `veff`: `(E, V_a, V_b)` with
    /// `V_s = J(D_a + D_b) - mix K(D_s) (+ V_xc,s)` and
    /// `E = 0.5 Σ_s Tr[D_s (J - mix K(D_s))] (+ E_xc)`.
    #[pyo3(signature = (d_a, d_b, xc=None, aux=None, memory_budget_gb=None))]
    fn veff_polarized<'py>(
        &self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
        xc: Option<PyRefMut<'py, PyXcFunctional>>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let mut xc = xc;
        if let Some(x) = &xc {
            self.same_system(x)?;
        }
        let n = self.prep.nbasis();
        let (da, db) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        let mix = xc.as_ref().map_or((1.0, 1.0, 0.0), |x| x.exchange_mix);
        let map = self.veff_map(py, mix, aux, memory_budget_gb)?;
        let [mut va, mut vb] = py
            .allow_threads(|| map.fock([&da, &db], false))
            .map_err(make_err)?;
        let mut e = 0.5 * ((&da * &va).sum() + (&db * &vb).sum());
        if let Some(x) = xc.as_mut() {
            let (e_xc, xa, xb) = x.xc_open(&da, &db)?;
            e += e_xc;
            va += &xa;
            vb += &xb;
        }
        self.log
            .note(self.xc_use("veff_polarized", xc.as_deref(), aux));
        Ok((
            e,
            PyArray2::from_owned_array(py, va),
            PyArray2::from_owned_array(py, vb),
        ))
    }
    /// Closed-shell CPHF (`xc=None`) or CPKS (`xc` an `XcFunctional` of
    /// this molecule) for converged MOs `mo_coeff` (nao, nmo) with energies
    /// `mo_energy` and `nocc` doubly occupied orbitals. The XC kernel is
    /// built once at `D = 2 C_occ C_occᵀ`. See `Cphf`.
    #[pyo3(signature = (mo_coeff, mo_energy, nocc, xc=None, aux=None, memory_budget_gb=None))]
    #[allow(clippy::too_many_arguments)]
    fn cphf(
        &self,
        py: Python<'_>,
        mo_coeff: PyReadonlyArray2<'_, f64>,
        mo_energy: Vec<f64>,
        nocc: usize,
        xc: Option<PyRef<'_, PyXcFunctional>>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<PyCphf> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let c = checked_coeffs(mo_coeff, self.prep.nbasis(), "mo_coeff")?;
        let frame = SpinFrame::new(&c, &mo_energy, nocc, "cphf")?;
        let spec = xc.as_ref().map(|x| x.spec());
        let half = frame.c_occ.dot(&frame.c_occ.t());
        let (mol, bs) = (&self.mol, &self.bs);
        let used = self.xc_use("cphf", xc.as_deref(), aux);
        let aux = response_aux(aux, memory_budget_gb);
        let fock = py
            .allow_threads(|| {
                FockResponse::new(mol, bs, spec.as_ref(), (&half, &half), aux_ref(&aux), true)
            })
            .map_err(make_err)?;
        self.log.note(used);
        Ok(PyCphf {
            resp: Response {
                fock,
                frames: vec![frame],
            },
        })
    }
    /// Open-shell UCPHF/UCPKS for converged per-spin MOs; see `Ucphf`.
    #[pyo3(signature = (
        mo_coeff_a, mo_coeff_b, mo_energy_a, mo_energy_b, nocc_a, nocc_b,
        xc=None, aux=None, memory_budget_gb=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn ucphf(
        &self,
        py: Python<'_>,
        mo_coeff_a: PyReadonlyArray2<'_, f64>,
        mo_coeff_b: PyReadonlyArray2<'_, f64>,
        mo_energy_a: Vec<f64>,
        mo_energy_b: Vec<f64>,
        nocc_a: usize,
        nocc_b: usize,
        xc: Option<PyRef<'_, PyXcFunctional>>,
        aux: Option<&PyBasisSet>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<PyUcphf> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let n = self.prep.nbasis();
        let ca = checked_coeffs(mo_coeff_a, n, "mo_coeff_a")?;
        let cb = checked_coeffs(mo_coeff_b, n, "mo_coeff_b")?;
        let fa = SpinFrame::new(&ca, &mo_energy_a, nocc_a, "ucphf alpha")?;
        let fb = SpinFrame::new(&cb, &mo_energy_b, nocc_b, "ucphf beta")?;
        let spec = xc.as_ref().map(|x| x.spec());
        let (da, db) = (fa.c_occ.dot(&fa.c_occ.t()), fb.c_occ.dot(&fb.c_occ.t()));
        let (mol, bs) = (&self.mol, &self.bs);
        let used = self.xc_use("ucphf", xc.as_deref(), aux);
        let aux = response_aux(aux, memory_budget_gb);
        let fock = py
            .allow_threads(|| {
                FockResponse::new(mol, bs, spec.as_ref(), (&da, &db), aux_ref(&aux), true)
            })
            .map_err(make_err)?;
        self.log.note(used);
        Ok(PyUcphf {
            resp: Response {
                fock,
                frames: vec![fa, fb],
            },
        })
    }
    /// Direct Split-RI-J Coulomb builder against `aux` (J only, no K): the
    /// builder `run_rhf` switches to when the stored RI-J tensor would not
    /// fit in memory. It stores no 3-index tensor and recomputes the
    /// integrals in contracted form on every build, so memory stays at the
    /// (naux, naux) metric factor plus shell-pair data. Shell pairs and aux
    /// shells below `integral_thresh` are skipped (`<= 0` keeps all). Plain
    /// Coulomb operator only.
    #[pyo3(signature = (aux, integral_thresh=1e-12))]
    fn split_ri_j(
        &self,
        py: Python<'_>,
        aux: &PyBasisSet,
        integral_thresh: f64,
    ) -> PyResult<PySplitRiJ> {
        let op = Operator::coulomb();
        let dfbs = self.aux_prep(aux)?;
        let obs = &self.prep;
        let b = py
            .allow_threads(|| ferric_scf::split_rij::SplitRiJ::new(op, obs, &dfbs, integral_thresh))
            .map_err(make_err)?;
        self.log.note(
            self.op_use("split_ri_j", "coulomb", None, Some(aux))
                .with_approximation("screening", format!("integral_thresh {integral_thresh:e}")),
        );
        Ok(PySplitRiJ {
            inner: b,
            nao: obs.nbasis(),
            naux: dfbs.nbasis(),
        })
    }
    /// Long-range electrostatics on a uniform grid: a `GridLrCoulomb` whose
    /// `build(D)` gives `(M, E)` for the erf(omega r)/r part of the whole
    /// neutral charge (electrons and nuclei). `M = J^LR[D] + V_ne^LR` is
    /// dE/dD and `E` includes `E_nn^LR`. Each AO pair product, smoothed by a
    /// Gaussian, is collocated analytically on a grid of spacing `h` (bohr)
    /// reaching `margin` bohr beyond the nuclei; the residual kernel is one
    /// isolated FFT convolution. Three separate errors: reducing `h` reduces
    /// the discretization error only (it falls like exp(-c/h^2); h ~
    /// 0.3/omega is accurate to ~1e-4 uEh per atom with the defaults);
    /// `margin` controls the truncation of the density at the grid's edge and
    /// `eps` the screening of primitive pairs (collocated where their smoothed
    /// value exceeds `eps`). As h -> 0 the result converges to the
    /// margin-truncated, eps-screened value, not to the exact one. No pair
    /// data is stored: memory is a few copies of the grid. Set-up and every
    /// build are admitted against `memory_budget_gb` (default: the
    /// FERRIC_MEM_BUDGET_GB / auto-detected budget) and the process memory
    /// pool before allocating; a refusal raises `MemoryBudgetError`. Each
    /// build charges the stored grids to its own call's pool, but between
    /// builds they are not charged to other calls, as with the `df_jk` and
    /// `split_ri_j` objects.
    #[pyo3(signature = (omega, h, margin=10.0, eps=1e-11, memory_budget_gb=None))]
    fn grid_lr_coulomb(
        &self,
        py: Python<'_>,
        omega: f64,
        h: f64,
        margin: f64,
        eps: f64,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<PyGridLrCoulomb> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let budget = super::budget_bytes_from_gb(memory_budget_gb);
        let prep = &self.prep;
        let inner = py
            .allow_threads(|| {
                ferric_scf::grid_lr::GridLrCoulomb::new(prep, omega, h, margin, eps, budget)
            })
            .map_err(|e| match e {
                FerricError::MemoryExhausted(_) => make_err(e),
                other => crate::errors::input_err(other),
            })?;
        self.log.note(
            self.op_use("grid_lr_coulomb", "erf", Some(omega), None)
                .with_approximation(
                    "grid",
                    format!("h {h} bohr, margin {margin} bohr, eps {eps:e}"),
                ),
        );
        Ok(PyGridLrCoulomb {
            inner,
            memory_budget_gb,
        })
    }
    /// Density-fitted J/K builders against the auxiliary basis `aux`: the
    /// RI-J and RI-K fitters `run_rhf(df_j_aux=, df_k_aux=)` uses, built
    /// once (one raw (P|μν) pass shared by both) and reused on every call.
    ///
    /// `memory_budget_gb` bounds the resident 3-index tensors like
    /// `run_rhf`'s kwarg (default: auto-detected); above it they spill.
    #[pyo3(signature = (aux, operator="coulomb", omega=None, memory_budget_gb=None))]
    fn df_jk(
        &self,
        py: Python<'_>,
        aux: &PyBasisSet,
        operator: &str,
        omega: Option<f64>,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<PyDfJk> {
        let _pool = crate::memory_scope::enter(memory_budget_gb);
        let op = parse_operator(operator, omega)?;
        let budget = ferric_scf::rhf::resolve_three_index_budget(
            super::budget_bytes_from_gb(memory_budget_gb).unwrap_or(0),
        );
        let dfbs = self.aux_prep(aux)?;
        let obs = &self.prep;
        let (j, k) = py
            .allow_threads(|| -> Result<_, FerricError> {
                let mut raw = ThreeIndexSource::build(op, obs, &dfbs, budget)?;
                let k = DfK::from_full_raw(&mut raw, obs, &dfbs, op, budget, None)?;
                // RI-J needs a Cholesky of the metric, which the erf metric of
                // a Coulomb-fitting basis does not admit (DfK regularizes
                // instead): keep K usable and report J's failure on use.
                // f64: these building blocks are contracted by the f64
                // gradient blocks and compared against f64 references.
                let j = DfJ::from_source(raw, op, &dfbs, budget, None, RiJPrecision::F64)
                    .map_err(|e| e.to_string());
                Ok((j, k))
            })
            .map_err(make_err)?;
        self.log
            .note(self.op_use("df_jk", operator, omega, Some(aux)));
        Ok(PyDfJk {
            j,
            k,
            nao: obs.nbasis(),
            naux: dfbs.nbasis(),
        })
    }
    /// pVp `W = Σ_a ⟨∂_a μ|V|∂_a ν⟩` over the nuclei (nao × nao),
    /// ECP-effective charges as `nuclear()`: PySCF's `int1e_pnucp`, the
    /// small-component potential `W / (4c²)` of spin-free X2C and DKH.
    fn pvp<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let prep = &self.prep;
        let w = py
            .allow_threads(|| ferric_integrals::pvp::pvp_nuclear(prep))
            .map_err(make_err)?;
        self.note("pvp");
        Ok(PyArray2::from_owned_array(py, w))
    }
    /// Spin-free X2C-1e core Hamiltonian (nao × nao), replacing `T + V`:
    /// built in the uncontracted basis and contracted back, as PySCF
    /// `sfx2c1e` (`approx='1e'`, `xuncontract=True`). `c` is the speed of
    /// light in atomic units, default PySCF's 137.03599967994. Raises
    /// `ValueError` for a basis with an ECP atom or a non-positive `c`.
    #[pyo3(signature = (c=None))]
    fn hcore_x2c<'py>(
        &self,
        py: Python<'py>,
        c: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let c = c.unwrap_or(ferric_scf::x2c::LIGHT_SPEED);
        let (mol, bs) = (&self.mol, &self.bs);
        let h = py
            .allow_threads(|| ferric_scf::x2c::x2c1e_hcore(mol, bs, c))
            .map_err(|e| match e {
                FerricError::Basis(_) | FerricError::General(_) => crate::errors::input_err(e),
                other => make_err(other),
            })?;
        self.log.note(
            BlockUse::new("hcore_x2c")
                .with_approximation("x2c", format!("spin-free X2C-1e, c = {c} (hcore_x2c)")),
        );
        Ok(PyArray2::from_owned_array(py, h))
    }
    /// The provenance record of this object as a dict: the build, the
    /// orbital basis with each element's data source, object-level
    /// approximations (`ecp`), and every distinct block configuration called
    /// so far (`uses`: block, operator, aux basis, XC functional and grid,
    /// block approximations, call count). Compose records into a
    /// certificate with `ferric.certificate_from_blocks`.
    fn provenance(&self, py: Python<'_>) -> PyResult<PyObject> {
        provenance::json_to_py(py, &self.log.snapshot().to_json().to_string())
    }
    fn __repr__(&self) -> String {
        format!(
            "AoIntegrals(basis={:?}, natoms={}, nao={})",
            self.bs.name,
            self.mol.atoms.len(),
            self.prep.nbasis()
        )
    }
}

/// RI-J and RI-K for one orbital/auxiliary basis pair, from
/// `AoIntegrals.df_jk(aux)`.
///
/// `J ≈ Σ_PQ (μν|P) V⁻¹_PQ (Q|λσ) D_λσ` and the matching K, with V the
/// (P|Q) metric under the same operator; pass the TOTAL density, so the
/// closed-shell Fock matrix is `hcore() + J - 0.5 * K`, as for `jk()`.
#[pyclass]
#[pyo3(name = "DfJk")]
struct PyDfJk {
    /// `Err` (the Cholesky failure) when the metric admits no RI-J.
    j: Result<DfJ<'static>, String>,
    k: DfK<'static>,
    nao: usize,
    naux: usize,
}

impl PyDfJk {
    fn build_j(&mut self, d: &Array2<f64>) -> PyResult<Array2<f64>> {
        let dfj = self.j.as_mut().map_err(|e| {
            crate::make_err(format!(
                "RI-J is unavailable for this operator/aux basis ({e}); k() still works"
            ))
        })?;
        let mut j = Array2::<f64>::zeros((self.nao, self.nao));
        dfj.build(d, &mut j).map_err(make_err)?;
        Ok(j)
    }
    fn build_k(&mut self, d: &Array2<f64>) -> PyResult<Array2<f64>> {
        let mut k = Array2::<f64>::zeros((self.nao, self.nao));
        self.k.update_density(d);
        self.k.build(d, &mut k).map_err(make_err)?;
        Ok(k)
    }
    /// J of every density under `hermi`: RI-J of the symmetric part (zero
    /// for hermi=2, without a fit), the density itself for hermi=1.
    fn build_js(&mut self, ds: &[Array2<f64>], hermi: Hermi) -> PyResult<Vec<Array2<f64>>> {
        ds.iter()
            .map(|d| match hermi {
                Hermi::Symmetric => self.build_j(d),
                Hermi::General => self.build_j(&sym_part(d)),
                Hermi::Antisymmetric => {
                    // Still refuse where RI-J is unavailable, as for hermi=1.
                    self.j.as_ref().map_err(|e| {
                        crate::make_err(format!(
                            "RI-J is unavailable for this operator/aux basis ({e}); k() still \
                             works"
                        ))
                    })?;
                    Ok(Array2::<f64>::zeros((self.nao, self.nao)))
                }
            })
            .collect()
    }
    /// K of every density: `Σ_P B_P D B_Pᵀ` is the general K for any `D`
    /// (`blocks/jk_general.rs`); hermi=2 returns the antisymmetric part.
    fn build_ks(&mut self, ds: &[Array2<f64>], hermi: Hermi) -> PyResult<Vec<Array2<f64>>> {
        ds.iter()
            .map(|d| {
                let k = self.build_k(d)?;
                Ok(match hermi {
                    Hermi::Antisymmetric => 0.5 * (&k - &k.t()),
                    _ => k,
                })
            })
            .collect()
    }
}

#[pymethods]
impl PyDfJk {
    /// Number of auxiliary functions.
    #[getter]
    fn naux(&self) -> usize {
        self.naux
    }
    /// Fitted Coulomb matrix J of an AO density (`hermi` and stacks as in
    /// `jk`).
    #[pyo3(signature = (density, *, hermi=1))]
    fn j<'py>(
        &mut self,
        py: Python<'py>,
        density: PyReadonlyArrayDyn<'py, f64>,
        hermi: i64,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let hermi = Hermi::parse(hermi)?;
        let ds = checked_densities(density, self.nao, hermi)?;
        let js = self.build_js(&ds.mats, hermi)?;
        Ok(shaped(py, js, self.nao, ds.stacked))
    }
    /// Fitted exchange matrix K of an AO density (`hermi` and stacks as in
    /// `jk`).
    #[pyo3(signature = (density, *, hermi=1))]
    fn k<'py>(
        &mut self,
        py: Python<'py>,
        density: PyReadonlyArrayDyn<'py, f64>,
        hermi: i64,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let hermi = Hermi::parse(hermi)?;
        let ds = checked_densities(density, self.nao, hermi)?;
        let ks = self.build_ks(&ds.mats, hermi)?;
        Ok(shaped(py, ks, self.nao, ds.stacked))
    }
    /// Fitted exchange `K = Σ_P (B_P C)(B_P C)ᵀ` of the density `D = C Cᵀ`,
    /// from the coefficients `c_occ` (nao, m) rather than from `D`: the
    /// occupied path the SCF uses, about `m/nao` of the density path's cost
    /// (two `naux·nao²·m` stages against two `naux·nao³`). Agrees with
    /// `k(c_occ @ c_occ.T)` to the DF-K reassociation floor, not bitwise.
    /// No occupation factor is applied: for a closed-shell total density
    /// `D = 2 C Cᵀ` pass `sqrt(2) * C` (or double the result).
    fn k_occ<'py>(
        &mut self,
        py: Python<'py>,
        c_occ: numpy::PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        // Row-major copy whatever the caller's layout: the occupied path reads
        // C as a standard-layout matrix, and `to_owned` keeps a Fortran order.
        let c = c_occ.as_array().as_standard_layout().into_owned();
        if c.nrows() != self.nao {
            return Err(crate::errors::input_err(format!(
                "c_occ has {} rows; this DfJk has nao = {}",
                c.nrows(),
                self.nao
            )));
        }
        if c.iter().any(|x| !x.is_finite()) {
            return Err(crate::errors::input_err("c_occ has a non-finite entry"));
        }
        let mut k = Array2::<f64>::zeros((self.nao, self.nao));
        self.k.build_from_occ(&c, &mut k).map_err(make_err)?;
        Ok(numpy::PyArray2::from_owned_array(py, k))
    }
    /// `(J, K)` of an AO density. `hermi` as `AoIntegrals.jk`: 1 (default)
    /// symmetric, checked; 0 any real density (RI-J of `(D + Dᵀ)/2`, RI-K
    /// `Σ_P B_P D B_Pᵀ`, which is exact for any D); 2 antisymmetric, checked
    /// (J = 0). `density` may be `(nao, nao)` or `(k, nao, nao)`; a stack is
    /// a loop over its densities (one 3-index pass each).
    #[pyo3(signature = (density, *, hermi=1))]
    fn jk<'py>(
        &mut self,
        py: Python<'py>,
        density: PyReadonlyArrayDyn<'py, f64>,
        hermi: i64,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
        let hermi = Hermi::parse(hermi)?;
        let ds = checked_densities(density, self.nao, hermi)?;
        let js = self.build_js(&ds.mats, hermi)?;
        let ks = self.build_ks(&ds.mats, hermi)?;
        Ok((
            shaped(py, js, self.nao, ds.stacked),
            shaped(py, ks, self.nao, ds.stacked),
        ))
    }
    fn __repr__(&self) -> String {
        format!("DfJk(nao={}, naux={})", self.nao, self.naux)
    }
}

/// Split-RI-J Coulomb builder from `AoIntegrals.split_ri_j(aux)`: fitted J
/// of a TOTAL density, with no stored 3-index tensor.
#[pyclass]
#[pyo3(name = "SplitRiJ")]
struct PySplitRiJ {
    inner: ferric_scf::split_rij::SplitRiJ,
    nao: usize,
    naux: usize,
}

#[pymethods]
impl PySplitRiJ {
    /// Number of auxiliary functions.
    #[getter]
    fn naux(&self) -> usize {
        self.naux
    }
    /// Bytes the builder holds (metric factor and shell-pair data).
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }
    /// Fitted Coulomb matrix J of a symmetric AO density, (nao, nao) or a
    /// (k, nao, nao) stack.
    fn j<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArrayDyn<'py, f64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let ds = checked_densities(density, self.nao, Hermi::Symmetric)?;
        let b = &self.inner;
        let nao = self.nao;
        let js = py
            .allow_threads(|| -> Result<Vec<Array2<f64>>, FerricError> {
                ds.mats
                    .iter()
                    .map(|d| {
                        let c = b.solve_metric(&b.fit_rhs(d)?)?;
                        let mut j = Array2::<f64>::zeros((nao, nao));
                        b.coulomb_from_coefficients(&c, &mut j)?;
                        Ok(j)
                    })
                    .collect()
            })
            .map_err(make_err)?;
        Ok(shaped(py, js, self.nao, ds.stacked))
    }
    fn __repr__(&self) -> String {
        format!("SplitRiJ(nao={}, naux={})", self.nao, self.naux)
    }
}

/// One exchange-correlation functional on one molecule's grid, from
/// `AoIntegrals.xc_functional(name)`. `eval`/`eval_polarized` give the
/// semilocal (+ VV10) E_xc and V_xc the SCF adds; `grad`/`grad_polarized`
/// the matching XC gradient at fixed density (grid response included).
/// Exact exchange is NOT included anywhere here: `exchange_mix` says how
/// much to add (see its doc).
#[pyclass]
#[pyo3(name = "XcFunctional")]
struct PyXcFunctional {
    name: String,
    mol: Molecule,
    bs: BasisSet,
    prep: PreparedBasis,
    grids: ferric_scf::ks_gradient::KsGradGrids,
    closed: ferric_dft::ks::KsXc,
    /// Built on the first spin-polarized call.
    open: Option<ferric_dft::ks::KsXcUks>,
    exchange_mix: (f64, f64, f64),
}

impl PyXcFunctional {
    fn spec(&self) -> XcSpec {
        XcSpec {
            name: self.name.clone(),
            grid: self.grids.main.clone(),
            nlc: self.grids.nlc.clone(),
            mix: self.exchange_mix,
        }
    }
    /// `(E_xc, V_xc)` at a checked total density, full f64 (fresh ladder).
    fn xc_closed(&self, d: &Array2<f64>) -> (f64, Array2<f64>) {
        use ferric_dft::xc_trait::XcContribution;
        self.closed.start_scf();
        let mut v = Array2::<f64>::zeros(d.dim());
        let e = self.closed.add_xc(d, &mut v);
        (e, v)
    }
    /// `(E_xc, V_a, V_b)` at checked per-spin densities.
    fn xc_open(
        &mut self,
        d_a: &Array2<f64>,
        d_b: &Array2<f64>,
    ) -> PyResult<(f64, Array2<f64>, Array2<f64>)> {
        use ferric_dft::xc_trait::UksXcContribution;
        let xc = self.open()?;
        xc.start_scf();
        let (mut v_a, mut v_b) = (Array2::zeros(d_a.dim()), Array2::zeros(d_b.dim()));
        let e = xc.add_xc_uks(d_a, d_b, &mut v_a, &mut v_b);
        Ok((e, v_a, v_b))
    }
    /// What `hess` / `vxc_deriv` and their polarized twins read, after the
    /// analytic KS Hessian's refusals (a ValueError, before any grid work).
    fn hessian_inputs(
        &self,
    ) -> PyResult<(
        &Molecule,
        &PreparedBasis,
        &str,
        &ferric_dft::grid::AtomicGridConfig,
    )> {
        let cfg = &self.grids.main;
        ferric_scf::hessian::xc_blocks::check(&self.mol, &self.bs, &self.name, cfg)
            .map_err(crate::errors::input_err)?;
        Ok((&self.mol, &self.prep, &self.name, cfg))
    }
    fn open(&mut self) -> PyResult<&ferric_dft::ks::KsXcUks> {
        if self.open.is_none() {
            let g = &self.grids;
            let uks =
                ferric_dft::ks::KsXcUks::new(&self.mol, &self.bs, &self.name, &g.main, &g.nlc)
                    .map_err(|e| make_err(FerricError::from(e)))?;
            self.open = Some(uks);
        }
        Ok(self.open.as_ref().expect("built above"))
    }
}

#[pymethods]
impl PyXcFunctional {
    /// The functional name as given.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }
    /// Exact-exchange admixture `(c_sr, c_lr, omega)`. The closed-shell
    /// Fock matrix is `h + J - 0.5 * (c_sr * K_erfc + c_lr * K_erf) + V_xc`
    /// with K under erfc(omega)/erf(omega) (`jk(D, "erfc", omega=...)`); for
    /// omega == 0 that is `h + J - 0.5 * c_sr * K + V_xc` (c_sr == c_lr).
    /// Per spin: `h + J - (c_sr K_erfc[D_s] + c_lr K_erf[D_s]) + V_s`.
    #[getter]
    fn exchange_mix(&self) -> (f64, f64, f64) {
        self.exchange_mix
    }
    /// `(E_xc, V_xc)` for a symmetric TOTAL density (VV10 included).
    fn eval<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let d = checked_density(density, self.prep.nbasis())?;
        let (e, v) = py.allow_threads(|| self.xc_closed(&d));
        Ok((e, PyArray2::from_owned_array(py, v)))
    }
    /// `(E_xc, V_a, V_b)` for symmetric per-spin densities.
    fn eval_polarized<'py>(
        &mut self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let n = self.prep.nbasis();
        let (d_a, d_b) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        self.open()?;
        let (e, v_a, v_b) = py.allow_threads(|| self.xc_open(&d_a, &d_b))?;
        Ok((
            e,
            PyArray2::from_owned_array(py, v_a),
            PyArray2::from_owned_array(py, v_b),
        ))
    }
    /// ∂²E_xc/∂x∂y at fixed total density, (3N, 3N), index `3·atom + xyz`:
    /// the XC skeleton of `run_frequencies(hessian="analytic-moving-grid")`,
    /// grid response included (points ride their atom, Becke weights
    /// differentiated), so it is the derivative of `grad`. Closed-shell
    /// LDA / GGA, pure or global hybrid, on any grid (pruned or flat);
    /// anything the analytic KS Hessian refuses (ECPs included) raises
    /// ValueError.
    fn hess<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = checked_density(density, self.prep.nbasis())?;
        let (mol, prep, name, cfg) = self.hessian_inputs()?;
        let h = py
            .allow_threads(|| ferric_scf::hessian::xc_blocks::hess_xc(mol, prep, name, cfg, &d))
            .map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, h))
    }
    /// ∂V_xc/∂x at fixed total density, (3N, n, n): the XC part of the
    /// first-order KS matrix (CPKS right-hand side), on the same moving grid
    /// as `hess`, so it is the derivative of `eval`'s V_xc. Same limits.
    fn vxc_deriv<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let n = self.prep.nbasis();
        let d = checked_density(density, n)?;
        let (mol, prep, name, cfg) = self.hessian_inputs()?;
        let v = py
            .allow_threads(|| ferric_scf::hessian::xc_blocks::vxc_deriv(mol, prep, name, cfg, &d))
            .map_err(make_err)?;
        Ok(PyArray3::from_owned_array(py, stack(v, n)))
    }
    /// ∂²E_xc/∂x∂y at fixed spin densities, (3N, 3N): the XC skeleton of the
    /// analytic UKS Hessian on the moving grid, the derivative of
    /// `grad_polarized`. `hess_polarized(D/2, D/2)` equals `hess(D)`. Same
    /// limits as `hess`.
    fn hess_polarized<'py>(
        &self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.prep.nbasis();
        let (d_a, d_b) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        let (mol, prep, name, cfg) = self.hessian_inputs()?;
        let h = py
            .allow_threads(|| {
                ferric_scf::hessian::xc_blocks::hess_xc_polarized(
                    mol,
                    prep,
                    name,
                    cfg,
                    [&d_a, &d_b],
                )
            })
            .map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, h))
    }
    /// `(dV_a/dx, dV_b/dx)` at fixed spin densities, each (3N, n, n): the XC
    /// part of the first-order UKS matrices, the derivatives of
    /// `eval_polarized`'s V_a and V_b. At `(D/2, D/2)` each equals
    /// `vxc_deriv(D)`. Same limits as `hess`.
    fn vxc_deriv_polarized<'py>(
        &self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
        let n = self.prep.nbasis();
        let (d_a, d_b) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        let (mol, prep, name, cfg) = self.hessian_inputs()?;
        let [va, vb] = py
            .allow_threads(|| {
                ferric_scf::hessian::xc_blocks::vxc_deriv_polarized(
                    mol,
                    prep,
                    name,
                    cfg,
                    [&d_a, &d_b],
                )
            })
            .map_err(make_err)?;
        Ok((
            PyArray3::from_owned_array(py, stack(va, n)),
            PyArray3::from_owned_array(py, stack(vb, n)),
        ))
    }
    /// XC gradient at fixed total density, (natoms, 3): semilocal with grid
    /// response, plus VV10 (the `run_dft(with_gradient=True)` XC term).
    fn grad<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = checked_density(density, self.prep.nbasis())?;
        let g = py
            .allow_threads(|| {
                ferric_scf::ks_gradient::xc_gradient_closed(
                    &self.mol,
                    &self.prep,
                    &self.bs,
                    &self.name,
                    &d,
                    &self.grids,
                )
            })
            .map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, g))
    }
    /// XC gradient at fixed per-spin densities, (natoms, 3).
    fn grad_polarized<'py>(
        &self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.prep.nbasis();
        let (d_a, d_b) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        let g = py
            .allow_threads(|| {
                ferric_scf::ks_gradient::xc_gradient_open(
                    &self.mol,
                    &self.prep,
                    &self.bs,
                    &self.name,
                    (&d_a, &d_b),
                    &self.grids,
                )
            })
            .map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, g))
    }
    /// Closed-shell kernel response V1 = d/dt V_xc(D + t D1) at t = 0, for
    /// symmetric `density` (total) and `d1`. LDA / GGA / hybrid / RSH-GGA
    /// and tau-only meta-GGA (SCAN, r2SCAN, TPSS); with VV10 the derivative
    /// of the V_nl the SCF assembles (NLC grid; total density only).
    /// Builds the kernel at `density` on each call (`cphf` caches it).
    fn response<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray2<'py, f64>,
        d1: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.prep.nbasis();
        let (d, d1) = (checked_density(density, n)?, checked_density(d1, n)?);
        let spec = self.spec();
        let (h, h1) = (0.5 * &d, 0.5 * &d1);
        let [v, _] = py
            .allow_threads(|| -> Result<_, FerricError> {
                let k = spec.kernel(&self.mol, &self.prep, (&h, &h))?;
                Ok(apply_kernel(&k, (&h1, &h1)))
            })
            .map_err(make_err)?;
        Ok(PyArray2::from_owned_array(py, v))
    }
    /// Spin-polarized kernel response `(V1_a, V1_b)` at `(d_a, d_b)` along
    /// `(d1_a, d1_b)`; same functional limits as `response`.
    fn response_polarized<'py>(
        &self,
        py: Python<'py>,
        d_a: PyReadonlyArray2<'py, f64>,
        d_b: PyReadonlyArray2<'py, f64>,
        d1_a: PyReadonlyArray2<'py, f64>,
        d1_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let n = self.prep.nbasis();
        let (d_a, d_b) = (checked_density(d_a, n)?, checked_density(d_b, n)?);
        let (d1_a, d1_b) = (checked_density(d1_a, n)?, checked_density(d1_b, n)?);
        let spec = self.spec();
        let [va, vb] = py
            .allow_threads(|| -> Result<_, FerricError> {
                let k = spec.kernel(&self.mol, &self.prep, (&d_a, &d_b))?;
                Ok(apply_kernel(&k, (&d1_a, &d1_b)))
            })
            .map_err(make_err)?;
        Ok((
            PyArray2::from_owned_array(py, va),
            PyArray2::from_owned_array(py, vb),
        ))
    }
    fn __repr__(&self) -> String {
        format!("XcFunctional({:?}, nao={})", self.name, self.prep.nbasis())
    }
}

/// What a response object needs from an `XcFunctional`: the name, its grid
/// and the exact-exchange mix `(c_sr, c_lr, omega)`.
#[derive(Clone)]
struct XcSpec {
    name: String,
    grid: ferric_dft::grid::AtomicGridConfig,
    /// The VV10 grid (used only by a functional with VV10).
    nlc: ferric_dft::grid::AtomicGridConfig,
    mix: (f64, f64, f64),
}

/// The f_xc kernel of one functional: the semilocal store, plus the VV10
/// nonlocal response on the NLC grid when the functional carries VV10.
struct XcKernel {
    semilocal: ferric_scf::rohf::FxcKernelStore,
    vv10: Option<ferric_dft::vv10::Vv10Response>,
}

impl XcSpec {
    /// The f_xc kernel at `(d_a, d_b)`. LDA / GGA / hybrid / RSH-GGA, the
    /// τ-only meta-GGAs (SCAN, r2SCAN, TPSS), and VV10 (the derivative of
    /// the V_nl the SCF assembles, on its NLC grid).
    fn kernel(
        &self,
        mol: &Molecule,
        prep: &PreparedBasis,
        (d_a, d_b): (&Array2<f64>, &Array2<f64>),
    ) -> Result<XcKernel, FerricError> {
        let def = ferric_dft::libxc::xc_def_from_name(&self.name)
            .map_err(|e| FerricError::General(format!("libxc: {e:?}")))?;
        let semilocal = ferric_scf::rohf::FxcKernelStore::build(
            mol, prep, &self.grid, &self.name, None, d_a, d_b,
        )?;
        let vv10 = def
            .vv10
            .map(|params| {
                let d = d_a + d_b;
                ferric_dft::vv10::Vv10Response::new(mol, prep.basis_set(), params, &self.nlc, &d)
            })
            .transpose()?;
        Ok(XcKernel { semilocal, vv10 })
    }
}

fn apply_kernel(k: &XcKernel, (d1_a, d1_b): (&Array2<f64>, &Array2<f64>)) -> [Array2<f64>; 2] {
    let (mut va, mut vb) = (k.semilocal.response())(d1_a, d1_b);
    if let Some(nl) = &k.vv10 {
        let v1 = nl.apply(&(d1_a + d1_b));
        va += &v1;
        vb += &v1;
    }
    [va, vb]
}

/// The exchange operator of one K build in the response.
#[derive(Clone, Copy)]
enum KOp {
    Coulomb,
    Erfc,
    Erf,
}

/// Density-fitted response J/K against one auxiliary basis: RI-J, plus
/// RI-K under each operator the exchange mix needs. The response densities
/// are indefinite; the fitters take them on their density path as they are
/// (as the analytic Hessian's CPHF does).
struct DfResponse {
    j: std::sync::Mutex<DfJ<'static>>,
    /// `[Coulomb]` (global hybrid / HF), `[erfc, erf]` (range-separated), or
    /// empty (no exact exchange).
    k: Vec<std::sync::Mutex<DfK<'static>>>,
}

impl DfResponse {
    fn new(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        mix: (f64, f64, f64),
        budget: usize,
    ) -> Result<Self, FerricError> {
        let coulomb = Operator::coulomb();
        let mut raw = ThreeIndexSource::build(coulomb, obs, dfbs, budget)?;
        let mut k = Vec::new();
        if mix.2 > 0.0 {
            for op in [Operator::erfc(mix.2), Operator::erf(mix.2)] {
                k.push(std::sync::Mutex::new(DfK::new(op, obs, dfbs, budget)?));
            }
        } else if mix.0 != 0.0 {
            k.push(std::sync::Mutex::new(DfK::from_full_raw(
                &mut raw, obs, dfbs, coulomb, budget, None,
            )?));
        }
        let j = std::sync::Mutex::new(DfJ::from_source(
            raw,
            coulomb,
            dfbs,
            budget,
            None,
            RiJPrecision::F64,
        )?);
        Ok(DfResponse { j, k })
    }

    fn coulomb(&self, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::zeros(d.dim());
        let mut j = self.j.lock().unwrap_or_else(|e| e.into_inner());
        j.build(d, &mut out)?;
        Ok(out)
    }

    fn exchange(&self, op: KOp, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let idx = match op {
            KOp::Coulomb | KOp::Erfc => 0,
            KOp::Erf => 1,
        };
        let mut out = Array2::zeros(d.dim());
        let mut k = self.k[idx].lock().unwrap_or_else(|e| e.into_inner());
        k.update_density(d);
        k.build(d, &mut out)?;
        Ok(out)
    }
}

/// The linear Fock response per spin to symmetric `(D1_a, D1_b)`:
/// `F1_s = J(D1_a + D1_b) - [c_sr K_erfc(D1_s) + c_lr K_erf(D1_s)] + V1xc_s`
/// (omega = 0: `c_sr K(D1_s)`; Hartree-Fock: c_sr = 1, no kernel). Exact
/// four-centre J/K, or RI-J/RI-K with `df`.
struct FockResponse {
    prep: PreparedBasis,
    coulomb: SchwarzBounds,
    /// `(erfc, erf)` bounds of a range-separated functional.
    rsh: Option<(SchwarzBounds, SchwarzBounds)>,
    mix: (f64, f64, f64),
    kernel: Option<XcKernel>,
    df: Option<DfResponse>,
}

impl FockResponse {
    /// `aux` (with its resolved budget) selects RI-J/RI-K; `with_kernel`
    /// adds the f_xc kernel at `(d_a, d_b)` (the response), without it this
    /// is the plain J / exchange-mix K map (`XcFunctional.veff`).
    fn new(
        mol: &Molecule,
        bs: &BasisSet,
        xc: Option<&XcSpec>,
        (d_a, d_b): (&Array2<f64>, &Array2<f64>),
        aux: Option<(&BasisSet, usize)>,
        with_kernel: bool,
    ) -> Result<Self, FerricError> {
        let prep = PreparedBasis::new(mol, bs)?;
        let coulomb = SchwarzBounds::compute(Operator::coulomb(), &prep)?;
        // Hartree-Fock (no functional): full exact exchange, no kernel.
        let mix = xc.map_or((1.0, 1.0, 0.0), |x| x.mix);
        let rsh = if mix.2 > 0.0 {
            Some((
                SchwarzBounds::compute(Operator::erfc(mix.2), &prep)?,
                SchwarzBounds::compute(Operator::erf(mix.2), &prep)?,
            ))
        } else {
            None
        };
        let kernel = match xc {
            Some(x) if with_kernel => Some(x.kernel(mol, &prep, (d_a, d_b))?),
            _ => None,
        };
        let df = match aux {
            Some((aux_bs, budget)) => {
                let dfbs = PreparedBasis::new(mol, aux_bs)?;
                Some(DfResponse::new(&prep, &dfbs, mix, budget)?)
            }
            None => None,
        };
        Ok(FockResponse {
            prep,
            coulomb,
            rsh,
            mix,
            kernel,
            df,
        })
    }

    /// J and K of a response density, homogeneous in `d`
    /// (`build_jk_with_pool_homogeneous`): the [`RESPONSE_SCREEN`] quartet
    /// screen sees `d` normalized to `max|d| ∈ (½, 1]`, so the map stays
    /// linear as the CG trial vectors shrink with the residual. The plain
    /// `build_jk` screen is absolute: on a `1e-13` density it drops a
    /// different quartet set than on a unit one, and (A + B) p stops being a
    /// linear map of p.
    fn jk(&self, bounds: &SchwarzBounds, d: &Array2<f64>) -> Result<[Array2<f64>; 2], FerricError> {
        let n = self.prep.nbasis();
        let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        let pool = eri_pool(bounds, &self.prep)?;
        ferric_scf::rhf::build_jk_with_pool_homogeneous(
            &ParallelContext::default(),
            &self.prep,
            bounds,
            RESPONSE_SCREEN,
            d,
            &mut j,
            &mut k,
            &pool,
            ferric_scf::reduce::default_band_bytes(),
        )?;
        Ok([j, k])
    }

    fn coulomb(&self, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        match &self.df {
            Some(df) => df.coulomb(d),
            None => Ok(self.jk(&self.coulomb, d)?[0].clone()),
        }
    }

    fn k_of(&self, op: KOp, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        if let Some(df) = &self.df {
            return df.exchange(op, d);
        }
        let bounds = match (op, &self.rsh) {
            (KOp::Coulomb, _) => &self.coulomb,
            (KOp::Erfc, Some((sr, _))) => sr,
            (KOp::Erf, Some((_, lr))) => lr,
            (_, None) => unreachable!("erf/erfc exchange only for a range-separated mix"),
        };
        let [_, k] = self.jk(bounds, d)?;
        Ok(k)
    }

    /// `c_sr K_erfc(D) + c_lr K_erf(D)`, or `c_sr K(D)` at omega = 0.
    fn exchange(&self, d: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let (c_sr, c_lr, _) = self.mix;
        Ok(match &self.rsh {
            Some(_) => c_sr * &self.k_of(KOp::Erfc, d)? + c_lr * &self.k_of(KOp::Erf, d)?,
            None if c_sr != 0.0 => c_sr * &self.k_of(KOp::Coulomb, d)?,
            None => Array2::zeros(d.dim()),
        })
    }

    /// `[F1_a, F1_b]`; `same_spin` (closed shell, D1_a == D1_b) builds the
    /// exchange and the kernel once.
    fn fock(
        &self,
        d1: [&Array2<f64>; 2],
        same_spin: bool,
    ) -> Result<[Array2<f64>; 2], FerricError> {
        let j = self.coulomb(&(d1[0] + d1[1]))?;
        let ka = self.exchange(d1[0])?;
        let kb = if same_spin {
            ka.clone()
        } else {
            self.exchange(d1[1])?
        };
        let mut f = [&j - &ka, &j - &kb];
        if let Some(k) = &self.kernel {
            let [va, vb] = apply_kernel(k, (d1[0], d1[1]));
            f[0] += &va;
            f[1] += &vb;
        }
        Ok(f)
    }
}

/// One spin's MO frame: occupied and virtual coefficients and the
/// `(nvir, nocc)` denominators `e_a - e_i`.
struct SpinFrame {
    c_occ: Array2<f64>,
    c_vir: Array2<f64>,
    denom: Array2<f64>,
}

impl SpinFrame {
    fn new(c: &Array2<f64>, e: &[f64], nocc: usize, what: &str) -> PyResult<Self> {
        let given = c.ncols();
        // A lindep-padded zero column is not a virtual orbital.
        let nmo = ferric_core::orbitals::retained_mo_count(c)
            .map_err(|e| crate::errors::input_err(format!("{what}: {e}")))?;
        if e.len() != given || nocc == 0 || nocc >= nmo {
            return Err(crate::errors::input_err(format!(
                "{what}: need mo_energy of length {given} (got {}) and 0 < nocc < {nmo} (got {nocc})",
                e.len()
            )));
        }
        let denom = Array2::from_shape_fn((nmo - nocc, nocc), |(a, i)| e[nocc + a] - e[i]);
        if denom.iter().any(|&x| !(x > 0.0)) {
            return Err(crate::errors::input_err(format!(
                "{what}: e_a - e_i must be positive for every virtual/occupied pair (not an \
                 aufbau reference, or orbital energies out of order)"
            )));
        }
        Ok(SpinFrame {
            c_occ: c.slice(ndarray::s![.., ..nocc]).to_owned(),
            c_vir: c.slice(ndarray::s![.., nocc..nmo]).to_owned(),
            denom,
        })
    }
    /// `C_v U C_oᵀ + C_o Uᵀ C_vᵀ`.
    fn density(&self, u: &Array2<f64>) -> Array2<f64> {
        let x = self.c_vir.dot(u).dot(&self.c_occ.t());
        &x + &x.t()
    }
    fn vo(&self, f: &Array2<f64>) -> Array2<f64> {
        self.c_vir.t().dot(f).dot(&self.c_occ)
    }
}

/// Quartet screen of the response J/K ([`FockResponse::jk`]), on the
/// density normalized to `max|d| ∈ (½, 1]`. The screen depends on the trial
/// density, so (A + B) is symmetric only to what it drops: at `1e-12` the
/// elements that symmetry makes zero came out about 1e-12 one way and 1e-15
/// the other (water cc-pVDZ), and CG on that operator stalled at a true
/// residual of 4.6e-13 to 6.3e-12 depending on which quartets the SCF's
/// round-off (thread count) put on either side of the screen; 1.1e-10 to
/// 2.1e-10 in cc-pVTZ. At `1e-14` the floor is 1.1e-13 to 1.5e-13 (cc-pVDZ)
/// and 7.7e-13 to 2.4e-12 (cc-pVTZ) on 1, 2 and 4 threads, and the solve
/// costs the same on water and 11% more on an 8-water chain (192 basis
/// functions, 4 threads). MEASURED 2026-12-19.
const RESPONSE_SCREEN: f64 = 1e-14;

/// The orbital-Hessian (A + B) action and its preconditioned-CG solve for
/// one or two spin frames. Closed shell: one frame, occupation 2.
struct Response {
    fock: FockResponse,
    frames: Vec<SpinFrame>,
}

impl Response {
    fn closed(&self) -> bool {
        self.frames.len() == 1
    }
    /// Per-spin AO response densities of rotations `u` (closed: the TOTAL
    /// `2 (C_v U C_oᵀ + h.c.)`).
    fn densities(&self, u: &[Array2<f64>]) -> Vec<Array2<f64>> {
        let occ = if self.closed() { 2.0 } else { 1.0 };
        self.frames
            .iter()
            .zip(u)
            .map(|(f, x)| occ * &f.density(x))
            .collect()
    }
    fn apply(&self, u: &[Array2<f64>]) -> Result<Vec<Array2<f64>>, FerricError> {
        let d1 = self.densities(u);
        let f1 = if self.closed() {
            let h = 0.5 * &d1[0];
            let [fa, _] = self.fock.fock([&h, &h], true)?;
            vec![fa]
        } else {
            self.fock.fock([&d1[0], &d1[1]], false)?.to_vec()
        };
        Ok(self
            .frames
            .iter()
            .zip(u)
            .zip(&f1)
            .map(|((fr, x), f)| &fr.denom * x + fr.vo(f))
            .collect())
    }
    /// Preconditioned conjugate gradient on (A + B) U = rhs from U = 0,
    /// stopping when max |residual| < tol. A curvature p.(A+B)p below minus
    /// its round-off bound means the reference is not a minimum (A + B not
    /// positive definite); one within the bound of zero means p is below
    /// what the matvec resolves, and the solve stops there.
    fn solve(
        &self,
        rhs: &[Array2<f64>],
        tol: f64,
        max_iter: usize,
    ) -> Result<(Vec<Array2<f64>>, usize, f64), FerricError> {
        let denom: Vec<&Array2<f64>> = self.frames.iter().map(|f| &f.denom).collect();
        // The residual and the iteration the curvature rule reports.
        let at = std::cell::Cell::new((0, 0.0));
        let mut verdict = Ok(());
        let outcome = pcg(
            &Blocks::new(),
            |p: &Vec<Array2<f64>>, ap: &mut Vec<Array2<f64>>| {
                *ap = self.apply(p)?;
                Ok(())
            },
            |r: &Vec<Array2<f64>>, z: &mut Vec<Array2<f64>>| divide_blocks(r, &denom, z),
            rhs.to_vec(),
            None,
            Rules {
                max_iter,
                stop: |r: &Vec<Array2<f64>>, it| {
                    let size = max_abs_blocks(r);
                    at.set((it + 1, size));
                    Residual {
                        size,
                        met: size < tol,
                    }
                },
                curvature: |p: &Vec<Array2<f64>>, ap: &Vec<Array2<f64>>, pap| {
                    let (it, resid) = at.get();
                    verdict = check_curvature(p, ap, pap, it, resid, tol);
                    verdict.is_ok()
                },
            },
        )?;
        verdict?;
        let s = match outcome {
            LinearOutcome::Converged(s) => s,
            LinearOutcome::Stopped(s, Halt::Breakdown { pap, .. }) => {
                return Err(FerricError::Convergence(format!(
                    "CPHF: non-finite curvature p.(A+B)p = {pap} at iteration {}",
                    s.products
                )));
            }
            LinearOutcome::Stopped(s, _) => {
                return Err(FerricError::Convergence(format!(
                    "CPHF did not converge in {max_iter} iterations (max |residual| {:.3e} > tol \
                     {tol:.1e})",
                    s.residual
                )));
            }
        };
        Ok((s.x, s.iterations, s.residual))
    }
}

/// `cphf`/`ucphf`'s `aux` kwarg with its resolved memory budget.
fn response_aux(
    aux: Option<&PyBasisSet>,
    memory_budget_gb: Option<f64>,
) -> Option<(BasisSet, usize)> {
    aux.map(|a| {
        let budget = ferric_scf::rhf::resolve_three_index_budget(
            super::budget_bytes_from_gb(memory_budget_gb).unwrap_or(0),
        );
        (a.inner.clone(), budget)
    })
}

fn aux_ref(aux: &Option<(BasisSet, usize)>) -> Option<(&BasisSet, usize)> {
    aux.as_ref().map(|(b, n)| (b, *n))
}

/// Check a list of rotations against the frames' `(nvir, nocc)` shapes.
fn checked_rotations(
    frames: &[SpinFrame],
    u: Vec<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Vec<Array2<f64>>> {
    if u.len() != frames.len() {
        return Err(crate::errors::input_err(format!(
            "expected {} rotation matrix(es), got {}",
            frames.len(),
            u.len()
        )));
    }
    frames
        .iter()
        .zip(u)
        .enumerate()
        .map(|(sp, (f, x))| {
            let x = x.as_array().to_owned();
            if x.dim() != f.denom.dim() {
                return Err(crate::errors::input_err(format!(
                    "rotation {sp} has shape {:?}, expected (nvir, nocc) = {:?}",
                    x.dim(),
                    f.denom.dim()
                )));
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Err(crate::errors::input_err("rotation contains NaN or inf"));
            }
            Ok(x)
        })
        .collect()
}

/// Closed-shell CPHF/CPKS for one SCF solution, from `AoIntegrals.cphf`.
///
/// Rotations `U` are `(nvir, nocc)` (virtual rows). `matvec(U)` is the
/// real orbital-Hessian action `(A + B) U = (e_a - e_i) U + C_vᵀ F1(D1) C_o`
/// with `D1 = density(U) = 2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)` and F1 the
/// linear Fock response (J - ½·exchange mix·K + f_xc). `solve(rhs)` returns
/// U with `(A + B) U = rhs`: for a one-electron perturbation h1 use
/// `rhs = -C_vᵀ h1 C_o`, then `D1 = density(U)`; for a Z-vector, the
/// Lagrangian. Exact four-centre J/K, or RI-J/RI-K with `cphf(aux=...)`.
#[pyclass(frozen)]
#[pyo3(name = "Cphf")]
struct PyCphf {
    resp: Response,
}

/// An engine pool for `bounds.op` at the process ERI precision, as `build_jk`
/// builds internally.
fn eri_pool(
    bounds: &SchwarzBounds,
    prep: &PreparedBasis,
) -> Result<ferric_scf::engine_pool::EnginePool, FerricError> {
    ferric_scf::engine_pool::EnginePool::new(
        bounds.op,
        prep,
        ferric_integrals::engine_pool::eri_precision(),
    )
}

/// Refuses a CG step whose curvature p.(A+B)p has no measured positive sign.
///
/// Bar: the forward error bound of the N-term dot product (Higham, Accuracy
/// and Stability of Numerical Algorithms, eq. 3.5),
/// |fl(p.Ap) - p.Ap| <= N u sum_k |p_k (Ap)_k|. The matvec's own error is
/// relative to |Ap| (the J/K build is homogeneous, see `FockResponse::jk`)
/// and smaller: A(sU)/s - A(U) is 1e-15 of |A U| on water/cc-pVDZ, against
/// N u = 2e-14 there (N = 95). Below minus the bar the reference is not a
/// minimum; within the bar of zero, p is below what the matvec resolves.
fn check_curvature(
    p: &[Array2<f64>],
    ap: &[Array2<f64>],
    pap: f64,
    it: usize,
    resid: f64,
    tol: f64,
) -> Result<(), FerricError> {
    let n_terms = p.iter().map(|x| x.len()).sum::<usize>() as f64;
    let pap_abs: f64 = p
        .iter()
        .zip(ap)
        .map(|(x, y)| (x * y).mapv(f64::abs).sum())
        .sum();
    let bar = n_terms * f64::EPSILON * pap_abs;
    if pap < -bar {
        return Err(FerricError::Convergence(format!(
            "CPHF: negative curvature p.(A+B)p = {pap:.3e} (round-off bound {bar:.1e}) \
             at iteration {it}; the reference is not a minimum of the orbital Hessian"
        )));
    }
    if pap <= bar {
        return Err(FerricError::Convergence(format!(
            "CPHF stalled at iteration {it}: p.(A+B)p = {pap:.3e} is within its \
             round-off bound {bar:.1e} of zero at max |residual| {resid:.3e} > tol \
             {tol:.1e}; tol is below the residual this matvec resolves"
        )));
    }
    Ok(())
}

/// `Cphf.solve` takes a positive, finite `tol`: at `tol = 0` the residual
/// underflows (2e-99 after 100 iterations on water) and the next step is 0/0.
fn check_tol(tol: f64) -> PyResult<()> {
    if tol.is_finite() && tol > 0.0 {
        return Ok(());
    }
    Err(crate::errors::input_err(format!(
        "solve: tol must be positive and finite, got {tol}"
    )))
}

/// Open-shell (UHF/UKS) twin of `Cphf`, from `AoIntegrals.ucphf`: rotations
/// are the pair `(U_a, U_b)`, `density` gives `D1_s = C_vs U_s C_osᵀ + h.c.`
/// (unit occupation) and `F1_s = J(D1_a + D1_b) - exchange mix·K(D1_s) +
/// f_xc_s`.
#[pyclass(frozen)]
#[pyo3(name = "Ucphf")]
struct PyUcphf {
    resp: Response,
}

/// Shared pymethod bodies of `Cphf` / `Ucphf`.
fn response_matvec<'py>(
    py: Python<'py>,
    resp: &Response,
    u: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let u = checked_rotations(&resp.frames, u)?;
    let out = py.allow_threads(|| resp.apply(&u)).map_err(make_err)?;
    Ok(out
        .into_iter()
        .map(|a| PyArray2::from_owned_array(py, a))
        .collect())
}

fn response_solve<'py>(
    py: Python<'py>,
    resp: &Response,
    rhs: Vec<PyReadonlyArray2<'py, f64>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    check_tol(tol)?;
    let rhs = checked_rotations(&resp.frames, rhs)?;
    let (x, _, _) = py
        .allow_threads(|| resp.solve(&rhs, tol, max_iter))
        .map_err(make_err)?;
    Ok(x.into_iter()
        .map(|a| PyArray2::from_owned_array(py, a))
        .collect())
}

fn response_densities<'py>(
    py: Python<'py>,
    resp: &Response,
    u: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let u = checked_rotations(&resp.frames, u)?;
    Ok(resp
        .densities(&u)
        .into_iter()
        .map(|a| PyArray2::from_owned_array(py, a))
        .collect())
}

#[pymethods]
impl PyCphf {
    /// `(A + B) U`, shape (nvir, nocc).
    fn matvec<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(response_matvec(py, &self.resp, vec![u])?.remove(0))
    }
    /// U with `(A + B) U = rhs` (preconditioned CG, max |residual| < tol).
    #[pyo3(signature = (rhs, tol=1e-9, max_iter=100))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray2<'py, f64>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(response_solve(py, &self.resp, vec![rhs], tol, max_iter)?.remove(0))
    }
    /// AO response density `2 (C_v U C_oᵀ + C_o Uᵀ C_vᵀ)` (total).
    fn density<'py>(
        &self,
        py: Python<'py>,
        u: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(response_densities(py, &self.resp, vec![u])?.remove(0))
    }
}

#[pymethods]
impl PyUcphf {
    /// `((A + B) U)_a, ((A + B) U)_b`.
    fn matvec<'py>(
        &self,
        py: Python<'py>,
        u_a: PyReadonlyArray2<'py, f64>,
        u_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let mut v = response_matvec(py, &self.resp, vec![u_a, u_b])?;
        let b = v.pop().expect("two spins");
        Ok((v.pop().expect("two spins"), b))
    }
    /// `(U_a, U_b)` with `(A + B) U = (rhs_a, rhs_b)`.
    #[pyo3(signature = (rhs_a, rhs_b, tol=1e-9, max_iter=100))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs_a: PyReadonlyArray2<'py, f64>,
        rhs_b: PyReadonlyArray2<'py, f64>,
        tol: f64,
        max_iter: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let mut v = response_solve(py, &self.resp, vec![rhs_a, rhs_b], tol, max_iter)?;
        let b = v.pop().expect("two spins");
        Ok((v.pop().expect("two spins"), b))
    }
    /// Per-spin AO response densities `C_vs U_s C_osᵀ + h.c.`.
    fn density<'py>(
        &self,
        py: Python<'py>,
        u_a: PyReadonlyArray2<'py, f64>,
        u_b: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let mut v = response_densities(py, &self.resp, vec![u_a, u_b])?;
        let b = v.pop().expect("two spins");
        Ok((v.pop().expect("two spins"), b))
    }
}

/// Largest `max |M - M^T|` that round-off can put into an `(n, n)` matrix
/// `M` that is symmetric in exact arithmetic: `4 n ε ‖M‖_F`.
///
/// Derivation. An element of a computed product `A B` with inner dimension
/// `n` carries an error of at most `γ_n (|A| |B|)_ij`, with
/// `γ_n = n u / (1 - n u) ≈ n ε / 2` (Higham, Accuracy and Stability of
/// Numerical Algorithms, 2nd ed., §3.5). `M_ij` and `M_ji` are summed in
/// different orders, so their difference is at most twice that,
/// `n ε (|A| |B|)_ij`. A chain of `m` products adds `m` such terms; the
/// factor 4 admits `m = 4`, which covers `μ S C Cᵀ S` (three GEMMs and a
/// scale). `(|A| |B|)_ij` is replaced by `‖M‖_F`, which assumes the product
/// has no cancellation larger than `‖M‖_F / max |M_ij|`. A hook that returns
/// `μ S C_B C_Bᵀ S` with `μ = 1e6` on water/cc-pVDZ (n = 24) differs from
/// its transpose by 2.3e-10, below this bound; an operator built with a
/// wrong formula (for example `μ S C Cᵀ`) differs at `O(‖M‖)` and stays
/// rejected.
pub(crate) fn roundoff_symmetry_tol(m: &Array2<f64>) -> f64 {
    let (scale, scaled_norm) = scaled_frobenius(m);
    4.0 * m.nrows() as f64 * f64::EPSILON * scale * scaled_norm
}

/// `(max |M_ij|, ‖M / max‖_F)`: the Frobenius norm as a scale and a factor in
/// `[1, n]`, so that `Σ x²` does not overflow for finite entries near
/// `1e200` or above. `(0, 0)` for a zero matrix.
fn scaled_frobenius(m: &Array2<f64>) -> (f64, f64) {
    let scale = m.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return (scale, 0.0);
    }
    let ss = m.iter().map(|x| (x / scale) * (x / scale)).sum::<f64>();
    (scale, ss.sqrt())
}

/// Whether an asymmetry `asym = max |M - Mᵀ|` is within
/// [`roundoff_symmetry_tol`]. Compared in units of `max |M_ij|`, so the
/// bound cannot overflow to `inf` and accept everything; a non-finite
/// `asym` (a difference of two finite entries that overflows) is rejected.
fn within_roundoff_symmetry(m: &Array2<f64>, asym: f64) -> bool {
    if !asym.is_finite() {
        return false;
    }
    let (scale, scaled_norm) = scaled_frobenius(m);
    if scale == 0.0 {
        return asym == 0.0;
    }
    asym / scale <= 4.0 * m.nrows() as f64 * f64::EPSILON * scaled_norm
}

/// `½ (M + Mᵀ)`, formed as `½ M + ½ Mᵀ` so that finite entries near
/// `f64::MAX` do not overflow in the sum. Bit-identical to `M` when `M` is
/// exactly symmetric: `x/2 + x/2 = x` is exact in binary floating point
/// (barring underflow of subnormals, where halving rounds).
pub(crate) fn symmetrized(m: &Array2<f64>) -> Array2<f64> {
    &(m * 0.5) + &(&m.t() * 0.5)
}

/// Largest `|tr(D S) - N|` that round-off leaves in the electron count of a
/// closed-shell density `D = 2 C Cᵀ` built from S-orthonormal orbitals:
/// `n² ε Σ_ij |D_ij S_ij|`.
///
/// Derivation. `tr(D S) = Σ_ij D_ij S_ij` is a sum of `n²` products; its
/// recursive-summation error is at most `γ_{n²} Σ |D_ij S_ij|`, with
/// `γ_{n²} ≈ n² ε / 2` (Higham §3.1). The factor 2 admits an error of the
/// same order from forming `D` itself. Any mixture of such densities (damping,
/// a converged SCF density) keeps the exact count, so a larger deviation
/// means `D` belongs to a different electron count or is not normalized.
fn electron_count_tol(d: &Array2<f64>, s: &Array2<f64>) -> f64 {
    let n = d.nrows() as f64;
    let abs_sum: f64 = d.iter().zip(s.iter()).map(|(x, y)| (x * y).abs()).sum();
    n * n * f64::EPSILON * abs_sum
}

/// A closed-shell starting density `dm0` (AO basis, total, `(nao, nao)`)
/// checked against the system the SCF will solve: finite, square of the
/// basis dimension, symmetric to round-off ([`roundoff_symmetry_tol`]) and
/// holding `nelec` electrons (`tr(D S)`, [`electron_count_tol`]). Returns
/// `½ (D + Dᵀ)`. `who` names the Python entry point in errors.
pub(crate) fn checked_dm0(
    dm0: Option<PyReadonlyArray2<'_, f64>>,
    prep: &PreparedBasis,
    nelec: f64,
    who: &str,
) -> PyResult<Option<Array2<f64>>> {
    let Some(dm0) = dm0 else {
        return Ok(None);
    };
    let s = oneelectron::overlap(prep);
    let what = format!("{who}: dm0");
    let d = checked_start_density(dm0, &s, nelec, &what)?;
    d.map_err(|(count, tol)| {
        crate::errors::input_err(format!(
            "{what} holds tr(D S) = {count:.12} electrons, the system has {nelec} \
             (|difference| above the round-off bound n^2 eps sum|D*S| = {tol:.3e}); \
             dm0 must be the total closed-shell density for this molecule, charge and basis"
        ))
    })
    .map(Some)
}

/// An open-shell starting density pair `dm0 = (D_alpha, D_beta)` checked as
/// [`checked_dm0`] checks a closed-shell one, per spin: each `D_s` finite,
/// `(nao, nao)`, symmetric to round-off and holding `n_s` electrons
/// (`|tr(D_s S) - n_s| <= n^2 eps sum|D_s*S|`). `dm0` must be a tuple or
/// list of two arrays. Returns the symmetrized pair.
pub(crate) fn checked_dm0_spin(
    dm0: Option<&Bound<'_, PyAny>>,
    prep: &PreparedBasis,
    n_spin: (usize, usize),
    who: &str,
) -> PyResult<Option<(Array2<f64>, Array2<f64>)>> {
    let Some(dm0) = dm0 else {
        return Ok(None);
    };
    let pair = || {
        crate::errors::input_err(format!(
            "{who}: dm0 must be a pair (D_alpha, D_beta) of (n, n) arrays; \
             for a closed-shell total density D pass (D / 2, D / 2)"
        ))
    };
    let is_pair = dm0.downcast::<pyo3::types::PyTuple>().is_ok()
        || dm0.downcast::<pyo3::types::PyList>().is_ok();
    if !is_pair || dm0.len()? != 2 {
        return Err(pair());
    }
    let s = oneelectron::overlap(prep);
    let mut out = Vec::with_capacity(2);
    for (i, (name, n_s)) in [("D_alpha", n_spin.0), ("D_beta", n_spin.1)]
        .into_iter()
        .enumerate()
    {
        let what = format!("{who}: dm0[{i}] ({name})");
        let d: PyReadonlyArray2<'_, f64> = dm0.get_item(i)?.extract().map_err(|_| pair())?;
        let d = checked_start_density(d, &s, n_s as f64, &what)?.map_err(|(count, tol)| {
            crate::errors::input_err(format!(
                "{what} holds tr(D S) = {count:.12} electrons, the system has {n_s} \
                 (|difference| above the round-off bound n^2 eps sum|D*S| = {tol:.3e}); \
                 dm0 must be (D_alpha, D_beta) for this molecule, charge, multiplicity and basis"
            ))
        })?;
        out.push(d);
    }
    let d_b = out.pop().expect("two spins");
    Ok(Some((out.pop().expect("two spins"), d_b)))
}

/// The checks shared by [`checked_dm0`] and [`checked_dm0_spin`] for one
/// starting density: shape, finiteness (of D, of `tr(D S)` and of its bound) and symmetry raise here (`what`
/// names it); an electron count `tr(D S)` off `n_electrons` by more than
/// [`electron_count_tol`] is returned as `Err((count, tol))` for the caller
/// to word. `Ok(D)` is `½ (D + Dᵀ)`.
#[allow(clippy::type_complexity)]
fn checked_start_density(
    d: PyReadonlyArray2<'_, f64>,
    s: &Array2<f64>,
    n_electrons: f64,
    what: &str,
) -> PyResult<Result<Array2<f64>, (f64, f64)>> {
    let d = checked_square(d, s.nrows(), what)?;
    let asym = asymmetry(&d, what)?;
    let tol = roundoff_symmetry_tol(&d);
    if !within_roundoff_symmetry(&d, asym) {
        return Err(crate::errors::input_err(format!(
            "{what} is not symmetric (max |D - D^T| = {asym:.3e}, above the round-off \
             bound 4 n eps ||D||_F = {tol:.3e})"
        )));
    }
    let d = symmetrized(&d);
    let count = d.iter().zip(s.iter()).map(|(x, y)| x * y).sum::<f64>();
    let tol = electron_count_tol(&d, s);
    if !count.is_finite() || !tol.is_finite() {
        return Err(crate::errors::input_err(format!(
            "{what}: tr(D S) = {count} or its round-off bound {tol} is not finite; \
             the density entries overflow the electron-count check"
        )));
    }
    Ok(if (count - n_electrons).abs() > tol {
        Err((count, tol))
    } else {
        Ok(d)
    })
}

/// A Python `hook(D) -> (E, V)` as an `RhfFockHook`. The SCF runs with the
/// GIL released, so each call re-acquires it. A Python exception, or a
/// return value of the wrong kind, is stored and re-raised unchanged by
/// [`PyFockHook::finish`] once the SCF has unwound.
pub(crate) struct PyFockHook {
    callable: Py<PyAny>,
    nao: usize,
    err: Option<PyErr>,
    /// `sum |D o V|` of the last call (both spins open-shell), the input
    /// of [`ferric_scf::noise_floor::hook_floor_term`].
    last_sum_abs_dv: f64,
    /// The geometry passed as a trailing argument (`hook(D, mol)`), set by
    /// `run_optimize` for each step; `None` is the plain `hook(D)` call.
    geometry: Option<Py<PyAny>>,
}

impl PyFockHook {
    pub(crate) fn new(callable: &Bound<'_, PyAny>, nao: usize) -> PyResult<Self> {
        if !callable.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "fock_hook must be callable (hook(D) -> (E, V) closed-shell, \
                 hook(D_a, D_b) -> (E, V_a, V_b) open-shell)",
            ));
        }
        Ok(PyFockHook {
            callable: callable.clone().unbind(),
            nao,
            err: None,
            last_sum_abs_dv: 0.0,
            geometry: None,
        })
    }

    /// Call the hook as `hook(..., mol)` from now on, with `mol` the
    /// geometry being solved (`run_optimize`, one call per step).
    pub(crate) fn set_geometry(&mut self, py: Python<'_>, mol: &Molecule) -> PyResult<()> {
        self.geometry = Some(geometry_object(py, mol)?);
        Ok(())
    }

    /// Call the callable with `args` plus the trailing geometry, if set.
    fn call_with<'py>(&self, py: Python<'py>, args: Vec<Bound<'py, PyAny>>) -> PyResult<PyObject> {
        call_with_geometry(py, &self.callable, args, self.geometry.as_ref())
    }

    /// Copy one returned potential, check it is `(nao, nao)` and symmetric
    /// to round-off ([`roundoff_symmetry_tol`]), and return `½ (V + Vᵀ)`.
    /// An asymmetry above that bound is a programming error in the hook and
    /// raises.
    fn potential(&self, v: PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Array2<f64>> {
        let v = v.as_array().to_owned();
        let n = self.nao;
        if v.dim() != (n, n) {
            return Err(crate::errors::input_err(format!(
                "fock_hook returned {name} of shape {:?}, expected ({n}, {n})",
                v.dim()
            )));
        }
        let asym = asymmetry(&v, &format!("fock_hook's {name}"))?;
        let tol = roundoff_symmetry_tol(&v);
        if !within_roundoff_symmetry(&v, asym) {
            return Err(crate::errors::input_err(format!(
                "fock_hook returned a non-symmetric {name} (max |{name} - {name}^T| = {asym:.3e}, \
                 above the round-off bound 4 n eps ||{name}||_F = {tol:.3e})"
            )));
        }
        Ok(symmetrized(&v))
    }

    fn energy(e: f64) -> PyResult<f64> {
        if e.is_finite() {
            Ok(e)
        } else {
            Err(crate::errors::input_err(format!(
                "fock_hook returned a non-finite energy {e}"
            )))
        }
    }

    fn eval(&self, py: Python<'_>, d: &Array2<f64>) -> PyResult<(f64, Array2<f64>)> {
        let out = self.call_with(py, vec![PyArray2::from_array(py, d).into_any()])?;
        let (e, v): (f64, PyReadonlyArray2<'_, f64>) = out.extract(py).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "fock_hook must return (E: float, V: 2-D float array)",
            )
        })?;
        Ok((Self::energy(e)?, self.potential(v, "V")?))
    }

    fn eval_spin(
        &self,
        py: Python<'_>,
        d_a: &Array2<f64>,
        d_b: &Array2<f64>,
    ) -> PyResult<(f64, Array2<f64>, Array2<f64>)> {
        let args = vec![
            PyArray2::from_array(py, d_a).into_any(),
            PyArray2::from_array(py, d_b).into_any(),
        ];
        let out = self.call_with(py, args)?;
        type Ret<'a> = (f64, PyReadonlyArray2<'a, f64>, PyReadonlyArray2<'a, f64>);
        let (e, v_a, v_b): Ret<'_> = out.extract(py).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "an open-shell fock_hook must return (E: float, V_a, V_b: 2-D float arrays)",
            )
        })?;
        Ok((
            Self::energy(e)?,
            self.potential(v_a, "V_a")?,
            self.potential(v_b, "V_b")?,
        ))
    }

    fn stash<T>(&mut self, r: PyResult<T>) -> Result<T, FerricError> {
        r.map_err(|e| {
            self.err = Some(e);
            FerricError::General("fock_hook failed".into())
        })
    }

    /// The closed-shell `FnMut` the SCF calls.
    pub(crate) fn call(&mut self, d: &Array2<f64>) -> Result<(f64, Array2<f64>), FerricError> {
        let r = Python::with_gil(|py| self.eval(py, d));
        if let Ok((_, v)) = &r {
            self.last_sum_abs_dv = sum_abs_product(d, v);
        }
        self.stash(r)
    }

    /// The open-shell `FnMut` the SCF calls.
    pub(crate) fn call_spin(
        &mut self,
        d_a: &Array2<f64>,
        d_b: &Array2<f64>,
    ) -> Result<(f64, Array2<f64>, Array2<f64>), FerricError> {
        let r = Python::with_gil(|py| self.eval_spin(py, d_a, d_b));
        if let Ok((_, v_a, v_b)) = &r {
            self.last_sum_abs_dv = sum_abs_product(d_a, v_a) + sum_abs_product(d_b, v_b);
        }
        self.stash(r)
    }

    /// The noise-floor term of the last call
    /// ([`ferric_scf::noise_floor::hook_floor_term`]); 0 before any call.
    pub(crate) fn floor_term(&self) -> f64 {
        ferric_scf::noise_floor::hook_floor_term(self.last_sum_abs_dv)
    }

    /// The hook's own error if it raised, otherwise `scf`'s error as usual.
    pub(crate) fn finish<T>(self, scf: Result<T, FerricError>) -> PyResult<T> {
        match (self.err, scf) {
            (Some(e), _) => Err(e),
            (None, r) => r.map_err(make_err),
        }
    }
}

/// `mol` as a Python `Molecule` (the argument a geometry-aware hook gets).
fn geometry_object(py: Python<'_>, mol: &Molecule) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyMolecule { inner: mol.clone() })?.into_any())
}

/// `callable(*args)`, or `callable(*args, geometry)` when `geometry` is set.
fn call_with_geometry<'py>(
    py: Python<'py>,
    callable: &Py<PyAny>,
    mut args: Vec<Bound<'py, PyAny>>,
    geometry: Option<&Py<PyAny>>,
) -> PyResult<PyObject> {
    if let Some(g) = geometry {
        args.push(g.bind(py).clone());
    }
    callable.call1(py, pyo3::types::PyTuple::new(py, args)?)
}

/// A Python `fock_hook_grad`: the explicit nuclear derivative of a Fock
/// hook's energy at FIXED AO density, `grad(D, mol)` closed-shell or
/// `grad(D_a, D_b, mol)` open-shell, returning `(natoms, 3)` in Hartree/Bohr.
/// `mol` is the geometry being differentiated. The built-in gradient of the
/// hooked SCF holds every other term, including the hook's Pulay term
/// (`ferric_scf::gradient::with_fock_hook_gradient`).
pub(crate) struct PyFockHookGrad {
    callable: Py<PyAny>,
}

/// The converged densities a [`PyFockHookGrad`] is called with.
pub(crate) enum HookDensities<'a> {
    /// The total closed-shell density.
    Closed(&'a Array2<f64>),
    /// The per-spin densities `(D_a, D_b)`.
    Spin(&'a Array2<f64>, &'a Array2<f64>),
}

impl PyFockHookGrad {
    pub(crate) fn new(callable: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !callable.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "fock_hook_grad must be callable (grad(D, mol) closed-shell, \
                 grad(D_a, D_b, mol) open-shell, returning dE_hook/dR at fixed D, (natoms, 3))",
            ));
        }
        Ok(PyFockHookGrad {
            callable: callable.clone().unbind(),
        })
    }

    /// The hook's explicit term at `densities` and geometry `mol`, checked to
    /// be a finite `(natoms, 3)` array.
    pub(crate) fn explicit(
        &self,
        py: Python<'_>,
        densities: HookDensities<'_>,
        mol: &Molecule,
    ) -> PyResult<Array2<f64>> {
        let args = match densities {
            HookDensities::Closed(d) => vec![PyArray2::from_array(py, d).into_any()],
            HookDensities::Spin(a, b) => vec![
                PyArray2::from_array(py, a).into_any(),
                PyArray2::from_array(py, b).into_any(),
            ],
        };
        let geometry = geometry_object(py, mol)?;
        let out = call_with_geometry(py, &self.callable, args, Some(&geometry))?;
        let g: PyReadonlyArray2<'_, f64> = out.extract(py).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "fock_hook_grad must return a 2-D float array of shape (natoms, 3)",
            )
        })?;
        let g = g.as_array().to_owned();
        let natoms = mol.atoms.len();
        if g.dim() != (natoms, 3) {
            return Err(crate::errors::input_err(format!(
                "fock_hook_grad returned shape {:?}, expected ({natoms}, 3)",
                g.dim()
            )));
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err(crate::errors::input_err(
                "fock_hook_grad returned a non-finite value",
            ));
        }
        Ok(g)
    }

    /// `grad` (the built-in gradient of the hooked result `r`) plus this
    /// hook's explicit term at `r`'s converged densities.
    pub(crate) fn add_to(
        &self,
        py: Python<'_>,
        grad: Array2<f64>,
        r: &ferric_scf::result::ScfResult,
        open_shell: bool,
        mol: &Molecule,
    ) -> PyResult<Array2<f64>> {
        let densities = match (open_shell, r.density_beta.as_ref()) {
            (true, Some(d_b)) => HookDensities::Spin(&r.density_alpha, d_b),
            (true, None) => {
                return Err(make_err("open-shell result without a beta density"));
            }
            (false, _) => HookDensities::Closed(r.density_total()),
        };
        let explicit = self.explicit(py, densities, mol)?;
        ferric_scf::gradient::with_fock_hook_gradient(grad, &explicit).map_err(make_err)
    }
}

/// `sum_ij |A_ij B_ij|`.
fn sum_abs_product(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x * y).abs()).sum()
}

/// Add a hook's noise-floor term to the floor in `r`'s exit report (none
/// when the configuration is outside the floor model). A zero term leaves
/// the floor bit-identical.
fn add_hook_floor(r: &mut ferric_scf::result::ScfResult, term: f64) {
    if let Some(f) = r
        .convergence
        .as_mut()
        .and_then(|c| c.de_noise_floor.as_mut())
    {
        *f += term;
    }
}

/// Which open-shell solver [`solve_open_shell`] runs.
#[derive(Clone, Copy)]
pub(crate) enum OpenShell {
    Uhf,
    Rohf,
}

/// `run_uhf` / `run_rohf`'s SCF: the plain solve, or with a Python
/// `hook(D_a, D_b) -> (E, V_a, V_b)` the hooked one
/// (`solve_uhf_with_hook` / `solve_rohf_with_hook`), started from the
/// per-spin densities `dm0` when given (`solve_*_from_spin_densities`).
/// Unsupported settings are a `ValueError` before any work. GIL released
/// for the SCF. Returns the result, with the hook's noise-floor term added
/// to its exit report, and that term (0 without a hook).
pub(crate) fn solve_open_shell(
    py: Python<'_>,
    kind: OpenShell,
    sys: &PreparedSystem,
    config: &ferric_scf::rhf::RhfConfig,
    fock_hook: Option<&Bound<'_, PyAny>>,
    dm0: Option<&(Array2<f64>, Array2<f64>)>,
) -> PyResult<(ferric_scf::result::ScfResult, f64)> {
    use ferric_scf::{rohf, uhf};
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let solve = |hook: Option<ferric_scf::fock::SpinFockHook<'_>>| match (kind, dm0, hook) {
        (OpenShell::Uhf, Some((a, b)), h) => {
            uhf::solve_uhf_from_spin_densities(ctx, mol, prep, bounds, config, (a, b), h)
        }
        (OpenShell::Rohf, Some((a, b)), h) => {
            rohf::solve_rohf_from_spin_densities(ctx, mol, prep, bounds, config, (a, b), h)
        }
        (OpenShell::Uhf, None, None) => uhf::solve_uhf(ctx, mol, prep, bounds, config),
        (OpenShell::Rohf, None, None) => rohf::solve_rohf(ctx, mol, prep, op, bounds, config),
        (OpenShell::Uhf, None, Some(h)) => {
            uhf::solve_uhf_with_hook(ctx, mol, prep, bounds, config, h)
        }
        (OpenShell::Rohf, None, Some(h)) => {
            rohf::solve_rohf_with_hook(ctx, mol, prep, bounds, config, h)
        }
    };
    let Some(hook) = fock_hook else {
        let r = py.allow_threads(|| solve(None)).map_err(make_err)?;
        return Ok((r, 0.0));
    };
    ferric_scf::rhf::validate_fock_hook(config).map_err(crate::errors::input_err)?;
    let mut h = PyFockHook::new(hook, prep.nbasis())?;
    let r = py.allow_threads(|| {
        let mut f = |d_a: &Array2<f64>, d_b: &Array2<f64>| h.call_spin(d_a, d_b);
        solve(Some(&mut f))
    });
    let term = h.floor_term();
    let mut r = h.finish(r)?;
    add_hook_floor(&mut r, term);
    Ok((r, term))
}

/// `solve_rhf_with_hook` with a Python `hook(D) -> (E, V)`, GIL released
/// for the SCF. Unsupported settings are a `ValueError` before any work.
/// Returns the result, with the hook's noise-floor term added to its exit
/// report, and that term.
pub(crate) fn solve_rhf_hooked(
    py: Python<'_>,
    sys: &PreparedSystem,
    config: &ferric_scf::rhf::RhfConfig,
    hook: &Bound<'_, PyAny>,
) -> PyResult<(ferric_scf::result::ScfResult, f64)> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    ferric_scf::rhf::validate_fock_hook(config).map_err(crate::errors::input_err)?;
    let mut h = PyFockHook::new(hook, prep.nbasis())?;
    let r = py.allow_threads(|| {
        let mut f = |d: &Array2<f64>| h.call(d);
        ferric_scf::rhf::solve_rhf_with_hook(ctx, mol, prep, op, bounds, config, &mut f)
    });
    let term = h.floor_term();
    let mut r = h.finish(r)?;
    add_hook_floor(&mut r, term);
    Ok((r, term))
}

/// `run_dft`'s SCF: the convergence ladder, plain or with a `fock_hook`
/// ([`solve_hooked_ladder`]), returning the result with the config of the
/// rung that produced it (its level shift, smearing, ...), which the
/// certificate records. `hooked` carries the hook with two flags of
/// `run_dft`: `with_gradient=True` without a `fock_hook_grad` (the gradient
/// would lack the hook's explicit term) and `dispersion is not None` (the
/// dispersion terms would not include the hook); both are refused before the
/// SCF.
pub(crate) fn solve_ks_ladder(
    py: Python<'_>,
    sys: &PreparedSystem,
    ladder: &[ferric_scf::ladder::Rung],
    hooked: Option<(&Bound<'_, PyAny>, bool, bool)>,
    plan: &ferric_scf::ladder::DfGuessPlan,
) -> PyResult<(
    ferric_scf::result::ScfResult,
    ferric_scf::rhf::RhfConfig,
    Option<ferric_scf::ladder::DfGuessed<()>>,
)> {
    let refuse = |what: &str| {
        Err(crate::errors::input_err(format!(
            "run_dft: fock_hook cannot be combined with {what}"
        )))
    };
    match hooked {
        None => {
            let (lr, pre) = py
                .allow_threads(|| sys.solve_rhf_ladder_planned(ladder, plan))
                .map_err(make_err)?;
            let cfg = ladder
                .get(lr.rung_reached)
                .map(|r| r.config.clone())
                .ok_or_else(|| make_err("SCF ladder reported a rung it does not have"))?;
            Ok((lr.result, cfg, pre))
        }
        Some((_, true, _)) => refuse(KS_HOOK_GRADIENT_REFUSAL),
        Some((_, _, true)) => refuse("dispersion"),
        Some((hook, false, false)) => {
            let (r, cfg) = solve_hooked_ladder(py, sys, ladder, hook)?;
            Ok((r, cfg, None))
        }
    }
}

/// `run_dft`'s refusal of `with_gradient=True` with a hook but no
/// `fock_hook_grad`.
const KS_HOOK_GRADIENT_REFUSAL: &str = "with_gradient=True unless fock_hook_grad= supplies the \
     hook's explicit nuclear derivative dE_hook/dR at fixed density";

/// A ladder rung as the hooked solve runs it: SOSCF (`newton_trigger`) off,
/// every other accelerator of the rung (ADIIS, level shift, smearing) kept.
/// The SOSCF orbital Hessian does not include the hook
/// ([`ferric_scf::rhf::validate_fock_hook`]).
fn hooked_rung_config(rung: &ferric_scf::ladder::Rung) -> ferric_scf::rhf::RhfConfig {
    let mut cfg = rung.config.clone();
    cfg.newton_trigger = 0.0;
    cfg
}

/// The KS convergence ladder with a Python `hook(D) -> (E, V)` applied on
/// every rung: each rung runs `solve_rhf_with_hook` from the previous rung's
/// final density (as `ferric_scf::ladder::solve_rhf_ladder` carries it), with
/// [`hooked_rung_config`]'s settings. Returns the first converged rung's
/// result, or the lowest-energy rung's when none converges (as the plain
/// ladder does), with that rung's [`hooked_rung_config`]. Rung 0 is the call
/// `solve_rhf_hooked` makes, so a run that converges there is unchanged.
fn solve_hooked_ladder(
    py: Python<'_>,
    sys: &PreparedSystem,
    ladder: &[ferric_scf::ladder::Rung],
    hook: &Bound<'_, PyAny>,
) -> PyResult<(ferric_scf::result::ScfResult, ferric_scf::rhf::RhfConfig)> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let configs: Vec<_> = ladder.iter().map(hooked_rung_config).collect();
    for cfg in &configs {
        ferric_scf::rhf::validate_fock_hook(cfg).map_err(crate::errors::input_err)?;
    }
    let mut h = PyFockHook::new(hook, prep.nbasis())?;
    let r = py.allow_threads(|| {
        let mut f = |d: &Array2<f64>| h.call(d);
        let mut carried: Option<Array2<f64>> = None;
        let mut best = None;
        // The secondary-basis report of the rung that ran that guess: a rung
        // started from a carried density runs none, and the returned rung
        // carries this one when it has none of its own (as the plain ladder).
        let mut guess_report = None;
        let with_report =
            |mut r: ferric_scf::result::ScfResult,
             g: &Option<ferric_scf::basis2::GuessBasisReport>| {
                if r.guess_basis.is_none() {
                    r.guess_basis = g.clone();
                }
                r
            };
        for (i, (rung, cfg)) in ladder.iter().zip(&configs).enumerate() {
            let mut cfg = cfg.clone();
            if let (false, Some(d)) = (rung.restart, carried.take()) {
                cfg.init_guess_density = Some(d);
            }
            let r = ferric_scf::rhf::solve_rhf_with_hook(ctx, mol, prep, op, bounds, &cfg, &mut f)?;
            eprintln!(
                "[scf-ladder] hooked rung {i}/{} -> {:?} after {}/{} iters, E = {:.10}",
                ladder.len() - 1,
                r.exit,
                r.iterations,
                cfg.max_iter,
                r.energy
            );
            if r.guess_basis.is_some() {
                guess_report = r.guess_basis.clone();
            }
            if r.converged {
                return Ok((with_report(r, &guess_report), i));
            }
            carried = Some(r.density_total.clone());
            if best
                .as_ref()
                .is_none_or(|(b, _): &(ferric_scf::result::ScfResult, usize)| r.energy < b.energy)
            {
                best = Some((r, i));
            }
        }
        best.map(|(b, i)| (with_report(b, &guess_report), i))
            .ok_or_else(|| FerricError::General("empty SCF ladder".into()))
    });
    let (rung, r) = match r {
        Ok((r, i)) => (i, Ok(r)),
        Err(e) => (0, Err(e)),
    };
    Ok((h.finish(r)?, configs[rung].clone()))
}

/// `run_dft(symmetry=True)` refusals: the existing ones, plus a `fock_hook`
/// (the point-group-blocked solve does not call it).
pub(crate) fn refuse_symmetric_dft(
    symmetry: bool,
    with_gradient: bool,
    dispersion: bool,
    hooked: bool,
) -> PyResult<()> {
    if hooked {
        return Err(crate::errors::input_err(
            "run_dft: fock_hook cannot be combined with symmetry=True / irrep_nelec",
        ));
    }
    super::refuse_dft_symmetry_extras(symmetry, with_gradient, dispersion)
}

/// The caller's result array `out` of `what`: a writable, C-contiguous float64
/// array. The borrow is refused for a read-only array and for one that overlaps
/// an operand already borrowed, which would be read while written.
fn out_array<'py>(
    what: &str,
    out: &Bound<'py, PyAny>,
) -> PyResult<numpy::PyReadwriteArrayDyn<'py, f64>> {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};
    let arr = out.downcast::<PyArrayDyn<f64>>().map_err(|_| {
        crate::errors::input_err(format!(
            "{what}: out must be a float64 numpy.ndarray (C-contiguous, writable)"
        ))
    })?;
    if !arr.is_c_contiguous() {
        return Err(crate::errors::input_err(format!(
            "{what}: out must be C-contiguous"
        )));
    }
    arr.try_readwrite().map_err(|e| {
        crate::errors::input_err(format!(
            "{what}: out must be writable and share no memory with an operand ({e})"
        ))
    })
}

/// Tensor contraction with ferric's GEMM engine (the one behind the
/// `einsum!` macro in ferric's MP2/CC code), returning `scale * result`.
///
/// Two operands are one binary contraction. Three or more are a FIXED
/// left-to-right chain of binary contractions, `((A.B).C).D`, in the order
/// written (no contraction-order search); an index shared by the running
/// result and the next operand is summed there unless a later operand or the
/// output still carries it.
///
/// Spec rules (stricter than `numpy.einsum`, and an error, not a fallback,
/// when broken): an explicit `->`; each binary step sums an index shared by
/// both sides unless it is also kept, in which case it is a batch
/// (element-wise) index; no index may repeat within one term; an index in
/// only one side of a step must be kept (no implicit single-operand sums);
/// the output lists batch indices, then the running result's free indices,
/// then the last operand's (any order within each group). A scalar spec
/// (`"ij,ij->"`) returns a float.
///
/// `out`/`beta` write the result into a caller's buffer, BLAS-style:
/// `out = scale * result + beta * out`, computed inside the GEMM (no result
/// allocation, no second pass). `out` must be a writable, C-contiguous
/// float64 `numpy.ndarray` of exactly the result's shape (0-d for a scalar
/// spec) that shares no memory with an operand, else ValueError. With
/// `beta == 0` the old contents are never read (NaN-safe); `beta == 1`
/// accumulates. The call then returns `out` itself. `beta` without `out` is a
/// ValueError.
#[pyfunction]
#[pyo3(signature = (spec, *operands, scale=1.0, out=None, beta=0.0))]
fn einsum(
    py: Python<'_>,
    spec: &str,
    operands: Vec<PyReadonlyArrayDyn<'_, f64>>,
    scale: f64,
    out: Option<&Bound<'_, PyAny>>,
    beta: f64,
) -> PyResult<PyObject> {
    let views: Vec<_> = operands.iter().map(|a| a.as_array()).collect();
    let Some(out_obj) = out else {
        if beta != 0.0 {
            return Err(crate::errors::input_err(
                "einsum: beta needs out= (it scales the buffer's old contents)".to_string(),
            ));
        }
        let res = py
            .allow_threads(|| ferric_tensors::einsum_chain_dyn(spec, &views, scale))
            .map_err(crate::errors::input_err)?;
        if res.ndim() == 0 {
            let v = *res
                .iter()
                .next()
                .expect("0-d einsum result holds one element");
            return Ok(v.into_pyobject(py)?.into_any().unbind());
        }
        return Ok(PyArrayDyn::from_owned_array(py, res).into_any().unbind());
    };
    let mut guard = out_array("einsum", out_obj)?;
    {
        let out_view = guard.as_array_mut();
        py.allow_threads(|| ferric_tensors::einsum_chain_into(spec, &views, out_view, scale, beta))
            .map_err(crate::errors::input_err)?;
    }
    drop(guard);
    Ok(out_obj.clone().unbind())
}

/// The submodules' registrations, in the order the module adds them.
const PARTS: [Register; 28] = [
    register_classes,
    cosx_builder::register_builders,
    linear_solvers::register,
    stored_solvers::register,
    eigensolvers::register,
    gemm_batches::register_gemm_batches,
    store_plans::register,
    dist::register,
    ragged_store::register,
    tile_map::register,
    layout::register,
    orbital_spaces::register,
    shell_pairs::register,
    pair_domains::register,
    singles::register,
    local_pairs::register,
    register_functions,
    memory_plan::register,
    store::register,
    mo_factors::register,
    ladder::register,
    third_order::register,
    exact_mo::register,
    pair_rows::register,
    laplace_os::register,
    rpa_panels::register,
    subspace_union::register,
    contract_plan::register,
];

type Register = fn(&Bound<'_, PyModule>) -> PyResult<()>;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for part in PARTS {
        part(m)?;
    }
    Ok(())
}

fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAoIntegrals>()?;
    m.add_class::<PyDfJk>()?;
    m.add_class::<PySplitRiJ>()?;
    m.add_class::<PyDfMoBatches>()?;
    m.add_class::<PyXcFunctional>()?;
    m.add_class::<PyCphf>()?;
    m.add_class::<PyUcphf>()?;
    m.add_class::<PySortedBasis>()
}

fn register_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(certificate_from_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(ri_ov_pair_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(u_rpa_trace_log_summands, m)?)?;
    m.add_function(wrap_pyfunction!(u_b_ov_store_plan, m)?)?;
    m.add_function(wrap_pyfunction!(mp2_t2_densities, m)?)?;
    m.add_function(wrap_pyfunction!(ri_imat_panels, m)?)?;
    m.add_function(wrap_pyfunction!(rows_residency, m)?)?;
    m.add_function(wrap_pyfunction!(split_ao_source, m)?)?;
    m.add_function(wrap_pyfunction!(einsum, m)?)
}
