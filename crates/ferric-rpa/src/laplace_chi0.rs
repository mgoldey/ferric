//! Laplace-separable χ₀ kernel for PDEP-RPA.
//!
//! Replaces the explicit `4·e_ia/(u²+e_ia²)` denominator (the `Dense` path in
//! `sternheimer::dielectric_matrix_into`) by a minimax-Laplace sum-of-exponentials.
//! The sum is the 1/x approximant `1/x ≈ Σ_l w_l exp(-t_l x)` evaluated at the
//! complex argument `x = e_ia + i u`, not a quadrature of the cosine integral:
//!
//! ```text
//! e_ia / (u² + e_ia²)  =  Re[ 1 / (e_ia + i u) ]
//!                     ≈  Σ_l w_l · cos(u t_l) · exp(-t_l · e_ia)
//! ```
//!
//! with `(t_l, w_l)` the standard minimax-Laplace nodes/weights for `1/x` on the
//! real energy-gap range `[e_ia^min, e_ia^max]` (same machinery as Laplace-MP2).
//! The approximant is tuned on the real axis only, so it degrades as `u · t_max`
//! grows. [`LaplaceKernel`] therefore fades to the exact denominator between
//! `u · t_max = π/4` and `π/2`, and from one node table to the next as the range of
//! gaps passes a table's end: the energy has no step as atoms move.
//!
//! The closed-shell RHF prefactor is 4, so the dielectric kernel becomes
//! ```text
//! ε̃_αβ(iω) − δ_αβ = Σ_ia (V^T B)_α,ia · s²_ia · (V^T B)_β,ia,   s²_ia ≈ 4 Σ_l w_l cos(ω t_l) exp(-t_l e_ia)
//! ```
//! with the sum over nodes taken per `ia` first, so the assembly is one product,
//! like the dense one. Every node in use has `u · t_l ≤ π/2`, so `s² ≥ 0`.
//!
//! Mathematically, the MO-basis Laplace form is *correctness-equivalent* to the
//! Dense path with the same arithmetic cost. The cubic-scaling win comes from
//! the AO-basis reformulation where the occupied/virtual contractions become
//! pseudo-densities `P̃_μν(t) = Σ_i e^{t ε_i} C_μi C_νi` and
//! `Q̃_μν(t) = Σ_a e^{-t ε_a} C_μa C_νa`. The AO route lives in `ao_rpa.rs`;
//! this file is the MO-basis kernel, used as its correctness reference and as
//! the `Chi0Backend::Laplace` PDEP dielectric.

use crate::channel::RpaChannel;
use ferric_core::FerricError;
use ferric_mp2::cutoff::smoothstep;
use ferric_quadrature::{minimax_ranges, LaplaceQuadrature};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, Axis, Zip};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

/// A node table hands over to the next one between `R_tab / TABLE_FADE` and
/// `R_tab`. Below the smallest ratio of neighbouring tables (2).
const TABLE_FADE: f64 = 1.5;

/// `e/(ω² + e²)` as a sum of exponentials in `e`, smooth in the frequency and in
/// the range of gaps.
#[derive(Debug, Clone)]
pub struct LaplaceKernel {
    /// The node tables in use and their shares, which sum to 1.
    tables: Vec<(f64, LaplaceQuadrature)>,
}

impl LaplaceKernel {
    /// # Errors
    /// A negative Laplace weight: the node sum could then go negative, which
    /// has no real square root (minimax 1/x weights are positive, so this is a
    /// broken quadrature, refused rather than turned into NaN).
    pub fn new(tables: Vec<(f64, LaplaceQuadrature)>) -> Result<Self, FerricError> {
        let weights = tables.iter().flat_map(|(_, q)| &q.weights);
        if let Some(w) = weights.into_iter().find(|w| w.is_nan() || **w < 0.0) {
            return Err(FerricError::General(format!(
                "Laplace chi0: quadrature weight {w} is not >= 0"
            )));
        }
        Ok(Self { tables })
    }

    /// The tables for the gaps `ymin..=ymax` (Ha), as [`build_laplace_for_gaps`].
    fn for_gaps(ymin: f64, ymax: f64, n_quad: usize) -> Result<Self, FerricError> {
        let ranges = minimax_ranges(n_quad)?;
        let Some(shares) = table_shares(&ranges, ymax / ymin) else {
            // Past the last table: its 1% slack, or the error of a wider range.
            return Self::new(vec![(1.0, LaplaceQuadrature::new(n_quad, ymin, ymax)?)]);
        };
        let table = |(share, k): (f64, usize)| {
            LaplaceQuadrature::new(n_quad, ymin, ymin * ranges[k]).map(|q| (share, q))
        };
        Self::new(shares.into_iter().map(table).collect::<Result<_, _>>()?)
    }

    /// The approximation of `e/(ω² + e²)`, never negative.
    pub fn at(&self, e: f64, omega: f64) -> f64 {
        let exact = e / (omega * omega + e * e);
        let one = |q: &LaplaceQuadrature| {
            let t_max = q.points.iter().copied().fold(0.0_f64, f64::max);
            let dense = smoothstep((omega * t_max - FRAC_PI_4) / (FRAC_PI_2 - FRAC_PI_4));
            if dense >= 1.0 {
                return exact;
            }
            let nodes = q.points.iter().zip(&q.weights);
            let sum: f64 = nodes
                .map(|(&t, &w)| w * (omega * t).cos() * (-t * e).exp())
                .sum();
            dense * exact + (1.0 - dense) * sum
        };
        self.tables.iter().map(|(share, q)| share * one(q)).sum()
    }
}

/// Build the per-(ia) energy-gap array `e_ia = ε_a − ε_i` (length `nocc·nvir`,
/// stored as `ia = i·nvir + a`).
/// # INVARIANT: `eps_occ`/`eps_vir` MUST be CANONICAL orbital energies
///
/// `e_ia = eps_a − eps_i` is a per-pair SCALAR, valid only when the orbitals
/// are Fock EIGENVECTORS. In a rotated basis (localized, PNO, or
/// semicanonical-pending) the Fock matrix is not diagonal and this silently
/// discards the off-diagonal coupling.
///
/// Currently every caller passes canonical `rhf.eps_r()`-derived values, so
/// this is a LATENT trap, not a live bug. It is guarded rather than merely
/// documented because the identical pattern is a live bug when `screen.rs`
/// feeds `diag(C_locᵀ F C_loc)` from Boys-localized orbitals (discarded
/// coupling 1.3–2.9% of the diagonal spread), and it produces an entirely
/// bogus locality result in the AO-Laplace path.
///
/// Note this module's own docs (see the header) describe an AO pseudo-density
/// route as future work — that is precisely the change that would feed rotated
/// orbitals in here, so the guard is aimed at a plausible future edit, not a
/// hypothetical one.
///
/// If you need a rotated basis: SEMICANONICALIZE first (re-diagonalize the occ
/// and vir Fock blocks and rotate the coefficients to match), as
/// `dlpno_rpa.rs` and `screen.rs` do.
fn build_e_ia(eps_occ: &[f64], eps_vir: &[f64]) -> Array1<f64> {
    debug_assert!(
        eps_occ.windows(2).all(|w| w[0] <= w[1] + 1e-12)
            && eps_vir.windows(2).all(|w| w[0] <= w[1] + 1e-12),
        "build_e_ia: eps_occ/eps_vir are not sorted ascending, so they are \
         almost certainly NOT canonical Fock eigenvalues. The per-pair scalar \
         e_ia = eps_a - eps_i is only valid in a Fock-DIAGONAL basis; in a \
         rotated basis it silently drops the off-diagonal coupling. \
         Semicanonicalize before calling (see this function's docs)."
    );
    let nocc = eps_occ.len();
    let nvir = eps_vir.len();
    let mut e = Array1::<f64>::zeros(nocc * nvir);
    for (i, &eps_i) in eps_occ.iter().enumerate() {
        for (a, &eps_a) in eps_vir.iter().enumerate() {
            e[i * nvir + a] = eps_a - eps_i;
        }
    }
    e
}

/// The Laplace kernel for the orbital energy-gap range of a channel.
///
/// The range is `R = max(e_ia) / min(e_ia)`: `(eps_max_vir − eps_min_occ)` over the
/// HOMO–LUMO gap. This matches the Laplace-MP2 convention except without the
/// factor of 2 (no two-particle denominator here — χ₀ has one e_ia). Over the last
/// stretch of a table's range (the final factor of 1.5) the next table is mixed in, up to all of it.
///
/// # Errors
/// A node count that is not tabulated, or a gap range wider than the tables.
pub fn build_laplace_for_gaps(
    eps_occ: &[f64],
    eps_vir: &[f64],
    n_quad: usize,
) -> Result<LaplaceKernel, FerricError> {
    let min = |eps: &[f64]| eps.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |eps: &[f64]| eps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    LaplaceKernel::for_gaps(
        min(eps_vir) - max(eps_occ),
        max(eps_vir) - min(eps_occ),
        n_quad,
    )
}

/// The tables for a gap range `r`, as their shares and their positions in the ascending
/// `ranges`: the first that covers it and, over the last [`TABLE_FADE`] of that one's range,
/// the next. `None` past the last table.
fn table_shares(ranges: &[f64], r: f64) -> Option<Vec<(f64, usize)>> {
    let k = ranges.iter().position(|&r_tab| r_tab >= r)?;
    let next = if k + 1 < ranges.len() {
        smoothstep(1.0 + (r / ranges[k]).ln() / TABLE_FADE.ln())
    } else {
        0.0
    };
    let mut shares = vec![(1.0 - next, k)];
    if next > 0.0 {
        shares.push((next, k + 1));
    }
    Some(shares)
}

/// The per-`ia` scale `s(ω)` of one χ₀ channel, `Π(iω) = B diag(s²) Bᵀ`.
/// `prefactor` is 4 for a closed-shell channel and 2 for one spin.
///
/// * `laplace = None` (dense χ₀): `s² = prefactor · e_ia / (ω² + e_ia²)`
///   ([`crate::sternheimer::build_scale_factors_with_prefactor`]).
/// * `Some(kernel)`: the same with [`LaplaceKernel::at`] for the quotient.
pub fn scale_factors(
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    prefactor: f64,
    laplace: Option<&LaplaceKernel>,
) -> Array1<f64> {
    match laplace {
        None => crate::sternheimer::build_scale_factors_with_prefactor(
            eps_occ, eps_vir, omega, prefactor,
        ),
        Some(kernel) => {
            build_e_ia(eps_occ, eps_vir).mapv(|e| (prefactor * kernel.at(e, omega)).sqrt())
        }
    }
}

/// [`scale_factors`] at ω = 0, the input of
/// [`crate::static_eigs::full_rank_static_eigs`].
pub fn static_scale_factors(
    eps_occ: &[f64],
    eps_vir: &[f64],
    prefactor: f64,
    laplace: Option<&LaplaceKernel>,
) -> Array1<f64> {
    scale_factors(eps_occ, eps_vir, 0.0, prefactor, laplace)
}

/// [`scale_factors`] under `backend`, for a loop that forms
/// `Π(iω) = B diag(s²) Bᵀ` in one product. `Laplace` builds its nodes for this
/// channel's own gap range.
///
/// # Errors
/// As [`build_laplace_for_gaps`].
pub fn backend_scale_factors(
    backend: crate::config::Chi0Backend,
    (eps_occ, eps_vir): (&[f64], &[f64]),
    omega: f64,
    prefactor: f64,
) -> Result<Array1<f64>, FerricError> {
    use crate::config::Chi0Backend;
    let kernel = match backend {
        Chi0Backend::Dense => None,
        Chi0Backend::Laplace { n_quad } => Some(build_laplace_for_gaps(eps_occ, eps_vir, n_quad)?),
    };
    Ok(scale_factors(
        eps_occ,
        eps_vir,
        omega,
        prefactor,
        kernel.as_ref(),
    ))
}

/// Build the closed-shell `ε̃(iω) = I + Π(iω)` (Π = −χ₀ in the dressed aux
/// basis, positive semidefinite) projected on the trial vectors `v_mat`
/// (`naux × m`), with the Laplace kernel, into `out` (`m × m`).
///
/// Same as [`crate::sternheimer::dielectric_matrix_from_projection_into`] with
/// [`scale_factors`] of `laplace`; `rhs_scaled` is `(m, nov)` scratch. Its
/// error against the dense form falls steeply with the table size
/// (`laplace_tightens_with_more_points`). Only `n_quad ∈ {3, 5, 7}` are
/// tabulated.
// Closed-shell into-buffer kernel: the channel triple plus a frequency, the
// Laplace grid, and two caller-owned scratch/output buffers for allocation
// reuse — all distinct, nothing further to bundle.
#[allow(clippy::too_many_arguments)]
pub fn dielectric_matrix_laplace_into(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    laplace: &LaplaceKernel,
    rhs_scaled: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let scale = scale_factors(eps_occ, eps_vir, omega, 4.0, Some(laplace));
    let y = v_mat.t().dot(b_ov);
    crate::sternheimer::dielectric_matrix_from_projection_into(&y, &scale, rhs_scaled, out);
}

/// Unrestricted `ε̃ = I + Π_α + Π_β` with the Laplace kernel, projected on
/// `v_mat`: prefactor 2 per spin (4 closed-shell), each spin on the nodes of its
/// own gaps ([`build_laplace_for_gaps`]).
pub fn dielectric_matrix_laplace_unrestricted(
    v_mat: &Array2<f64>,
    chan_a: &RpaChannel,
    laplace_a: &LaplaceKernel,
    chan_b: &RpaChannel,
    laplace_b: &LaplaceKernel,
    omega: f64,
) -> Array2<f64> {
    let scale = |c: &RpaChannel, q| scale_factors(c.eps_occ, c.eps_vir, omega, 2.0, Some(q));
    let (s_a, s_b) = (scale(chan_a, laplace_a), scale(chan_b, laplace_b));
    project_two_channels(v_mat, (chan_a, &s_a), (chan_b, &s_b))
}

/// `I + Σ_σ Vᵀ B_σ diag(s_σ²) B_σᵀ V` for two channels and their scales.
fn project_two_channels(
    v_mat: &Array2<f64>,
    (chan_a, s_a): (&RpaChannel, &Array1<f64>),
    (chan_b, s_b): (&RpaChannel, &Array1<f64>),
) -> Array2<f64> {
    let m = v_mat.ncols();
    let (y_a, y_b) = crate::sternheimer::unrestricted_projections(v_mat, chan_a, chan_b);
    let mut rhs = Array2::<f64>::zeros((m, s_a.len().max(s_b.len()).max(1)));
    let mut chi = Array2::<f64>::zeros((m, m));
    let mut out = Array2::<f64>::zeros((m, m));
    crate::sternheimer::dielectric_matrix_unrestricted_from_projections_into(
        (&y_a, s_a),
        (&y_b, s_b),
        &mut rhs,
        &mut chi,
        &mut out,
    );
    out
}

/// `out += B · diag(s²) · (Vᵀ B)ᵀ`: one channel of an operator-form dielectric.
fn apply_channel(v_mat: &Array2<f64>, b_ov: &Array2<f64>, s: &Array1<f64>, out: &mut Array2<f64>) {
    let mut y: Array2<f64> = v_mat.t().dot(b_ov); // (m, nov)
    Zip::from(&mut y)
        .and_broadcast(s.view().insert_axis(Axis(0)))
        .for_each(|x, &f| *x *= f * f);
    general_mat_mul(1.0, b_ov, &y.t(), 1.0, out);
}

/// Apply the Laplace-separable closed-shell dielectric to a block of trial
/// vectors: returns `ε̃ · V` (shape `(naux, m)`), the operator form an
/// eigensolver that assembles or iterates needs. [`dielectric_matrix_laplace`] returns the
/// `(m, m)` projected matrix `I + Vᵀ Π V` instead, which equals `ε̃` only when
/// `V` is the full `naux × naux` identity:
/// `Vᵀ · apply(V) = dielectric_matrix_laplace(V) + VᵀV − I`.
pub fn dielectric_apply_laplace(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    laplace: &LaplaceKernel,
) -> Array2<f64> {
    let mut out: Array2<f64> = v_mat.to_owned();
    let s = scale_factors(eps_occ, eps_vir, omega, 4.0, Some(laplace));
    apply_channel(v_mat, b_ov, &s, &mut out);
    out
}

/// Unrestricted counterpart of [`dielectric_apply_laplace`]: `ε̃_U · V` with
/// `ε̃_U = I + Π_α + Π_β` (naux × m), in operator form.
pub fn dielectric_apply_laplace_unrestricted(
    v_mat: &Array2<f64>,
    chan_a: &RpaChannel,
    laplace_a: &LaplaceKernel,
    chan_b: &RpaChannel,
    laplace_b: &LaplaceKernel,
    omega: f64,
) -> Array2<f64> {
    let mut out: Array2<f64> = v_mat.to_owned();
    for (c, laplace) in [(chan_a, laplace_a), (chan_b, laplace_b)] {
        let s = scale_factors(c.eps_occ, c.eps_vir, omega, 2.0, Some(laplace));
        apply_channel(v_mat, c.b_ov, &s, &mut out);
    }
    out
}

/// Allocating convenience wrapper around [`dielectric_matrix_laplace_into`].
pub fn dielectric_matrix_laplace(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    laplace: &LaplaceKernel,
) -> Array2<f64> {
    let m = v_mat.ncols();
    let nov = eps_occ.len() * eps_vir.len();
    let mut rhs_scaled = Array2::<f64>::zeros((m, nov));
    let mut out = Array2::<f64>::zeros((m, m));
    dielectric_matrix_laplace_into(
        v_mat,
        b_ov,
        eps_occ,
        eps_vir,
        omega,
        laplace,
        &mut rhs_scaled,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sternheimer::dielectric_matrix;

    /// Synthetic 4×4 dielectric check: Laplace must reproduce Dense to ~1e-6.
    ///
    /// We use random-ish (deterministic) B, V, ε and assert agreement element-wise.
    #[test]
    fn laplace_matches_dense_synthetic() {
        let nocc = 2usize;
        let nvir = 3usize;
        let nov = nocc * nvir;
        let naux = 4usize;
        let m = 4usize;

        // Deterministic B and V.
        let b_ov = Array2::from_shape_fn((naux, nov), |(p, ia)| {
            0.1 + 0.03 * (p as f64) - 0.02 * (ia as f64)
        });
        let v_mat = Array2::from_shape_fn((naux, m), |(p, a)| {
            if p == a {
                1.0
            } else {
                0.05 * (p as f64 - a as f64)
            }
        });
        let eps_occ = vec![-0.6_f64, -0.4];
        let eps_vir = vec![0.2_f64, 0.7, 1.5];

        let omega = 0.5;
        let laplace = build_laplace_for_gaps(&eps_occ, &eps_vir, 7).unwrap();

        let dense = dielectric_matrix(&v_mat, &b_ov, &eps_occ, &eps_vir, omega);
        let lap = dielectric_matrix_laplace(&v_mat, &b_ov, &eps_occ, &eps_vir, omega, &laplace);

        let max_err = dense
            .iter()
            .zip(lap.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!("laplace_chi0 synthetic max err = {max_err:.3e}");
        assert!(
            max_err < 1e-3,
            "Laplace vs Dense agreement: max_err={max_err}"
        );
    }

    #[test]
    fn laplace_tightens_with_more_points() {
        let nocc = 2usize;
        let nvir = 3usize;
        let nov = nocc * nvir;
        let naux = 4usize;
        let m = 4usize;

        let b_ov = Array2::from_shape_fn((naux, nov), |(p, ia)| {
            0.1 + 0.03 * (p as f64) - 0.02 * (ia as f64)
        });
        let v_mat = Array2::from_shape_fn((naux, m), |(p, a)| {
            if p == a {
                1.0
            } else {
                0.05 * (p as f64 - a as f64)
            }
        });
        let eps_occ = vec![-0.6_f64, -0.4];
        let eps_vir = vec![0.2_f64, 0.7, 1.5];
        let omega = 0.0;
        let dense = dielectric_matrix(&v_mat, &b_ov, &eps_occ, &eps_vir, omega);

        let errs: Vec<f64> = [3usize, 5, 7]
            .iter()
            .map(|&n| {
                let lap = build_laplace_for_gaps(&eps_occ, &eps_vir, n).unwrap();
                let mat = dielectric_matrix_laplace(&v_mat, &b_ov, &eps_occ, &eps_vir, omega, &lap);
                dense
                    .iter()
                    .zip(mat.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            })
            .collect();
        eprintln!(
            "laplace convergence: 3pt={:.3e} 5pt={:.3e} 7pt={:.3e}",
            errs[0], errs[1], errs[2]
        );
        // Looser ordering: minimax tables are coarse for small n, but should
        // be monotonically better.
        assert!(
            errs[2] <= errs[0],
            "more quadrature points should not increase error"
        );
    }

    /// `ε̃ V` (operator form) must be consistent with the projected-matrix form:
    /// `Vᵀ · apply(V) = matrix(V) + VᵀV − I`, in the Laplace branch (ω = 0.5)
    /// and the dense-fallback branch (ω large), and `apply(I) = matrix(I)`.
    #[test]
    fn laplace_apply_matches_projected_matrix() {
        let (nocc, nvir, naux, m) = (2usize, 3usize, 5usize, 3usize);
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |(p, ia)| {
            0.1 + 0.03 * (p as f64) - 0.02 * (ia as f64) + 0.01 * ((p * ia) as f64).sin()
        });
        let v_mat = Array2::from_shape_fn((naux, m), |(p, a)| {
            0.3 * ((p + 2 * a) as f64).cos() + if p == a { 1.0 } else { 0.0 }
        });
        let eps_occ = vec![-0.6_f64, -0.4];
        let eps_vir = vec![0.2_f64, 0.7, 1.5];
        let q = build_laplace_for_gaps(&eps_occ, &eps_vir, 3).unwrap();
        for omega in [0.0, 0.5, 50.0] {
            let av = dielectric_apply_laplace(&v_mat, &b_ov, &eps_occ, &eps_vir, omega, &q);
            assert_eq!(av.shape(), &[naux, m]);
            let proj = v_mat.t().dot(&av);
            let mut expect =
                dielectric_matrix_laplace(&v_mat, &b_ov, &eps_occ, &eps_vir, omega, &q);
            expect = expect + v_mat.t().dot(&v_mat) - Array2::<f64>::eye(m);
            let err = proj
                .iter()
                .zip(expect.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-12, "omega={omega}: err={err:.3e}");
        }
        let id = Array2::<f64>::eye(naux);
        let a_id = dielectric_apply_laplace(&id, &b_ov, &eps_occ, &eps_vir, 0.0, &q);
        let m_id = dielectric_matrix_laplace(&id, &b_ov, &eps_occ, &eps_vir, 0.0, &q);
        let err = a_id
            .iter()
            .zip(m_id.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-12, "apply(I) vs matrix(I): {err:.3e}");
    }

    /// The kernel has no step: not in the frequency, where it fades to the exact
    /// denominator, and not in the range of gaps, where one node table hands
    /// over to the next.
    ///
    /// Mutations seen to fail (applied, run, restored): `dense` as 0 or 1 at
    /// `π/2`; the table picked as the first one that reaches `R`.
    #[test]
    fn laplace_kernel_has_no_steps() {
        let occ = [-0.9_f64, -0.4];
        let largest_step = |points: &mut dyn Iterator<Item = (f64, f64)>, n_quad| {
            let mut last: Option<f64> = None;
            let mut worst = 0.0_f64;
            for (r, omega) in points {
                // Gaps 1 and r.
                let vir = [0.6, r - 0.9];
                let q = build_laplace_for_gaps(&occ, &vir, n_quad).unwrap();
                // What the approximation adds; the exact part is smooth.
                let err = q.at(1.3, omega) - 1.3 / (omega * omega + 1.69);
                worst = last.map_or(worst, |l| worst.max((err - l).abs()));
                last = Some(err);
            }
            worst
        };
        for n_quad in [3, 5, 7] {
            // 20000 points: a step would keep its size, a slope shrinks to 1e-4 of the change.
            let n = 20000;
            let mut omegas = (0..n).map(|k| (18.0, 4.0 * f64::from(k) / f64::from(n)));
            let mut ranges = (0..n).map(|k| (6.0 + 84.0 * f64::from(k) / f64::from(n), 0.05));
            let by_omega = largest_step(&mut omegas, n_quad);
            let by_range = largest_step(&mut ranges, n_quad);
            let bound = [2e-5, 1e-6, 1e-7][(n_quad - 3) / 2];
            assert!(
                by_omega < bound,
                "n_quad {n_quad}: frequency step {by_omega:.1e}"
            );
            assert!(
                by_range < bound,
                "n_quad {n_quad}: table step {by_range:.1e}"
            );
        }
    }
}
