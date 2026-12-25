//! Contour deformation (CD): Σ_c on the real axis with no analytic
//! continuation, for [`QpContinuation::Contour`].
//!
//! The derivation, its proofs and the measurements behind the choices here
//! are book section `continuation-and-qp-equation-contour-deformation`
//! (`book/src/20-gw-bse/05-continuation-and-qp-equation.md`) and
//! `scripts/gw_contour_deformation_sympy.py`. In short, at a real energy `x`
//!
//! ```text
//! Σ_c,p(x) = I_p(x) + R_p(x),
//! R_p(x)  =  Σ_{a virtual, ε_a < x} W_pa(x − ε_a)  −  Σ_{i occupied, ε_i > x} W_pi(ε_i − x),
//! ```
//!
//! where `I_p(x)` is the imaginary-axis integral of
//! [`crate::sigma::sigma_c_at_z_product`] evaluated AT the real energy (one
//! product-integration kernel, `crate::sigma::product_kernel_term`, serves
//! both) and `W_pq(ν)` is the screened element at the real frequency `ν`.
//! Occupation is by index, so a crossing of QP energies in evGW is handled
//! as the propagator defines it.
//!
//! The real-frequency W is the same PDEP-basis object the imaginary-axis
//! code builds, at a signed `s = ν²` instead of `−ω²`:
//!
//! ```text
//! ε̃(s) = I + c Σ_ia Y_ia Y_iaᵀ Δ_ia / (Δ_ia² − s),   W_pq(ν) = M_pqᵀ [ε̃(ν²)⁻¹ − I] M_pq,
//! ```
//!
//! with `Y_ia = M_ia` the occupied–virtual block of the projected tensor
//! `m_proj` (the same modes, so the same truncation `trunc_thresh` as the
//! imaginary-axis W), `c = 4` closed shell and `2` per spin. Every
//! [`ContourScreen`] checks this construction against the PDEP's own
//! `ε̃(iω_k)⁻¹ − I` before it is used.
//!
//! The QP equation is solved by the Newton iteration and root scan every
//! continuation shares (`crate::sigma::qp_newton`,
//! `crate::sigma::qp_root_brackets`); a root is accepted when its weight
//! exceeds one half ([`QP_MIN_WEIGHT`]).
//!
//! The default, [`QpContinuation::Contour`], solves every state by contour
//! deformation. Under [`QpContinuation::Hybrid`] a state keeps the
//! Thiele–Padé continuation when its mean-field energy lies within
//! [`CD_WINDOW_HA`] of `ε_F` and the fit's own amplification of node noise
//! (`crate::pade::PadeCF::node_sensitivity`) is at most
//! [`CD_MAX_AMPLIFICATION`]; every other state is solved by contour
//! deformation.

use crate::pade::PadeCF;
use crate::sigma::{
    bisect_root, product_kernel_term, qp_newton, qp_root_brackets, screened_elements,
    ProductQuadrature, QpNewton,
};
use ferric_core::FerricError;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_rpa::DielectricNodes;
use ndarray::{s, Array1, Array2, Array3, ArrayView1, ArrayView2, Axis};
use num_complex::Complex64;
use std::cell::{Cell, RefCell};

/// How Σ_c(ω) is obtained on the real axis for the QP equation
/// (`GwConfig::qp_continuation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QpContinuation {
    /// Thiele–Padé inside the conditioned region, contour deformation
    /// outside it: a state is solved by contour deformation when
    /// `|ε_p − ε_F| > CD_WINDOW_HA` or when the Padé root's amplification of
    /// node noise exceeds [`CD_MAX_AMPLIFICATION`]. The measurements behind
    /// both thresholds are in book section
    /// `continuation-and-qp-equation-contour-deformation`. The gate measures
    /// how the fit amplifies noise, not its bias: on KS references in-window
    /// Thiele roots are off by up to 8.9e-3 Ha and the gate catches 7 of the
    /// 22 states off by more than 1 meV.
    Hybrid,
    /// Thiele–Padé continuation of Σ_c(ε_F + iω) from 18 imaginary-axis
    /// nodes (PySCF `gw_ac`) for every state.
    Pade,
    /// Contour deformation with the real-frequency W ([`crate::contour`])
    /// for every state (the default): within 3e-9 Ha of the exact real-axis
    /// roots on the validation sets, HF and KS references alike.
    #[default]
    Contour,
}

impl QpContinuation {
    /// Parse a config/keyword value: `"hybrid"`, `"pade"` or `"contour"`
    /// (case-insensitive). Anything else is an error.
    pub fn parse(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "pade" => Ok(Self::Pade),
            "contour" => Ok(Self::Contour),
            other => Err(FerricError::General(format!(
                "unknown GW qp_continuation {other:?}: expected \"hybrid\", \"pade\" or \"contour\""
            ))),
        }
    }

    /// The config spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Pade => "pade",
            Self::Contour => "contour",
        }
    }

    /// Whether a state may be solved by contour deformation, so the driver
    /// needs the real-frequency screening (and the occupied rows of the
    /// projected tensor it is built from).
    pub fn may_use_contour(self) -> bool {
        self != Self::Pade
    }
}

/// [`QpContinuation::Hybrid`]: states whose mean-field energy lies farther
/// than this (Ha) from `ε_F` are solved by contour deformation. The largest
/// distance below which every measured state's Padé amplification stayed
/// below [`CD_MAX_AMPLIFICATION`] was 0.646 Ha; this rounds it down.
pub const CD_WINDOW_HA: f64 = 0.6;

/// [`QpContinuation::Hybrid`]: a Padé root whose rms response to unit
/// relative node noise (`A = |Z|·(½Σ_k|g_k f_k|²)^{1/2}`) exceeds this is
/// replaced by contour deformation. `τ/u` with `τ = 1e-9` Ha (one decade
/// below the tightest QP comparison in the suite) and `u = 1e-15` (the
/// relative node noise between equivalent builds).
pub const CD_MAX_AMPLIFICATION: f64 = 1e6;

/// The amplification `A = |Z|·(½Σ_k|g_k f_k|²)^{1/2}` of the Padé root `x`
/// (book equation `gw-cd-gate`): the rms response of the QP energy to a
/// circular complex relative perturbation of unit size of every node value
/// `f`, with `g_k = ∂C(x)/∂f_k` ([`PadeCF::node_sensitivity`]) and `Z` the
/// fraction's own weight at `x` (central difference, `h = 1e-6` Ha, as the
/// prototype). `|Z|`, where the prototype used `Z`: a root of negative
/// slope is no better conditioned. Non-finite counts as unbounded.
pub(crate) fn pade_amplification(pade: &PadeCF, f: &[Complex64], x: f64) -> f64 {
    let g = PadeCF::node_sensitivity(&pade.z, f, Complex64::new(x, 0.0));
    let h = 1e-6;
    let d = (pade.eval(Complex64::new(x + h, 0.0)) - pade.eval(Complex64::new(x - h, 0.0))).re
        / (2.0 * h);
    let z = 1.0 / (1.0 - d);
    let s: f64 = g.iter().zip(f).map(|(gk, fk)| (gk * fk).norm_sqr()).sum();
    let a = z.abs() * (0.5 * s).sqrt();
    if a.is_finite() {
        a
    } else {
        f64::INFINITY
    }
}

/// Default cap on real-frequency W evaluations per QP state under
/// [`QpContinuation::Contour`] (`GwConfig::contour_max_w_evals`).
///
/// One evaluation is one `ε̃(ν)` build, LU and solve: the cost of one
/// frequency of the imaginary-axis W. A state solved by Newton costs about
/// `(Newton steps + 2) × n_cross` evaluations, `n_cross` the propagator
/// energies between the state and its root (prototype median 12–35 per
/// state within 0.6 Ha of ε_F); the root scan costs about
/// [`CONTOUR_ROOT_SAMPLES`]` × n_cross` more. A state that reaches the cap is
/// reported unconverged (`qp_converged = false`), never as a converged
/// number.
pub const DEFAULT_CONTOUR_MAX_W_EVALS: usize = 20_000;

/// A root with weight `Z > 1/2` is the quasiparticle. The weights of all
/// roots of the QP equation of a pole-sum Σ_c sum to one (they are the
/// squared first components of the normalized eigenvectors of the upfolded
/// Hermitian problem), so at most one root can exceed one half, and that
/// root has the largest weight. A Newton root that passes needs no scan.
pub const QP_MIN_WEIGHT: f64 = 0.5;

/// Samples of the contour root scan over `ε_mf + Δ ± 1 Ha` (step 5 mHa).
/// Coarser than the Padé scan's 4001 because every sample costs `n_cross`
/// W evaluations.
pub const CONTOUR_ROOT_SAMPLES: usize = 401;

/// Half-step of the central difference of the imaginary-axis term `I_n(x)`
/// (Ha). Within `2h` of `ε_n` it is one-sided, on the side where the
/// residue is off (`ContourSigma::slope_near_propagator`).
const INTEGRAL_FD_H: f64 = 1e-5;

/// Relative tolerance of the screening check: the same matrix built two
/// ways (PDEP's eigenvectors vs the redressed projection), equal up to
/// rounding.
const SCREENING_CHECK_RTOL: f64 = 1e-8;

/// One spin channel of the screening: the projected tensor (modes × active ×
/// active), the active occupied count, and the orbital energies W was built
/// from (the mean-field ones for G0W0 and evGW₀, the shifted ones for evGW).
#[derive(Clone, Copy)]
pub struct ScreeningChannel<'a> {
    /// `M[(α, r, n)]`, shape `(m_modes, n_rows, n_act)`, rows `0..n_rows`
    /// of the active block (at least every occupied one).
    pub m_proj: &'a Array3<f64>,
    /// Active occupied orbitals of this channel.
    pub n_occ: usize,
    /// Active orbital energies used in W's χ₀ denominators.
    pub eps_w: &'a [f64],
}

impl<'a> ScreeningChannel<'a> {
    /// The channel of `m_proj`, projected from `mo_b`, with W's χ₀ energies
    /// `eps_w`. The occupied–virtual block is read from rows `0..n_occ` of
    /// `m_proj`, so `mo_b` must hold every active occupied row from the
    /// first one on (`run_gw` builds it so whenever the continuation may use
    /// contour deformation); a window that does not is refused.
    pub fn of(
        m_proj: &'a Array3<f64>,
        mo_b: &crate::mo_b::MoB,
        eps_w: &'a [f64],
    ) -> Result<Self, FerricError> {
        if mo_b.rows.start != 0 || mo_b.rows.end < mo_b.n_occ_act {
            return Err(FerricError::General(format!(
                "contour deformation needs the occupied rows 0..{} of the dressed MO tensor, \
                 which holds rows {:?}; build it with every occupied row \
                 (`mo_b::build_window_b` over the frozen core up to the window's end) or \
                 use qp_continuation = \"pade\"",
                mo_b.n_occ_act, mo_b.rows
            )));
        }
        Ok(Self {
            m_proj,
            n_occ: mo_b.n_occ_act,
            eps_w,
        })
    }
}

/// The PDEP-basis dielectric at real (or imaginary) frequency, built from
/// the occupied–virtual block of `m_proj` (module docs).
pub struct RealFreqScreening<'a> {
    chans: Vec<ScreeningChannel<'a>>,
    pref: f64,
    m: usize,
}

impl<'a> RealFreqScreening<'a> {
    /// Closed shell: one channel, `c = 4`.
    pub fn closed_shell(ch: ScreeningChannel<'a>) -> Self {
        Self::new(vec![ch], 4.0)
    }

    /// Spin-unrestricted: both channels, `c = 2` each (ε̃ = I + Π_α + Π_β).
    pub fn unrestricted(a: ScreeningChannel<'a>, b: ScreeningChannel<'a>) -> Self {
        Self::new(vec![a, b], 2.0)
    }

    fn new(chans: Vec<ScreeningChannel<'a>>, pref: f64) -> Self {
        let m = chans[0].m_proj.shape()[0];
        Self { chans, pref, m }
    }

    /// `ε̃(s) = I + c Σ_ia Y_ia Y_iaᵀ Δ_ia/(Δ_ia² − s)`, `s = ν²` (`−ω²` on
    /// the imaginary axis). One GEMM of inner dimension `n_vir` per occupied
    /// orbital and channel.
    fn dielectric(&self, s: f64) -> Array2<f64> {
        let mut eps = Array2::<f64>::eye(self.m);
        for ch in &self.chans {
            // Columns run over every active MO; rows may be a window from 0.
            let n_vir = ch.m_proj.shape()[2] - ch.n_occ;
            let mut scaled = Array2::<f64>::zeros((self.m, n_vir));
            for i in 0..ch.n_occ {
                let y = ch.m_proj.slice(s![.., i, ch.n_occ..]);
                let d: Array1<f64> = (0..n_vir)
                    .map(|a| {
                        let delta = ch.eps_w[ch.n_occ + a] - ch.eps_w[i];
                        self.pref * delta / (delta * delta - s)
                    })
                    .collect();
                ndarray::Zip::from(&mut scaled)
                    .and(&y)
                    .and_broadcast(d.view().insert_axis(Axis(0)))
                    .for_each(|o, &yv, &dv| *o = yv * dv);
                ndarray::linalg::general_mat_mul(1.0, &scaled, &y.t(), 1.0, &mut eps);
            }
        }
        eps
    }

    /// `ε̃(s)⁻¹ − I` (the screening check and its tests).
    pub fn inv_dielectric_minus_identity(&self, s: f64) -> Result<Array2<f64>, FerricError> {
        use ndarray_linalg::Inverse;
        let mut w =
            with_blas_threads(opt_in_blas_threads(), || self.dielectric(s).inv()).map_err(|e| {
                FerricError::Lapack(format!(
                    "contour: PDEP-basis dielectric inversion failed: {e}"
                ))
            })?;
        for d in 0..self.m {
            w[(d, d)] -= 1.0;
        }
        Ok(w)
    }

    /// `(W, dW/dν)` for the screened element `vᵀ[ε̃(ν²)⁻¹ − I]v` at the real
    /// frequency `ν`: `dW/dν = −uᵀ ε̃'(ν) u`, `u = ε̃⁻¹v`, in closed form from
    /// `t_i = Y_iᵀu`. A singular `ε̃` (ν exactly on an RPA pole) gives
    /// non-finite values, which the root scan treats as a pole.
    pub fn screened(&self, nu: f64, v: ArrayView1<f64>) -> (f64, f64) {
        use ndarray_linalg::{FactorizeInto, Solve};
        with_blas_threads(opt_in_blas_threads(), || {
            let s = nu * nu;
            let Ok(lu) = self.dielectric(s).factorize_into() else {
                return (f64::NAN, f64::NAN);
            };
            let Ok(u) = lu.solve(&v.to_owned()) else {
                return (f64::NAN, f64::NAN);
            };
            let w = v.dot(&u) - v.dot(&v);
            let mut quad = 0.0;
            for ch in &self.chans {
                for i in 0..ch.n_occ {
                    let t = ch.m_proj.slice(s![.., i, ch.n_occ..]).t().dot(&u);
                    for (a, &ta) in t.iter().enumerate() {
                        let delta = ch.eps_w[ch.n_occ + a] - ch.eps_w[i];
                        let den = delta * delta - s;
                        quad += self.pref * delta * 2.0 * nu / (den * den) * ta * ta;
                    }
                }
            }
            (w, -quad)
        })
    }

    /// Refuse a screening that is not the W the imaginary axis uses: compare
    /// `ε̃(−ω_k²)⁻¹ − I` with the PDEP's `inv_diel_freq[k]` at the node
    /// nearest `ω = 0.5` Ha. A mismatch means the occupied–virtual block,
    /// the occupied count or the energies passed here are not the ones W was
    /// built from (a frozen core that differs between W and Σ, or the wrong
    /// evGW energies), and CD would then be inconsistent with the rest of
    /// the run.
    pub fn check_against(
        &self,
        inv_diel_freq: &dyn DielectricNodes,
        quad_freqs: &[f64],
    ) -> Result<(), FerricError> {
        let k = (0..quad_freqs.len())
            .min_by(|&a, &b| {
                (quad_freqs[a] - 0.5)
                    .abs()
                    .total_cmp(&(quad_freqs[b] - 0.5).abs())
            })
            .ok_or_else(|| FerricError::General("contour: empty W quadrature".into()))?;
        let w = quad_freqs[k];
        // The check builds the dielectric, factorizes it and holds the inverse:
        // about three m x m matrices beside the live inverse-dielectric stack and
        // the projected tensor. Charge them for the check's duration so an
        // over-budget run stops with the pool's report instead of allocating
        // past it. The QP workers' own gate runs later.
        let _charge = ferric_core::memory::pool::reserve_global(
            "GW contour screening check (3 x m_modes^2)",
            self.m.saturating_mul(self.m).saturating_mul(3 * 8),
        )?;
        let mine = self.inv_dielectric_minus_identity(-w * w)?;
        let node = inv_diel_freq.node(k)?;
        let theirs = node.view();
        let scale = theirs
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let dev = (&mine - &theirs).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if !(dev <= SCREENING_CHECK_RTOL * scale) {
            return Err(FerricError::General(format!(
                "contour: the real-frequency screening does not reproduce the PDEP W at \
                 ω = {w:.4} Ha (max |Δ| = {dev:.2e}, scale {scale:.2e}); the projected \
                 occupied–virtual block or its energies do not match W's"
            )));
        }
        Ok(())
    }
}

/// Everything a contour QP sweep shares across its states: the checked
/// real-frequency screening, the product rule for `I_p`, the per-state
/// evaluation cap and the Newton damping.
pub struct ContourScreen<'a> {
    scr: RealFreqScreening<'a>,
    pq: ProductQuadrature,
    cap: usize,
    damp: f64,
    n_occ: Vec<usize>,
    mode: QpContinuation,
}

/// The product rule contour deformation needs, or the error naming the
/// continuation that asked for it.
fn product_quadrature(
    mode: QpContinuation,
    quad_freqs: &[f64],
    quad_weights: &[f64],
) -> Result<ProductQuadrature, FerricError> {
    ProductQuadrature::from_scaled_gauss_legendre(quad_freqs, quad_weights).ok_or_else(|| {
        FerricError::General(format!(
            "qp_continuation = \"{}\" needs a scaled Gauss–Legendre W quadrature \
             ([rpa] quadrature = \"gauss-legendre\" or \"minimax\"); with another \
             quadrature set qp_continuation = \"pade\"",
            mode.as_str()
        ))
    })
}

impl<'a> ContourScreen<'a> {
    /// Build and check (see [`RealFreqScreening::check_against`]). Contour
    /// deformation needs the product rule, so a W quadrature that is not a
    /// scaled Gauss–Legendre rule is refused.
    pub fn new(
        scr: RealFreqScreening<'a>,
        inv_diel_freq: &dyn DielectricNodes,
        quad_freqs: &[f64],
        quad_weights: &[f64],
        max_w_evals: usize,
        newton_damp: f64,
    ) -> Result<Self, FerricError> {
        let pq = product_quadrature(QpContinuation::Contour, quad_freqs, quad_weights)?;
        scr.check_against(inv_diel_freq, quad_freqs)?;
        let n_occ = scr.chans.iter().map(|c| c.n_occ).collect();
        Ok(Self {
            scr,
            pq,
            cap: max_w_evals,
            damp: newton_damp,
            n_occ,
            mode: QpContinuation::Contour,
        })
    }

    /// `Some` checked screening when `cfg` may use contour deformation,
    /// `None` for Padé. `scr` is only called then, and after the W quadrature
    /// has been checked: [`QpContinuation::Hybrid`] and
    /// [`QpContinuation::Contour`] both refuse a quadrature that is not scaled
    /// Gauss–Legendre (`[rpa] quadrature = "chebyshev-tan"`). A hybrid run is
    /// never turned into a Padé run behind the user's back.
    pub(crate) fn for_config(
        cfg: &crate::GwConfig,
        scr: impl FnOnce() -> Result<RealFreqScreening<'a>, FerricError>,
        inv_diel_freq: &dyn DielectricNodes,
        quad_freqs: &[f64],
        quad_weights: &[f64],
    ) -> Result<Option<Self>, FerricError> {
        let mode = cfg.qp_continuation;
        if !mode.may_use_contour() {
            return Ok(None);
        }
        product_quadrature(mode, quad_freqs, quad_weights)?;
        let mut screen = Self::new(
            scr()?,
            inv_diel_freq,
            quad_freqs,
            quad_weights,
            cfg.contour_max_w_evals,
            cfg.qp_newton_damp,
        )?;
        screen.mode = mode;
        Ok(Some(screen))
    }

    /// The handle for solving states of spin channel `i` (0 closed shell;
    /// 0 α, 1 β unrestricted).
    pub fn channel(&self, i: usize) -> ContourChannel<'_, 'a> {
        ContourChannel {
            screen: self,
            n_occ: self.n_occ[i],
        }
    }

    /// Bytes one QP worker holds while evaluating W(ν), for the sweep's
    /// memory charge ([`crate::budget::contour_worker_scratch_bytes`]).
    pub fn worker_scratch_bytes(&self) -> usize {
        let n_vir = self
            .scr
            .chans
            .iter()
            .map(|c| c.m_proj.shape()[2] - c.n_occ)
            .max()
            .unwrap_or(0);
        crate::budget::contour_worker_scratch_bytes(self.scr.m, n_vir)
    }
}

/// Per-worker contour scratch of an optional screen (0 for Padé).
pub(crate) fn worker_scratch_of(screen: Option<&ContourScreen<'_>>) -> usize {
    screen.map_or(0, ContourScreen::worker_scratch_bytes)
}

/// [`ContourScreen`] for one spin channel.
#[derive(Clone, Copy)]
pub struct ContourChannel<'s, 'a> {
    screen: &'s ContourScreen<'a>,
    n_occ: usize,
}

impl<'s, 'a> ContourChannel<'s, 'a> {
    /// [`ContourScreen::worker_scratch_bytes`] of the screen.
    pub fn worker_scratch_bytes(&self) -> usize {
        self.screen.worker_scratch_bytes()
    }

    /// The continuation the screen was built for: [`QpContinuation::Hybrid`]
    /// or [`QpContinuation::Contour`].
    pub fn mode(&self) -> QpContinuation {
        self.screen.mode
    }

    /// The handle for one state: row `row` of the projected tensor `m_proj`
    /// (the vectors `M_pn` of the residues).
    pub(crate) fn state<'v>(self, m_proj: &'v Array3<f64>, row: usize) -> StateContour<'v, 's, 'a> {
        StateContour {
            ch: self,
            v: m_proj.index_axis(Axis(1), row),
        }
    }

    /// `(Σ_c(x), dΣ_c/dx)` of active state `m_loc` at the real energy `x`
    /// by contour deformation, with propagator energies `eps` (the active
    /// block). A stable test hook, like [`crate::sigma::sigma_c_at_z`]: it
    /// lets a test compare the contour Σ_c directly with an exact pole sum.
    /// Errors when the evaluation cap is reached.
    pub fn sigma_c_at(
        &self,
        m_loc: usize,
        x: f64,
        m_proj: &Array3<f64>,
        inv_diel_freq: &dyn DielectricNodes,
        eps: &[f64],
    ) -> Result<(f64, f64), FerricError> {
        let w_nk = screened_elements(m_loc, m_proj, inv_diel_freq)?;
        let st = self.state(m_proj, m_loc);
        ContourSigma::new(&w_nk, st, eps)
            .value_slope(x)
            .map_err(|BudgetSpent| FerricError::General("contour: W-evaluation cap reached".into()))
    }
}

/// [`ContourChannel`] for one state: its row of the projected tensor.
#[derive(Clone, Copy)]
pub(crate) struct StateContour<'v, 's, 'a> {
    pub(crate) ch: ContourChannel<'s, 'a>,
    v: ArrayView2<'v, f64>,
}

impl StateContour<'_, '_, '_> {
    /// Whether a state at mean-field energy `eps_m_mf` goes to contour
    /// deformation before any Padé fit: always under
    /// [`QpContinuation::Contour`], outside [`CD_WINDOW_HA`] of `ef` under
    /// [`QpContinuation::Hybrid`].
    pub(crate) fn skips_pade(&self, eps_m_mf: f64, ef: f64) -> bool {
        match self.ch.mode() {
            QpContinuation::Contour => true,
            _ => !((eps_m_mf - ef).abs() <= CD_WINDOW_HA),
        }
    }
}

/// The evaluation budget of a state ran out.
#[derive(Debug)]
pub(crate) struct BudgetSpent;

/// What the contour Σ_c of one state needs: the imaginary-axis elements for
/// `I_p`, the projected vectors `M_pn` for `R_p`, the propagator, and the
/// evaluation budget.
pub(crate) struct ContourSigma<'w, 'v, 's, 'a> {
    w_nk: &'w Array2<f64>,
    v: ArrayView2<'v, f64>,
    eps: &'w [f64],
    ch: ContourChannel<'s, 'a>,
    evals: Cell<usize>,
    /// `c_n = W̃(i0) − W(0)` per propagator state, filled on first use
    /// ([`Self::residue_offset`]).
    offsets: RefCell<Vec<Option<f64>>>,
}

impl<'w, 'v, 's, 'a> ContourSigma<'w, 'v, 's, 'a> {
    /// `w_nk`: the state's screened elements at the W nodes
    /// (`crate::sigma::screened_elements`), the same ones the Padé path
    /// samples from.
    pub(crate) fn new(w_nk: &'w Array2<f64>, st: StateContour<'v, 's, 'a>, eps: &'w [f64]) -> Self {
        Self {
            w_nk,
            v: st.v,
            eps,
            ch: st.ch,
            evals: Cell::new(0),
            offsets: RefCell::new(vec![None; eps.len()]),
        }
    }

    /// `c_n = W̃_pn(i0) − W_pn(0)`: the product rule's interpolant of
    /// `W(iω)` at `ω = 0` minus the real-frequency `W(0)`. `I_n` jumps by
    /// `−W̃(i0)` at `x = ε_n` while the residue switches on with `W(0)`, so
    /// each residue carries `c_n` to make `Σ_c(x)` continuous there. The
    /// offset is the interpolation error of `W` at `ω = 0` (1e-13 Ha at 100
    /// nodes, ~1e-5 at 8 to 16); without it a root at `ε_n`, which evGW
    /// reaches by self-consistency, would be a jump of that size rather than
    /// a zero of the QP equation. One `W(0)` build per state `n`.
    fn residue_offset(&self, n: usize) -> Result<f64, BudgetSpent> {
        if let Some(c) = self.offsets.borrow()[n] {
            return Ok(c);
        }
        let (w0, _) = self.w_real(n, 0.0)?;
        let c = self.interpolated_w0(n) - w0;
        self.offsets.borrow_mut()[n] = Some(c);
        Ok(c)
    }

    fn w_real(&self, n: usize, nu: f64) -> Result<(f64, f64), BudgetSpent> {
        let k = self.evals.get();
        if k >= self.ch.screen.cap {
            return Err(BudgetSpent);
        }
        self.evals.set(k + 1);
        Ok(self.ch.screen.scr.screened(nu, self.v.column(n)))
    }

    /// `I_n(x)`, the imaginary-axis term of propagator state `n` at real `x`
    /// (`x ≠ ε_n`).
    fn integral(&self, n: usize, x: f64) -> f64 {
        let p = self.w_nk.row(n);
        let a = Complex64::new(x - self.eps[n], 0.0);
        let t = product_kernel_term(
            &self.ch.screen.pq,
            p.as_slice().expect("w_nk rows are contiguous"),
            a,
        );
        -t.re / std::f64::consts::PI
    }

    /// `W̃_pn(i0)`, the product rule's interpolant at `ω = 0`.
    fn interpolated_w0(&self, n: usize) -> f64 {
        self.ch.screen.pq.value_at_zero_frequency(
            self.w_nk
                .row(n)
                .as_slice()
                .expect("w_nk rows are contiguous"),
        )
    }

    /// Term `n` of Σ_c(x), `I_n + R_n`, the residue with its offset
    /// [`Self::residue_offset`]. At `x = ε_n` exactly it is the one-sided
    /// limit `±W̃_pn(i0)/2` (+ virtual, − occupied): `I_n` tends to
    /// `∓W̃(i0)/2` from the two sides and the residue switches on with
    /// `W(0) + c_n = W̃(i0)`, so both sides meet there (claim CD3 of the
    /// sympy script, for the exact `W`).
    fn term(&self, n: usize, x: f64) -> Result<f64, BudgetSpent> {
        let a = x - self.eps[n];
        let occ = n < self.ch.n_occ;
        if a == 0.0 {
            let w0 = self.interpolated_w0(n);
            return Ok(if occ { -0.5 * w0 } else { 0.5 * w0 });
        }
        let mut val = self.integral(n, x);
        if !occ && a > 0.0 {
            val += self.w_real(n, a)?.0 + self.residue_offset(n)?;
        } else if occ && a < 0.0 {
            val -= self.w_real(n, -a)?.0 + self.residue_offset(n)?;
        }
        Ok(val)
    }

    /// Slope of term `n` at `a = x − ε_n`, `|a| < 2h`. The exact term is
    /// smooth through `ε_n`, but the product rule's `I_n` jumps there by its
    /// interpolant's error in `W(i0)` (about the imaginary-axis quadrature
    /// error, 1e-6 Ha at 40 nodes), which a difference across `ε_n` turns
    /// into a slope error of jump / 2h. So the slope is taken on the side
    /// where the residue is off (`x < ε_n` for a virtual `n`, `x > ε_n` for
    /// an occupied one), where the term is `I_n` alone: the quadratic
    /// through `I_n` at `a = σh, 2σh, 3σh`, differentiated at `a`.
    fn slope_near_propagator(&self, n: usize, a: f64) -> f64 {
        let h = INTEGRAL_FD_H;
        let sigma = if n < self.ch.n_occ { 1.0 } else { -1.0 };
        let e = self.eps[n];
        let f = |k: f64| self.integral(n, e + sigma * k * h);
        let (f1, f2, f3) = (f(1.0), f(2.0), f(3.0));
        let t = a / (sigma * h);
        let df_dt = (f2 - f1) + 0.5 * (2.0 * t - 3.0) * (f3 - 2.0 * f2 + f1);
        df_dt / (sigma * h)
    }

    /// `(Σ_c(x), dΣ_c/dx)`. The residue slope is analytic; the slope of
    /// `I_n` is a central difference (one-sided within `2h` of `ε_n`,
    /// [`Self::slope_near_propagator`]).
    pub(crate) fn value_slope(&self, x: f64) -> Result<(f64, f64), BudgetSpent> {
        let h = INTEGRAL_FD_H;
        let (mut val, mut slope) = (0.0, 0.0);
        for n in 0..self.eps.len() {
            let a = x - self.eps[n];
            let occ = n < self.ch.n_occ;
            if a.abs() < 2.0 * h {
                val += self.term(n, x)?;
                slope += self.slope_near_propagator(n, a);
                continue;
            }
            val += self.integral(n, x);
            slope += (self.integral(n, x + h) - self.integral(n, x - h)) / (2.0 * h);
            if !occ && a > 0.0 {
                let (w, dw) = self.w_real(n, a)?;
                val += w + self.residue_offset(n)?;
                slope += dw;
            } else if occ && a < 0.0 {
                // d/dx[−W(ε_i − x)] = +W'(ε_i − x).
                let (w, dw) = self.w_real(n, -a)?;
                val -= w + self.residue_offset(n)?;
                slope += dw;
            }
        }
        Ok((val, slope))
    }
}

/// The QP solve of one state by contour deformation: the shared Newton
/// iteration from the linearized start, its root accepted when its weight
/// exceeds [`QP_MIN_WEIGHT`]. Otherwise the shared root scan over
/// `ε_mf + Δ ± 1 Ha` at [`CONTOUR_ROOT_SAMPLES`] points, brackets refined in
/// order of increasing secant slope (largest weight first) until one has
/// `Z > 1/2`; that root is unique, so the first one found is the answer.
///
/// Returns `(ε_qp, Σ_c(ε_qp), Z(ε_mf) clamped, converged)` with the same
/// meaning as the Padé path. `converged = false` when no root of weight
/// above one half was found (the state is not quasiparticle-like) or the
/// evaluation cap was reached; `ε_qp` is then the Newton iterate and Σ_c the
/// value there (NaN when the cap left it unevaluated).
pub(crate) fn solve_qp_contour(
    w_nk: &Array2<f64>,
    st: StateContour<'_, '_, '_>,
    eps_m_mf: f64,
    eps_prop: &[f64],
    static_shift: f64,
) -> (f64, f64, f64, bool) {
    let ch = st.ch;
    let cs = ContourSigma::new(w_nk, st, eps_prop);
    let Ok(QpNewton {
        eps: x_newton,
        z_renorm,
        converged,
    }) = qp_newton(
        |x| cs.value_slope(x),
        eps_m_mf,
        static_shift,
        ch.screen.damp,
    )
    else {
        return (eps_m_mf, f64::NAN, 1.0, false);
    };
    let Ok((sc_newton, d_newton)) = cs.value_slope(x_newton) else {
        return (x_newton, f64::NAN, z_renorm, false);
    };
    if converged && 1.0 / (1.0 - d_newton) > QP_MIN_WEIGHT {
        return (x_newton, sc_newton, z_renorm, true);
    }
    match contour_root_scan(&cs, eps_m_mf + static_shift) {
        Ok(Some((root, sc))) => (root, sc, z_renorm, true),
        Ok(None) | Err(BudgetSpent) => (x_newton, sc_newton, z_renorm, false),
    }
}

/// The root of weight above one half in `c ± 1 Ha`, with Σ_c there.
fn contour_root_scan(
    cs: &ContourSigma<'_, '_, '_, '_>,
    c: f64,
) -> Result<Option<(f64, f64)>, BudgetSpent> {
    let f = |x: f64| cs.value_slope(x).map(|(v, _)| x - c - v);
    let mut brackets = qp_root_brackets(f, c, CONTOUR_ROOT_SAMPLES)?;
    // f' = 1/Z at a root, so a root of positive weight has f rising through
    // zero, and a larger weight a smaller slope.
    brackets.retain(|&(_, _, fa, fb)| fa < 0.0 && fb > 0.0);
    let secant = |&(a, b, fa, fb): &(f64, f64, f64, f64)| (fb - fa) / (b - a);
    brackets.sort_by(|p, q| secant(p).total_cmp(&secant(q)));
    for (a, b, fa, _) in brackets {
        let root = bisect_root(f, (a, b, fa))?;
        let (sc, d) = cs.value_slope(root)?;
        if 1.0 / (1.0 - d) > QP_MIN_WEIGHT {
            return Ok(Some((root, sc)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sigma::ProductQuadrature;

    /// A Σ_c-like pole sum with 40 real poles on both sides of `ε_F`. Many
    /// more poles than nodes, so the Thiele recursion does not terminate
    /// (a rational function of low degree interpolated by more nodes makes
    /// its later coefficients 0/0 rounding noise).
    fn model(z: Complex64) -> Complex64 {
        (0..40)
            .map(|j| {
                let t = j as f64;
                let p = if j % 2 == 0 {
                    -0.6 - 0.11 * t
                } else {
                    0.4 + 0.13 * t
                };
                let r = 0.02 + 0.01 * (t * 0.7).sin().abs();
                Complex64::new(r, 0.0) / (z - Complex64::new(p, 0.0))
            })
            .sum()
    }

    /// The root of `x − c − Re C(x)` from `x0` (Newton, central slope).
    fn root(pade: &PadeCF, c: f64, x0: f64) -> f64 {
        let mut x = x0;
        for _ in 0..60 {
            let h = 1e-6;
            let f = x - c - pade.eval(Complex64::new(x, 0.0)).re;
            let d = (pade.eval(Complex64::new(x + h, 0.0)) - pade.eval(Complex64::new(x - h, 0.0)))
                .re
                / (2.0 * h);
            let step = f / (1.0 - d);
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        x
    }

    /// `pade_amplification` against an independent route: refit the
    /// fraction with each node value perturbed by `h·f_k` and by `i·h·f_k`,
    /// re-solve the QP root, and form the rms response to circular complex
    /// relative noise, `(Σ_k (δx_k,re² + δx_k,im²) / 2h²)^{1/2}`. That is the
    /// quantity the gate's `A` stands for (book equation `gw-cd-gate`);
    /// dropping the ½, or `Z`, changes `A` by √2 or by `1/Z` ≠ 1 here.
    /// Measured 2026-12-08: relative difference ~1e-6 (the refit route's own
    /// O(h) and rounding); bar 1e-3.
    #[test]
    fn pade_amplification_matches_refit_response() {
        let ef = -0.1;
        // 8 nodes: at 18 the f64 refit is not linear in a 1e-9 relative
        // step for every node (a perturbed node moves a near-cancelling
        // pole–zero pair of the fraction; the forward-mode g_k there equals a
        // 60-digit central difference, the f64 refit does not), so the
        // independent route needs a fraction whose refit is smooth.
        let z: Vec<Complex64> = (0..8)
            .map(|k| Complex64::new(ef, 0.05 * 1.8f64.powi(k)))
            .collect();
        let f: Vec<Complex64> = z.iter().map(|&zk| model(zk)).collect();
        let pade = PadeCF::fit(z.clone(), &f).unwrap();
        let c = -0.3;
        let x = root(&pade, c, c);
        let a = pade_amplification(&pade, &f, x);
        let h = 1e-7;
        let mut var = 0.0;
        for k in 0..f.len() {
            for xi in [Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)] {
                let mut fp = f.clone();
                fp[k] += f[k] * xi * h;
                let xp = root(&PadeCF::fit(z.clone(), &fp).unwrap(), c, x);
                var += (xp - x).powi(2);
            }
        }
        let a_ref = (var / (2.0 * h * h)).sqrt();
        let rel = (a - a_ref).abs() / a_ref;
        eprintln!("A = {a:.6e}, refit route {a_ref:.6e}, rel {rel:.2e}, root {x:.8}");
        assert!(a > 0.0 && a.is_finite());
        assert!(
            rel < 1e-3,
            "A {a:.6e} vs refit route {a_ref:.6e} (rel {rel:.2e})"
        );
    }

    /// The identity behind `ContourSigma::residue_offset`: the product-rule
    /// `I_n(x) = −Re(product_kernel_term)/π` jumps by `−P(−1)`
    /// (`value_at_zero_frequency`) as `x` crosses `ε_n`, and tends to
    /// `∓P(−1)/2` from the two sides. Random node values at 12 and 40 nodes.
    /// The one-sided values approach their limits like `a·ln|a|` (the kernel
    /// against a smooth `P`), so the test asserts the approach: the error at
    /// `a = ±1e-12` is below 1e-7 relative and below the error at `±1e-10`.
    /// Measured 2026-12-08 (jump): 1.8e-8 → 2.3e-10 (n = 12), 1.6e-7 →
    /// 2.1e-9 (n = 40), a factor ~80 per two decades of `a`.
    /// Mutation (2026-12-08): `value_at_zero_frequency` at `x = +1` instead
    /// of `−1` fails at relative error 10. Dropping the offset from the
    /// residues fails `u_gw_ks_shift.rs::evgw0_ks_shift_enters_the_qp_equation`
    /// (residual 3.0e-5 Ha at a root on a propagator energy).
    #[test]
    fn product_rule_jump_at_a_propagator_energy_is_the_interpolant_at_zero() {
        for n in [12usize, 40] {
            let (freqs, weights) = ferric_rpa::quadrature::gauss_legendre_nodes(n, 0.5);
            let pq = ProductQuadrature::from_scaled_gauss_legendre(&freqs, &weights).unwrap();
            let p: Vec<f64> = (0..n)
                .map(|k| -0.3 / (1.0 + freqs[k] * freqs[k]) + 0.01 * ((k * 7 % 5) as f64 - 2.0))
                .collect();
            let i = |a: f64| {
                -product_kernel_term(&pq, &p, Complex64::new(a, 0.0)).re / std::f64::consts::PI
            };
            let w0 = pq.value_at_zero_frequency(&p);
            let errs = |h: f64| {
                let (up, dn) = (i(h), i(-h));
                [
                    (up - dn + w0).abs() / w0.abs(),
                    (up + 0.5 * w0).abs() / w0.abs(),
                    (dn - 0.5 * w0).abs() / w0.abs(),
                ]
            };
            let (coarse, fine) = (errs(1e-10), errs(1e-12));
            eprintln!(
                "n = {n}: rel errors (jump, above, below) at 1e-10 {coarse:?}, at 1e-12 {fine:?}"
            );
            for k in 0..3 {
                assert!(
                    fine[k] < 1e-7,
                    "n = {n}: rel error {:.1e} at a = 1e-12",
                    fine[k]
                );
                assert!(fine[k] < coarse[k], "n = {n}: no approach to the limit");
            }
        }
    }

    /// The config spellings parse case-insensitively; anything else errors.
    #[test]
    fn qp_continuation_parses_strictly() {
        for (s, v) in [
            ("hybrid", QpContinuation::Hybrid),
            ("PADE", QpContinuation::Pade),
            ("Contour", QpContinuation::Contour),
        ] {
            assert_eq!(QpContinuation::parse(s).unwrap(), v);
            assert_eq!(QpContinuation::parse(v.as_str()).unwrap(), v);
        }
        for bad in ["", "padé", "cd", "hybrid ", "auto"] {
            assert!(QpContinuation::parse(bad).is_err(), "{bad:?} accepted");
        }
        assert_eq!(QpContinuation::default(), QpContinuation::Contour);
    }

    /// `hybrid` with a W quadrature that is not scaled Gauss–Legendre is an
    /// error, as `contour` is; it used to warn and run every state by Padé.
    /// The screening is not built (the closure panics if it is called).
    #[test]
    fn a_non_gauss_legendre_quadrature_is_refused_by_hybrid_and_contour() {
        let freqs = [0.1, 0.5, 2.0, 7.0];
        let weights = [1.0; 4];
        for mode in [QpContinuation::Hybrid, QpContinuation::Contour] {
            let cfg = crate::GwConfig {
                qp_continuation: mode,
                ..crate::GwConfig::default()
            };
            let err = ContourScreen::for_config(
                &cfg,
                || panic!("the screening is built after the quadrature is checked"),
                &Vec::new(),
                &freqs,
                &weights,
            )
            .err()
            .expect("a quadrature that is not scaled Gauss-Legendre is an error");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!("qp_continuation = \"{}\"", mode.as_str())),
                "{msg}"
            );
        }
        let pade = crate::GwConfig {
            qp_continuation: QpContinuation::Pade,
            ..crate::GwConfig::default()
        };
        let none =
            ContourScreen::for_config(&pade, || unreachable!(), &Vec::new(), &freqs, &weights);
        assert!(none.unwrap().is_none(), "pade needs no contour screening");
    }
}
