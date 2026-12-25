//! Contour deformation (`qp_continuation = "contour"`) against the exact
//! Casida pole sum of the same W, and its conditioning against Padé.
//!
//! H2O / cc-pVDZ (cc-pvdz-ri), RHF, a PDEP truncation
//! (`trunc_thresh = 1e-4`, 60 of 84 modes kept) and a 40-point
//! Gauss–Legendre W rule. The exact reference is built here, independently
//! of `ferric_gw::contour`, from the projected tensor `M` alone: with
//! `K = 2 Y` (`Y` the occupied–virtual block of `M`, modes × ia) and
//! `C = Δ² + Δ^{1/2} KᵀK Δ^{1/2} = Σ_s Ω_s² z_s z_sᵀ`, Woodbury gives
//!
//! ```text
//! W_pq(ν) = vᵀ[ε̃(ν²)⁻¹ − I]v = Σ_s a_s² / (ν² − Ω_s²),  a_s = vᵀ K Δ^{1/2} z_s,
//! Σ_c,p(x) = Σ_n Σ_s a_{pn,s}² / (2Ω_s) / (x − ε_n ± Ω_s)   (+ occupied n, − virtual n),
//! ```
//!
//! valid at any complex frequency or energy. It is the W of the TRUNCATED
//! mode set, so it also proves that contour deformation is consistent with
//! `trunc_thresh` by construction.
//!
//! Tests:
//!
//! * (i) `real_frequency_w_matches_imaginary_axis_and_pole_sum`: the
//!   real-frequency `ε̃(ν)` of `contour` at `s = −ω_k²` equals the PDEP's own
//!   `ε̃(iω_k)⁻¹ − I` at every W node; the pole sum equals both on the
//!   imaginary axis; on the real axis `W(ν)` and the analytic `dW/dν` equal
//!   the pole sum.
//! * (ii) `contour_sigma_c_matches_pole_sum_every_state`: Σ_c(x) and its
//!   slope by contour deformation, for every state, at real energies on both
//!   sides of the gap and exactly on propagator poles (the analytic one-sided
//!   limit), against the exact pole sum. The bar is the product rule's own
//!   error on the imaginary axis (the only approximation in CD is that same
//!   integral), times 10.
//! * (iii) the EXACTNESS ANCHOR,
//!   `contour_qp_roots_are_the_pole_sum_roots_closed_shell` and
//!   `..._open_shell`: at a 100-point W rule (where the product rule, CD's only
//!   approximation, is converged) every QP energy `run_gw` / `run_u_gw`
//!   return under `qp_continuation = "contour"` is the exact root of weight
//!   above one half of the pole-sum QP equation, for every MO of H2O (RHF)
//!   and of OH (UHF, both spins; the pole sum of the spin-summed W, `K_σ =
//!   √2 Y_σ`); a state whose exact equation has no such root must be
//!   reported unconverged. The same runs check the default hybrid gate: each
//!   of its states carries the bits of the Padé run or of the contour run,
//!   the contour bits for every state outside `CD_WINDOW_HA`, and the table
//!   of hybrid/Padé/contour against exact is printed.
//! * (iv) `contour_is_well_conditioned_where_pade_is_not`: a 1e-13 relative
//!   perturbation of the mean-field energies moves every converged contour
//!   QP energy by less than 1e-9 Ha, and the Padé QP energies of the states
//!   far from ε_F by far more.
//!
//! Run: `OPENBLAS_NUM_THREADS=1 cargo test -p ferric-gw --release --test
//! contour_deformation -- --include-ignored --nocapture`

use std::path::PathBuf;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::contour::{ContourScreen, RealFreqScreening, ScreeningChannel};
use ferric_gw::mo_b::MoB;
use ferric_gw::{run_gw, GwConfig, GwMethod, GwResult, QpContinuation};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::{Array1, Array2, Array3};
use ndarray_linalg::{Eigh, UPLO};
use num_complex::Complex64;

const N_QUAD: usize = 40;

/// (i) The same matrix, built from the PDEP eigenvectors and from the
/// redressed projection, and the same W from an LU solve and from an eigh:
/// equal to rounding. Measured 2026-11-29 (H2O): imaginary axis 3.6e-15
/// relative; real axis W 2.0e-13, dW/dν 1.5e-12 relative (κ of ε̃ grows near
/// the poles). The bars are ~100x those.
const TOL_W_IMAG_REL: f64 = 1e-9;
const TOL_W_REAL_REL: f64 = 1e-10;

struct Setup {
    res: GwResult,
    mo_b: MoB,
    m_proj: ferric_gw::cohsex::MProj,
}

fn h2o() -> (Molecule, PreparedBasis, PreparedBasis) {
    let xyz = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules/validation/h2o.xyz");
    let mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    (mol, obs, dfbs)
}

fn pdep_cfg() -> PdepRpaConfig {
    pdep_cfg_n(N_QUAD)
}

fn pdep_cfg_n(n_points: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points,
            u0: 0.5,
        },
        trunc_thresh: 1e-4,
        need_inv_dielectric_freq: true,
        need_eigenvalues_freq: true,
        ..Default::default()
    }
}

fn gw(
    sys: &(Molecule, PreparedBasis, PreparedBasis),
    scf: &ScfResult,
    qp: std::ops::Range<usize>,
    cont: QpContinuation,
) -> GwResult {
    run_gw(
        &sys.0,
        &sys.1,
        &sys.2,
        Operator::coulomb(),
        scf,
        &pdep_cfg(),
        &GwConfig {
            method: GwMethod::G0W0,
            qp_mos: Some(qp),
            ..Default::default()
        }
        .with_qp_continuation(cont),
        None,
    )
    .unwrap()
}

fn rhf(sys: &(Molecule, PreparedBasis, PreparedBasis)) -> ScfResult {
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &sys.1).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10);
    let scf = solve_rhf(
        &ParallelContext::default(),
        &sys.0,
        &sys.1,
        Operator::coulomb(),
        &bounds,
        &cfg,
    )
    .unwrap();
    assert!(scf.converged);
    scf
}

fn setup() -> (Setup, (Molecule, PreparedBasis, PreparedBasis)) {
    let sys = h2o();
    let scf = rhf(&sys);
    let nmo = scf.eps_r().len();
    let res = gw(&sys, &scf, 0..nmo, QpContinuation::Pade);
    let mo_b =
        ferric_gw::mo_b::build_full_b(&sys.0, &sys.1, &sys.2, Operator::coulomb(), &scf, 0, None)
            .unwrap();
    let (v_dressed, _) =
        ferric_gw::w_pdep::redress_with_check(&mo_b.v_inv_sqrt, &res.pdep.eigenpotentials).unwrap();
    let m_proj = ferric_gw::cohsex::project_b_into_pdep(&mo_b, &v_dressed, None).unwrap();
    eprintln!(
        "H2O: {} of {} modes kept at trunc_thresh 1e-4",
        m_proj.shape()[0],
        mo_b.naux
    );
    (Setup { res, mo_b, m_proj }, sys)
}

/// The Casida decomposition of the projected W: `Ω_s` and `B = K Δ^{1/2} Z`
/// (modes × s), so that `a_s = vᵀ B[:, s]`.
struct PoleSum {
    omega: Array1<f64>,
    b: Array2<f64>,
}

impl PoleSum {
    /// Closed shell: `K = 2Y` (`c = 4`).
    fn new(m_proj: &Array3<f64>, n_occ: usize, eps: &[f64]) -> Self {
        Self::of_channels(&[(m_proj, n_occ, eps)], 2.0)
    }

    /// The pole sum of `ε̃ = I + Σ_σ K_σ K_σᵀ Δ_σ/(Δ_σ² − s)` with
    /// `K_σ = k·Y_σ`, all channels' `ia` pairs side by side: `k = 2` closed
    /// shell, `k = √2` per spin unrestricted.
    fn of_channels(chans: &[(&Array3<f64>, usize, &[f64])], kpref: f64) -> Self {
        let m = chans[0].0.shape()[0];
        let nov: usize = chans
            .iter()
            .map(|(mp, no, _)| no * (mp.shape()[2] - no))
            .sum();
        let mut k = Array2::<f64>::zeros((m, nov));
        let mut delta = Array1::<f64>::zeros(nov);
        let mut ia = 0;
        for &(m_proj, n_occ, eps) in chans {
            let n_vir = m_proj.shape()[2] - n_occ;
            for i in 0..n_occ {
                for a in 0..n_vir {
                    delta[ia] = eps[n_occ + a] - eps[i];
                    for al in 0..m {
                        k[(al, ia)] = kpref * m_proj[(al, i, n_occ + a)];
                    }
                    ia += 1;
                }
            }
        }
        let sq = delta.mapv(f64::sqrt);
        let kd = &k * &sq.view().insert_axis(ndarray::Axis(0));
        let mut c = kd.t().dot(&kd);
        for ia in 0..nov {
            c[(ia, ia)] += delta[ia] * delta[ia];
        }
        let (w2, z) = c.eigh(UPLO::Lower).unwrap();
        assert!(w2.iter().all(|&x| x > 0.0), "RPA unstable");
        Self {
            omega: w2.mapv(f64::sqrt),
            b: kd.dot(&z),
        }
    }

    fn amplitudes(&self, v: ndarray::ArrayView1<f64>) -> Array1<f64> {
        self.b.t().dot(&v)
    }

    /// `W(ν)` at complex `ν² = s`.
    fn w(&self, a: &Array1<f64>, s: Complex64) -> Complex64 {
        a.iter()
            .zip(&self.omega)
            .map(|(&x, &o)| x * x / (s - o * o))
            .sum()
    }
}

/// (i)
#[test]
fn real_frequency_w_matches_imaginary_axis_and_pole_sum() {
    let (st, _) = setup();
    let n_occ = st.mo_b.n_occ_act;
    let eps = &st.mo_b.eps_act;
    let scr = RealFreqScreening::closed_shell(ScreeningChannel {
        m_proj: &st.m_proj,
        n_occ,
        eps_w: eps,
    });
    let inv = st.res.pdep.inv_dielectric_freq.as_ref().unwrap();
    let freqs = &st.res.pdep.quad_freqs;
    // Matrix level, every node.
    let mut worst_mat = 0.0f64;
    for (k, &w) in freqs.iter().enumerate() {
        let mine = scr.inv_dielectric_minus_identity(-w * w).unwrap();
        let node = ferric_rpa::DielectricNodes::node(inv, k).unwrap();
        let theirs = node.view();
        let scale = theirs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = (&mine - &theirs).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        worst_mat = worst_mat.max(d / scale);
    }
    eprintln!("(i) eps(-w_k^2)^-1 - I vs PDEP inv_diel_freq: worst rel {worst_mat:.2e}");
    assert!(worst_mat < TOL_W_IMAG_REL);

    let ps = PoleSum::new(&st.m_proj, n_occ, eps);
    let omin = ps.omega[0];
    eprintln!("(i) lowest RPA pole {omin:.6} Ha, {} poles", ps.omega.len());
    // Real frequencies: zero, below the first pole, and mid-way between
    // pairs of poles across the spectrum.
    let mut nus = vec![0.0, 0.3 * omin, 0.9 * omin];
    for s in [0usize, 3, 10, 30, 60, 90] {
        if s + 1 < ps.omega.len() {
            nus.push(0.5 * (ps.omega[s] + ps.omega[s + 1]));
        }
    }
    let (mut worst_iw, mut worst_w, mut worst_dw) = (0.0f64, 0.0f64, 0.0f64);
    let inv = inv.to_matrices().unwrap();
    let n_act = eps.len();
    for (p, n) in [
        (0, 0),
        (n_occ - 1, n_occ - 1),
        (n_occ - 1, n_occ),
        (2, 17),
        (n_act - 1, 3),
    ] {
        let v = st.m_proj.slice(ndarray::s![.., p, n]);
        let a = ps.amplitudes(v);
        let scale = a.iter().map(|x| x * x).sum::<f64>() / (omin * omin);
        for (k, &w) in freqs.iter().enumerate() {
            let exact = ps.w(&a, Complex64::new(-w * w, 0.0)).re;
            let pdep = v.dot(&inv[k].dot(&v));
            worst_iw = worst_iw.max((exact - pdep).abs() / scale);
        }
        for &nu in &nus {
            let (w, dw) = scr.screened(nu, v);
            let s = Complex64::new(nu * nu, 0.0);
            let exact = ps.w(&a, s).re;
            let dexact: f64 = a
                .iter()
                .zip(&ps.omega)
                .map(|(&x, &o)| -2.0 * nu * x * x / (nu * nu - o * o).powi(2))
                .sum();
            let gap = ps
                .omega
                .iter()
                .map(|&o| (o - nu).abs())
                .fold(f64::INFINITY, f64::min);
            let wscale = a.iter().map(|x| x * x).sum::<f64>() / (omin * gap);
            worst_w = worst_w.max((w - exact).abs() / wscale);
            worst_dw = worst_dw.max((dw - dexact).abs() / (wscale / gap));
        }
    }
    eprintln!(
        "(i) pole sum vs PDEP W on the imaginary axis: worst rel {worst_iw:.2e}; \
         real axis W {worst_w:.2e}, dW/dnu {worst_dw:.2e} (relative)"
    );
    assert!(worst_iw < TOL_W_IMAG_REL);
    assert!(worst_w < TOL_W_REAL_REL);
    assert!(worst_dw < TOL_W_REAL_REL);
}

/// The exact Σ_c,p(z) and its derivative from the pole sum.
fn sigma_exact(
    ps: &PoleSum,
    m_proj: &Array3<f64>,
    p: usize,
    z: Complex64,
    eps: &[f64],
    n_occ: usize,
) -> (Complex64, Complex64) {
    let (mut s, mut d) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    for (n, &en) in eps.iter().enumerate() {
        let a = ps.amplitudes(m_proj.slice(ndarray::s![.., p, n]));
        for (&x, &o) in a.iter().zip(&ps.omega) {
            let den = if n < n_occ { z - en + o } else { z - en - o };
            let r = x * x / (2.0 * o);
            s += r / den;
            d -= r / (den * den);
        }
    }
    (s, d)
}

/// (ii)
#[test]
fn contour_sigma_c_matches_pole_sum_every_state() {
    let (st, _) = setup();
    let n_occ = st.mo_b.n_occ_act;
    let eps = &st.mo_b.eps_act;
    let inv = st.res.pdep.inv_dielectric_freq.as_ref().unwrap();
    let pdep = &st.res.pdep;
    let screen = ContourScreen::new(
        RealFreqScreening::closed_shell(ScreeningChannel {
            m_proj: &st.m_proj,
            n_occ,
            eps_w: eps,
        }),
        inv,
        &pdep.quad_freqs,
        &pdep.quad_weights,
        usize::MAX,
        1.0,
    )
    .unwrap();
    let ch = screen.channel(0);
    let ps = PoleSum::new(&st.m_proj, n_occ, eps);
    let pq = ferric_gw::sigma::ProductQuadrature::from_scaled_gauss_legendre(
        &pdep.quad_freqs,
        &pdep.quad_weights,
    )
    .unwrap();
    let ef = 0.5 * (eps[n_occ - 1] + eps[n_occ]);
    let n_act = eps.len();

    // The bar: the product rule's own error on the imaginary axis, the same
    // integral (with the same interpolant of W) that is CD's only
    // approximation, at the 18 Padé support frequencies and every state.
    let (leg, _) = ferric_rpa::quadrature::gauss_legendre_nodes(100, 0.5);
    let mut e_iw = 0.0f64;
    for p in 0..n_act {
        for &w in leg.iter().step_by(6) {
            let z = Complex64::new(ef, w);
            let mine = ferric_gw::sigma::sigma_c_at_z_product(p, z, &st.m_proj, inv, &pq, eps);
            let (exact, _) = sigma_exact(&ps, &st.m_proj, p, z, eps, n_occ);
            e_iw = e_iw.max((mine - exact).norm());
        }
    }
    let bar = 10.0 * e_iw + 1e-12;
    eprintln!("(ii) product rule on the imaginary axis: worst |d| {e_iw:.2e} Ha; bar {bar:.2e}");

    let (mut worst, mut worst_slope, mut n_pts) = (0.0f64, 0.0f64, 0usize);
    let mut worst_slope_on = [0.0f64; 2];
    for p in 0..n_act {
        // Energies around the state itself, across the gap, and exactly on
        // propagator poles (the one-sided limit).
        let mut xs = vec![
            eps[p],
            eps[p] + 0.0123,
            eps[p] - 0.0371,
            ef,
            eps[n_occ - 1],
            eps[n_occ],
        ];
        xs.extend([eps[0], eps[n_act - 1], eps[p] + 0.5, eps[p] - 0.5]);
        for x in xs {
            let (exact, dexact) =
                sigma_exact(&ps, &st.m_proj, p, Complex64::new(x, 0.0), eps, n_occ);
            // Within 1e-3 Ha of a Σ_c pole the pole sum itself loses digits;
            // skip those points.
            let near_pole = eps.iter().enumerate().any(|(n, &en)| {
                ps.omega.iter().any(|&o| {
                    let pole = if n < n_occ { en - o } else { en + o };
                    (x - pole).abs() < 1e-3
                })
            });
            if near_pole {
                continue;
            }
            let (s, d) = ch.sigma_c_at(p, x, &st.m_proj, inv, eps).unwrap();
            let dv = (s - exact.re).abs();
            let ds = (d - dexact.re).abs() / (1.0 + dexact.re.abs());
            worst = worst.max(dv);
            // Within ~1e-3 Ha of a propagator energy the slope of I_n carries
            // the product rule's interpolation error of W(iω) below its
            // first node (measured 2026-11-29: dΣ/dx off by 5.5e-3 on the
            // O 1s state at x = ε_p, by 7e-5 at 1e-3 Ha and 6e-8 at 1e-2 Ha
            // from it; on every other state ≤ 1.3e-4 relative). Reported, not
            // asserted: only the reported Z(ε_mf) uses a slope there.
            let on_prop = eps.iter().any(|&en| (x - en).abs() < 1e-3);
            if on_prop {
                worst_slope_on[usize::from(p > 0)] = worst_slope_on[usize::from(p > 0)].max(ds);
            } else {
                worst_slope = worst_slope.max(ds);
            }
            n_pts += 1;
            assert!(
                dv < bar,
                "state {p} at x = {x:.6}: contour Sigma_c {s:.12} vs exact {:.12} (|d| {dv:.2e} > {bar:.2e})",
                exact.re
            );
        }
    }
    eprintln!(
        "(ii) {n_pts} points: contour Sigma_c vs exact worst |d| {worst:.2e} Ha (bar {bar:.2e}); \
         slope worst rel {worst_slope:.2e} off the propagator energies, on them {:.2e} (O 1s) and \
         {:.2e} (other states)",
        worst_slope_on[0], worst_slope_on[1]
    );
    assert!(n_pts > 5 * n_act, "too few comparison points ({n_pts})");
    // The slope of I_n is a central difference (h = 1e-5): its error is
    // O(h² I''') plus the value error over h.
    assert!(worst_slope < 1e-6, "slope worst rel {worst_slope:.2e}");
}

/// The exact Σ_c of one state as residues: `r[n][s] = a_{pn,s}²/(2Ω_s)`,
/// so that `Σ_c,p(x) = Σ_{n,s} r[n][s] / (x − ε_n ± Ω_s)`.
struct ExactState<'a> {
    r: Vec<Array1<f64>>,
    omega: &'a Array1<f64>,
    eps: &'a [f64],
    n_occ: usize,
}

impl<'a> ExactState<'a> {
    fn new(ps: &'a PoleSum, m_proj: &Array3<f64>, p: usize, eps: &'a [f64], n_occ: usize) -> Self {
        let r = (0..eps.len())
            .map(|n| {
                let a = ps.amplitudes(m_proj.slice(ndarray::s![.., p, n]));
                ndarray::Zip::from(&a)
                    .and(&ps.omega)
                    .map_collect(|&x, &o| x * x / (2.0 * o))
            })
            .collect();
        Self {
            r,
            omega: &ps.omega,
            eps,
            n_occ,
        }
    }

    /// `(Σ_c(x), Σ_c'(x))`.
    fn at(&self, x: f64) -> (f64, f64) {
        let (mut s, mut d) = (0.0, 0.0);
        for (n, &en) in self.eps.iter().enumerate() {
            let sign = if n < self.n_occ { 1.0 } else { -1.0 };
            for (&r, &o) in self.r[n].iter().zip(self.omega) {
                let den = x - en + sign * o;
                s += r / den;
                d -= r / (den * den);
            }
        }
        (s, d)
    }

    /// The root of `x − ε_p − Σ_c(x)` with weight above one half within
    /// `ε_p ± 1 Ha` (sign changes of a fine scan, rising through zero,
    /// bisected to 1e-14 Ha and polished by Newton), or `None`. Independent
    /// of the library's root scan: its own grid (1e-4 Ha) and no pole test
    /// beyond the rising sign change and the weight.
    fn qp_root(&self, eps_p: f64) -> Option<f64> {
        let f = |x: f64| x - eps_p - self.at(x).0;
        let n = 20_001;
        let lo = eps_p - 1.0;
        let step = 2.0 / (n - 1) as f64;
        let (mut xa, mut fa) = (lo, f(lo));
        let mut best: Option<(f64, f64)> = None;
        for i in 1..n {
            let xb = lo + step * i as f64;
            let fb = f(xb);
            if fa < 0.0 && fb > 0.0 {
                let (mut a, mut b) = (xa, xb);
                for _ in 0..200 {
                    let m = 0.5 * (a + b);
                    if f(m) < 0.0 {
                        a = m;
                    } else {
                        b = m;
                    }
                    if b - a < 1e-14 {
                        break;
                    }
                }
                let mut x = 0.5 * (a + b);
                for _ in 0..3 {
                    let (s, d) = self.at(x);
                    x -= (x - eps_p - s) / (1.0 - d);
                }
                let z = 1.0 / (1.0 - self.at(x).1);
                if z > 0.5 && best.is_none_or(|(_, zb)| z > zb) {
                    best = Some((x, z));
                }
            }
            (xa, fa) = (xb, fb);
        }
        best.map(|(x, _)| x)
    }
}

/// The 100-point rule of the anchor: the product rule's error on the
/// imaginary axis there is far below the QP bar (measured below).
const N_QUAD_ANCHOR: usize = 100;
/// Bar of the anchor on `|ε_QP(contour) − ε_QP(exact)|`, Ha. MEASURED
/// 2026-12-08 at 100 nodes, every MO with an exact root of weight above one
/// half: worst 1.1e-13 (H2O, MO 15), 6.7e-15 (OH, both spins). The Padé QP
/// energies of the same runs sit 3.7e-9 (inside 0.6 Ha) to 0.12 Ha (O 1s)
/// from the exact roots.
const TOL_ANCHOR: f64 = 1e-10;

/// The hybrid window of the specification (book equation `gw-cd-gate`,
/// `X = 0.6` Ha), written here rather than read from the library so that a
/// changed library window fails the routing check.
const SPEC_WINDOW_HA: f64 = 0.6;

/// One channel of the anchor: the library's QP energies under the three
/// continuations against the exact roots, for MOs `0..nmo` of a spin.
struct AnchorChannel<'a> {
    label: &'a str,
    exact: Vec<Option<f64>>,
    eps_mf: &'a [f64],
    ef: f64,
    pade: (&'a [f64], &'a [bool]),
    hybrid: (&'a [f64], &'a [bool]),
    contour: (&'a [f64], &'a [bool]),
}

/// Asserts the anchor on one channel and the hybrid gate's bit rule;
/// returns the worst contour error.
fn check_anchor(ch: &AnchorChannel<'_>) -> f64 {
    let mut worst_cd = 0.0f64;
    let mut worst_pade = [0.0f64; 2];
    let mut moved = [0.0f64; 2];
    let mut n_gate = 0;
    eprintln!(
        "{}: MO  |e_mf-e_F|   exact QP        |CD-exact|  |Pade-exact| |hyb-Pade|  route",
        ch.label
    );
    for k in 0..ch.eps_mf.len() {
        let dist = (ch.eps_mf[k] - ch.ef).abs();
        let inside = dist <= SPEC_WINDOW_HA;
        let (cd, cd_ok) = (ch.contour.0[k], ch.contour.1[k]);
        let (pd, pd_ok) = (ch.pade.0[k], ch.pade.1[k]);
        let (hy, hy_ok) = (ch.hybrid.0[k], ch.hybrid.1[k]);
        // The exactness anchor.
        match ch.exact[k] {
            Some(x) => {
                assert!(
                    cd_ok,
                    "{} MO {k}: exact root {x:.10} but contour unconverged",
                    ch.label
                );
                let d = (cd - x).abs();
                worst_cd = worst_cd.max(d);
                assert!(
                    d < TOL_ANCHOR,
                    "{} MO {k}: contour {cd:.12} vs exact {x:.12} (|d| {d:.2e})",
                    ch.label
                );
            }
            None => assert!(
                !cd_ok,
                "{} MO {k}: no exact root of weight > 1/2, but contour reports {cd:.10} converged",
                ch.label
            ),
        }
        // The hybrid gate: Padé bits or contour bits, contour outside.
        let as_pade = hy.to_bits() == pd.to_bits() && hy_ok == pd_ok;
        let as_cd = hy.to_bits() == cd.to_bits() && hy_ok == cd_ok;
        assert!(
            as_pade || as_cd,
            "{} MO {k}: hybrid {hy:.12} is neither the Pade {pd:.12} nor the contour {cd:.12} bits",
            ch.label
        );
        if !inside {
            assert!(
                as_cd,
                "{} MO {k} ({dist:.2} Ha out): hybrid did not use CD",
                ch.label
            );
        }
        let route = if as_pade && !as_cd {
            "pade"
        } else if inside && !as_pade {
            n_gate += 1;
            "cd (A gate)"
        } else {
            "cd"
        };
        let w = usize::from(!inside);
        moved[w] = moved[w].max((hy - pd).abs());
        let pe = ch.exact[k].map_or(f64::NAN, |x| (pd - x).abs());
        if pd_ok && pe.is_finite() {
            worst_pade[w] = worst_pade[w].max(pe);
        }
        eprintln!(
            "{}: {k:3} {dist:8.3}  {:>15}  {:10.2e}  {:10.2e}  {:10.2e}  {route}",
            ch.label,
            ch.exact[k].map_or("none".into(), |x| format!("{x:.10}")),
            ch.exact[k].map_or(f64::NAN, |x| (cd - x).abs()),
            pe,
            (hy - pd).abs()
        );
    }
    eprintln!(
        "{}: max |CD-exact| {worst_cd:.2e}; max |Pade-exact| inside {:.2e} outside {:.2e}; \
         max |hybrid-Pade| inside {:.2e} outside {:.2e}; {n_gate} in-window states sent to CD by A",
        ch.label, worst_pade[0], worst_pade[1], moved[0], moved[1]
    );
    worst_cd
}

/// (iii) closed shell.
#[test]
fn contour_qp_roots_are_the_pole_sum_roots_closed_shell() {
    let sys = h2o();
    let scf = rhf(&sys);
    let nmo = scf.eps_r().len();
    let run = |cont: QpContinuation| {
        run_gw(
            &sys.0,
            &sys.1,
            &sys.2,
            Operator::coulomb(),
            &scf,
            &pdep_cfg_n(N_QUAD_ANCHOR),
            &GwConfig {
                method: GwMethod::G0W0,
                qp_mos: Some(0..nmo),
                ..Default::default()
            }
            .with_qp_continuation(cont),
            None,
        )
        .unwrap()
    };
    let (pade, hybrid, contour) = (
        run(QpContinuation::Pade),
        run(QpContinuation::Hybrid),
        run(QpContinuation::Contour),
    );
    let mo_b =
        ferric_gw::mo_b::build_full_b(&sys.0, &sys.1, &sys.2, Operator::coulomb(), &scf, 0, None)
            .unwrap();
    let (v, _) =
        ferric_gw::w_pdep::redress_with_check(&mo_b.v_inv_sqrt, &contour.pdep.eigenpotentials)
            .unwrap();
    let m_proj = ferric_gw::cohsex::project_b_into_pdep(&mo_b, &v, None).unwrap();
    let (n_occ, eps) = (mo_b.n_occ_act, &mo_b.eps_act);
    let ps = PoleSum::new(&m_proj, n_occ, eps);
    let exact: Vec<Option<f64>> = (0..nmo)
        .map(|p| ExactState::new(&ps, &m_proj, p, eps, n_occ).qp_root(eps[p]))
        .collect();
    let ef = 0.5 * (eps[n_occ - 1] + eps[n_occ]);
    let worst = check_anchor(&AnchorChannel {
        label: "H2O",
        exact,
        eps_mf: eps,
        ef,
        pade: (pade.eps_qp.as_slice().unwrap(), &pade.qp_converged),
        hybrid: (hybrid.eps_qp.as_slice().unwrap(), &hybrid.qp_converged),
        contour: (contour.eps_qp.as_slice().unwrap(), &contour.qp_converged),
    });
    eprintln!("(iii) H2O anchor: worst |CD - exact| {worst:.2e} Ha (bar {TOL_ANCHOR:.0e})");
}

/// (iii) open shell: OH doublet, UHF, both spins.
#[test]
fn contour_qp_roots_are_the_pole_sum_roots_open_shell() {
    let xyz = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules/validation/oh.xyz");
    let mol = Molecule::load_xyz_with_charge(xyz.to_str().unwrap(), 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10);
    let scf =
        ferric_scf::uhf::solve_uhf(&ParallelContext::default(), &mol, &obs, &bounds, &cfg).unwrap();
    assert!(scf.converged);
    let nmo = scf.eps_alpha.len();
    let run = |cont: QpContinuation| {
        ferric_gw::run_u_gw(
            &mol,
            &obs,
            &dfbs,
            op,
            &scf,
            &pdep_cfg_n(N_QUAD_ANCHOR),
            &GwConfig {
                method: GwMethod::G0W0,
                qp_mos: Some(0..nmo),
                ..Default::default()
            }
            .with_qp_continuation(cont),
            None,
        )
        .unwrap()
    };
    let (pade, hybrid, contour) = (
        run(QpContinuation::Pade),
        run(QpContinuation::Hybrid),
        run(QpContinuation::Contour),
    );
    let (ma, mb) =
        ferric_gw::mo_b::build_full_b_both_spins(&mol, &obs, &dfbs, op, &scf, 0, None).unwrap();
    let (v, _) =
        ferric_gw::w_pdep::redress_with_check(&ma.v_inv_sqrt, &contour.pdep.eigenpotentials)
            .unwrap();
    let pa = ferric_gw::cohsex::project_b_into_pdep(&ma, &v, None).unwrap();
    let pb = ferric_gw::cohsex::project_b_into_pdep(&mb, &v, None).unwrap();
    let ps = PoleSum::of_channels(
        &[
            (&pa, ma.n_occ_act, ma.eps_act.as_slice()),
            (&pb, mb.n_occ_act, mb.eps_act.as_slice()),
        ],
        std::f64::consts::SQRT_2,
    );
    let mut worst = 0.0f64;
    for (label, mo, m_proj, (pd, hy, cd)) in [
        (
            "OH alpha",
            &ma,
            &pa,
            (
                (&pade.eps_qp_a, &pade.qp_converged_a),
                (&hybrid.eps_qp_a, &hybrid.qp_converged_a),
                (&contour.eps_qp_a, &contour.qp_converged_a),
            ),
        ),
        (
            "OH beta",
            &mb,
            &pb,
            (
                (&pade.eps_qp_b, &pade.qp_converged_b),
                (&hybrid.eps_qp_b, &hybrid.qp_converged_b),
                (&contour.eps_qp_b, &contour.qp_converged_b),
            ),
        ),
    ] {
        let (n_occ, eps) = (mo.n_occ_act, &mo.eps_act);
        let exact: Vec<Option<f64>> = (0..nmo)
            .map(|p| ExactState::new(&ps, m_proj, p, eps, n_occ).qp_root(eps[p]))
            .collect();
        // Each spin's QP equation is solved about its own Fermi level.
        let ef = 0.5 * (eps[n_occ - 1] + eps[n_occ]);
        worst = worst.max(check_anchor(&AnchorChannel {
            label,
            exact,
            eps_mf: eps,
            ef,
            pade: (pd.0.as_slice().unwrap(), pd.1),
            hybrid: (hy.0.as_slice().unwrap(), hy.1),
            contour: (cd.0.as_slice().unwrap(), cd.1),
        }));
    }
    eprintln!("(iii) OH anchor: worst |CD - exact| {worst:.2e} Ha (bar {TOL_ANCHOR:.0e})");
}

/// (iv)
#[test]
fn contour_is_well_conditioned_where_pade_is_not() {
    let sys = h2o();
    let scf = rhf(&sys);
    let nmo = scf.eps_r().len();
    let mut pert = scf.clone();
    // A deterministic 1e-13 relative perturbation of every orbital energy.
    for (i, e) in pert.eps_alpha.iter_mut().enumerate() {
        let r = ((i * 2654435761) % 1000) as f64 / 500.0 - 1.0;
        *e *= 1.0 + 1e-13 * r;
    }
    let n_occ = (sys.0.nelec() as usize) / 2;
    let ef = 0.5 * (scf.eps_alpha[n_occ - 1] + scf.eps_alpha[n_occ]);
    let mut worst = [0.0f64; 2];
    let mut far_pade = 0.0f64;
    for (ci, cont) in [QpContinuation::Contour, QpContinuation::Pade]
        .into_iter()
        .enumerate()
    {
        let a = gw(&sys, &scf, 0..nmo, cont);
        let b = gw(&sys, &pert, 0..nmo, cont);
        for k in 0..nmo {
            let d = (a.eps_qp[k] - b.eps_qp[k]).abs();
            let dist = (a.eps_mf[k] - ef).abs();
            eprintln!(
                "(iv) {cont:?} MO {k:2} ({dist:.2} Ha from eps_F) conv {} dQP {d:.2e}",
                a.qp_converged[k]
            );
            if cont == QpContinuation::Contour {
                assert_eq!(a.qp_converged[k], b.qp_converged[k], "MO {k}");
                if a.qp_converged[k] {
                    worst[ci] = worst[ci].max(d);
                }
            } else if a.qp_converged[k] && b.qp_converged[k] {
                worst[ci] = worst[ci].max(d);
                if dist > 1.0 {
                    far_pade = far_pade.max(d);
                }
            }
        }
    }
    eprintln!(
        "(iv) max |dQP| under a 1e-13 perturbation: contour {:.2e}, pade {:.2e} (states > 1 Ha from eps_F: {far_pade:.2e})",
        worst[0], worst[1]
    );
    assert!(worst[0] < 1e-9, "contour moved by {:.2e}", worst[0]);
    assert!(
        far_pade > 100.0 * 1e-9,
        "Pade far states moved only {far_pade:.2e}: the control does not show the conditioning gap"
    );
}
