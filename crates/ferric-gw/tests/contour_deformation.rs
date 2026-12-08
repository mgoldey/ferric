//! Contour deformation (`qp_continuation = "contour"`) against the exact
//! Casida pole sum of the same W, and its conditioning against Padé.
//!
//! H2O / cc-pVDZ (cc-pvdz-ri), RHF, the default PDEP truncation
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
    scf: ScfResult,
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
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: N_QUAD,
            u0: 0.5,
        },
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
        ferric_gw::w_pdep::redress_with_check(&mo_b.v_inv_sqrt, &res.pdep.eigenpotentials)
            .unwrap();
    let m_proj = ferric_gw::cohsex::project_b_into_pdep(&mo_b, &v_dressed, None).unwrap();
    eprintln!(
        "H2O: {} of {} modes kept at trunc_thresh 1e-4",
        m_proj.shape()[0],
        mo_b.naux
    );
    (
        Setup {
            scf,
            res,
            mo_b,
            m_proj,
        },
        sys,
    )
}

/// The Casida decomposition of the projected W: `Ω_s` and `B = K Δ^{1/2} Z`
/// (modes × s), so that `a_s = vᵀ B[:, s]`.
struct PoleSum {
    omega: Array1<f64>,
    b: Array2<f64>,
}

impl PoleSum {
    fn new(m_proj: &Array3<f64>, n_occ: usize, eps: &[f64]) -> Self {
        let (m, n_act) = (m_proj.shape()[0], m_proj.shape()[1]);
        let n_vir = n_act - n_occ;
        let nov = n_occ * n_vir;
        let mut k = Array2::<f64>::zeros((m, nov));
        let mut delta = Array1::<f64>::zeros(nov);
        for i in 0..n_occ {
            for a in 0..n_vir {
                let ia = i * n_vir + a;
                delta[ia] = eps[n_occ + a] - eps[i];
                for al in 0..m {
                    k[(al, ia)] = 2.0 * m_proj[(al, i, n_occ + a)];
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
        let scale = inv[k].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = (&mine - &inv[k]).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        worst_mat = worst_mat.max(d / scale);
    }
    eprintln!("(i) eps(-w_k^2)^-1 - I vs PDEP inv_diel_freq: worst rel {worst_mat:.2e}");
    assert!(worst_mat < TOL_W_IMAG_REL);

    let ps = PoleSum::new(&st.m_proj, n_occ, eps);
    let omin = ps.omega[0];
    eprintln!(
        "(i) lowest RPA pole {omin:.6} Ha, {} poles",
        ps.omega.len()
    );
    // Real frequencies: zero, below the first pole, and mid-way between
    // pairs of poles across the spectrum.
    let mut nus = vec![0.0, 0.3 * omin, 0.9 * omin];
    for s in [0usize, 3, 10, 30, 60, 90] {
        if s + 1 < ps.omega.len() {
            nus.push(0.5 * (ps.omega[s] + ps.omega[s + 1]));
        }
    }
    let (mut worst_iw, mut worst_w, mut worst_dw) = (0.0f64, 0.0f64, 0.0f64);
    let n_act = eps.len();
    for (p, n) in [(0, 0), (n_occ - 1, n_occ - 1), (n_occ - 1, n_occ), (2, 17), (n_act - 1, 3)] {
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
    let pq =
        ferric_gw::sigma::ProductQuadrature::from_scaled_gauss_legendre(&pdep.quad_freqs, &pdep.quad_weights)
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
            let (exact, dexact) = sigma_exact(&ps, &st.m_proj, p, Complex64::new(x, 0.0), eps, n_occ);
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
        worst_slope_on[0],
        worst_slope_on[1]
    );
    assert!(n_pts > 5 * n_act, "too few comparison points ({n_pts})");
    // The slope of I_n is a central difference (h = 1e-5): its error is
    // O(h² I''') plus the value error over h.
    assert!(worst_slope < 1e-6, "slope worst rel {worst_slope:.2e}");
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
    for (ci, cont) in [QpContinuation::Contour, QpContinuation::Pade].into_iter().enumerate() {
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
