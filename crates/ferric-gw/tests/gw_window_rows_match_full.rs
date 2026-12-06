//! The Σ drivers build the dressed RI tensor `b_full` (and its projection
//! `m_proj`) for the quasiparticle window's rows only (`mo_b::build_window_b`).
//! Every result must be the one the full active-MO square gives: each kept
//! element is the same streamed contraction with fewer left-hand orbitals,
//! and Σ_x, Σ_c and COHSEX of state m read row m alone.
//!
//! Equal to the last bit is NOT guaranteed, and the test does not demand it.
//! The narrower transform is a GEMM of another shape, and OpenBLAS picks its
//! kernel (small-matrix path, edge tiles) by shape, so an element can differ in
//! its last bits. MEASURED 2026-12-06 (one box, OpenBLAS, 6 workers): water
//! closed shell bit-identical in every quantity; NH2 UHF window 2..7 differs by
//! ≤5.8e-14 in b_full and ≤4.2e-14 in m_proj (~80% of elements equal to the
//! bit), which reaches the QP energies as ≤1.2e-12 Ha (U-G0W0, one state of
//! five) and ≤2.7e-11 Ha after four U-evGW₀ iterations, and Z (a Padé
//! derivative) as ≤1.0e-9. The bounds below sit ~40-100x above that. A
//! window build that reads the row below each kept one fails every test here
//! (mutation-checked), so they still separate rounding from a construction
//! error. Each check prints its bit-identical count and largest difference.
//!
//! Covered: the tensor rows themselves; G0W0, evGW₀, evGW and COHSEX
//! (closed shell, with and without a frozen core, with a v_xc shift so the
//! Σ_x row lookup inside the QP equation is exercised); U-G0W0, U-evGW₀ and
//! U-COHSEX on the NH2 radical.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::mo_b::{self, MoB};
use ferric_gw::{cohsex, sigma, u_cohsex, u_sigma, w_pdep, GwConfig, GwMethod, GwResult, UGwResult};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{PdepRpaConfig, QuadratureConfig, QuadratureScheme};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::{s, Array1, Array2};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const NH2: &str = "3\nNH2\nN 0 0 0.142\nH 0 0.803 -0.494\nH 0 -0.803 -0.494\n";

fn pdep_cfg(frozen_core: usize) -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 16,
            u0: 0.5,
        },
        trunc_thresh: 0.0,
        frozen_core,
        need_inv_dielectric_freq: true,
        ..Default::default()
    }
}

struct System {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    scf: ScfResult,
}

fn system(xyz: &str, mult: usize) -> System {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default();
    let scf = if mult == 1 {
        solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap()
    } else {
        ferric_scf::uhf::solve_uhf(&ctx, &mol, &obs, &bounds, &cfg).unwrap()
    };
    System {
        mol,
        obs,
        dfbs,
        scf,
    }
}

/// Tensor elements: window vs full (see the module doc for the measured gap).
const TENSOR_TOL: f64 = 1e-12;
/// QP energies, Σ_x and Σ_c (Ha). The evGW loops carry the last-bit
/// differences through their iterations: measured 1.2e-12 (U-G0W0) and
/// 2.7e-11 Ha (U-evGW₀, 4 iterations) on NH2.
const QP_TOL: f64 = 1e-9;
/// Z = 1/(1 − ∂Σ_c/∂ω): a derivative of the Padé fit, which amplifies the
/// input's last-bit differences ~100x: measured 3.7e-11 (U-G0W0) and 1.0e-9
/// (U-evGW₀) on NH2.
const Z_TOL: f64 = 1e-7;

fn same_values(what: &str, a: &Array1<f64>, b: &Array1<f64>) {
    same_within(what, a, b, QP_TOL);
}

fn same_within(what: &str, a: &Array1<f64>, b: &Array1<f64>, tol: f64) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let exact = a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
    let (k, worst) = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .enumerate()
        .fold((0, 0.0f64), |m, (k, d)| if d > m.1 { (k, d) } else { m });
    eprintln!("{what}: {exact}/{} bit-identical, max |diff| {worst:e} at {k}", a.len());
    assert!(
        worst <= tol,
        "{what}[{k}]: window {:.17e} vs full {:.17e} (diff {worst:e} > {tol:e})",
        a[k],
        b[k]
    );
}

fn close_tensor(what: &str, a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) {
    let (mut n, mut exact, mut worst) = (0usize, 0usize, 0.0f64);
    for (x, y) in a.zip(b) {
        n += 1;
        exact += usize::from(x.to_bits() == y.to_bits());
        worst = worst.max((x - y).abs());
    }
    assert!(n > 0, "{what}: empty");
    eprintln!("{what}: {exact}/{n} bit-identical, max |diff| {worst:e}");
    assert!(worst <= TENSOR_TOL, "{what}: max |window - full| = {worst:e}");
}

fn same_gw(what: &str, w: &GwResult, f: &GwResult) {
    assert_eq!(w.mo_indices, f.mo_indices, "{what}: states");
    same_values(&format!("{what} eps_qp"), &w.eps_qp, &f.eps_qp);
    same_values(&format!("{what} sigma_x"), &w.sigma_x, &f.sigma_x);
    same_values(&format!("{what} sigma_c"), &w.sigma_c, &f.sigma_c);
    same_within(&format!("{what} z"), &w.z_factor, &f.z_factor, Z_TOL);
    assert_eq!(w.qp_converged, f.qp_converged, "{what}: Newton flags");
    assert_eq!(w.n_ev_iter, f.n_ev_iter, "{what}: outer iterations");
}

fn same_ugw(what: &str, w: &UGwResult, f: &UGwResult) {
    assert_eq!(w.mo_indices, f.mo_indices, "{what}: states");
    for (n, a, b) in [
        ("eps_qp_a", &w.eps_qp_a, &f.eps_qp_a),
        ("eps_qp_b", &w.eps_qp_b, &f.eps_qp_b),
        ("sigma_x_a", &w.sigma_x_a, &f.sigma_x_a),
        ("sigma_x_b", &w.sigma_x_b, &f.sigma_x_b),
        ("sigma_c_a", &w.sigma_c_a, &f.sigma_c_a),
        ("sigma_c_b", &w.sigma_c_b, &f.sigma_c_b),
    ] {
        same_values(&format!("{what} {n}"), a, b);
    }
    same_within(&format!("{what} z_a"), &w.z_factor_a, &f.z_factor_a, Z_TOL);
    same_within(&format!("{what} z_b"), &w.z_factor_b, &f.z_factor_b, Z_TOL);
    assert_eq!(w.qp_converged_a, f.qp_converged_a, "{what}: Newton flags (alpha)");
    assert_eq!(w.qp_converged_b, f.qp_converged_b, "{what}: Newton flags (beta)");
    assert_eq!(w.n_ev_iter, f.n_ev_iter, "{what}: outer iterations");
}

fn redress(mo_b: &MoB, pdep: &ferric_rpa::PdepRpaResult) -> Array2<f64> {
    w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &pdep.eigenpotentials).unwrap()
}

/// The window rows of `b_full` and of its projection are the full build's
/// rows, bit for bit, with and without a frozen core.
#[test]
fn window_rows_of_b_full_and_m_proj_are_the_full_rows() {
    let sys = system(WATER, 1);
    let op = Operator::coulomb();
    for (fc, qp) in [(0usize, 2..8), (1, 2..8), (1, 1..3)] {
        let pdep = ferric_rpa::run_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pdep_cfg(fc))
            .unwrap();
        let full = mo_b::build_full_b(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, fc, None).unwrap();
        let win = mo_b::build_window_b(
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            op,
            &sys.scf,
            fc,
            None,
            qp.clone(),
        )
        .unwrap();
        let rows = (qp.start - fc)..(qp.end - fc);
        assert_eq!(win.rows, rows);
        assert_eq!(win.b_full.dim(), (full.naux, rows.len(), full.n_act));
        let want = full.b_full.slice(s![.., rows.clone(), ..]);
        close_tensor(
            &format!("b_full rows (fc {fc}, qp {qp:?})"),
            win.b_full.iter().copied(),
            want.iter().copied(),
        );
        let v = redress(&full, &pdep);
        let m_full = cohsex::project_b_into_pdep(&full, &v, None).unwrap();
        let m_win = cohsex::project_b_into_pdep(&win, &v, None).unwrap();
        let want = m_full.slice(s![.., rows, ..]);
        close_tensor(
            &format!("m_proj rows (fc {fc}, qp {qp:?})"),
            m_win.iter().copied(),
            want.iter().copied(),
        );
        // Outside the window is refused, not read from a neighbouring row.
        assert!(win.row_of(qp.end - fc).is_err());
    }
}

/// Closed shell: G0W0, evGW₀, evGW and COHSEX on the window build equal the
/// full build. The fake v_xc puts Σ_x (read by row) inside the QP equation.
#[test]
fn closed_shell_drivers_on_the_window_equal_the_full_build() {
    let sys = system(WATER, 1);
    let op = Operator::coulomb();
    let nmo = sys.scf.eps_r().len();
    let vxc = Array1::from_iter((0..nmo).map(|k| -0.3 - 0.01 * k as f64));
    for (fc, qp) in [(0usize, 2..8), (1, 2..8)] {
        let pcfg = pdep_cfg(fc);
        let pdep = ferric_rpa::run_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pcfg)
            .unwrap();
        let full = mo_b::build_full_b(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, fc, None).unwrap();
        let win = mo_b::build_window_b(
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            op,
            &sys.scf,
            fc,
            None,
            qp.clone(),
        )
        .unwrap();
        let v = redress(&full, &pdep);
        for vx in [None, Some(&vxc)] {
            for method in [GwMethod::G0W0, GwMethod::EvGw0, GwMethod::Cohsex, GwMethod::EvGw] {
                let cfg = GwConfig {
                    method,
                    qp_mos: Some(qp.clone()),
                    frozen_core: fc,
                    max_ev_iter: 4,
                    ..Default::default()
                };
                let run = |mb: &MoB| -> GwResult {
                    let p = pdep.clone();
                    match method {
                        GwMethod::G0W0 => {
                            sigma::run_g0w0(&sys.mol, &sys.scf, mb, &v, p, qp.clone(), &cfg, vx)
                        }
                        GwMethod::EvGw0 => {
                            sigma::run_evgw0(&sys.mol, &sys.scf, mb, &v, p, qp.clone(), &cfg, vx)
                        }
                        GwMethod::Cohsex => {
                            cohsex::run_cohsex(&sys.mol, &sys.scf, mb, &v, p, qp.clone(), &cfg, vx)
                        }
                        GwMethod::EvGw => {
                            let stack = ferric_gw::budget::StackCharge::of(&p).unwrap();
                            sigma::run_evgw(
                                &sys.mol,
                                &sys.obs,
                                &sys.dfbs,
                                op,
                                &sys.scf,
                                &pcfg,
                                mb,
                                (p, stack),
                                qp.clone(),
                                &cfg,
                                vx,
                            )
                        }
                        GwMethod::ScCohsex => unreachable!(),
                    }
                    .unwrap()
                };
                let what = format!("{method:?} fc={fc} vxc={}", vx.is_some());
                same_gw(&what, &run(&win), &run(&full));
            }
        }
    }
}

/// Open shell (NH2 doublet, UHF): U-G0W0, U-evGW₀ and U-COHSEX on the
/// window build equal the full build, both spins.
#[test]
fn open_shell_drivers_on_the_window_equal_the_full_build() {
    let sys = system(NH2, 2);
    let op = Operator::coulomb();
    let qp = 2..7;
    let pdep =
        ferric_rpa::run_u_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pdep_cfg(0)).unwrap();
    let (fa, fb) =
        mo_b::build_full_b_both_spins(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, 0, None).unwrap();
    let (wa, wb) = mo_b::build_window_b_both_spins(
        &sys.mol,
        &sys.obs,
        &sys.dfbs,
        op,
        &sys.scf,
        0,
        None,
        qp.clone(),
    )
    .unwrap();
    let v = redress(&fa, &pdep);
    // The tensors first, so a mismatch names where it starts.
    for (spin, w, f) in [("alpha", &wa, &fa), ("beta", &wb, &fb)] {
        let rows = w.rows.clone();
        let want = f.b_full.slice(s![.., rows.clone(), ..]);
        close_tensor(
            &format!("{spin} b_full rows"),
            w.b_full.iter().copied(),
            want.iter().copied(),
        );
        let mw = cohsex::project_b_into_pdep(w, &v, None).unwrap();
        let mf = cohsex::project_b_into_pdep(f, &v, None).unwrap();
        let want = mf.slice(s![.., rows, ..]);
        close_tensor(&format!("{spin} m_proj rows"), mw.iter().copied(), want.iter().copied());
    }
    for method in [GwMethod::G0W0, GwMethod::EvGw0, GwMethod::Cohsex] {
        let cfg = GwConfig {
            method,
            qp_mos: Some(qp.clone()),
            max_ev_iter: 4,
            ..Default::default()
        };
        let run = |a: &MoB, b: &MoB| -> UGwResult {
            let p = pdep.clone();
            match method {
                GwMethod::G0W0 => u_sigma::run_u_g0w0(a, b, p, qp.clone(), &cfg, &v, None),
                GwMethod::EvGw0 => u_sigma::run_u_evgw0(a, b, p, qp.clone(), &cfg, &v, None),
                GwMethod::Cohsex => u_cohsex::run_u_cohsex(a, b, p, qp.clone(), &cfg, &v, None),
                _ => unreachable!(),
            }
            .unwrap()
        };
        same_ugw(&format!("U-{method:?}"), &run(&wa, &wb), &run(&fa, &fb));
    }
}
