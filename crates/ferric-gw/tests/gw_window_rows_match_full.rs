//! The Σ drivers build the dressed RI tensor `b_full` (and its projection
//! `m_proj`) for the quasiparticle window's rows only (`mo_b::build_window_b`).
//! Every result must be the one the full active-MO square gives: each kept
//! element is the same streamed contraction with fewer left-hand orbitals,
//! and Σ_x, Σ_c and COHSEX of state m read row m alone.
//!
//! Equal to the last bit is NOT guaranteed, and the tensor checks say why
//! instead of assuming it (`check_window_rows`):
//!
//! 1. SAME SUMS. Run at the full build's GEMM shapes (the full left-hand
//!    orbital matrix with its columns outside the window zeroed, so each kept
//!    row reads the same inputs at the same positions), the window's rows are
//!    the full build's rows to the last bit, in `b_full` and in `m_proj`. So
//!    the window build sums exactly what the full build sums.
//! 2. ROUNDING ONLY. At the production (narrower) shapes an element can land
//!    in another OpenBLAS register tile, whose kernel accumulates in another
//!    order. Both orders obey the same forward-error bound, derived in
//!    `check_window_rows`, and the window rows are asserted within it element
//!    by element.
//!
//! MEASURED 2026-12-06 (one box, OpenBLAS, 6 workers): water closed shell
//! bit-identical in every quantity; NH2 UHF window 2..7 differs by ≤5.8e-14 in
//! b_full and ≤4.2e-14 in m_proj (~81% of elements bit-identical, each
//! difference ≤0.7% of its derived bound), which reaches the QP energies as
//! ≤3.3e-12 Ha (U-G0W0) and ≤6.5e-11 Ha after four U-evGW₀ iterations, and Z
//! as ≤1.4e-9.
//!
//! The driver-level tolerances (QP_TOL, Z_TOL) are NOT derived: the drivers
//! pass the rows through a Padé continuation and a Newton solve, whose
//! amplification of a last-bit input difference has no a-priori bound. They
//! are set to separate rounding from a construction error: a window build
//! that reads the row below each kept one moves every quantity by >= 1e-3 Ha
//! and fails every test here (mutation-checked).
//!
//! Covered: the tensor rows themselves; G0W0, evGW₀, evGW and COHSEX
//! (closed shell, with and without a frozen core, with a v_xc shift so the
//! Σ_x row lookup inside the QP equation is exercised); U-G0W0, U-evGW₀ and
//! U-COHSEX on the NH2 radical. Under `qp_continuation = "pade"` the window
//! is the quasiparticle window; under the default `"hybrid"` the drivers
//! need every occupied row as well (the real-frequency W reads the
//! occupied–virtual block), so its window runs from the first active MO to
//! the window's end, as `run_gw` builds it, and the contour states read
//! their row of the projection through it.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_gw::mo_b::{self, MoB};
use ferric_gw::{
    cohsex, sigma, u_cohsex, u_sigma, w_pdep, GwConfig, GwMethod, GwResult, GwSystem,
    QpContinuation, UGwResult,
};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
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

/// QP energies, Σ_x and Σ_c (Ha). Not derived (module doc): a separation
/// between rounding and a construction error (>= 1e-3 Ha). MEASURED
/// 2026-12-06 on NH2 after the rebase onto batch/perf-2026-12-05: 3.3e-12
/// (U-G0W0) and 6.5e-11 Ha (U-evGW₀, 4 iterations, which carry the last-bit
/// differences through every outer iteration).
const QP_TOL: f64 = 1e-9;
/// Z = 1/(1 − ∂Σ_c/∂ω), a derivative of the Padé fit, which amplifies the
/// input's last-bit differences. Not derived either. MEASURED 2026-12-06 on
/// NH2: 6.0e-11 (U-G0W0) and 1.4e-9 (U-evGW₀).
const Z_TOL: f64 = 1e-7;

fn same_values(what: &str, a: &Array1<f64>, b: &Array1<f64>) {
    same_within(what, a, b, QP_TOL);
}

fn same_within(what: &str, a: &Array1<f64>, b: &Array1<f64>, tol: f64) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let exact = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count();
    let (k, worst) = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .enumerate()
        .fold((0, 0.0f64), |m, (k, d)| if d > m.1 { (k, d) } else { m });
    eprintln!(
        "{what}: {exact}/{} bit-identical, max |diff| {worst:e} at {k}",
        a.len()
    );
    assert!(
        worst <= tol,
        "{what}[{k}]: window {:.17e} vs full {:.17e} (diff {worst:e} > {tol:e})",
        a[k],
        b[k]
    );
}

/// The two tensor claims of the module doc for one window build `win` of the
/// full build `full`, with `c_act` the active MO coefficients both were built
/// from and `v` the dressed eigenpotentials the projection uses.
///
/// The rounding bound (Higham, *Accuracy and Stability of Numerical
/// Algorithms*, 2nd ed., eq. 3.5 and Lemma 3.3; any summation order, FMA or
/// not; `gamma_k = k u / (1 - k u)`, `u = eps / 2`). Per aux row Q the build
/// forms `half = c_rowsᵀ B_Q` (sums of `nao` terms), `T = half · c_act`
/// (`nao` more), and `b = V^{-1/2} T` (`naux` terms):
///
///   |fl(b) - b| <= gamma_(naux + 2 nao) |V^{-1/2}| A,  A_Q = |c_rows|ᵀ |B_Q| |c_act|
///
/// so the window and full builds, two orders of the same sums, differ by at
/// most twice that. The projection `m = vᵀ b` (`naux` terms) of the two:
///
///   |m_win - m_full| <= |v|ᵀ beta_b + 2 gamma_naux |v|ᵀ (|b_full| + beta_b).
///
/// A wrong row is an O(|b|) error; the bound's largest entry is asserted
/// six orders below the tensor's largest element, so it stays a test.
fn check_window_rows(
    what: &str,
    sys: &System,
    c_act: &Array2<f64>,
    full: &MoB,
    win: &MoB,
    v: &Array2<f64>,
) {
    let (naux, n_act, nao) = (full.naux, full.n_act, c_act.nrows());
    let rows = win.rows.clone();
    let n_rows = rows.len();
    let mut src = ThreeIndexSource::build(
        Operator::coulomb(),
        &sys.obs,
        &sys.dfbs,
        ferric_core::memory::resolve_budget_bytes(None),
    )
    .unwrap();
    let project = |mb: &MoB| cohsex::project_b_into_pdep(mb, v, None).unwrap();
    let flat = |a: ndarray::ArrayView3<f64>| {
        let d = a.dim();
        a.to_owned()
            .into_shape_with_order((d.0, d.1 * d.2))
            .unwrap()
    };
    let same_bits = |a: &Array2<f64>, b: &Array2<f64>| {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let want_b = flat(full.b_full.slice(s![.., rows.clone(), ..]));
    let m_full = project(full);
    let want_m = flat(m_full.slice(s![.., rows.clone(), ..]));

    // 1. The full build's GEMM shapes: bit for bit.
    let mut c_pad = c_act.clone();
    for k in (0..n_act).filter(|k| !rows.contains(k)) {
        c_pad.column_mut(k).fill(0.0);
    }
    let pad = ferric_mo::mo_stream::stream_dressed_mo_band(
        &mut src,
        &full.v_inv_sqrt,
        &c_pad,
        c_act,
        None,
    )
    .unwrap()
    .into_shape_with_order((naux, n_act, n_act))
    .unwrap();
    assert!(
        same_bits(&flat(pad.slice(s![.., rows.clone(), ..])), &want_b),
        "{what}: the window's sums at the full build's shapes are not the full build's bits"
    );
    let pad = MoB::from_parts(
        pad,
        full.v_inv_sqrt.clone(),
        naux,
        n_act,
        full.first_act,
        full.n_occ_act,
        full.eps_act.clone(),
    )
    .unwrap();
    assert!(
        same_bits(
            &flat(project(&pad).slice(s![.., rows.clone(), ..])),
            &want_m
        ),
        "{what}: m_proj of the window's sums at the full shapes is not the full build's bits"
    );

    // 2. The production shapes: within the derived bound.
    let c_abs = c_act.mapv(f64::abs);
    let c_rows_abs = c_abs.slice(s![.., rows.clone()]).to_owned();
    let mut a = Array2::<f64>::zeros((naux, n_rows * n_act));
    src.for_each_block(|blk| {
        for q in 0..blk.data.shape()[0] {
            let bq = blk.data.slice(s![q, .., ..]).mapv(f64::abs);
            let t = c_rows_abs.t().dot(&bq).dot(&c_abs);
            a.row_mut(blk.p0 + q)
                .assign(&t.into_shape_with_order(n_rows * n_act).unwrap());
        }
        Ok(())
    })
    .unwrap();
    let u = f64::EPSILON / 2.0;
    let gamma = |k: usize| k as f64 * u / (1.0 - k as f64 * u);
    let beta_b = full.v_inv_sqrt.mapv(f64::abs).dot(&a) * (2.0 * gamma(naux + 2 * nao));
    let v_abs_t = v.mapv(f64::abs).reversed_axes();
    let beta_m = v_abs_t.dot(&beta_b)
        + v_abs_t.dot(&(want_b.mapv(f64::abs) + &beta_b)) * (2.0 * gamma(naux));
    for (name, got, want, bound) in [
        ("b_full", flat(win.b_full.view()), &want_b, &beta_b),
        ("m_proj", flat(project(win).view()), &want_m, &beta_m),
    ] {
        // A wrong row moves elements by O(|b|): keep the bound six orders
        // below the tensor's own scale so it cannot hide one.
        let worst_bound = bound.iter().fold(0.0_f64, |m, x| m.max(*x));
        let scale = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(
            worst_bound < 1e-6 * scale,
            "{what} {name}: bound {worst_bound:e} too loose to test against |{name}| <= {scale:e}"
        );
        let (mut exact, mut ratio) = (0usize, 0.0_f64);
        for ((x, y), t) in got.iter().zip(want.iter()).zip(bound.iter()) {
            let d = (x - y).abs();
            assert!(
                d <= *t,
                "{what} {name}: |window - full| = {d:e} > bound {t:e}"
            );
            exact += usize::from(x.to_bits() == y.to_bits());
            ratio = ratio.max(if *t > 0.0 { d / t } else { 0.0 });
        }
        eprintln!(
            "{what} {name}: {exact}/{} bit-identical, max |diff|/bound {ratio:.2e}, largest bound {worst_bound:e}",
            got.len()
        );
    }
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
    assert_eq!(
        w.qp_converged_a, f.qp_converged_a,
        "{what}: Newton flags (alpha)"
    );
    assert_eq!(
        w.qp_converged_b, f.qp_converged_b,
        "{what}: Newton flags (beta)"
    );
    assert_eq!(w.n_ev_iter, f.n_ev_iter, "{what}: outer iterations");
}

fn redress(mo_b: &MoB, pdep: &ferric_rpa::PdepRpaResult) -> Array2<f64> {
    w_pdep::redress_eigenpotentials(&mo_b.v_inv_sqrt, &pdep.eigenpotentials).unwrap()
}

/// The window rows of `b_full` and of its projection are the full build's
/// rows (see `check_window_rows`), with and without a frozen core.
#[test]
fn window_rows_of_b_full_and_m_proj_are_the_full_rows() {
    let sys = system(WATER, 1);
    let op = Operator::coulomb();
    for (fc, qp) in [(0usize, 2..8), (1, 2..8), (1, 1..3)] {
        let pdep =
            ferric_rpa::run_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pdep_cfg(fc))
                .unwrap();
        let full =
            mo_b::build_full_b(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, fc, None).unwrap();
        let win = mo_b::build_window_b(
            GwSystem::new(&sys.mol, &sys.obs, &sys.dfbs, op),
            &sys.scf,
            fc,
            None,
            qp.clone(),
        )
        .unwrap();
        let rows = (qp.start - fc)..(qp.end - fc);
        assert_eq!(win.rows, rows);
        assert_eq!(win.b_full.dim(), (full.naux, rows.len(), full.n_act));
        let v = redress(&full, &pdep);
        let c_act = sys.scf.mos_r().slice(s![.., fc..]).to_owned();
        check_window_rows(
            &format!("fc {fc}, qp {qp:?}"),
            &sys,
            &c_act,
            &full,
            &win,
            &v,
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
    for (fc, qp, cont) in [
        (0usize, 2..8, QpContinuation::Pade),
        (1, 2..8, QpContinuation::Pade),
        (0, 2..8, QpContinuation::Hybrid),
        (1, 2..8, QpContinuation::Contour),
    ] {
        let pcfg = pdep_cfg(fc);
        let pdep =
            ferric_rpa::run_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pcfg).unwrap();
        // Every row, with the frozen core's part of Σ_x (`build_full_b` has none).
        let mut full = mo_b::build_window_b(
            GwSystem::new(&sys.mol, &sys.obs, &sys.dfbs, op),
            &sys.scf,
            fc,
            None,
            fc..nmo,
        )
        .unwrap();
        let rows = if cont.may_use_contour() {
            fc..qp.end
        } else {
            qp.clone()
        };
        let mut win = mo_b::build_window_b(
            GwSystem::new(&sys.mol, &sys.obs, &sys.dfbs, op),
            &sys.scf,
            fc,
            None,
            rows,
        )
        .unwrap();
        let v = redress(&full, &pdep);
        for vx in [None, Some(&vxc)] {
            for method in [
                GwMethod::G0W0,
                GwMethod::EvGw0,
                GwMethod::Cohsex,
                GwMethod::EvGw,
            ] {
                let cfg = GwConfig {
                    method,
                    qp_mos: Some(qp.clone()),
                    frozen_core: fc,
                    max_ev_iter: 4,
                    qp_continuation: cont,
                    ..Default::default()
                };
                let run = |mb: &mut MoB| -> GwResult {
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
                let what = format!("{method:?} fc={fc} vxc={} {}", vx.is_some(), cont.as_str());
                // evGW leaves a tensor rotated to its last modes; the next
                // method projects from there.
                same_gw(&what, &run(&mut win), &run(&mut full));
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
    for cont in [QpContinuation::Pade, QpContinuation::Hybrid] {
        open_shell_window_case(&sys, op, qp.clone(), cont);
    }
}

fn open_shell_window_case(
    sys: &System,
    op: Operator,
    qp: std::ops::Range<usize>,
    cont: QpContinuation,
) {
    let rows = if cont.may_use_contour() {
        0..qp.end
    } else {
        qp.clone()
    };
    let pdep =
        ferric_rpa::run_u_pdep_rpa(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, &pdep_cfg(0))
            .unwrap();
    let (fa, fb) =
        mo_b::build_full_b_both_spins(&sys.mol, &sys.obs, &sys.dfbs, op, &sys.scf, 0, None)
            .unwrap();
    let (wa, wb) = mo_b::build_window_b_both_spins(
        GwSystem::new(&sys.mol, &sys.obs, &sys.dfbs, op),
        &sys.scf,
        0,
        None,
        rows,
    )
    .unwrap();
    let v = redress(&fa, &pdep);
    // The tensors first, so a mismatch names where it starts.
    for (spin, w, f, c) in [
        ("alpha", &wa, &fa, sys.scf.mos_a()),
        ("beta", &wb, &fb, sys.scf.mos_b()),
    ] {
        check_window_rows(spin, sys, &c.to_owned(), f, w, &v);
    }
    for method in [GwMethod::G0W0, GwMethod::EvGw0, GwMethod::Cohsex] {
        let cfg = GwConfig {
            method,
            qp_mos: Some(qp.clone()),
            max_ev_iter: 4,
            qp_continuation: cont,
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
        same_ugw(
            &format!("U-{method:?} {}", cont.as_str()),
            &run(&wa, &wb),
            &run(&fa, &fb),
        );
    }
}
