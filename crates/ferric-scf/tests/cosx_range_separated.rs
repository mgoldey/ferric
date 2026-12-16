//! Range-separated COSX: `CosxConfig::operator = erf(ω) / erfc(ω)` and the
//! md3c1e `PointKernel` behind it.
//!
//! Anchors, from the integral up:
//!
//! * the erf point-charge block equals a brute-force Becke-Lebedev quadrature
//!   of `χ_μ χ_ν erf(ω|r - r_g|)/|r - r_g|` (smooth: no singularity, so a
//!   dense molecular grid integrates it to ~1e-10). This is the independent
//!   oracle for the Boys-argument scaling;
//! * `A_erf + A_erfc = A_coulomb` block for block (the erfc seed is written
//!   as `F_n - erf seed`, but the identity is what a user relies on), and the
//!   default kernel is the Coulomb one bit for bit;
//! * the exchange limit: COSX K for erf / erfc converges to the exact
//!   (four-centre, `build_jk` with attenuated Schwarz bounds) K as the grid is
//!   refined, with and without the overlap fit;
//! * the same identity at the K level: `K_erf + K_erfc = K_coulomb` on one
//!   grid (the screen and the fit are operator-independent);
//! * refusals: cosx-a backend, the f32 router, a non-range-separated operator,
//!   the SCF driver and the COSX gradient.
//!
//! Artifact hypotheses: a wrong power of `t_ω` (e.g. `t^{2n}`) or a seed
//! scaled for Coulomb leaves the quadrature anchor at O(1e-2) and stalls the K
//! limit at the same level; a sign error in the erfc branch gives
//! `A_erf + A_erfc = 2 A_coulomb - ...`, caught by the identity.

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::special::erf;
use ferric_dft::grid::{build_atomic_grid_pruned, AtomicGridConfig};
use ferric_integrals::ao_grid::eval_basis_on_points;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::cosx_screen::CosxScreen;
use ferric_integrals::md3c1e::{Md3c1e, PointKernel};
use ferric_integrals::operator::Operator;
use ferric_scf::cosx_k::{CosxBackend, CosxConfig, CosxK};
use ferric_scf::fock::KBuilder;
use ferric_scf::rhf::{build_jk, solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

const WATER: &str = "3
water
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
";

const OMEGA: f64 = 0.3;

fn water() -> (Molecule, PreparedBasis) {
    let mol = Molecule::parse_xyz(WATER, 0, 1).expect("water");
    let bs = bundled("def2-svp").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    (mol, prep)
}

/// `max` that poisons on NaN (`f64::max` drops it), so a nonfinite element
/// fails the tolerance instead of reading as zero error.
fn nan_max(m: f64, v: f64) -> f64 {
    if v.is_nan() {
        f64::INFINITY
    } else {
        m.max(v)
    }
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).mapv(f64::abs).fold(0.0_f64, |m, &v| nan_max(m, v))
}

/// Probe points: off-atom, ON the oxygen nucleus (T = 0 in every Boys call)
/// and far outside the molecule.
fn probes(mol: &Molecule) -> Vec<[f64; 3]> {
    let o = &mol.atoms[0];
    vec![[0.31, 0.27, 0.52], [o.x, o.y, o.zpos], [3.1, -1.4, -2.2]]
}

fn a_matrices(prep: &PreparedBasis, kernel: PointKernel, pts: &[[f64; 3]]) -> ndarray::Array3<f64> {
    let kern = Md3c1e::new(prep)
        .expect("kernel")
        .with_point_kernel(kernel)
        .expect("point kernel");
    let mut scr = kern.scratch();
    kern.a_matrices(pts, None, CosxScreen::none(), &mut scr)
        .expect("a_matrices")
        .a
}

/// The erf block against brute-force quadrature on a dense molecular grid.
#[test]
fn erf_point_kernel_matches_quadrature() {
    let (mol, prep) = water();
    let bs = bundled("def2-svp").expect("basis");
    let g = AtomicGridConfig {
        n_radial: 150,
        n_angular: 974,
        ..Default::default()
    };
    let grid = build_atomic_grid_pruned(&mol, &g, None).expect("grid");
    let pts: Vec<[f64; 3]> = grid.iter().map(|p| p.xyz).collect();
    let chi = eval_basis_on_points(&mol, &bs, &pts).expect("ao");
    let n = prep.nbasis();
    let probes = probes(&mol);
    let a = a_matrices(&prep, PointKernel::Erf { omega: OMEGA }, &probes);
    let mut worst = 0.0_f64;
    for (q, rg) in probes.iter().enumerate() {
        // w_i * erf(ω r)/r, with the r -> 0 limit 2ω/√π.
        let kw: Vec<f64> = grid
            .iter()
            .map(|p| {
                let r = ((p.xyz[0] - rg[0]).powi(2)
                    + (p.xyz[1] - rg[1]).powi(2)
                    + (p.xyz[2] - rg[2]).powi(2))
                .sqrt();
                let v = if r < 1e-12 {
                    2.0 * OMEGA / std::f64::consts::PI.sqrt()
                } else {
                    erf(OMEGA * r) / r
                };
                p.weight * v
            })
            .collect();
        for mu in 0..n {
            for nu in 0..=mu {
                let quad: f64 = (0..pts.len())
                    .map(|i| chi[(mu, i)] * chi[(nu, i)] * kw[i])
                    .sum();
                worst = nan_max(worst, (a[(q, mu, nu)] - quad).abs());
            }
        }
    }
    println!("erf A^g vs quadrature: max|d| = {worst:.3e}");
    assert!(
        worst < 1e-8,
        "erf point kernel off quadrature by {worst:.3e}"
    );
}

/// `A_erf + A_erfc = A_coulomb`, and the default kernel is Coulomb bitwise.
#[test]
fn erf_plus_erfc_is_coulomb_and_default_is_coulomb() {
    let (mol, prep) = water();
    let pts = probes(&mol);
    let ac = a_matrices(&prep, PointKernel::Coulomb, &pts);
    let ae = a_matrices(&prep, PointKernel::Erf { omega: OMEGA }, &pts);
    let asr = a_matrices(&prep, PointKernel::Erfc { omega: OMEGA }, &pts);
    let worst = (&ae + &asr - &ac)
        .mapv(f64::abs)
        .fold(0.0_f64, |m, &v| nan_max(m, v));
    println!("max|A_erf + A_erfc - A_coul| = {worst:.3e}");
    assert!(worst < 1e-12, "erf + erfc != coulomb: {worst:.3e}");
    // erfc carries the short range: on the nucleus its block is not small,
    // far away it is (erfc(0.3 * 4.0) = 0.09).
    let kern = Md3c1e::new(&prep).unwrap();
    assert_eq!(kern.point_kernel(), PointKernel::Coulomb);
    let mut scr = kern.scratch();
    let def = kern
        .a_matrices(&pts, None, CosxScreen::none(), &mut scr)
        .unwrap()
        .a;
    assert_eq!(def, ac, "the default kernel must be Coulomb bit for bit");
    assert!(Md3c1e::new(&prep)
        .unwrap()
        .with_point_kernel(PointKernel::Erfc { omega: 0.0 })
        .is_err());
    assert!(Md3c1e::new(&prep)
        .unwrap()
        .with_point_kernel(PointKernel::Erf { omega: f64::NAN })
        .is_err());
}

struct Dens {
    mol: Molecule,
    prep: PreparedBasis,
    d: Array2<f64>,
}

fn converged_density() -> Dens {
    let (mol, prep) = water();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).expect("schwarz");
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let res = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).expect("rhf");
    assert!(res.converged);
    let d = res.density_total.clone();
    Dens { mol, prep, d }
}

fn exact_k(s: &Dens, op: Operator) -> Array2<f64> {
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &s.prep).expect("schwarz");
    let n = s.prep.nbasis();
    let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
    build_jk(&ctx, &s.prep, &bounds, 1e-14, &s.d, &mut j, &mut k).expect("jk");
    k
}

fn cosx_k(s: &Dens, op: Operator, g: AtomicGridConfig, fit: bool) -> Array2<f64> {
    let ctx = ParallelContext::default();
    let cfg = CosxConfig {
        grid: g,
        overlap_fit: fit,
        operator: op,
        ..CosxConfig::flat_reference()
    };
    let n = s.prep.nbasis();
    let mut kb = CosxK::new(&ctx, &s.mol, &s.prep, cfg, usize::MAX).expect("CosxK::new");
    let mut k = Array2::zeros((n, n));
    kb.build(&s.d, &mut k).expect("build");
    k
}

fn flat(n_radial: usize, n_angular: usize) -> AtomicGridConfig {
    AtomicGridConfig {
        n_radial,
        n_angular,
        ..Default::default()
    }
}

/// The grid limit for erf and erfc, plain and fitted: `max|K_cosx - K_exact|`
/// falls monotonically over three grids and ends below the bar; the energy
/// `-1/4 tr(D K)` follows.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn range_separated_cosx_converges_to_exact_k() {
    let s = converged_density();
    let grids = [flat(35, 110), flat(50, 194), flat(75, 302), flat(99, 590)];
    for op in [Operator::erfc(OMEGA), Operator::erf(OMEGA)] {
        let kx = exact_k(&s, op);
        for fit in [false, true] {
            let errs: Vec<f64> = grids
                .iter()
                .map(|g| max_abs_diff(&cosx_k(&s, op, g.clone(), fit), &kx))
                .collect();
            println!("{:?} fit={fit}: max|dK| = {errs:?}", op.kind);
            for w in errs.windows(2) {
                assert!(
                    w[1] < w[0],
                    "{:?} fit={fit}: not monotone under refinement: {errs:?}",
                    op.kind
                );
            }
            let last = *errs.last().unwrap();
            assert!(
                last < 1e-6,
                "{:?} fit={fit}: {last:.3e} at (99,590)",
                op.kind
            );
        }
    }
}

/// `K_erf + K_erfc = K_coulomb` on one grid with the default screened,
/// sparse, fitted builder. The fit is operator-independent and K is linear in
/// the kernel; erf and Coulomb share the Coulomb pair bound but erfc screens
/// with the attenuated one, so the identity holds to the screen's precision
/// (3.3e-11 measured), not to round-off (9e-16 before erfc had its own bound).
#[test]
fn k_erf_plus_k_erfc_is_k_coulomb() {
    let s = converged_density();
    let g = flat(50, 194);
    let kc = cosx_k(&s, Operator::coulomb(), g.clone(), true);
    let ke = cosx_k(&s, Operator::erf(OMEGA), g.clone(), true);
    let ks = cosx_k(&s, Operator::erfc(OMEGA), g, true);
    let worst = max_abs_diff(&(&ke + &ks), &kc);
    println!("max|K_erf + K_erfc - K_coul| = {worst:.3e}");
    assert!(worst < 1e-9, "{worst:.3e}");
}

#[test]
fn refusals() {
    let (mol, prep) = water();
    let ctx = ParallelContext::default();
    let make = |cfg: CosxConfig| CosxK::new(&ctx, &mol, &prep, cfg, usize::MAX).map(|_| ());
    let base = CosxConfig {
        operator: Operator::erfc(OMEGA),
        ..CosxConfig::flat_reference()
    };
    let e = make(CosxConfig {
        backend: CosxBackend::CosxA,
        screen_thresh: None,
        ..base.clone()
    })
    .unwrap_err();
    assert!(e.to_string().contains("md3c1e backend only"), "{e}");
    let e = make(CosxConfig {
        fp64_multiplier: 1e5,
        ..base.clone()
    })
    .unwrap_err();
    assert!(e.to_string().contains("Coulomb-only"), "{e}");
    let e = make(CosxConfig {
        operator: Operator::yukawa(1.0),
        ..base.clone()
    })
    .unwrap_err();
    assert!(e.to_string().contains("no point-charge kernel"), "{e}");
    let e = ferric_scf::cosx_gradient::check_gradient_supported(&base).unwrap_err();
    assert!(e.to_string().contains("Coulomb operator only"), "{e}");
    // The SCF driver refuses an attenuated COSX config even with a Coulomb ERI operator.
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let mut cfg = RhfConfig::default();
    cfg.k_builder = Some(ferric_scf::options::KBuilderKind::Cosx);
    cfg.cosx = base;
    let e = solve_rhf(&ctx, &mol, &prep, Operator::coulomb(), &bounds, &cfg)
        .map(|_| ())
        .unwrap_err();
    assert!(e.to_string().contains("Coulomb operator only"), "{e}");
}

/// The erfc-attenuated pair bound (`PairBounds::attenuate_erfc`): over every
/// shell pair and probe point (molecular grid points plus a line out to 30
/// Bohr), `max|A_erfc block| <= estimate <= coarse <= sphere(r, 0)`, the
/// attenuated bound never exceeds the Coulomb one, and far away it is orders
/// tighter (that is what it is for).
#[test]
fn erfc_pair_bound_never_underestimates() {
    use ferric_integrals::cosx_screen::PairBounds;
    let (mol, prep) = water();
    let g = AtomicGridConfig {
        n_radial: 12,
        n_angular: 26,
        ..Default::default()
    };
    let mut pts: Vec<[f64; 3]> = build_atomic_grid_pruned(&mol, &g, None)
        .expect("grid")
        .iter()
        .map(|p| p.xyz)
        .collect();
    pts.extend((0..60).map(|i| [0.13 + 0.5 * i as f64, -0.07, 0.21 + 0.1 * i as f64]));
    let a = a_matrices(&prep, PointKernel::Erfc { omega: OMEGA }, &pts);
    let coul = PairBounds::build(&prep).unwrap();
    let att = PairBounds::build(&prep)
        .unwrap()
        .attenuate_erfc(OMEGA)
        .unwrap();
    assert_eq!(att.erfc_omega(), Some(OMEGA));
    let kern = Md3c1e::new(&prep).unwrap();
    let nsh = kern.nshells();
    let (mut worst_ratio, mut tighter_1e3) = (0.0_f64, 0usize);
    for (q, r) in pts.iter().enumerate() {
        for s1 in 0..nsh {
            for s2 in 0..=s1 {
                let (o1, o2) = (kern.shell_offset(s1), kern.shell_offset(s2));
                let mut mx = 0.0_f64;
                for i in 0..kern.shell_dim(s1) {
                    for j in 0..kern.shell_dim(s2) {
                        mx = nan_max(mx, a[(q, o1 + i, o2 + j)].abs());
                    }
                }
                let fine = att.estimate(s1, s2, r);
                let coarse = att.coarse_estimate(s1, s2, r);
                let sphere = att.coarse_estimate_sphere(s1, s2, r, 0.0);
                // 1e-14: the erfc block is F_n - t^{2n+1} F_n, so far away its
                // computed value carries ~1e-16 of the Coulomb block as noise
                // (seen: |A| 1.0e-17 against a bound of 7.3e-18).
                assert!(
                    mx <= fine + 1e-14,
                    "pair ({s1},{s2}) point {q}: |A| {mx:.3e} > bound {fine:.3e}"
                );
                assert!(
                    fine <= coarse * (1.0 + 1e-12),
                    "fine {fine:.3e} > coarse {coarse:.3e}"
                );
                assert!(coarse <= sphere * (1.0 + 1e-12));
                assert!(fine <= coul.estimate(s1, s2, r) * (1.0 + 1e-12));
                assert!(coarse <= coul.coarse_estimate(s1, s2, r) * (1.0 + 1e-12));
                if fine > 1e-12 {
                    worst_ratio = nan_max(worst_ratio, mx / fine);
                }
                if att.coarse_estimate(s1, s2, r) < 1e-3 * coul.coarse_estimate(s1, s2, r) {
                    tighter_1e3 += 1;
                }
            }
        }
    }
    println!("erfc bound: max |A|/bound (bound > 1e-12) {worst_ratio:.3}, coarse >1e3x tighter on {tighter_1e3} (pair, point)s");
    assert!(tighter_1e3 > 0);
    assert!(PairBounds::build(&prep)
        .unwrap()
        .attenuate_erfc(0.0)
        .is_err());
    assert!(
        att.attenuate_erfc(OMEGA).is_err(),
        "double attenuation must be refused"
    );
}

/// The default (screened, t = 1e-7) erfc COSX K against the unscreened one
/// on the same grid: the attenuated screen drops only what it may.
#[test]
fn erfc_screen_error_is_below_the_screen_bar() {
    let s = converged_density();
    let ctx = ParallelContext::default();
    let n = s.prep.nbasis();
    let build = |screen: Option<f64>| {
        let cfg = CosxConfig {
            grid: flat(50, 194),
            operator: Operator::erfc(OMEGA),
            screen_thresh: screen,
            ..CosxConfig::flat_reference()
        };
        let mut kb = CosxK::new(&ctx, &s.mol, &s.prep, cfg, usize::MAX).unwrap();
        let mut k = Array2::zeros((n, n));
        kb.build(&s.d, &mut k).unwrap();
        (
            k,
            kb.last_timings().pairs_kept,
            kb.last_timings().pairs_total,
        )
    };
    let (k_scr, kept, total) = build(Some(ferric_scf::cosx_k::COSX_DEFAULT_SCREEN_THRESH));
    let (k_all, _, _) = build(None);
    let d = max_abs_diff(&k_scr, &k_all);
    println!("erfc screened vs unscreened: max|dK| = {d:.3e}, kept {kept} of {total}");
    assert!(d < 1e-8, "{d:.3e}");
}

#[test]
fn composite_operator_has_no_point_kernel() {
    use ferric_integrals::operator::{Operator, OperatorKind};
    let op = Operator::composite(&[(2.0, OperatorKind::Coulomb, 0.0)]);
    assert!(PointKernel::from_operator(&op).is_err());
}

#[test]
fn huge_omega_kernel_stays_finite() {
    let (mol, prep) = water();
    let pts = probes(&mol);
    let a = a_matrices(&prep, PointKernel::Erf { omega: 1e155 }, &pts);
    assert!(a.iter().all(|v| v.is_finite()));
}
