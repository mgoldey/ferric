//! The variable-cell coordinates of `ferric_pbc::cellopt` against central
//! finite differences of a smooth analytic periodic energy with a known stress.
//!
//! The toy energy is a two-term Gaussian pair potential summed over a FIXED
//! integer block of images plus a `c / Omega` volume term (the shape of an
//! Ewald background). Its stress is the exact virial
//! `sigma_ab = Omega^-1 [ 1/2 sum phi'(d) d_a d_b / d - delta_ab E_vol ]`, and
//! its forces are the pair forces, so the composite gradient of
//! `CellCoords::gradient` has a closed-form oracle that does not touch ferric's
//! SCF: only the coordinate chain (F, F^-T, F^T, the symmetric DOF map, the
//! pressure term) is under test.

use ferric_pbc::cellopt::{
    stress_residual_max, CellCoords, CellGradMutation, CellMode, DeformedCell, Mat3,
};

const NIMG: i64 = 3;
const C_VOL: f64 = 2.5;

fn phi(d: f64) -> (f64, f64) {
    // phi = 3 exp(-d^2/1.6) - 2 exp(-d^2/6.0); returns (phi, dphi/dd).
    let (a, wa, b, wb) = (3.0, 1.6, 2.0, 6.0);
    let ea = a * (-d * d / wa).exp();
    let eb = b * (-d * d / wb).exp();
    (ea - eb, -2.0 * d / wa * ea + 2.0 * d / wb * eb)
}

fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `(E, dE/dr flat, sigma)` of the toy at `lattice` (rows) and `pos` (flat).
fn toy(lattice: &Mat3, pos: &[f64]) -> (f64, Vec<f64>, Mat3) {
    let n = pos.len() / 3;
    let omega = det(lattice).abs();
    let mut e_pair = 0.0;
    let mut g = vec![0.0; 3 * n];
    let mut w = [[0.0; 3]; 3];
    for i in 0..n {
        for j in 0..n {
            for n1 in -NIMG..=NIMG {
                for n2 in -NIMG..=NIMG {
                    for n3 in -NIMG..=NIMG {
                        if i == j && n1 == 0 && n2 == 0 && n3 == 0 {
                            continue;
                        }
                        let mut d = [0.0; 3];
                        for c in 0..3 {
                            d[c] = pos[3 * i + c] - pos[3 * j + c]
                                + n1 as f64 * lattice[0][c]
                                + n2 as f64 * lattice[1][c]
                                + n3 as f64 * lattice[2][c];
                        }
                        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        let (p, dp) = phi(r);
                        e_pair += 0.5 * p;
                        if i != j {
                            for c in 0..3 {
                                g[3 * i + c] += dp * d[c] / r;
                            }
                        }
                        for a in 0..3 {
                            for b in 0..3 {
                                w[a][b] += 0.5 * dp * d[a] * d[b] / r;
                            }
                        }
                    }
                }
            }
        }
    }
    let e_vol = C_VOL / omega;
    let mut sigma = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            sigma[a][b] = (w[a][b] - if a == b { e_vol } else { 0.0 }) / omega;
        }
    }
    (e_pair + e_vol, g, sigma)
}

const LATTICE0: Mat3 = [[3.1, 0.2, -0.1], [0.7, 2.8, 0.3], [-0.4, 0.5, 3.4]];
const POS0: [f64; 9] = [0.1, 0.2, 0.3, 1.4, 1.1, 0.9, 2.2, 0.5, 1.7];

/// Enthalpy of the optimizer vector through the toy.
fn enthalpy(cc: &CellCoords, x: &[f64], p: f64) -> f64 {
    let at = cc.physical(x).unwrap();
    let (e, _, _) = toy(&at.lattice, &at.positions);
    CellCoords::enthalpy(e, p, at.volume)
}

fn analytic(
    cc: &CellCoords,
    x: &[f64],
    p: f64,
    m: Option<CellGradMutation>,
) -> (Vec<f64>, DeformedCell) {
    let at = cc.physical(x).unwrap();
    let (_, g, sigma) = toy(&at.lattice, &at.positions);
    (cc.gradient_with(&at, &g, &sigma, p, m).unwrap(), at)
}

fn fd(cc: &CellCoords, x: &[f64], p: f64) -> Vec<f64> {
    let h = 1e-5;
    (0..x.len())
        .map(|k| {
            let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
            xp[k] += h;
            xm[k] -= h;
            (enthalpy(cc, &xp, p) - enthalpy(cc, &xm, p)) / (2.0 * h)
        })
        .collect()
}

fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max)
}

/// A state far from `F = I` (strains up to ~15 %, triclinic reference).
fn far_state(cc: &CellCoords, scale: f64) -> Vec<f64> {
    let mut x = cc.initial(&POS0).unwrap();
    let l = cc.length();
    let n = x.len();
    let cell = match cc.mode() {
        CellMode::Full => vec![0.12, -0.08, 0.15, 0.10, -0.07, 0.05],
        CellMode::Isotropic => vec![0.11],
    };
    for (k, v) in cell.iter().enumerate() {
        x[n - cell.len() + k] = v * l * scale;
    }
    // Move the reference-frame atoms too.
    for (k, d) in [0.05, -0.03, 0.04, -0.02, 0.06, 0.01, 0.03, -0.05, 0.02]
        .iter()
        .enumerate()
    {
        x[k] += d;
    }
    x
}

#[test]
fn identity_state_is_the_reference_cell() {
    let cc = CellCoords::new(CellMode::Full, LATTICE0, 3).unwrap();
    let x = cc.initial(&POS0).unwrap();
    let at = cc.physical(&x).unwrap();
    assert_eq!(at.lattice, LATTICE0);
    assert_eq!(at.positions, POS0.to_vec());
    assert!((at.volume - det(&LATTICE0).abs()).abs() < 1e-12);
    assert_eq!(x.len(), 9 + 6);
}

#[test]
fn composite_gradient_matches_fd_full_cell_far_from_identity() {
    let cc = CellCoords::new(CellMode::Full, LATTICE0, 3).unwrap();
    for p in [0.0, 4.0e-4, -2.0e-4] {
        for scale in [0.0, 1.0] {
            let x = far_state(&cc, scale);
            let (g, at) = analytic(&cc, &x, p, None);
            let f = fd(&cc, &x, p);
            let err = max_err(&g, &f);
            let big = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            eprintln!(
                "full P={p} scale={scale}: max|g|={big:.3e} err={err:.3e} vol={:.3}",
                at.volume
            );
            assert!(big > 1e-3, "the oracle must be a non-trivial gradient");
            assert!(err < 5e-8, "full cell gradient vs FD: {err:e} (P={p})");
        }
    }
}

#[test]
fn composite_gradient_matches_fd_isotropic() {
    let cc = CellCoords::new(CellMode::Isotropic, LATTICE0, 3).unwrap();
    assert_eq!(cc.len(), 10);
    for p in [0.0, 6.0e-4] {
        let x = far_state(&cc, 1.0);
        let (g, _) = analytic(&cc, &x, p, None);
        let f = fd(&cc, &x, p);
        let err = max_err(&g, &f);
        eprintln!("isotropic P={p}: err={err:.3e}");
        assert!(err < 5e-8, "isotropic gradient vs FD: {err:e} (P={p})");
    }
}

#[test]
fn isotropic_deformation_keeps_the_cell_shape() {
    let cc = CellCoords::new(CellMode::Isotropic, LATTICE0, 3).unwrap();
    let x = far_state(&cc, 1.0);
    let at = cc.physical(&x).unwrap();
    let s = 1.0 + 0.11;
    for i in 0..3 {
        for c in 0..3 {
            assert!((at.lattice[i][c] - s * LATTICE0[i][c]).abs() < 1e-12);
        }
    }
    assert!((at.volume - s.powi(3) * det(&LATTICE0).abs()).abs() < 1e-9);
}

#[test]
fn each_gradient_mutant_misses_finite_differences() {
    let cc = CellCoords::new(CellMode::Full, LATTICE0, 3).unwrap();
    let p = 4.0e-4;
    let x = far_state(&cc, 1.0);
    let f = fd(&cc, &x, p);
    let clean = max_err(&analytic(&cc, &x, p, None).0, &f);
    assert!(clean < 5e-8);
    for m in [
        CellGradMutation::SigmaSign,
        CellGradMutation::NoFInvT,
        CellGradMutation::NoPressure,
        CellGradMutation::AtomsUnmapped,
    ] {
        let err = max_err(&analytic(&cc, &x, p, Some(m)).0, &f);
        eprintln!("mutant {m:?}: max |g - FD| = {err:.3e} (clean {clean:.1e})");
        assert!(err > 1e-4, "{m:?} must miss the FD gradient, got {err:e}");
    }
    // The mutants are not all caught by the same DOFs: pressure vanishes at P = 0.
    let f0 = fd(&cc, &x, 0.0);
    let err = max_err(
        &analytic(&cc, &x, 0.0, Some(CellGradMutation::NoPressure)).0,
        &f0,
    );
    assert!(err < 5e-8, "NoPressure is a no-op at P = 0 ({err:e})");
}

#[test]
fn toy_stress_is_the_strain_derivative_of_the_toy_energy() {
    // The oracle itself: sigma = Omega^-1 dE/d eps by central strain differences.
    let (e0, _, sigma) = toy(&LATTICE0, &POS0);
    let _ = e0;
    let omega = det(&LATTICE0).abs();
    let h = 1e-6;
    for a in 0..3 {
        for b in 0..3 {
            let e_at = |s: f64| {
                let mut eps = [[0.0; 3]; 3];
                eps[a][b] = s;
                let ap = |v: [f64; 3]| {
                    let mut o = v;
                    for i in 0..3 {
                        o[i] += eps[i][0] * v[0] + eps[i][1] * v[1] + eps[i][2] * v[2];
                    }
                    o
                };
                let lat = [ap(LATTICE0[0]), ap(LATTICE0[1]), ap(LATTICE0[2])];
                let mut pos = Vec::new();
                for r in POS0.chunks(3) {
                    pos.extend_from_slice(&ap([r[0], r[1], r[2]]));
                }
                toy(&lat, &pos).0
            };
            let d = (e_at(h) - e_at(-h)) / (2.0 * h) / omega;
            assert!(
                (d - sigma[a][b]).abs() < 1e-8,
                "({a},{b}): {d} vs {}",
                sigma[a][b]
            );
        }
    }
}

#[test]
fn a_collapsing_step_and_bad_inputs_are_refused() {
    let cc = CellCoords::new(CellMode::Isotropic, LATTICE0, 3).unwrap();
    let mut x = cc.initial(&POS0).unwrap();
    *x.last_mut().unwrap() = -0.8 * cc.length();
    assert!(cc
        .physical(&x)
        .unwrap_err()
        .to_string()
        .contains("collapsed"));
    x[0] = f64::NAN;
    assert!(cc.physical(&x).is_err());
    assert!(cc.physical(&x[..4]).is_err());
    assert!(CellCoords::new(
        CellMode::Full,
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        1
    )
    .is_err());
}

#[test]
fn stress_residual_ignores_the_antisymmetric_part_and_rejects_nan() {
    let s = [[-0.01, 0.002, 0.0], [-0.002, -0.01, 0.0], [0.0, 0.0, -0.01]];
    assert!(stress_residual_max(&s, 0.01) < 1e-15);
    let mut bad = s;
    bad[2][1] = f64::NAN;
    assert!(stress_residual_max(&bad, 0.01).is_infinite());
}

#[test]
fn isotropic_residual_is_the_pressure_only() {
    // A deviatoric stress is not a residual of a fixed shape; the pressure is.
    let dev = [[0.002, 0.0, 0.0], [0.0, -0.002, 0.0], [0.0, 0.0, 0.0]];
    assert!(CellMode::Isotropic.stress_residual(&dev, 0.0) < 1e-18);
    assert!((CellMode::Full.stress_residual(&dev, 0.0) - 0.002).abs() < 1e-15);
    let p = [[-0.01, 0.0, 0.0], [0.0, -0.02, 0.0], [0.0, 0.0, -0.03]];
    assert!((CellMode::Isotropic.stress_residual(&p, 0.0) - 0.02).abs() < 1e-15);
    assert!(CellMode::Isotropic.stress_residual(&p, 0.02) < 1e-15);
    let mut nan = p;
    nan[1][1] = f64::NAN;
    assert!(CellMode::Isotropic.stress_residual(&nan, 0.0).is_infinite());
}
