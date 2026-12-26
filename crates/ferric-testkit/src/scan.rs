//! Fine distance scans: does an energy step as the atoms move?

use ferric_core::mol::Molecule;

/// The water dimer of S22 at `points` distances `step` (Angstrom) apart: the
/// second molecule moves away along the line through the two oxygens.
pub fn water_dimer(points: usize, step: f64) -> Vec<Molecule> {
    let path = crate::paths::testdata("molecules/s22/water_dimer.xyz");
    let text = std::fs::read_to_string(&path).expect("read the water dimer");
    let atoms: Vec<(&str, [f64; 3])> = text
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut f = l.split_whitespace();
            let symbol = f.next().expect("symbol");
            (symbol, [0; 3].map(|_| f.next().unwrap().parse().unwrap()))
        })
        .collect();
    let along: [f64; 3] = std::array::from_fn(|k| atoms[3].1[k] - atoms[0].1[k]);
    let length = along.iter().map(|x| x * x).sum::<f64>().sqrt();
    (0..points)
        .map(|p| {
            let mut xyz = format!("{}\nwater dimer, point {p}\n", atoms.len());
            for (n, (symbol, at)) in atoms.iter().enumerate() {
                let shift = if n < 3 { 0.0 } else { p as f64 * step / length };
                let at: [f64; 3] = std::array::from_fn(|k| at[k] + shift * along[k]);
                xyz += &format!("{symbol} {:.12} {:.12} {:.12}\n", at[0], at[1], at[2]);
            }
            Molecule::parse_xyz(&xyz, 0, 1).expect("scan geometry")
        })
        .collect()
}

/// The largest distance of `y`, sampled at even steps, from its least-squares
/// polynomial of the given degree.
pub fn polynomial_residual(y: &[f64], degree: usize) -> f64 {
    let n = y.len();
    assert!(n > degree + 1, "{n} points cannot test degree {degree}");
    let x = |k: usize| 2.0 * k as f64 / (n - 1) as f64 - 1.0;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mean = y.iter().sum::<f64>() / n as f64;
    let mut rest: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for d in 0..=degree {
        let mut p: Vec<f64> = (0..n).map(|k| x(k).powi(d as i32)).collect();
        // twice: the second pass restores orthogonality to rounding
        for _ in 0..2 {
            for q in &basis {
                let c = dot(&p, q);
                p.iter_mut().zip(q).for_each(|(p, q)| *p -= c * q);
            }
        }
        let norm = dot(&p, &p).sqrt();
        p.iter_mut().for_each(|p| *p /= norm);
        let c = dot(&rest, &p);
        rest.iter_mut().zip(&p).for_each(|(r, p)| *r -= c * p);
        basis.push(p);
    }
    rest.iter().fold(0.0, |m, r| m.max(r.abs()))
}

/// The largest fourth difference of `y`, sampled at even steps `h`. For a smooth
/// `y` it falls 16-fold when `h` is halved, for one with a step not at all.
pub fn fourth_difference(y: &[f64]) -> f64 {
    let d = |w: &[f64]| (w[0] - 4.0 * w[1] + 6.0 * w[2] - 4.0 * w[3] + w[4]).abs();
    y.windows(5).map(d).fold(0.0, f64::max)
}

/// Asserts that a `smooth` energy scan follows a quartic at least 100 times
/// closer than the `sharp` one, which must step or the scan shows nothing.
/// Prints both residuals. `floor` is the noise of one energy: a sharp residual
/// not 100 times above it cannot carry the comparison.
pub fn assert_smooth(what: &str, smooth: &[f64], sharp: &[f64], floor: f64) {
    let [s, h] = [smooth, sharp].map(|y| polynomial_residual(y, 4));
    println!("{what}: residual from a quartic, smooth {s:.2e} Ha, sharp {h:.2e} Ha");
    assert!(
        h > 100.0 * floor,
        "{what}: the control does not step: {h:.2e}"
    );
    assert!(100.0 * s < h, "{what}: {s:.2e} against {h:.2e} Ha");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quartic_has_no_residual_and_a_step_has_its_own() {
        let f = |k: usize| 3.0 - 0.1 * k as f64 + 1e-3 * (k as f64).powi(4);
        let smooth: Vec<f64> = (0..21).map(f).collect();
        assert!(polynomial_residual(&smooth, 4) < 1e-12);
        let step: Vec<f64> = (0..21).map(|k| f(k) + f64::from(u8::from(k > 9))).collect();
        assert!(polynomial_residual(&step, 4) > 0.2);
    }

    #[test]
    fn the_scan_moves_the_second_molecule_only() {
        let m = water_dimer(3, 0.002);
        let at = |p: usize, a: usize| {
            let a = &m[p].atoms[a];
            [a.x, a.y, a.zpos]
        };
        assert_eq!(at(0, 0), at(2, 0));
        let moved: f64 = (0..3).map(|k| (at(2, 3)[k] - at(0, 3)[k]).powi(2)).sum();
        let bohr = 0.004 * ferric_core::units::BOHR_PER_ANG;
        assert!((moved.sqrt() - bohr).abs() < 1e-9, "{}", moved.sqrt());
    }
}
