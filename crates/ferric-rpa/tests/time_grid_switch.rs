//! The imaginary-time grid adds two times whenever 12 do not reach the kernel bound
//! (`time_quadrature::time_grid`). Which of 12 or 14 a range gets changes with the lowest gap
//! in no smooth way, so the energy must not move where it changes: a model response through
//! the public grid function, at the size of the long-range ring of a dodecane (about -0.08 Ha).

use ferric_quadrature::elliptic::EllipticRule;
use ferric_rpa::time_quadrature::{time_grid, DEFAULT_TIMES};

const HIGHEST: f64 = 4.6;
const FREQUENCIES: usize = 20;

/// Model excitations: 40 gaps from 0.9 to 4.5 Eh with equal weight, scaled so that the static
/// response `x(0)` is 1.1. The ring `Σ_m w_m (ln(1 + x_m) - x_m) / 2π` of the exponential sum
/// of the grid built for `(lowest, HIGHEST)`, and the number of times.
fn ring(lowest: f64) -> (usize, f64) {
    let n = 40;
    let gaps: Vec<f64> = (0..n)
        .map(|i| 0.9 * (4.5_f64 / 0.9).powf(i as f64 / (n - 1) as f64))
        .collect();
    let scale = 1.1 / gaps.iter().map(|d| 1.0 / d).sum::<f64>();
    let rule = EllipticRule::new(FREQUENCIES, lowest, HIGHEST).unwrap();
    let grid = time_grid((lowest, HIGHEST), (&rule.nodes, &rule.weights)).unwrap();
    let ring = rule
        .weights
        .iter()
        .enumerate()
        .map(|(m, w)| {
            let x: f64 = gaps
                .iter()
                .map(|d| {
                    let sum: f64 = grid
                        .times
                        .iter()
                        .zip(grid.weights.column(m))
                        .map(|(t, g)| g * (-d * t).exp())
                        .sum();
                    scale * sum
                })
                .sum();
            w * ((1.0 + x).ln() - x)
        })
        .sum::<f64>()
        / (2.0 * std::f64::consts::PI);
    (grid.times.len(), ring)
}

/// Scanning the lowest gap down from 0.40 Eh, the first grid that has more times than its
/// neighbour is a switch from 12 to 14: the ring on both sides differs by less than 1e-8 Ha.
#[test]
fn the_ring_has_no_step_where_the_grid_gets_two_more_times() {
    let mut above = (0.40, ring(0.40));
    assert_eq!(above.1 .0, DEFAULT_TIMES, "the scan starts at the default");
    for k in 1..=100 {
        let lowest = 0.40 - 0.002 * k as f64;
        let here = (lowest, ring(lowest));
        if here.1 .0 != above.1 .0 {
            let step = (here.1 .1 - above.1 .1).abs();
            println!(
                "gap {:.3} -> {:.3} Eh: {} -> {} times, ring {:.12} -> {:.12}, step {step:.2e} Ha",
                above.0, here.0, above.1 .0, here.1 .0, above.1 .1, here.1 .1
            );
            assert_eq!((above.1 .0, here.1 .0), (DEFAULT_TIMES, DEFAULT_TIMES + 2));
            assert!(step < 1e-8, "step of the ring {step:e} Ha at the switch");
            return;
        }
        above = here;
    }
    panic!("no switch from 12 to 14 times between 0.40 and 0.20 Eh");
}
