//! Weekly validation of the Gamma-point open-shell meta-GGA forces and stress
//! (`ferric_pbc::gamma_mgga::gamma_{uks,roks}_mgga_{gradient,stress}`, issue
//! #492); the per-commit anchors are `pbc_gamma_open_mgga_derivs.rs`.
//!
//! * `open_shell_scan_stress_h_sweep`: the stress FD of the Gamma SCAN energy
//!   at h = 2e-4, 1e-4 and 5e-5 on three strain components (`(0,0)`, `(2,2)`,
//!   `(0,2)`), UKS and ROKS. Physics hypothesis: the miss is the h^2
//!   truncation of this cell's stress (it falls 4x per halving of h and the
//!   Richardson-extrapolated FD agrees to the SCF floor); artifact hypothesis:
//!   a route defect would not scale with h^2.
//! * `open_shell_r2scan_stress_matches_fd`: r2SCAN stress (UKS, ROKS) at the
//!   per-commit step.
//! * `open_shell_scan_force_full_row`: the whole force component row.

mod common;
#[path = "gamma_open_mgga_derivs_support/mod.rs"]
mod support;

use support::*;

/// Richardson-extrapolated FD agreement bar of the stress (the h^2 term
/// removed; what is left is the SCF / grid floor of the FD itself).
const RICHARDSON_BAR: f64 = 5e-8;

fn sweep(spin: Spin, f: &str, comps: &[(usize, usize)]) {
    let g = gamma(cell_of(&H3), f, spin);
    let an = stress(&g, None);
    for &(i, j) in comps {
        let a = an.de_deps[i][j];
        let fd = |h: f64| {
            let c = cell_of(&H3);
            (energy(strained(&c, i, j, h), f, spin) - energy(strained(&c, i, j, -h), f, spin))
                / (2.0 * h)
        };
        let (f4, f2, f1) = (fd(2e-4), fd(1e-4), fd(5e-5));
        let (r4, r2, r1) = ((a - f4).abs(), (a - f2).abs(), (a - f1).abs());
        let rich = (a - (4.0 * f1 - f2) / 3.0).abs();
        eprintln!(
            "{spin:?} {f} eps_{i}{j}: analytic {a:+.10e} |diff| h=2e-4 {r4:.2e} 1e-4 {r2:.2e} \
             5e-5 {r1:.2e} Richardson {rich:.2e}"
        );
        assert!(a.abs() > 1e-3, "a non-zero component");
        // h^2 scaling: each halving cuts the miss by ~4 (1e-9 floor guards a
        // component whose truncation is already at the SCF floor).
        assert!(r4 < 1e-9 || r4 / r2 > 2.5, "h^2 scaling: {r4:e} / {r2:e}");
        assert!(r2 < 1e-9 || r2 / r1 > 2.5, "h^2 scaling: {r2:e} / {r1:e}");
        assert!(rich < RICHARDSON_BAR, "Richardson {rich:e}");
    }
}

#[ignore = "validation: h sweep and Richardson of the Gamma UKS SCAN stress"]
#[test]
fn open_shell_scan_stress_h_sweep_uks() {
    sweep(Spin::Uks, "SCAN", &[(0, 0), (2, 2), (1, 2)]);
}

#[ignore = "validation: h sweep and Richardson of the Gamma ROKS SCAN stress"]
#[test]
fn open_shell_scan_stress_h_sweep_roks() {
    sweep(Spin::Roks, "SCAN", &[(0, 0), (2, 2), (1, 2)]);
}

#[ignore = "validation: Gamma open-shell r2SCAN stress vs FD"]
#[test]
fn open_shell_r2scan_stress_matches_fd() {
    for spin in [Spin::Uks, Spin::Roks] {
        stress_case(spin, "r2SCAN", &[]);
    }
}

#[ignore = "validation: Gamma open-shell SCAN force, every component of the first two atoms"]
#[test]
fn open_shell_scan_force_full_row() {
    let row: Vec<(usize, usize)> = (0..2).flat_map(|a| (0..3).map(move |x| (a, x))).collect();
    for spin in [Spin::Uks, Spin::Roks] {
        let g = gamma(cell_of(&H3), "SCAN", spin);
        let an = force(&g, None);
        let fd = fd_force("SCAN", spin, &row);
        let w = worst_force(&an.grad, &fd, &row);
        eprintln!("{spin:?} SCAN: full-row force vs FD {w:.2e}");
        assert!(w < FD_BAR, "{spin:?}: {w:e}");
    }
}
