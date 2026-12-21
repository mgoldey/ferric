//! Grid evaluation at the top of the supported angular momentum, and beyond it.
//!
//! The angular code (`ao_grid::shell_values` and its gradient / Hessian
//! twins) implements s..g, pure and Cartesian, so the largest shell it can
//! fill has 15 functions (Cartesian g). `eval_basis_on_grid` used a
//! `[0.0; 10]` per-shell buffer sliced to the shell's function count, so a
//! Cartesian g shell (15) panicked with a slice-index error, and so did a
//! pure h shell (11) that should have been the typed
//! `GtoEvalError::UnsupportedL`. Pure h is reachable with bundled sets (the
//! orbital basis cc-pVQZ for Sc-Zn, and auxiliary sets such as
//! def2-universal-jkfit that `ferric.run_*` response paths evaluate on a cube
//! grid); Cartesian g only through a user BSE JSON whose `function_type` is
//! Cartesian. A Cartesian h shell (21 functions) overran even the 15-slot
//! buffers of the plan evaluator.
//!
//! Every evaluation below runs under `catch_unwind` (with the panic report
//! silenced) and asserts it did not panic, so the old code fails an
//! ASSERTION, not the harness.

use ferric_core::basis::{BasisSet, Shell};
use ferric_core::mol::Molecule;
use ferric_integrals::ao_grid::{
    eval_basis_on_grid, eval_basis_on_points, grid_index, GridSpec, GtoEvalError,
};
use ndarray::Array2;
use std::collections::HashMap;
use std::panic::{catch_unwind, set_hook, take_hook, AssertUnwindSafe};
use std::sync::Mutex;

/// Serialises the panic-hook swap in [`quiet`] across this binary's tests.
static HOOK: Mutex<()> = Mutex::new(());

/// Run `f`, catching a panic without printing it, so the only panic report a
/// failing run produces is the caller's `assert!` (a mutation runner then
/// sees an assertion failure, not the caught slice-index panic).
fn quiet<T>(f: impl FnOnce() -> T) -> std::thread::Result<T> {
    let _g = HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = take_hook();
    set_hook(Box::new(|_| {}));
    let r = catch_unwind(AssertUnwindSafe(f));
    set_hook(prev);
    r
}

/// One He atom off the origin (Bohr) so no Cartesian monomial vanishes by
/// symmetry on the grid.
fn atom() -> Molecule {
    Molecule::parse_xyz("1\nX\nHe 0.11 -0.23 0.17\n", 0, 1).unwrap()
}

fn basis(shells: Vec<Shell>) -> BasisSet {
    let mut map = HashMap::new();
    map.insert(2, shells);
    BasisSet {
        name: "hand-built".into(),
        shells: map,
        ecps: HashMap::new(),
    }
}

fn shell(l: i32, pure: bool, exponents: &[f64], coefficients: &[f64]) -> Shell {
    Shell {
        l,
        pure,
        exponents: exponents.to_vec(),
        coefficients: coefficients.to_vec(),
    }
}

/// An `n × n × n` grid with spacing 0.4 Bohr around the origin.
fn grid(n: usize) -> GridSpec {
    let h = 0.4;
    let o = -0.5 * h * (n as f64 - 1.0);
    GridSpec {
        origin: [o, o + 0.05, o - 0.03],
        n_x: n,
        n_y: n,
        n_z: n,
        step_x: [h, 0.0, 0.0],
        step_y: [0.0, h, 0.0],
        step_z: [0.0, 0.0, h],
    }
}

/// The grid's points in `eval_basis_on_grid`'s column order.
fn points(g: &GridSpec) -> Vec<[f64; 3]> {
    let mut pts = vec![[0.0; 3]; g.n_x * g.n_y * g.n_z];
    for ix in 0..g.n_x {
        for iy in 0..g.n_y {
            for iz in 0..g.n_z {
                pts[grid_index(g, ix, iy, iz)] = [
                    g.origin[0] + ix as f64 * g.step_x[0],
                    g.origin[1] + iy as f64 * g.step_y[1],
                    g.origin[2] + iz as f64 * g.step_z[2],
                ];
            }
        }
    }
    pts
}

fn on_grid(mol: &Molecule, bs: &BasisSet, g: &GridSpec) -> Result<Array2<f64>, GtoEvalError> {
    let r = quiet(|| eval_basis_on_grid(mol, bs, g));
    assert!(
        r.is_ok(),
        "eval_basis_on_grid panicked instead of returning"
    );
    r.unwrap()
}

/// Independent closed form of one normalized Cartesian-g primitive
/// `N(α, 4) x^a y^b z^c exp(-α r²)`, with libint2's Cartesian order and
/// normalization (every component carries the x^l factor
/// `N(α, l) = (2α/π)^{3/4} (4α)^{l/2} / sqrt((2l-1)!!)`).
fn cartesian_g_direct(alpha: f64, d: [f64; 3]) -> [f64; 15] {
    let n = (2.0 * alpha / std::f64::consts::PI).powf(0.75) * (4.0 * alpha).powi(2) / 105f64.sqrt();
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let rad = n * (-alpha * r2).exp();
    let mut out = [0.0; 15];
    let mut k = 0;
    for a in (0..=4).rev() {
        for b in (0..=(4 - a)).rev() {
            let c = 4 - a - b;
            out[k] = rad * d[0].powi(a) * d[1].powi(b) * d[2].powi(c);
            k += 1;
        }
    }
    out
}

/// A Cartesian g shell (15 functions) evaluates, on both the serial
/// (< 512 points) and the parallel route, to the closed form and to the plan
/// evaluator (`eval_basis_on_points`, separate buffers and driver).
#[test]
fn cartesian_g_on_grid_matches_closed_form_and_plan() {
    let mol = atom();
    let alpha = 0.83;
    // s, Cartesian g, pure g: the g shells' rows start after the s row.
    let bs = basis(vec![
        shell(0, false, &[1.2], &[1.0]),
        shell(4, false, &[alpha], &[1.0]),
        shell(4, true, &[0.6, 1.9], &[0.7, 0.4]),
    ]);
    let c = [mol.atoms[0].x, mol.atoms[0].y, mol.atoms[0].zpos];
    for n in [5usize, 9] {
        let g = grid(n);
        let npts = n * n * n;
        assert_eq!(npts >= 512, n == 9, "one serial and one parallel grid");
        let chi = on_grid(&mol, &bs, &g).expect("Cartesian g is supported");
        assert_eq!(chi.dim(), (1 + 15 + 9, npts));
        let pts = points(&g);
        let plan = eval_basis_on_points(&mol, &bs, &pts).unwrap();
        // Same angular code and radial products: bitwise.
        assert_eq!(chi, plan, "grid route != plan route (n = {n})");
        let mut worst = 0.0_f64;
        for (k, p) in pts.iter().enumerate() {
            let want = cartesian_g_direct(alpha, [p[0] - c[0], p[1] - c[1], p[2] - c[2]]);
            for (i, w) in want.iter().enumerate() {
                let got = chi[(1 + i, k)];
                worst = worst.max((got - w).abs() / w.abs().max(1e-3));
            }
        }
        assert!(
            worst < 1e-13,
            "Cartesian g vs closed form: rel err {worst:.2e} (n = {n})"
        );
    }
}

/// Shells above g are a typed `UnsupportedL`, never a panic, on every route
/// that collects a molecule's shells.
#[test]
fn shells_above_g_are_a_typed_error() {
    let mol = atom();
    for (l, pure) in [(5, true), (5, false), (6, true)] {
        let bs = basis(vec![
            shell(0, false, &[1.2], &[1.0]),
            shell(l, pure, &[0.9], &[1.0]),
        ]);
        for n in [5usize, 9] {
            let r = on_grid(&mol, &bs, &grid(n));
            assert!(
                matches!(r, Err(GtoEvalError::UnsupportedL { l: got }) if got == l),
                "l = {l} pure = {pure} n = {n}: expected UnsupportedL, got {:?}",
                r.map(|a| a.dim())
            );
        }
        let pts = points(&grid(5));
        let r = quiet(|| eval_basis_on_points(&mol, &bs, &pts));
        assert!(r.is_ok(), "plan route panicked for l = {l} pure = {pure}");
        let r = r.unwrap();
        assert!(
            matches!(r, Err(GtoEvalError::UnsupportedL { l: got }) if got == l),
            "plan route l = {l} pure = {pure}: expected UnsupportedL"
        );
    }
}
