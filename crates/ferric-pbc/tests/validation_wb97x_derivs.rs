//! Weekly validation of the k-point wB97X (libxc `HYB_GGA_XC_WB97X`) FORCE and
//! STRESS, RKS / UKS / ROKS, dense-AFT and RS-GDF J/K (issue #492, item
//! "RSH force and stress beyond HSE06 / CAM-B3LYP"). Until this file
//! `check_validated_rsh_deriv` refused every range-separated hybrid except
//! HSE06 and CAM-B3LYP.
//!
//! The force and stress code is generic in `(c_sr, c_lr, omega)` plus the libxc
//! short-range-attenuated GGA exchange; wB97X differs from the validated pair
//! in all three parameters (c_sr = 0.157706, c_lr = 1, omega = 0.3) and in the
//! GGA kernel (a B97-type power series in the reduced gradient, with its own
//! correlation). That is a REAL test of "any libxc CAM GGA hybrid", not a
//! relabelling.
//!
//! Oracles (the issue's list: FD of ferric's own energy, PySCF energy where it
//! supports the case):
//!
//! * the energy ferric differentiates equals PySCF `KRKS` / `KUKS` / `KROKS`
//!   wB97X (`scripts/gen_pyscf_wb97x_refs.py`, AFTDF, ewald, UniformGrids 41^3);
//! * the analytic force / stress equals the central FD of the converged SCF
//!   energy (fresh SCF per point), with the h^2 truncation floor of the
//!   existing HSE06 / CAM-B3LYP rows (force bar 2e-8 at h = 5e-5, stress
//!   Richardson bar 2e-8);
//! * the attenuated pieces are live (non-zero) so the FD exercises them.
//!
//! MEASURED: each test prints its rows (see the PR body).

mod common;
#[path = "krsh_force_support/mod.rs"]
mod dsup;
#[path = "kuks_rsh_rsgdf_force_support/mod.rs"]
mod osup;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;
#[path = "kuks_rsh_stress_support/mod.rs"]
mod ssup;

use common::*;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::PeriodicGrid;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{solve_krks_on_grid, KRksConfig};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kroks::{solve_kroks_on_grid, KRoksConfig};
use ferric_pbc::kuks::{solve_kuks_on_grid, KUksConfig};
use ferric_pbc::lattice::Cell;

const WB: &str = "HYB_GGA_XC_WB97X";
const PIN_MESH: usize = 41;
const OMEGA_HCORE: f64 = 0.8;

fn pin(cell: &str, spin: &str, n: [usize; 3]) -> f64 {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/reference/pbc_wb97x_rsh.json"
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("pin json")).unwrap();
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["cell"] == cell && r["spin"] == spin && r["kmesh"] == serde_json::json!(n))
        .unwrap_or_else(|| panic!("no pin {cell} {spin} {n:?}"))["e_tot"]
        .as_f64()
        .unwrap()
}

fn grid(cell: &Cell) -> PeriodicGrid {
    PeriodicGrid::uniform(cell, [PIN_MESH; 3]).unwrap()
}

/// The three energies against PySCF (dense AFT, ewald).
#[test]
#[ignore = "validation: wB97X energy vs PySCF KRKS / KUKS / KROKS, 5 SCFs"]
fn wb97x_energy_matches_pyscf() {
    let bs = pyscf_sto3g_h();
    let h3d = ssup::h3d();
    let h2s = ssup::h2s();
    for n in [[1, 1, 1], [1, 1, 2]] {
        let prep = prep_for(&h3d, &bs);
        let mesh = KPointMesh::gamma_centred(&h3d, n).unwrap();
        let g = grid(&h3d);
        let mut u = KUksConfig::new(&h3d, ExxDiv::Ewald, WB);
        u.kuhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
        u.kuhf.scf.energy_conv = 1e-12;
        u.kuhf.scf.grad_conv = 1e-9;
        let e = solve_kuks_on_grid(&h3d, &prep, None, &mesh, &g, &u)
            .unwrap()
            .scf
            .energy;
        let want = pin("h3d", "UKS", n);
        eprintln!("UKS {n:?}: {e:.12} PySCF {want:.12} dE {:.2e}", e - want);
        assert!((e - want).abs() < 1e-9, "UKS {n:?}");
        let mut r = KRoksConfig::new(&h3d, ExxDiv::Ewald, WB);
        r.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
        r.rohf.scf.energy_conv = 1e-12;
        r.rohf.scf.grad_conv = 1e-9;
        let e = solve_kroks_on_grid(&h3d, &prep, None, &mesh, &g, &r)
            .unwrap()
            .scf
            .energy;
        let want = pin("h3d", "ROKS", n);
        eprintln!("ROKS {n:?}: {e:.12} PySCF {want:.12} dE {:.2e}", e - want);
        assert!((e - want).abs() < 1e-9, "ROKS {n:?}");
    }
    let n = [1, 1, 2];
    let prep = prep_for(&h2s, &bs);
    let mesh = KPointMesh::gamma_centred(&h2s, n).unwrap();
    let mut c = KRksConfig::new(&h2s, ExxDiv::Ewald, WB);
    c.krhf.hcore = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    c.krhf.scf.energy_conv = 1e-12;
    c.krhf.scf.grad_conv = 1e-9;
    let e = solve_krks_on_grid(&h2s, &prep, None, &mesh, &grid(&h2s), &c)
        .unwrap()
        .scf
        .energy;
    let want = pin("h2s", "RKS", n);
    eprintln!("RKS {n:?}: {e:.12} PySCF {want:.12} dE {:.2e}", e - want);
    assert!((e - want).abs() < 1e-9, "RKS");
}

// ------------------------------------------------------------ force

const FORCE_BAR: f64 = 2e-8;

/// Closed-shell dense-AFT force against FD (H2 1x1x3, ewald): two components.
#[test]
#[ignore = "validation: wB97X RKS dense force vs central FD (2 components x 2 steps, fresh k SCFs)"]
fn wb97x_rks_dense_force_matches_fd() {
    let fx = dsup::fixture(&dsup::H2, [1, 1, 3], WB, ExxDiv::Ewald);
    let g = dsup::force(&fx);
    assert!(
        dsup::max_abs(&g.hf.parts.exchange) > 1e-4,
        "K walks exercised"
    );
    for h in [1e-4, 5e-5] {
        let mut worst = 0.0_f64;
        for (a, x) in [(0, 2), (1, 1)] {
            let d = dsup::fd(&dsup::H2, a, x, h, [1, 1, 3], WB, ExxDiv::Ewald);
            let r = (g.grad[(a, x)] - d).abs();
            // f64::max drops a NaN: reject a non-finite residual first.
            assert!(r.is_finite(), "non-finite residual at ({a},{x}): {r}");
            worst = worst.max(r);
        }
        eprintln!("RKS dense h = {h:e}: FD miss {worst:.2e}");
        if h == 5e-5 {
            assert!(worst < FORCE_BAR, "{worst:e}");
        }
    }
}

fn cube4(pos: &[[f64; 3]]) -> Cell {
    Cell::new(hydrogens(pos), cubic(4.0)).unwrap()
}

/// Closed-shell RS-GDF force against FD (4 Bohr cube, lindep 1e-6).
#[test]
#[ignore = "validation: wB97X RKS RS-GDF force vs central FD (3 components x 2 steps)"]
fn wb97x_rks_rsgdf_force_matches_fd() {
    let pos = rs::H2_BIG;
    let ks = rs::ks_run(cube4(&pos), WB, Some(rs::LINDEP_FD), ExxDiv::Ewald);
    let g = rs::ks_force(&ks);
    let att =
        g.hf.parts
            .fit_attenuated
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
    eprintln!("wB97X RS-GDF: max|F_att| {att:.2e}");
    assert!(att > 1e-3, "attenuated piece not exercised");
    for h in [1e-4, 5e-5] {
        let worst = [(0, 0), (0, 2), (1, 1)].iter().fold(0.0_f64, |m, &(a, x)| {
            let fd = rs::ks_fd(
                &cube4,
                &pos,
                (a, x, h),
                WB,
                Some(rs::LINDEP_FD),
                ExxDiv::Ewald,
            );
            let r = (fd - g.grad[(a, x)]).abs();
            // f64::max drops a NaN: reject a non-finite residual first.
            assert!(r.is_finite(), "non-finite residual at ({a},{x}): {r}");
            m.max(r)
        });
        eprintln!("RKS RS-GDF h = {h:e}: FD miss {worst:.2e}");
        if h == 5e-5 {
            assert!(worst < FORCE_BAR, "{worst:e}");
        }
    }
}

/// Open-shell force (UKS and ROKS) on both J/K against FD, three components
/// of the polarized H3 doublet (`TRI_A`, ewald).
fn open_force_case(f: &str, spin: osup::Spin, lindep: Option<f64>) {
    let ks = osup::ks_open(
        osup::cell_of(osup::Lat::Tri, 2, &osup::H3D),
        spin,
        f,
        lindep,
        ExxDiv::Ewald,
    );
    assert!(ks.scf.asym() > 0.1, "polarized");
    let g = osup::ks_open_force(&ks);
    let att =
        g.hf.parts
            .fit_attenuated
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
    eprintln!("{f} {spin:?} lindep {lindep:?}: max|F_att| {att:.2e}");
    for h in [1e-4, 5e-5] {
        let worst = [(0, 2), (1, 0), (2, 1)].iter().fold(0.0_f64, |m, &(a, x)| {
            let fd = osup::ks_open_fd(
                (osup::Lat::Tri, 2),
                &osup::H3D,
                (a, x, h),
                spin,
                f,
                lindep,
                ExxDiv::Ewald,
            );
            let r = (fd - g.grad[(a, x)]).abs();
            // f64::max drops a NaN: reject a non-finite residual first.
            assert!(r.is_finite(), "non-finite residual at ({a},{x}): {r}");
            m.max(r)
        });
        eprintln!("{spin:?} lindep {lindep:?} h = {h:e}: FD miss {worst:.2e}");
        if h == 5e-5 {
            assert!(worst < FORCE_BAR, "{spin:?} {lindep:?}: {worst:e}");
        }
    }
}

#[test]
#[ignore = "validation: wB97X UKS dense force vs FD (3 components x 2 steps)"]
fn wb97x_uks_dense_force_matches_fd() {
    open_force_case(WB, osup::Spin::Uks, None);
}

#[test]
#[ignore = "validation: wB97X ROKS dense force vs FD (3 components x 2 steps)"]
fn wb97x_roks_dense_force_matches_fd() {
    open_force_case(WB, osup::Spin::Roks, None);
}

#[test]
#[ignore = "validation: wB97X UKS RS-GDF force vs FD (3 components x 2 steps)"]
fn wb97x_uks_rsgdf_force_matches_fd() {
    open_force_case(WB, osup::Spin::Uks, Some(rs::LINDEP_FD));
}

#[test]
#[ignore = "validation: wB97X ROKS RS-GDF force vs FD (3 components x 2 steps)"]
fn wb97x_roks_rsgdf_force_matches_fd() {
    open_force_case(WB, osup::Spin::Roks, Some(rs::LINDEP_FD));
}

// ------------------------------------------------------------ stress

const FD_BAR: f64 = 1e-6;
const RICH_BAR: f64 = 2e-8;
const H: f64 = 1e-4;

fn sweep(fd: &dyn Fn(f64) -> f64, analytic: f64) -> (f64, f64) {
    let (f1, f2) = (fd(H), fd(H / 2.0));
    let rich = (4.0 * f2 - f1) / 3.0;
    ((f1 - analytic).abs(), (rich - analytic).abs())
}

/// Stress against FD of the KS energy, three strain components, one route.
fn stress_case(f: &str, route: ssup::Route, spin: ssup::Spin) {
    let cell = if spin == ssup::Spin::Rks {
        ssup::h2s()
    } else {
        ssup::h3d()
    };
    let k = ssup::ks(cell.clone(), (route, spin), f, ExxDiv::Ewald);
    let s = ssup::ks_stress(&k);
    for (i, j) in [(0, 1), (1, 1), (2, 2)] {
        let (m1, mr) = sweep(
            &|h| ssup::ks_fd(&cell, (i, j, h), (route, spin), f, ExxDiv::Ewald),
            s.de_deps[i][j],
        );
        eprintln!(
            "{f} {route:?} {spin:?} ({i},{j}) {:+.6e}: h {m1:.2e} Richardson {mr:.2e}",
            s.de_deps[i][j]
        );
        assert!(m1 < FD_BAR, "({i},{j}) h: {m1:e}");
        assert!(mr < RICH_BAR, "({i},{j}) Richardson: {mr:e}");
    }
}

macro_rules! stress_tests {
    ($($name:ident: $route:ident, $spin:ident;)*) => {$(
        #[test]
        #[ignore = "validation: wB97X stress vs FD of the KS energy, 3 components x 4 SCFs"]
        fn $name() {
            stress_case(WB, ssup::Route::$route, ssup::Spin::$spin);
        }
    )*};
}

stress_tests! {
    wb97x_rks_dense_stress_matches_fd: Dense, Rks;
    wb97x_rks_rsgdf_stress_matches_fd: RsGdf, Rks;
    wb97x_uks_dense_stress_matches_fd: Dense, Uks;
    wb97x_uks_rsgdf_stress_matches_fd: RsGdf, Uks;
    wb97x_roks_dense_stress_matches_fd: Dense, Roks;
    wb97x_roks_rsgdf_stress_matches_fd: RsGdf, Roks;
}

// ------------------------------------------------------------ other CAM functionals

/// The validated set is wider than wB97X: the allowlist is "any libxc
/// range-separated GGA hybrid" (`ferric_pbc::rsh::is_range_separated`), so a
/// representative spread of the (c_sr, c_lr, omega) regimes is checked here:
/// HSE06 (c_lr = 0) and CAM-B3LYP (0 < c_sr < c_lr < 1) in the files named in
/// `kxcgrad::is_validated_rsh_deriv`; wB97X above (c_lr = 1, c_sr = 0.158);
/// LRC-wPBE (c_sr = 0, c_lr = 1, omega = 0.4: the pure long-range corner)
/// and wB97 (c_lr = 1, c_sr = 0.678, omega = 0.4) below, on the closed-shell
/// dense force, the UKS RS-GDF force and the closed-shell dense stress.
const OTHER: [&str; 2] = ["HYB_GGA_XC_LRC_WPBE", "HYB_GGA_XC_WB97"];

#[test]
#[ignore = "validation: other libxc CAM GGA hybrids (LRC-wPBE, wB97) RKS dense force vs FD"]
fn other_cam_rks_dense_force_matches_fd() {
    for f in OTHER {
        let fx = dsup::fixture(&dsup::H2, [1, 1, 3], f, ExxDiv::Ewald);
        let g = dsup::force(&fx);
        let mut worst = 0.0_f64;
        for (a, x) in [(0, 2), (1, 1)] {
            let d = dsup::fd(&dsup::H2, a, x, 5e-5, [1, 1, 3], f, ExxDiv::Ewald);
            let r = (g.grad[(a, x)] - d).abs();
            // f64::max drops a NaN: reject a non-finite residual first.
            assert!(r.is_finite(), "non-finite residual at ({a},{x}): {r}");
            worst = worst.max(r);
        }
        eprintln!("{f} RKS dense h = 5e-5: FD miss {worst:.2e}");
        assert!(worst < FORCE_BAR, "{f}: {worst:e}");
    }
}

#[test]
#[ignore = "validation: other libxc CAM GGA hybrids UKS RS-GDF force vs FD"]
fn other_cam_uks_rsgdf_force_matches_fd() {
    for f in OTHER {
        open_force_case(f, osup::Spin::Uks, Some(rs::LINDEP_FD));
    }
}

#[test]
#[ignore = "validation: other libxc CAM GGA hybrids RKS dense stress vs FD"]
fn other_cam_rks_dense_stress_matches_fd() {
    for f in OTHER {
        stress_case(f, ssup::Route::Dense, ssup::Spin::Rks);
    }
}
