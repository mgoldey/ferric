//! Issue #492: the open-shell periodic SCAN0 hybrid meta-GGA ENERGIES through
//! the CLI (Gamma UKS / ROKS, k-point UKS / ROKS).
//!
//! As `periodic_mgga_hybrid_energy.rs` (closed shell) and with the harness of
//! `periodic_open_mgga_energy.rs` (`open_rsh_cli`): the CLI energy of the run
//! log's `run_end` equals the library bit for bit on an H3 doublet in a 4 Bohr
//! cube, k-mesh 1x1x2, and each anchor checks the pure SCAN sibling (and, for
//! ROKS, the UKS sibling) differs by far more than one ulp. TPSSh stays
//! closed-shell only (its spin-resolved tau is unvalidated) and refuses here.

mod open_rsh_cli;

use open_rsh_cli::*;

fn distinct(tag: &str, what: &str, a: f64, b: f64) {
    eprintln!("{tag}: vs {what} {:.3e}", (a - b).abs());
    assert!((a - b).abs() > 1e-6, "{tag}: {what} sibling too close");
}

fn route(tag: &'static str, spin: Spin, kpoints: bool) {
    let r = Run {
        kpoints,
        ..Run::new(tag, spin, "SCAN0", "energy")
    };
    let e = energy_anchor(&r);
    distinct(r.tag, "SCAN", e, lib_energy(&r.with("SCAN", false)));
}

#[test]
fn kpoint_uks_scan0_energy_equals_the_library_bit_for_bit() {
    route("kuks-scan0", Spin::Uks, true);
}

#[test]
fn kpoint_roks_scan0_energy_equals_the_library_bit_for_bit() {
    route("kroks-scan0", Spin::Roks, true);
}

#[test]
fn gamma_uks_scan0_energy_equals_the_library_bit_for_bit() {
    route("guks-scan0", Spin::Uks, false);
}

#[test]
fn gamma_roks_scan0_energy_equals_the_library_bit_for_bit() {
    let r = Run {
        kpoints: false,
        ..Run::new("groks-scan0", Spin::Roks, "SCAN0", "energy")
    };
    let e = energy_anchor(&r);
    distinct(r.tag, "SCAN", e, lib_energy(&r.with("SCAN", false)));
    let uks = Run {
        spin: Spin::Uks,
        ..r
    };
    distinct(r.tag, "UKS", e, lib_energy(&uks));
}

/// TPSSh open shell and every open-shell hybrid meta-GGA derivative refuse,
/// before any SCF, on the library gates the bindings share.
#[test]
fn open_shell_tpssh_and_scan0_derivatives_stay_refused() {
    for (tag, spin, kp, f, task) in [
        ("ref-tpssh-guks", Spin::Uks, false, "TPSSh", "energy"),
        ("ref-tpssh-kroks", Spin::Roks, true, "TPSSh", "energy"),
        ("ref-scan0-guks-opt", Spin::Uks, false, "SCAN0", "optimize"),
        ("ref-scan0-kuks-opt", Spin::Uks, true, "SCAN0", "optimize"),
    ] {
        let r = Run {
            kpoints: kp,
            ..Run::new(tag, spin, f, task)
        };
        let e = refused(&r);
        assert!(e.contains("meta-GGA"), "{tag}: {e}");
    }
}
